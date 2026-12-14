"""Local Flask interface for isolated forecasting-horizon experiments."""

from __future__ import annotations

import base64
import io
import secrets
from datetime import datetime
from collections import OrderedDict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pages
from auth import init_auth

from flask import Flask, Response, abort, redirect, render_template, request, send_file, url_for, session
from dashboard import SETTINGS, build_dashboard, recommendations_csv
from data_layer import load_sales
import workspace
from lab.forecasting import auto_select_prior_only, prepare_series, run_backtest



ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data" / "retail-daily-sales.csv"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_CACHED_RESULTS = 32
RESULT_CACHE: OrderedDict[str, dict[str, str]] = OrderedDict()
INVENTORY_IMPORT_PREVIEWS: OrderedDict[str, dict] = OrderedDict()

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

init_auth(app)

def _format_percent(value: object) -> str:
    if pd.isna(value):
        return "n/a"
    return f"{float(value):.2%}"


def _cache_result(run_id: str, run_data: dict[str, str]) -> None:
    RESULT_CACHE[run_id] = run_data
    RESULT_CACHE.move_to_end(run_id)
    while len(RESULT_CACHE) > MAX_CACHED_RESULTS:
        RESULT_CACHE.popitem(last=False)


def _format_number(value: object) -> str:
    if pd.isna(value):
        return "n/a"
    return f"{float(value):,.2f}"


def _format_summary(frame: pd.DataFrame) -> list[dict[str, str]]:
    rows = []
    for row in frame.to_dict(orient="records"):
        rows.append({
            "Model": str(row["Model"]),
            "Forecast points": str(row["Forecast points"]),
            "Successful origins": str(row["Successful origins"]),
            "MAE": _format_number(row["MAE"]),
            "RMSE": _format_number(row["RMSE"]),
            "WAPE": _format_percent(row["WAPE"]),
            "WAPE-based accuracy": _format_percent(row["WAPE-based accuracy"]),
            "MAPE": _format_percent(row["MAPE"]),
            "MAPE-based accuracy": _format_percent(row["MAPE-based accuracy"]),
        })
    return rows


def _format_lead_scores(frame: pd.DataFrame) -> list[dict[str, str]]:
    rows = []
    for row in frame.to_dict(orient="records"):
        rows.append({
            "Model": str(row["Model"]),
            "Forecast lead": str(row["Lead"]),
            "Forecast points": str(row["Forecast points"]),
            "MAE": _format_number(row["MAE"]),
            "WAPE": _format_percent(row["WAPE"]),
            "WAPE-based accuracy": _format_percent(row["WAPE-based accuracy"]),
            "MAPE": _format_percent(row["MAPE"]),
        })
    return rows


def _format_latest(frame: pd.DataFrame) -> list[dict[str, str]]:
    rows = []
    for row in frame.to_dict(orient="records"):
        formatted: dict[str, str] = {
            "Date": pd.Timestamp(row["Date"]).strftime("%Y-%m-%d"),
            "Actual": _format_number(row["Actual"]),
        }
        for model in (
            "Naive",
            "Seasonal Naive",
            "ARIMA",
            "SARIMA",
            "Prophet",
            "Random Forest",
            "Croston SBA",
            "Weekly Profile",
        ):
            if model in row:
                formatted[model] = _format_number(row[model])
        rows.append(formatted)
    return rows


def _format_selection_rows(frame: pd.DataFrame) -> list[dict[str, str]]:
    rows = []
    for row in frame.to_dict(orient="records"):
        rows.append({
            "Origin": pd.Timestamp(row["Origin"]).strftime("%Y-%m-%d"),
            "Selected model": str(row["Selected model"]),
            "Selection WAPE": _format_percent(row["Selection WAPE"]),
            "Prior origins used": str(row["Prior origins used"]),
            "Holdout WAPE": _format_percent(row["Holdout WAPE"]),
            "Holdout WAPE-based accuracy": _format_percent(
                row["Holdout WAPE-based accuracy"]
            ),
            "Holdout points": str(row["Holdout points"]),
        })
    return rows


def _format_selection_summary(summary: dict[str, object] | None) -> dict[str, str] | None:
    if summary is None:
        return None
    return {
        "Forecast points": str(summary["Forecast points"]),
        "MAE": _format_number(summary["MAE"]),
        "WAPE": _format_percent(summary["WAPE"]),
        "WAPE-based accuracy": _format_percent(summary["WAPE-based accuracy"]),
    }


def _best_origin_forecasts(forecasts: pd.DataFrame) -> pd.DataFrame:
    columns = ["Model", "Origin date", "Target date", "Lead", "Actual", "Forecast"]
    if forecasts.empty:
        return pd.DataFrame(columns=columns)

    scores = (
        forecasts.assign(
            AbsoluteError=(forecasts["Actual"] - forecasts["Forecast"]).abs(),
            AbsoluteActual=forecasts["Actual"].abs(),
        )
        .groupby(["Model", "Origin date"], sort=False)
        .agg(
            AbsoluteError=("AbsoluteError", "sum"),
            AbsoluteActual=("AbsoluteActual", "sum"),
        )
        .reset_index()
    )
    scores["WAPE"] = scores["AbsoluteError"] / scores["AbsoluteActual"].replace(0, np.nan)
    origin_scores = scores.groupby("Origin date")["WAPE"].mean().dropna()
    if origin_scores.empty:
        return pd.DataFrame(columns=columns)

    best_origin = origin_scores.sort_values(kind="stable").index[0]
    selected = forecasts.loc[forecasts["Origin date"] == best_origin]
    return selected.loc[:, columns].sort_values(["Model", "Lead"])


def _average_actual_by_lead(forecasts: pd.DataFrame) -> pd.DataFrame:
    if forecasts.empty:
        return pd.DataFrame(columns=["Lead", "Actual"])
    return (
        forecasts.drop_duplicates(["Origin date", "Lead"])
        .groupby("Lead", as_index=False)["Actual"]
        .mean()
    )


def _chart_data(
    forecasts: pd.DataFrame,
    by_lead: pd.DataFrame,
    actual_series: pd.Series,
) -> str:
    buffer = io.BytesIO()
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), constrained_layout=True)

    best_forecasts = _best_origin_forecasts(forecasts)
    if not best_forecasts.empty:
        origin = pd.Timestamp(best_forecasts["Origin date"].iloc[0]).date()
        actual_rows = best_forecasts.drop_duplicates("Target date").sort_values("Lead")
        forecast_dates = pd.to_datetime(actual_rows["Target date"])
        actual = actual_series.reindex(forecast_dates).to_numpy(dtype=float)
        axes[0].plot(
            forecast_dates,
            actual,
            marker="o",
            color="black",
            linewidth=3,
            zorder=5,
            label="Actual sales (dataset)",
        )
        model_styles = {
            "Naive": {"color": "#0072B2", "marker": "o", "linestyle": "-"},
            "Seasonal Naive": {"color": "#E69F00", "marker": "s", "linestyle": "--"},
            "ARIMA": {
                "color": "#D55E00",
                "marker": "^",
                "linestyle": "-",
                "linewidth": 3,
                "markersize": 7,
                "zorder": 4,
            },
            "SARIMA": {"color": "#009E73", "marker": "D", "linestyle": "-."},
            "Prophet": {"color": "#CC79A7", "marker": "v", "linestyle": ":"},
            "Random Forest": {"color": "#56B4E9", "marker": "P", "linestyle": "--"},
            "Croston SBA": {"color": "#8C564B", "marker": "X", "linestyle": "-."},
            "Weekly Profile": {"color": "#7F7F7F", "marker": "*", "linestyle": ":"},
        }
        model_groups = list(best_forecasts.groupby("Model", sort=False))
        model_groups.sort(key=lambda item: item[0] == "ARIMA")
        for model, group in model_groups:
            axes[0].plot(
                pd.to_datetime(group["Target date"]),
                group["Forecast"],
                label=model,
                **model_styles.get(model, {}),
            )
        axes[0].set_title(f"Actual vs forecasts for selected horizon (origin: {origin})")
        axes[0].set_xlabel("Forecast date")
        axes[0].set_ylabel("Units sold")
        axes[0].legend(ncol=3, fontsize=8)
        axes[0].tick_params(axis="x", rotation=25)
        axes[0].grid(alpha=0.25)
        axes[0].margins(x=0.05)

    if not by_lead.empty:
        for model, group in by_lead.groupby("Model", sort=False):
            axes[1].plot(
                group["Lead"],
                group["WAPE"] * 100,
                marker="o",
                label=model,
            )
        actual_by_lead = _average_actual_by_lead(forecasts)
        if not actual_by_lead.empty:
            actual_axis = axes[1].twinx()
            actual_axis.plot(
                actual_by_lead["Lead"],
                actual_by_lead["Actual"],
                color="black",
                linewidth=2.5,
                marker="s",
                label="Actual sales (mean across origins)",
            )
            actual_axis.set_ylabel("Actual units (mean across origins)")
            handles, labels = axes[1].get_legend_handles_labels()
            actual_handles, actual_labels = actual_axis.get_legend_handles_labels()
            axes[1].legend(
                handles + actual_handles,
                labels + actual_labels,
                ncol=3,
                fontsize=8,
            )
        axes[1].set_title("WAPE by forecast lead across rolling origins")
        axes[1].set_xlabel("Steps ahead")
        axes[1].set_ylabel("WAPE (%)")
        axes[1].grid(alpha=0.25)

    fig.savefig(buffer, format="png", dpi=140)
    plt.close(fig)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _read_input(upload: object) -> tuple[pd.DataFrame, str]:
    if upload is not None and getattr(upload, "filename", ""):
        raw = pd.read_csv(upload.stream)
        return raw, Path(upload.filename).name
    source = load_sales()
    return source[["date", "units_sold"]].copy(), DEFAULT_DATA.name


def _count_filled_periods(raw: pd.DataFrame, frequency: str, series: pd.Series) -> int:
    valid = raw.copy()
    valid["date"] = pd.to_datetime(valid["date"], errors="coerce")
    valid["units_sold"] = pd.to_numeric(valid["units_sold"], errors="coerce")
    valid = valid.dropna(subset=["date", "units_sold"])
    valid = valid.loc[valid["units_sold"] >= 0]
    if frequency == "daily":
        observed = valid["date"].dt.normalize().nunique()
    elif frequency == "weekly":
        week_starts = valid["date"].dt.to_period("W-SUN").dt.start_time
        inside_range = (week_starts >= series.index[0]) & (week_starts <= series.index[-1])
        observed = week_starts.loc[inside_range].nunique()
    elif frequency == "monthly":
        observed = valid["date"].dt.to_period("M").nunique()
    elif frequency == "quarterly":
        observed = valid["date"].dt.to_period("Q").nunique()
    else:
        observed = valid["date"].dt.to_period("Y").nunique()
    return max(0, len(series) - int(observed))


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


# ------------------------------------------------------------------ RetailCompass UI
NAV_WORKSPACE = [
    ("Overview", "dashboard", "overview"),
    ("Prediction", "demand_forecast", "forecast"),
    ("Forecast lab", "lab", "lab"),
]
NAV_OPERATIONS = [
    ("Inventory", "inventory", "inventory"),
    ("Products", "products", "products"),
    ("Sales", "sales", "sales"),
]
NAV_MANAGE = [
    ("Projection", "projection", "projection"),
    ("User Management", "users", "users"),
    ("Settings", "settings", "settings"),
]


@app.context_processor
def inject_layout() -> dict:
    def build(items):
        visible = []
        for label, endpoint, icon in items:
            if endpoint == "users" and session.get("user_role") != "Administrator":
                continue
            visible.append({
                "label": label,
                "icon": icon,
                "active": request.endpoint == endpoint or (endpoint == "lab" and request.endpoint == "run"),
                "href": url_for(endpoint) if endpoint in app.view_functions else "#",
            })
        return visible

    user_name = session.get("user_name", SETTINGS.get("user_name", "Administrator"))
    return {
        "nav_sections": [
            {"label": "Workspace", "items": build(NAV_WORKSPACE)},
            {"label": "Operations", "items": build(NAV_OPERATIONS)},
            {"label": "Administration", "items": build(NAV_MANAGE)},
        ],
        "nav_workspace": build(NAV_WORKSPACE),
        "nav_manage": build(NAV_MANAGE),
        "user": {
            "user_name": user_name,
            "user_role": session.get("user_role", SETTINGS.get("user_role", "Administrator")),
            "user_first": user_name.split()[0] if user_name.split() else "there",
        },
        "theme_dark": SETTINGS.get("theme", "light") == "dark",
        "link_to": lambda endpoint: url_for(endpoint) if endpoint in app.view_functions else "#",
    }


def _admin_required() -> None:
    if session.get("user_role") != "Administrator":
        abort(403)


@app.get("/")
def dashboard():
    hour = datetime.now().hour
    greeting = "morning" if hour < 12 else "afternoon" if hour < 18 else "evening"
    return render_template("dashboard.html", d=workspace.dashboard_page(request.args), greeting=greeting)

# ------------------------------------------------------------- RetailCompass pages

@app.get("/demand-forecast")
def demand_forecast():
    try:
        data = workspace.forecast_page(request.args)
    except (ValueError, RuntimeError) as exc:
        data = {"error": str(exc), "frequency": request.args.get("frequency", "daily"),
                "horizon": request.args.get("horizon", 14), "categories": ["all"],
                "active_models": [], "product_rows": [], "forecast_rows": [], "chart": {"empty": True}}
    return render_template("demand_forecast.html", d=data)


@app.get("/inventory")
def inventory():
    data = workspace.inventory_page(request.args)
    return render_template("inventory.html", d=data, errors=[], saved=request.args.get("saved"))


@app.post("/inventory/add")
def inventory_add():
    errors = workspace.add_inventory_item(request.form)
    if errors:
        return render_template("inventory.html", d=workspace.inventory_page(request.args), errors=errors, saved=None), 400
    return redirect(url_for("inventory", saved="added"))


@app.post("/inventory/update")
def inventory_update():
    errors = workspace.update_inventory_item(request.form)
    if errors:
        return render_template("inventory.html", d=workspace.inventory_page(request.args), errors=errors, saved=None), 400
    return redirect(url_for("inventory", saved="updated"))


@app.post("/inventory/import/preview")
def inventory_import_preview():
    upload = request.files.get("inventory_file")
    if upload is None or not upload.filename:
        return render_template("inventory.html", d=workspace.inventory_page(request.args), errors=["Choose a CSV file to import."], saved=None, preview=None), 400
    result = workspace.preview_inventory_import(upload)
    if result["errors"]:
        return render_template("inventory.html", d=workspace.inventory_page(request.args), errors=result["errors"], saved=None, preview=None), 400
    token = secrets.token_urlsafe(18)
    INVENTORY_IMPORT_PREVIEWS[token] = result
    INVENTORY_IMPORT_PREVIEWS.move_to_end(token)
    while len(INVENTORY_IMPORT_PREVIEWS) > 20:
        INVENTORY_IMPORT_PREVIEWS.popitem(last=False)
    preview = {"token": token, "summary": result["summary"], "rows": result["preview_rows"],
               "warnings": result["warnings"], "filename": result["filename"]}
    return render_template("inventory.html", d=workspace.inventory_page(request.args), errors=[], saved=None, preview=preview)


@app.post("/inventory/import/apply")
def inventory_import_apply():
    token = request.form.get("preview_token", "")
    result = INVENTORY_IMPORT_PREVIEWS.pop(token, None)
    if result is None:
        return render_template("inventory.html", d=workspace.inventory_page(request.args), errors=["The import preview expired. Upload the CSV again."], saved=None, preview=None), 400
    errors = workspace.apply_inventory_import(result["frame"], result["expected_digest"], result.get("filename", ""))
    if errors:
        return render_template("inventory.html", d=workspace.inventory_page(request.args), errors=errors, saved=None, preview=None), 409
    return redirect(url_for("inventory", saved="imported"))


@app.post("/inventory/reset")
def inventory_reset():
    errors = workspace.reset_inventory_source()
    if errors:
        return render_template("inventory.html", d=workspace.inventory_page(request.args), errors=errors, saved=None, preview=None), 400
    return redirect(url_for("inventory", saved="reset"))


@app.get("/products")
def products():
    return render_template("products.html", d=workspace.products_page(request.args))


@app.get("/sales")
def sales():
    return render_template("sales.html", d=workspace.sales_page(request.args))


@app.get("/projection")
def projection():
    return render_template("projection.html", d=workspace.projection_page(), errors=[], saved=request.args.get("saved"))


@app.post("/projection/configure")
def projection_configure():
    errors = workspace.update_projection(request.form)
    if errors:
        return render_template("projection.html", d=workspace.projection_page(), errors=errors, saved=None), 400
    return redirect(url_for("projection", saved="configuration"))


@app.post("/projection/model/toggle")
def projection_toggle_model():
    errors = workspace.toggle_model(request.form.get("model_key", ""))
    if errors:
        return render_template("projection.html", d=workspace.projection_page(), errors=errors, saved=None), 400
    return redirect(url_for("projection", saved="model"))


@app.post("/projection/model/add")
def projection_add_model():
    errors = workspace.add_model(request.form)
    if errors:
        return render_template("projection.html", d=workspace.projection_page(), errors=errors, saved=None), 400
    return redirect(url_for("projection", saved="model-added"))


@app.get("/users")
def users():
    _admin_required()
    return render_template("users.html", d=workspace.users_page(), errors=[], saved=request.args.get("saved"))


@app.post("/users/add")
def users_add():
    _admin_required()
    errors = workspace.add_user(request.form)
    if errors:
        return render_template("users.html", d=workspace.users_page(), errors=errors, saved=None), 400
    return redirect(url_for("users", saved="added"))


@app.post("/users/toggle")
def users_toggle():
    _admin_required()
    errors = workspace.toggle_user(request.form.get("username", ""), session.get("user", ""))
    if errors:
        return render_template("users.html", d=workspace.users_page(), errors=errors, saved=None), 400
    return redirect(url_for("users", saved="updated"))


@app.route("/settings", methods=["GET", "POST"])
def settings():
    errors = []

    if request.method == "POST":
        errors = pages.save_settings_form(request.form)

        if not errors:
            return redirect(url_for("settings", saved=1))

    return render_template(
        "settings.html",
        d=pages.settings_page(),
        errors=errors,
        saved=request.args.get("saved")
    )

@app.get("/export/recommendations.csv")
def export_recommendations():
    return Response(
        recommendations_csv(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=demand_forecast.csv"},
    )


@app.get("/export/inventory.csv")
def export_inventory():
    return Response(workspace.export_inventory_csv(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=inventory_snapshot.csv"})


@app.get("/export/sales.csv")
def export_sales():
    return Response(workspace.export_sales_csv(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=retail_sales.csv"})

# ------------------------------------------------------------------ Forecast lab
@app.get("/lab")
def lab():

    return render_template(
        "index.html",
        frequency="daily",
        mode="single",
        horizon=7,
        max_origins=5,
    )


@app.post("/run")
def run():
    frequency = request.form.get("frequency", "daily")
    mode = request.form.get("mode", "single")
    if frequency not in {"daily", "weekly", "monthly", "quarterly", "yearly"}:
        return render_template(
            "index.html",
            error="Choose daily, weekly, monthly, quarterly, or yearly frequency.",
            frequency="daily",
            mode=mode,
            horizon="7",
            max_origins="5",
        ), 400
    if mode not in {"single", "sweep"}:
        return render_template("index.html", error="Choose a single horizon or horizon sweep."), 400

    try:
        max_origins = int(request.form.get("max_origins", "5"))
        if not 1 <= max_origins <= 60:
            raise ValueError("Rolling origins must be between 1 and 60.")
        if mode == "sweep":
            horizon = {
                "daily": 60,
                "weekly": 12,
                "monthly": 24,
                "quarterly": 8,
                "yearly": 10,
            }[frequency]
        else:
            horizon = int(request.form.get("horizon", "7"))
            maximum = {
                "daily": 60,
                "weekly": 12,
                "monthly": 24,
                "quarterly": 8,
                "yearly": 10,
            }[frequency]
            if not 1 <= horizon <= maximum:
                unit = {
                    "daily": "days",
                    "weekly": "weeks",
                    "monthly": "months",
                    "quarterly": "quarters",
                    "yearly": "years",
                }[frequency]
                raise ValueError(f"{frequency.title()} horizon must be from 1 to {maximum} {unit}.")

        raw, source_name = _read_input(request.files.get("data_file"))
        series = prepare_series(raw, frequency)
        result = run_backtest(
            series,
            horizon=horizon,
            frequency=frequency,
            max_origins=max_origins,
        )
    except (ValueError, OSError, UnicodeDecodeError, RuntimeError) as exc:
        return render_template(
            "index.html",
            error=str(exc),
            frequency=frequency,
            mode=mode,
            horizon=request.form.get("horizon", "7"),
            max_origins=request.form.get("max_origins", "5"),
        ), 400

    summary = result["summary"]
    by_lead = result["by_lead"]
    forecasts = result["forecasts"]
    latest = result["latest_forecast"]
    selection = auto_select_prior_only(forecasts, metric="WAPE")
    run_id = secrets.token_urlsafe(12)
    _cache_result(run_id, {
        "metrics": summary.to_csv(index=False),
        "lead_metrics": by_lead.to_csv(index=False),
        "forecasts": forecasts.to_csv(index=False),
    })

    n_periods = len(series)
    if frequency == "daily":
        missing_filled = _count_filled_periods(raw, frequency, series)
        horizon_description = (
            f"{horizon} day(s)" if mode == "single" else "all leads from 1 to 60 days"
        )
    elif frequency == "weekly":
        missing_filled = _count_filled_periods(raw, frequency, series)
        horizon_description = (
            f"{horizon} week(s)" if mode == "single" else "all leads from 1 to 12 weeks"
        )
    elif frequency == "monthly":
        missing_filled = _count_filled_periods(raw, frequency, series)
        horizon_description = (
            f"{horizon} month(s)" if mode == "single" else "all leads from 1 to 24 months"
        )
    elif frequency == "quarterly":
        missing_filled = _count_filled_periods(raw, frequency, series)
        horizon_description = (
            f"{horizon} quarter(s)" if mode == "single" else "all leads from 1 to 8 quarters"
        )
    else:
        missing_filled = _count_filled_periods(raw, frequency, series)
        horizon_description = (
            f"{horizon} year(s)" if mode == "single" else "all leads from 1 to 10 years"
        )

    return render_template(
        "index.html",
        frequency=frequency,
        mode=mode,
        horizon=horizon,
        max_origins=max_origins,
        results=_format_summary(summary),
        lead_results=_format_lead_scores(by_lead),
        latest_rows=_format_latest(latest),
        selection_available=selection["available"],
        selection_reason=selection["reason"],
        selection_warmup_count=selection["warmup_count"],
        selection_rows=_format_selection_rows(selection["selections"]),
        selection_summary=_format_selection_summary(selection["summary"]),
        failures=result["failures"],
        origins=result["origins"],
        source_name=source_name,
        n_periods=n_periods,
        missing_filled=missing_filled,
        horizon_description=horizon_description,
        chart=_chart_data(forecasts, by_lead, series),
        run_id=run_id,
        quarter_note=(frequency == "monthly" and horizon >= 3),
    )


@app.get("/download/<run_id>/<kind>")
def download(run_id: str, kind: str):
    if kind not in {"metrics", "lead_metrics", "forecasts"}:
        abort(404)
    run_data = RESULT_CACHE.get(run_id)
    if run_data is None:
        abort(404)
    RESULT_CACHE.move_to_end(run_id)
    return send_file(
        io.BytesIO(run_data[kind].encode("utf-8")),
        mimetype="text/csv",
        as_attachment=True,
        download_name=f"{kind}_{run_id[:8]}.csv",
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
