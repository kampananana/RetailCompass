"""Data layer for the RetailCompass dashboard (Overview page).

Turns the sales CSV into the numbers shown on the dashboard:
forecast KPIs, sales trend, and product-level demand estimates.
The underlying inventory calculations remain available in the data layer.
"""

from __future__ import annotations

import io
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from lab.forecasting import forecast_all, prepare_series
from data_layer import load_sales

ROOT = Path(__file__).resolve().parent
SALES_CSV = ROOT / "data" / "retail-daily-sales.csv"
# Optional real stock file. Columns: product_name,on_hand
INVENTORY_CSV = ROOT / "data" / "inventory_snapshot.csv"

# Mirrors the Settings page of the mockup.
SETTINGS = {
    "store_name": "Santos General Store",
    "user_name": "Maria Santos",
    "user_first": "Maria",
    "user_role": "Administrator",
    "horizon_days": 7,
    "lead_time_days": 7,
    "safety_days": 14,
    "overstock_days": 90,
    "model": "ARIMA",
    "forecast_horizon": 90,
    "retraining_schedule": "Weekly",
    "confidence_threshold": 85,
    "theme": "light",
}

SETTINGS_JSON = ROOT / "data" / "settings.json"
SETTINGS.update({
    "contact_email": "",
    "timezone": "(GMT+08:00) Philippines / Singapore",
    "refresh": "Weekly",
    "notify_low": True,
    "notify_over": True,
    "notify_weekly": False,
})


def load_settings() -> None:
    """Overlay values saved from the Settings page (data/settings.json)."""
    if SETTINGS_JSON.exists():
        try:
            SETTINGS.update(json.loads(SETTINGS_JSON.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            pass


def save_settings(values: dict) -> None:
    SETTINGS.update(values)
    SETTINGS["user_first"] = SETTINGS["user_name"].split()[0]
    saved = {k: v for k, v in SETTINGS.items() if k not in ("user_first", "user_role")}
    SETTINGS_JSON.write_text(json.dumps(saved, indent=2), encoding="utf-8")
    _build.cache_clear()          # lead time / safety days / horizon change the plan


load_settings()

STATUS_LOW = "Low stock"
STATUS_SOON = "Reorder soon"
STATUS_OVER = "Overstock"
STATUS_OK = "Healthy"
STATUS_NONE = "No stock data"
STATUS_CLASS = {
    STATUS_LOW: "low",
    STATUS_SOON: "soon",
    STATUS_OVER: "over",
    STATUS_OK: "ok",
    STATUS_NONE: "none",
}
URGENCY = {STATUS_LOW: 0, STATUS_SOON: 1, STATUS_NONE: 2, STATUS_OVER: 3, STATUS_OK: 4}
AVATAR_CLASSES = ["a1", "a2", "a3", "a4", "a5", "a6", "a7", "a8"]


# ---------------------------------------------------------------- loading
def _load_sales() -> pd.DataFrame:
    """Compatibility wrapper; all pages use the centralized data layer."""
    return load_sales()


# --------------------------------------------------------------- forecast
def _monthly_forecast(series: pd.Series, steps: int) -> tuple[pd.Series, str]:
    """Forecast `steps` months with the configured model, falling back safely."""
    for name in (SETTINGS["model"], "Seasonal Naive", "Naive"):
        values, _failures = forecast_all(series, steps, "monthly", [name])
        if name in values.columns:
            return values[name], name
    flat = float(series.tail(6).mean())
    index = pd.date_range(series.index[-1] + pd.offsets.MonthBegin(1), periods=steps, freq="MS")
    return pd.Series(flat, index=index), "Average"


def _product_demand(sales: pd.DataFrame, total_30d: float, horizon: int) -> pd.DataFrame:
    """Split the total 30-day forecast across products by last-12-month sales mix."""
    end = sales["date"].max()
    recent = sales.loc[sales["date"] > end - pd.Timedelta(days=365)].dropna(subset=["product_name"])
    by_product = recent.groupby("product_name")["units_sold"].sum()
    category = (
        sales.dropna(subset=["product_name"])
        .groupby("product_name")["product_category"]
        .agg(lambda s: s.mode().iloc[0])
    )
    frame = pd.DataFrame({"units_12m": by_product}).join(category.rename("category"))
    frame["share"] = frame["units_12m"] / frame["units_12m"].sum()
    frame["forecast_30d"] = frame["share"] * total_30d
    frame["daily"] = frame["forecast_30d"] / horizon
    return frame.reset_index().rename(columns={"product_name": "product"})


# -------------------------------------------------------------- inventory
def _stock_levels(products: pd.DataFrame) -> tuple[pd.Series, bool]:
    """Return verified on-hand quantities only; never synthesize stock data."""
    if not INVENTORY_CSV.exists():
        return pd.Series(np.nan, index=products.index, dtype=float), False
    try:
        real = pd.read_csv(INVENTORY_CSV)
    except (OSError, pd.errors.EmptyDataError):
        return pd.Series(np.nan, index=products.index, dtype=float), False
    if not {"product_name", "on_hand"}.issubset(real.columns):
        return pd.Series(np.nan, index=products.index, dtype=float), False
    real["on_hand"] = pd.to_numeric(real["on_hand"], errors="coerce")
    on_hand = real.drop_duplicates("product_name", keep="last").set_index("product_name")["on_hand"]
    is_sample = "source" in real.columns and real["source"].astype(str).str.casefold().eq("sample").any()
    return products["product"].map(on_hand), bool(is_sample)


def _classify(row: pd.Series) -> str:
    if pd.isna(row["on_hand"]):
        return STATUS_NONE
    if row["on_hand"] <= 0:
        return STATUS_NONE
    if row["on_hand"] <= row["reorder_point"]:
        return STATUS_LOW
    if row["on_hand"] < row["reorder_point"] * 1.25:
        return STATUS_SOON
    if row["on_hand"] > row["daily"] * SETTINGS["overstock_days"]:
        return STATUS_OVER
    return STATUS_OK


def _plan_inventory(products: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    frame = products.copy()
    on_hand, is_sample = _stock_levels(frame)
    frame["on_hand"] = on_hand
    cover_days = SETTINGS["lead_time_days"] + SETTINGS["safety_days"]
    frame["reorder_point"] = np.ceil(frame["daily"] * cover_days)
    frame["status"] = frame.apply(_classify, axis=1)
    # Order up to: 30-day forecast + safety stock; only for products that need it.
    order_up_to = frame["forecast_30d"] + frame["daily"] * SETTINGS["safety_days"]
    needs_order = frame["status"].isin([STATUS_LOW, STATUS_SOON])
    frame["reorder_qty"] = np.where(needs_order, np.ceil((order_up_to - frame["on_hand"]).clip(lower=0)), np.nan)
    frame["urgency"] = frame["status"].map(URGENCY)
    frame["shortfall"] = (frame["reorder_point"] - frame["on_hand"]).fillna(0)
    frame = frame.sort_values(["urgency", "shortfall"], ascending=[True, False]).reset_index(drop=True)
    return frame, is_sample


# ------------------------------------------------------------------ chart
def _nice_step(span: float, target_ticks: int = 4) -> float:
    raw = max(span / target_ticks, 1.0)
    magnitude = 10 ** math.floor(math.log10(raw))
    for factor in (1, 2, 2.5, 5, 10):
        if raw <= factor * magnitude:
            return factor * magnitude
    return 10 * magnitude


def _smooth_path(points: list[tuple[float, float]]) -> str:
    """Catmull-Rom curve through the points, written as an SVG path."""
    if len(points) < 2:
        return ""
    d = [f"M{points[0][0]:.1f},{points[0][1]:.1f}"]
    for i in range(len(points) - 1):
        p0 = points[max(i - 1, 0)]
        p1, p2 = points[i], points[i + 1]
        p3 = points[min(i + 2, len(points) - 1)]
        c1 = (p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6)
        c2 = (p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6)
        d.append(f"C{c1[0]:.1f},{c1[1]:.1f} {c2[0]:.1f},{c2[1]:.1f} {p2[0]:.1f},{p2[1]:.1f}")
    return " ".join(d)


def _chart(history: pd.Series, forecast: pd.Series) -> dict:
    width, height = 700, 226
    left, right, top, bottom = 48, 10, 30, 30
    plot_w, plot_h = width - left - right, height - top - bottom

    values = list(history.to_numpy()) + list(forecast.to_numpy())
    step = _nice_step((max(values) - min(values)) * 1.4)
    y_min = max(math.floor(min(values) * 0.9 / step) * step, 0)
    y_max = math.ceil(max(values) * 1.05 / step) * step
    if y_max == y_min:
        y_max = y_min + step

    def x_at(i: int) -> float:
        return left + plot_w * i / (len(values) - 1)

    def y_at(v: float) -> float:
        return top + plot_h * (1 - (v - y_min) / (y_max - y_min))

    pts = [(x_at(i), y_at(v)) for i, v in enumerate(values)]
    n_hist = len(history)
    hist_pts = pts[:n_hist]
    fc_pts = pts[n_hist - 1:]            # start the dashed line at the last real point

    labels = []
    for i, ts in enumerate(list(history.index) + list(forecast.index)):
        text = ts.strftime("%b")
        if ts.month == 1 or i == 0:
            text = ts.strftime("%b '%y")
        labels.append({"x": round(x_at(i), 1), "text": text})

    ticks = []
    value = y_min
    while value <= y_max + 1e-9:
        ticks.append({"y": round(y_at(value), 1), "text": f"{value:,.0f}"})
        value += step

    return {
        "width": width, "height": height, "left": left, "right": width - right,
        "top": top, "bottom": top + plot_h,
        "hist_path": _smooth_path(hist_pts),
        "fc_path": _smooth_path(fc_pts),
        "split_x": round(hist_pts[-1][0], 1),
        "labels": labels, "ticks": ticks,
    }


# ----------------------------------------------------------------- public
def _signature() -> tuple:
    files = (SALES_CSV, INVENTORY_CSV)
    return tuple(f.stat().st_mtime if f.exists() else 0 for f in files)


@lru_cache(maxsize=2)
def _core(signature: tuple) -> tuple:
    """Load sales and fit the monthly forecast once per data change (the slow part)."""
    sales = _load_sales()
    monthly = prepare_series(sales, "monthly")
    forecast_months, model_used = _monthly_forecast(monthly, 3)
    return sales, monthly, forecast_months, model_used


def _units_over(forecast_months: pd.Series, days: int) -> float:
    """Units forecast over the next `days`, walking month by month."""
    total, left = 0.0, days
    for ts, value in forecast_months.items():
        used = min(left, ts.days_in_month)
        total += float(value) * used / ts.days_in_month
        left -= used
        if left <= 0:
            break
    return total


@lru_cache(maxsize=16)
def _build(signature: tuple, chart_months: int, horizon: int) -> dict:
    sales, monthly, forecast_months, model_used = _core(signature)

    # NOTE: keys/columns named "30d" really mean "over the selected horizon".
    total_30d = _units_over(forecast_months, horizon)

    last_day = sales["date"].max()
    prior_30d = float(sales.loc[sales["date"] > last_day - pd.Timedelta(days=horizon), "units_sold"].sum())
    change_pct = (total_30d - prior_30d) / prior_30d * 100 if prior_30d else 0.0

    products = _product_demand(sales, total_30d, horizon)
    plan, is_sample = _plan_inventory(products)

    counts = plan["status"].value_counts()
    n_low, n_soon, n_over = (int(counts.get(s, 0)) for s in (STATUS_LOW, STATUS_SOON, STATUS_OVER))
    n_out = int(counts.get("Out of stock", 0))
    n_no_data = int(counts.get(STATUS_NONE, 0))
    n_total = len(plan)
    n_stocked = n_total - n_no_data
    n_healthy = int(counts.get(STATUS_OK, 0))

    return {
        "plan": plan,
        "horizon": horizon,
        "is_sample": is_sample,
        "model_used": model_used,
        "data_through": last_day,
        "total_30d": total_30d,
        "change_pct": change_pct,
        "n_total": n_total,
        "n_stocked": n_stocked,
        "n_out": n_out,
        "n_no_data": n_no_data,
        "n_attention": n_low + n_soon + n_out,
        "n_low": n_low,
        "n_over": n_over,
        "n_reorder": n_low + n_soon,
        "n_healthy": n_healthy,
        "healthy_pct": round(n_healthy / n_total * 100) if n_total else 0,
        "chart": _chart(monthly.tail(chart_months), forecast_months),
    }


def _fmt_units(value: float) -> str:
    return "—" if pd.isna(value) else f"{int(value):,} units"



def get_plan(horizon: int | None = None) -> dict:
    """Full cached result (incl. the product plan DataFrame) for the other pages."""
    return _build(_signature(), 6, horizon or SETTINGS["horizon_days"])


def build_dashboard(chart_months: int = 6, show: str = "all", horizon: int | None = None) -> dict:
    data = dict(_build(_signature(), chart_months, horizon or SETTINGS["horizon_days"]))
    plan: pd.DataFrame = data.pop("plan")
    total = data["n_total"]

    # The Overview displays sales forecasts only; stock calculations remain
    # available in the underlying plan but are not used for display filtering.
    view = plan

    rows = []
    for r in view.head(5).itertuples():
        rows.append({
            "name": r.product,
            "category": r.category,
            "letter": r.product[0].upper(),
            "avatar": AVATAR_CLASSES[
                hash_stable(r.category) % len(AVATAR_CLASSES)
            ],
            "forecast": "—" if pd.isna(r.forecast_30d) else f"{int(r.forecast_30d):,}",
        })

    # Update dashboard data
    data.update({
        "rows": rows,
        "shown": len(rows),
        "show": "all",
        "chart_months": chart_months,
    })

    return data


def hash_stable(text: str) -> int:
    """Small deterministic hash (Python's hash() changes between runs)."""
    return sum(ord(c) * (i + 1) for i, c in enumerate(text))


def recommendations_csv() -> str:
    plan = get_plan()["plan"]
    out = plan.loc[:, ["product", "category", "forecast_30d"]]
    out = out.rename(columns={
        "product": "Product", "category": "Category",
        "forecast_30d": f"{SETTINGS['horizon_days']}-day forecast",
    }).round(1)
    buffer = io.StringIO()
    out.to_csv(buffer, index=False)
    return buffer.getvalue()


def alert_count() -> int:
    return get_plan()["n_low"]