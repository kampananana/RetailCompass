"""CSV-backed operational pages for RetailCompass / HorizonLab.

The forecasting engine remains in lab/forecasting.py. This module adapts
that engine and the retail CSV records to the operational workspace screens.
"""
from __future__ import annotations

import math
import os
import time
import uuid
import hashlib
import io
import json
import shutil
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from werkzeug.security import generate_password_hash

import dashboard
from data_layer import load_inventory, load_sales, product_id_for
from lab.forecasting import MODEL_NAMES, forecast_all, minimum_training_size, prepare_series

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
SALES_CSV = DATA_DIR / "retail-daily-sales.csv"
INVENTORY_CSV = DATA_DIR / "inventory_snapshot.csv"
MODELS_CSV = DATA_DIR / "models.csv"
USERS_CSV = DATA_DIR / "users.csv"

FREQUENCIES = {
    "daily": {"label": "Daily", "unit": "days", "default": 14, "max": 60},
    "weekly": {"label": "Weekly", "unit": "weeks", "default": 8, "max": 26},
    "monthly": {"label": "Monthly", "unit": "months", "default": 6, "max": 24},
    "yearly": {"label": "Yearly", "unit": "years", "default": 2, "max": 10},
}

MODEL_TYPES = {
    "Naive": "Last-period baseline",
    "Seasonal Naive": "Seasonal baseline",
    "ARIMA": "Autoregressive time series",
    "SARIMA": "Seasonal ARIMA",
    "Prophet": "Additive time-series model",
    "Random Forest": "Machine-learning regression",
}

INVENTORY_COLUMNS = [
    "sku", "product_name", "category", "on_hand", "reorder_level",
    "unit_price", "source", "updated_at",
]
MODEL_COLUMNS = ["name", "model_key", "type", "active", "created_at"]
USER_COLUMNS = ["username", "name", "email", "role", "password_hash", "status", "created_at"]
OVERSTOCK_DAYS = 90


def _sales() -> pd.DataFrame:
    # All pages use exactly the same parser and cleaning rules.
    return load_sales()


def _catalog(sales: pd.DataFrame | None = None) -> pd.DataFrame:
    sales = sales if sales is not None else _sales()
    grouped = sales.groupby(["product_name", "product_category"], as_index=False).agg(
        unit_price=("unit_price", "mean"),
        historical_units=("units_sold", "sum"),
    ).rename(columns={"product_category": "category"})
    grouped = grouped.sort_values(["category", "product_name"]).reset_index(drop=True)
    # Product ID is shared by the sales catalog, Products, and Inventory.
    grouped["sku"] = [product_id_for(c, n) for c, n in zip(grouped["category"], grouped["product_name"])]
    return grouped[["sku", "product_name", "category", "unit_price", "historical_units"]]


def _now_text() -> str:
    return datetime.now().astimezone().strftime("%Y-%m-%d %H:%M")


def _arg_int(args, key: str, default: int) -> int:
    try:
        return int(args.get(key, default))
    except (TypeError, ValueError):
        return default


def _read_inventory() -> pd.DataFrame:
    """Read recorded stock only. A missing file means stock is unknown, never zero,
    and nothing is ever generated from the sales data."""
    return load_inventory(INVENTORY_CSV)


@contextmanager
def _csv_lock(path: Path):
    """Simple cross-process exclusive lock for local CSV writes."""
    lock = path.with_suffix(path.suffix + ".lock")
    deadline = time.time() + 8
    descriptor = None
    while descriptor is None:
        try:
            descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(descriptor, str(os.getpid()).encode())
        except FileExistsError:
            if time.time() >= deadline:
                raise TimeoutError(f"Another update is using {path.name}. Try again shortly.")
            time.sleep(0.1)
    try:
        yield
    finally:
        os.close(descriptor)
        try:
            lock.unlink()
        except FileNotFoundError:
            pass


def _file_digest(path: Path) -> str | None:
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_csv(
    path: Path, rows: list[dict] | pd.DataFrame, columns: list[str],
    expected_digest: str | None = None, check_conflict: bool = False,
) -> None:
    """Validate, back up, and atomically replace a CSV under a local file lock.

    Mutations pass the digest observed before editing. If another writer changed
    the CSV meanwhile, the update is rejected rather than silently overwriting it.
    """
    frame = rows.copy() if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows, columns=columns)
    frame = frame.reindex(columns=columns)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _csv_lock(path):
        if check_conflict and _file_digest(path) != expected_digest:
            raise RuntimeError("This CSV changed after it was loaded. Reload the page and reapply your change.")
        if path.exists():
            backup = path.with_suffix(path.suffix + ".bak")
            backup.write_bytes(path.read_bytes())
        temp = path.with_name(path.name + f".{uuid.uuid4().hex}.tmp")
        try:
            frame.to_csv(temp, index=False)
            checked = pd.read_csv(temp)
            if list(checked.columns) != columns:
                raise ValueError("CSV validation failed before saving.")
            os.replace(temp, path)
        finally:
            if temp.exists():
                temp.unlink()
    _clear_caches()


def _clear_caches() -> None:
    _cached_forecast.cache_clear()
    try:
        dashboard._core.cache_clear()
        dashboard._build.cache_clear()
        dashboard._signature.cache_clear()
    except AttributeError:
        pass


def classify_stock_status(on_hand, reorder_level, daily_demand=0) -> str:
    """Single stock rule used throughout RetailCompass.

    Out = zero; Low = positive quantity at or below reorder level;
    In stock = above reorder level; No stock data = quantity is missing.
    Overstock is only shown when recorded quantity exceeds 90 days of demand.
    """
    if pd.isna(on_hand):
        return "No stock data"
    if float(on_hand) <= 0:
        return "Out of stock"
    if pd.isna(reorder_level):
        return "No stock data"
    if float(on_hand) <= float(reorder_level):
        return "Low stock"
    if float(daily_demand or 0) > 0 and float(on_hand) > float(daily_demand) * OVERSTOCK_DAYS:
        return "Overstock"
    return "In stock"


def _stock_plan(inventory: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    sales = _sales()
    catalog = _catalog(sales)
    inventory = _read_inventory() if inventory is None else inventory
    # Keep products that were manually added even when they have no sales history.
    catalog = catalog.merge(inventory, on=["sku", "product_name", "category"], how="outer", suffixes=("", "_stock"))
    if "unit_price_stock" in catalog:
        catalog["unit_price"] = catalog["unit_price_stock"].where(catalog["unit_price_stock"] > 0, catalog["unit_price"])
        catalog = catalog.drop(columns=["unit_price_stock"])
    catalog["unit_price"] = pd.to_numeric(catalog["unit_price"], errors="coerce").fillna(0)
    catalog["historical_units"] = pd.to_numeric(catalog["historical_units"], errors="coerce").fillna(0)
    catalog["on_hand"] = pd.to_numeric(catalog["on_hand"], errors="coerce")
    catalog["reorder_level"] = pd.to_numeric(catalog["reorder_level"], errors="coerce")
    catalog["source"] = catalog["source"].fillna("no stock record")

    recent_start = sales["date"].max() - pd.Timedelta(days=89)
    recent_units = sales[sales["date"] >= recent_start].groupby(["product_name", "product_category"])["units_sold"].sum()
    catalog["daily_demand"] = [
        float(recent_units.get((name, category), 0)) / 90
        for name, category in zip(catalog["product_name"], catalog["category"])
    ]
    catalog["daily_demand"] = catalog["daily_demand"].clip(lower=0)

    # Reorder level is an explicit inventory input, not an inferred stock fact.

    catalog["status"] = catalog.apply(
        lambda row: classify_stock_status(row.on_hand, row.reorder_level, row.daily_demand), axis=1
    )
    urgency = {"Out of stock": 0, "Low stock": 1, "Overstock": 2, "No stock data": 3, "In stock": 4}
    catalog["urgency"] = catalog["status"].map(urgency).fillna(9)
    catalog = catalog.sort_values(["urgency", "product_name"]).reset_index(drop=True)
    return catalog, sales


def _status_counts(plan: pd.DataFrame) -> dict:
    counts = plan["status"].value_counts().to_dict()
    total = int(plan["on_hand"].notna().sum())
    healthy = int(counts.get("In stock", 0))
    attention = int(counts.get("Out of stock", 0) + counts.get("Low stock", 0))
    return {
        "n_total": len(plan),
        "n_stocked": total,
        "n_healthy": healthy,
        "n_low": int(counts.get("Low stock", 0)),
        "n_soon": 0,
        "n_out": int(counts.get("Out of stock", 0)),
        "n_over": int(counts.get("Overstock", 0)),
        "n_no_data": int(counts.get("No stock data", 0)),
        "n_attention": attention,
        "healthy_pct": round(healthy / total * 100) if total else 0,
    }


def _sales_periods(sales: pd.DataFrame, start_date: str, end_date: str, frequency: str) -> tuple[pd.Series, pd.DataFrame]:
    """Shared date filtering and aggregation for Overview and Sales."""
    start = pd.Timestamp(start_date).normalize()
    end = pd.Timestamp(end_date).normalize()
    if start > end:
        raise ValueError("Start date must be on or before the end date.")
    source_start = pd.Timestamp(sales["date"].min()).normalize()
    source_end = pd.Timestamp(sales["date"].max()).normalize()
    # Only chart the date span covered by the source file; dates outside it are
    # unknown, not assumed to be zero-sales days.
    domain_start = max(start, source_start)
    domain_end = min(end, source_end)
    if domain_start > domain_end:
        return pd.Series(dtype=float, name="sales"), sales.iloc[0:0].copy()
    subset = sales.loc[(sales["date"] >= domain_start) & (sales["date"] < domain_end + pd.Timedelta(days=1))].copy()
    rule = {"daily": "D", "weekly": "W-SUN", "monthly": "MS"}[frequency]
    if subset.empty:
        return pd.Series(dtype=float, name="sales"), subset
    totals = (
        subset.set_index("date")["total_revenue"]
        .resample(rule).sum().astype(float).rename("sales")
    )
    # Missing calendar periods are explicitly zero in both Overview and Sales.
    if frequency == "daily":
        full_index = pd.date_range(domain_start, domain_end, freq="D")
    elif frequency == "weekly":
        first = domain_start + pd.Timedelta(days=(6 - domain_start.weekday()) % 7)
        last_week_end = domain_end + pd.Timedelta(days=(6 - domain_end.weekday()) % 7)
        full_index = pd.date_range(first, last_week_end, freq="W-SUN")
    else:
        first = domain_start.to_period("M").to_timestamp()
        last = domain_end.to_period("M").to_timestamp()
        full_index = pd.date_range(first, last, freq="MS")
    totals = totals.reindex(full_index, fill_value=0)
    return totals, subset


CHART_WIDTH, CHART_HEIGHT = 820, 330
CHART_TOP, CHART_RIGHT_PAD, CHART_BOTTOM_PAD = 24, 24, 64
Y_TITLE_X = 14          # centre of the rotated Y-axis title
TICK_GAP = 10           # gap between tick labels and the plot area
CHAR_WIDTH = 6.8        # generous estimate for 11px tick labels


def _nice_step(raw: float) -> float:
    """Round a tick step up to 1, 2, 2.5, 5 or 10 × a power of ten."""
    if raw <= 0:
        return 1.0
    exponent = 10 ** math.floor(math.log10(raw))
    fraction = raw / exponent
    for nice in (1, 2, 2.5, 5, 10):
        if fraction <= nice:
            return nice * exponent
    return 10 * exponent


def _build_chart(
    x_full: list[str], x_short: list[str], series: list[dict], y_title: str,
    money: bool = False, zone: dict | None = None, x_title: str = "Date",
) -> dict:
    """SVG-ready coordinates shared by every line chart in the app.

    series items: {"key", "label", "cls", "values": [float | None, ...]} aligned
    with x_full. A value of None leaves a gap. "hide_marker": index to draw as a
    connector without a dot. The left margin is sized from the widest tick label so
    the rotated Y-axis title never collides with the numbers beside it.
    """
    n = len(x_full)
    present = [v for item in series for v in item["values"] if v is not None]
    if not n or not present:
        return {"empty": True}
    top_value = max(max(present), 0.0)
    step = _nice_step(max(top_value, 1.0) * 1.05 / 4)
    y_max = step * 4
    decimals = 0 if step >= 1 else 1

    def fmt(value: float) -> str:
        text = f"{value:,.{decimals}f}"
        return f"₱{text}" if money else text

    tick_labels = [fmt(step * i) for i in range(5)]
    left = int(max(78, max(len(t) for t in tick_labels) * CHAR_WIDTH + TICK_GAP + Y_TITLE_X + 22))
    right = CHART_WIDTH - CHART_RIGHT_PAD
    bottom = CHART_HEIGHT - CHART_BOTTOM_PAD
    plot_w, plot_h = right - left, bottom - CHART_TOP

    def x_at(i: int) -> float:
        return left + plot_w / 2 if n == 1 else left + plot_w * i / (n - 1)

    def y_at(v: float) -> float:
        return CHART_TOP + plot_h * (1 - v / y_max)

    y_ticks = [{"y": round(y_at(step * i), 1), "label": tick_labels[i]} for i in range(5)]
    tick_count = min(6, n)
    indices = sorted({round(i * (n - 1) / max(tick_count - 1, 1)) for i in range(tick_count)})
    x_ticks = [{"x": round(x_at(i), 1), "label": x_short[i]} for i in indices]

    drawn = []
    for item in series:
        points, runs, run = [], [], []
        for i, value in enumerate(item["values"]):
            if value is None:
                if run:
                    runs.append(run)
                    run = []
                continue
            xy = (round(x_at(i), 1), round(y_at(float(value)), 1))
            run.append(xy)
            if i != item.get("hide_marker"):
                points.append({"x": xy[0], "y": xy[1], "label": x_full[i], "value": float(value)})
        if run:
            runs.append(run)
        drawn.append({
            "key": item["key"], "label": item["label"], "cls": item["cls"], "points": points,
            "polylines": [" ".join(f"{x},{y}" for x, y in r) for r in runs if len(r) > 1],
        })
    zone_out = None
    if zone is not None:
        zone_x = round(x_at(zone["start"]), 1)
        zone_out = {"x": zone_x, "width": round(right - zone_x, 1), "label": zone["label"]}
    return {
        "empty": False, "width": CHART_WIDTH, "height": CHART_HEIGHT, "left": left, "right": right,
        "top": CHART_TOP, "bottom": bottom, "y_ticks": y_ticks, "x_ticks": x_ticks,
        "series": drawn, "zone": zone_out, "y_title": y_title, "x_title": x_title,
        "y_title_x": Y_TITLE_X, "money": money, "dense": n > 45,
    }


_X_FULL = {"daily": "%d %b %Y", "weekly": "Week of %d %b %Y", "monthly": "%B %Y", "yearly": "%Y"}
_X_SHORT = {"daily": "%d %b", "weekly": "%d %b", "monthly": "%b %y", "yearly": "%Y"}


def _line_chart(series: pd.Series) -> dict:
    """Sales (₱) over time for Overview and Sales."""
    if series.empty:
        return {"empty": True}
    short_fmt = "%d %b" if len(series) <= 45 else "%b %y"
    stamps = [pd.Timestamp(d) for d in series.index]
    return _build_chart(
        [t.strftime("%d %b %Y") for t in stamps], [t.strftime(short_fmt) for t in stamps],
        [{"key": "sales", "label": "Sales", "cls": "line-history", "values": [float(v) for v in series.values]}],
        y_title="Sales (₱)", money=True,
    )


def _forecast_chart(history: pd.Series, forecast: pd.Series, frequency: str) -> dict:
    """Historical units followed by the forecast, on one shared axis."""
    stamps = [pd.Timestamp(d) for d in [*history.index, *forecast.index]]
    h, f = len(history), len(forecast)
    last = float(history.iloc[-1])
    return _build_chart(
        [t.strftime(_X_FULL[frequency]) for t in stamps], [t.strftime(_X_SHORT[frequency]) for t in stamps],
        [
            {"key": "history", "label": "Historical", "cls": "line-history",
             "values": [float(v) for v in history.values] + [None] * f},
            {"key": "forecast", "label": "Forecast", "cls": "line-forecast",
             "values": [None] * (h - 1) + [last] + [float(v) for v in forecast.values], "hide_marker": h - 1},
        ],
        y_title="Units sold", zone={"start": h - 1, "label": "FORECAST"},
    )


def _backtest_chart(context: pd.Series, actual: pd.Series, predicted: pd.Series, frequency: str) -> dict:
    """Actual versus predicted units over the held-out periods."""
    stamps = [pd.Timestamp(d) for d in [*context.index, *actual.index]]
    c, k = len(context), len(actual)
    values_actual = [float(v) for v in context.values] + [float(v) for v in actual.values]
    values_pred = [None] * (c - 1) + [float(context.iloc[-1])] + [float(v) for v in predicted.values] if c else \
        [float(v) for v in predicted.values]
    return _build_chart(
        [t.strftime(_X_FULL[frequency]) for t in stamps], [t.strftime(_X_SHORT[frequency]) for t in stamps],
        [
            {"key": "actual", "label": "Actual", "cls": "line-history", "values": values_actual},
            {"key": "predicted", "label": "Predicted", "cls": "line-forecast", "values": values_pred,
             **({"hide_marker": c - 1} if c else {})},
        ],
        y_title="Units sold", zone={"start": max(c - 1, 0), "label": "HOLDOUT"},
    )


def _run_backtest(series: pd.Series, chosen: str, steps: int, frequency: str) -> dict:
    """Hold out the latest periods, forecast them with the chosen model, and compare."""
    min_train = 2 if chosen == "Naive" else minimum_training_size(frequency)
    holdout = min(steps, len(series) - min_train)
    if holdout < 2:
        return {"available": False, "reason": f"At least {min_train + 2} {frequency} periods are needed to compare predictions with actual results; found {len(series)}."}
    train, actual = series.iloc[:-holdout], series.iloc[-holdout:]
    result, _failed = forecast_all(train, holdout, frequency, [chosen])
    if chosen not in result.columns or len(result) != holdout:
        return {"available": False, "reason": f"{chosen} could not be evaluated on held-out {frequency} periods."}
    predicted = pd.Series(result[chosen].astype(float).to_numpy(), index=actual.index)
    errors = predicted - actual
    total_actual = float(actual.sum())
    wape = float(errors.abs().sum() / total_actual) if total_actual > 0 else None
    context = train.tail(min(holdout, 12))
    rows = [{
        "period": pd.Timestamp(d).strftime(_X_FULL[frequency]), "actual": float(actual[d]),
        "predicted": float(predicted[d]), "error": float(errors[d]),
    } for d in actual.index]
    return {
        "available": True, "holdout": holdout, "rows": rows,
        "mae": float(errors.abs().mean()), "wape": wape,
        "accuracy": None if wape is None else max(0.0, 1 - wape),
        "chart": _backtest_chart(context, actual, predicted, frequency),
    }


def _default_sales_dates(sales: pd.DataFrame, days: int = 30) -> tuple[str, str]:
    latest = pd.Timestamp(sales["date"].max()).normalize()
    start = latest - pd.Timedelta(days=days - 1)
    return start.strftime("%Y-%m-%d"), latest.strftime("%Y-%m-%d")


def dashboard_page(args=None) -> dict:
    plan, sales = _stock_plan()
    latest_date = sales["date"].max()
    latest_month = latest_date.to_period("M")
    current_month = sales[sales["date"].dt.to_period("M") == latest_month]
    prior_month = sales[sales["date"].dt.to_period("M") == latest_month - 1]
    month_revenue = float(current_month["total_revenue"].sum())
    prior_revenue = float(prior_month["total_revenue"].sum())
    revenue_change = (month_revenue - prior_revenue) / prior_revenue * 100 if prior_revenue else 0.0

    default_start, default_end = _default_sales_dates(sales, 30)
    start_date = str((args or {}).get("start_date", default_start)) or default_start
    end_date = str((args or {}).get("end_date", default_end)) or default_end
    try:
        daily, selected_sales = _sales_periods(sales, start_date, end_date, "daily")
    except (ValueError, KeyError):
        start_date, end_date = default_start, default_end
        daily, selected_sales = _sales_periods(sales, start_date, end_date, "daily")

    stocked = plan["on_hand"].notna()
    inventory_value = (
        float((plan.loc[stocked, "on_hand"] * plan.loc[stocked, "unit_price"]).sum())
        if stocked.any() else None
    )
    counts = _status_counts(plan)
    attention_rows = []
    for row in plan[plan["status"].isin(["Out of stock", "Low stock"])].head(5).itertuples():
        attention_rows.append({
            "sku": row.sku, "name": row.product_name, "category": row.category,
            "on_hand": int(row.on_hand) if pd.notna(row.on_hand) else "—",
            "status": row.status,
        })
    return {
        **counts, "inventory_value": inventory_value,
        "n_products": len(plan), "month_revenue": month_revenue,
        "month_name": latest_month.strftime("%B %Y"), "revenue_change": revenue_change,
        "data_through": latest_date, "chart": _line_chart(daily),
        "chart_frequency": "daily", "chart_start": start_date, "chart_end": end_date,
        "chart_transactions": int(len(selected_sales)), "attention_rows": attention_rows,
        "inventory_available": counts["n_stocked"] > 0,
    }


def _row_status_class(status: str) -> str:
    return {
        "In stock": "ok", "Low stock": "low",
        "Out of stock": "low", "Overstock": "over", "No stock data": "none",
    }.get(status, "none")


def inventory_page(args) -> dict:
    plan, _sales_frame = _stock_plan()
    query = str(args.get("q", "")).strip()
    category = str(args.get("category", "all"))
    status = str(args.get("status", "all"))
    if query:
        hit = plan["product_name"].str.contains(query, case=False, regex=False) | plan["sku"].str.contains(query, case=False, regex=False)
        plan = plan[hit]
    if category != "all":
        plan = plan[plan["category"] == category]
    if status != "all":
        plan = plan[plan["status"] == status]
    rows = []
    for r in plan.itertuples():
        rows.append({
            "sku": r.sku, "name": r.product_name, "category": r.category,
            "on_hand": int(r.on_hand) if pd.notna(r.on_hand) else "",
            "reorder_level": int(r.reorder_level) if pd.notna(r.reorder_level) else "",
            "unit_price": f"{float(r.unit_price):,.2f}",
            "unit_price_value": float(r.unit_price),
            "status": r.status, "status_class": _row_status_class(r.status),
            "source": "Manual" if r.source == "manual" else ("CSV" if r.source not in ["no stock record", ""] else "Not recorded"),
        })
    all_plan, _ = _stock_plan()
    counts = _status_counts(all_plan)
    return {
        **counts, "rows": rows, "q": query,
        "category": category, "status": status,
        "categories": ["all", *sorted(all_plan["category"].dropna().unique().tolist())],
        "statuses": ["all", "In stock", "Low stock", "Out of stock", "Overstock", "No stock data"],
        "total_rows": len(rows), "source": inventory_source_info(),
        "inventory_available": counts["n_stocked"] > 0,
    }


def add_inventory_item(form) -> list[str]:
    errors = []
    expected_digest = _file_digest(INVENTORY_CSV)
    name = str(form.get("product_name", "")).strip()
    category = str(form.get("category", "")).strip()
    if not name:
        errors.append("Product name is required.")
    if not category:
        errors.append("Category is required.")
    frame = _read_inventory()
    product_id = product_id_for(category, name) if name and category else ""
    if product_id and frame["sku"].astype(str).eq(product_id).any():
        errors.append("This product already has an inventory record. Use Edit instead.")
    try:
        on_hand = int(form.get("on_hand", "0"))
        if on_hand < 0: raise ValueError
    except (TypeError, ValueError):
        on_hand = 0
        errors.append("Quantity must be a whole number equal to or greater than zero.")
    try:
        reorder = int(form.get("reorder_level", "5"))
        if reorder < 0: raise ValueError
    except (TypeError, ValueError):
        reorder = 5
        errors.append("Reorder level must be a whole number equal to or greater than zero.")
    try:
        price = float(form.get("unit_price", "0"))
        if price < 0 or not np.isfinite(price): raise ValueError
    except (TypeError, ValueError):
        price = 0.0
        errors.append("Unit price must be a valid non-negative number.")
    if errors:
        return errors
    row = {
        "sku": product_id, "product_name": name, "category": category,
        "on_hand": on_hand, "reorder_level": reorder, "unit_price": round(price, 2),
        "source": "manual", "updated_at": _now_text(),
    }
    frame = pd.DataFrame([row], columns=INVENTORY_COLUMNS) if frame.empty else pd.concat(
        [frame, pd.DataFrame([row], columns=INVENTORY_COLUMNS)], ignore_index=True
    )
    try:
        _write_csv(INVENTORY_CSV, frame, INVENTORY_COLUMNS, expected_digest, check_conflict=True)
    except (RuntimeError, OSError, ValueError) as exc:
        return [str(exc)]
    return []


def update_inventory_item(form) -> list[str]:
    sku = str(form.get("sku", "")).strip()
    errors = []
    expected_digest = _file_digest(INVENTORY_CSV)
    try:
        on_hand = int(form.get("on_hand", ""))
        if on_hand < 0: raise ValueError
    except (TypeError, ValueError):
        return ["Quantity must be a whole number equal to or greater than zero."]
    try:
        reorder = int(form.get("reorder_level", ""))
        if reorder < 0: raise ValueError
    except (TypeError, ValueError):
        return ["Reorder level must be a whole number equal to or greater than zero."]
    frame = _read_inventory()
    match = frame["sku"] == sku
    if not match.any():
        # Allow a sales-catalog product without a stock row to receive its first quantity.
        name = str(form.get("product_name", "")).strip()
        category = str(form.get("category", "Uncategorized")).strip() or "Uncategorized"
        try:
            price = max(0.0, float(form.get("unit_price", "0") or 0))
        except (TypeError, ValueError):
            price = 0.0
        if not sku or not name:
            return ["The inventory item could not be found. Reload the page and try again."]
        if sku != product_id_for(category, name):
            return ["The Product ID does not match the product name and category. Reload the page and try again."]
        row = {"sku": sku, "product_name": name, "category": category,
               "on_hand": on_hand, "reorder_level": reorder, "unit_price": price,
               "source": "manual", "updated_at": _now_text()}
        frame = pd.DataFrame([row], columns=INVENTORY_COLUMNS) if frame.empty else pd.concat(
            [frame, pd.DataFrame([row], columns=INVENTORY_COLUMNS)], ignore_index=True
        )
    else:
        frame.loc[match, "on_hand"] = on_hand
        frame.loc[match, "reorder_level"] = reorder
        frame.loc[match, "source"] = "manual"
        frame.loc[match, "updated_at"] = _now_text()
    try:
        _write_csv(INVENTORY_CSV, frame, INVENTORY_COLUMNS, expected_digest, check_conflict=True)
    except (RuntimeError, OSError, ValueError) as exc:
        return [str(exc)]
    return errors



INVENTORY_META = DATA_DIR / "inventory_source.json"
INVENTORY_BACKUPS = DATA_DIR / "backups"
MAX_IMPORT_BYTES = 2_000_000
MAX_SHOWN_ERRORS = 10
IMPORT_ALIASES = {
    "product_id": "sku", "product": "product_name", "name": "product_name",
    "quantity": "on_hand", "qty": "on_hand", "stock": "on_hand", "stock_on_hand": "on_hand",
    "reorder": "reorder_level", "reorder_point": "reorder_level", "price": "unit_price",
}


def _read_meta() -> dict:
    try:
        return json.loads(INVENTORY_META.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _write_meta(meta: dict) -> None:
    try:
        INVENTORY_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    except OSError:
        pass  # Metadata is informational; the CSV remains the source of truth.


def inventory_source_info() -> dict:
    """Describe the separate inventory source, or report that none is connected."""
    inventory = _read_inventory()
    if not INVENTORY_CSV.exists() or inventory.empty:
        return {"connected": False, "records": 0}
    meta = _read_meta()
    counts = inventory["source"].value_counts().to_dict()
    stamps = inventory["updated_at"].replace("", pd.NA).dropna()
    return {
        "connected": True, "records": int(len(inventory)),
        "csv_rows": int(counts.get("csv", 0)), "manual_rows": int(counts.get("manual", 0)),
        "filename": meta.get("filename") or "", "imported_at": meta.get("imported_at") or "",
        "updated_at": str(stamps.max()) if not stamps.empty else "",
    }


def preview_inventory_import(upload) -> dict:
    """Validate an inventory CSV without changing the current inventory file.

    The file is a separate source from the sales CSV. Required columns are
    product_name, category, on_hand and reorder_level; sku and unit_price are
    optional. Nothing is saved until the user confirms the preview.
    """
    expected_digest = _file_digest(INVENTORY_CSV)
    filename = Path(str(getattr(upload, "filename", "") or "inventory.csv")).name

    def fail(errors: list[str]) -> dict:
        return {"errors": errors, "warnings": [], "frame": None, "filename": filename}

    data = upload.stream.read(MAX_IMPORT_BYTES + 1)
    if len(data) > MAX_IMPORT_BYTES:
        return fail(["The file is larger than 2 MB. Upload an inventory CSV with only the columns RetailCompass needs."])
    if not data.strip():
        return fail(["The uploaded file is empty."])
    try:
        raw = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False, encoding="utf-8-sig")
    except UnicodeDecodeError:
        return fail(["The file is not a UTF-8 CSV. Save it as CSV (UTF-8) and try again."])
    except Exception as exc:
        return fail([f"The uploaded file could not be read as CSV: {exc}"])

    raw.columns = [str(c).strip().lower().replace(" ", "_") for c in raw.columns]
    for alias, target in IMPORT_ALIASES.items():
        if alias in raw.columns and target not in raw.columns:
            raw = raw.rename(columns={alias: target})
    required = ["product_name", "category", "on_hand", "reorder_level"]
    missing = [c for c in required if c not in raw.columns]
    if missing:
        return fail(["Missing required columns: " + ", ".join(missing)
                     + ". Required: product_name, category, on_hand, reorder_level (sku and unit_price are optional)."])
    if raw.empty:
        return fail(["The uploaded CSV contains no inventory rows."])

    frame = raw.copy()
    for col in ("product_name", "category"):
        frame[col] = frame[col].astype(str).str.strip()
    errors: list[str] = []

    def row_no(index) -> int:
        return int(index) + 2  # header is row 1

    for index in frame.index[frame["product_name"].eq("")]:
        errors.append(f"Row {row_no(index)}: product_name is blank.")
    for index in frame.index[frame["category"].eq("")]:
        errors.append(f"Row {row_no(index)}: category is blank.")

    def whole_numbers(column: str, label: str) -> pd.Series:
        text = frame[column].astype(str).str.strip().str.replace(",", "", regex=False)
        numbers = pd.to_numeric(text, errors="coerce")
        bad = numbers.isna() | (numbers < 0) | ((numbers % 1) != 0)
        for index in frame.index[bad]:
            errors.append(f"Row {row_no(index)}: {label} must be a whole number of 0 or more (found '{frame.at[index, column]}').")
        return numbers

    frame["on_hand"] = whole_numbers("on_hand", "on_hand")
    frame["reorder_level"] = whole_numbers("reorder_level", "reorder_level")
    if "unit_price" in frame.columns:
        text = frame["unit_price"].astype(str).str.strip().str.replace(",", "", regex=False)
        price = pd.to_numeric(text.replace("", "0"), errors="coerce")
        for index in frame.index[price.isna() | (price < 0)]:
            errors.append(f"Row {row_no(index)}: unit_price must be a number of 0 or more (found '{frame.at[index, 'unit_price']}').")
        frame["unit_price"] = price
    else:
        frame["unit_price"] = 0.0

    derived = [product_id_for(c, n) for c, n in zip(frame["category"], frame["product_name"])]
    frame["derived_sku"] = derived
    if "sku" in frame.columns:
        given = frame["sku"].astype(str).str.strip()
        for index in frame.index[given.ne("") & given.ne(frame["derived_sku"])]:
            errors.append(f"Row {row_no(index)}: sku '{given[index]}' does not match its product_name and category. Remove the sku column or correct the row.")
    first_seen: dict[str, int] = {}
    for index, sku in frame["derived_sku"].items():
        if sku in first_seen:
            errors.append(f"Row {row_no(index)}: duplicate of row {row_no(first_seen[sku])} (same product_name and category).")
        else:
            first_seen[sku] = index
    if errors:
        shown = errors[:MAX_SHOWN_ERRORS]
        if len(errors) > MAX_SHOWN_ERRORS:
            shown.append(f"…and {len(errors) - MAX_SHOWN_ERRORS} more problem(s). Nothing was imported.")
        return fail(shown)

    frame["sku"] = frame["derived_sku"]
    frame["source"] = "csv"
    frame["updated_at"] = _now_text()
    frame = frame[INVENTORY_COLUMNS].copy()
    frame[["on_hand", "reorder_level"]] = frame[["on_hand", "reorder_level"]].astype(int)

    existing = _read_inventory()
    existing_ids = set(existing["sku"].astype(str))
    incoming_ids = set(frame["sku"].astype(str))
    catalog_ids = set(_catalog()["sku"].astype(str))
    warnings = []
    unmatched = frame.loc[~frame["sku"].isin(catalog_ids), "product_name"].tolist()
    if unmatched:
        sample = ", ".join(unmatched[:3]) + ("…" if len(unmatched) > 3 else "")
        warnings.append(f"{len(unmatched)} product(s) are not in the sales data ({sample}). They will be stocked, but have no sales history for demand comparison.")
    untouched = len(catalog_ids - incoming_ids - existing_ids)
    if untouched:
        warnings.append(f"{untouched} sales product(s) have no row in this file and will stay as “No stock data”.")

    merged = pd.concat([existing[~existing["sku"].astype(str).isin(incoming_ids)], frame], ignore_index=True)
    after_plan, _sales_frame = _stock_plan(merged)
    after = _status_counts(after_plan)
    status_of = dict(zip(after_plan["sku"], after_plan["status"]))
    preview_rows = []
    for record in frame.head(12).to_dict(orient="records"):
        status = status_of.get(record["sku"], "No stock data")
        preview_rows.append({**record, "status": status, "status_class": _row_status_class(status)})
    return {
        "errors": [], "warnings": warnings, "frame": frame, "filename": filename,
        "expected_digest": expected_digest,
        "summary": {"rows": len(frame), "added": len(incoming_ids - existing_ids),
                    "updated": len(incoming_ids & existing_ids), "after": after},
        "preview_rows": preview_rows,
    }


def apply_inventory_import(frame: pd.DataFrame, expected_digest: str | None, filename: str = "") -> list[str]:
    """Merge validated import rows by Product ID, preserving unrelated records."""
    existing = _read_inventory()
    incoming = frame.reindex(columns=INVENTORY_COLUMNS).copy()
    merged = pd.concat([existing[~existing["sku"].astype(str).isin(incoming["sku"].astype(str))], incoming], ignore_index=True)
    try:
        _write_csv(INVENTORY_CSV, merged, INVENTORY_COLUMNS, expected_digest, check_conflict=True)
    except (RuntimeError, OSError, ValueError) as exc:
        return [str(exc)]
    _write_meta({"filename": filename, "imported_at": _now_text(), "rows": int(len(incoming))})
    return []


def reset_inventory_source() -> list[str]:
    """Disconnect the inventory source and return to the 'no inventory data' state.

    The current file is moved to data/backups/ rather than deleted, so a mistaken
    reset can be recovered by hand.
    """
    if not INVENTORY_CSV.exists():
        return ["No inventory source is connected."]
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    try:
        INVENTORY_BACKUPS.mkdir(parents=True, exist_ok=True)
        with _csv_lock(INVENTORY_CSV):
            shutil.move(str(INVENTORY_CSV), str(INVENTORY_BACKUPS / f"inventory_snapshot_{stamp}.csv"))
            INVENTORY_CSV.with_suffix(INVENTORY_CSV.suffix + ".bak").unlink(missing_ok=True)
            INVENTORY_META.unlink(missing_ok=True)
    except (OSError, TimeoutError) as exc:
        return [f"The inventory source could not be removed: {exc}"]
    _clear_caches()
    return []


def products_page(args) -> dict:
    plan, _sales_frame = _stock_plan()
    query = str(args.get("q", "")).strip()
    category = str(args.get("category", "all"))
    if query:
        plan = plan[plan["product_name"].str.contains(query, case=False, regex=False) | plan["sku"].str.contains(query, case=False, regex=False)]
    if category != "all":
        plan = plan[plan["category"] == category]
    rows = []
    for r in plan.sort_values(["category", "product_name"]).itertuples():
        rows.append({
            "sku": r.sku, "name": r.product_name, "category": r.category,
            "price": f"{float(r.unit_price):,.2f}", "status": r.status,
            "status_class": _row_status_class(r.status),
            "historical_units": int(r.historical_units),
        })
    categories = sorted(_stock_plan()[0]["category"].dropna().unique().tolist())
    return {"rows": rows, "n_total": len(_stock_plan()[0]), "n_categories": len(categories),
            "categories": ["all", *categories], "category": category, "q": query}


def sales_page(args) -> dict:
    sales = _sales()
    default_start, default_end = _default_sales_dates(sales, 90)
    start_date = str(args.get("start_date", default_start)) or default_start
    end_date = str(args.get("end_date", default_end)) or default_end
    frequency = str(args.get("frequency", "daily"))
    if frequency not in {"daily", "weekly", "monthly"}:
        frequency = "daily"
    error = None
    try:
        totals, selected = _sales_periods(sales, start_date, end_date, frequency)
    except (ValueError, KeyError):
        error = "Choose a valid date range with the start date on or before the end date."
        start_date, end_date = default_start, default_end
        totals, selected = _sales_periods(sales, start_date, end_date, frequency)
    rows = [{
        "period": pd.Timestamp(date).strftime({"daily": "%d %b %Y", "weekly": "Week ending %d %b %Y", "monthly": "%B %Y"}[frequency]),
        "revenue": float(value), "revenue_text": f"₱{float(value):,.2f}",
    } for date, value in totals.items()]
    return {
        "rows": rows, "frequency": frequency, "start_date": start_date, "end_date": end_date,
        "chart": _line_chart(totals), "error": error,
        "total_revenue": float(selected["total_revenue"].sum()) if not selected.empty else 0.0,
        "total_units": int(selected["units_sold"].sum()) if not selected.empty else 0,
        "transactions": int(len(selected)), "period_count": len(totals),
        "period_revenue": float(totals.iloc[-1]) if not totals.empty else 0.0,
        "period_name": rows[-1]["period"] if rows else "No periods",
        "categories": int(selected["product_category"].nunique()) if not selected.empty else 0,
        "no_data": selected.empty,
    }


@lru_cache(maxsize=32)
def _cached_forecast(
    signature: tuple, frequency: str, steps: int, requested_model: str,
    active_models: tuple, category: str = "all",
) -> dict:
    sales = _sales()
    if category != "all":
        sales = sales.loc[sales["product_category"] == category].copy()
    if sales.empty:
        raise ValueError("No sales records are available for this category.")
    series = prepare_series(sales[["date", "units_sold"]], frequency)
    if len(series) < 2:
        raise ValueError("At least two complete time periods are required for a forecast.")
    ordered = []
    if requested_model in active_models:
        ordered.append(requested_model)
    ordered += [m for m in active_models if m not in ordered]
    # The two simple baselines are the final safe fallbacks.
    for fallback in ("Seasonal Naive", "Naive"):
        if fallback in MODEL_NAMES and fallback not in ordered:
            ordered.append(fallback)
    predictions = pd.DataFrame(index=pd.DatetimeIndex([]))
    failures = []
    chosen = None
    for candidate in ordered:
        # Avoid passing extremely short yearly/quarterly histories into models
        # whose training logic requires more observations than this dataset has.
        if candidate not in ("Naive", "Seasonal Naive") and len(series) < minimum_training_size(frequency):
            failures.append({"model": candidate, "error": f"Skipped: {frequency} forecasting needs at least {minimum_training_size(frequency)} training periods for this model; found {len(series)}."})
            continue
        result, failed = forecast_all(series, steps, frequency, [candidate])
        failures.extend(failed)
        if candidate in result.columns:
            predictions = result
            chosen = candidate
            break
    if chosen is None:
        details = "; ".join(f"{item['model']}: {item['error']}" for item in failures)
        raise RuntimeError("No configured model could produce a forecast. " + details)
    forecast_values = predictions[chosen].astype(float)
    forecast_total = float(forecast_values.sum())
    latest = sales["date"].max()
    recent_sales = sales[sales["date"] >= latest - pd.Timedelta(days=364)]
    product_keys = ["product_name", "product_category"]
    shares = recent_sales.groupby(product_keys)["units_sold"].sum()
    if shares.sum() <= 0:
        shares = sales.groupby(product_keys)["units_sold"].sum()
    shares = (shares / shares.sum()).sort_values(ascending=False)
    product_rows = [{
        "sku": product_id_for(category_name, name),
        "name": name, "category": str(category_name),
        "units": round(forecast_total * float(share), 1),
    } for (name, category_name), share in shares.items()]
    window = {"daily": 60, "weekly": 26, "monthly": 24, "yearly": 10}[frequency]
    chart = _forecast_chart(series.tail(window), forecast_values, frequency)
    try:
        backtest = _run_backtest(series, chosen, steps, frequency)
    except Exception as exc:  # the evaluation must never break the forecast itself
        backtest = {"available": False, "reason": f"Prediction check could not run: {exc}"}
    return {
        "forecast_total": forecast_total, "forecast_rows": [
            {"date": date.strftime({"daily": "%d %b %Y", "weekly": "Week of %d %b %Y", "monthly": "%B %Y", "yearly": "%Y"}[frequency]), "units": round(float(value), 1)}
            for date, value in forecast_values.items()
        ],
        "model_used": chosen, "model_failures": failures, "data_through": latest,
        "n_periods": len(series), "historical_total": float(series.tail(steps).sum()),
        "product_rows": product_rows, "chart": chart, "backtest": backtest,
    }


def _data_signature() -> tuple:
    return tuple(p.stat().st_mtime_ns if p.exists() else 0 for p in (SALES_CSV, INVENTORY_CSV, MODELS_CSV))


def model_registry() -> pd.DataFrame:
    if not MODELS_CSV.exists():
        defaults = [
            {"name": "Demand Forecast v3", "model_key": "ARIMA", "type": MODEL_TYPES["ARIMA"], "active": True, "created_at": "System default"},
            {"name": "Seasonal Naive", "model_key": "Seasonal Naive", "type": MODEL_TYPES["Seasonal Naive"], "active": True, "created_at": "System default"},
            {"name": "Naive Baseline", "model_key": "Naive", "type": MODEL_TYPES["Naive"], "active": True, "created_at": "System default"},
        ]
        _write_csv(MODELS_CSV, defaults, MODEL_COLUMNS)
    frame = pd.read_csv(MODELS_CSV).fillna("")
    for col in MODEL_COLUMNS:
        if col not in frame: frame[col] = ""
    frame["active"] = frame["active"].astype(str).str.lower().isin(["1", "true", "yes", "active"])
    return frame[MODEL_COLUMNS]


def save_models(frame: pd.DataFrame) -> None:
    _write_csv(MODELS_CSV, frame, MODEL_COLUMNS)


def projection_page() -> dict:
    models = model_registry()
    active_keys = models.loc[models["active"], "model_key"].tolist()
    return {
        "models": models.to_dict(orient="records"),
        "available_models": [(m, f"{m} — {MODEL_TYPES[m]}") for m in MODEL_NAMES if m not in models["model_key"].tolist()],
        "active_count": int(models["active"].sum()),
        "s": dashboard.SETTINGS,
        "selected_model": dashboard.SETTINGS.get("model", "ARIMA"),
        "system_healthy": bool(active_keys),
    }


def update_projection(form) -> list[str]:
    errors = []
    try:
        horizon = int(form.get("forecast_horizon", "90"))
        if horizon not in (30, 60, 90, 180): raise ValueError
    except (TypeError, ValueError):
        horizon = 90
        errors.append("Choose a forecast horizon of 30, 60, 90, or 180 days.")
    schedule = form.get("retraining_schedule", "Weekly")
    if schedule not in ("Daily", "Weekly", "Monthly"):
        errors.append("Choose a valid retraining schedule.")
    threshold = form.get("confidence_threshold", "85")
    if threshold not in ("80", "85", "90"):
        errors.append("Choose a confidence threshold of 80%, 85%, or 90%.")
    selected = form.get("model", "ARIMA")
    models = model_registry()
    active_keys = models.loc[models["active"], "model_key"].tolist()
    if selected not in active_keys:
        errors.append("The selected forecast model must be active in the model registry.")
    if not errors:
        dashboard.save_settings({
            "forecast_horizon": horizon,
            "retraining_schedule": schedule,
            "confidence_threshold": int(threshold),
            "model": selected,
        })
    return errors


def toggle_model(model_key: str) -> list[str]:
    frame = model_registry()
    match = frame["model_key"] == model_key
    if not match.any(): return ["The requested model was not found."]
    active_now = bool(frame.loc[match, "active"].iloc[0])
    if active_now and int(frame["active"].sum()) <= 1:
        return ["At least one model must remain active."]
    frame.loc[match, "active"] = not active_now
    if active_now and dashboard.SETTINGS.get("model") == model_key:
        next_model = frame.loc[frame["active"], "model_key"].iloc[0]
        dashboard.save_settings({"model": next_model})
    save_models(frame)
    return []


def add_model(form) -> list[str]:
    model_key = str(form.get("model_key", "")).strip()
    display_name = str(form.get("name", "")).strip()
    frame = model_registry()
    if model_key not in MODEL_NAMES:
        return ["Select one of the forecasting models supported by HorizonLab."]
    if model_key in frame["model_key"].tolist():
        return ["That forecasting model is already registered."]
    if not display_name:
        display_name = model_key
    row = {"name": display_name, "model_key": model_key, "type": MODEL_TYPES[model_key], "active": True, "created_at": _now_text()}
    frame = pd.concat([frame, pd.DataFrame([row])], ignore_index=True)
    save_models(frame)
    _clear_caches()
    return []


def users_page() -> dict:
    if not USERS_CSV.exists():
        # auth.py owns the first account creation; use its CSV accessor to create it.
        from auth import ensure_users_file
        ensure_users_file()
    try:
        users = pd.read_csv(USERS_CSV).fillna("")
    except (OSError, pd.errors.EmptyDataError):
        users = pd.DataFrame(columns=USER_COLUMNS)
    for col in USER_COLUMNS:
        if col not in users: users[col] = ""
    return {"users": users.drop(columns=["password_hash"], errors="ignore").to_dict(orient="records"),
            "active_count": int((users["status"] == "Active").sum()), "total_count": len(users)}


def add_user(form) -> list[str]:
    from auth import ensure_users_file
    ensure_users_file()
    username = str(form.get("username", "")).strip()
    name = str(form.get("name", "")).strip()
    email = str(form.get("email", "")).strip()
    role = str(form.get("role", "Inventory manager")).strip()
    password = str(form.get("password", ""))
    errors = []
    if not username or len(username) < 3: errors.append("Username must contain at least 3 characters.")
    if not name: errors.append("Name is required.")
    if not email or "@" not in email: errors.append("Enter a valid email address.")
    if role not in ("Administrator", "Inventory manager", "Sales analyst", "Operations"):
        errors.append("Choose a valid role.")
    if len(password) < 8: errors.append("Temporary password must contain at least 8 characters.")
    users = pd.read_csv(USERS_CSV).fillna("")
    if username and users["username"].str.casefold().eq(username.casefold()).any(): errors.append("That username is already registered.")
    if email and users["email"].str.casefold().eq(email.casefold()).any(): errors.append("That email address is already registered.")
    if errors: return errors
    row = {"username": username, "name": name, "email": email, "role": role,
           "password_hash": generate_password_hash(password), "status": "Active", "created_at": _now_text()}
    users = pd.concat([users, pd.DataFrame([row])], ignore_index=True)
    _write_csv(USERS_CSV, users, USER_COLUMNS)
    return []


def toggle_user(username: str, current_username: str) -> list[str]:
    from auth import ensure_users_file
    ensure_users_file()
    users = pd.read_csv(USERS_CSV).fillna("")
    match = users["username"].astype(str).str.casefold() == username.casefold()
    if not match.any(): return ["The user could not be found."]
    row = users.loc[match].iloc[0]
    if row["username"] == current_username:
        return ["You cannot deactivate the account you are currently using."]
    if row["role"] == "Administrator" and row["status"] == "Active" and int(((users["role"] == "Administrator") & (users["status"] == "Active")).sum()) <= 1:
        return ["At least one active administrator must remain."]
    users.loc[match, "status"] = "Inactive" if row["status"] == "Active" else "Active"
    _write_csv(USERS_CSV, users, USER_COLUMNS)
    return []


def export_inventory_csv() -> str:
    """Export only recorded stock rows using headers accepted by the importer."""
    import io
    inventory = _read_inventory()
    export = inventory.loc[inventory["on_hand"].notna() & inventory["reorder_level"].notna(), INVENTORY_COLUMNS].copy()
    buffer = io.StringIO()
    export.to_csv(buffer, index=False)
    return buffer.getvalue()


def export_sales_csv() -> str:
    import io
    sales = _sales()
    buffer = io.StringIO(); sales.to_csv(buffer, index=False)
    return buffer.getvalue()


def forecast_page(args) -> dict:
    frequency = str(args.get("frequency", "daily"))
    if frequency not in FREQUENCIES: frequency = "daily"
    meta = FREQUENCIES[frequency]
    steps = _arg_int(args, "horizon", meta["default"])
    if not 1 <= steps <= meta["max"]: steps = meta["default"]
    registry = model_registry()
    active_models = tuple(registry.loc[registry["active"], "model_key"].tolist())
    requested_model = str(args.get("model", dashboard.SETTINGS.get("model", "ARIMA")))
    if requested_model not in active_models:
        requested_model = active_models[0] if active_models else "Naive"
    sales = _sales()
    category = str(args.get("category", "all"))
    categories = sorted(sales["product_category"].dropna().unique().tolist())
    if category != "all" and category not in categories:
        category = "all"
    forecast_sales = sales if category == "all" else sales.loc[sales["product_category"] == category].copy()
    history = prepare_series(forecast_sales[["date", "units_sold"]], frequency)
    # Two annual observations cannot support a defensible multi-year demand forecast.
    # Preserve the minimum training history and leave the selected horizon
    # outside the training window, rather than extrapolating from too little data.
    minimum_periods = minimum_training_size(frequency) + steps
    if len(history) < minimum_periods:
        return {
            "not_enough_data": True, "frequency": frequency,
            "frequency_label": meta["label"], "unit": meta["unit"],
            "horizon": steps, "horizon_text": f"{steps} {meta['unit']}",
            "n_periods": len(history), "required_periods": minimum_periods,
            "history_year_range": f"{forecast_sales['date'].min().year}–{forecast_sales['date'].max().year}",
            "data_through": forecast_sales["date"].max(), "selected_model": requested_model,
            "active_models": list(active_models), "categories": ["all", *categories],
            "category": category, "model_failures": [], "forecast_rows": [],
            "product_rows": [], "chart": {"empty": True}, "backtest": {"available": False, "reason": ""},
        }
    signature = _data_signature()
    forecast = _cached_forecast(signature, frequency, steps, requested_model, active_models, category)
    product_rows = forecast["product_rows"]
    if category != "all": product_rows = [r for r in product_rows if r["category"] == category]
    unit = meta["unit"]
    return {
        **forecast, "frequency": frequency, "frequency_label": meta["label"],
        "unit": unit, "horizon": steps, "horizon_text": f"{steps} {unit}",
        "selected_model": requested_model, "active_models": list(active_models),
        "categories": ["all", *categories], "category": category,
        "product_rows": product_rows,
    }
