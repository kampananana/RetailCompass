"""CSV-backed operational pages for RetailCompass / HorizonLab.

The forecasting engine remains in lab/forecasting.py. This module only adapts
that engine and the retail sales CSV to the IMSupport-style workspace screens.
No database or frontend framework is used.
"""
from __future__ import annotations

import math
import os
import time
import uuid
import hashlib
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from werkzeug.security import generate_password_hash

import dashboard
from data_layer import load_sales
from lab.forecasting import MODEL_NAMES, forecast_all, minimum_training_size, prepare_series

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
SALES_CSV = DATA_DIR / "retail-daily-sales.csv"
DEMO_DATA_DIR = DATA_DIR / "demo_data"
INVENTORY_CSV = DEMO_DATA_DIR / "inventory_demo.csv"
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


def _sales() -> pd.DataFrame:
    # All pages use exactly the same parser and cleaning rules.
    return load_sales()


def _catalog(sales: pd.DataFrame | None = None) -> pd.DataFrame:
    sales = sales if sales is not None else _sales()
    grouped = sales.groupby("product_name", as_index=False).agg(
        category=("product_category", lambda values: values.mode().iloc[0]),
        unit_price=("unit_price", "mean"),
        historical_units=("units_sold", "sum"),
    )
    grouped = grouped.sort_values(["category", "product_name"]).reset_index(drop=True)
    # Stable shared product key derived from the source product/category pair.
    grouped["sku"] = grouped.apply(
        lambda r: "PRD-" + hashlib.sha1(
            (str(r["category"]).casefold() + "|" + str(r["product_name"]).casefold()).encode("utf-8")
        ).hexdigest()[:10].upper(), axis=1
    )
    return grouped[["sku", "product_name", "category", "unit_price", "historical_units"]]


def _now_text() -> str:
    return datetime.now().astimezone().strftime("%Y-%m-%d %H:%M")


def _arg_int(args, key: str, default: int) -> int:
    try:
        return int(args.get(key, default))
    except (TypeError, ValueError):
        return default


def ensure_inventory_file() -> None:
    """Keep presentation-only synthetic inventory in its own clearly named CSV."""
    if INVENTORY_CSV.exists():
        return
    sales = _sales()
    catalog = _catalog(sales)
    rows = []
    for i, product in enumerate(catalog.itertuples(index=False)):
        # Deterministic synthetic quantities for a clearly labelled demonstration.
        quantity = [148, 42, 86, 320, 18, 0, 63, 11][i % 8] + (i // 8) * 3
        reorder = [35, 50, 25, 60, 20, 15, 30, 18][i % 8]
        rows.append({
            "sku": product.sku, "product_name": product.product_name,
            "category": product.category, "on_hand": quantity,
            "reorder_level": reorder, "unit_price": round(float(product.unit_price), 2),
            "source": "synthetic_demo", "updated_at": "DEMO DATA — not actual stock",
        })
    INVENTORY_CSV.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=INVENTORY_COLUMNS).to_csv(INVENTORY_CSV, index=False)


def _read_inventory() -> pd.DataFrame:
    ensure_inventory_file()
    try:
        frame = pd.read_csv(INVENTORY_CSV).fillna("") if INVENTORY_CSV.exists() else pd.DataFrame(columns=INVENTORY_COLUMNS)
    except (OSError, pd.errors.EmptyDataError):
        frame = pd.DataFrame(columns=INVENTORY_COLUMNS)
    for col in INVENTORY_COLUMNS:
        if col not in frame:
            frame[col] = ""
    frame["on_hand"] = pd.to_numeric(frame["on_hand"], errors="coerce")
    frame["reorder_level"] = pd.to_numeric(frame["reorder_level"], errors="coerce")
    frame["unit_price"] = pd.to_numeric(frame["unit_price"], errors="coerce").fillna(0).clip(lower=0)
    frame["sku"] = frame["sku"].astype(str)
    frame["product_name"] = frame["product_name"].astype(str)
    frame["category"] = frame["category"].replace("", "Uncategorized")
    frame["source"] = frame["source"].replace("", "manual")
    return frame[INVENTORY_COLUMNS]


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


def _write_csv(path: Path, rows: list[dict] | pd.DataFrame, columns: list[str]) -> None:
    frame = rows.copy() if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows, columns=columns)
    frame = frame.reindex(columns=columns)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _csv_lock(path):
        if path.exists():
            backup = path.with_suffix(path.suffix + ".bak")
            backup.write_bytes(path.read_bytes())
        temp = path.with_name(path.name + f".{uuid.uuid4().hex}.tmp")
        try:
            frame.to_csv(temp, index=False)
            # Re-read before replacement to catch malformed output.
            pd.read_csv(temp)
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


def _stock_plan() -> tuple[pd.DataFrame, bool, pd.DataFrame]:
    sales = _sales()
    catalog = _catalog(sales)
    inventory = _read_inventory()
    # Keep products that were manually added even when they have no sales history.
    catalog = catalog.merge(inventory, on=["sku", "product_name", "category"], how="outer", suffixes=("", "_stock"))
    if "unit_price_stock" in catalog:
        catalog["unit_price"] = catalog["unit_price_stock"].where(catalog["unit_price_stock"] > 0, catalog["unit_price"])
        catalog = catalog.drop(columns=["unit_price_stock"])
    catalog["unit_price"] = pd.to_numeric(catalog["unit_price"], errors="coerce").fillna(0)
    catalog["historical_units"] = pd.to_numeric(catalog["historical_units"], errors="coerce").fillna(0)
    catalog["on_hand"] = pd.to_numeric(catalog["on_hand"], errors="coerce")
    catalog["reorder_level"] = pd.to_numeric(catalog["reorder_level"], errors="coerce").fillna(0)
    catalog["source"] = catalog["source"].fillna("no stock record")

    recent_start = sales["date"].max() - pd.Timedelta(days=89)
    recent_units = sales[sales["date"] >= recent_start].groupby("product_name")["units_sold"].sum()
    catalog["daily_demand"] = catalog["product_name"].map(recent_units).fillna(0) / 90
    catalog["daily_demand"] = catalog["daily_demand"].clip(lower=0)

    # Reorder level is an explicit inventory input, not an inferred stock fact.

    def classify(row) -> str:
        if pd.isna(row.on_hand):
            return "No stock data"
        if row.on_hand <= 0:
            return "Out of stock"
        if pd.isna(row.reorder_level):
            return "No stock data"
        if row.on_hand <= row.reorder_level:
            return "Low stock"
        if row.daily_demand > 0 and row.on_hand > row.daily_demand * dashboard.SETTINGS.get("overstock_days", 90):
            return "Overstock"
        return "In stock"

    catalog["status"] = catalog.apply(classify, axis=1)
    urgency = {"Out of stock": 0, "Low stock": 1, "Reorder soon": 2, "Overstock": 3, "No stock data": 4, "In stock": 5}
    catalog["urgency"] = catalog["status"].map(urgency).fillna(9)
    catalog = catalog.sort_values(["urgency", "product_name"]).reset_index(drop=True)
    is_sample = bool(inventory["source"].astype(str).str.contains("demo|sample", case=False).any())
    return catalog, is_sample, sales


def _status_counts(plan: pd.DataFrame) -> dict:
    counts = plan["status"].value_counts().to_dict()
    total = int(plan["on_hand"].notna().sum())
    healthy = int(counts.get("In stock", 0))
    attention = int(counts.get("Out of stock", 0) + counts.get("Low stock", 0) + counts.get("Reorder soon", 0))
    return {
        "n_total": len(plan),
        "n_stocked": total,
        "n_healthy": healthy,
        "n_low": int(counts.get("Low stock", 0)),
        "n_soon": int(counts.get("Reorder soon", 0)),
        "n_out": int(counts.get("Out of stock", 0)),
        "n_over": int(counts.get("Overstock", 0)),
        "n_no_data": int(counts.get("No stock data", 0)),
        "n_attention": attention,
        "healthy_pct": round(healthy / total * 100) if total else 0,
    }


def _svg_line_chart(history: pd.Series, forecast: pd.Series, unit_label: str = "Units") -> dict:
    """Compact SVG line chart with a shared history/forecast transition."""
    history = history.tail(12).astype(float)
    forecast = forecast.astype(float)
    combined = pd.concat([history, forecast])
    width, height = 900, 320
    left, right, top, bottom = 76, 18, 22, 58
    plot_w, plot_h = width - left - right, height - top - bottom
    max_value = max(float(combined.max()) if len(combined) else 1, 1)
    step = 10 ** math.floor(math.log10(max_value / 4))
    step *= next((m for m in (1, 2, 2.5, 5, 10) if max_value / 4 <= m * step), 10)
    ymax = max(step, math.ceil(max_value / step) * step)
    values = combined.tolist()
    x = lambda i: left + plot_w * i / max(len(values) - 1, 1)
    y = lambda v: top + plot_h * (1 - float(v) / ymax)
    hist_points = [(x(i), y(v)) for i, v in enumerate(history.tolist())]
    fc_points = [(x(len(history)-1), y(history.iloc[-1]))] + [(x(len(history)+i), y(v)) for i, v in enumerate(forecast.tolist())]
    path = lambda pts: " ".join((f"M{pts[0][0]:.1f},{pts[0][1]:.1f}" if i == 0 else f"L{pt[0]:.1f},{pt[1]:.1f}") for i, pt in enumerate(pts)) if pts else ""
    all_dates = list(history.index) + list(forecast.index)
    labels = [{"x": round(x(i), 1), "text": pd.Timestamp(dt).strftime("%b '%y"), "date": pd.Timestamp(dt).strftime("%d %b %Y")} for i, dt in enumerate(all_dates)]
    def tick(v):
        if unit_label.lower().startswith("sales"):
            if v >= 1_000_000: return f"₱{v/1_000_000:g}M"
            if v >= 1_000: return f"₱{v/1_000:g}K"
            return f"₱{v:,.0f}"
        return f"{v:,.0f}"
    ticks = [{"y": round(y(step*i), 1), "text": tick(step*i)} for i in range(5) if step*i <= ymax]
    return {"width": width, "height": height, "left": left, "right": width-right,
            "top": top, "bottom": top+plot_h, "hist_path": path(hist_points),
            "fc_path": path(fc_points), "split_x": round(x(len(history)-1), 1),
            "labels": labels, "ticks": ticks, "unit_label": unit_label,
            "history_points": [{"x": round(pt[0],1), "y": round(pt[1],1), "value": (f"₱{val:,.0f}" if unit_label.lower().startswith("sales") else f"{val:,.1f}"), "date": labels[i]["date"]} for i,(pt,val) in enumerate(zip(hist_points, history.tolist()))],
            "forecast_points": [{"x": round(pt[0],1), "y": round(pt[1],1), "value": (f"₱{val:,.0f}" if unit_label.lower().startswith("sales") else f"{val:,.1f}"), "date": labels[len(history)+i-1]["date"] if i else labels[len(history)-1]["date"]} for i,(pt,val) in enumerate(zip(fc_points, [float(history.iloc[-1])] + forecast.tolist()))]}


def _monthly_revenue_forecast(sales: pd.DataFrame, steps: int = 3) -> tuple[pd.Series, str]:
    monthly = sales.assign(period=sales["date"].dt.to_period("M")).groupby("period")["total_revenue"].sum()
    series = pd.Series(monthly.to_numpy(dtype=float), index=monthly.index.to_timestamp())
    model = str(dashboard.SETTINGS.get("model", "ARIMA"))
    active = model_registry() if MODELS_CSV.exists() else pd.DataFrame()
    active_keys = active.loc[active["active"], "model_key"].tolist() if not active.empty else [model, "Seasonal Naive", "Naive"]
    candidates = [model] + [m for m in active_keys if m != model] + ["Seasonal Naive", "Naive"]
    for candidate in dict.fromkeys(candidates):
        result, _ = forecast_all(series, steps, "monthly", [candidate])
        if candidate in result.columns:
            return result[candidate].astype(float), candidate
    raise RuntimeError("No available model could generate the Overview revenue forecast.")


def dashboard_page() -> dict:
    plan, is_sample, sales = _stock_plan()
    latest_date = sales["date"].max()
    latest_month = latest_date.to_period("M")
    current_month = sales[sales["date"].dt.to_period("M") == latest_month]
    prior_month = sales[sales["date"].dt.to_period("M") == latest_month - 1]
    month_revenue = float(current_month["total_revenue"].sum())
    prior_revenue = float(prior_month["total_revenue"].sum())
    revenue_change = (month_revenue - prior_revenue) / prior_revenue * 100 if prior_revenue else 0.0
    inventory_value = float((plan["on_hand"].fillna(0) * plan["unit_price"].fillna(0)).sum())
    monthly = sales.assign(period=sales["date"].dt.to_period("M")).groupby("period")["total_revenue"].sum()
    history = pd.Series(monthly.to_numpy(dtype=float), index=monthly.index.to_timestamp()).tail(12)
    revenue_forecast, forecast_model = _monthly_revenue_forecast(sales, 3)
    chart = _svg_line_chart(history, revenue_forecast, "Sales (PHP)")
    counts = _status_counts(plan)
    attention_rows = []
    for row in plan[plan["status"].isin(["Out of stock", "Low stock", "Reorder soon"])].head(5).itertuples():
        attention_rows.append({
            "sku": row.sku, "name": row.product_name, "category": row.category,
            "on_hand": int(row.on_hand) if pd.notna(row.on_hand) else "—",
            "status": row.status,
        })
    return {
        **counts,
        "is_sample": is_sample,
        "inventory_value": inventory_value,
        "n_products": len(plan),
        "month_revenue": month_revenue,
        "month_name": latest_month.strftime("%B %Y"),
        "revenue_change": revenue_change,
        "data_through": latest_date,
        "chart": chart,
        "forecast_model": forecast_model,
        "forecast_horizon": "3 months",
        "attention_rows": attention_rows,
    }


def _row_status_class(status: str) -> str:
    return {
        "In stock": "ok", "Low stock": "low", "Reorder soon": "soon",
        "Out of stock": "low", "Overstock": "over", "No stock data": "none",
    }.get(status, "none")


def inventory_page(args) -> dict:
    plan, is_sample, _sales_frame = _stock_plan()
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
            "reorder_level": int(r.reorder_level), "unit_price": f"{float(r.unit_price):,.2f}",
            "status": r.status, "status_class": _row_status_class(r.status),
            "source": "Synthetic demo" if "demo" in str(r.source).casefold() else ("Manual" if r.source == "manual" else ("CSV" if r.source not in ["no stock record", ""] else "Not recorded")),
        })
    all_plan, _, _ = _stock_plan()
    counts = _status_counts(all_plan)
    return {
        **counts, "rows": rows, "is_sample": is_sample, "q": query,
        "category": category, "status": status,
        "categories": ["all", *sorted(all_plan["category"].dropna().unique().tolist())],
        "statuses": ["all", "In stock", "Low stock", "Reorder soon", "Out of stock", "Overstock", "No stock data"],
        "total_rows": len(rows),
        "undo_available": INVENTORY_CSV.with_suffix(INVENTORY_CSV.suffix + ".bak").exists(),
    }


def add_inventory_item(form) -> list[str]:
    errors = []
    name = str(form.get("product_name", "")).strip()
    category = str(form.get("category", "")).strip()
    if not name:
        errors.append("Product name is required.")
    if not category:
        errors.append("Category is required.")
    frame = _read_inventory()
    if name and frame["product_name"].str.casefold().eq(name.casefold()).any():
        errors.append("An inventory item with that product name already exists.")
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
    numeric = pd.to_numeric(frame["sku"].str.extract(r"(\d+)$")[0], errors="coerce").dropna()
    next_number = int(numeric.max()) + 1 if not numeric.empty else 1
    row = {
        "sku": f"RC-{next_number:04d}", "product_name": name, "category": category,
        "on_hand": on_hand, "reorder_level": reorder, "unit_price": round(price, 2),
        "source": "manual", "updated_at": _now_text(),
    }
    frame = pd.concat([frame, pd.DataFrame([row])], ignore_index=True)
    _write_csv(INVENTORY_CSV, frame, INVENTORY_COLUMNS)
    return []


def undo_inventory_change() -> list[str]:
    """Undo the most recent inventory CSV write using its pre-write backup."""
    backup = INVENTORY_CSV.with_suffix(INVENTORY_CSV.suffix + ".bak")
    if not backup.exists():
        return ["There is no previous inventory change to undo."]
    try:
        with _csv_lock(INVENTORY_CSV):
            restored = pd.read_csv(backup)
            missing = set(INVENTORY_COLUMNS).difference(restored.columns)
            if missing:
                return ["The inventory backup is invalid and cannot be restored."]
            temp = INVENTORY_CSV.with_name(INVENTORY_CSV.name + f".{uuid.uuid4().hex}.tmp")
            restored[INVENTORY_COLUMNS].to_csv(temp, index=False)
            pd.read_csv(temp)
            os.replace(temp, INVENTORY_CSV)
            backup.unlink(missing_ok=True)
        _clear_caches()
        return []
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        return [f"Undo could not be completed: {exc}"]


def update_inventory_item(form) -> list[str]:
    sku = str(form.get("sku", "")).strip()
    errors = []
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
        row = {"sku": sku, "product_name": name, "category": category,
               "on_hand": on_hand, "reorder_level": reorder, "unit_price": price,
               "source": "manual", "updated_at": _now_text()}
        frame = pd.concat([frame, pd.DataFrame([row])], ignore_index=True)
    else:
        frame.loc[match, "on_hand"] = on_hand
        frame.loc[match, "reorder_level"] = reorder
        frame.loc[match, "source"] = "manual"
        frame.loc[match, "updated_at"] = _now_text()
    _write_csv(INVENTORY_CSV, frame, INVENTORY_COLUMNS)
    return errors


def products_page(args) -> dict:
    plan, is_sample, _sales_frame = _stock_plan()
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
            "categories": ["all", *categories], "category": category, "q": query, "is_sample": is_sample}


def sales_page(args) -> dict:
    sales = _sales()
    months = _arg_int(args, "months", 8)
    if months not in (3, 6, 8, 12, 24): months = 8
    sales["period"] = sales["date"].dt.to_period("M")
    grouped = sales.groupby("period").agg(revenue=("total_revenue", "sum"), units=("units_sold", "sum"), orders=("store_id", "count")).tail(months)
    max_revenue = max(float(grouped["revenue"].max()), 1)
    rows = [{
        "period": p.strftime("%B %Y"), "revenue": float(r.revenue),
        "revenue_text": f"₱{float(r.revenue):,.2f}", "units": int(r.units),
        "transactions": int(r.orders), "height": max(5, round(float(r.revenue) / max_revenue * 100)),
    } for p, r in grouped.iterrows()]
    latest = grouped.iloc[-1]
    latest_period = grouped.index[-1]
    return {
        "rows": rows, "months": months, "total_revenue": float(grouped["revenue"].sum()),
        "total_units": int(grouped["units"].sum()), "period_revenue": float(latest.revenue),
        "period_name": latest_period.strftime("%B %Y"), "transactions": int(grouped["orders"].sum()),
        "categories": int(sales["product_category"].nunique()),
    }


@lru_cache(maxsize=32)
def _cached_forecast(signature: tuple, frequency: str, steps: int, requested_model: str, active_models: tuple) -> dict:
    sales = _sales()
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
    shares = recent_sales.groupby("product_name")["units_sold"].sum()
    if shares.sum() <= 0:
        shares = sales.groupby("product_name")["units_sold"].sum()
    shares = (shares / shares.sum()).sort_values(ascending=False)
    product_categories = sales.groupby("product_name")["product_category"].agg(lambda x: x.mode().iloc[0])
    product_rows = [{
        "name": name, "category": str(product_categories.get(name, "Uncategorized")),
        "units": round(forecast_total * float(share), 1),
    } for name, share in shares.items()]
    hist = series.tail(min(12, len(series)))
    points = []
    all_values = list(hist.to_numpy(dtype=float)) + list(forecast_values.to_numpy(dtype=float))
    ceiling = max(max(all_values), 1.0)
    for date, value in hist.items():
        label = date.strftime({"daily": "%b %d", "weekly": "%b %d", "monthly": "%b %y", "yearly": "%Y"}[frequency])
        points.append({"label": label, "value": round(float(value), 1), "height": max(3, round(float(value) / ceiling * 100)), "kind": "history"})
    for date, value in forecast_values.items():
        label = date.strftime({"daily": "%b %d", "weekly": "%b %d", "monthly": "%b %y", "yearly": "%Y"}[frequency])
        points.append({"label": label, "value": round(float(value), 1), "height": max(3, round(float(value) / ceiling * 100)), "kind": "forecast"})
    return {
        "forecast_total": forecast_total, "forecast_rows": [
            {"date": date.strftime({"daily": "%d %b %Y", "weekly": "Week of %d %b %Y", "monthly": "%B %Y", "yearly": "%Y"}[frequency]), "units": round(float(value), 1)}
            for date, value in forecast_values.items()
        ],
        "model_used": chosen, "model_failures": failures, "data_through": latest,
        "n_periods": len(series), "historical_total": float(series.tail(steps).sum()),
        "product_rows": product_rows, "chart_points": points,
        "line_chart": _svg_line_chart(hist, forecast_values, "Units sold"),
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
    import io
    plan, _sample, _sales_frame = _stock_plan()
    export = plan[["sku", "product_name", "category", "on_hand", "reorder_level", "unit_price", "status", "source"]].copy()
    export = export.rename(columns={"product_name": "Product", "sku": "SKU", "category": "Category", "on_hand": "Quantity", "reorder_level": "Reorder level", "unit_price": "Unit price", "status": "Status", "source": "Source"})
    buffer = io.StringIO(); export.to_csv(buffer, index=False)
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
    signature = _data_signature()
    forecast = _cached_forecast(signature, frequency, steps, requested_model, active_models)
    category = str(args.get("category", "all"))
    product_rows = forecast["product_rows"]
    if category != "all": product_rows = [r for r in product_rows if r["category"] == category]
    sales = _sales()
    categories = sorted(sales["product_category"].dropna().unique().tolist())
    unit = meta["unit"]
    return {
        **forecast, "frequency": frequency, "frequency_label": meta["label"],
        "unit": unit, "horizon": steps, "horizon_text": f"{steps} {unit}",
        "selected_model": requested_model, "active_models": list(active_models),
        "categories": ["all", *categories], "category": category,
        "product_rows": product_rows, "is_demo_stock": bool(_read_inventory()["source"].astype(str).str.contains("demo|sample", case=False).any()),
    }
