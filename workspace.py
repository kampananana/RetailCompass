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


def ensure_inventory_file() -> None:
    """Do not create stock records from sales data; stock must be verified."""
    return None


def _read_inventory() -> pd.DataFrame:
    """Compatibility wrapper around the centralized inventory data loader."""
    ensure_inventory_file()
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
    is_sample = bool((inventory["source"] == "sample").any())
    return catalog, is_sample, sales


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


def _line_chart(series: pd.Series) -> dict:
    """SVG-ready chart coordinates with dates on X and sales on Y."""
    width, height = 820, 310
    left, right, top, bottom = 72, 22, 22, 56
    plot_w, plot_h = width - left - right, height - top - bottom
    if series.empty:
        return {"width": width, "height": height, "points": [], "polyline": "", "x_ticks": [], "y_ticks": []}
    values = [float(v) for v in series.values]
    y_max = max(max(values) * 1.12, 1.0)
    y_ticks = []
    for i in range(5):
        value = y_max * (4 - i) / 4
        y = top + plot_h * i / 4
        y_ticks.append({"y": round(y, 1), "label": f"₱{value:,.0f}"})
    points = []
    n = len(series)
    for i, (date, value) in enumerate(series.items()):
        x = left if n == 1 else left + plot_w * i / (n - 1)
        y = top + plot_h * (1 - float(value) / y_max)
        stamp = pd.Timestamp(date)
        label = stamp.strftime("%d %b %Y")
        points.append({"x": round(x, 1), "y": round(y, 1), "label": label, "value": float(value)})
    tick_count = min(6, n)
    tick_indices = sorted(set(round(i * (n - 1) / max(tick_count - 1, 1)) for i in range(tick_count)))
    x_ticks = []
    for i in tick_indices:
        date = pd.Timestamp(series.index[i])
        label = date.strftime("%d %b" if len(series) <= 45 else "%b %y")
        x_ticks.append({"x": points[i]["x"], "label": label})
    return {
        "width": width, "height": height, "points": points,
        "polyline": " ".join(f"{p['x']},{p['y']}" for p in points),
        "x_ticks": x_ticks, "y_ticks": y_ticks,
        "left": left, "right": width-right, "top": top, "bottom": top+plot_h,
    }


def _default_sales_dates(sales: pd.DataFrame, days: int = 30) -> tuple[str, str]:
    latest = pd.Timestamp(sales["date"].max()).normalize()
    start = latest - pd.Timedelta(days=days - 1)
    return start.strftime("%Y-%m-%d"), latest.strftime("%Y-%m-%d")


def dashboard_page(args=None) -> dict:
    plan, is_sample, sales = _stock_plan()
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
        **counts, "is_sample": is_sample, "inventory_value": inventory_value,
        "n_products": len(plan), "month_revenue": month_revenue,
        "month_name": latest_month.strftime("%B %Y"), "revenue_change": revenue_change,
        "data_through": latest_date, "chart": _line_chart(daily),
        "chart_frequency": "daily", "chart_start": start_date, "chart_end": end_date,
        "chart_transactions": int(len(selected_sales)), "attention_rows": attention_rows,
    }


def _row_status_class(status: str) -> str:
    return {
        "In stock": "ok", "Low stock": "low",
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
            "reorder_level": int(r.reorder_level) if pd.notna(r.reorder_level) else "",
            "unit_price": f"{float(r.unit_price):,.2f}",
            "unit_price_value": float(r.unit_price),
            "status": r.status, "status_class": _row_status_class(r.status),
            "source": "Manual" if r.source == "manual" else ("CSV" if r.source not in ["no stock record", ""] else "Not recorded"),
        })
    all_plan, _, _ = _stock_plan()
    counts = _status_counts(all_plan)
    return {
        **counts, "rows": rows, "is_sample": is_sample, "q": query,
        "category": category, "status": status,
        "categories": ["all", *sorted(all_plan["category"].dropna().unique().tolist())],
        "statuses": ["all", "In stock", "Low stock", "Out of stock", "Overstock", "No stock data"],
        "total_rows": len(rows),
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



def preview_inventory_import(upload) -> dict:
    """Validate an inventory CSV without changing the current inventory file."""
    expected_digest = _file_digest(INVENTORY_CSV)
    try:
        raw = pd.read_csv(upload.stream)
    except Exception as exc:
        return {"errors": [f"The uploaded file could not be read as CSV: {exc}"], "frame": None}
    raw.columns = [str(c).strip().lower().replace(" ", "_") for c in raw.columns]
    if "product_id" in raw.columns and "sku" not in raw.columns:
        raw = raw.rename(columns={"product_id": "sku"})
    required = {"sku", "product_name", "category", "on_hand", "reorder_level"}
    missing = sorted(required.difference(raw.columns))
    if missing:
        return {"errors": ["Missing required columns: " + ", ".join(missing)], "frame": None}

    frame = raw.copy()
    for col in ("sku", "product_name", "category"):
        frame[col] = frame[col].fillna("").astype(str).str.strip()
    if "unit_price" not in frame:
        frame["unit_price"] = 0
    frame["on_hand"] = pd.to_numeric(frame["on_hand"], errors="coerce")
    frame["reorder_level"] = pd.to_numeric(frame["reorder_level"], errors="coerce")
    frame["unit_price"] = pd.to_numeric(frame["unit_price"], errors="coerce")

    errors = []
    if frame.empty: errors.append("The uploaded CSV contains no inventory rows.")
    if frame["sku"].eq("").any(): errors.append("Product ID cannot be blank.")
    if frame["product_name"].eq("").any(): errors.append("Product name cannot be blank.")
    if frame["category"].eq("").any(): errors.append("Category cannot be blank.")
    if frame["sku"].duplicated().any(): errors.append("Duplicate Product IDs were found in the uploaded file.")
    for col, label in (("on_hand", "Quantity"), ("reorder_level", "Reorder level")):
        if frame[col].isna().any() or (frame[col] < 0).any() or ((frame[col] % 1) != 0).any():
            errors.append(f"{label} must contain whole numbers equal to or greater than zero.")
    if frame["unit_price"].isna().any() or (frame["unit_price"] < 0).any():
        errors.append("Unit price must contain valid non-negative numbers.")
    expected_ids = [product_id_for(c, n) for c, n in zip(frame["category"], frame["product_name"])]
    mismatch = frame["sku"].astype(str) != pd.Series(expected_ids, index=frame.index)
    if mismatch.any():
        bad = frame.loc[mismatch, "sku"].head(5).tolist()
        errors.append("Product ID does not match its Product name and Category for: " + ", ".join(bad))
    if errors:
        return {"errors": errors, "frame": None}

    frame["source"] = "csv"
    frame["updated_at"] = _now_text()
    frame = frame[INVENTORY_COLUMNS].copy()
    existing_ids = set(_read_inventory()["sku"].astype(str))
    incoming_ids = set(frame["sku"].astype(str))
    return {
        "errors": [], "frame": frame, "expected_digest": expected_digest,
        "summary": {"rows": len(frame), "added": len(incoming_ids - existing_ids),
                    "updated": len(incoming_ids & existing_ids)},
        "preview_rows": frame.head(12).to_dict(orient="records"),
    }


def apply_inventory_import(frame: pd.DataFrame, expected_digest: str | None) -> list[str]:
    """Merge validated import rows by Product ID, preserving unrelated records."""
    existing = _read_inventory()
    incoming = frame.reindex(columns=INVENTORY_COLUMNS).copy()
    merged = pd.concat([existing[~existing["sku"].astype(str).isin(incoming["sku"].astype(str))], incoming], ignore_index=True)
    try:
        _write_csv(INVENTORY_CSV, merged, INVENTORY_COLUMNS, expected_digest, check_conflict=True)
    except (RuntimeError, OSError, ValueError) as exc:
        return [str(exc)]
    return []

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
            "product_rows": [], "chart_points": [],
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
        "product_rows": product_rows, "is_demo_stock": bool((_read_inventory()["source"] == "sample").any()),
    }
