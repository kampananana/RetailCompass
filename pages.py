"""Data layer for Demand forecast, Inventory, Products and Settings.

Everything is derived from the same cached plan that powers the Overview
(dashboard.get_plan), so numbers match across pages and no model is re-fitted.
"""

from __future__ import annotations

import math
import re
from functools import lru_cache

import pandas as pd
from flask import url_for

from dashboard import (
    SETTINGS, AVATAR_CLASSES, _load_sales, _signature, get_plan, hash_stable, save_settings,
)

PER_PAGE = 8
HORIZONS = (7, 14, 30, 60, 90)
TIMEZONES = ["(GMT-08:00) Pacific Time", "(GMT-07:00) Mountain Time", "(GMT-06:00) Central Time",
             "(GMT-05:00) Eastern Time", "(GMT+00:00) UTC", "(GMT+08:00) Philippines / Singapore"]


# ---------------------------------------------------------------- helpers

@lru_cache(maxsize=2)
def _catalog(signature: tuple) -> pd.DataFrame:
    """Product information derived from historical sales records."""
    sales = _load_sales()

    price = sales.groupby("product_name")["unit_price"].mean().round(2)

    category = (
        sales.groupby("product_name")["product_category"]
        .agg(lambda s: s.mode().iloc[0])
    )

    historical_units = sales.groupby("product_name")["units_sold"].sum()

    frame = pd.DataFrame({
        "category": category,
        "price": price,
        "historical_units": historical_units
    }).reset_index().rename(columns={"product_name": "product"})

    # Relative sales activity based on historical units sold.
    percentile = frame["historical_units"].rank(pct=True)

    frame["sales_activity"] = "Moderate activity"
    frame.loc[percentile >= 0.67, "sales_activity"] = "High activity"
    frame.loc[percentile <= 0.33, "sales_activity"] = "Low activity"

    # Retain generated SKU codes temporarily for compatibility
    # with the existing Products and other pages.
    frame = frame.sort_values(["category", "product"])
    prefix = (
        frame["category"]
        .str.replace(r"[^A-Za-z]", "", regex=True)
        .str[:3]
        .str.upper()
    )

    frame["sku"] = (
        prefix + "-" +
        (frame.groupby("category").cumcount() + 1).astype(str).str.zfill(3)
    )

    return frame[
        ["product", "sku", "category", "price",
         "historical_units", "sales_activity"]
    ]


def _plan(horizon: int | None = None) -> tuple[dict, pd.DataFrame]:
    data = get_plan(horizon)

    plan = data["plan"].drop(
        columns=["category"], errors="ignore"
    ).merge(
        _catalog(_signature()),
        on="product",
        how="left"
    )

    return data, plan


def _int(value) -> str:
    return "—" if pd.isna(value) else f"{int(value):,}"


def _row(r) -> dict:
    return {
        "name": r.product, "sku": r.sku, "category": r.category,
        "letter": r.product[0].upper(),
        "avatar": AVATAR_CLASSES[hash_stable(r.category) % len(AVATAR_CLASSES)],
        "price": f"${r.price:,.2f}",
        "forecast": _int(r.forecast_30d),
    }


def _inventory_row(r) -> dict:
    activity_classes = {
        "High activity": "ok",
        "Moderate activity": "soon",
        "Low activity": "none"
    }

    return {
        "name": r.product,
        "category": r.category,
        "price": f"${r.price:,.2f}",
        "historical_units": _int(r.historical_units),
        "activity": r.sales_activity,
        "activity_class": activity_classes[r.sales_activity],
        "forecast": _int(r.forecast_30d)
    }

def _filter(plan: pd.DataFrame, q: str = "", category: str = "all") -> pd.DataFrame:
    if q:
        hit = plan["product"].str.contains(q, case=False, regex=False) | plan["sku"].str.contains(q, case=False, regex=False)
        plan = plan[hit]
    if category != "all":
        plan = plan[plan["category"] == category]
    return plan


def _paginate(frame: pd.DataFrame, args, endpoint: str) -> tuple[pd.DataFrame, dict]:
    keep = {k: v for k, v in args.items() if k != "page" and v}
    total = len(frame)
    pages = max(1, math.ceil(total / PER_PAGE))
    page = min(max(args.get("page", 1, type=int), 1), pages)
    chunk = frame.iloc[(page - 1) * PER_PAGE: page * PER_PAGE]
    link = lambda n: url_for(endpoint, **keep, page=n)
    window = range(max(1, page - 1), min(pages, max(page + 1, 3)) + 1)
    return chunk, {
        "page": page, "pages": pages, "total": total, "shown": len(chunk),
        "prev": link(page - 1) if page > 1 else None,
        "next": link(page + 1) if page < pages else None,
        "links": [{"n": n, "url": link(n), "active": n == page} for n in window],
    }


def _common_args(args) -> dict:
    return {
        "q": args.get("q", "").strip(),
        "category": args.get("category", "all"),
        "sort": args.get("sort", "urgent"),
    }


def _categories(plan: pd.DataFrame) -> list[tuple[str, str]]:
    return [("all", "All categories")] + [(c, c) for c in sorted(plan["category"].unique())]


# ------------------------------------------------------------ demand forecast
def demand_forecast_page(args) -> dict:
    data, plan = _plan()
    f = _common_args(args)
    view = _filter(plan, f["q"], f["category"]).sort_values("forecast_30d", ascending=False)
    chunk, pg = _paginate(view, args, "demand_forecast")

    change = data["change_pct"]
    trend = "flat" if abs(change) < 0.5 else ("up" if change > 0 else "down")
    by_cat = plan.groupby("category")["forecast_30d"].sum().sort_values(ascending=False)
    top_cat = by_cat.index[0]
    top_prod = plan[plan["category"] == top_cat].sort_values("forecast_30d", ascending=False).iloc[0]["product"]
    h = data["horizon"]
    insights = [
        {"title": f"Demand is trending {trend}" if trend != "flat" else "Demand is steady",
         "text": f"Sales are expected to {'rise' if change >= 0 else 'fall'} {abs(change):.1f}% over the next {h} days."},
        {"title": f"{top_cat} leads demand", "text": f"{top_prod} is the top forecasted product in this category."},
        {"title": "Treat as an estimate", "text": "Forecasts depend on historical sales patterns and may differ from actual demand."},
    ]
    rows = [_row(r) for r in chunk.itertuples()]
    return {**data, "f": f, "rows": rows, "pg": pg, "insights": insights,
            "categories": _categories(plan), "chart_months": 6, "n_products": len(plan)}


# ------------------------------------------------------------------ inventory

def inventory_page(args) -> dict:
    data, plan = _plan()

    q = args.get("q", "").strip()
    category = args.get("category", "all")
    sort = args.get("sort", "name")

    view = plan.copy()

    if q:
        view = view[
            view["product"].str.contains(q, case=False, regex=False)
        ]

    if category != "all":
        view = view[view["category"] == category]

    if sort == "sales_high":
        view = view.sort_values("historical_units", ascending=False)
    elif sort == "sales_low":
        view = view.sort_values("historical_units", ascending=True)
    elif sort == "forecast":
        view = view.sort_values("forecast_30d", ascending=False)
    else:
        sort = "name"
        view = view.sort_values("product")

    chunk, pg = _paginate(view, args, "inventory")

    notice = {
        "title": "Inventory data availability",
        "message": (
            "The current dataset contains historical sales records but "
            "does not include verified on-hand stock, on-order quantities, "
            "or supplier lead times. Actual stock status and reliable "
            "replenishment quantities cannot be determined."
        )
    }

    return {
        **data,
        "f": {
            "q": q,
            "category": category,
            "sort": sort
        },
        "rows": [
            _inventory_row(r)
            for r in chunk.itertuples()
        ],
        "pg": pg,
        "n_total": len(plan),
        "n_categories": plan["category"].nunique(),
        "categories": _categories(plan),
        "sort_options": [
            ("name", "Sort: Product name"),
            ("sales_high", "Sort: Highest historical sales"),
            ("sales_low", "Sort: Lowest historical sales"),
            ("forecast", "Sort: Highest demand estimate")
        ],
        "notice": notice
    }


# ------------------------------------------------------------------- products
def products_page(args) -> dict:
    data, plan = _plan()
    f = _common_args(args)
    view = _filter(plan, f["q"], f["category"]).sort_values(["category", "product"])
    chunk, pg = _paginate(view, args, "products")
    return {**data, "f": f, "rows": [_row(r) for r in chunk.itertuples()], "pg": pg,
            "n_categories": plan["category"].nunique(), "categories": _categories(plan)}


# ------------------------------------------------------------------- settings
def settings_page() -> dict:
    return {
        "s": SETTINGS,
        "horizons": HORIZONS,
        "timezones": TIMEZONES,
    }



def save_settings_form(form) -> list[str]:
    """Validate and save profile, forecast, theme, and notification preferences."""
    errors, new = [], {}
    new["store_name"] = form.get("store_name", "").strip()
    new["user_name"] = form.get("user_name", "").strip()
    if not new["store_name"]:
        errors.append("Store name is required.")
    if not new["user_name"]:
        errors.append("Store owner is required.")

    try:
        horizon_days = int(form.get("horizon_days", ""))
    except (ValueError, TypeError):
        horizon_days = None
    if horizon_days not in HORIZONS:
        errors.append("Pick a forecast horizon from the list.")
    else:
        new["horizon_days"] = horizon_days

    theme = form.get("theme", "light")
    if theme not in ("light", "dark"):
        errors.append("Choose a valid appearance.")
    else:
        new["theme"] = theme

    timezone = form.get("timezone", "(GMT+08:00) Philippines / Singapore")
    if timezone not in TIMEZONES:
        errors.append("Choose a valid timezone.")
    else:
        new["timezone"] = timezone

    new["contact_email"] = form.get("contact_email", "").strip()
    if new["contact_email"] and "@" not in new["contact_email"]:
        errors.append("Enter a valid contact email address.")

    schedule = form.get("retraining_schedule", "Weekly")
    if schedule not in ("Daily", "Weekly", "Monthly"):
        errors.append("Choose a valid retraining schedule.")
    else:
        new["retraining_schedule"] = schedule

    if not errors:
        save_settings(new)
    return errors
