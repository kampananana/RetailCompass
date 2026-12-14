"""Single source of truth for retail CSV loading and normalization."""
from __future__ import annotations
from pathlib import Path
import hashlib
import pandas as pd

ROOT = Path(__file__).resolve().parent
SALES_CSV = ROOT / "data" / "retail-daily-sales.csv"
INVENTORY_CSV = ROOT / "data" / "inventory_snapshot.csv"
INVENTORY_COLUMNS = [
    "sku", "product_name", "category", "on_hand", "reorder_level",
    "unit_price", "source", "updated_at",
]
REQUIRED_SALES_COLUMNS = {
    "date", "product_name", "product_category", "units_sold", "unit_price"
}


def product_id_for(category: object, product_name: object) -> str:
    """Stable shared Product ID derived from normalized category and name."""
    category_text = str(category or "Uncategorized").strip().casefold()
    name_text = str(product_name or "Unspecified product").strip().casefold()
    digest = hashlib.sha1((category_text + "|" + name_text).encode("utf-8")).hexdigest()[:10].upper()
    return "PRD-" + digest


def load_sales(path: Path = SALES_CSV) -> pd.DataFrame:
    """Load and normalize sales once for every application page.

    Invalid rows are excluded from analytics; original CSV is never modified.
    Missing revenue is calculated from units_sold * unit_price.
    """
    if not path.exists():
        raise FileNotFoundError(f"Sales CSV not found: {path}")
    raw = pd.read_csv(path)
    missing = REQUIRED_SALES_COLUMNS.difference(raw.columns)
    if missing:
        raise ValueError("Sales CSV is missing required columns: " + ", ".join(sorted(missing)))
    data = raw.copy()
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    for col in ("units_sold", "unit_price", "total_revenue", "discount_pct"):
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")
    data["product_name"] = data["product_name"].fillna("Unspecified product").astype(str).str.strip()
    data["product_category"] = data["product_category"].fillna("Uncategorized").astype(str).str.strip()
    data = data.dropna(subset=["date", "units_sold", "unit_price"])
    data = data[(data["units_sold"] >= 0) & (data["unit_price"] >= 0)].copy()
    if "total_revenue" not in data.columns:
        data["total_revenue"] = data["units_sold"] * data["unit_price"]
    else:
        data["total_revenue"] = data["total_revenue"].fillna(data["units_sold"] * data["unit_price"])
    data["product_id"] = [
        product_id_for(category, name)
        for category, name in zip(data["product_category"], data["product_name"])
    ]
    return data.sort_values("date").reset_index(drop=True)


def sales_by_day(data: pd.DataFrame | None = None, fill_missing: bool = True) -> pd.DataFrame:
    """Daily sales totals. Missing dates are consistently treated as zero."""
    frame = data if data is not None else load_sales()
    daily = frame.groupby("date", as_index=True)["total_revenue"].sum().sort_index()
    if fill_missing and not daily.empty:
        daily = daily.asfreq("D", fill_value=0)
    return daily.rename("sales").rename_axis("date").reset_index()


def load_inventory(path: Path = INVENTORY_CSV) -> pd.DataFrame:
    """Load verified stock records with shared type and missing-value rules.

    An absent file means stock is unknown, not zero. Missing quantities and
    reorder levels remain NaN so the UI can display "No stock data".
    """
    if not path.exists():
        return pd.DataFrame(columns=INVENTORY_COLUMNS)
    try:
        frame = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=INVENTORY_COLUMNS)
    frame.columns = [str(c).strip().lower().replace(" ", "_") for c in frame.columns]
    if "product_id" in frame.columns and "sku" not in frame.columns:
        frame = frame.rename(columns={"product_id": "sku"})
    for col in INVENTORY_COLUMNS:
        if col not in frame.columns:
            frame[col] = pd.NA
    for col in ("sku", "product_name", "category", "source", "updated_at"):
        frame[col] = frame[col].fillna("").astype(str).str.strip()
    for col in ("on_hand", "reorder_level", "unit_price"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame["source"] = frame["source"].replace("", "no stock record")
    frame["category"] = frame["category"].replace("", "Uncategorized")
    return frame[INVENTORY_COLUMNS].copy()
