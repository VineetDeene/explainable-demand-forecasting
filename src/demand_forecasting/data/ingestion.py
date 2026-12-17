"""File discovery and loading (never modifies raw files; no credentials needed)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_FILES = {"sales": "sales_train_validation.csv", "calendar": "calendar.csv", "prices": "sell_prices.csv"}


class DataNotFoundError(FileNotFoundError):
    """Raised when required M5 files are missing; message tells the user how to fix it."""


def discover_files(raw_dir: str | Path) -> dict[str, Path]:
    raw = Path(raw_dir)
    missing = [f for f in REQUIRED_FILES.values() if not (raw / f).is_file()]
    if missing:
        raise DataNotFoundError(
            f"Missing {missing} in '{raw}'. Download them from "
            "https://www.kaggle.com/competitions/m5-forecasting-accuracy/data and place them there "
            "(or use data.source: synthetic).")
    return {k: raw / v for k, v in REQUIRED_FILES.items()}


def load_raw(raw_dir: str | Path) -> dict[str, pd.DataFrame]:
    """Load the three files with memory-friendly dtypes."""
    p = discover_files(raw_dir)
    sales = pd.read_csv(p["sales"])
    id_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    day_cols = [c for c in sales.columns if c not in id_cols]
    sales[day_cols] = sales[day_cols].astype(np.int32)
    for c in id_cols[1:]:
        sales[c] = sales[c].astype("category")
    cal = pd.read_csv(p["calendar"])
    prices = pd.read_csv(p["prices"], dtype={"sell_price": np.float32, "wm_yr_wk": np.int32})
    return {"sales": sales, "calendar": cal, "prices": prices}


def select_subset(sales: pd.DataFrame, max_series: int | None = None, seed: int = 42,
                  stores: list[str] | None = None, categories: list[str] | None = None) -> pd.DataFrame:
    """Filter by store/category and take a seeded random subset. Drops all-zero series."""
    df = sales
    if stores:
        df = df[df["store_id"].astype(str).isin(stores)]
    if categories:
        df = df[df["cat_id"].astype(str).isin(categories)]
    day_cols = [c for c in df.columns if c.startswith("d_")]
    df = df[df[day_cols].to_numpy().sum(axis=1) > 0]
    if max_series is not None and len(df) > max_series:
        df = df.sample(n=max_series, random_state=seed).sort_index()
    if df.empty:
        raise ValueError("subset selection produced no series")
    return df.reset_index(drop=True)
