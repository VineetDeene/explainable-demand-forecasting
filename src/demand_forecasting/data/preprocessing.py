"""Wide->long transformation, calendar/price joins and the matrix ``SeriesPanel``.

Design: models and features operate on dense (n_series x n_days) matrices, which is far more
memory-efficient than a long frame for ~30k x 1.9k series. ``wide_to_long`` /
``join_calendar_prices`` provide the validated long representation for EDA and tests.

Missing-price semantics: in M5 a (store,item,week) with no price row means the item was not
on sale that week. We keep NaN (never 0) and let models see it as "unavailable".
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .validation import DataValidationError

META_COLS = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]


@dataclass
class SeriesPanel:
    """Dense panel of bottom-level series."""
    meta: pd.DataFrame            # index = series_id, columns META_COLS
    dates: pd.DatetimeIndex       # length n_days
    y: np.ndarray                 # (n_series, n_days) float32 demand
    price: np.ndarray             # (n_series, n_days) float32, NaN = not priced/sold
    calendar: pd.DataFrame        # per-day known-in-advance calendar features (n_days rows)
    snap: np.ndarray              # (n_series, n_days) SNAP flag of each series' state
    source: str                   # "synthetic" | "m5"

    @property
    def n_series(self) -> int:
        return self.y.shape[0]

    @property
    def n_days(self) -> int:
        return self.y.shape[1]

    @property
    def series_ids(self) -> np.ndarray:
        return self.meta.index.to_numpy()


def wide_to_long(sales: pd.DataFrame) -> pd.DataFrame:
    """Melt wide sales (d_1..d_N) to long: id, item_id, ..., d, sales."""
    id_cols = ["id"] + META_COLS
    day_cols = [c for c in sales.columns if c.startswith("d_")]
    long = sales.melt(id_vars=id_cols, value_vars=day_cols, var_name="d", value_name="sales")
    long["sales"] = long["sales"].astype(np.float32)
    return long


def join_calendar_prices(long: pd.DataFrame, calendar: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Join calendar on ``d`` and prices on (store_id,item_id,wm_yr_wk) with cardinality checks."""
    n = len(long)
    cal = calendar.copy()
    cal["date"] = pd.to_datetime(cal["date"])
    out = long.merge(cal, on="d", how="left", validate="many_to_one")
    if len(out) != n:
        raise DataValidationError("calendar join changed row count")
    if out["date"].isna().any():
        raise DataValidationError(f"{int(out['date'].isna().sum())} rows have no calendar match")
    for c in ("store_id", "item_id"):
        out[c] = out[c].astype(str)
    pr = prices.copy()
    for c in ("store_id", "item_id"):
        pr[c] = pr[c].astype(str)
    out = out.merge(pr, on=["store_id", "item_id", "wm_yr_wk"], how="left", validate="many_to_one")
    if len(out) != n:
        raise DataValidationError("price join changed row count")
    return out  # sell_price NaN == not on sale that week (kept as NaN)


def build_panel(sales: pd.DataFrame, calendar: pd.DataFrame, prices: pd.DataFrame, source: str,
                max_days: int | None = None, chunk: int = 500) -> SeriesPanel:
    """Build the dense panel from (already validated/subsetted) wide sales, calendar and prices."""
    day_cols = [c for c in sales.columns if c.startswith("d_")]
    if max_days:
        day_cols = day_cols[-max_days:]
    n_days = len(day_cols)
    cal = calendar.set_index("d").loc[day_cols].reset_index()
    dates = pd.DatetimeIndex(pd.to_datetime(cal["date"]))
    y = sales[day_cols].to_numpy(dtype=np.float32)
    meta = sales[META_COLS].astype(str).copy()
    meta.index = pd.Index(sales["id"].astype(str).to_numpy(), name="series_id")

    # price matrix via MultiIndex reindex, chunked over series
    pr = prices.copy()
    pr["store_id"] = pr["store_id"].astype(str)
    pr["item_id"] = pr["item_id"].astype(str)
    lookup = pr.drop_duplicates(["store_id", "item_id", "wm_yr_wk"]).set_index(
        ["store_id", "item_id", "wm_yr_wk"])["sell_price"]
    wk = cal["wm_yr_wk"].to_numpy()
    price = np.full((len(meta), n_days), np.nan, dtype=np.float32)
    for s in range(0, len(meta), chunk):
        m = meta.iloc[s:s + chunk]
        idx = pd.MultiIndex.from_arrays([np.repeat(m["store_id"].to_numpy(), n_days),
                                         np.repeat(m["item_id"].to_numpy(), n_days),
                                         np.tile(wk, len(m))])
        price[s:s + chunk] = lookup.reindex(idx).to_numpy(dtype=np.float32).reshape(len(m), n_days)

    snap = np.zeros_like(y)
    for st in meta["state_id"].unique():
        col = f"snap_{st}"
        if col in cal.columns:
            snap[(meta["state_id"] == st).to_numpy()] = cal[col].to_numpy(dtype=np.float32)

    ev = cal["event_name_1"].notna().to_numpy()
    et = pd.Categorical(cal["event_type_1"].fillna("none")).codes
    calf = pd.DataFrame({
        "wday": cal["wday"].to_numpy(), "month": cal["month"].to_numpy(),
        "dom": dates.day.to_numpy(), "event_flag": ev.astype(np.int8),
        "event_type": et.astype(np.int8)})
    return SeriesPanel(meta=meta, dates=dates, y=y, price=price, calendar=calf, snap=snap, source=source)


def load_panel(cfg: dict) -> SeriesPanel:
    """Config-driven loader: real M5 files or deterministic synthetic data. Never silently falls back."""
    from ..utils.config import resolve_path
    from .ingestion import load_raw, select_subset
    from .synthetic import generate_synthetic_m5
    from .validation import validate_all

    d = cfg["data"]
    if d["source"] == "synthetic":
        raw = generate_synthetic_m5(seed=cfg["project"]["seed"])
        source = "synthetic"
    else:
        raw = load_raw(resolve_path(d["raw_dir"]))  # raises DataNotFoundError if missing
        source = "m5"
    validate_all(raw["sales"], raw["calendar"], raw["prices"]).raise_if_failed()
    sales = select_subset(raw["sales"], d.get("max_series"), d.get("subset_seed", 42),
                          d.get("stores"), d.get("categories"))
    return build_panel(sales, raw["calendar"], raw["prices"], source, d.get("max_days"))
