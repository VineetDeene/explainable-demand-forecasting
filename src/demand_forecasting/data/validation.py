"""Schema and data-quality validation for the three M5 files."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

SALES_ID_COLS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
CALENDAR_COLS = ["date", "wm_yr_wk", "weekday", "wday", "month", "year", "d", "event_name_1",
                 "event_type_1", "event_name_2", "event_type_2", "snap_CA", "snap_TX", "snap_WI"]
PRICE_COLS = ["store_id", "item_id", "wm_yr_wk", "sell_price"]


class DataValidationError(ValueError):
    """Raised when an input file violates the expected M5 schema."""


@dataclass
class ValidationReport:
    ok: bool = True
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    def error(self, msg: str) -> None:
        self.ok = False
        self.errors.append(msg)

    def raise_if_failed(self) -> None:
        if not self.ok:
            raise DataValidationError("; ".join(self.errors))


def _missing(df: pd.DataFrame, cols: list[str]) -> list[str]:
    return [c for c in cols if c not in df.columns]


def validate_sales(sales: pd.DataFrame, rep: ValidationReport) -> list[str]:
    miss = _missing(sales, SALES_ID_COLS)
    if miss:
        rep.error(f"sales missing columns {miss}")
        return []
    day_cols = [c for c in sales.columns if re.fullmatch(r"d_\d+", c)]
    if not day_cols:
        rep.error("sales has no d_<n> columns")
        return []
    nums = [int(c[2:]) for c in day_cols]
    if nums != list(range(1, len(nums) + 1)):
        rep.error("sales day columns are not contiguous d_1..d_N in order")
    if sales["id"].duplicated().any():
        rep.error(f"sales has {int(sales['id'].duplicated().sum())} duplicate ids")
    vals = sales[day_cols]
    if vals.isna().any().any():
        rep.error("sales contains missing values (M5 sales should be complete)")
    if (vals.to_numpy() < 0).any():
        rep.error("sales contains negative values")
    rep.stats.update(n_series=len(sales), n_days=len(day_cols),
                     sales_memory_mb=round(sales.memory_usage(deep=True).sum() / 2**20, 2),
                     zero_fraction=float((vals.to_numpy() == 0).mean()))
    return day_cols


def validate_calendar(cal: pd.DataFrame, n_days: int | None, rep: ValidationReport) -> None:
    miss = _missing(cal, CALENDAR_COLS)
    if miss:
        rep.error(f"calendar missing columns {miss}")
        return
    d = pd.to_datetime(cal["date"], errors="coerce")
    if d.isna().any():
        rep.error("calendar has unparseable dates")
        return
    if cal["d"].duplicated().any() or d.duplicated().any():
        rep.error("calendar has duplicate d/date values")
    if not d.is_monotonic_increasing:
        rep.error("calendar dates are not sorted ascending")
    if (d.diff().dropna() != pd.Timedelta(days=1)).any():
        rep.error("calendar dates are not consecutive daily")
    if n_days is not None and len(cal) < n_days:
        rep.error(f"calendar has {len(cal)} rows but sales has {n_days} days")
    rep.stats.update(date_min=str(d.min().date()), date_max=str(d.max().date()))


def validate_prices(prices: pd.DataFrame, cal: pd.DataFrame | None, rep: ValidationReport) -> None:
    miss = _missing(prices, PRICE_COLS)
    if miss:
        rep.error(f"prices missing columns {miss}")
        return
    if prices.duplicated(["store_id", "item_id", "wm_yr_wk"]).any():
        rep.error("prices has duplicate (store_id,item_id,wm_yr_wk) keys")
    if prices["sell_price"].isna().any():
        rep.error("prices has missing sell_price values")
    if (prices["sell_price"] <= 0).any():
        rep.error("prices has non-positive sell_price")
    if cal is not None and "wm_yr_wk" in cal.columns:
        unknown = set(prices["wm_yr_wk"].unique()) - set(cal["wm_yr_wk"].unique())
        if unknown:
            rep.warnings.append(f"{len(unknown)} price weeks not present in calendar")


def validate_all(sales: pd.DataFrame, calendar: pd.DataFrame, prices: pd.DataFrame) -> ValidationReport:
    """Validate all three files; returns a report (call ``raise_if_failed`` to enforce)."""
    rep = ValidationReport()
    day_cols = validate_sales(sales, rep)
    validate_calendar(calendar, len(day_cols) or None, rep)
    validate_prices(prices, calendar, rep)
    return rep
