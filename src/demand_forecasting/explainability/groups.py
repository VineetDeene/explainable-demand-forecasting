"""Group-level view for comparing explanation signals that live on DIFFERENT variable sets.

GBM features (lags, rolling stats, price, calendar, ids) and TFT variables (scaled sales, relative price,
calendar, SNAP, static embeddings) are not the same objects, and permutation importance, SHAP values and TFT
variable-selection weights are different quantities. We therefore only aggregate each to coarse groups and show
normalised SHARES side by side. Shares from different methods are NOT equivalent and agreement does not
imply either is correct or causal.
"""
from __future__ import annotations

import pandas as pd

GROUPS = ["sales_history", "price", "calendar", "static_ids", "horizon_index", "other"]
TFT_VAR_GROUP = {"sales_log1p": "sales_history", "price_rel": "price", "price_missing": "price",
                 "dow_sin": "calendar", "dow_cos": "calendar", "month_sin": "calendar", "month_cos": "calendar",
                 "event_flag": "calendar", "snap": "calendar",
                 "item": "static_ids", "dept": "static_ids", "cat": "static_ids", "store": "static_ids",
                 "state": "static_ids"}


def gbm_group(feature: str) -> str:
    if feature.startswith(("lag_", "roll_", "seasonal_lag", "zero_run")):
        return "sales_history"
    if feature.startswith("price"):
        return "price"
    if feature in ("wday", "month", "dom", "event_flag", "event_type", "snap"):
        return "calendar"
    if feature.endswith("_code"):
        return "static_ids"
    return "horizon_index" if feature == "horizon" else "other"


def group_shares(weights: pd.Series, mapper) -> pd.Series:
    """Sum non-negative weights per group and normalise to shares summing to 1 (NaN if total is 0)."""
    w = weights.clip(lower=0)
    g = w.groupby([mapper(i) for i in w.index]).sum().reindex(GROUPS).fillna(0.0)
    tot = g.sum()
    return g / tot if tot > 0 else g * float("nan")


def share_table(entries: dict[str, tuple[pd.Series, object]]) -> pd.DataFrame:
    """entries: source -> (weights, mapper). Long table: source, group, share."""
    rows = []
    for src, (w, mp) in entries.items():
        s = group_shares(w, mp)
        rows += [{"source": src, "group": g, "share": float(v)} for g, v in s.items()]
    return pd.DataFrame(rows)
