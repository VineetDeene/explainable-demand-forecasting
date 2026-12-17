"""Leakage-safe direct multi-horizon feature construction.

Forecasting strategy (DIRECT, global): for a forecast origin ``o`` (index of the last observed
day) and horizon ``h`` in 1..H, one row per (series, origin, h) predicts ``y[o+h]``. The horizon
is itself a feature, so a single global model covers all 28 steps without recursion (no error
accumulation, and no realised future sales are ever needed as lags).

Feature availability at origin ``o`` (all documented in FEATURE_AVAILABILITY):
  * target-derived features use only y[:, :o+1];
  * price features use only price[:, :o+1] (future prices are NOT assumed known);
  * calendar / SNAP features of the target day are scheduled in advance -> known.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from ..data.preprocessing import SeriesPanel

STATIC_COLS = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]

FEATURE_AVAILABILITY: dict[str, str] = {
    "horizon": "known (forecast design)",
    "lag_0": "y at origin (observed)", "lag_6": "y at origin-6 (observed)",
    "lag_13": "y at origin-13 (observed)", "lag_27": "y at origin-27 (observed)",
    "seasonal_lag_1": "y[o+h-7*ceil(h/7)] - latest same-weekday value <= origin (observed)",
    "seasonal_lag_2": "y one week before seasonal_lag_1 (observed)",
    "roll_mean_7/14/28": "mean of last w days ending at origin (observed)",
    "roll_std_7/14/28": "std of last w days ending at origin (observed)",
    "zero_run": "consecutive zero-sales days ending at origin, capped at 28 (observed)",
    "price_last": "price at origin (observed); NaN = not priced",
    "price_rel_28": "price at origin / mean price of last 28 days to origin (observed)",
    "wday/month/dom/event_flag/event_type": "calendar of the target day (scheduled -> known)",
    "snap": "SNAP flag of the target day for the series' state (scheduled -> known)",
    "static *_code": "item/dept/cat/store/state category codes (static metadata)",
}


class StaticEncoder:
    """Category -> integer codes. Fitted on training-series metadata only; unseen -> -1."""

    def __init__(self) -> None:
        self.maps: dict[str, dict[str, int]] = {}

    def fit(self, meta: pd.DataFrame) -> "StaticEncoder":
        self.maps = {c: {v: i for i, v in enumerate(sorted(meta[c].astype(str).unique()))} for c in STATIC_COLS}
        return self

    def transform(self, meta: pd.DataFrame) -> np.ndarray:
        return np.column_stack([meta[c].astype(str).map(self.maps[c]).fillna(-1).to_numpy(dtype=np.int16)
                                for c in STATIC_COLS])


def feature_names() -> list[str]:
    return (["horizon", "lag_0", "lag_6", "lag_13", "lag_27", "seasonal_lag_1", "seasonal_lag_2"]
            + [f"roll_mean_{w}" for w in (7, 14, 28)] + [f"roll_std_{w}" for w in (7, 14, 28)]
            + ["zero_run", "price_last", "price_rel_28", "wday", "month", "dom", "event_flag",
               "event_type", "snap"] + [f"{c.replace('_id', '')}_code" for c in STATIC_COLS])


def _zero_run(window: np.ndarray) -> np.ndarray:
    """Trailing consecutive-zero count per row of ``window`` (n, w)."""
    nz = window[:, ::-1] > 0
    has = nz.any(axis=1)
    return np.where(has, nz.argmax(axis=1), window.shape[1]).astype(np.float32)


def build_feature_frame(panel: SeriesPanel, origins: list[int], horizon: int,
                        encoder: StaticEncoder, seasonal_period: int = 7) -> pd.DataFrame:
    """Build rows for every (origin, horizon, series). ``y`` = target if in range else NaN."""
    n = panel.n_series
    static = encoder.transform(panel.meta)
    y, price, T = panel.y, panel.price, panel.n_days
    cal = panel.calendar
    frames = []
    h = np.arange(1, horizon + 1)
    for o in origins:
        if o < 28:
            raise ValueError(f"origin {o} < 28: insufficient history for lag_27 / roll_28")
        hist = y[:, : o + 1]
        base = {
            "lag_0": hist[:, -1], "lag_6": hist[:, -7], "lag_13": hist[:, -14], "lag_27": hist[:, -28],
            "zero_run": _zero_run(hist[:, -28:]),
        }
        for w in (7, 14, 28):
            base[f"roll_mean_{w}"] = hist[:, -w:].mean(axis=1)
            base[f"roll_std_{w}"] = hist[:, -w:].std(axis=1)
        ph = price[:, : o + 1]
        base["price_last"] = ph[:, -1]
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN price window -> NaN (intended)
            pm = np.nanmean(ph[:, -28:], axis=1)
        base["price_rel_28"] = ph[:, -1] / pm
        # rows ordered (horizon, series)
        rows: dict[str, np.ndarray] = {"horizon": np.repeat(h, n)}
        for k, v in base.items():
            rows[k] = np.tile(v, horizon)
        k1 = np.ceil(h / seasonal_period).astype(int)
        s1 = o + h - seasonal_period * k1           # always <= o
        s2 = s1 - seasonal_period
        rows["seasonal_lag_1"] = y[:, s1].T.reshape(-1)
        rows["seasonal_lag_2"] = np.where(s2 >= 0, y[:, np.maximum(s2, 0)], np.nan).T.reshape(-1)
        tgt = o + h
        valid = tgt < T
        ti = np.minimum(tgt, T - 1)
        for c in ("wday", "month", "dom", "event_flag", "event_type"):
            rows[c] = np.repeat(cal[c].to_numpy()[ti], n)
        rows["snap"] = panel.snap[:, ti].T.reshape(-1)
        for j, c in enumerate(STATIC_COLS):
            rows[f"{c.replace('_id', '')}_code"] = np.tile(static[:, j], horizon)
        df = pd.DataFrame(rows)
        df["series_idx"] = np.tile(np.arange(n), horizon)
        df["origin"] = o
        df["target_idx"] = np.repeat(tgt, n)
        yt = y[:, ti].T.reshape(-1).astype(np.float32)
        df["y"] = np.where(np.repeat(valid, n), yt, np.nan)
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    return out


def feature_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[feature_names()].astype(np.float32)
