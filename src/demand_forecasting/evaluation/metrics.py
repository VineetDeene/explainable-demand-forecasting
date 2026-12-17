"""Forecast metrics with explicit edge-case handling.

Definitions (e = y_pred - y_true, sums over the evaluated rows):
  MAE   = mean(|e|)
  RMSE  = sqrt(mean(e^2))
  WMAPE = sum(|e|) / sum(|y|)           -> NaN if sum(|y|) == 0 (never a silent 0 or inf)
  BIAS  = mean(e);  REL_BIAS = sum(e)/sum(y)  (NaN if sum(y)==0)
  MASE_i = MAE_i / scale_i, scale_i = mean_{t=m+1..o}|y_t - y_{t-m}| over series i's training
          history up to the forecast origin (m = 7). Series with scale 0 are EXCLUDED (NaN) and
          counted in ``n_mase_excluded``; the aggregate MASE is the mean over valid series.
NOT implemented: WRMSSE (the official M5 metric). No M5-equivalent score is claimed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def mae(y: np.ndarray, p: np.ndarray) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.mean(np.abs(p - y))) if y.size else float("nan")


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.sqrt(np.mean((p - y) ** 2))) if y.size else float("nan")


def wmape(y: np.ndarray, p: np.ndarray) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    denom = np.abs(y).sum()
    return float(np.abs(p - y).sum() / denom) if denom > 0 else float("nan")


def bias(y: np.ndarray, p: np.ndarray) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.mean(p - y)) if y.size else float("nan")


def relative_bias(y: np.ndarray, p: np.ndarray) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float((p - y).sum() / y.sum()) if y.sum() > 0 else float("nan")


def seasonal_scale(history: np.ndarray, m: int = 7) -> float:
    """In-sample seasonal-naive MAE of one series' history (NaN if too short, 0 if constant)."""
    h = np.asarray(history, float)
    if h.size <= m:
        return float("nan")
    return float(np.mean(np.abs(h[m:] - h[:-m])))


def mase_from_scales(abs_err_per_series: np.ndarray, scales: np.ndarray) -> tuple[float, int]:
    """Mean of per-series MASE over series with scale>0. Returns (value, n_excluded)."""
    ok = np.isfinite(scales) & (scales > 0)
    if not ok.any():
        return float("nan"), int((~ok).sum())
    return float(np.mean(abs_err_per_series[ok] / scales[ok])), int((~ok).sum())


def series_scales(panel_y: np.ndarray, origin: int, m: int = 7) -> np.ndarray:
    """Seasonal MAE scale per series using only y[:, :origin+1]."""
    h = panel_y[:, : origin + 1]
    if h.shape[1] <= m:
        return np.full(h.shape[0], np.nan)
    return np.mean(np.abs(h[:, m:] - h[:, :-m]), axis=1)


def evaluate_predictions(pred: pd.DataFrame, panel_y: np.ndarray, m: int = 7) -> dict:
    """Overall metrics for a prediction frame (rows with known y_true only)."""
    d = pred[pred["y_true"].notna()]
    out = {"n_rows": int(len(d)), "mae": mae(d.y_true, d.y_pred), "rmse": rmse(d.y_true, d.y_pred),
           "wmape": wmape(d.y_true, d.y_pred), "bias": bias(d.y_true, d.y_pred),
           "relative_bias": relative_bias(d.y_true, d.y_pred)}
    ms = []
    for o, g in d.groupby("origin"):
        sc = series_scales(panel_y, int(o), m)
        err = g.assign(ae=(g.y_pred - g.y_true).abs()).groupby("series_idx")["ae"].mean()
        full = np.full(panel_y.shape[0], np.nan)
        full[err.index.to_numpy()] = err.to_numpy()
        v, ex = mase_from_scales(full, sc)
        ms.append((v, ex))
    vals = [a for a, _ in ms if np.isfinite(a)]
    out["mase"] = float(np.mean(vals)) if vals else float("nan")   # NaN (not 0) if no valid series
    out["n_mase_excluded"] = int(max(b for _, b in ms)) if ms else 0
    return out


def by_horizon(pred: pd.DataFrame) -> pd.DataFrame:
    d = pred[pred["y_true"].notna()]
    return d.groupby("horizon").apply(lambda g: pd.Series({
        "mae": mae(g.y_true, g.y_pred), "rmse": rmse(g.y_true, g.y_pred), "wmape": wmape(g.y_true, g.y_pred),
        "bias": bias(g.y_true, g.y_pred)}), include_groups=False).reset_index()


def per_series(pred: pd.DataFrame) -> pd.DataFrame:
    d = pred[pred["y_true"].notna()]
    return d.groupby(["series_idx", "series_id"]).apply(lambda g: pd.Series({
        "mae": mae(g.y_true, g.y_pred), "rmse": rmse(g.y_true, g.y_pred), "wmape": wmape(g.y_true, g.y_pred),
        "bias": bias(g.y_true, g.y_pred), "mean_demand": float(g.y_true.mean())}),
        include_groups=False).reset_index()


def by_group(pred: pd.DataFrame, meta: pd.DataFrame, col: str) -> pd.DataFrame:
    """Metrics grouped by a meta column (cat_id, store_id, ...) or 'demand_level' tercile."""
    d = pred[pred["y_true"].notna()].copy()
    if col == "demand_level":
        mean_d = d.groupby("series_idx")["y_true"].mean()
        lvl = pd.qcut(mean_d.rank(method="first"), 3, labels=["low", "mid", "high"])
        d["grp"] = d["series_idx"].map(lvl).astype(str)
    else:
        d["grp"] = d["series_idx"].map(dict(enumerate(meta[col].astype(str).to_numpy())))
    return d.groupby("grp").apply(lambda g: pd.Series({
        "n_rows": len(g), "mae": mae(g.y_true, g.y_pred), "rmse": rmse(g.y_true, g.y_pred),
        "wmape": wmape(g.y_true, g.y_pred), "bias": bias(g.y_true, g.y_pred)}),
        include_groups=False).reset_index().rename(columns={"grp": col})
