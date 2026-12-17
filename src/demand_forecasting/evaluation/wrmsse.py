"""WRMSSE following the M5 definition, on whatever hierarchy/subset is supplied.

For every hierarchy node i (12 aggregation levels, see hierarchy.aggregation):
  scale_i  = mean_{t=t0_i+1..o} (y_{i,t} - y_{i,t-1})^2   (t0_i = first non-zero day; history up to origin o)
  RMSSE_i  = sqrt( mean_{h=1..H} (y_{i,o+h} - yhat_{i,o+h})^2 / scale_i )
  weight_i = revenue of node i over the last 28 observed days (units x price, summed from bottom series),
             normalised so the weights WITHIN each level sum to 1.
  WRMSSE   = mean over levels of  sum_i weight_i * RMSSE_i.
Nodes with scale 0 (constant history) are excluded and the remaining weights of that level renormalised
(count reported). Missing prices count as 0 revenue.

IMPORTANT: computed on a SUBSET of M5 series the weights/scales are relative to that subset, so values are
NOT comparable with the official leaderboard; and the official evaluation uses the final 28 days. This is
the M5 *formula*, not an official-equivalent score.
"""
from __future__ import annotations

import numpy as np

from ..hierarchy.aggregation import Hierarchy, aggregate


def node_scales(Y_hist: np.ndarray) -> np.ndarray:
    """Per-node mean squared first difference from the first non-zero observation (NaN if < 1 diff)."""
    n, T = Y_hist.shape
    out = np.full(n, np.nan)
    for i in range(n):
        nz = np.flatnonzero(Y_hist[i] != 0)
        if nz.size == 0:
            continue
        seg = Y_hist[i, nz[0]:]
        if len(seg) > 1:
            out[i] = np.mean(np.diff(seg) ** 2)
    return out


def revenue_weights(h: Hierarchy, units_last28: np.ndarray, price_last28: np.ndarray) -> np.ndarray:
    """Per-node revenue over the last observed days, normalised within each level (rows = nodes)."""
    rev_bottom = np.nansum(units_last28 * np.nan_to_num(price_last28, nan=0.0), axis=1)   # (n_bottom,)
    rev = np.asarray(h.S @ rev_bottom).ravel()
    w = np.zeros_like(rev)
    for lvl in h.nodes["level"].unique():
        idx = h.level_index(lvl)
        tot = rev[idx].sum()
        w[idx] = rev[idx] / tot if tot > 0 else 0.0
    return w


def wrmsse(h: Hierarchy, y_bottom: np.ndarray, price_bottom: np.ndarray, origin: int,
           forecast_nodes: np.ndarray, horizon: int) -> dict:
    """y_bottom/price_bottom: full (n_bottom, T) panel arrays; forecast_nodes: (n_nodes, H) for origin+1..origin+H.
    Only data up to ``origin`` is used for scales/weights (no leakage); actuals are y[:, origin+1:origin+H+1]."""
    Y = aggregate(h, y_bottom.astype(float))
    hist, act = Y[:, : origin + 1], Y[:, origin + 1: origin + horizon + 1]
    if act.shape[1] != horizon or forecast_nodes.shape != act.shape:
        raise ValueError(f"shape mismatch: actual {act.shape}, forecast {forecast_nodes.shape}")
    scale = node_scales(hist)
    w = revenue_weights(h, y_bottom[:, origin - 27: origin + 1], price_bottom[:, origin - 27: origin + 1])
    ok = np.isfinite(scale) & (scale > 0)
    rmsse = np.full(len(scale), np.nan)
    rmsse[ok] = np.sqrt(np.mean((act[ok] - forecast_nodes[ok]) ** 2, axis=1) / scale[ok])
    per_level, excluded = {}, 0
    for lvl in h.nodes["level"].unique():
        idx = h.level_index(lvl)
        keep = idx[ok[idx]]
        excluded += int(len(idx) - len(keep))
        tw = w[keep].sum()
        per_level[lvl] = float((w[keep] * rmsse[keep]).sum() / tw) if tw > 0 else float("nan")
    vals = [v for v in per_level.values() if np.isfinite(v)]
    return {"wrmsse": float(np.mean(vals)) if vals else float("nan"), "per_level": per_level,
            "n_excluded_nodes": excluded}
