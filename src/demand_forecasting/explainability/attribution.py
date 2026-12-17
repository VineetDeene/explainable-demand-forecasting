"""Model-agnostic attribution that works with ANY predict function (no SHAP dependency).

IMPORTANT: these are NOT SHAP values. They are
  * permutation importance : increase in MAE when one feature column is shuffled (global);
  * occlusion attribution  : change in ONE prediction when one feature is replaced by a
                             background value (local, one-at-a-time, ignores interactions).
Both are diagnostics of model behaviour, not causal effects. Shuffling breaks correlations
between features and can create off-distribution inputs (see reports/limitations.md).
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

PredictFn = Callable[[pd.DataFrame], np.ndarray]


def permutation_importance(predict: PredictFn, X: pd.DataFrame, y: np.ndarray, n_repeats: int = 3,
                           seed: int = 0) -> pd.Series:
    """Mean increase in MAE after shuffling each column (higher = model relies on it more)."""
    rng = np.random.default_rng(seed)
    base = np.abs(predict(X) - y).mean()
    imp = {}
    for c in X.columns:
        deltas = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[c] = rng.permutation(Xp[c].to_numpy())
            deltas.append(np.abs(predict(Xp) - y).mean() - base)
        imp[c] = float(np.mean(deltas))
    return pd.Series(imp, name="perm_importance_mae").sort_values(ascending=False)


def occlusion_local(predict: PredictFn, x_row: pd.DataFrame, background: pd.DataFrame) -> pd.DataFrame:
    """Per-feature change in prediction when the feature is replaced by the background MEDIAN."""
    assert len(x_row) == 1, "x_row must be a single-row frame"
    base = float(predict(x_row)[0])
    med = background.median(numeric_only=True)
    out = []
    for c in x_row.columns:
        xo = x_row.copy()
        xo[c] = med[c]
        out.append((c, float(x_row[c].iloc[0]), float(med[c]), base - float(predict(xo)[0])))
    df = pd.DataFrame(out, columns=["feature", "value", "background_median", "contribution"])
    df.attrs["prediction"] = base
    return df.reindex(df["contribution"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def explain_difference(predict: PredictFn, x_a: pd.DataFrame, x_b: pd.DataFrame) -> pd.DataFrame:
    """Which features account for the forecast difference between two inputs (swap one feature of
    A to B's value at a time). Interactions are ignored; contributions need not sum to the gap."""
    pa, pb = float(predict(x_a)[0]), float(predict(x_b)[0])
    rows = []
    for c in x_a.columns:
        xs = x_a.copy()
        xs[c] = x_b[c].to_numpy()
        rows.append((c, float(x_a[c].iloc[0]), float(x_b[c].iloc[0]), float(predict(xs)[0]) - pa))
    df = pd.DataFrame(rows, columns=["feature", "value_a", "value_b", "delta_pred_if_swapped"])
    df.attrs.update(pred_a=pa, pred_b=pb)
    return df.reindex(df["delta_pred_if_swapped"].abs().sort_values(ascending=False).index).reset_index(drop=True)
