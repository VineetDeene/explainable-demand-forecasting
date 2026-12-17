"""SHAP for tree models. Requires the optional ``shap`` package.

STATUS: implemented but NOT executed in the development sandbox (shap is not installable
there). Verify on your machine with ``scripts/explain.py --use-shap`` and the optional test.
For multi-step forecasting the explained output is the model's prediction for a chosen
(series, origin, horizon) row; the global summary is computed over the rows you pass in.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _import_shap():
    try:
        import shap
        return shap
    except ImportError as e:  # explicit, never silent
        raise ImportError("SHAP explanations need the optional dependency: pip install shap") from e


def shap_values(model, X: pd.DataFrame) -> np.ndarray:
    """TreeSHAP values (n_rows, n_features) in the model's raw (log, for Poisson) output space."""
    shap = _import_shap()
    return np.asarray(shap.TreeExplainer(model).shap_values(X))


def global_importance(sv: np.ndarray, feature_names: list[str]) -> pd.Series:
    """Mean |SHAP| per feature (log-space units for Poisson objectives)."""
    return pd.Series(np.abs(sv).mean(axis=0), index=feature_names).sort_values(ascending=False)
