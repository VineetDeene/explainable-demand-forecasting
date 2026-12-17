"""Global gradient-boosted trees (direct multi-horizon strategy).

Backend: LightGBM when installed and ``prefer_lightgbm`` is true; otherwise scikit-learn's
HistGradientBoostingRegressor. ``self.backend`` records what ACTUALLY ran and is written to the
experiment metadata -- a HistGradientBoosting run must never be reported as LightGBM.
Objective: Poisson (non-negative counts) for both backends.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ..data.preprocessing import SeriesPanel
from ..features.engineering import StaticEncoder, build_feature_frame, feature_matrix, feature_names
from .base import BaseForecaster


def lightgbm_available() -> bool:
    try:
        import lightgbm  # noqa: F401
        return True
    except ImportError:
        return False


class GBMForecaster(BaseForecaster):
    name = "gbm"
    persistable = True

    def __init__(self, params: dict | None = None, seed: int = 42, seasonal_period: int = 7,
                 drop_features: list[str] | None = None) -> None:
        p = {"prefer_lightgbm": True, "learning_rate": 0.05, "max_iter": 300, "max_leaf_nodes": 31,
             "min_samples_leaf": 40, "l2_regularization": 1.0}
        p.update(params or {})
        self.params, self.seed, self.period = p, seed, seasonal_period
        self.drop = list(drop_features or [])      # for ablations
        self.model = None
        self.encoder = StaticEncoder()
        self.backend = "unfitted"
        self.train_seconds = float("nan")
        self.features = [f for f in feature_names() if f not in self.drop]
        self.dropped_features: list[str] = []

    # -- training --------------------------------------------------------------------------
    def fit(self, panel: SeriesPanel, train_origins: list[int], horizon: int) -> "GBMForecaster":
        t0 = time.perf_counter()
        self.encoder.fit(panel.meta)
        fr = build_feature_frame(panel, train_origins, horizon, self.encoder, self.period)
        fr = fr[fr["y"].notna()]
        X, y = feature_matrix(fr)[self.features], fr["y"].to_numpy()
        # Drop columns with no usable variation on the TRAINING rows (all-NaN or constant, e.g. price and
        # SNAP on aggregate hierarchy nodes). Some scikit-learn versions crash when binning them; they
        # carry no information anyway. The kept list is what predict/explain use and is saved in metadata.
        self.dropped_features = [c for c in self.features if X[c].nunique(dropna=True) < 2]
        if self.dropped_features:
            self.features = [c for c in self.features if c not in self.dropped_features]
            X = X[self.features]
        p = self.params
        self.model, self.backend = self._make_estimator(p)
        self.model.fit(X, y)
        self.train_seconds = time.perf_counter() - t0
        self.n_train_rows = len(X)
        return self

    def _make_estimator(self, p: dict):
        """Build the estimator. ``backend``: auto|lightgbm|sklearn (auto honours prefer_lightgbm).
        ``objective``: poisson|regression|tweedie (tweedie: LightGBM only)."""
        obj = p.get("objective", "poisson")
        if obj not in {"poisson", "regression", "tweedie"}:
            raise ValueError(f"unknown objective '{obj}'")
        backend = p.get("backend", "auto")
        if backend not in {"auto", "lightgbm", "sklearn"}:
            raise ValueError(f"unknown backend '{backend}'")
        use_lgb = backend == "lightgbm" or (backend == "auto" and p["prefer_lightgbm"] and lightgbm_available())
        if use_lgb:
            if not lightgbm_available():
                raise ImportError("backend='lightgbm' requested but lightgbm is not installed")
            import lightgbm as lgb
            kw = dict(objective=obj, learning_rate=p["learning_rate"], n_estimators=p["max_iter"],
                      num_leaves=p["max_leaf_nodes"], min_child_samples=p["min_samples_leaf"],
                      reg_lambda=p["l2_regularization"], random_state=self.seed, verbose=-1)
            kw.update(p.get("lgbm_params") or {})        # e.g. poisson_max_delta_step, max_bin
            return lgb.LGBMRegressor(**kw), "lightgbm"
        if obj == "tweedie":
            raise ValueError("objective 'tweedie' needs the LightGBM backend")
        from sklearn.ensemble import HistGradientBoostingRegressor
        return HistGradientBoostingRegressor(
            loss="poisson" if obj == "poisson" else "squared_error", learning_rate=p["learning_rate"],
            max_iter=p["max_iter"], max_leaf_nodes=p["max_leaf_nodes"], min_samples_leaf=p["min_samples_leaf"],
            l2_regularization=p["l2_regularization"], random_state=self.seed,
            early_stopping=p.get("sklearn_early_stopping", "auto")), "sklearn_hist_gradient_boosting"

    # -- inference -------------------------------------------------------------------------
    def predict_features(self, X: pd.DataFrame) -> np.ndarray:
        return np.clip(self.model.predict(X[self.features]), 0, None)

    def _predict_origin(self, panel: SeriesPanel, origin: int, horizon: int) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("GBMForecaster must be fit or loaded before predict")
        fr = build_feature_frame(panel, [origin], horizon, self.encoder, self.period)
        pred = self.predict_features(feature_matrix(fr))
        return pred.reshape(horizon, panel.n_series)   # rows are ordered (horizon, series)

    # -- persistence -----------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self.model, "encoder": self.encoder}, path / "gbm.joblib")
        (path / "gbm_meta.json").write_text(json.dumps({
            "backend": self.backend, "objective": self.params.get("objective", "poisson"), "params": self.params, "seed": self.seed, "features": self.features, "dropped_features": self.dropped_features,
            "seasonal_period": self.period, "train_seconds": self.train_seconds}, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "GBMForecaster":
        path = Path(path)
        meta = json.loads((path / "gbm_meta.json").read_text())
        obj = cls(meta["params"], meta["seed"], meta["seasonal_period"])
        st = joblib.load(path / "gbm.joblib")
        obj.model, obj.encoder = st["model"], st["encoder"]
        obj.backend, obj.features, obj.train_seconds = meta["backend"], meta["features"], meta["train_seconds"]
        obj.dropped_features = meta.get("dropped_features", [])
        return obj
