"""SARIMAX statistical benchmark (statsmodels).

Choice vs Prophet: SARIMAX gives an explicit, inspectable weekly-seasonal model with known-future exogenous
regressors (event flag, SNAP) and no heavy extra dependency. Fitting one model per series is expensive, so only
``max_series`` representative series are modelled (quantile-spaced by training volume - selection uses data up
to the end of the training targets only). The model is refit at each forecast origin on the last
``history_days`` days. Failed fits are recorded in ``failures`` and those series are DROPPED from the output
(never replaced by another model); comparisons on the common series subset are produced by the backtest.
NOT executed in the dev sandbox (statsmodels not installable there) - run scripts/smoke_deep_models.py.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

try:
    from statsmodels.tsa.statespace.sarimax import SARIMAX
except ImportError as e:  # explicit optional dependency
    raise ImportError("SARIMAX needs the optional dependency: pip install statsmodels") from e

from ..data.preprocessing import SeriesPanel
from .base import BaseForecaster


class SARIMAXForecaster(BaseForecaster):
    name = "sarimax"
    persistable = False          # fitted per origin at predict time; nothing to save

    def __init__(self, params: dict | None = None, seed: int = 42, seasonal_period: int = 7) -> None:
        p = {"order": [1, 0, 1], "seasonal_order": [1, 0, 1, seasonal_period], "max_series": 20,
             "history_days": 365, "maxiter": 50, "trend": "c"}
        p.update(params or {})
        self.p, self.seed = p, seed
        self.subset_series_idx: np.ndarray | None = None
        self.failures: list[dict] = []
        self.backend = "statsmodels_sarimax"

    def fit(self, panel: SeriesPanel, train_origins: list[int], horizon: int) -> "SARIMAXForecaster":
        end = max(train_origins) + horizon
        vol = panel.y[:, : end + 1].mean(axis=1)
        order = np.argsort(vol)
        k = min(self.p["max_series"], panel.n_series)
        pick = order[np.unique(np.linspace(0, panel.n_series - 1, k).round().astype(int))]
        self.subset_series_idx = np.sort(pick)
        return self

    def _exog(self, panel: SeriesPanel, s: int, lo: int, hi: int) -> np.ndarray:
        return np.column_stack([panel.calendar["event_flag"].to_numpy(float)[lo:hi], panel.snap[s, lo:hi]])

    def _predict_origin(self, panel: SeriesPanel, origin: int, horizon: int) -> np.ndarray:
        if self.subset_series_idx is None:
            raise RuntimeError("SARIMAXForecaster must be fit before predict")
        if origin + horizon >= panel.n_days:
            raise ValueError("forecast window exceeds the available calendar")
        lo = max(0, origin + 1 - self.p["history_days"])
        out = np.full((horizon, panel.n_series), np.nan)
        for s in self.subset_series_idx:
            y = panel.y[s, lo: origin + 1].astype(float)
            ex, fx = self._exog(panel, s, lo, origin + 1), self._exog(panel, s, origin + 1, origin + 1 + horizon)
            keep = ex.std(axis=0) > 0                                   # drop constant regressors
            ex, fx = (ex[:, keep], fx[:, keep]) if keep.any() else (None, None)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    res = SARIMAX(y, exog=ex, order=tuple(self.p["order"]), seasonal_order=tuple(self.p["seasonal_order"]),
                                  trend=self.p["trend"], enforce_stationarity=False,
                                  enforce_invertibility=False).fit(disp=False, maxiter=self.p["maxiter"])
                    fc = np.asarray(res.get_forecast(steps=horizon, exog=fx).predicted_mean, float)
                if np.isfinite(fc).all():
                    out[:, s] = fc
                else:
                    raise FloatingPointError("non-finite forecast")
            except Exception as e:   # record, never hide; the series is dropped from the output
                self.failures.append({"series_idx": int(s), "origin": int(origin), "error": f"{type(e).__name__}: {e}"})
        return out

    def predict(self, panel: SeriesPanel, origins: list[int], horizon: int) -> pd.DataFrame:
        df = super().predict(panel, origins, horizon)
        return df[df["y_pred"].notna()].reset_index(drop=True)
