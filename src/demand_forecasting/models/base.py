"""Common forecaster interface. Predictions share one schema across all models."""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.preprocessing import SeriesPanel

PRED_COLS = ["model", "series_idx", "series_id", "origin", "horizon", "target_idx", "date", "y_true", "y_pred"]


class BaseForecaster(ABC):
    name: str = "base"
    persistable: bool = False     # True if save()/load() are implemented

    def fit(self, panel: SeriesPanel, train_origins: list[int], horizon: int) -> "BaseForecaster":
        return self  # baselines are fit-free

    @abstractmethod
    def _predict_origin(self, panel: SeriesPanel, origin: int, horizon: int) -> np.ndarray:
        """Return (horizon, n_series) forecasts using only information up to ``origin``."""

    def predict(self, panel: SeriesPanel, origins: list[int], horizon: int) -> pd.DataFrame:
        frames = []
        n = panel.n_series
        for o in origins:
            f = np.clip(self._predict_origin(panel, o, horizon), 0, None)   # (H, n)
            assert f.shape == (horizon, n), f"bad forecast shape {f.shape}"
            tgt = o + np.arange(1, horizon + 1)
            ti = np.minimum(tgt, panel.n_days - 1)
            yt = np.where((tgt < panel.n_days)[None, :], panel.y[:, ti], np.nan)  # (n, H)
            frames.append(pd.DataFrame({
                "model": self.name, "series_idx": np.tile(np.arange(n), horizon),
                "series_id": np.tile(panel.series_ids, horizon), "origin": o,
                "horizon": np.repeat(np.arange(1, horizon + 1), n), "target_idx": np.repeat(tgt, n),
                "date": np.repeat(panel.dates[ti].to_numpy(), n),
                "y_true": yt.T.reshape(-1), "y_pred": f.reshape(-1)}))
        return pd.concat(frames, ignore_index=True)[PRED_COLS]

    def save(self, path: str | Path) -> None:
        raise NotImplementedError(f"{self.name} has no learned state to save")

    @classmethod
    def load(cls, path: str | Path) -> "BaseForecaster":
        raise NotImplementedError
