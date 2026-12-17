"""Baselines: naive, seasonal-naive, moving average (all fit-free, leakage-safe by construction)."""
from __future__ import annotations

import numpy as np

from ..data.preprocessing import SeriesPanel
from .base import BaseForecaster


class NaiveForecaster(BaseForecaster):
    """y_hat[o+h] = y[o]."""
    name = "naive"

    def _predict_origin(self, panel: SeriesPanel, origin: int, horizon: int) -> np.ndarray:
        return np.tile(panel.y[:, origin], (horizon, 1))


class SeasonalNaiveForecaster(BaseForecaster):
    """y_hat[o+h] = y[o+h-m*ceil(h/m)] : the most recent observation of the same weekday."""
    name = "seasonal_naive"

    def __init__(self, period: int = 7) -> None:
        self.period = period

    def _predict_origin(self, panel: SeriesPanel, origin: int, horizon: int) -> np.ndarray:
        h = np.arange(1, horizon + 1)
        idx = origin + h - self.period * np.ceil(h / self.period).astype(int)
        if idx.min() < 0:
            raise ValueError("insufficient history for seasonal naive")
        return panel.y[:, idx].T


class MovingAverageForecaster(BaseForecaster):
    """Flat forecast = mean of the last ``window`` observed days."""
    name = "moving_average"

    def __init__(self, window: int = 28) -> None:
        self.window = window

    def _predict_origin(self, panel: SeriesPanel, origin: int, horizon: int) -> np.ndarray:
        lo = max(0, origin + 1 - self.window)
        return np.tile(panel.y[:, lo: origin + 1].mean(axis=1), (horizon, 1))
