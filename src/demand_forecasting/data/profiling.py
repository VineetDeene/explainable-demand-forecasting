"""Demand-pattern profiling (Syntetos-Boylan classification).

ADI = window length / number of non-zero days (average inter-demand interval); CV2 = (std/mean)^2 of the
NON-ZERO demand sizes. Thresholds ADI 1.32, CV2 0.49 (Syntetos, Boylan & Croston 2005):
  smooth (ADI<1.32, CV2<0.49) | erratic (ADI<1.32, CV2>=0.49) | intermittent (ADI>=1.32, CV2<0.49) | lumpy (both high)
Series without any demand in the window are 'no_demand'. Always compute on history UP TO the forecast origin.
"""
from __future__ import annotations

import numpy as np

ADI_CUT, CV2_CUT = 1.32, 0.49


def demand_profile(y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (adi, cv2, classes) for a (n_series, T) array."""
    y = np.asarray(y, float)
    n, T = y.shape
    nz_count = (y > 0).sum(axis=1)
    adi = np.where(nz_count > 0, T / np.maximum(nz_count, 1), np.inf)
    cv2 = np.full(n, np.nan)
    cls = np.empty(n, dtype=object)
    for i in range(n):
        if nz_count[i] == 0:
            cls[i] = "no_demand"
            continue
        v = y[i][y[i] > 0]
        cv2[i] = (v.std() / v.mean()) ** 2
        hi_adi, hi_cv = adi[i] >= ADI_CUT, cv2[i] >= CV2_CUT
        cls[i] = ("lumpy" if hi_adi and hi_cv else "intermittent" if hi_adi else "erratic" if hi_cv else "smooth")
    return adi, cv2, cls
