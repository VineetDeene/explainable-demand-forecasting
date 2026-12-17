"""Shared synthetic fixtures (SYNTHETIC data only; no M5 download needed)."""
import numpy as np
import pandas as pd

from demand_forecasting.data.preprocessing import SeriesPanel, build_panel
from demand_forecasting.data.synthetic import generate_synthetic_m5
from demand_forecasting.utils.config import load_config, ROOT


def small_panel(n_days: int = 200, items_per_dept: int = 2, seed: int = 1) -> SeriesPanel:
    r = generate_synthetic_m5(n_days=n_days, items_per_dept=items_per_dept, seed=seed)
    return build_panel(r["sales"], r["calendar"], r["prices"], "synthetic")


def tiny_panel(y: np.ndarray) -> SeriesPanel:
    """Panel with hand-specified demand matrix (n_series, n_days)."""
    n, T = y.shape
    dates = pd.date_range("2020-01-01", periods=T)
    meta = pd.DataFrame({"item_id": [f"I{i}" for i in range(n)], "dept_id": "D", "cat_id": "C",
                         "store_id": "S", "state_id": "CA"}, index=pd.Index([f"s{i}" for i in range(n)], name="series_id"))
    cal = pd.DataFrame({"wday": dates.dayofweek + 1, "month": dates.month, "dom": dates.day,
                        "event_flag": 0, "event_type": 0})
    return SeriesPanel(meta, dates, y.astype(np.float32), np.full(y.shape, 5.0, np.float32), cal,
                       np.zeros(y.shape, np.float32), "synthetic")


def fast_cfg(tmp_dir: str) -> dict:
    cfg = load_config(ROOT / "configs" / "sample.yaml")
    cfg["output"]["results_dir"] = f"{tmp_dir}/results"
    cfg["output"]["artifacts_dir"] = f"{tmp_dir}/artifacts"
    cfg["models"]["gbm"].update(max_iter=25)
    cfg["explainability"].update(max_rows=400, n_repeats=1)
    return cfg
