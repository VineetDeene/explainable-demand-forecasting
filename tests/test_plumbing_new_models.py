"""Plumbing for optional / subset / quantile models, verified with stand-in models (no torch/statsmodels needed)."""
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from demand_forecasting import pipeline
from demand_forecasting.data.preprocessing import load_panel
from demand_forecasting.evaluation.backtesting import run_backtest
from demand_forecasting.evaluation.splits import make_split
from demand_forecasting.explainability.groups import TFT_VAR_GROUP, gbm_group, group_shares, share_table
from demand_forecasting.features.engineering import feature_names
from demand_forecasting.models import registry
from demand_forecasting.models.naive import SeasonalNaiveForecaster
from helpers import fast_cfg, small_panel


class StubSubset(SeasonalNaiveForecaster):
    """Seasonal naive restricted to 4 series, with quantiles, history and save() like a persistable deep model."""
    name = "stub_subset"
    persistable = True

    def __init__(self):
        super().__init__(7)
        self.history = [{"epoch": 1, "train_loss": 1.0, "val_loss": 1.2}, {"epoch": 2, "train_loss": .8, "val_loss": 1.0}]
        self.failures = [{"series_idx": 9, "origin": 1, "error": "boom"}]

    def fit(self, panel, train_origins, horizon):
        self.subset_series_idx = np.array([0, 1, 2, 3])
        return self

    def _predict_origin(self, panel, origin, horizon):
        f = super()._predict_origin(panel, origin, horizon).astype(float).copy()
        mask = np.ones(panel.n_series, bool); mask[self.subset_series_idx] = False
        f[:, mask] = np.nan
        return f

    def predict(self, panel, origins, horizon):
        df = super().predict(panel, origins, horizon)
        return df[df.y_pred.notna()].reset_index(drop=True)

    def predict_quantiles(self, panel, origins, horizon):
        p = self.predict(panel, origins, horizon)
        return p.assign(q10=p.y_pred * 0.5, q50=p.y_pred, q90=p.y_pred * 1.5 + 1)[
            ["series_idx", "series_id", "origin", "horizon", "target_idx", "y_true", "q10", "q50", "q90"]]

    def save(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        (Path(path) / "model.pt").write_text("stub")


def test_registry_skip_vs_error_policy():
    registry.OPTIONAL["fake_model"] = ("module_that_does_not_exist", "X", "nonexistent_pkg")
    try:
        cfg = fast_cfg(tempfile.gettempdir())
        cfg["models"]["enabled"] = ["naive", "fake_model"]
        skipped: list = []
        out = registry.build_models(cfg, skipped)
        assert list(out) == ["naive"] and skipped[0]["model"] == "fake_model" and "nonexistent_pkg" in skipped[0]["needs"]
        cfg["models"]["on_missing_dependency"] = "error"
        try:
            registry.build_models(cfg, [])
        except ImportError:
            pass
        else:
            raise AssertionError("policy 'error' must raise")
    finally:
        registry.OPTIONAL.pop("fake_model")


def test_backtest_common_subset_and_wrmsse():
    p = small_panel(n_days=260)
    sp = make_split(260, 28, 1, 1, 14, 56)
    res = run_backtest(p, {"seasonal_naive": lambda: SeasonalNaiveForecaster(7), "stub_subset": StubSubset}, sp)
    m = res.metrics
    assert {"test", "test_common_subset", "validation_common_subset"} <= set(m.phase)
    c = m[m.phase == "test_common_subset"].set_index("model")
    assert (c.n_series == 4).all() and np.isclose(c.loc["stub_subset", "wmape"], c.loc["seasonal_naive", "wmape"])
    t = m[m.phase == "test"].set_index("model")
    assert t.loc["stub_subset", "n_series"] == 4 and np.isnan(t.loc["stub_subset", "wrmsse_bottom_up"])
    assert np.isfinite(t.loc["seasonal_naive", "wrmsse_bottom_up"]) and t.loc["seasonal_naive", "wrmsse_bottom_up"] > 0
    assert res.subset_models == {"stub_subset"} and "stub_subset|test" in res.quantiles and res.failures


def test_stage_backtest_writes_quantiles_artifacts_and_common_tables():
    with tempfile.TemporaryDirectory() as d:
        cfg = fast_cfg(d)
        orig = pipeline.build_models
        pipeline.build_models = lambda c, skipped=None: {"seasonal_naive": lambda: SeasonalNaiveForecaster(7),
                                                         "stub_subset": StubSubset}
        try:
            pipeline.stage_backtest(cfg, load_panel(cfg))
        finally:
            pipeline.build_models = orig
        res = Path(d) / "results" / "synthetic"
        for rel in ("predictions/stub_subset__test_quantiles.csv.gz", "metrics/interval_coverage.csv",
                    "figures/loss_curve_stub_subset.png", "metrics/by_horizon_common_subset__test.csv",
                    "metrics/by_horizon__test.csv", "fit_failures.json", "skipped_models.json"):
            assert (res / rel).exists(), rel
        assert (Path(d) / "artifacts" / "models" / "synthetic" / "stub_subset" / "model.pt").exists()
        assert "stub_subset" not in set(pd.read_csv(res / "metrics" / "by_horizon__test.csv").model)   # not mixed in
        cov = pd.read_csv(res / "metrics" / "interval_coverage.csv").iloc[0]
        assert 0 <= cov.empirical_coverage_q10_q90 <= 1 and cov.mean_interval_width > 0


def test_group_mapping_and_shares():
    assert all(gbm_group(f) in {"sales_history", "price", "calendar", "static_ids", "horizon_index"} for f in feature_names())
    assert gbm_group("roll_mean_7") == "sales_history" and gbm_group("price_last") == "price" and gbm_group("snap") == "calendar"
    s = group_shares(pd.Series({"lag_0": 3.0, "price_last": 1.0, "wday": -2.0}), gbm_group)   # negatives clipped
    assert np.isclose(s.sum(), 1) and np.isclose(s["sales_history"], 0.75) and s["calendar"] == 0
    assert np.isnan(group_shares(pd.Series({"lag_0": 0.0}), gbm_group)).all()
    t = share_table({"a": (pd.Series({"sales_log1p": 1.0, "snap": 1.0}), lambda v: TFT_VAR_GROUP[v])})
    assert set(t.columns) == {"source", "group", "share"} and np.isclose(t.share.sum(), 1)
