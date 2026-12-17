import tempfile

import numpy as np
import pandas as pd

from demand_forecasting.evaluation.splits import Split, assert_no_leakage, make_split
from demand_forecasting.features.engineering import StaticEncoder, build_feature_frame, feature_matrix, feature_names
from demand_forecasting.models.gbm_model import GBMForecaster
from demand_forecasting.models.naive import MovingAverageForecaster, NaiveForecaster, SeasonalNaiveForecaster
from demand_forecasting.utils.config import ConfigError
from helpers import small_panel, tiny_panel


def test_no_future_leakage_in_features():
    """Features at origin o must be identical if everything after o is replaced by garbage."""
    p = small_panel(); o = 120
    enc = StaticEncoder().fit(p.meta)
    a = build_feature_frame(p, [o], 28, enc)
    q = small_panel()
    q.y = q.y.copy(); q.price = q.price.copy()      # panels may be read-only views
    rng = np.random.default_rng(0)
    q.y[:, o + 1:] = rng.integers(500, 900, q.y[:, o + 1:].shape)      # corrupt future sales
    q.price[:, o + 1:] = 999.0                                         # corrupt future prices
    b = build_feature_frame(q, [o], 28, enc)
    pd.testing.assert_frame_equal(a[feature_names()], b[feature_names()])
    assert not np.allclose(a["y"], b["y"])                             # only the TARGET may differ


def test_seasonal_lag_never_beyond_origin_and_horizon_alignment():
    y = np.arange(100, dtype=float)[None, :].repeat(2, 0)
    p = tiny_panel(y); o = 60
    fr = build_feature_frame(p, [o], 28, StaticEncoder().fit(p.meta))
    assert (fr["seasonal_lag_1"] <= o).all()
    assert (fr["target_idx"] == o + fr["horizon"]).all()
    assert ((fr["target_idx"] - fr["seasonal_lag_1"]) % 7 == 0).all()   # same weekday as the target
    assert (fr["y"] == fr["target_idx"]).all()


def test_origin_with_insufficient_history_raises():
    p = small_panel()
    try:
        build_feature_frame(p, [10], 28, StaticEncoder().fit(p.meta))
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_split_is_chronological_and_leak_free():
    s = make_split(420, 28, 1, 1, 7, 56)
    assert s.val_origins == [363] and s.test_origins == [391]
    assert max(s.train_origins) + 28 <= s.val_origins[0]
    assert max(s.test_train_origins) + 28 <= s.test_origins[0]
    assert s.test_origins[0] + 28 < 420
    s2 = make_split(500, 28, 3, 2, 14, 56)
    assert len(s2.val_origins) == 3 and len(s2.test_origins) == 2


def test_split_detects_overlap_and_short_data():
    s = make_split(420, 28, 1, 1, 7, 56)
    bad = Split(28, 420, s.train_origins + [350], s.val_origins, s.test_train_origins, s.test_origins)
    try:
        assert_no_leakage(bad)
    except AssertionError:
        pass
    else:
        raise AssertionError("leak not detected")
    try:
        make_split(100, 28, 1, 1, 7, 56)
    except ConfigError:
        return
    raise AssertionError("short data not rejected")


def test_baselines_hand_calculated():
    base = np.tile(np.arange(1, 8, dtype=float), 6)          # weekly pattern 1..7, 42 days
    p = tiny_panel(np.vstack([base, base * 2]))
    o = 34                                                   # y[34] = 7 (index 34 % 7 = 6)
    sn = SeasonalNaiveForecaster(7).predict(p, [o], 14)
    assert sn.shape == (28, 9) or sn.shape[0] == 14 * 2
    f0 = sn[sn.series_idx == 0].sort_values("horizon")["y_pred"].to_numpy()
    exp = np.array([base[o + h - 7 * int(np.ceil(h / 7))] for h in range(1, 15)])
    assert np.allclose(f0, exp) and f0[0] == base[(o + 1) % 7]
    nv = NaiveForecaster().predict(p, [o], 5)
    assert (nv[nv.series_idx == 1]["y_pred"] == base[o] * 2).all()
    ma = MovingAverageForecaster(7).predict(p, [o], 3)
    assert np.allclose(ma[ma.series_idx == 0]["y_pred"], base[o - 6:o + 1].mean())
    assert set(sn.columns) >= {"model", "series_id", "origin", "horizon", "date", "y_true", "y_pred"}
    first = sn[(sn.series_idx == 0) & (sn.horizon == 1)].iloc[0]
    assert pd.Timestamp(first["date"]) == p.dates[o + 1]


def test_gbm_trains_predicts_saves_loads():
    p = small_panel(n_days=220)
    s = make_split(220, 28, 1, 1, 14, 56)
    m = GBMForecaster({"max_iter": 20, "prefer_lightgbm": False}, seed=0).fit(p, s.train_origins, 28)
    assert m.backend == "sklearn_hist_gradient_boosting"        # fallback is reported honestly
    pr = m.predict(p, s.test_origins, 28)
    assert pr.shape[0] == 28 * p.n_series and (pr.y_pred >= 0).all() and pr.y_pred.notna().all()
    with tempfile.TemporaryDirectory() as d:
        m.save(d)
        m2 = GBMForecaster.load(d)
        assert m2.backend == m.backend
        assert np.allclose(m2.predict(p, s.test_origins, 28).y_pred, pr.y_pred)
    m3 = GBMForecaster({"max_iter": 20, "prefer_lightgbm": False}, seed=0).fit(p, s.train_origins, 28)
    assert np.allclose(m3.predict(p, s.test_origins, 28).y_pred, pr.y_pred)   # deterministic given seed


def test_gbm_unfitted_predict_raises():
    p = small_panel()
    try:
        GBMForecaster().predict(p, [100], 7)
    except RuntimeError:
        return
    raise AssertionError("expected RuntimeError")


def test_ablation_drops_features():
    m = GBMForecaster({"max_iter": 5}, drop_features=["price_last", "price_rel_28"])
    assert "price_last" not in m.features and "lag_0" in m.features


def test_gbm_backend_and_objective_options():
    p = small_panel(n_days=220)
    s = make_split(220, 28, 1, 1, 14, 56)
    for kw in ({"objective": "bogus"}, {"backend": "bogus"}, {"backend": "sklearn", "objective": "tweedie"}):
        try:
            GBMForecaster({"max_iter": 5, **kw}).fit(p, s.train_origins, 28); raise AssertionError(kw)
        except ValueError:
            pass
    from demand_forecasting.models.gbm_model import lightgbm_available
    if not lightgbm_available():
        try:
            GBMForecaster({"max_iter": 5, "backend": "lightgbm"}).fit(p, s.train_origins, 28); raise AssertionError
        except ImportError:
            pass                                    # explicit request never silently falls back
    for obj, early in (("poisson", False), ("regression", "auto")):
        m = GBMForecaster({"max_iter": 15, "backend": "sklearn", "objective": obj, "sklearn_early_stopping": early}).fit(p, s.train_origins, 28)
        assert m.backend == "sklearn_hist_gradient_boosting" and (m.predict(p, s.test_origins, 28).y_pred >= 0).all()


def test_gbm_drops_constant_and_all_nan_columns():
    """Aggregate hierarchy nodes have all-NaN price and constant SNAP; fit must not crash on them."""
    p = small_panel(n_days=200)
    p.price = np.full_like(p.price, np.nan)      # all-NaN price columns
    p.snap = np.zeros_like(p.snap)               # constant SNAP
    s = make_split(200, 28, 1, 1, 14, 56)
    m = GBMForecaster({"max_iter": 10, "backend": "sklearn"}).fit(p, s.train_origins, 28)
    assert {"price_last", "price_rel_28", "snap"} <= set(m.dropped_features)
    assert not set(m.dropped_features) & set(m.features)
    pr = m.predict(p, s.test_origins, 28)
    assert pr.y_pred.notna().all() and pr.shape[0] == 28 * p.n_series
    with tempfile.TemporaryDirectory() as d:
        m.save(d)
        m2 = GBMForecaster.load(d)
        assert m2.features == m.features and m2.dropped_features == m.dropped_features
        assert np.allclose(m2.predict(p, s.test_origins, 28).y_pred, pr.y_pred)
