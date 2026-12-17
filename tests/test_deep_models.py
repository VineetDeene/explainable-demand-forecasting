"""LSTM / TFT / SARIMAX tests. They SKIP when torch / statsmodels are missing (as in the dev sandbox).
STATUS: written but never executed by the author; run `python scripts/smoke_deep_models.py` on your machine."""
import tempfile
import unittest

import numpy as np

from demand_forecasting.evaluation.splits import make_split
from helpers import small_panel


def _need(mod: str):
    try:
        return __import__(mod)
    except ImportError:
        raise unittest.SkipTest(f"{mod} not installed")


def _setup():
    p = small_panel(n_days=230, items_per_dept=1)          # 12 series
    sp = make_split(230, 28, 1, 1, 7, 56)
    return p, sp


def _check_pred(pr, p, sp):
    assert len(pr) == 28 * p.n_series * len(sp.test_origins) and np.isfinite(pr.y_pred).all() and (pr.y_pred >= 0).all()


def test_deep_window_source_has_no_future_leakage():
    _need("torch")
    from demand_forecasting.features.engineering import StaticEncoder
    from demand_forecasting.models.deep_common import WindowSource
    p = small_panel(n_days=200, items_per_dept=1); o = 100
    enc = StaticEncoder().fit(p.meta)
    s, os_ = np.arange(p.n_series), np.full(p.n_series, o)
    a = WindowSource(p, enc, 56, 28, 1.0, 1.0).batch(s, os_)
    q = small_panel(n_days=200, items_per_dept=1)
    q.y = q.y.copy(); q.price = q.price.copy()
    q.y[:, o + 1:] = 777; q.price[:, o + 1:] = 99.0           # corrupt everything after the origin
    b = WindowSource(q, enc, 56, 28, 1.0, 1.0).batch(s, os_)
    assert np.array_equal(a["past"], b["past"]) and np.array_equal(a["fut"], b["fut"])   # inputs unchanged
    assert not np.array_equal(a["target"], b["target"])                                  # only the target differs
    assert a["past"].shape == (p.n_series, 56, 9) and a["fut"].shape == (p.n_series, 28, 6)


def test_deep_lstm_trains_predicts_saves_loads():
    _need("torch")
    from demand_forecasting.models.lstm_model import LSTMForecaster
    p, sp = _setup()
    m = LSTMForecaster({"epochs": 2, "hidden": 16, "max_samples_per_epoch": 600, "batch_size": 128, "device": "cpu"}, seed=0)
    m.fit(p, sp.train_origins, 28)
    pr = m.predict(p, sp.test_origins, 28)
    _check_pred(pr, p, sp)
    assert len(m.history) >= 1 and all(np.isfinite(h["val_loss"]) for h in m.history)
    with tempfile.TemporaryDirectory() as d:
        m.save(d)
        m2 = LSTMForecaster.load(d, device="cpu")
        assert np.allclose(m2.predict(p, sp.test_origins, 28).y_pred, pr.y_pred, atol=1e-4)
    try:
        m.predict(p, sp.test_origins, 14); raise AssertionError("horizon mismatch must raise")
    except ValueError:
        pass


def test_deep_tft_trains_quantiles_interpretation_saves_loads():
    _need("torch")
    from demand_forecasting.models.tft_model import TFTForecaster
    p, sp = _setup()
    m = TFTForecaster({"epochs": 2, "d_model": 16, "heads": 2, "max_samples_per_epoch": 400, "batch_size": 64,
                       "device": "cpu"}, seed=0)
    m.fit(p, sp.train_origins, 28)
    pr = m.predict(p, sp.test_origins, 28)
    _check_pred(pr, p, sp)
    q = m.predict_quantiles(p, sp.test_origins, 28)
    assert len(q) == len(pr) and (q.q10 <= q.q50 + 1e-6).all() and (q.q50 <= q.q90 + 1e-6).all()   # non-crossing
    assert np.allclose(q.q50.to_numpy(), pr.y_pred.to_numpy(), atol=1e-4)                            # median == point forecast
    it = m.interpret(p, sp.test_origins[0], max_series=8)
    for k in ("static", "encoder", "decoder"):
        assert np.isclose(it[k].sum(), 1.0, atol=1e-4), k          # softmax selection weights
    assert it["attention"].shape[0] == 56 + 28 and (it["attention"] >= 0).all()
    with tempfile.TemporaryDirectory() as d:
        m.save(d)
        m2 = TFTForecaster.load(d, device="cpu")
        assert np.allclose(m2.predict(p, sp.test_origins, 28).y_pred, pr.y_pred, atol=1e-4)


def test_deep_tft_attention_is_causal():
    _need("torch")
    import torch
    from demand_forecasting.models.tft_model import TFTNet
    net = TFTNet([4, 4, 4, 4, 4], horizon=6, lookback=10, d=16, heads=2, dropout=0.0).eval()
    past, fut = torch.randn(3, 10, 9), torch.randn(3, 6, 6)
    st = torch.zeros(3, 5, dtype=torch.long)
    _, it = net(past, fut, st, return_interp=True)
    att = it["attention"]                                              # (B,16,16)
    assert att.shape == (3, 16, 16) and torch.allclose(att.sum(-1), torch.ones(3, 16), atol=1e-5)
    assert float(torch.triu(att, diagonal=1).abs().max()) == 0.0       # no attention to the future


def test_deep_sarimax_subset_and_failures_recorded():
    _need("statsmodels")
    from demand_forecasting.models.statistical import SARIMAXForecaster
    p, sp = _setup()
    m = SARIMAXForecaster({"max_series": 3, "history_days": 150, "maxiter": 20}, seed=0)
    m.fit(p, sp.train_origins, 28)
    assert len(m.subset_series_idx) == 3
    pr = m.predict(p, sp.test_origins[:1], 28)
    assert set(pr.series_idx) <= set(m.subset_series_idx) and np.isfinite(pr.y_pred).all() and (pr.y_pred >= 0).all()
    assert len(pr) + 28 * len({f["series_idx"] for f in m.failures}) == 28 * 3         # every series either predicted or recorded
