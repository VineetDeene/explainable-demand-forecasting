import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from demand_forecasting.data import preprocessing as pp
from demand_forecasting.data.ingestion import DataNotFoundError, discover_files, select_subset
from demand_forecasting.data.synthetic import generate_synthetic_m5, write_synthetic_m5
from demand_forecasting.data.validation import validate_all
from demand_forecasting.utils.config import ConfigError, ROOT, load_config, validate_config
from helpers import small_panel


def raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc:
        return True
    return False


def test_config_loads_and_merges():
    cfg = load_config(ROOT / "configs" / "sample.yaml")
    assert cfg["data"]["source"] == "synthetic" and cfg["models"]["gbm"]["learning_rate"] == 0.05


def test_config_validation_errors():
    cfg = load_config()
    bad = {**cfg, "inventory": {**cfg["inventory"], "service_level": 1.2}}
    assert raises(ConfigError, validate_config, bad)
    bad = {**cfg, "models": {**cfg["models"], "enabled": ["bogus_model"]}}
    assert raises(ConfigError, validate_config, bad)
    bad = {k: v for k, v in cfg.items() if k != "forecast"}
    assert raises(ConfigError, validate_config, bad)


def test_missing_m5_files_raise_not_fallback():
    with tempfile.TemporaryDirectory() as d:
        assert raises(DataNotFoundError, discover_files, d)
        cfg = load_config(); cfg["data"]["raw_dir"] = d
        assert raises(DataNotFoundError, pp.load_panel, cfg)   # real mode must NOT silently use synthetic


def test_validation_accepts_synthetic_and_flags_problems():
    r = generate_synthetic_m5(n_days=60, items_per_dept=1)
    assert validate_all(r["sales"], r["calendar"], r["prices"]).ok
    s = r["sales"].copy(); s.loc[0, "d_3"] = -1
    assert not validate_all(s, r["calendar"], r["prices"]).ok
    s = pd.concat([r["sales"], r["sales"].iloc[[0]]])
    assert any("duplicate" in e for e in validate_all(s, r["calendar"], r["prices"]).errors)
    c = r["calendar"].drop(columns=["snap_CA"])
    assert not validate_all(r["sales"], c, r["prices"]).ok
    c = r["calendar"].drop(index=5)
    assert not validate_all(r["sales"], c, r["prices"]).ok          # non-consecutive dates
    p = pd.concat([r["prices"], r["prices"].iloc[[0]]])
    assert not validate_all(r["sales"], r["calendar"], p).ok       # duplicate price key


def test_wide_to_long_and_join_cardinality():
    r = generate_synthetic_m5(n_days=40, items_per_dept=1)
    long = pp.wide_to_long(r["sales"])
    assert len(long) == len(r["sales"]) * 40
    j = pp.join_calendar_prices(long, r["calendar"], r["prices"])
    assert len(j) == len(long) and j["date"].notna().all()
    dup_cal = pd.concat([r["calendar"], r["calendar"].iloc[[0]]])
    assert raises(Exception, pp.join_calendar_prices, long, dup_cal, r["prices"])   # many_to_one violated


def test_missing_price_stays_nan_and_zero_sales_kept():
    p = small_panel()
    assert np.isnan(p.price).any()                     # not-yet-sold weeks are NaN, never 0
    assert not (p.price[~np.isnan(p.price)] <= 0).any()
    assert (p.y == 0).any() and not np.isnan(p.y).any()
    assert p.price.shape == p.y.shape == p.snap.shape


def test_subset_is_seeded_and_filters():
    r = generate_synthetic_m5(n_days=40, items_per_dept=3)
    a = select_subset(r["sales"], 10, seed=3); b = select_subset(r["sales"], 10, seed=3)
    assert list(a["id"]) == list(b["id"]) and len(a) == 10
    only = select_subset(r["sales"], stores=["CA_1"])
    assert set(only["store_id"]) == {"CA_1"}


def test_synthetic_files_roundtrip_and_deterministic():
    with tempfile.TemporaryDirectory() as d:
        paths = write_synthetic_m5(d, n_days=30, items_per_dept=1)
        assert all(Path(p).exists() for p in paths.values()) and (Path(d) / "SYNTHETIC_DATA_NOTICE.txt").exists()
    a = generate_synthetic_m5(n_days=30, items_per_dept=1, seed=5)["sales"]
    b = generate_synthetic_m5(n_days=30, items_per_dept=1, seed=5)["sales"]
    assert a.equals(b)
