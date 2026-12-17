import numpy as np
import pandas as pd

from demand_forecasting.evaluation import metrics as M


def test_basic_metrics_hand_calculated():
    y = np.array([10., 0., 5., 5.]); p = np.array([8., 1., 7., 4.])
    e = p - y                                   # -2, 1, 2, -1
    assert np.isclose(M.mae(y, p), 1.5)
    assert np.isclose(M.rmse(y, p), np.sqrt((4 + 1 + 4 + 1) / 4))
    assert np.isclose(M.wmape(y, p), 6 / 20)
    assert np.isclose(M.bias(y, p), 0.0) and np.isclose(M.relative_bias(y, p), 0.0)


def test_zero_denominators_are_nan_not_inf():
    z = np.zeros(5)
    assert np.isnan(M.wmape(z, np.ones(5))) and np.isnan(M.relative_bias(z, np.ones(5)))
    assert M.wmape(z, z) != M.wmape(z, z)        # NaN, never silently 0
    assert np.isnan(M.mae(np.array([]), np.array([])))


def test_mase_scale_and_exclusions():
    hist = np.array([1., 2., 3., 4., 5., 6., 7., 8., 10., 8., 9., 10., 11., 12.])
    sc = M.seasonal_scale(hist, 7)
    assert np.isclose(sc, np.mean(np.abs(hist[7:] - hist[:-7])))
    assert M.seasonal_scale(np.ones(30), 7) == 0.0 and np.isnan(M.seasonal_scale(np.ones(5), 7))
    v, ex = M.mase_from_scales(np.array([2., 3., 1.]), np.array([1., 0., np.nan]))
    assert v == 2.0 and ex == 2


def test_evaluate_predictions_and_grouping():
    Y = np.tile(np.arange(1, 8, dtype=float), (2, 6))
    Y[0] += np.arange(42) * 0.5                            # non-periodic: valid seasonal scale
    Y[1] = 0                                               # constant-zero series -> MASE excluded
    rows = [dict(model="m", series_idx=i, series_id=f"s{i}", origin=30, horizon=h, target_idx=30 + h,
                 date=pd.Timestamp("2020-01-01"), y_true=Y[i, min(30 + h, 41)], y_pred=Y[i, min(30 + h, 41)] + 1)
            for i in (0, 1) for h in (1, 2)]
    df = pd.DataFrame(rows)
    r = M.evaluate_predictions(df, Y, 7)
    assert np.isclose(r["mae"], 1.0) and r["n_mase_excluded"] == 1 and np.isfinite(r["mase"])
    meta = pd.DataFrame({"cat_id": ["A", "B"]})
    g = M.by_group(df, meta, "cat_id")
    assert set(g["cat_id"]) == {"A", "B"} and np.isnan(g[g.cat_id == "B"]["wmape"].iloc[0])  # zero-actual group
    assert list(M.by_horizon(df)["horizon"]) == [1, 2]


def test_demand_profile_classes_hand_checked():
    from demand_forecasting.data.profiling import demand_profile
    T = 60
    smooth = np.full(T, 10.0) + np.tile([0.0, 1.0, -1.0], 20)              # dense, low variability
    erratic = np.where(np.arange(T) % 2 == 0, 1.0, 40.0)                    # dense, high CV2
    intermittent = np.zeros(T); intermittent[::6] = 5.0                     # ADI = 6, constant size
    lumpy = np.zeros(T); lumpy[::6] = np.tile([1.0, 40.0], 5)               # ADI = 6, high CV2
    none = np.zeros(T)
    adi, cv2, cls = demand_profile(np.vstack([smooth, erratic, intermittent, lumpy, none]))
    assert list(cls) == ["smooth", "erratic", "intermittent", "lumpy", "no_demand"]
    assert np.isclose(adi[2], 6.0) and np.isclose(cv2[2], 0.0) and np.isinf(adi[4]) and np.isnan(cv2[4])
