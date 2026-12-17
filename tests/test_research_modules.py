import numpy as np
import pandas as pd

from demand_forecasting.explainability.attribution import explain_difference, occlusion_local, permutation_importance
from demand_forecasting.explainability.faithfulness import deletion_faithfulness
from demand_forecasting.explainability.stability import rank_stability
from demand_forecasting.explainability import shap_analysis
from demand_forecasting.hierarchy.aggregation import aggregate, build_hierarchy, coherence_error
from demand_forecasting.hierarchy.reconciliation import reconcile, shrinkage_covariance
from demand_forecasting.inventory.policies import recommend, z_value
from demand_forecasting.inventory.simulation import simulate_order_up_to
from helpers import small_panel


def _toy():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=600), "b": rng.normal(size=600), "c": rng.normal(size=600)})
    y = 5 * X["a"].to_numpy() + 0.5 * X["b"].to_numpy()
    return X, y, (lambda d: 5 * d["a"].to_numpy() + 0.5 * d["b"].to_numpy())


def test_permutation_importance_ranks_true_driver_first():
    X, y, f = _toy()
    imp = permutation_importance(f, X, y, n_repeats=2, seed=1)
    assert imp.index[0] == "a" and imp["c"] == 0.0 and imp["a"] > imp["b"]


def test_occlusion_and_difference_outputs():
    X, y, f = _toy()
    loc = occlusion_local(f, X.iloc[[0]], X)
    assert set(loc.columns) >= {"feature", "contribution"} and loc.loc[0, "feature"] in {"a", "b"}
    assert abs(loc[loc.feature == "c"]["contribution"].iloc[0]) < 1e-12
    d = explain_difference(f, X.iloc[[0]], X.iloc[[1]])
    assert d.loc[d.feature == "c", "delta_pred_if_swapped"].iloc[0] == 0


def test_stability_extremes_and_errors():
    a = pd.Series({"x": 3., "y": 2., "z": 1., "w": 0.})
    same = rank_stability({"o1": a, "o2": a * 2}, top_k=2)
    assert np.isclose(same["mean_spearman"], 1.0) and same["mean_topk_jaccard"] == 1.0
    rev = rank_stability({"o1": a, "o2": -a}, top_k=2)
    assert np.isclose(rev["mean_spearman"], -1.0)
    const = rank_stability({"o1": a, "o2": a * 0}, top_k=2)
    assert const["n_pairs_skipped"] == 1 and np.isnan(const["mean_spearman"])
    try:
        rank_stability({"o1": a}); raise AssertionError
    except ValueError:
        pass


def test_faithfulness_detects_true_driver():
    X, y, f = _toy()
    good = deletion_faithfulness(f, X, pd.Series({"a": 3., "b": 2., "c": 1.}), ks=[1], n_random=15, seed=0)
    assert good["deletion_curve"].loc[0, "ratio_top_over_random"] > 1 and good["spearman_importance_vs_shift"] > 0.9
    bad = deletion_faithfulness(f, X, pd.Series({"c": 3., "b": 2., "a": 1.}), ks=[1], n_random=15, seed=0)
    assert bad["deletion_curve"].loc[0, "shift_top_k"] < good["deletion_curve"].loc[0, "shift_top_k"]
    assert bad["spearman_importance_vs_shift"] < 0


def test_shap_missing_dependency_is_explicit():
    try:
        import shap  # noqa: F401
        return                                   # if installed, real verification is done by scripts/explain checks
    except ImportError:
        pass
    try:
        shap_analysis.shap_values(object(), pd.DataFrame({"a": [1]}))
    except ImportError as e:
        assert "pip install shap" in str(e)
    else:
        raise AssertionError("expected ImportError")


def test_hierarchy_summing_matrix_and_coherence():
    p = small_panel(n_days=60)
    h = build_hierarchy(p.meta)
    assert h.S.shape[1] == p.n_series
    assert np.allclose(h.S[h.level_index("total")].toarray(), 1)
    Y = aggregate(h, p.y)
    assert np.allclose(Y[h.level_index("total")][0], p.y.sum(0))
    for lvl in h.nodes["level"].unique():                         # every level partitions the bottom series
        assert np.allclose(Y[h.level_index(lvl)].sum(0), p.y.sum(0))
    assert coherence_error(h, Y)["coherent"]
    bad = Y.copy(); bad[0] += 5
    ce = coherence_error(h, bad)
    assert not ce["coherent"] and ce["max_abs_gap"] >= 5 - 1e-9


def test_reconciliation_is_coherent_and_idempotent_on_coherent_input():
    p = small_panel(n_days=120)
    h = build_hierarchy(p.meta)
    Y = aggregate(h, p.y)
    rng = np.random.default_rng(0)
    base = np.clip(Y[:, 100:107] + rng.normal(0, 2, Y[:, 100:107].shape), 0, None)
    assert not coherence_error(h, base)["coherent"]
    resid = (Y[:, 7:100] - Y[:, :93]).T
    for meth in ("ols", "wls_struct", "wls_var", "mint_shrink"):
        r = reconcile(h, base, meth, resid, nonneg=True)
        assert coherence_error(h, r)["coherent"], meth
        assert (r >= -1e-9).all()
        coh = Y[:, 100:107]
        assert np.allclose(reconcile(h, coh, meth, resid, nonneg=False), coh, atol=1e-6), meth


def test_reconcile_errors_and_shrinkage_properties():
    p = small_panel(n_days=60); h = build_hierarchy(p.meta)
    for fn in (lambda: reconcile(h, np.zeros((3, 2)), "ols"),
               lambda: reconcile(h, np.zeros((h.n_nodes, 2)), "mint_shrink"),
               lambda: reconcile(h, np.zeros((h.n_nodes, 2)), "bogus", np.ones((20, h.n_nodes))),
               lambda: reconcile(h, np.zeros((h.n_nodes, 2)), "ols", max_dense_cells=10)):
        try:
            fn(); raise AssertionError("no error")
        except (ValueError, MemoryError):
            pass
    R = np.random.default_rng(0).normal(size=(40, 6))
    W, lam = shrinkage_covariance(R)
    assert 0 <= lam <= 1 and np.allclose(W, W.T) and np.linalg.eigvalsh(W).min() > 0


def test_inventory_formulas_hand_calculated():
    r = recommend(np.full(10, 10.0), 4, 0.95, 1, daily_sigma=3.0, inventory_position=30.0)
    z = z_value(0.95)
    assert np.isclose(r.expected_lead_time_demand, 40) and np.isclose(r.safety_stock, z * 3 * np.sqrt(5))
    assert np.isclose(r.reorder_point, 40 + z * 3 * 2) and np.isclose(r.order_up_to_level, 50 + z * 3 * np.sqrt(5))
    assert np.isclose(r.suggested_order_qty, r.order_up_to_level - 30) and r.order_now
    assert 0.5 < r.stockout_risk_lead_time < 1
    far = recommend(np.full(10, 10.0), 4, 0.95, 1, daily_sigma=3.0, inventory_position=500.0)
    assert far.suggested_order_qty == 0 and not far.order_now and far.stockout_risk_lead_time < 1e-6
    assert "assumptions" in r.explanation
    emp = recommend(np.full(10, 10.0), 4, 0.9, 1, method="empirical", sigma_protection=7., sigma_lead_time=6.)
    assert np.isclose(emp.safety_stock, z_value(0.9) * 7)


def test_inventory_validation_errors():
    ok = np.full(5, 1.0)
    for kw in ({"lead_time_days": 0}, {"service_level": 1.0}, {"service_level": 0.3}):
        args = dict(daily_forecast=ok, lead_time_days=2, service_level=0.9, daily_sigma=1.0); args.update(kw)
        try:
            recommend(**args); raise AssertionError(kw)
        except ValueError:
            pass
    for bad in (dict(daily_forecast=np.ones(2), lead_time_days=3, service_level=.9, daily_sigma=1.),
                dict(daily_forecast=-ok, lead_time_days=2, service_level=.9, daily_sigma=1.),
                dict(daily_forecast=ok, lead_time_days=2, service_level=.9),
                dict(daily_forecast=ok, lead_time_days=2, service_level=.9, daily_sigma=1., method="x")):
        try:
            recommend(**bad); raise AssertionError(bad)
        except ValueError:
            pass


def test_simulation_properties():
    rng = np.random.default_rng(0)
    D = rng.poisson(10, (30, 28)).astype(float)
    F, sig = np.full_like(D, 10.0), np.full(30, 3.2)
    kw = dict(lead_time=3, review_period=1, holding_cost=.02, stockout_cost=1., order_cost=2.)
    lo = simulate_order_up_to(D, F, sig, service_level=0.80, **kw)
    hi = simulate_order_up_to(D, F, sig, service_level=0.99, **kw)
    assert hi["stockout_rate"] < lo["stockout_rate"] and hi["avg_inventory_units"] > lo["avg_inventory_units"]
    zero = simulate_order_up_to(np.zeros((3, 10)), np.zeros((3, 10)), np.zeros(3), service_level=0.9, **kw)
    assert zero["unmet_units"] == 0 and zero["total_cost"] == 0
    # no initial stock and no ordering ability within horizon -> unmet for first L days
    cold = simulate_order_up_to(np.full((1, 6), 5.0), np.full((1, 6), 5.0), np.zeros(1), 3, 1, 0.9, 0, 1, 0, "zero")
    assert cold["unmet_units"] >= 15 - 1e-9          # days 0..2 cannot be served
    a = simulate_order_up_to(D, F, sig, service_level=0.9, **kw)
    assert a == simulate_order_up_to(D, F, sig, service_level=0.9, **kw)        # deterministic


def test_shrinkage_matches_reference_and_scales_in_memory():
    """Memory-efficient shrinkage must equal the direct (T,n,n) formulation on small data."""
    rng = np.random.default_rng(3)
    R = rng.normal(size=(60, 7)) @ rng.normal(size=(7, 7))
    W, lam = shrinkage_covariance(R)
    T, n = R.shape
    Rc = R - R.mean(0); sd = Rc.std(0, ddof=1); Z = Rc / sd
    corr = Z.T @ Z / (T - 1)
    prods = Z[:, :, None] * Z[:, None, :]
    var_r = (T / (T - 1) ** 3) * ((prods - prods.mean(0)) ** 2).sum(0)
    off = ~np.eye(n, dtype=bool)
    lam_ref = float(np.clip(var_r[off].sum() / (corr[off] ** 2).sum(), 0, 1))
    assert np.isclose(lam, lam_ref)
    cs = corr.copy(); cs[off] *= (1 - lam_ref)
    assert np.allclose(W, (cs * np.outer(sd, sd) + (cs * np.outer(sd, sd)).T) / 2)
    import tracemalloc
    tracemalloc.start(); shrinkage_covariance(rng.normal(size=(1800, 400))); peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 400 * 1024 ** 2          # old formulation would need 1800*400*400*8 B = 2.3 GB


def test_wrmsse_hand_calculated():
    import scipy.sparse as sp
    from demand_forecasting.evaluation.wrmsse import node_scales, revenue_weights, wrmsse
    from demand_forecasting.hierarchy.aggregation import Hierarchy
    # 2 bottom series + total; two "levels": total, item_store (bottom)
    S = sp.csr_matrix(np.array([[1., 1.], [1., 0.], [0., 1.]]))
    nodes = pd.DataFrame({"node": ["total", "a", "b"], "level": ["total", "item_store", "item_store"]})
    h = Hierarchy(S, nodes, 2)
    T, o, H = 40, 31, 4
    ya = np.arange(T, dtype=float) % 5            # diffs: +1,+1,+1,+1,-4 repeating
    yb = np.full(T, 2.0); yb[o + 1:] = 3.0       # constant history -> scale 0 -> excluded
    y = np.vstack([ya, yb])
    price = np.vstack([np.full(T, 2.0), np.full(T, 1.0)])
    # scale of a: diffs of ya[0..31]; first nonzero at index 1
    seg = ya[1:o + 1]
    sc_a = np.mean(np.diff(seg) ** 2)
    Y = np.vstack([y.sum(0), y[0], y[1]])
    assert np.isclose(node_scales(Y[:, :o + 1])[1], sc_a) and node_scales(Y[:, :o + 1])[2] == 0
    fc = np.vstack([Y[0, o + 1:o + 1 + H] + 1, Y[1, o + 1:o + 1 + H] + 2, Y[2, o + 1:o + 1 + H]])  # errors: +1, +2, 0
    r = wrmsse(h, y, price, o, fc, H)
    sc_tot = np.mean(np.diff(Y[0, 0:o + 1]) ** 2)     # total is non-zero from index 0 (b is constant 2)
    rm_tot, rm_a = np.sqrt(1.0 / sc_tot), np.sqrt(4.0 / sc_a)
    # level 'total': weight 1 ; level 'item_store': b excluded (scale 0) -> only a, renormalised weight 1
    assert np.isclose(r["per_level"]["total"], rm_tot) and np.isclose(r["per_level"]["item_store"], rm_a)
    assert np.isclose(r["wrmsse"], (rm_tot + rm_a) / 2) and r["n_excluded_nodes"] == 1
    w = revenue_weights(h, y[:, o - 27:o + 1], price[:, o - 27:o + 1])
    rev = np.array([y[0, o-27:o+1].sum() * 2, y[1, o-27:o+1].sum() * 1])
    assert np.isclose(w[1], rev[0] / rev.sum()) and np.isclose(w[0], 1.0)
    try:
        wrmsse(h, y, price, o, fc[:, :3], H); raise AssertionError
    except ValueError:
        pass
    perfect = wrmsse(h, y, price, o, np.vstack([Y[0, o+1:o+1+H], Y[1, o+1:o+1+H], Y[2, o+1:o+1+H]]), H)
    assert perfect["wrmsse"] == 0.0
