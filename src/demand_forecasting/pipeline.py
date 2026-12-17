"""Stage orchestration. Each stage reads/writes artifacts so stages can be run independently."""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .data.preprocessing import SeriesPanel, load_panel
from .data.profiling import demand_profile
from .evaluation import comparisons as cmp
from .evaluation.backtesting import run_backtest
from .evaluation.metrics import wmape, mae, rmse
from .evaluation.wrmsse import wrmsse
from .evaluation.splits import make_split
from .explainability.attribution import explain_difference, occlusion_local, permutation_importance
from .explainability.faithfulness import deletion_faithfulness
from .explainability.stability import rank_stability
from .features.engineering import StaticEncoder, build_feature_frame, feature_matrix
from .hierarchy.aggregation import aggregate, build_hierarchy, coherence_error
from .hierarchy.reconciliation import reconcile
from .inventory.simulation import simulate_order_up_to
from .models.gbm_model import GBMForecaster
from .models.naive import SeasonalNaiveForecaster
from .models.registry import build_models
from .utils.config import resolve_path
from .utils.logging_utils import get_logger
from .utils.reproducibility import environment_info, set_seed

log = get_logger()


def paths(cfg: dict) -> dict[str, Path]:
    src = cfg["data"]["source"]
    res = resolve_path(cfg["output"]["results_dir"]) / src
    art = resolve_path(cfg["output"]["artifacts_dir"]) / "models" / src
    for p in (res, res / "figures", res / "explanations", res / "predictions", res / "metrics", art):
        p.mkdir(parents=True, exist_ok=True)
    return {"results": res, "artifacts": art}


def _split(cfg: dict, panel: SeriesPanel):
    f, s = cfg["forecast"], cfg["split"]
    return make_split(panel.n_days, f["horizon"], s["n_val_windows"], s["n_test_windows"],
                      s["train_origin_stride"], f["min_history"])


def _label(panel: SeriesPanel) -> str:
    return "SYNTHETIC data (not real M5)" if panel.source == "synthetic" else "real M5 data"


# ---------------------------------------------------------------------------------------- backtest
def stage_backtest(cfg: dict, panel: SeriesPanel) -> dict:
    P = paths(cfg)
    split = _split(cfg, panel)
    skipped: list = []
    res = run_backtest(panel, build_models(cfg, skipped), split, cfg["forecast"]["seasonal_period"])
    (P["results"] / "skipped_models.json").write_text(json.dumps(skipped, indent=2))
    (P["results"] / "fit_failures.json").write_text(json.dumps(res.failures, indent=2, default=str))
    res.metrics["data_source"] = panel.source
    res.metrics.to_csv(P["results"] / "metrics" / "metrics_overall.csv", index=False)
    for key, df in res.predictions.items():
        name, phase = key.split("|")
        df.to_csv(P["results"] / "predictions" / f"{name}__{phase}.csv.gz", index=False)
    cov_rows = []
    for key, q in res.quantiles.items():
        name, phase = key.split("|")
        q.to_csv(P["results"] / "predictions" / f"{name}__{phase}_quantiles.csv.gz", index=False)
        d = q[q.y_true.notna()]
        cov_rows.append({"model": name, "phase": phase, "nominal_coverage": 0.8,
                         "empirical_coverage_q10_q90": float(((d.y_true >= d.q10) & (d.y_true <= d.q90)).mean()),
                         "mean_interval_width": float((d.q90 - d.q10).mean()), "n_rows": int(len(d))})
    if cov_rows:
        pd.DataFrame(cov_rows).to_csv(P["results"] / "metrics" / "interval_coverage.csv", index=False)
    # tables/plots over models that cover ALL series; subset models get separate common-subset tables
    full = {k: v for k, v in res.predictions.items() if k.split("|")[0] not in res.subset_models}
    first_eval = min(split.val_origins + split.test_origins)       # classify on history up to the first evaluated origin
    _, _, dclass = demand_profile(panel.y[:, : first_eval + 1])
    meta_c = panel.meta.assign(demand_class=dclass)
    for phase in ("validation", "test"):
        tabs = cmp.comparison_tables(full, meta_c, phase)
        for k, t in tabs.items():
            if len(t):
                t.to_csv(P["results"] / "metrics" / f"{k}__{phase}.csv", index=False)
        if len(tabs["by_horizon"]):
            cmp.plot_horizon_error(tabs["by_horizon"], P["results"] / "figures" / f"horizon_error_{phase}.png",
                                   f"WMAPE by horizon ({phase}) - {_label(panel)}")
        if res.subset_models:
            sets = [set(v.series_idx) for k, v in res.predictions.items()
                    if k.endswith(f"|{phase}") and k.split("|")[0] in res.subset_models]
            common = set.intersection(*sets) if sets else set()
            if common:
                restricted = {k: v[v.series_idx.isin(common)] for k, v in res.predictions.items() if k.endswith(f"|{phase}")}
                ct = cmp.comparison_tables(restricted, meta_c, phase)
                for k, t in ct.items():
                    if len(t):
                        t.to_csv(P["results"] / "metrics" / f"{k}_common_subset__{phase}.csv", index=False)
    test_preds = {k: v for k, v in full.items() if k.endswith("|test")}
    cmp.plot_actual_vs_pred(test_preds, 0, P["results"] / "figures" / "actual_vs_pred_series0.png",
                            f"Series 0 test window - {_label(panel)}")
    cmp.plot_residuals(test_preds, P["results"] / "figures" / "residuals_test.png",
                       f"Residuals (test) - {_label(panel)}")
    for name, model in res.fitted.items():
        if getattr(model, "persistable", False):
            model.save(P["artifacts"] / name)
        if getattr(model, "history", None):
            cmp.plot_loss_curve(model.history, P["results"] / "figures" / f"loss_curve_{name}.png",
                                f"{name} training/early-stopping loss - {_label(panel)}")
    (P["results"] / "split.json").write_text(json.dumps(split.as_dict(), indent=2))
    panel.meta.reset_index().to_csv(P["results"] / "series_meta.csv", index=False)
    return {"metrics": res.metrics, "split": split}


def _full_models(P: dict, panel: SeriesPanel, candidates: tuple, need_validation: bool = False) -> list[str]:
    """Models among ``candidates`` whose saved test (and optionally validation) predictions cover ALL series."""
    out = []
    for m in candidates:
        files = [P["results"] / "predictions" / f"{m}__test.csv.gz"]
        if need_validation:
            files.append(P["results"] / "predictions" / f"{m}__validation.csv.gz")
        if all(f.exists() for f in files) and all(
                pd.read_csv(f, usecols=["series_idx"]).series_idx.nunique() == panel.n_series for f in files):
            out.append(m)
    return out


# --------------------------------------------------------------------------------------- explain
def stage_explain(cfg: dict, panel: SeriesPanel) -> dict:
    P = paths(cfg)
    ex = cfg.get("explainability", {})
    split = _split(cfg, panel)
    H = split.horizon
    gbm = GBMForecaster.load(P["artifacts"] / "gbm")
    log.info("explaining GBM backend=%s", gbm.backend)
    # origins with fully observed targets BEFORE the test window -> importance per origin
    origins = [o for o in range(split.test_origins[0] - H - 3 * 7, split.test_origins[0] - H + 1, 7)]
    imps, frames = {}, []
    rng = np.random.default_rng(cfg["project"]["seed"])
    for o in origins:
        fr = build_feature_frame(panel, [o], H, gbm.encoder, gbm.period)
        fr = fr[fr.y.notna()]
        if len(fr) > ex.get("max_rows", 3000):
            fr = fr.sample(ex.get("max_rows", 3000), random_state=int(rng.integers(1e9)))
        X = feature_matrix(fr)[gbm.features]
        imps[f"origin_{o}"] = permutation_importance(gbm.predict_features, X, fr.y.to_numpy(),
                                                     ex.get("n_repeats", 3), seed=o)
        frames.append((fr, X))
    pd.DataFrame(imps).to_csv(P["results"] / "explanations" / "permutation_importance_by_origin.csv")
    mean_imp = pd.DataFrame(imps).mean(axis=1).sort_values(ascending=False)
    mean_imp.rename("mean_perm_importance_mae").to_csv(P["results"] / "explanations" / "global_importance.csv")
    stab = rank_stability(imps, top_k=5)
    fr, X = frames[-1]
    faith = deletion_faithfulness(gbm.predict_features, X, mean_imp, ks=ex.get("top_k", [1, 3, 5]),
                                  seed=cfg["project"]["seed"])
    faith["deletion_curve"].to_csv(P["results"] / "explanations" / "faithfulness_deletion_curve.csv", index=False)
    faith["single_feature_shift"].rename("mean_abs_prediction_shift").to_csv(
        P["results"] / "explanations" / "single_feature_shift.csv")
    # local explanation: first row at the highest-demand series, horizon 7
    i = fr.index[(fr.horizon == 7)][int(fr[fr.horizon == 7]["y"].to_numpy().argmax())]
    loc = occlusion_local(gbm.predict_features, X.loc[[i]], X)
    loc.attrs.clear()
    loc.to_csv(P["results"] / "explanations" / "local_occlusion.csv", index=False)
    j = fr.index[(fr.horizon == 7)][0]
    explain_difference(gbm.predict_features, X.loc[[i]], X.loc[[j]]).to_csv(
        P["results"] / "explanations" / "difference_between_two_inputs.csv", index=False)
    summary = {"data_source": panel.source, "model": "gbm", "backend": gbm.backend,
               "attribution_method": "permutation importance (MAE increase) / occlusion; NOT SHAP",
               "stability": stab, "faithfulness_spearman_importance_vs_shift": faith["spearman_importance_vs_shift"],
               "faithfulness_deletion_curve": faith["deletion_curve"].to_dict("records"),
               "local_example": {"series_id": str(panel.series_ids[int(fr.loc[i, "series_idx"])]),
                                 "origin": int(fr.loc[i, "origin"]), "horizon": int(fr.loc[i, "horizon"]),
                                 "prediction": float(gbm.predict_features(X.loc[[i]])[0]),
                                 "actual": float(fr.loc[i, "y"])},
               "shap": _try_shap(gbm, X, P)}
    summary.update(_group_and_tft_explanations(cfg, panel, P, split, mean_imp))
    (P["results"] / "explanations" / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    return summary


def _group_and_tft_explanations(cfg: dict, panel: SeriesPanel, P: dict, split, mean_imp: pd.Series) -> dict:
    """Group-level shares (GBM permutation / SHAP / TFT variable selection) + TFT interpretation outputs."""
    from .explainability.groups import gbm_group, share_table, TFT_VAR_GROUP
    ex = P["results"] / "explanations"
    entries = {"gbm_permutation": (mean_imp, gbm_group)}
    if (ex / "shap_global_importance.csv").exists():
        entries["gbm_shap"] = (pd.read_csv(ex / "shap_global_importance.csv", index_col=0).iloc[:, 0], gbm_group)
    out: dict = {}
    tft_dir = P["artifacts"] / "tft"
    if (tft_dir / "model.pt").exists():
        try:
            from .models.tft_model import TFTForecaster
            tft = TFTForecaster.load(tft_dir)
            it = tft.interpret(panel, split.test_origins[0], seed=cfg["project"]["seed"])
            rows = [{"scope": sc, "variable": v, "mean_weight": float(w)} for sc, s_ in it.items() if sc != "attention"
                    for v, w in s_.items()]
            pd.DataFrame(rows).to_csv(ex / "tft_variable_selection.csv", index=False)
            it["attention"].rename("mean_attention_from_decoder").to_csv(ex / "tft_attention.csv")
            map_ = lambda v: TFT_VAR_GROUP.get(v, "other")
            entries["tft_encoder_vsn"], entries["tft_decoder_vsn"] = (it["encoder"], map_), (it["decoder"], map_)
            entries["tft_static_vsn"] = (it["static"], map_)
            out["tft"] = {"status": "computed", "origin": split.test_origins[0],
                          "note": "variable-selection / attention weights are diagnostics, not causal or necessarily faithful"}
        except ImportError as e:
            out["tft"] = {"status": "not_run", "reason": str(e)}
    else:
        out["tft"] = {"status": "not_run", "reason": "no trained TFT artifact"}
    t = share_table(entries)
    t["note"] = "shares of different quantities; not equivalent across sources"
    t.to_csv(ex / "importance_groups.csv", index=False)
    return out


def _try_shap(gbm: GBMForecaster, X: pd.DataFrame, P: dict) -> dict:
    try:
        from .explainability.shap_analysis import global_importance, shap_values
        sv = shap_values(gbm.model, X.iloc[:1000])
        global_importance(sv, gbm.features).to_csv(P["results"] / "explanations" / "shap_global_importance.csv")
        return {"status": "computed"}
    except ImportError as e:
        return {"status": "not_run", "reason": str(e)}
    except Exception as e:  # tree backend without TreeSHAP support etc. -- report, don't hide
        return {"status": "failed", "reason": f"{type(e).__name__}: {e}"}


# ------------------------------------------------------------------------------------- hierarchy
def _node_panel(panel: SeriesPanel, h, Y_nodes: np.ndarray) -> SeriesPanel:
    meta = pd.DataFrame({"item_id": "agg", "dept_id": "agg", "cat_id": "agg", "store_id": "agg",
                         "state_id": "agg"}, index=pd.Index(h.nodes["node"], name="series_id"))
    return SeriesPanel(meta, panel.dates, Y_nodes.astype(np.float32), np.full_like(Y_nodes, np.nan, dtype=np.float32),
                       panel.calendar, np.zeros_like(Y_nodes, dtype=np.float32), panel.source)


def stage_hierarchy(cfg: dict, panel: SeriesPanel) -> dict:
    P = paths(cfg)
    split = _split(cfg, panel)
    H, m = split.horizon, cfg["forecast"]["seasonal_period"]
    h = build_hierarchy(panel.meta)
    Yn = aggregate(h, panel.y)
    npanel = _node_panel(panel, h, Yn)
    sn = SeasonalNaiveForecaster(m)
    bottom_only = {m: pd.read_csv(P["results"] / "predictions" / f"{m}__test.csv.gz")
                   for m in _full_models(P, panel, ("gbm", "lstm", "tft"))}
    node_gbm, node_preds = None, {}
    if "gbm" in cfg["models"]["enabled"] and cfg["hierarchy"].get("fit_node_gbm", True):
        # One global GBM over ALL nodes (independent flat forecasts; incoherent in general).
        nm = npanel.meta.copy()
        nm["item_id"] = nm.index
        nm["dept_id"] = nm["cat_id"] = nm["store_id"] = nm["state_id"] = h.nodes["level"].to_numpy()
        npanel.meta = nm
        cache = P["results"] / "predictions" / "gbm_nodes__test.npz"
        key = json.dumps({"n_nodes": h.n_nodes, "origins": split.test_origins, "seed": cfg["project"]["seed"],
                          "gbm": cfg["models"].get("gbm"), "n_days": panel.n_days}, sort_keys=True, default=str)
        if cache.exists() and cfg["hierarchy"].get("reuse_node_forecasts", True) \
                and str(np.load(cache, allow_pickle=False)["key"]) == key:
            z = np.load(cache, allow_pickle=False)
            node_preds = {o: z[f"o{o}"] for o in split.test_origins}
            node_gbm = True                       # marker: forecasts available (loaded from cache)
            log.info("reusing cached node-GBM forecasts (%s); delete it to refit", cache.name)
        else:
            node_gbm_model = GBMForecaster(cfg["models"].get("gbm"), cfg["project"]["seed"], m)
            node_gbm_model.fit(npanel, split.test_train_origins, H)
            for o in split.test_origins:
                pr = node_gbm_model.predict(npanel, [o], H)
                node_preds[o] = pr.pivot(index="series_idx", columns="horizon", values="y_pred").sort_index().to_numpy()
            np.savez(cache, key=np.array(key), **{f"o{o}": v for o, v in node_preds.items()})
            node_gbm = True
    rows, coh, wr = [], [], []
    for o in split.test_origins:
        base = sn.predict(npanel, [o], H)
        base_mat = base.pivot(index="series_idx", columns="horizon", values="y_pred").to_numpy()  # (nodes,H)
        actual = Yn[:, o + 1: o + H + 1]
        # in-sample one-step seasonal residuals up to origin (approximation of h-step residuals)
        hist = Yn[:, : o + 1]
        resid = (hist[:, m:] - hist[:, :-m]).T   # proxy residuals (seasonal-naive one-step), see limitations
        # Seasonal naive is LINEAR, hence already coherent: kept only as a sanity check
        # (reconciling coherent forecasts must be the identity, which tests verify).
        methods: dict[str, np.ndarray] = {"flat_seasonal_naive": base_mat,
                                          "bottom_up_seasonal_naive": aggregate(h, base_mat[h.level_index("item_store")])}
        if node_gbm is not None and o in node_preds:
            nb = node_preds[o]                                   # (n_nodes, H) independent flat forecasts
            methods["flat_gbm_nodes"] = nb
            methods["bottom_up_gbm_nodes"] = aggregate(h, nb[h.level_index("item_store")])
            for meth in cfg["hierarchy"]["reconciliation"]:
                try:
                    methods[f"{meth}_gbm_nodes"] = reconcile(h, nb, meth, resid, True,
                                                             cfg["hierarchy"]["max_dense_cells"])
                except MemoryError as e:
                    log.warning("skipping %s: %s", meth, e)
        for mname, dfm in bottom_only.items():
            g = dfm[dfm.origin == o].pivot(index="series_idx", columns="horizon", values="y_pred")
            methods[f"bottom_up_{mname}_bottom_only"] = aggregate(h, g.sort_index().to_numpy())
        for name, F in methods.items():
            c = coherence_error(h, F) if F.shape[0] == h.n_nodes else {}
            coh.append({"origin": o, "method": name, **c})
            w = wrmsse(h, panel.y, panel.price, o, F, H)
            wr.append({"origin": o, "method": name, "wrmsse": w["wrmsse"], "n_excluded_nodes": w["n_excluded_nodes"],
                       **{f"lvl_{k}": v for k, v in w["per_level"].items()}})
            for lvl in h.nodes["level"].unique():
                idx = h.level_index(lvl)
                rows.append({"origin": o, "method": name, "level": lvl, "wmape": wmape(actual[idx], F[idx]),
                             "mae": mae(actual[idx], F[idx]), "rmse": rmse(actual[idx], F[idx])})
    hm = pd.DataFrame(rows)
    hm["data_source"] = panel.source
    hm.to_csv(P["results"] / "metrics" / "hierarchy_by_level.csv", index=False)
    pd.DataFrame(coh).assign(data_source=panel.source).to_csv(P["results"] / "metrics" / "hierarchy_coherence.csv", index=False)
    pd.DataFrame(wr).assign(data_source=panel.source).to_csv(P["results"] / "metrics" / "hierarchy_wrmsse.csv", index=False)
    h.nodes.to_csv(P["results"] / "metrics" / "hierarchy_nodes.csv", index=False)
    return {"by_level": hm, "coherence": pd.DataFrame(coh)}


# -------------------------------------------------------------------------------------- inventory
def stage_inventory(cfg: dict, panel: SeriesPanel) -> pd.DataFrame:
    """Simulate every test window; rows carry ``origin`` plus pooled rows with origin='all'
    (rates/averages = mean over windows; unmet units, orders and cost = sum over windows)."""
    P = paths(cfg)
    inv = cfg["inventory"]
    split = _split(cfg, panel)
    H = split.horizon
    rd = P["results"] / "predictions"
    def fmat(model: str, o: int) -> np.ndarray:
        d = pd.read_csv(rd / f"{model}__test.csv.gz")
        d = d[d.origin == o].pivot(index="series_idx", columns="horizon", values="y_pred")
        return d.sort_index().to_numpy()
    def val_rmse(model: str) -> np.ndarray:   # validation precedes every test window -> no leakage
        d = pd.read_csv(rd / f"{model}__validation.csv.gz")
        d = d.assign(se=(d.y_pred - d.y_true) ** 2).groupby("series_idx")["se"].mean()
        return np.sqrt(d.sort_index().to_numpy())
    models = _full_models(P, panel, ("seasonal_naive", "gbm", "lstm", "tft"), need_validation=True)
    sig_val = {m: val_rmse(m) for m in models}
    sls = sorted({0.90, 0.95, 0.99, float(inv["service_level"])})
    rows = []
    for o in split.test_origins:
        demand = panel.y[:, o + 1: o + H + 1].astype(float)
        trailing_std = panel.y[:, o - 27: o + 1].std(axis=1)
        policies = {"baseline_trailing_mean": (fmat("moving_average", o), trailing_std)}
        for mdl in models:
            policies[f"forecast_{mdl}"] = (fmat(mdl, o), sig_val[mdl])
        for sl in sls:
            for name, (fc, sig) in policies.items():
                r = simulate_order_up_to(demand, fc, sig, int(inv["lead_time_days"]), int(inv.get("review_period_days", 1)),
                                         sl, inv["holding_cost_per_unit_day"], inv["stockout_cost_per_unit"],
                                         inv["order_cost"], inv.get("initial_inventory", "order_up_to"))
                rows.append({"policy": name, "service_level": sl, "lead_time_days": inv["lead_time_days"], "origin": o,
                             "data_source": panel.source, "simulated": True, **r})
    df = pd.DataFrame(rows)
    if df.origin.nunique() > 1:
        sums = ["unmet_units", "n_orders", "total_cost"]
        agg = {c: ("sum" if c in sums else "mean") for c in
               ["stockout_rate", "fill_rate", "unmet_units", "avg_inventory_units", "avg_excess_units", "n_orders", "total_cost"]}
        pooled = df.groupby(["policy", "service_level", "lead_time_days", "data_source", "simulated"], as_index=False).agg(agg)
        pooled["origin"] = "all"
        df = pd.concat([df.assign(origin=df.origin.astype(str)), pooled], ignore_index=True)
    df.to_csv(P["results"] / "metrics" / "inventory_simulation.csv", index=False)
    return df


# --------------------------------------------------------------------------------------- metadata
def write_metadata(cfg: dict, panel: SeriesPanel, stages: list[str], seconds: float) -> None:
    P = paths(cfg)
    meta = {"data_source": panel.source, "label": _label(panel), "stages": stages,
            "n_series": panel.n_series, "n_days": panel.n_days, "date_range": [str(panel.dates[0].date()), str(panel.dates[-1].date())],
            "seed": cfg["project"]["seed"], "config": cfg, "environment": environment_info(),
            "created_utc": datetime.now(timezone.utc).isoformat(), "wall_seconds": seconds,
            "skipped_models": json.loads((P["results"] / "skipped_models.json").read_text())
            if (P["results"] / "skipped_models.json").exists() else [],
            "notes": ["WRMSSE here follows the M5 formula on the chosen subset/windows: NOT comparable with the official leaderboard.",
                      "Inventory results are SIMULATED under configured assumptions (not M5 fields).",
                      "Explanations are permutation/occlusion diagnostics unless shap_global_importance.csv exists."]}
    (P["results"] / "run_metadata.json").write_text(json.dumps(meta, indent=2, default=str))


def run(cfg: dict, stages: list[str]) -> None:
    t0 = time.perf_counter()
    set_seed(cfg["project"]["seed"])
    panel = load_panel(cfg)
    log.info("panel: %d series x %d days (%s)", panel.n_series, panel.n_days, _label(panel))
    for s in stages:
        log.info("=== stage: %s", s)
        {"backtest": stage_backtest, "explain": stage_explain, "hierarchy": stage_hierarchy,
         "inventory": stage_inventory}[s](cfg, panel)
    write_metadata(cfg, panel, stages, time.perf_counter() - t0)
