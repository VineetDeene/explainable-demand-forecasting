import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from demand_forecasting import pipeline
from demand_forecasting.data.preprocessing import load_panel
from demand_forecasting.models.gbm_model import GBMForecaster
from helpers import fast_cfg

ROOT = Path(__file__).resolve().parents[1]


def test_end_to_end_pipeline_and_dashboard_services():
    with tempfile.TemporaryDirectory() as d:
        cfg = fast_cfg(d)
        pipeline.run(cfg, ["backtest", "explain", "hierarchy", "inventory"])
        res = Path(d) / "results" / "synthetic"
        for rel in ("metrics/metrics_overall.csv", "metrics/hierarchy_coherence.csv", "metrics/inventory_simulation.csv",
                    "explanations/summary.json", "run_metadata.json", "figures/horizon_error_test.png",
                    "predictions/gbm__test.csv.gz", "split.json"):
            assert (res / rel).exists(), rel
        m = pd.read_csv(res / "metrics" / "metrics_overall.csv")
        assert set(m.model) == {"naive", "seasonal_naive", "moving_average", "gbm"} and (m.data_source == "synthetic").all()
        assert m.wmape.between(0, 5).all()
        meta = json.loads((res / "run_metadata.json").read_text())
        assert "SYNTHETIC" in meta["label"] and meta["seed"] == 42
        coh = pd.read_csv(res / "metrics" / "hierarchy_coherence.csv")
        assert not coh[coh.method == "flat_gbm_nodes"]["coherent"].iloc[0]          # independent flat forecasts
        assert coh[~coh.method.str.startswith("flat_gbm")]["coherent"].all()        # everything else verified coherent
        assert (pd.read_csv(res / "metrics" / "inventory_simulation.csv").simulated).all()
        wr = pd.read_csv(res / "metrics" / "hierarchy_wrmsse.csv")
        assert np.isfinite(wr.wrmsse).all() and (wr.wrmsse > 0).all() and "lvl_total" in wr.columns
        assert {"flat_gbm_nodes", "mint_shrink_gbm_nodes"} <= set(wr.method)
        grp = pd.read_csv(res / "explanations" / "importance_groups.csv")
        assert {"gbm_permutation"} <= set(grp.source) and np.isclose(grp[grp.source == "gbm_permutation"].share.sum(), 1)
        sm = json.loads((res / "explanations" / "summary.json").read_text())
        assert sm["tft"]["status"] == "not_run"                              # no TFT artifact in this run
        assert "wrmsse_bottom_up" in m.columns and m[m.phase == "test"].wrmsse_bottom_up.notna().all()
        # same origins/targets/series for every model (comparability)
        keys = [pd.read_csv(res / "predictions" / f"{n}__test.csv.gz")[["series_id", "origin", "horizon"]]
                for n in ("naive", "gbm")]
        pd.testing.assert_frame_equal(keys[0], keys[1])
        # artifact reload reproduces predictions
        panel = load_panel(cfg)
        g = GBMForecaster.load(Path(d) / "artifacts" / "models" / "synthetic" / "gbm")
        sp = json.loads((res / "split.json").read_text())
        pr = g.predict(panel, sp["test_origins"], 28)
        saved = pd.read_csv(res / "predictions" / "gbm__test.csv.gz")
        assert np.allclose(pr.y_pred.to_numpy(), saved.y_pred.to_numpy(), atol=1e-6)
        # dashboard service layer (no Streamlit needed)
        sys.path.insert(0, str(ROOT / "app"))
        import services
        base = Path(d) / "results"
        assert services.available_sources(base) == ["synthetic"]
        assert "gbm" in services.models_available("synthetic", base=base)
        assert services.read_csv("m5", "metrics/metrics_overall.csv", base) is None      # missing -> None, no crash
        sid = saved.series_id.iloc[0]
        assert services.series_sigma("synthetic", "gbm", sid, base) > 0


def test_stage_independence_explain_requires_artifact():
    with tempfile.TemporaryDirectory() as d:
        cfg = fast_cfg(d)
        panel = load_panel(cfg)
        try:
            pipeline.stage_explain(cfg, panel)
        except (FileNotFoundError, OSError):
            return
        raise AssertionError("explain should fail clearly without a trained model artifact")


def test_multiple_test_windows_flow_through_all_stages():
    with tempfile.TemporaryDirectory() as d:
        cfg = fast_cfg(d)
        cfg["split"]["n_test_windows"] = 3
        cfg["hierarchy"]["reconciliation"] = ["ols", "wls_struct"]
        pipeline.run(cfg, ["backtest", "hierarchy", "inventory"])
        res = Path(d) / "results" / "synthetic"
        sp = json.loads((res / "split.json").read_text())
        assert len(sp["test_origins"]) == 3 and sp["test_origins"][1] - sp["test_origins"][0] == 28
        inv = pd.read_csv(res / "metrics" / "inventory_simulation.csv")
        assert set(inv.origin.astype(str)) == {str(o) for o in sp["test_origins"]} | {"all"}
        one = inv[(inv.policy == "baseline_trailing_mean") & (inv.service_level == 0.95)]
        per = one[one.origin.astype(str) != "all"]; pooled = one[one.origin.astype(str) == "all"].iloc[0]
        assert np.isclose(pooled.total_cost, per.total_cost.sum()) and np.isclose(pooled.stockout_rate, per.stockout_rate.mean())
        coh = pd.read_csv(res / "metrics" / "hierarchy_coherence.csv")
        assert set(coh.origin) == set(sp["test_origins"])
        assert coh[coh.method.str.startswith(("ols", "wls_struct", "bottom_up"))]["coherent"].all()
        m = pd.read_csv(res / "metrics" / "metrics_overall.csv")
        t = m[(m.phase == "test") & (m.model == "gbm")].iloc[0]
        assert t.n_rows == 3 * 28 * 48                      # every window and series scored
