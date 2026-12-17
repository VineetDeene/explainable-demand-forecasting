#!/usr/bin/env python
"""Diagnose GBM backend/objective differences on the VALIDATION window only (never the test window).
python scripts/diagnose_gbm.py --config configs/sample.yaml [--source m5 --max-series 300]
Writes results/<source>/diagnostics/gbm_sweep.csv. LightGBM rows are skipped (and reported) if not installed.
Columns: wmape/rmse, ratio = sum(pred)/sum(actual) (scale/bias check: ~1 is healthy), corr (shape check)."""
from __future__ import annotations

import argparse, itertools, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from demand_forecasting.data.preprocessing import load_panel
from demand_forecasting.evaluation.metrics import rmse, wmape
from demand_forecasting.evaluation.splits import make_split
from demand_forecasting.models.gbm_model import GBMForecaster, lightgbm_available
from demand_forecasting.models.naive import MovingAverageForecaster
from demand_forecasting.pipeline import paths
from demand_forecasting.utils.config import load_config, validate_config


def grid(lgb_ok: bool):
    for early in ("auto", False):                                   # sklearn reference rows
        for obj in ("poisson", "regression"):
            yield dict(backend="sklearn", objective=obj, sklearn_early_stopping=early)
    if not lgb_ok:
        return
    for obj, n, lr in itertools.product(("poisson", "regression", "tweedie"), (120, 600), (0.05, 0.1)):
        yield dict(backend="lightgbm", objective=obj, max_iter=n, learning_rate=lr)
    for mds in (0.7, 2.0, 5.0):
        yield dict(backend="lightgbm", objective="poisson", max_iter=600, learning_rate=0.1,
                   lgbm_params={"poisson_max_delta_step": mds})
    yield dict(backend="lightgbm", objective="poisson", max_iter=600, learning_rate=0.1,
               lgbm_params={"min_child_samples": 20, "max_bin": 255})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", nargs="*", default=[])
    ap.add_argument("--source", choices=["m5", "synthetic"])
    ap.add_argument("--max-series", type=int)
    a = ap.parse_args()
    cfg = load_config(*a.config)
    if a.source: cfg["data"]["source"] = a.source
    if a.max_series: cfg["data"]["max_series"] = a.max_series
    validate_config(cfg)
    panel = load_panel(cfg)
    f, s = cfg["forecast"], cfg["split"]
    sp = make_split(panel.n_days, f["horizon"], s["n_val_windows"], s["n_test_windows"], s["train_origin_stride"], f["min_history"])
    lgb_ok = lightgbm_available()
    print(f"data={panel.source} series={panel.n_series} lightgbm_installed={lgb_ok}")
    if not lgb_ok:
        print("NOTE: LightGBM not installed -> only sklearn reference rows are run.")
    rows = []
    ma = MovingAverageForecaster(cfg["models"].get("moving_average_window", 28)).predict(panel, sp.val_origins, sp.horizon)
    rows.append(dict(config="moving_average (reference)", wmape=wmape(ma.y_true, ma.y_pred), rmse=rmse(ma.y_true, ma.y_pred),
                     ratio=ma.y_pred.sum() / ma.y_true.sum(), corr=np.corrcoef(ma.y_true, ma.y_pred)[0, 1], seconds=0.0))
    for g in grid(lgb_ok):
        params = {**cfg["models"]["gbm"], **g}
        t = time.perf_counter()
        m = GBMForecaster(params, cfg["project"]["seed"], f["seasonal_period"]).fit(panel, sp.train_origins, sp.horizon)
        pr = m.predict(panel, sp.val_origins, sp.horizon)
        label = f"{m.backend}|{g['objective']}|n={params['max_iter']}|lr={params['learning_rate']}"
        extra = {k: v for k, v in g.items() if k in ("sklearn_early_stopping", "lgbm_params")}
        rows.append(dict(config=label + (f"|{extra}" if extra else ""), wmape=wmape(pr.y_true, pr.y_pred),
                         rmse=rmse(pr.y_true, pr.y_pred), ratio=pr.y_pred.sum() / pr.y_true.sum(),
                         corr=np.corrcoef(pr.y_true, pr.y_pred)[0, 1], seconds=time.perf_counter() - t))
        print(f"{rows[-1]['config']:<95} wmape={rows[-1]['wmape']:.4f} ratio={rows[-1]['ratio']:.3f}")
    df = pd.DataFrame(rows).sort_values("wmape")
    out = paths(cfg)["results"] / "diagnostics"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "gbm_sweep.csv", index=False)
    print("\n" + df.round(4).to_string(index=False))
    print(f"\nwrote {out / 'gbm_sweep.csv'}  (VALIDATION window only; choose settings here, then confirm once on test)")


if __name__ == "__main__":
    main()
