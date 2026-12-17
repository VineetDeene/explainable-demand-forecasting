"""Run all models on identical origins / targets; separate validation from final test."""
from __future__ import annotations

import time
import tracemalloc
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..data.preprocessing import SeriesPanel
from ..hierarchy.aggregation import aggregate, build_hierarchy
from ..utils.logging_utils import get_logger
from .metrics import evaluate_predictions
from .splits import Split
from .wrmsse import wrmsse

log = get_logger()


@dataclass
class BacktestResult:
    predictions: dict[str, pd.DataFrame] = field(default_factory=dict)   # key "<model>|<phase>"
    metrics: pd.DataFrame = field(default_factory=pd.DataFrame)
    fitted: dict[str, object] = field(default_factory=dict)              # final (test-phase) models
    quantiles: dict[str, pd.DataFrame] = field(default_factory=dict)     # models exposing predict_quantiles
    subset_models: set = field(default_factory=set)                      # models covering only a series subset
    failures: dict[str, list] = field(default_factory=dict)              # per-model recorded fit failures


def _wrmsse_bottom_up(panel: SeriesPanel, h, pred: pd.DataFrame, origins: list[int], horizon: int) -> float:
    """Mean WRMSSE over origins from bottom-level forecasts aggregated up the hierarchy (needs ALL series)."""
    if pred.series_idx.nunique() != panel.n_series:
        return float("nan")
    vals = []
    for o in origins:
        g = pred[pred.origin == o]
        if g.empty or g.y_true.isna().any():
            continue
        F = g.pivot(index="series_idx", columns="horizon", values="y_pred").sort_index().to_numpy()
        vals.append(wrmsse(h, panel.y, panel.price, o, aggregate(h, F), horizon)["wrmsse"])
    vals = [v for v in vals if np.isfinite(v)]
    return float(np.mean(vals)) if vals else float("nan")


def run_backtest(panel: SeriesPanel, factories: dict[str, callable], split: Split, m: int = 7) -> BacktestResult:
    """Validation phase: fit on train origins -> predict val origins.
    Test phase: refit on train+val origins -> predict test origins. Fresh model per fit.
    Models covering only a series subset (e.g. SARIMAX) are additionally compared with every other model on the
    COMMON subset (phase '<phase>_common_subset')."""
    res, rows, subs = BacktestResult(), [], {}
    H, h = split.horizon, build_hierarchy(panel.meta)
    phases = [("validation", split.train_origins, split.val_origins),
              ("test", split.test_train_origins, split.test_origins)]
    for name, make in factories.items():
        for phase, tr, ev in phases:
            if not ev:
                continue
            model = make()
            tracemalloc.start()
            t0 = time.perf_counter()
            model.fit(panel, tr, H)
            t_fit = time.perf_counter() - t0
            t0 = time.perf_counter()
            pred = model.predict(panel, ev, H)
            t_inf = time.perf_counter() - t0
            peak = tracemalloc.get_traced_memory()[1] / 2**20
            tracemalloc.stop()
            met = evaluate_predictions(pred, panel.y, m)
            met.update(model=name, phase=phase, train_seconds=t_fit, inference_seconds=t_inf,
                       peak_python_mem_mb=peak, backend=getattr(model, "backend", "n/a"), n_train_origins=len(tr),
                       n_series=int(pred.series_idx.nunique()),
                       wrmsse_bottom_up=_wrmsse_bottom_up(panel, h, pred, ev, H))
            rows.append(met)
            res.predictions[f"{name}|{phase}"] = pred
            sub = getattr(model, "subset_series_idx", None)
            if sub is not None:
                subs[(name, phase)] = set(int(i) for i in sub)
                res.subset_models.add(name)
            if getattr(model, "failures", None):
                res.failures[f"{name}|{phase}"] = list(model.failures)
            if hasattr(model, "predict_quantiles"):
                res.quantiles[f"{name}|{phase}"] = model.predict_quantiles(panel, ev, H)
            if phase == "test":
                res.fitted[name] = model
            log.info("%s/%s wmape=%.4f rmse=%.4f fit=%.2fs", name, phase, met["wmape"], met["rmse"], t_fit)
    for phase, _, ev in phases:
        sets = [s for (n, ph), s in subs.items() if ph == phase]
        if not sets or not ev:
            continue
        common = set.intersection(*sets)
        if not common:
            continue
        for name in factories:
            key = f"{name}|{phase}"
            if key not in res.predictions:
                continue
            p = res.predictions[key]
            p = p[p.series_idx.isin(common)]
            if p.empty:
                continue
            met = evaluate_predictions(p, panel.y, m)
            met.update(model=name, phase=f"{phase}_common_subset", backend="n/a", n_series=len(common),
                       wrmsse_bottom_up=float("nan"))
            rows.append(met)
    res.metrics = pd.DataFrame(rows)
    first = ["model", "phase", "backend", "n_series", "wrmsse_bottom_up", "wmape", "mase", "rmse", "mae", "bias",
             "relative_bias"]
    res.metrics = res.metrics[first + [c for c in res.metrics.columns if c not in first]]
    return res
