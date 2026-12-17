#!/usr/bin/env python
"""Render reports/results_<source>.md from saved result files (nothing typed by hand)."""
import argparse, json, sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(); ap.add_argument("--source", default="synthetic"); a = ap.parse_args()
R = ROOT / "results" / a.source
if not (R / "run_metadata.json").exists():
    sys.exit(f"No results for '{a.source}'. Run scripts/run_pipeline.py first.")
meta = json.loads((R / "run_metadata.json").read_text())
md = lambda df: df.round(4).to_markdown(index=False) if hasattr(df, "to_markdown") else df.round(4).to_string(index=False)
try:
    import tabulate  # noqa: F401
except ImportError:
    md = lambda df: "```\n" + df.round(4).to_string(index=False) + "\n```"
out = [f"# Measured results - {meta['label']}", "",
       f"Generated from `results/{a.source}/` (run {meta['created_utc']}, seed {meta['seed']}, "
       f"{meta['n_series']} series x {meta['n_days']} days).", ""]
if a.source == "synthetic":
    out += ["> **SYNTHETIC DATA.** These numbers verify that the software works. They say nothing about real retail forecasting performance or real M5 results.", ""]
m = pd.read_csv(R / "metrics" / "metrics_overall.csv")
cols = [c for c in ["model", "backend", "n_series", "wmape", "mase", "rmse", "mae", "bias", "wrmsse_bottom_up", "train_seconds", "inference_seconds"] if c in m.columns]
for ph in [p for p in ("validation", "test", "validation_common_subset", "test_common_subset") if p in set(m.phase)]:
    out += [f"## Overall metrics - {ph}", md(m[m.phase == ph][cols]), ""]
out += ["> wrmsse_bottom_up = M5 WRMSSE formula on this subset/window from bottom-level forecasts aggregated up the hierarchy; NOT comparable with the official leaderboard. NaN = model does not cover all series.", ""]
dc = R / "metrics" / "by_demand_class__test.csv"
if dc.exists():
    out += ["## WMAPE by demand class (test; classes from history before the first evaluated origin)", md(pd.read_csv(dc)), ""]
sk = json.loads((R / "skipped_models.json").read_text()) if (R / "skipped_models.json").exists() else []
if sk:
    out += ["## Models skipped in this run (missing packages; NOT substituted)", md(pd.DataFrame(sk)), ""]
if (R / "metrics" / "interval_coverage.csv").exists():
    out += ["## Prediction-interval calibration (q10-q90, nominal 80%)", md(pd.read_csv(R / "metrics" / "interval_coverage.csv")), ""]
if (R / "metrics" / "hierarchy_wrmsse.csv").exists():
    w = pd.read_csv(R / "metrics" / "hierarchy_wrmsse.csv")
    out += ["## Hierarchy WRMSSE (mean over origins)", md(w.groupby("method", as_index=False)["wrmsse"].mean()), ""]
if (R / "explanations" / "importance_groups.csv").exists():
    out += ["## Group-level importance shares (different quantities; not equivalent)", md(pd.read_csv(R / "explanations" / "importance_groups.csv").drop(columns=["note"])), ""]
if (R / "metrics" / "hierarchy_coherence.csv").exists():
    c = pd.read_csv(R / "metrics" / "hierarchy_coherence.csv"); l = pd.read_csv(R / "metrics" / "hierarchy_by_level.csv")
    out += ["## Hierarchy coherence (max |node - sum of bottom|)", md(c[["origin", "method", "max_abs_gap", "coherent"]]), "",
            "## Hierarchy WMAPE by level (test origin)", md(l.pivot_table(index="level", columns="method", values="wmape").reset_index()), ""]
if (R / "metrics" / "inventory_simulation.csv").exists():
    i = pd.read_csv(R / "metrics" / "inventory_simulation.csv")
    out += ["## Inventory simulation (ASSUMPTION-DRIVEN, simulated)", md(i.drop(columns=["data_source", "simulated"])), ""]
if (R / "explanations" / "summary.json").exists():
    s = json.loads((R / "explanations" / "summary.json").read_text())
    out += ["## Explanation reliability", f"- Attribution method: {s['attribution_method']}", f"- Stability: {json.dumps(s['stability'])}",
            f"- Spearman(importance, prediction shift): {s['faithfulness_spearman_importance_vs_shift']:.3f}",
            f"- SHAP: {json.dumps(s['shap'])}", "", md(pd.DataFrame(s['faithfulness_deletion_curve'])), ""]
(ROOT / "reports" / f"results_{a.source}.md").write_text("\n".join(out))
print(f"wrote reports/results_{a.source}.md")
