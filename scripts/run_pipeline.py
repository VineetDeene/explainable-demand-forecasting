#!/usr/bin/env python
"""Unified pipeline: python scripts/run_pipeline.py --config configs/sample.yaml --stages all"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from demand_forecasting.pipeline import run  # noqa: E402
from demand_forecasting.utils.config import load_config, validate_config  # noqa: E402

ALL = ["backtest", "explain", "hierarchy", "inventory"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", nargs="*", default=[], help="override YAML files merged over default.yaml")
    ap.add_argument("--stages", nargs="+", default=["all"], choices=ALL + ["all"])
    ap.add_argument("--source", choices=["m5", "synthetic"], help="override data.source")
    ap.add_argument("--models", nargs="+", help="override models.enabled")
    ap.add_argument("--max-series", type=int, help="override data.max_series")
    ap.add_argument("--seed", type=int)
    a = ap.parse_args()
    cfg = load_config(*a.config)
    if a.source: cfg["data"]["source"] = a.source
    if a.models: cfg["models"]["enabled"] = a.models
    if a.max_series: cfg["data"]["max_series"] = a.max_series
    if a.seed is not None: cfg["project"]["seed"] = a.seed
    validate_config(cfg)
    run(cfg, ALL if "all" in a.stages else a.stages)


if __name__ == "__main__":
    main()
