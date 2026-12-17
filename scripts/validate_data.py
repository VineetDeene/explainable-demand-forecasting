#!/usr/bin/env python
"""Validate the three M5 files: python scripts/validate_data.py [--raw-dir data/raw]
Writes nothing and never modifies raw files."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from demand_forecasting.data.ingestion import DataNotFoundError, load_raw
from demand_forecasting.data.validation import validate_all
from demand_forecasting.utils.config import resolve_path

ap = argparse.ArgumentParser()
ap.add_argument("--raw-dir", default="data/raw")
a = ap.parse_args()
try:
    raw = load_raw(resolve_path(a.raw_dir))
except DataNotFoundError as e:
    print(f"FAILED: {e}"); sys.exit(2)
rep = validate_all(raw["sales"], raw["calendar"], raw["prices"])
print(json.dumps({"ok": rep.ok, "errors": rep.errors, "warnings": rep.warnings, "stats": rep.stats}, indent=2))
sys.exit(0 if rep.ok else 1)
