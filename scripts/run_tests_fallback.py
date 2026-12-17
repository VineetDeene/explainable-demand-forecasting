#!/usr/bin/env python
"""Minimal test runner for environments WITHOUT pytest (tests are plain test_* functions).
Prefer `pytest` when available. Usage: python scripts/run_tests_fallback.py [-k substring]"""
import importlib.util
import sys
import time
import traceback
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]


def main() -> int:
    import logging
    logging.getLogger('demand_forecasting').setLevel(logging.WARNING)  # keep pipeline INFO metrics out of test output (they come from tiny test configs)
    from demand_forecasting.utils import logging_utils
    logging_utils.get_logger = lambda *a, **k: logging.getLogger('demand_forecasting')
    sub = sys.argv[sys.argv.index("-k") + 1] if "-k" in sys.argv else ""
    passed = failed = skipped = 0
    for f in sorted((ROOT / "tests").glob("test_*.py")):
        spec = importlib.util.spec_from_file_location(f.stem, f)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for name in [n for n in dir(mod) if n.startswith("test_") and sub in n]:
            t = time.time()
            try:
                getattr(mod, name)()
                passed += 1
                print(f"PASS {f.name}::{name} ({time.time() - t:.1f}s)")
            except unittest.SkipTest as e:
                skipped += 1
                print(f"SKIP {f.name}::{name} ({e})")
            except Exception:
                failed += 1
                print(f"FAIL {f.name}::{name}")
                traceback.print_exc()
    print(f"\n{passed} passed, {failed} failed, {skipped} skipped")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
