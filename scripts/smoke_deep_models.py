#!/usr/bin/env python
"""One-minute check that the PyTorch (LSTM, TFT) and statsmodels (SARIMAX) models run on YOUR machine.
Runs the deep-model tests (tiny synthetic data). Run this BEFORE long experiments:
    python scripts/smoke_deep_models.py
These models were written without being executed by the author (no torch/statsmodels in the dev sandbox),
so this script is the first real verification. Send me any traceback and it will be fixed."""
import subprocess, sys
from pathlib import Path

for mod in ("torch", "statsmodels"):
    try:
        m = __import__(mod)
        print(f"{mod} {m.__version__}" + (f" | CUDA available: {m.cuda.is_available()}" if mod == "torch" else ""))
    except ImportError:
        print(f"{mod}: NOT INSTALLED -> its tests will SKIP (pip install torch statsmodels)")
runner = Path(__file__).resolve().parent / "run_tests_fallback.py"
r = subprocess.run([sys.executable, str(runner), "-k", "deep_"], capture_output=True, text=True)
print(r.stdout + r.stderr)
last = [l for l in r.stdout.strip().splitlines() if "passed" in l][-1] if "passed" in r.stdout else ""
if r.returncode != 0:
    print("RESULT: FAILED - send the traceback above.")
    sys.exit(1)
if last.strip().startswith("0 passed"):
    print("RESULT: NOT VERIFIED - every deep-model test was skipped (install torch and statsmodels, then rerun).")
    sys.exit(3)
if "skipped" in last and not last.strip().endswith(" 0 skipped"):
    print("RESULT: PARTIAL - some models verified, some skipped for missing packages.")
    sys.exit(2)
print("RESULT: ALL DEEP/STATISTICAL MODEL CHECKS PASSED.")
