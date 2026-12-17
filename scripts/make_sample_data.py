#!/usr/bin/env python
"""Write SYNTHETIC M5-schema CSVs to data/sample/ (for inspection; the pipeline can also generate in memory)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from demand_forecasting.data.synthetic import write_synthetic_m5
from demand_forecasting.utils.config import resolve_path
print(write_synthetic_m5(resolve_path("data/sample")))
