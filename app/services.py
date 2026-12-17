"""Dashboard data access: pure Python (no Streamlit) so it is unit-testable.
Every loader returns None when an artifact is missing; pages render an explicit
"experiments not run yet" state instead of fabricating numbers."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from demand_forecasting.utils.config import load_config  # noqa: E402

SOURCE_LABEL = {"synthetic": "SYNTHETIC sample data - not real M5 results", "m5": "Real M5 data"}


def results_dir(source: str, base: Path | None = None) -> Path:
    return (base or ROOT / "results") / source


def available_sources(base: Path | None = None) -> list[str]:
    b = base or ROOT / "results"
    return [s for s in ("synthetic", "m5") if (b / s / "run_metadata.json").exists()]


def read_csv(source: str, rel: str, base: Path | None = None) -> pd.DataFrame | None:
    p = results_dir(source, base) / rel
    return pd.read_csv(p) if p.exists() else None


def read_json(source: str, rel: str, base: Path | None = None) -> dict | None:
    p = results_dir(source, base) / rel
    return json.loads(p.read_text()) if p.exists() else None


def models_available(source: str, phase: str = "test", base: Path | None = None) -> list[str]:
    d = results_dir(source, base) / "predictions"
    return sorted(f.name.split("__")[0] for f in d.glob(f"*__{phase}.csv.gz")) if d.exists() else []


def load_predictions(source: str, model: str, phase: str = "test", base: Path | None = None) -> pd.DataFrame | None:
    return read_csv(source, f"predictions/{model}__{phase}.csv.gz", base)


def series_sigma(source: str, model: str, series_id: str, base: Path | None = None) -> float | None:
    """Daily forecast-error RMSE of a series on the VALIDATION window (precedes test window)."""
    v = load_predictions(source, model, "validation", base)
    if v is None:
        return None
    g = v[v.series_id == series_id]
    return float(((g.y_pred - g.y_true) ** 2).mean() ** 0.5) if len(g) else None


def load_history(source: str, series_id: str):
    """Rebuild the deterministic panel row. Synthetic is regenerated; M5 reads the local raw files."""
    from demand_forecasting.data.preprocessing import load_panel
    cfg = load_config(*([ROOT / "configs" / "sample.yaml"] if source == "synthetic" else []))
    cfg["data"]["source"] = source
    panel = load_panel(cfg)
    ids = list(panel.series_ids)
    return panel, ids.index(series_id) if series_id in ids else None
