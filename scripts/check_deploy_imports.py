#!/usr/bin/env python
"""Proves the dashboard's non-UI code runs WITHOUT the heavy packages (torch, sklearn, lightgbm, shap,
statsmodels, matplotlib, joblib), i.e. that app/requirements.txt is enough for deployment.
Run from the project root:  python scripts/check_deploy_imports.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BLOCKED = {"torch", "sklearn", "lightgbm", "shap", "statsmodels", "matplotlib", "joblib"}


class _Blocker:
    """Import hook: any import of a heavy package raises ImportError (they are NOT placed in sys.modules,
    so libraries that probe for them, e.g. scipy, behave as if the package simply is not installed)."""
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in BLOCKED:
            raise ImportError(f"blocked for deployment check: {name}")
        return None


sys.meta_path.insert(0, _Blocker())
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "app")]
try:
    import services                                   # dashboard data layer
    from demand_forecasting.inventory.policies import recommend
    from demand_forecasting.data.preprocessing import load_panel
    from demand_forecasting.utils.config import load_config
    import numpy as np
    r = recommend(np.full(7, 10.0), 3, 0.95, 1, daily_sigma=3.0, inventory_position=20.0)
    cfg = load_config(ROOT / "configs" / "sample.yaml")
    panel = load_panel(cfg)
    print(f"OK: services, inventory and synthetic panel ({panel.n_series} series) work without heavy packages; reorder point {r.reorder_point:.1f}")
    for mod in ("streamlit", "plotly"):
        try:
            __import__(mod); print(f"OK: {mod} importable")
        except ImportError:
            print(f"NOTE: {mod} not installed here (pip install -r app/requirements.txt)")
    print("sources with results:", services.available_sources())
except Exception as e:
    print(f"FAILED: {type(e).__name__}: {e}")
    print("The dashboard needs a package beyond app/requirements.txt - send me this message.")
    sys.exit(1)
