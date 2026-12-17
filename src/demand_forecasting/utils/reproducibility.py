"""Seeding and environment capture for experiment metadata."""
from __future__ import annotations

import importlib
import platform
import random

import numpy as np

_PKGS = ["numpy", "pandas", "scipy", "sklearn", "lightgbm", "shap", "torch", "statsmodels", "streamlit", "plotly"]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:  # optional dependency
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def package_versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for p in _PKGS:
        try:
            out[p] = getattr(importlib.import_module(p), "__version__", "unknown")
        except ImportError:
            out[p] = None
    return out


def environment_info() -> dict:
    return {"python": platform.python_version(), "platform": platform.platform(), "packages": package_versions()}
