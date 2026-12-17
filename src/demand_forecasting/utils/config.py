"""YAML configuration loading, deep-merging and validation."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[3]

REQUIRED = {
    "project": ["seed"],
    "data": ["source", "raw_dir", "sample_dir"],
    "forecast": ["horizon", "seasonal_period", "min_history"],
    "split": ["n_val_windows", "n_test_windows", "train_origin_stride"],
    "models": ["enabled"],
    "inventory": ["lead_time_days", "service_level"],
    "output": ["results_dir", "artifacts_dir"],
}
KNOWN_MODELS = {"naive", "seasonal_naive", "moving_average", "gbm", "sarimax", "lstm", "tft"}


class ConfigError(ValueError):
    """Raised when a configuration is missing keys or has invalid values."""


def deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in (override or {}).items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def validate_config(cfg: dict[str, Any]) -> dict[str, Any]:
    for section, keys in REQUIRED.items():
        if section not in cfg:
            raise ConfigError(f"missing config section '{section}'")
        for k in keys:
            if k not in cfg[section]:
                raise ConfigError(f"missing config key '{section}.{k}'")
    if cfg["data"]["source"] not in {"m5", "synthetic"}:
        raise ConfigError("data.source must be 'm5' or 'synthetic'")
    if int(cfg["forecast"]["horizon"]) < 1:
        raise ConfigError("forecast.horizon must be >= 1")
    if not 0.5 < float(cfg["inventory"]["service_level"]) < 1.0:
        raise ConfigError("inventory.service_level must be in (0.5, 1)")
    if int(cfg["inventory"]["lead_time_days"]) < 1:
        raise ConfigError("inventory.lead_time_days must be >= 1")
    unknown = set(cfg["models"]["enabled"]) - KNOWN_MODELS
    if unknown:
        raise ConfigError(f"unknown models {sorted(unknown)}; known: {sorted(KNOWN_MODELS)}")
    if cfg["split"]["train_origin_stride"] < 1:
        raise ConfigError("split.train_origin_stride must be >= 1")
    return cfg


def load_config(*overrides: str | Path, base: str | Path | None = None) -> dict[str, Any]:
    """Load ``configs/default.yaml`` (or ``base``) then deep-merge each override file."""
    base_path = Path(base) if base else ROOT / "configs" / "default.yaml"
    cfg = yaml.safe_load(base_path.read_text())
    for o in overrides:
        cfg = deep_merge(cfg, yaml.safe_load(Path(o).read_text()) or {})
    return validate_config(cfg)


def resolve_path(p: str | Path) -> Path:
    """Resolve a config path relative to the repository root (no absolute paths in configs)."""
    p = Path(p)
    return p if p.is_absolute() else ROOT / p
