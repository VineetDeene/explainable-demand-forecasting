"""Model factory driven by configuration.

Optional models (sarimax, lstm, tft) need extra packages. Policy ``models.on_missing_dependency``:
  skip  -> log a warning, record the model in ``skipped`` (saved to the run metadata); never silent;
  error -> raise ImportError.
A skipped model is NEVER replaced by a different model.
"""
from __future__ import annotations

from ..utils.logging_utils import get_logger
from .gbm_model import GBMForecaster
from .naive import MovingAverageForecaster, NaiveForecaster, SeasonalNaiveForecaster

log = get_logger()
OPTIONAL = {"sarimax": ("statistical", "SARIMAXForecaster", "statsmodels"),
            "lstm": ("lstm_model", "LSTMForecaster", "torch"),
            "tft": ("tft_model", "TFTForecaster", "torch")}


def _optional_class(name: str):
    import importlib
    mod, cls, _ = OPTIONAL[name]
    return getattr(importlib.import_module(f"{__package__}.{mod}"), cls)


def build_models(cfg: dict, skipped: list | None = None) -> dict[str, callable]:
    """name -> zero-arg factory returning a FRESH model (val/test fits never share state)."""
    seed, m = cfg["project"]["seed"], cfg["forecast"]["seasonal_period"]
    mc = cfg["models"]
    table = {
        "naive": lambda: NaiveForecaster(),
        "seasonal_naive": lambda: SeasonalNaiveForecaster(m),
        "moving_average": lambda: MovingAverageForecaster(mc.get("moving_average_window", 28)),
        "gbm": lambda: GBMForecaster(mc.get("gbm"), seed, m),
    }
    out: dict[str, callable] = {}
    for name in mc["enabled"]:
        if name in table:
            out[name] = table[name]
            continue
        try:
            cls = _optional_class(name)
        except ImportError as e:
            if mc.get("on_missing_dependency", "skip") == "error":
                raise
            log.warning("model '%s' skipped: %s", name, e)
            if skipped is not None:
                skipped.append({"model": name, "reason": f"{type(e).__name__}: {e}",
                                "needs": OPTIONAL[name][2]})
            continue
        out[name] = (lambda c=cls, n=name: c(mc.get(n), seed, m))
    return out
