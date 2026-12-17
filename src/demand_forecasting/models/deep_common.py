"""Shared PyTorch infrastructure for the LSTM and TFT forecasters.

STATUS: written for PyTorch >= 2.0 but NOT executed in the development sandbox (torch not installable
there). Run `python scripts/smoke_deep_models.py` first on your machine; see PROJECT_STATUS.md.

Leakage rules enforced here
* the encoder window of a sample at origin o only contains days <= o (sales, price, calendar, SNAP);
* the decoder/future inputs contain ONLY scheduled calendar + SNAP flags (known in advance) - never
  future sales or future prices;
* the target scaler (mu, sigma of log1p sales) is fitted on days <= last TRAINING target only;
* early stopping uses the last ``n_early_stop_origins`` training origins, and training origins whose
  targets overlap them are PURGED, so early stopping never sees targets the model trained on.
Price feature: price / price at the origin (NaN -> 1) plus a missing-price indicator.
"""
from __future__ import annotations

import copy
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from ..data.preprocessing import SeriesPanel
from ..features.engineering import STATIC_COLS, StaticEncoder
from ..utils.logging_utils import get_logger
from ..utils.reproducibility import set_seed
from .base import BaseForecaster

log = get_logger()

PAST_NAMES = ["sales_log1p", "price_rel", "price_missing", "dow_sin", "dow_cos", "month_sin", "month_cos",
              "event_flag", "snap"]
KNOWN_NAMES = PAST_NAMES[3:]
STATIC_NAMES = [c.replace("_id", "") for c in STATIC_COLS]
N_PAST, N_KNOWN = len(PAST_NAMES), len(KNOWN_NAMES)


def resolve_device(pref: str = "auto") -> torch.device:
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if pref.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("device 'cuda' requested but CUDA is not available")
    return torch.device(pref)


class WindowSource:
    """Gathers (past, future-known, static, target) arrays for (series, origin) pairs of one panel."""

    def __init__(self, panel: SeriesPanel, encoder: StaticEncoder, lookback: int, horizon: int,
                 mu: float, sigma: float) -> None:
        self.L, self.H, self.mu, self.sigma, self.T = lookback, horizon, mu, max(sigma, 1e-6), panel.n_days
        self.ly = np.log1p(panel.y).astype(np.float32)
        self.price = panel.price
        self.snap = panel.snap.astype(np.float32)
        cal = panel.calendar
        dow = 2 * np.pi * (cal["wday"].to_numpy(float) - 1) / 7
        mon = 2 * np.pi * (cal["month"].to_numpy(float) - 1) / 12
        self.known = np.stack([np.sin(dow), np.cos(dow), np.sin(mon), np.cos(mon),
                               cal["event_flag"].to_numpy(float)], axis=1).astype(np.float32)   # (T,5)
        st = encoder.transform(panel.meta).astype(np.int64)
        sizes = np.array([len(encoder.maps[c]) for c in STATIC_COLS])
        self.static = np.where(st < 0, sizes[None, :], st)                                     # unseen -> last index

    def batch(self, s: np.ndarray, o: np.ndarray) -> dict[str, np.ndarray]:
        L, H = self.L, self.H
        pi = o[:, None] + np.arange(-L + 1, 1)[None, :]
        fi = o[:, None] + np.arange(1, H + 1)[None, :]
        if pi.min() < 0:
            raise ValueError("origin too early for the lookback window")
        if fi.max() >= self.T:
            raise ValueError("forecast window exceeds the available calendar")
        sc = s[:, None]
        ly = (self.ly[sc, pi] - self.mu) / self.sigma
        pr = self.price[sc, pi]
        missing = np.isnan(pr)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            win_mean = np.nanmean(pr, axis=1)
        ref = np.where(np.isnan(pr[:, -1]), win_mean, pr[:, -1])
        ref = np.where(np.isnan(ref), 1.0, ref)
        prel = np.clip(np.where(missing, 1.0, pr / ref[:, None]), 0.0, 5.0)
        past = np.concatenate([ly[..., None], prel[..., None], missing[..., None].astype(np.float32),
                               self.known[pi], self.snap[sc, pi][..., None]], axis=-1).astype(np.float32)
        fut = np.concatenate([self.known[fi], self.snap[sc, fi][..., None]], axis=-1).astype(np.float32)
        target = ((self.ly[sc, fi] - self.mu) / self.sigma).astype(np.float32)
        return {"past": past, "fut": fut, "static": self.static[s], "target": target}


def to_device(b: dict[str, np.ndarray], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: torch.as_tensor(v, device=device) for k, v in b.items()}


class DeepForecaster(BaseForecaster):
    """Template shared by LSTM/TFT. Subclasses implement ``_build``, ``_loss`` and ``_median``."""
    persistable = True
    DEFAULTS: dict = {}
    COMMON = {"lookback": 56, "epochs": 15, "batch_size": 512, "lr": 1e-3, "weight_decay": 1e-5, "patience": 3,
              "max_samples_per_epoch": 40000, "n_early_stop_origins": 2, "grad_clip": 1.0, "device": "auto"}

    def __init__(self, params: dict | None = None, seed: int = 42, seasonal_period: int = 7) -> None:
        self.params = {**self.COMMON, **self.DEFAULTS, **(params or {})}
        self.seed, self.period = seed, seasonal_period
        self.net: nn.Module | None = None
        self.encoder = StaticEncoder()
        self.mu = self.sigma = float("nan")
        self.horizon = 0
        self.history: list[dict] = []
        self.train_seconds = float("nan")
        self.device = torch.device("cpu")
        self.backend = "pytorch"

    # ---- hooks -------------------------------------------------------------------------------------
    def _build(self, static_sizes: list[int], horizon: int) -> nn.Module:
        raise NotImplementedError

    def _loss(self, out: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def _median(self, out: torch.Tensor) -> torch.Tensor:
        """(B,H) forecast in scaled log space."""
        raise NotImplementedError

    def _forward(self, b: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.net(b["past"], b["fut"], b["static"])

    # ---- training ------------------------------------------------------------------------------------
    def fit(self, panel: SeriesPanel, train_origins: list[int], horizon: int) -> "DeepForecaster":
        import time
        t0 = time.perf_counter()
        p = self.params
        set_seed(self.seed)
        self.device = resolve_device(p["device"])
        self.horizon = horizon
        L = p["lookback"]
        origins = sorted(train_origins)
        es = origins[-p["n_early_stop_origins"]:]
        fit_o = [o for o in origins if o + horizon <= min(es)]       # purge overlap with early-stop targets
        if not fit_o or min(fit_o) < L - 1:
            raise ValueError("not enough training origins for the lookback / early-stopping setup")
        train_end = max(fit_o) + horizon
        ly = np.log1p(panel.y[:, : train_end + 1])
        self.mu, self.sigma = float(ly.mean()), float(ly.std() + 1e-6)
        self.encoder.fit(panel.meta)
        src = WindowSource(panel, self.encoder, L, horizon, self.mu, self.sigma)
        sizes = [len(self.encoder.maps[c]) + 1 for c in STATIC_COLS]
        self.net = self._build(sizes, horizon).to(self.device)
        opt = torch.optim.AdamW(self.net.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
        rng = np.random.default_rng(self.seed)
        n = panel.n_series
        S_all = np.repeat(np.arange(n), len(fit_o))
        O_all = np.tile(np.array(fit_o), n)
        S_es = np.repeat(np.arange(n), len(es))
        O_es = np.tile(np.array(es), n)
        best, best_state, bad = float("inf"), None, 0
        self.history = []
        for epoch in range(1, p["epochs"] + 1):
            self.net.train()
            idx = rng.permutation(len(S_all))[: p["max_samples_per_epoch"]]
            tl, nb = 0.0, 0
            for i in range(0, len(idx), p["batch_size"]):
                j = idx[i: i + p["batch_size"]]
                b = to_device(src.batch(S_all[j], O_all[j]), self.device)
                opt.zero_grad()
                loss = self._loss(self._forward(b), b["target"])
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), p["grad_clip"])
                opt.step()
                tl, nb = tl + float(loss.detach()), nb + 1
            vl = self._eval_loss(src, S_es, O_es)
            self.history.append({"epoch": epoch, "train_loss": tl / max(nb, 1), "val_loss": vl})
            log.info("%s epoch %d train=%.4f val=%.4f", self.name, epoch, tl / max(nb, 1), vl)
            if vl < best - 1e-5:
                best, bad = vl, 0
                best_state = copy.deepcopy(self.net.state_dict())
            else:
                bad += 1
                if bad >= p["patience"]:
                    break
        self.net.load_state_dict(best_state)
        self.train_seconds = time.perf_counter() - t0
        return self

    @torch.no_grad()
    def _eval_loss(self, src: WindowSource, S: np.ndarray, O: np.ndarray) -> float:
        self.net.eval()
        tot, cnt = 0.0, 0
        bs = self.params["batch_size"]
        for i in range(0, len(S), bs):
            b = to_device(src.batch(S[i: i + bs], O[i: i + bs]), self.device)
            tot += float(self._loss(self._forward(b), b["target"])) * len(S[i: i + bs])
            cnt += len(S[i: i + bs])
        return tot / max(cnt, 1)

    # ---- inference --------------------------------------------------------------------------------
    def _check_ready(self, horizon: int) -> None:
        if self.net is None:
            raise RuntimeError(f"{self.name} must be fit or loaded before predict")
        if horizon != self.horizon:
            raise ValueError(f"{self.name} was trained for horizon {self.horizon}, got {horizon}")

    @torch.no_grad()
    def _raw_origin(self, panel: SeriesPanel, origin: int) -> torch.Tensor:
        src = WindowSource(panel, self.encoder, self.params["lookback"], self.horizon, self.mu, self.sigma)
        self.net.eval()
        n, bs, outs = panel.n_series, self.params["batch_size"], []
        for i in range(0, n, bs):
            s = np.arange(i, min(i + bs, n))
            b = to_device(src.batch(s, np.full(len(s), origin)), self.device)
            outs.append(self._forward(b).cpu())
        return torch.cat(outs, 0)

    def _unscale(self, z: np.ndarray) -> np.ndarray:
        return np.clip(np.expm1(z * self.sigma + self.mu), 0, None)

    def _predict_origin(self, panel: SeriesPanel, origin: int, horizon: int) -> np.ndarray:
        self._check_ready(horizon)
        z = self._median(self._raw_origin(panel, origin)).numpy()          # (n,H)
        return self._unscale(z).T                                          # (H,n)

    # ---- persistence ------------------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": {k: v.cpu() for k, v in self.net.state_dict().items()}, "params": self.params,
                    "mu": self.mu, "sigma": self.sigma, "horizon": self.horizon, "seed": self.seed,
                    "period": self.period, "encoder_maps": self.encoder.maps,
                    "static_sizes": [len(self.encoder.maps[c]) + 1 for c in STATIC_COLS]}, path / "model.pt")
        (path / "history.json").write_text(json.dumps({"history": self.history, "train_seconds": self.train_seconds,
                                                       "device": str(self.device)}, indent=2))

    @classmethod
    def load(cls, path: str | Path, device: str = "auto") -> "DeepForecaster":
        ck = torch.load(Path(path) / "model.pt", map_location="cpu", weights_only=False)
        obj = cls(ck["params"], ck["seed"], ck["period"])
        obj.encoder.maps = ck["encoder_maps"]
        obj.mu, obj.sigma, obj.horizon = ck["mu"], ck["sigma"], ck["horizon"]
        obj.device = resolve_device(device)
        obj.net = obj._build(ck["static_sizes"], obj.horizon).to(obj.device)
        obj.net.load_state_dict(ck["state_dict"])
        obj.net.eval()
        hp = Path(path) / "history.json"
        if hp.exists():
            h = json.loads(hp.read_text())
            obj.history, obj.train_seconds = h["history"], h["train_seconds"]
        return obj
