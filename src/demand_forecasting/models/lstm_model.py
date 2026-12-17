"""Multi-horizon LSTM (encoder LSTM -> MLP head predicting all H days at once; direct strategy).

Inputs per sample: lookback window of [log1p sales (scaled), relative price, missing-price flag, calendar,
SNAP], static embeddings (item/dept/cat/store/state) and the future known calendar of the H target days.
Loss: Huber on scaled log1p sales (a point forecast; no intervals). Early stopping + checkpointing in
``DeepForecaster``. NOT executed in the dev sandbox (needs torch) - run scripts/smoke_deep_models.py.
"""
from __future__ import annotations

import torch
from torch import nn

from .deep_common import N_KNOWN, N_PAST, DeepForecaster


class LSTMNet(nn.Module):
    def __init__(self, static_sizes: list[int], horizon: int, hidden: int = 64, layers: int = 1,
                 dropout: float = 0.1, emb: int = 8) -> None:
        super().__init__()
        self.emb = nn.ModuleList([nn.Embedding(s, emb) for s in static_sizes])
        self.lstm = nn.LSTM(N_PAST, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        in_head = hidden + len(static_sizes) * emb + horizon * N_KNOWN
        self.head = nn.Sequential(nn.Linear(in_head, 128), nn.ReLU(), nn.Dropout(dropout), nn.Linear(128, horizon))

    def forward(self, past: torch.Tensor, fut: torch.Tensor, static: torch.Tensor) -> torch.Tensor:
        _, (h, _) = self.lstm(past)                                   # h: (layers,B,hidden)
        e = torch.cat([m(static[:, i]) for i, m in enumerate(self.emb)], dim=-1)
        return self.head(torch.cat([h[-1], e, fut.flatten(1)], dim=-1))   # (B,H)


class LSTMForecaster(DeepForecaster):
    name = "lstm"
    DEFAULTS = {"hidden": 64, "layers": 1, "dropout": 0.1, "emb": 8}

    def _build(self, static_sizes: list[int], horizon: int) -> nn.Module:
        p = self.params
        return LSTMNet(static_sizes, horizon, p["hidden"], p["layers"], p["dropout"], p["emb"])

    def _loss(self, out: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return nn.functional.huber_loss(out, target, delta=1.0)

    def _median(self, out: torch.Tensor) -> torch.Tensor:
        return out
