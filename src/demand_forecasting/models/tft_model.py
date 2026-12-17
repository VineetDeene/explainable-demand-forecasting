"""Temporal Fusion Transformer - CUSTOM PyTorch implementation following Lim et al. (2021),
"Temporal Fusion Transformers for interpretable multi-horizon time series forecasting" (IJF 37(4)).

This is our own implementation (NOT the pytorch-forecasting library and not guaranteed numerically
identical to the paper's reference code). Components: static categorical embeddings; Gated Residual
Networks (GRN); Variable Selection Networks (static / past / future); LSTM encoder-decoder with static
context initialisation; gated skip connections; static enrichment; interpretable multi-head attention
(shared values, causal mask); position-wise GRN; quantile outputs (0.1/0.5/0.9) trained with pinball loss.

Inputs: past observed (sales, price) + known calendar/SNAP over the lookback; FUTURE known calendar/SNAP only.
Interpretation outputs (``interpret``): static / encoder / decoder variable-selection weights and attention
weights. These are model DIAGNOSTICS: they are not causal effects and not guaranteed faithful explanations.
NOT executed in the dev sandbox (needs torch) - run scripts/smoke_deep_models.py.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from .deep_common import (KNOWN_NAMES, N_KNOWN, N_PAST, PAST_NAMES, STATIC_NAMES, DeepForecaster, WindowSource,
                          to_device)

QUANTILES = (0.1, 0.5, 0.9)


class GLU(nn.Module):
    def __init__(self, d_in: int, d_out: int) -> None:
        super().__init__()
        self.fc = nn.Linear(d_in, 2 * d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.fc(x).chunk(2, dim=-1)
        return a * torch.sigmoid(b)


class GRN(nn.Module):
    def __init__(self, d_in: int, d_hidden: int, d_out: int, dropout: float = 0.1, d_ctx: int | None = None) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.ctx = nn.Linear(d_ctx, d_hidden, bias=False) if d_ctx else None
        self.fc2 = nn.Linear(d_hidden, d_hidden)
        self.drop = nn.Dropout(dropout)
        self.glu = GLU(d_hidden, d_out)
        self.norm = nn.LayerNorm(d_out)
        self.skip = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()

    def forward(self, x: torch.Tensor, ctx: torch.Tensor | None = None) -> torch.Tensor:
        h = self.fc1(x)
        if self.ctx is not None and ctx is not None:
            c = self.ctx(ctx)
            if x.dim() == 3:
                c = c.unsqueeze(1)
            h = h + c
        h = self.drop(self.fc2(F.elu(h)))
        return self.norm(self.skip(x) + self.glu(h))


class VSN(nn.Module):
    """Variable selection: softmax weights over n variables (each embedded to d) + per-variable GRN."""

    def __init__(self, n_vars: int, d: int, dropout: float, d_ctx: int | None = None) -> None:
        super().__init__()
        self.flat = GRN(n_vars * d, d, n_vars, dropout, d_ctx)
        self.vars = nn.ModuleList([GRN(d, d, d, dropout) for _ in range(n_vars)])

    def forward(self, x: torch.Tensor, ctx: torch.Tensor | None = None):
        w = torch.softmax(self.flat(x.flatten(-2), ctx), dim=-1)                       # (...,n)
        z = torch.stack([g(x[..., i, :]) for i, g in enumerate(self.vars)], dim=-2)    # (...,n,d)
        return (w.unsqueeze(-1) * z).sum(-2), w


class InterpretableMHA(nn.Module):
    def __init__(self, d: int, heads: int, dropout: float) -> None:
        super().__init__()
        assert d % heads == 0, "d_model must be divisible by heads"
        self.dk = d // heads
        self.q = nn.ModuleList([nn.Linear(d, self.dk) for _ in range(heads)])
        self.k = nn.ModuleList([nn.Linear(d, self.dk) for _ in range(heads)])
        self.v = nn.Linear(d, self.dk)               # values shared across heads -> head-averaged attention is interpretable
        self.out = nn.Linear(self.dk, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor):
        v = self.v(x)
        outs, atts = [], []
        for q, k in zip(self.q, self.k):
            sc = torch.matmul(q(x), k(x).transpose(1, 2)) / math.sqrt(self.dk)
            a = self.drop(torch.softmax(sc.masked_fill(~mask, float("-inf")), dim=-1))
            outs.append(torch.matmul(a, v))
            atts.append(a)
        return self.out(torch.stack(outs).mean(0)), torch.stack(atts).mean(0)


class TFTNet(nn.Module):
    def __init__(self, static_sizes: list[int], horizon: int, lookback: int, d: int = 32, heads: int = 4,
                 dropout: float = 0.1, quantiles: tuple = QUANTILES) -> None:
        super().__init__()
        self.L, self.H = lookback, horizon
        self.static_emb = nn.ModuleList([nn.Embedding(s, d) for s in static_sizes])
        self.static_vsn = VSN(len(static_sizes), d, dropout)
        self.c_sel, self.c_h, self.c_c, self.c_enr = (GRN(d, d, d, dropout) for _ in range(4))
        self.past_lin = nn.ModuleList([nn.Linear(1, d) for _ in range(N_PAST)])
        self.fut_lin = nn.ModuleList([nn.Linear(1, d) for _ in range(N_KNOWN)])
        self.past_vsn = VSN(N_PAST, d, dropout, d_ctx=d)
        self.fut_vsn = VSN(N_KNOWN, d, dropout, d_ctx=d)
        self.enc = nn.LSTM(d, d, batch_first=True)
        self.dec = nn.LSTM(d, d, batch_first=True)
        self.lstm_glu, self.lstm_norm = GLU(d, d), nn.LayerNorm(d)
        self.enrich = GRN(d, d, d, dropout, d_ctx=d)
        self.attn = InterpretableMHA(d, heads, dropout)
        self.attn_glu, self.attn_norm = GLU(d, d), nn.LayerNorm(d)
        self.ffn = GRN(d, d, d, dropout)
        self.out_glu, self.out_norm = GLU(d, d), nn.LayerNorm(d)
        self.head = nn.Linear(d, len(quantiles))
        self.register_buffer("mask", torch.tril(torch.ones(lookback + horizon, lookback + horizon, dtype=torch.bool)),
                             persistent=False)

    def forward(self, past: torch.Tensor, fut: torch.Tensor, static: torch.Tensor, return_interp: bool = False):
        s_emb = torch.stack([e(static[:, i]) for i, e in enumerate(self.static_emb)], dim=1)       # (B,ns,d)
        s_vec, s_w = self.static_vsn(s_emb)
        c_sel, c_h, c_c, c_enr = self.c_sel(s_vec), self.c_h(s_vec), self.c_c(s_vec), self.c_enr(s_vec)
        p_emb = torch.stack([l(past[..., i:i + 1]) for i, l in enumerate(self.past_lin)], dim=-2)  # (B,L,n,d)
        f_emb = torch.stack([l(fut[..., i:i + 1]) for i, l in enumerate(self.fut_lin)], dim=-2)    # (B,H,n,d)
        p_in, p_w = self.past_vsn(p_emb, c_sel)
        f_in, f_w = self.fut_vsn(f_emb, c_sel)
        enc_out, (hn, cn) = self.enc(p_in, (c_h.unsqueeze(0).contiguous(), c_c.unsqueeze(0).contiguous()))
        dec_out, _ = self.dec(f_in, (hn, cn))
        x = self.lstm_norm(self.lstm_glu(torch.cat([enc_out, dec_out], 1)) + torch.cat([p_in, f_in], 1))
        x_enr = self.enrich(x, c_enr)
        a_out, att = self.attn(x_enr, self.mask)
        x2 = self.attn_norm(self.attn_glu(a_out) + x_enr)
        x4 = self.out_norm(self.out_glu(self.ffn(x2)) + x)
        out = self.head(x4[:, self.L:])                                                           # (B,H,Q)
        if return_interp:
            return out, {"static": s_w, "past": p_w, "future": f_w, "attention": att}
        return out


def quantile_loss(pred: torch.Tensor, target: torch.Tensor, quantiles: tuple = QUANTILES) -> torch.Tensor:
    q = torch.tensor(quantiles, device=pred.device, dtype=pred.dtype).view(1, 1, -1)
    e = target.unsqueeze(-1) - pred
    return torch.maximum(q * e, (q - 1) * e).mean()


class TFTForecaster(DeepForecaster):
    name = "tft"
    DEFAULTS = {"d_model": 32, "heads": 4, "dropout": 0.1}

    def _build(self, static_sizes: list[int], horizon: int) -> nn.Module:
        p = self.params
        return TFTNet(static_sizes, horizon, p["lookback"], p["d_model"], p["heads"], p["dropout"])

    def _loss(self, out: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return quantile_loss(out, target)

    def _median(self, out: torch.Tensor) -> torch.Tensor:
        return torch.sort(out, dim=-1).values[..., QUANTILES.index(0.5)]       # sorted -> non-crossing quantiles

    def predict_quantiles(self, panel, origins: list[int], horizon: int) -> pd.DataFrame:
        """Quantile forecasts (q10/q50/q90, units/day) in the same row order as ``predict``."""
        self._check_ready(horizon)
        frames, n = [], panel.n_series
        for o in origins:
            z = torch.sort(self._raw_origin(panel, o), dim=-1).values.numpy()      # (n,H,Q)
            q = self._unscale(z)
            tgt = o + np.arange(1, horizon + 1)
            ti = np.minimum(tgt, panel.n_days - 1)
            yt = np.where((tgt < panel.n_days)[None, :], panel.y[:, ti], np.nan)
            frames.append(pd.DataFrame({
                "series_idx": np.tile(np.arange(n), horizon), "series_id": np.tile(panel.series_ids, horizon),
                "origin": o, "horizon": np.repeat(np.arange(1, horizon + 1), n), "target_idx": np.repeat(tgt, n),
                "y_true": yt.T.reshape(-1), "q10": q[:, :, 0].T.reshape(-1), "q50": q[:, :, 1].T.reshape(-1),
                "q90": q[:, :, 2].T.reshape(-1)}))
        return pd.concat(frames, ignore_index=True)

    @torch.no_grad()
    def interpret(self, panel, origin: int, max_series: int = 256, seed: int = 0) -> dict[str, pd.Series]:
        """Mean variable-selection weights and decoder->position attention at one origin (DIAGNOSTICS only)."""
        self._check_ready(self.horizon)
        src = WindowSource(panel, self.encoder, self.params["lookback"], self.horizon, self.mu, self.sigma)
        rng = np.random.default_rng(seed)
        s = np.sort(rng.choice(panel.n_series, size=min(max_series, panel.n_series), replace=False))
        b = to_device(src.batch(s, np.full(len(s), origin)), self.device)
        self.net.eval()
        _, it = self.net(b["past"], b["fut"], b["static"], return_interp=True)
        L = self.params["lookback"]
        att = it["attention"][:, L:, :].mean(dim=(0, 1)).cpu().numpy()          # decoder rows -> each position
        rel = [f"t{-(L - 1 - i)}" if i < L - 1 else "t0" for i in range(L)] + [f"h+{i + 1}" for i in range(self.horizon)]
        return {"static": pd.Series(it["static"].mean(0).cpu().numpy(), index=STATIC_NAMES),
                "encoder": pd.Series(it["past"].mean(dim=(0, 1)).cpu().numpy(), index=PAST_NAMES),
                "decoder": pd.Series(it["future"].mean(dim=(0, 1)).cpu().numpy(), index=KNOWN_NAMES),
                "attention": pd.Series(att, index=rel)}
