"""Comparison tables and static matplotlib figures."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .metrics import by_group, by_horizon


def comparison_tables(preds: dict[str, pd.DataFrame], meta: pd.DataFrame, phase: str) -> dict[str, pd.DataFrame]:
    """by_horizon / by_category / by_store / by_demand_level, plus by_demand_class when meta has a demand_class column."""
    hz, cat, store, lvl, dcl = [], [], [], [], []
    for key, df in preds.items():
        name, ph = key.split("|")
        if ph != phase:
            continue
        pairs = [(hz, by_horizon(df)), (cat, by_group(df, meta, "cat_id")), (store, by_group(df, meta, "store_id")),
                 (lvl, by_group(df, meta, "demand_level"))]
        if "demand_class" in meta.columns:
            pairs.append((dcl, by_group(df, meta, "demand_class")))
        for lst, t in pairs:
            lst.append(t.assign(model=name))
    cc = lambda l: pd.concat(l, ignore_index=True) if l else pd.DataFrame()
    out = {"by_horizon": cc(hz), "by_category": cc(cat), "by_store": cc(store), "by_demand_level": cc(lvl)}
    if dcl:
        out["by_demand_class"] = cc(dcl)
    return out


def plot_horizon_error(by_h: pd.DataFrame, path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    for m, g in by_h.groupby("model"):
        ax.plot(g["horizon"], g["wmape"], label=m)
    ax.set(xlabel="Forecast horizon (days)", ylabel="WMAPE", title=title)
    ax.legend()
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_actual_vs_pred(preds: dict[str, pd.DataFrame], series_idx: int, path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(9, 4))
    first = True
    for key, df in preds.items():
        name, _ = key.split("|")
        g = df[(df.series_idx == series_idx)].groupby("target_idx").agg(y_true=("y_true", "first"),
                                                                       y_pred=("y_pred", "first")).reset_index()
        if first:
            ax.plot(g.target_idx, g.y_true, "k-", lw=2, label="actual")
            first = False
        ax.plot(g.target_idx, g.y_pred, "--", label=name)
    ax.set(xlabel="day index", ylabel="units", title=title)
    ax.legend()
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_loss_curve(history: list[dict], path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([h["epoch"] for h in history], [h["train_loss"] for h in history], label="train")
    ax.plot([h["epoch"] for h in history], [h["val_loss"] for h in history], label="early-stopping holdout")
    ax.set(xlabel="epoch", ylabel="loss", title=title)
    ax.legend()
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_residuals(preds: dict[str, pd.DataFrame], path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    for key, df in preds.items():
        d = df[df.y_true.notna()]
        ax.hist((d.y_pred - d.y_true).clip(-20, 20), bins=40, alpha=.45, label=key.split("|")[0])
    ax.set(xlabel="residual (pred - actual), clipped to [-20, 20]", ylabel="count", title=title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
