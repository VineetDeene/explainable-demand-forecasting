"""Explanation FAITHFULNESS via controlled perturbation.

Setup: a ranking of features (importance). Perturbation of feature j = replace its values in
each row by values drawn from the TRAINING marginal (a random other row's value), which keeps
each value in its observed range ("reasonable bounds") but breaks the feature-target link.
Prediction shift of a feature set F: D(F) = mean_i |f(x_i with F perturbed) - f(x_i)|,
averaged over ``n_draws`` draws.

Tests:
 1. Deletion curve: D(top-k by importance) vs D(k random features), same k. A faithful ranking
    has D(top-k) > D(random-k). Reported with the ratio and fraction of random draws beaten.
 2. Single-feature rank agreement: Spearman(importance_j, D({j})) over all features.

Limitations: (a) marginal replacement ignores feature correlations (e.g. lag_0 vs roll_mean_7),
so combos may be off-distribution; (b) if the ranking is permutation importance, test 2 is
partly circular because both perturb by shuffling -- use an independent ranking (e.g. SHAP,
gain) for a stronger test; (c) prediction shift measures model sensitivity, NOT causal effect.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def _shift(predict: Callable, X: pd.DataFrame, base: np.ndarray, feats: list[str],
           rng: np.random.Generator, n_draws: int) -> float:
    vals = []
    for _ in range(n_draws):
        Xp = X.copy()
        for c in feats:
            Xp[c] = X[c].to_numpy()[rng.permutation(len(X))]
        vals.append(np.abs(predict(Xp) - base).mean())
    return float(np.mean(vals))


def deletion_faithfulness(predict: Callable, X: pd.DataFrame, importance: pd.Series,
                          ks: list[int] = (1, 3, 5), n_random: int = 20, n_draws: int = 2,
                          seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    base = predict(X)
    feats = [f for f in importance.index if f in X.columns]
    ranked = list(importance.loc[feats].sort_values(ascending=False).index)
    curve = []
    for k in ks:
        k = min(k, len(ranked))
        d_top = _shift(predict, X, base, ranked[:k], rng, n_draws)
        d_rand = [_shift(predict, X, base, list(rng.choice(feats, size=k, replace=False)), rng, n_draws)
                  for _ in range(n_random)]
        curve.append({"k": k, "shift_top_k": d_top, "shift_random_mean": float(np.mean(d_rand)),
                      "ratio_top_over_random": d_top / np.mean(d_rand) if np.mean(d_rand) > 0 else float("nan"),
                      "frac_random_beaten": float(np.mean([d_top > r for r in d_rand]))})
    single = pd.Series({f: _shift(predict, X, base, [f], rng, n_draws) for f in feats})
    rho = spearmanr(importance.loc[feats].to_numpy(), single.loc[feats].to_numpy()).statistic
    return {"deletion_curve": pd.DataFrame(curve), "single_feature_shift": single,
            "spearman_importance_vs_shift": float(rho)}
