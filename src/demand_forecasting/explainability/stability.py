"""Explanation STABILITY across forecast origins / seeds.

Given importance vectors r_1..r_K (one per origin or seed) over a common feature set:
  * pairwise Spearman rank correlation rho(r_i, r_j) (ties get average ranks via scipy);
  * stability = mean over the K(K-1)/2 pairs (in [-1, 1]; 1 = identical rankings);
  * top-k Jaccard = |top_k(i) & top_k(j)| / |top_k(i) | top_k(j)|, averaged over pairs.
Features are aligned by name; only features present in ALL vectors are compared; a constant
vector (no ranking information) yields NaN for its pairs, which are skipped and counted.
Interpretation: high stability means the importance RANKING is reproducible, not that it is correct.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def rank_stability(importances: dict[str, pd.Series], top_k: int = 5) -> dict:
    keys = list(importances)
    if len(keys) < 2:
        raise ValueError("need at least two importance vectors")
    common = sorted(set.intersection(*[set(s.index) for s in importances.values()]))
    if len(common) < 2:
        raise ValueError("fewer than two shared features")
    M = pd.DataFrame({k: importances[k].loc[common] for k in keys})
    rhos, jac, skipped = [], [], 0
    for a, b in combinations(keys, 2):
        va, vb = M[a].to_numpy(), M[b].to_numpy()
        if np.ptp(va) == 0 or np.ptp(vb) == 0:
            skipped += 1
            continue
        rhos.append(float(spearmanr(va, vb).statistic))
        ta = set(M[a].nlargest(top_k).index)
        tb = set(M[b].nlargest(top_k).index)
        jac.append(len(ta & tb) / len(ta | tb))
    return {"n_vectors": len(keys), "n_features": len(common), "n_pairs_used": len(rhos),
            "n_pairs_skipped": skipped, "mean_spearman": float(np.mean(rhos)) if rhos else float("nan"),
            "min_spearman": float(np.min(rhos)) if rhos else float("nan"),
            "mean_topk_jaccard": float(np.mean(jac)) if jac else float("nan"), "top_k": top_k}
