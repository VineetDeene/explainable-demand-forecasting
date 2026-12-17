"""M5 aggregation hierarchy as a sparse summing matrix S (nodes x bottom series).

Levels (12 in M5; here every level present in the data): total; state; store; category;
department; state x category; state x department; store x category; store x department;
item; item x state; item x store (= bottom). y_all = S @ y_bottom.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp

LEVELS: list[tuple[str, list[str]]] = [
    ("total", []), ("state", ["state_id"]), ("store", ["store_id"]), ("category", ["cat_id"]),
    ("department", ["dept_id"]), ("state_category", ["state_id", "cat_id"]),
    ("state_department", ["state_id", "dept_id"]), ("store_category", ["store_id", "cat_id"]),
    ("store_department", ["store_id", "dept_id"]), ("item", ["item_id"]),
    ("item_state", ["item_id", "state_id"]), ("item_store", ["item_id", "store_id"]),
]


@dataclass
class Hierarchy:
    S: sp.csr_matrix          # (n_nodes, n_bottom)
    nodes: pd.DataFrame       # columns: node, level
    n_bottom: int

    @property
    def n_nodes(self) -> int:
        return self.S.shape[0]

    def level_index(self, level: str) -> np.ndarray:
        return np.flatnonzero(self.nodes["level"].to_numpy() == level)


def build_hierarchy(meta: pd.DataFrame) -> Hierarchy:
    """Build S from bottom-series metadata (rows in the same order as the forecast matrices).
    Levels that duplicate another level (e.g. a single store) are kept; duplicates are harmless."""
    n = len(meta)
    blocks, names = [], []
    for level, cols in LEVELS:
        if not cols:
            keys = np.zeros(n, dtype=int)
            labels = ["total"]
        else:
            comb = meta[cols].astype(str).agg("|".join, axis=1) if len(cols) > 1 else meta[cols[0]].astype(str)
            codes, uniq = pd.factorize(comb)
            keys, labels = codes, list(uniq)
        M = sp.csr_matrix((np.ones(n), (keys, np.arange(n))), shape=(len(labels), n))
        blocks.append(M)
        names += [(f"{level}:{l}", level) for l in labels]
    S = sp.vstack(blocks).tocsr()
    return Hierarchy(S, pd.DataFrame(names, columns=["node", "level"]), n)


def aggregate(h: Hierarchy, bottom: np.ndarray) -> np.ndarray:
    """(n_bottom, T) -> (n_nodes, T)."""
    return np.asarray(h.S @ bottom)


def coherence_error(h: Hierarchy, all_forecasts: np.ndarray) -> dict:
    """Max / mean absolute gap between each node's forecast and the sum of its bottom forecasts
    (bottom rows are the last n_bottom nodes by construction: item_store level, in meta order)."""
    bottom = all_forecasts[h.level_index("item_store")]
    gap = np.abs(all_forecasts - aggregate(h, bottom))
    return {"max_abs_gap": float(gap.max()), "mean_abs_gap": float(gap.mean()),
            "coherent": bool(gap.max() < 1e-6 * max(1.0, np.abs(all_forecasts).max()))}
