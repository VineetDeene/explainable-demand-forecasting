"""Forecast reconciliation: y_tilde = S G y_hat, G = (S' W^-1 S)^-1 S' W^-1.

W (n_nodes x n_nodes) by method:
  ols         W = I
  wls_struct  W = diag(S 1)               (number of bottom series under each node)
  wls_var     W = diag(Var of in-sample base-forecast residuals)
  mint_shrink W = lambda*diag(Sigma) + (1-lambda)*Sigma, Sigma = residual covariance, with the
              Schafer-Strimmer shrinkage intensity lambda (Wickramasuriya et al. 2019, MinT-shrink).
Memory: O(n^2) (two n x n products); the earlier (T,n,n) formulation needed ~15 GiB at n=1033.
Numerics: residual variances floored at eps*mean(var); W symmetrised and ridge-regularised until
Cholesky succeeds; (S' W^-1 S) solved by ``solve`` (never an explicit inverse). Dense algebra
costs O(n_nodes^2) memory and O(n_nodes^3) time, so mint_shrink is intended for small/medium
hierarchies -- it raises if the dense size exceeds ``max_dense_cells`` (use wls_var/wls_struct
for the full 42,840-node M5 hierarchy). Optional non-negativity: negative reconciled bottom
forecasts are clipped to 0 and ALL nodes re-aggregated, so coherence is preserved.
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla

from .aggregation import Hierarchy, aggregate


def shrinkage_covariance(R: np.ndarray, eps: float = 1e-8) -> tuple[np.ndarray, float]:
    """Schafer-Strimmer shrinkage toward the diagonal. R: (T, n) residuals. Returns (W, lambda)."""
    T, n = R.shape
    Rc = R - R.mean(axis=0)
    sd = Rc.std(axis=0, ddof=1)
    sd = np.maximum(sd, eps * max(sd.mean(), 1.0))
    Z = Rc / sd
    corr = (Z.T @ Z) / (T - 1)
    # variance of empirical correlations
    # Variance of the empirical correlations (Schafer-Strimmer), WITHOUT materialising a (T,n,n) tensor:
    # sum_t (z_ti z_tj - mean_ij)^2 = (Z^2)'(Z^2) - T*mean_ij^2, with mean_ij = (Z'Z)_ij / T.
    Z2 = Z ** 2
    ss = Z2.T @ Z2 - (Z.T @ Z) ** 2 / T
    var_r = (T / (T - 1) ** 3) * ss
    off = ~np.eye(n, dtype=bool)
    num = var_r[off].sum()
    den = (corr[off] ** 2).sum()
    lam = float(np.clip(num / den, 0, 1)) if den > 0 else 1.0
    corr_s = corr.copy()
    corr_s[off] *= (1 - lam)
    W = corr_s * np.outer(sd, sd)
    return (W + W.T) / 2, lam


def _make_W(method: str, h: Hierarchy, residuals: np.ndarray | None) -> np.ndarray:
    n = h.n_nodes
    if method == "ols":
        return np.eye(n)
    if method == "wls_struct":
        return np.diag(np.asarray(h.S.sum(axis=1)).ravel())
    if residuals is None:
        raise ValueError(f"method '{method}' needs in-sample residuals (T, n_nodes)")
    if residuals.shape[1] != n:
        raise ValueError("residuals must have one column per hierarchy node")
    if method == "wls_var":
        v = residuals.var(axis=0, ddof=1)
        return np.diag(np.maximum(v, 1e-8 * max(v.mean(), 1.0)))
    if method == "mint_shrink":
        W, _ = shrinkage_covariance(residuals)
        return W
    raise ValueError(f"unknown reconciliation method '{method}'")


def reconcile(h: Hierarchy, base_forecasts: np.ndarray, method: str = "ols",
              residuals: np.ndarray | None = None, nonneg: bool = True,
              max_dense_cells: int = 40_000_000) -> np.ndarray:
    """base_forecasts: (n_nodes, T). Returns coherent forecasts (n_nodes, T)."""
    if base_forecasts.shape[0] != h.n_nodes:
        raise ValueError("base_forecasts must have one row per hierarchy node")
    if h.n_nodes ** 2 > max_dense_cells:
        raise MemoryError(f"{h.n_nodes}^2 dense cells exceeds max_dense_cells; use a diagonal method "
                          "on a smaller subset or raise the limit")
    S = h.S.toarray()
    W = _make_W(method, h, residuals)
    ridge = 0.0
    for _ in range(8):  # regularise until positive definite
        try:
            L = sla.cholesky(W + ridge * np.eye(len(W)) * np.trace(W) / len(W), lower=True)
            break
        except sla.LinAlgError:
            ridge = 1e-8 if ridge == 0 else ridge * 100
    else:
        raise np.linalg.LinAlgError("W could not be regularised to positive definite")
    Winv_S = sla.cho_solve((L, True), S)                       # W^-1 S
    A = S.T @ Winv_S                                           # S' W^-1 S
    G_yhat = np.linalg.solve(A, Winv_S.T @ base_forecasts)     # G y_hat  (bottom-level)
    if nonneg:
        G_yhat = np.clip(G_yhat, 0, None)
    return aggregate(h, G_yhat)
