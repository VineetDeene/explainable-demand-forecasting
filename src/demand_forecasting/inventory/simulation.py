"""Periodic-review order-up-to simulation under IDENTICAL realised demand.

Timeline each day t: (1) orders due arrive; (2) on review days compute
S_t = sum(forecast[t+1 .. t+L+R]) + z*sigma*sqrt(L+R) and order max(0, S_t - on_hand - on_order);
(3) demand occurs, unmet demand is LOST (no backorders); (4) end-of-day stock is recorded.
Orders placed on day t arrive at the start of day t+L. Initial stock = S_0 (configurable).
All parameters are simulation assumptions; results are simulated, not business outcomes.
Policies differ ONLY in the forecast / sigma they feed to the same rule.
"""
from __future__ import annotations

import numpy as np

from .policies import z_value


def simulate_order_up_to(demand: np.ndarray, forecast: np.ndarray, sigma: np.ndarray, lead_time: int,
                         review_period: int, service_level: float, holding_cost: float,
                         stockout_cost: float, order_cost: float, initial_inventory: str = "order_up_to") -> dict:
    """demand, forecast: (n_series, T) where forecast[:, t] is the forecast for day t;
    sigma: (n_series,) daily demand-error sigma."""
    n, T = demand.shape
    L, R = lead_time, review_period
    z = z_value(service_level)
    P = L + R
    pad = np.concatenate([forecast, np.repeat(forecast[:, -1:], P, axis=1)], axis=1)
    csum = np.concatenate([np.zeros((n, 1)), np.cumsum(pad, axis=1)], axis=1)
    def S_at(t):  # forecast sum over days t+1..t+P (clamped), per series
        return csum[:, t + 1 + P] - csum[:, t + 1] + z * sigma * np.sqrt(P)
    on_hand = np.zeros(n)
    if initial_inventory == "order_up_to":
        on_hand = (csum[:, P] - csum[:, 0]) + z * sigma * np.sqrt(P)   # days 0..P-1
    pipeline = np.zeros((n, T + L + 1))
    end_stock = np.zeros((n, T))
    unmet = np.zeros((n, T))
    n_orders = 0
    for t in range(T):
        on_hand = on_hand + pipeline[:, t]
        if t % R == 0:
            on_order = pipeline[:, t + 1: t + L + 1].sum(axis=1)
            q = np.maximum(0.0, S_at(t) - on_hand - on_order)
            pipeline[:, t + L] += q
            n_orders += int((q > 0).sum())
        sold = np.minimum(on_hand, demand[:, t])
        unmet[:, t] = demand[:, t] - sold
        on_hand = on_hand - sold
        end_stock[:, t] = on_hand
    # excess: end stock above realised demand of the next P days
    dcs = np.concatenate([np.zeros((n, 1)), np.cumsum(np.concatenate([demand, np.zeros((n, P))], axis=1), axis=1)], axis=1)
    nxt = np.stack([dcs[:, np.minimum(t + 1 + P, dcs.shape[1] - 1)] - dcs[:, t + 1] for t in range(T)], axis=1)
    excess = np.maximum(0.0, end_stock - nxt)
    total_demand = float(demand.sum())
    cost = holding_cost * end_stock.sum() + stockout_cost * unmet.sum() + order_cost * n_orders
    return {"stockout_rate": float((unmet > 0).mean()),
            "fill_rate": float(1 - unmet.sum() / total_demand) if total_demand > 0 else float("nan"),
            "unmet_units": float(unmet.sum()), "avg_inventory_units": float(end_stock.mean()),
            "avg_excess_units": float(excess.mean()), "n_orders": n_orders, "total_cost": float(cost)}
