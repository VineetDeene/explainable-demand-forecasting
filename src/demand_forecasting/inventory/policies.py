"""Transparent inventory recommendation formulas.

ALL inputs except the forecast are ASSUMPTIONS (M5 has no stock, lead-time or cost data).
Notation: L lead time (days), R review period (days), P = L + R protection period,
z = Phi^-1(service level), D_L / D_P = sum of forecast daily demand over L / P days.

  sigma_P (method "sqrt_time") = sigma_daily * sqrt(P)    -- assumes independent daily errors
  sigma_P (method "empirical") = std of historical P-day forecast-error sums (given directly)
  safety stock      SS = z * sigma_P
  reorder point    ROP = D_L + z * sigma_L          (continuous-review view)
  order-up-to level  S = D_P + SS                   (periodic-review view)
  suggested order    Q = max(0, S - inventory_position)
  stockout risk during lead time ~= 1 - Phi((IP - D_L) / sigma_L)  [normal approximation; poor
        for intermittent/low-count demand, so treat as indicative only]
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.stats import norm


@dataclass
class Recommendation:
    expected_lead_time_demand: float
    expected_protection_demand: float
    sigma_lead_time: float
    sigma_protection: float
    z: float
    safety_stock: float
    reorder_point: float
    order_up_to_level: float
    inventory_position: float | None
    suggested_order_qty: float | None
    order_now: bool | None
    stockout_risk_lead_time: float | None
    method: str
    explanation: str

    def as_dict(self) -> dict:
        return asdict(self)


def z_value(service_level: float) -> float:
    if not 0.5 < service_level < 1:
        raise ValueError("service_level must be in (0.5, 1)")
    return float(norm.ppf(service_level))


def recommend(daily_forecast: np.ndarray, lead_time_days: int, service_level: float,
              review_period_days: int = 1, daily_sigma: float | None = None,
              inventory_position: float | None = None, method: str = "sqrt_time",
              sigma_protection: float | None = None, sigma_lead_time: float | None = None) -> Recommendation:
    """``daily_forecast`` must cover at least L+R future days (non-negative)."""
    f = np.asarray(daily_forecast, float)
    L, R = int(lead_time_days), int(review_period_days)
    if L < 1 or R < 1:
        raise ValueError("lead time and review period must be >= 1 day")
    if len(f) < L + R:
        raise ValueError(f"need >= {L + R} forecast days, got {len(f)}")
    if (f < 0).any():
        raise ValueError("forecast demand must be non-negative")
    z = z_value(service_level)
    d_l, d_p = float(f[:L].sum()), float(f[:L + R].sum())
    if method == "sqrt_time":
        if daily_sigma is None or daily_sigma < 0:
            raise ValueError("daily_sigma >= 0 required for method 'sqrt_time'")
        s_p, s_l = daily_sigma * np.sqrt(L + R), daily_sigma * np.sqrt(L)
    elif method == "empirical":
        if sigma_protection is None or sigma_lead_time is None:
            raise ValueError("'empirical' needs sigma_protection and sigma_lead_time")
        s_p, s_l = float(sigma_protection), float(sigma_lead_time)
    else:
        raise ValueError(f"unknown method '{method}'")
    ss = z * s_p
    rop = d_l + z * s_l
    S = d_p + ss
    q = risk = order_now = None
    if inventory_position is not None:
        q = max(0.0, S - inventory_position)
        order_now = bool(inventory_position <= rop)
        risk = float(1 - norm.cdf((inventory_position - d_l) / s_l)) if s_l > 0 else float(inventory_position < d_l)
    expl = (f"Forecast demand over the {L}-day lead time is {d_l:.1f} units. With a {service_level:.0%} "
            f"service-level assumption (z={z:.2f}) and sigma over the protection period of {s_p:.2f}, "
            f"safety stock is {ss:.1f}, so reorder point = {rop:.1f} and order-up-to level = {S:.1f}.")
    if q is not None:
        expl += (f" With inventory position {inventory_position:.1f}, suggested order = {q:.1f} "
                 f"({'at/below' if order_now else 'above'} the reorder point).")
    expl += " Lead time, service level and inventory position are user assumptions, not M5 data."
    return Recommendation(d_l, d_p, s_l, s_p, z, ss, rop, S, inventory_position, q, order_now, risk, method, expl)
