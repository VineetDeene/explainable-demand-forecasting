"""Deterministic SYNTHETIC retail data written in the exact M5 file schema.

Everything produced here is synthetic. It exists to exercise the pipeline and tests,
never to make claims about real retail forecasting performance.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

STORES = {"CA_1": "CA", "CA_2": "CA", "TX_1": "TX", "WI_1": "WI"}
DEPTS = {"FOODS_1": "FOODS", "HOBBIES_1": "HOBBIES", "HOUSEHOLD_1": "HOUSEHOLD"}


def generate_synthetic_m5(n_days: int = 420, items_per_dept: int = 4, seed: int = 0,
                          start: str = "2013-01-01") -> dict[str, pd.DataFrame]:
    """Return dict(sales, calendar, prices) with M5 column names (wide sales, d_1..d_N)."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=n_days, freq="D")
    wm = ((np.arange(n_days) + 5) // 7 + 11101).astype(int)  # week id, 7 days per week
    # --- calendar -----------------------------------------------------------
    event_days = rng.choice(np.arange(10, n_days - 5), size=n_days // 30, replace=False)
    ev1 = np.full(n_days, None, dtype=object)
    et1 = np.full(n_days, None, dtype=object)
    ev1[event_days] = [f"Event_{i}" for i in range(len(event_days))]
    et1[event_days] = rng.choice(["Cultural", "National", "Religious"], size=len(event_days))
    snap = {f"snap_{s}": (dates.day <= 10).astype(int) if s != "TX" else (dates.day % 2 == 0).astype(int)
            for s in ("CA", "TX", "WI")}
    calendar = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"), "wm_yr_wk": wm, "weekday": dates.day_name(),
        "wday": ((dates.dayofweek + 2 - 1) % 7) + 1, "month": dates.month, "year": dates.year,
        "d": [f"d_{i + 1}" for i in range(n_days)], "event_name_1": ev1, "event_type_1": et1,
        "event_name_2": None, "event_type_2": None, **snap})
    # --- items / prices ----------------------------------------------------
    rows, price_rows = [], []
    day = np.arange(n_days)
    for dept, cat in DEPTS.items():
        for k in range(items_per_dept):
            item = f"{dept}_{k + 1:03d}"
            base_price = float(rng.uniform(1.5, 12))
            base_rate = float(rng.choice([0.4, 1.5, 4.0, 9.0]))  # includes intermittent items
            weekly = rng.uniform(0.6, 1.5, size=7)
            for store, state in STORES.items():
                store_mult = float(rng.uniform(0.6, 1.6))
                # price changes at weekly granularity (promo weeks lower price)
                wk_ids = np.unique(wm)
                promo = rng.random(len(wk_ids)) < 0.15
                wk_price = np.round(base_price * np.where(promo, 0.8, 1.0), 2)
                start_wk = wk_ids[int(rng.integers(0, 3))]  # item not sold in the first weeks -> missing prices
                for w, p in zip(wk_ids, wk_price):
                    if w >= start_wk:
                        price_rows.append((store, item, int(w), float(p)))
                price_day = wk_price[np.searchsorted(wk_ids, wm)]
                rate = (base_rate * store_mult * weekly[dates.dayofweek]
                        * (1 + 0.2 * np.sin(2 * np.pi * day / 365.25))
                        * (1 + 0.5 * (ev1 != None))  # noqa: E711
                        * (base_price / price_day) ** 1.2
                        * (1 + 0.15 * snap[f"snap_{state}"] * (cat == "FOODS")))
                y = rng.poisson(rate)
                y[wm < start_wk] = 0
                rows.append({"id": f"{item}_{store}_validation", "item_id": item, "dept_id": dept,
                             "cat_id": cat, "store_id": store, "state_id": state,
                             **{f"d_{i + 1}": int(v) for i, v in enumerate(y)}})
    return {"sales": pd.DataFrame(rows), "calendar": calendar,
            "prices": pd.DataFrame(price_rows, columns=["store_id", "item_id", "wm_yr_wk", "sell_price"])}


def write_synthetic_m5(out_dir: str | Path, **kwargs) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    d = generate_synthetic_m5(**kwargs)
    paths = {"sales": out / "sales_train_validation.csv", "calendar": out / "calendar.csv",
             "prices": out / "sell_prices.csv"}
    for k, p in paths.items():
        d[k].to_csv(p, index=False)
    (out / "SYNTHETIC_DATA_NOTICE.txt").write_text(
        "These files are SYNTHETIC and follow the M5 schema. They are not real M5 data.\n")
    return paths
