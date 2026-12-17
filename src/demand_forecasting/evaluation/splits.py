"""Chronological rolling-origin splits with explicit leakage checks.

An origin ``o`` is the index of the last observed day; its targets are days o+1..o+H.
Evaluation windows are the LAST (n_val + n_test) non-overlapping H-day windows of the data.
A training origin is admissible for an evaluation window only if ALL its targets are
observed before that window's first origin, i.e. o_train + H <= first_eval_origin.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..utils.config import ConfigError


@dataclass
class Split:
    horizon: int
    n_days: int
    train_origins: list[int]       # for validation: targets end <= first val origin
    val_origins: list[int]
    test_train_origins: list[int]  # train + validation origins usable for the final test fit
    test_origins: list[int]

    def as_dict(self) -> dict:
        return {"horizon": self.horizon, "n_days": self.n_days, "val_origins": self.val_origins,
                "test_origins": self.test_origins, "n_train_origins": len(self.train_origins),
                "n_test_train_origins": len(self.test_train_origins),
                "train_origin_range": [min(self.train_origins), max(self.train_origins)]}


def make_split(n_days: int, horizon: int, n_val_windows: int, n_test_windows: int,
               train_origin_stride: int, min_history: int) -> Split:
    n_eval = n_val_windows + n_test_windows
    first_eval = n_days - n_eval * horizon - 1          # origin of the earliest eval window
    if first_eval < min_history + horizon:
        raise ConfigError(f"{n_days} days too short for {n_eval} windows of {horizon} days "
                          f"with min_history={min_history}")
    eval_origins = [first_eval + i * horizon for i in range(n_eval)]
    val_o, test_o = eval_origins[:n_val_windows], eval_origins[n_val_windows:]
    first_test = test_o[0]
    train = list(range(min_history, first_eval - horizon + 1, train_origin_stride))
    test_train = list(range(min_history, first_test - horizon + 1, train_origin_stride))
    s = Split(horizon, n_days, train, val_o, test_train, test_o)
    assert_no_leakage(s)
    return s


def assert_no_leakage(s: Split) -> None:
    """Raise AssertionError if any training target is not strictly observed before evaluation."""
    if s.val_origins:
        assert max(s.train_origins) + s.horizon <= min(s.val_origins), "train targets overlap validation origin"
    assert max(s.test_train_origins) + s.horizon <= min(s.test_origins), "train targets overlap test origin"
    for o in s.val_origins + s.test_origins:
        assert o + s.horizon < s.n_days, "evaluation window exceeds data"
    eo = sorted(s.val_origins + s.test_origins)
    assert all(b - a >= s.horizon for a, b in zip(eo, eo[1:])), "evaluation windows overlap"
