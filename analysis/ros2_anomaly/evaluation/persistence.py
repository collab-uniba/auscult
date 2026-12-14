"""The persistence rules of the work: how a score becomes an alarm.

S raises the alarm when the score is above the threshold; K23 when two of the last three rows are, K36 when three of
the last six are; CU is the cumulative sum of the launch on log1p(max(s, 0)) - k, reset at every trigger. For S, K23 and
K36 the alarm at threshold theta is the decision score above theta, so one decision score serves every threshold. Rows
whose score is not finite never raise the alarm.
"""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

RULES = ("S", "K23", "K36", "CU")
TRANSFORMS = ("S", "K23", "K36")
_K_OF_N = {"K23": (2, 3), "K36": (3, 6)}
CUSUM_GRID = np.unique(np.r_[0.0, np.geomspace(1e-3, 1e5, 600)])


def decision_score(scores, rule: str) -> np.ndarray:
    """The decision score of rule S, K23 or K36: the score; the second highest of the last 3 rows; the third highest of
    the last 6. Scores that are not finite count as -inf."""
    x = np.where(np.isfinite(scores), scores, -np.inf).astype(float)
    if rule == "S":
        return x
    kk, n = _K_OF_N[rule]
    p = np.r_[np.full(n - 1, -np.inf), x]
    return np.sort(sliding_window_view(p, n), axis=1)[:, n - kk]


def decision_scores(scores) -> dict:
    """The decision scores of S, K23 and K36 at once."""
    x = np.where(np.isfinite(scores), scores, -np.inf)
    out = {"S": x}
    for name, (kk, n) in _K_OF_N.items():
        p = np.r_[np.full(n - 1, -np.inf), x]
        out[name] = np.sort(sliding_window_view(p, n), axis=1)[:, n - kk]
    return out


def cusum_alarms(scores, k: float, grid=CUSUM_GRID) -> np.ndarray:
    """(len(grid), len(scores)) boolean: the cumulative sum of the launch on log1p(max(s, 0)) - k, reset at every
    trigger, for every threshold of the grid at once."""
    x = np.where(np.isfinite(scores), scores, -np.inf)
    v = np.log1p(np.maximum(np.where(np.isfinite(x), x, 0.0), 0.0))
    st = np.zeros(len(grid))
    out = np.zeros((len(grid), len(v)), bool)
    for i, vi in enumerate(v):
        st = np.maximum(0.0, st + vi - k)
        al = st > grid
        out[:, i] = al
        st[al] = 0.0
    return out


class OnlineRule:
    """One persistence rule applied one row at a time, for several thresholds at once. window(z) returns one boolean
    per threshold; thresholds that are not finite never raise the alarm."""

    def __init__(self, rule: str, thresholds, k: float = 0.0):
        self.rule = rule
        self.th = np.asarray(thresholds, float)
        self.ok = np.isfinite(self.th)
        self.k = float(k)
        if rule in _K_OF_N:
            self.kk, self.n = _K_OF_N[rule]
            self.queue = np.zeros((self.n, len(self.th)), np.int8)
            self.i = 0
        elif rule == "CU":
            self.st = np.zeros(len(self.th))
        elif rule != "S":
            raise ValueError(rule)

    def window(self, z) -> np.ndarray:
        z = float(z)
        finite = np.isfinite(z)
        if self.rule == "S":
            return (z > self.th) & self.ok if finite else np.zeros(len(self.th), bool)
        if self.rule == "CU":
            v = np.log1p(max(z, 0.0)) if finite else 0.0
            self.st = np.maximum(0.0, self.st + v - self.k)
            al = (self.st > self.th) & self.ok
            self.st[al] = 0.0
            return al
        self.queue[self.i % self.n] = ((z > self.th) & self.ok) if finite else 0
        self.i += 1
        return self.queue.sum(0) >= self.kk
