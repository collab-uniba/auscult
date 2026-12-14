"""The four operating points of the work and the calibration of a threshold at each of them.

An operating point is a nominal rate of false episodes per clean hour: 1/6, 1/3, 1 and 6. On one machine the threshold
of a point is the lowest candidate threshold whose rate of false episodes on the clean rows of the training recordings
is at most the nominal rate (infinite if not even the highest one gets there). The candidates are the distinct finite
clean scores for the rules S, K23 and K36, and a fixed grid for the cumulative sum CU, whose reference value k is the
0.9 quantile of log1p(max(s, 0)) on the clean rows. A false episode is up to 12 consecutive rows in alarm.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from ros2_anomaly.evaluation.persistence import CUSUM_GRID, cusum_alarms, decision_score

NOMINAL_RATES = np.array([1 / 6, 1 / 3, 1.0, 6.0])
POINT_LABELS = ("p1over6", "p1over3", "p1", "p6")
WINDOW_SECONDS = 10.0
EPISODE_ROWS = 12
CUSUM_QUANTILE = 0.9


def cusum_reference(clean: Sequence[np.ndarray]) -> float:
    """The reference value k of the cumulative sum: the 0.9 quantile of log1p(max(s, 0)) on the finite clean scores."""
    v = np.concatenate([np.asarray(x, float) for x in clean]) if len(clean) else np.zeros(0)
    v = v[np.isfinite(v)]
    return float(np.quantile(np.log1p(np.maximum(v, 0)), CUSUM_QUANTILE)) if v.size else 0.0


def candidate_rates(clean: Sequence[np.ndarray], rule: str, k: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """For every candidate threshold (increasing) the false episodes per hour on the clean sequences (one per
    recording)."""
    from ros2_anomaly.evaluation.episodes import equivalent_episodes
    seq = [np.asarray(x, float) for x in clean if len(x)]
    hours = sum(len(x) * WINDOW_SECONDS for x in seq) / 3600.0
    if rule == "CU":
        cand = CUSUM_GRID
        ep = np.zeros(len(cand))
        for x in seq:
            ep += cusum_alarms(x, k).sum(1)
        return cand, ep / hours
    v = np.concatenate(seq) if seq else np.zeros(0)
    cand = np.unique(v[np.isfinite(v)])
    if cand.size == 0:
        return cand, np.zeros(0)
    z = np.concatenate([np.r_[decision_score(x, rule), -np.inf] for x in seq])
    ep = np.zeros(len(cand))
    for i0 in range(0, len(cand), 256):
        ep[i0:i0 + 256] = equivalent_episodes(z[None, :] > cand[i0:i0 + 256, None])
    return cand, ep / hours


def lowest_threshold_within(thresholds: np.ndarray, rates: np.ndarray, target: float) -> float:
    """The binary search of the launch: the lowest threshold with rate <= target (inf if not even the highest one, nan
    without candidates)."""
    if len(thresholds) == 0:
        return np.nan
    lo, hi = 0, len(thresholds) - 1
    if rates[hi] > target:
        return np.inf
    while lo < hi:
        mid = (lo + hi) // 2
        if rates[mid] <= target:
            hi = mid
        else:
            lo = mid + 1
    return float(thresholds[lo])


def calibrate(clean: Sequence[np.ndarray], rule: str, rates=NOMINAL_RATES) -> tuple[np.ndarray, float]:
    """The thresholds at the nominal rates on one machine and the k of the cumulative sum; `clean` holds the clean
    scores of the training recordings of the machine, one vector per recording."""
    seq = [np.asarray(x, float) for x in clean if len(x)]
    if not seq:
        return np.full(len(rates), np.nan), 0.0
    k = cusum_reference(seq)
    cand, rate = candidate_rates(seq, rule, k)
    return np.array([lowest_threshold_within(cand, rate, p) for p in rates]), k
