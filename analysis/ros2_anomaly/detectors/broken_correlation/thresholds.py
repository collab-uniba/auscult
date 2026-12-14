"""
Threshold selection on L2 training scores.

Two strategies to turn the distribution of scores on CLEAN training windows
into a decision threshold:

  - `quantile`: empirical q-quantile of the training scores. Simple, but
    bounded by the training maximum.
  - `pot`: Peaks Over Threshold with a GPD tail fit, extrapolating beyond
    the training maximum. Same math as the L1 SPOT detector used by
    `ros2_anomaly.detectors.step.multi_method`: the GPD method-of-moments estimator
    (Hosking-Wallis) and the inverted-CDF threshold formula are copied from
    `ros2_anomaly/detectors/step/baselines/spot.py` (`_gpd_pot_mom`, `SPOTDetector.fit`).

Short-training regime (the phase5 runs have n_train ~= 61): a fixed 98%
initial quantile leaves ~1 excess and the GPD tail cannot be fitted. `pot`
therefore takes an `init_quantile` parameter with an ADAPTIVE default:
try 0.98, and if fewer than 5 excesses survive, retry at 0.90; if even
that tail is too sparse, fall back to the empirical `quantile(0.995)` of
the training scores: a reachable threshold, unlike the old
`max + 3 * range` fallback which no test score could ever exceed.

A third strategy, `pooled_pot` (below, driven by the eval harness
`evaluate_all`), is the "fixed configuration" protocol: each run's training
scores are ROBUSTLY STANDARDIZED: (score - per-run median) / per-run
robust deviation (`robust_std` below): and ONE POT threshold is fitted on
the pooled standardized scores of every run. The centering matters:
scaling alone leaves the per-run mean offset in place, so for a model with
a high score baseline (e.g. maha_node) the common threshold lands below
the nominal level of some runs (FPR blow-up) and far above others.

`apply_threshold` uses a STRICT `>` so a degenerate all-equal score
distribution (e.g. the `zero` model) never flags anything.
"""

from __future__ import annotations

import math

import numpy as np


def _clean_scores(scores) -> np.ndarray:
    arr = np.asarray(scores, dtype=float).ravel()
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        raise ValueError("no valid (non-NaN) scores to fit a threshold on")
    return arr


def quantile(scores_train, q: float = 0.995) -> float:
    """Empirical q-quantile of the training scores."""
    if not 0.0 < q <= 1.0:
        raise ValueError(f"q must be in (0, 1], got {q}")
    return float(np.quantile(_clean_scores(scores_train), q))


def _gpd_mom(excesses: np.ndarray) -> tuple[float, float]:
    """
    Method-of-moments estimator for GPD(shape, scale) on excesses (X - u, > 0).
    Returns (gamma, sigma).

    Closed form (Hosking-Wallis), copied from ros2_anomaly/detectors/step/baselines/spot.py:
      mean = m1, var = m2
      gamma = 0.5 * (1 - m1**2 / m2)
      sigma = m1 * (1 - gamma)
    """
    n = excesses.size
    m1 = float(np.mean(excesses)) if n else 0.0
    if n < 5:
        return 0.0, max(m1, 1e-9)
    m2 = float(np.var(excesses, ddof=1))
    if m2 < 1e-12:
        return 0.0, max(m1, 1e-9)
    gamma = 0.5 * (1.0 - m1 * m1 / m2)
    sigma = m1 * (1.0 - gamma)
    if sigma <= 0:
        sigma = max(m1, 1e-9)
    return gamma, sigma


def pot(
    scores_train,
    q_risk: float = 1e-3,
    init_quantile: float | None = None,
) -> float:
    """
    POT threshold z_q with P(score > z_q) ~= q_risk under the fitted GPD tail.

    Mirrors SPOTDetector.fit (ros2_anomaly/detectors/step/baselines/spot.py): the tail above
    the empirical initial quantile is fitted with the method-of-moments GPD.

    `init_quantile=None` (default) is ADAPTIVE: try 0.98, and if the tail
    has fewer than 5 excesses (short trainings: n=61 leaves ~1 excess at
    0.98), retry at 0.90. An explicit float tries only that quantile.
    If no candidate quantile yields >= 5 excesses, fall back to the
    empirical quantile(0.995) of the training scores: finite and
    REACHABLE, unlike the former max + 3 * range fallback.
    """
    vals = _clean_scores(scores_train)
    n = vals.size
    fallback = float(np.quantile(vals, 0.995))
    candidates = (0.98, 0.90) if init_quantile is None else (float(init_quantile),)

    sv = np.sort(vals)
    for iq in candidates:
        idx = min(max(int(iq * n), 0), n - 1)
        u = float(sv[idx])
        excesses = vals[vals > u] - u
        if excesses.size < 5:
            continue
        gamma, sigma = _gpd_mom(excesses)
        # Inverted GPD CDF:
        #   P(X > z) = (Nu/n) * (1 + gamma * (z-u)/sigma)^(-1/gamma)
        # Solve for z given P = q_risk (copied from SPOTDetector.fit):
        ratio = (q_risk * n) / max(1, excesses.size)
        if abs(gamma) < 1e-9:
            # Exponential limit (gamma -> 0): z = u + sigma * ln(Nu / (qn))
            return u + sigma * math.log(1.0 / max(ratio, 1e-30))
        try:
            return u + (sigma / gamma) * (ratio ** (-gamma) - 1.0)
        except (ValueError, OverflowError):
            return u + 3.0 * sigma
    return fallback


def robust_std(scores, floor: float = 1e-9) -> float:
    """
    Robust deviation of a score sample: 1.4826 * MAD (consistent with the
    std of a Gaussian). Degenerate distributions (MAD ~ 0) fall back to the
    plain std; the result is floored at `floor` so it is always a valid
    divisor. Used by `pooled_pot` to standardize per-run training scores
    before pooling them.
    """
    vals = _clean_scores(scores)
    mad = float(np.median(np.abs(vals - np.median(vals))))
    scale = 1.4826 * mad
    if scale <= floor:
        scale = float(np.std(vals))
    return max(scale, floor)


def pooled_pot(scores_per_run, q_risk: float = 1e-3) -> tuple[float, list[float]]:
    """
    Cross-run POT threshold on robustly standardized training scores: the
    fixed-configuration protocol (see module docstring).

    Each run's training scores are standardized as

        (score - median_run) / robust_std_run

    i.e. CENTERED on the per-run median and scaled by the per-run robust
    deviation, so pooling compares tail shapes rather than absolute score
    levels. One POT threshold `thr_std` is fitted on the pooled
    standardized scores of all runs; the per-run thresholds returned are

        median_run + thr_std * robust_std_run

    the SAME standardized threshold mapped back into each run's original
    score units.

    Returns (thr_std, thresholds_per_run), thresholds in run order.
    """
    runs = [_clean_scores(s) for s in scores_per_run]
    if not runs:
        raise ValueError("no runs to fit a pooled threshold on")
    centers = [float(np.median(v)) for v in runs]
    scales = [robust_std(v) for v in runs]
    pooled = np.concatenate(
        [(v - c) / s for v, c, s in zip(runs, centers, scales)]
    )
    thr_std = pot(pooled, q_risk=q_risk)
    return thr_std, [c + thr_std * s for c, s in zip(centers, scales)]


def apply_threshold(scores, thr: float) -> np.ndarray:
    """Boolean prediction per window: score STRICTLY above the threshold."""
    arr = np.asarray(scores, dtype=float).ravel()
    out = np.zeros(arr.shape, dtype=bool)
    valid = ~np.isnan(arr)
    out[valid] = arr[valid] > thr
    return out
