"""E-values: the currency of the L1+L2+L3 fusion.

Why e-values: the arithmetic mean of e-values is an e-value under
ARBITRARY dependence (Wang & Ramdas), which is exactly what we need to
merge evidence from three levels that watch the same windows. The L3
martingale is already an e-process and is used directly; L2 p-values
and L1 flag counts are converted with the explicit calibrators below,
each with its documented power loss.
"""

from __future__ import annotations

import math

import numpy as np


def p_to_e_calibrator(pvalue: float, cap: float = 1e6) -> float:
    """Standard calibrator e = 1 / (2 * sqrt(p)).

    Valid: integral over p in (0,1] of 1/(2 sqrt(p)) dp = 1, so under
    the null E[e] <= 1 for any super-uniform p. Documented power loss:
    even p = 0.01 maps only to e = 5; single-window evidence is weak by
    construction, and that is intentional (the strong evidence channel
    is the martingale). ``cap`` guards p -> 0 numerics.
    """
    if not 0.0 <= pvalue <= 1.0:
        raise ValueError(f"pvalue must be in [0,1], got {pvalue}")
    if pvalue == 0.0:
        return cap
    return float(min(1.0 / (2.0 * math.sqrt(pvalue)), cap))


def binomial_evalue(
    n_flagged: int,
    n_cells: int,
    baseline_rate: float,
    alternative_rate: float | None = None,
    cap: float = 1e6,
) -> float:
    """Likelihood-ratio e-value for the L1 flag count of one node.

    L1 emits binary flags per cell; under nominal behaviour a node's
    cells are flagged at ``baseline_rate`` (estimated on the golden
    set). The likelihood ratio of Binomial(alternative) vs
    Binomial(baseline) is a valid e-value for any FIXED alternative
    chosen a priori. Default alternative: 2x the baseline rate, a
    deliberate config-fixed choice (no data peeking).
    """
    if n_cells <= 0:
        raise ValueError("n_cells must be positive")
    if not 0 <= n_flagged <= n_cells:
        raise ValueError("n_flagged must be in [0, n_cells]")
    p0 = min(max(baseline_rate, 1e-9), 1.0 - 1e-9)
    p1 = 2.0 * p0 if alternative_rate is None else alternative_rate
    p1 = min(max(p1, 1e-9), 1.0 - 1e-9)
    if p1 <= p0:
        raise ValueError("alternative_rate must exceed baseline_rate")
    log_e = n_flagged * (math.log(p1) - math.log(p0)) + (n_cells - n_flagged) * (
        math.log(1.0 - p1) - math.log(1.0 - p0)
    )
    return float(min(math.exp(log_e), cap))


def mean_evalue(evalues) -> float:
    """Arithmetic mean of e-values: an e-value under arbitrary dependence.

    Note: a non-informative level (e ~ 1)
    dilutes the mean. That is the documented trade-off of validity-first
    merging; weighted variants are a possible refinement.
    """
    arr = np.asarray(evalues, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("evalues must be a non-empty 1-D sequence")
    if np.any(arr < 0) or not np.all(np.isfinite(arr)):
        raise ValueError("e-values must be finite and non-negative")
    return float(arr.mean())
