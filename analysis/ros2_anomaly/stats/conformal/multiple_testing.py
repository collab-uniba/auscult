"""Multiple-testing procedures over the per-node p-values / e-values.

The default is Benjamini-Yekutieli (BY): FDR control valid under
ARBITRARY dependence, which covers nodes sharing the host CPU without
leaning on PRDS arguments whose scope is narrower. BH stays available
as the higher-power option whose assumption
(PRDS) must be declared when used. e-BH operates on e-values and is the
natural choice for the L3 martingale lane, where e-values are native.

All procedures return the boolean rejection mask aligned with the input.
"""

from __future__ import annotations

import numpy as np


def _as_clean_array(values, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} is empty")
    return arr


def benjamini_hochberg(pvalues, alpha: float = 0.1) -> np.ndarray:
    """BH step-up. Exact FDR control under PRDS (declare when relying on it)."""
    p = _as_clean_array(pvalues, "pvalues")
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in (0,1), got {alpha}")
    m = p.size
    order = np.argsort(p)
    ranked = p[order]
    thresholds = alpha * (np.arange(1, m + 1) / m)
    passing = np.nonzero(ranked <= thresholds)[0]
    mask = np.zeros(m, dtype=bool)
    if passing.size:
        k = passing[-1]
        mask[order[: k + 1]] = True
    return mask


def benjamini_yekutieli(pvalues, alpha: float = 0.1) -> np.ndarray:
    """BY step-up: BH at level alpha / H_m, H_m = sum_{i<=m} 1/i.

    Valid under arbitrary dependence. This is the fixed-config default
    for the cross-node decision.
    """
    p = _as_clean_array(pvalues, "pvalues")
    m = p.size
    harmonic = float(np.sum(1.0 / np.arange(1, m + 1)))
    return benjamini_hochberg(p, alpha=alpha / harmonic)


def e_benjamini_hochberg(evalues, alpha: float = 0.1) -> np.ndarray:
    """e-BH (Wang & Ramdas): reject the k largest e-values where
    e_(k) >= m / (alpha * k), with k maximal. FDR <= alpha under
    arbitrary dependence, no correction factor.
    """
    e = _as_clean_array(evalues, "evalues")
    if np.any(e < 0):
        raise ValueError("e-values must be non-negative")
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in (0,1), got {alpha}")
    m = e.size
    order = np.argsort(-e)  # descending
    ranked = e[order]
    ks = np.arange(1, m + 1)
    passing = np.nonzero(ranked >= m / (alpha * ks))[0]
    mask = np.zeros(m, dtype=bool)
    if passing.size:
        k = passing[-1]
        mask[order[: k + 1]] = True
    return mask
