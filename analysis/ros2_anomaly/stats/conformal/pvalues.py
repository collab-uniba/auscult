"""Conformal p-values against a frozen clean calibration set.

The score convention across the whole system is: HIGHER = MORE ANOMALOUS.

Split conformal (the workhorse): given calibration scores s_1..s_n from
windows certified clean, the p-value of a test score s is

    p = (1 + #{i : s_i >= s}) / (n + 1)

Under exchangeability of the test window with the calibration windows,
p is super-uniform, so thresholding at alpha guarantees FPR <= alpha
(marginally). The resolution floor is 1/(n+1): with n=100 no p-value
can go below ~0.0099. Fine-grained power over time comes from the
martingale accumulation, not from a single window.

Cross-conformal: aggregates ranks across k folds. Its finite-sample
validity is only approximate (up to a factor <= 2 in the general case),
which we document instead of overclaiming.
"""

from __future__ import annotations

import numpy as np


class SplitConformal:
    """Frozen-calibration split conformal p-values.

    The calibration set is FROZEN at fit time: it only changes through
    an explicit re-fit, which in the system is authorised by the
    reference-lifecycle gate. ``extend`` supports
    the online protocol used by the martingale gate: appending windows
    that passed the admission gate grows the calibration set without
    refitting anything else.
    """

    def __init__(self) -> None:
        self._sorted_scores: np.ndarray | None = None

    @property
    def n_calibration(self) -> int:
        return 0 if self._sorted_scores is None else int(self._sorted_scores.size)

    @property
    def resolution_floor(self) -> float:
        """Smallest reachable p-value, 1/(n+1). +inf when unfitted."""
        n = self.n_calibration
        return float("inf") if n == 0 else 1.0 / (n + 1)

    def fit(self, calibration_scores) -> "SplitConformal":
        arr = np.asarray(calibration_scores, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            raise ValueError("calibration set is empty after removing non-finite scores")
        self._sorted_scores = np.sort(arr)
        return self

    def extend(self, new_scores) -> None:
        """Append admitted scores (online protocol). Keeps sorted order."""
        arr = np.asarray(new_scores, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return
        if self._sorted_scores is None:
            self._sorted_scores = np.sort(arr)
        else:
            self._sorted_scores = np.sort(np.concatenate([self._sorted_scores, arr]))

    def pvalue(self, score: float) -> float:
        """p = (1 + #{cal >= score}) / (n + 1). NaN scores get p = 1.0."""
        if self._sorted_scores is None:
            raise RuntimeError("SplitConformal is not fitted")
        if not np.isfinite(score):
            return 1.0
        n = self._sorted_scores.size
        # Count of calibration scores >= score, via searchsorted on the
        # ascending array: elements from position idx onward are >= score.
        idx = np.searchsorted(self._sorted_scores, score, side="left")
        n_ge = n - idx
        return float((1 + n_ge) / (n + 1))

    def pvalues(self, scores) -> np.ndarray:
        """Vectorised ``pvalue`` over an array of scores."""
        if self._sorted_scores is None:
            raise RuntimeError("SplitConformal is not fitted")
        arr = np.asarray(scores, dtype=np.float64)
        n = self._sorted_scores.size
        idx = np.searchsorted(self._sorted_scores, arr, side="left")
        out = (1 + (n - idx)) / (n + 1)
        out = np.where(np.isfinite(arr), out, 1.0)
        return out.astype(np.float64)


def cross_conformal_pvalue(fold_calibration_scores, fold_test_scores) -> float:
    """Cross-conformal p-value from per-fold calibration/test scores.

    Args:
        fold_calibration_scores: sequence of k arrays; fold j holds the
            calibration scores produced by the model trained WITHOUT
            fold j and applied to fold j.
        fold_test_scores: sequence of k floats; entry j is the score the
            j-th fold's model assigns to the test point.

    Returns:
        p = (1 + sum_j #{s in fold_j : s >= t_j}) / (n_total + 1).

    Validity note (documented, not hidden): this aggregation is only
    approximately valid in finite samples (up to a factor <= 2 in the
    general case). Use SplitConformal when the exact marginal guarantee
    matters more than data efficiency.
    """
    if len(fold_calibration_scores) != len(fold_test_scores):
        raise ValueError("fold lists must have the same length")
    if not fold_calibration_scores:
        raise ValueError("need at least one fold")
    total = 0
    n_total = 0
    for cal, t in zip(fold_calibration_scores, fold_test_scores):
        arr = np.asarray(cal, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        n_total += arr.size
        if not np.isfinite(t):
            total += arr.size  # NaN test score: maximally conservative
        else:
            total += int(np.sum(arr >= t))
    if n_total == 0:
        raise ValueError("all folds empty after removing non-finite scores")
    return float((1 + total) / (n_total + 1))
