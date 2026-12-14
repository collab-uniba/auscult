"""Frozen-reference two-window drift test (MMC+ principle).

Compares a recent window of values against a FROZEN reference sample
using the 1-D Wasserstein distance, with the alarm threshold calibrated
from the reference's own internal variability (bootstrap of same-sized
subsamples, mean + 3*std, the MMC+ recipe). The reference never moves,
so a slow drift cannot be absorbed: it can only grow the distance.

Used twice in the lifecycle: against the CURRENT
frozen reference and against the EPOCH-0 golden anchor, so that
slice-wise absorption across retraining cycles is caught.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import wasserstein_distance


@dataclass(frozen=True, slots=True)
class TwoWindowResult:
    distance: float
    threshold: float
    drifted: bool
    n_reference: int
    n_recent: int


def two_window_test(
    reference,
    recent,
    n_bootstrap: int = 200,
    n_sigma: float = 3.0,
    rng: np.random.Generator | None = None,
) -> TwoWindowResult:
    """Wasserstein two-window test with self-calibrated threshold.

    Args:
        reference: frozen reference sample (1-D). Never updated here.
        recent: recent window of values (1-D).
        n_bootstrap: bootstrap draws for the null distance distribution.
        n_sigma: threshold = mean + n_sigma * std of the null distances.
        rng: numpy Generator; pass a seeded one for deterministic tests.
    """
    ref = np.asarray(reference, dtype=np.float64)
    rec = np.asarray(recent, dtype=np.float64)
    ref = ref[np.isfinite(ref)]
    rec = rec[np.isfinite(rec)]
    if ref.size < 8:
        raise ValueError(f"reference too small ({ref.size} < 8)")
    if rec.size < 4:
        raise ValueError(f"recent window too small ({rec.size} < 4)")
    if rng is None:
        rng = np.random.default_rng()

    observed = float(wasserstein_distance(ref, rec))

    # Null: distance between the reference and same-sized subsamples of
    # itself. Captures the reference's internal variability at the
    # recent-window sample size.
    null_distances = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        sub = rng.choice(ref, size=rec.size, replace=True)
        null_distances[b] = wasserstein_distance(ref, sub)
    threshold = float(null_distances.mean() + n_sigma * null_distances.std())

    # Degenerate reference (constant series, MAD-zero family): any
    # deviation from the constant is drift by definition.
    if threshold == 0.0:
        drifted = observed > 0.0
    else:
        drifted = observed > threshold

    return TwoWindowResult(
        distance=observed,
        threshold=threshold,
        drifted=bool(drifted),
        n_reference=int(ref.size),
        n_recent=int(rec.size),
    )
