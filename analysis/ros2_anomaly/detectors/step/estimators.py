"""Pluggable statistical estimators for L1 adaptive thresholds.

This module provides a small protocol and two concrete implementations.
Both estimators expose the same interface, so the rest of L1 does not know
nor care which one is active. The choice is made in the YAML configuration
per metric.

MeanStdEstimator
    Classic mean and standard deviation. Threshold is mu +/- k*sigma.
    Matches the semantics described in the ICRA paper (k=3).

MedianMadEstimator
    Robust alternative based on the median and the Median Absolute Deviation.
    Threshold is median +/- k*MAD. Default k=4.45 corresponds to the asymptotic
    equivalence with 3*sigma under the Gaussian assumption
    (MAD ~= 0.6745 * sigma, so 3 / 0.6745 ~= 4.45).

Rationale for having both: ROS 2 callback latencies are typically log-normal
or heavy-tailed. The mean/std estimator is fragile during warm-up and in the
presence of outliers, because a small number of extreme samples inflates
sigma. The median/MAD estimator is robust to contamination, which makes it
suitable for the adversarial-drift scenario where persistent anomalies would
otherwise corrupt the reference buffer. Both are kept to allow the ablation
study reported in the paper.
"""

from __future__ import annotations

from typing import Protocol, Sequence, runtime_checkable

import numpy as np


# Scale factor that makes MAD asymptotically equivalent to the standard
# deviation under the Gaussian assumption. Derived from MAD ~= 0.6745 * sigma
# for a normal distribution, so multiplying MAD by 1/0.6745 ~= 1.4826 gives
# a scale estimator comparable to sigma. Using k=4.45 on MAD is equivalent
# to k=3 on sigma for Gaussian data.
_MAD_GAUSSIAN_SCALE_K = 3.0 / 0.6745  # ~ 4.4478


@runtime_checkable
class EstimatorProtocol(Protocol):
    """Interface implemented by all L1 estimators.

    An estimator is fit on the samples currently stored in the reference
    buffer and returns the lower/upper bounds of the normality region.
    """

    def fit(self, samples: Sequence[float]) -> None:
        """Fit internal state on an iterable of numeric samples.

        Must be callable repeatedly; each call replaces the prior fit.
        """
        ...

    def bounds(self) -> tuple[float, float]:
        """Return the (lower, upper) bounds of the normality region.

        Raises:
            RuntimeError: if called before a successful fit.
        """
        ...

    def is_fitted(self) -> bool:
        """True if a successful fit has been performed."""
        ...


class MeanStdEstimator:
    """Mean and standard deviation based estimator.

    Threshold is [mu - k*sigma, mu + k*sigma]. This corresponds to the
    formulation given in the ICRA workshop paper.

    Attributes:
        k: Multiplier applied to sigma. Default 3.0.
    """

    __slots__ = ("k", "_mu", "_sigma", "_fitted")

    def __init__(self, k: float = 3.0) -> None:
        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")
        self.k = float(k)
        self._mu: float = 0.0
        self._sigma: float = 0.0
        self._fitted: bool = False

    def fit(self, samples: Sequence[float]) -> None:
        arr = np.asarray(samples, dtype=np.float64)
        if arr.size < 2:
            # Not enough samples to estimate sigma meaningfully.
            self._fitted = False
            return
        # Use population std (ddof=0). The reference buffer is treated as
        # the full available history, not a sample drawn from a larger
        # population, so ddof=1 would be inappropriate here.
        self._mu = float(arr.mean())
        self._sigma = float(arr.std(ddof=0))
        self._fitted = True

    def bounds(self) -> tuple[float, float]:
        if not self._fitted:
            raise RuntimeError("MeanStdEstimator is not fitted")
        half_width = self.k * self._sigma
        return (self._mu - half_width, self._mu + half_width)

    def is_fitted(self) -> bool:
        return self._fitted

    @property
    def mu(self) -> float:
        """The fitted mean. Only valid after a successful fit."""
        return self._mu

    @property
    def sigma(self) -> float:
        """The fitted standard deviation. Only valid after a successful fit."""
        return self._sigma


class MedianMadEstimator:
    """Median and Median Absolute Deviation based estimator.

    Threshold is [median - k*MAD, median + k*MAD]. Robust to outliers:
    a small fraction of extreme samples does not significantly displace
    the median nor inflate the MAD.

    Attributes:
        k: Multiplier applied to MAD. Default 4.45, which corresponds to the
            asymptotic equivalence with mu +/- 3*sigma under the Gaussian
            assumption.
    """

    __slots__ = ("k", "_median", "_mad", "_fitted")

    def __init__(self, k: float = _MAD_GAUSSIAN_SCALE_K) -> None:
        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")
        self.k = float(k)
        self._median: float = 0.0
        self._mad: float = 0.0
        self._fitted: bool = False

    def fit(self, samples: Sequence[float]) -> None:
        arr = np.asarray(samples, dtype=np.float64)
        if arr.size < 2:
            self._fitted = False
            return
        self._median = float(np.median(arr))
        # MAD = median(|x - median(x)|). Not scaled here; the asymptotic
        # Gaussian equivalence is baked into the default k value instead.
        self._mad = float(np.median(np.abs(arr - self._median)))
        self._fitted = True

    def bounds(self) -> tuple[float, float]:
        if not self._fitted:
            raise RuntimeError("MedianMadEstimator is not fitted")
        half_width = self.k * self._mad
        return (self._median - half_width, self._median + half_width)

    def is_fitted(self) -> bool:
        return self._fitted

    @property
    def median(self) -> float:
        """The fitted median. Only valid after a successful fit."""
        return self._median

    @property
    def mad(self) -> float:
        """The fitted MAD. Only valid after a successful fit."""
        return self._mad


def build_estimator(kind: str, k: float | None = None) -> EstimatorProtocol:
    """Factory for estimators, driven by a string identifier.

    Args:
        kind: Either ``"mean_std"`` or ``"median_mad"``.
        k: Multiplier. If None, the default for the chosen estimator is used
            (3.0 for mean_std, ~4.45 for median_mad).

    Returns:
        An estimator instance implementing EstimatorProtocol.
    """
    kind_normalized = kind.strip().lower().replace("-", "_")
    if kind_normalized == "mean_std":
        return MeanStdEstimator(k=k if k is not None else 3.0)
    if kind_normalized == "median_mad":
        return MedianMadEstimator(
            k=k if k is not None else _MAD_GAUSSIAN_SCALE_K
        )
    raise ValueError(
        f"Unknown estimator kind: {kind!r}. "
        f"Expected 'mean_std' or 'median_mad'."
    )
