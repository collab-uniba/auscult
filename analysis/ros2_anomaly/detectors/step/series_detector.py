"""
L1StatGateDetector: per-series adapter for the L1 statistical gate.

This wraps the core math of L1 (median/MAD or mean/std + per-metric
transform + dual-floor + adaptive ring buffer + exclude-flagged-from-buffer)
into the uniform `SeriesDetector` protocol used by Z-score, SPOT and ADWIN.

The goal is architectural uniformity: the multi-method runner can iterate
over all four detectors with the SAME `fit/predict` API, instead of
treating L1 as a special case requiring its own L1Runner subprocess.

What this detector does NOT replicate from the full L1 stack:
  - Grace period (irrelevant for per-session baseline mode where grace=0)
  - Multi-window state (we receive samples one at a time, no window context)
  - Alert path (k_alert / alerts.csv): only the gating path is implemented
  - Categorical features (we only handle the gating decision)

For the gating behaviour, the math is IDENTICAL to L1Detector.process_sample
(see ros2_anomaly/detectors/step/detector.py). Both produce
`is_violation_gating ∈ {True, False}` per sample using the same formula.

This detector is the L1-side mirror of:
  - ros2_anomaly/detectors/step/baselines/zscore.py    (ZScoreDetector)
  - ros2_anomaly/detectors/step/baselines/spot.py      (SPOTDetector)
  - ros2_anomaly/detectors/step/baselines/adwin.py     (ADWINDetector)

Together the four implement the `SeriesDetector` protocol and can be
combined uniformly via voting in ros2_anomaly/detectors/step/baselines/ensemble.py.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Iterable, Literal


class L1StatGateDetector:
    """
    Per-series implementation of the L1 statistical gate.

    Configuration mirrors the per-metric `MetricConfig` of the full L1:
    estimator (median/MAD or mean/std), pre-threshold transform (log or
    identity), k_gating multiplier, absolute floor on the half-width.

    State is kept in a ring buffer of recent samples; new samples optionally
    update the buffer (controlled by `exclude_flagged_from_buffer`).

    Usage (matches the SeriesDetector protocol):

        det = L1StatGateDetector(
            estimator="median_mad",
            k_gating=1.5,
            transform="log",
            absolute_floor_gating=50,
        )
        det.fit(baseline_values)        # populates the buffer in transformed space
        for v in test_values:
            is_dirty = det.predict(v)
    """

    name = "median_mad_band"

    def __init__(
        self,
        estimator: Literal["median_mad", "mean_std"] = "median_mad",
        k_gating: float = 1.5,
        transform: Literal["identity", "log"] = "identity",
        absolute_floor_gating: float | None = None,
        n_min_samples: int = 20,
        ring_buffer_capacity: int = 500,
        exclude_flagged_from_buffer: bool = True,
        freeze_buffer: bool = False,
    ) -> None:
        if k_gating <= 0:
            raise ValueError(f"k_gating must be positive, got {k_gating}")
        if estimator not in ("median_mad", "mean_std"):
            raise ValueError("estimator must be median_mad or mean_std")
        if transform not in ("identity", "log"):
            raise ValueError("transform must be identity or log")
        self.estimator_kind = estimator
        self.k_gating = float(k_gating)
        self.transform = transform
        self.absolute_floor_gating = absolute_floor_gating
        self.n_min_samples = int(n_min_samples)
        self.ring_buffer_capacity = int(ring_buffer_capacity)
        self.exclude_flagged_from_buffer = bool(exclude_flagged_from_buffer)
        # With freeze_buffer the band is computed ONCE on the reference and
        # never moves again. It is needed to evaluate slow degradations, where
        # the normal behaviour, that is admitting unflagged samples into the
        # buffer, is fatal: a slow enough ramp stays inside the band at every
        # step, so every sample is clean, so it enters the buffer, so the band
        # rises together with the ramp and the fault normalizes itself.
        #
        # It is the drift attack that exclude_flagged_from_buffer was meant to
        # prevent, carried out in the only way that defence cannot see: the
        # defence discards FLAGGED samples, and on a creep none is flagged.
        #
        # Measured on the creep of block 9, node /creep_probe rising by 44.5
        # CPU points: with the moving buffer the top of the band goes from 68.7
        # to 153.4 and the value exceeds it in 1 window out of 181; with the
        # frozen buffer the top stays at 74.8 and is exceeded in 49 out of 181,
        # the first at 29% of the ramp. Without this, the moment at which L1
        # notices the ramp does not exist, and with it the term of comparison
        # against which the lead time of L3 is measured does not exist either.
        #
        # Default False: in operation the band MUST follow the legitimate drift
        # of the load, and that is the right behaviour.
        self.freeze_buffer = bool(freeze_buffer)
        # State (in TRANSFORMED space): the buffer holds transformed values.
        self._buffer: deque[float] = deque(maxlen=self.ring_buffer_capacity)

    # ──────────────────────────────────────────────────────────────────
    # transform
    # ──────────────────────────────────────────────────────────────────

    def _apply_transform(self, value: float) -> tuple[float, bool]:
        """Apply pre-threshold transform. Returns (transformed_value, ok)."""
        if self.transform == "identity":
            return float(value), True
        # log: skip non-positive (matches L1 behaviour)
        if value <= 0.0:
            return 0.0, False
        return math.log(float(value)), True

    # ──────────────────────────────────────────────────────────────────
    # fit (consume baseline)
    # ──────────────────────────────────────────────────────────────────

    def fit(self, baseline_values: Iterable[float]) -> None:
        """
        Populate the reference buffer from the baseline phase.

        Samples are added in transformed space. No detection runs during fit
        (mirrors L1's `ingest_baseline_sample` semantics: silent accumulation
        during warm-up).
        """
        for v in baseline_values:
            if v is None:
                continue
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if math.isnan(fv):
                continue
            transformed, ok = self._apply_transform(fv)
            if not ok:
                continue
            self._buffer.append(transformed)

    # ──────────────────────────────────────────────────────────────────
    # estimator math
    # ──────────────────────────────────────────────────────────────────

    def _estimator_bounds(self) -> tuple[float, float] | None:
        """Compute (lower, upper) bounds in transformed space using the
        currently buffered samples. Returns None if not enough samples."""
        n = len(self._buffer)
        if n < 2:
            return None
        if self.estimator_kind == "median_mad":
            return self._median_mad_bounds()
        return self._mean_std_bounds()

    def _median_mad_bounds(self) -> tuple[float, float]:
        """median ± k * MAD (no Gaussian rescaling: k is interpreted directly,
        consistent with L1's MedianMadEstimator at module-level constant
        _MAD_GAUSSIAN_SCALE_K = 4.45)."""
        sv = sorted(self._buffer)
        n = len(sv)
        if n % 2 == 1:
            median = sv[n // 2]
        else:
            median = 0.5 * (sv[n // 2 - 1] + sv[n // 2])
        devs = sorted(abs(v - median) for v in self._buffer)
        if n % 2 == 1:
            mad = devs[n // 2]
        else:
            mad = 0.5 * (devs[n // 2 - 1] + devs[n // 2])
        half_width = self.k_gating * mad
        return median - half_width, median + half_width

    def _mean_std_bounds(self) -> tuple[float, float]:
        n = len(self._buffer)
        mu = sum(self._buffer) / n
        if n < 2:
            sigma = 0.0
        else:
            var = sum((v - mu) ** 2 for v in self._buffer) / (n - 1)
            sigma = math.sqrt(var)
        half_width = self.k_gating * sigma
        return mu - half_width, mu + half_width

    def _apply_floor(self, lower: float, upper: float) -> tuple[float, float]:
        """Widen the band to at least [center - floor, center + floor] if
        the natural half-width is smaller than the configured floor."""
        if self.absolute_floor_gating is None or self.absolute_floor_gating <= 0:
            return lower, upper
        center = 0.5 * (lower + upper)
        half = 0.5 * (upper - lower)
        if half < self.absolute_floor_gating:
            return (
                center - self.absolute_floor_gating,
                center + self.absolute_floor_gating,
            )
        return lower, upper

    # ──────────────────────────────────────────────────────────────────
    # predict
    # ──────────────────────────────────────────────────────────────────

    def predict(self, value: float) -> bool:
        """
        Return True if `value` is gating-dirty (i.e., outside the band).

        Mirrors L1Detector.process_sample, gating path only:
          1. apply transform
          2. if buffer not yet ready (< n_min_samples), accumulate and return False
          3. fit estimator on current buffer, derive bounds, apply floor
          4. is_violation = transformed < lower OR transformed > upper
          5. if violation and exclude_flagged → DON'T add to buffer
             else → add to buffer (FIFO eviction)
          6. return violation flag
        """
        if value is None:
            return False
        try:
            fv = float(value)
        except (TypeError, ValueError):
            return False
        if math.isnan(fv):
            return False
        transformed, ok = self._apply_transform(fv)
        if not ok:
            # Invalid for transform (e.g. log of zero). Match L1: NOT flagged.
            return False
        # The readiness rule asks for n_min_samples samples, and it is meant
        # for the stream: it waits for more to arrive. With the frozen buffer
        # none will ever arrive, so the condition would stay false forever and
        # the detector would be silent over the whole recording. It really
        # happened: with n_min_samples=150 and references of 22 to 90 windows,
        # frozen L1 flagged nothing in any run.
        #
        # With a still buffer the reference is what it is, and the only
        # sensible condition is that it is enough to estimate centre and
        # spread: _estimator_bounds takes care of it, returning None below two
        # samples.
        if not self.freeze_buffer and len(self._buffer) < self.n_min_samples:
            # ACCUMULATING phase: silent admission
            self._buffer.append(transformed)
            return False
        bounds = self._estimator_bounds()
        if bounds is None:
            if not self.freeze_buffer:
                self._buffer.append(transformed)
            return False
        lower, upper = bounds
        lower, upper = self._apply_floor(lower, upper)
        is_violation = (transformed < lower) or (transformed > upper)
        if not self.freeze_buffer and not (is_violation and self.exclude_flagged_from_buffer):
            self._buffer.append(transformed)
        return is_violation

    def reset(self) -> None:
        self._buffer.clear()
