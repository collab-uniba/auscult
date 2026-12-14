"""Core L1 anomaly detection logic.

This module ties the estimators and the reference buffer together into the
detection pipeline described in ``docs/analysis/step/design_decisions.md``.

For every incoming sample (one value of one metric for one node in one
window), the detector:

1. Applies the configured pre-threshold transform (for example ``log`` for
   latency metrics with log-normal distribution).
2. Checks whether the system is still in the cold-start warm-up phase.
   During warm-up, samples are silently accumulated into the reference
   buffer and no flagging is performed.
3. After warm-up, checks whether the series has enough history to produce
   a reliable threshold (at least ``n_min_samples`` samples, or at least
   ``t_max_seconds`` of elapsed wall-clock history).
4. Fits the configured estimator on the current reference buffer and
   derives the lower/upper bounds of the normality region.
5. Compares the transformed sample against the bounds and produces a
   ``DetectionResult`` describing whether the sample was flagged and why.
6. Conditionally admits the sample to the reference buffer. Samples that
   were flagged are excluded by default, to avoid poisoning the reference
   statistics when an anomaly persists across multiple windows
   ("drift attack").

The detector also maintains per-window gating information. After all
samples of a window have been processed, the caller invokes
``close_window`` which freezes the gating row for each series in that
window. L2 and L3 consume only the gating rows with ``is_clean=True``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum

from .buffer import ReferenceBuffer
from .estimators import EstimatorProtocol, build_estimator


class Transform(str, Enum):
    """Pre-threshold transforms applied to raw samples."""
    NONE = "none"
    LOG = "log"


class Phase(str, Enum):
    """High-level operating phase of the detector.

    The phase is derived from the detector's current state, not stored
    explicitly. Callers can read it via :meth:`L1Detector.phase`.

    * ``WARMUP``: the detector is still in the global warm-up phase
      (``windows_closed < k_warmup_windows``). No alerts are produced.
    * ``ACCUMULATING``: warm-up is over, but at least one series has not
      yet reached ``n_min_samples`` or ``t_max_seconds``. Those series
      stay silent while the others can already flag.
    * ``DETECTION``: warm-up is over and every series seen so far has
      reached readiness. Fully operational.
    """
    WARMUP = "warmup"
    ACCUMULATING = "accumulating"
    DETECTION = "detection"


@dataclass(slots=True)
class ReadinessStats:
    """Snapshot of per-series readiness.

    Attributes:
        total_series: Number of distinct series seen so far.
        active: Series whose buffer has enough history to be flagged
            against (``size >= n_min_samples`` or
            ``span_seconds >= t_max_seconds``).
        accumulating: Series whose buffer does not yet meet either
            readiness criterion.
        total_samples: Total number of samples across all series.
    """
    total_series: int
    active: int
    accumulating: int
    total_samples: int


class Reason(str, Enum):
    """Why the detector produced a given result.

    The enum is exposed so downstream consumers can filter or group by
    reason without relying on free-form strings.
    """
    OK = "ok"
    WARMUP = "warmup"
    INSUFFICIENT_HISTORY = "insufficient_history"
    INVALID_FOR_TRANSFORM = "invalid_for_transform"
    UNKNOWN_METRIC = "unknown_metric"
    ABOVE_BOUND = "above_bound"
    BELOW_BOUND = "below_bound"


@dataclass(slots=True)
class MetricConfig:
    """Per-metric configuration with dual-threshold semantics.

    L1 maintains two separate thresholds per metric:

    * **Gating threshold** (``k_gating``): the conservative threshold used
      to decide whether a sample is "clean". Samples that violate this
      threshold are NOT admitted to the reference buffer (when
      ``exclude_flagged_from_buffer`` is True) and the (series, window)
      is marked ``is_clean=False`` in the gating output. This is the
      threshold that downstream L2 and L3 consume to select their
      training data, so it should be tight enough to keep the baseline
      pure.

    * **Alert threshold** (``k_alert``): the permissive threshold used to
      decide whether to emit an alert. Only samples that violate this
      (usually wider) threshold end up in the alerts CSV. This is what
      a human operator reads, so it should only fire on clearly anomalous
      samples and stay quiet on benign drift.

    By construction any sample that crosses the alert threshold also
    crosses the gating threshold (because ``k_alert >= k_gating``), so
    an alert is always accompanied by a non-clean gating entry. The
    reverse is not true: a sample can be non-clean (excluded from L2/L3
    training) without being alerted to the operator.

    Attributes:
        name: Metric name, matches the collector CSV column.
        estimator_kind: Estimator identifier (``"mean_std"`` or
            ``"median_mad"``).
        k_gating: Multiplier for the conservative threshold.
        k_alert: Multiplier for the permissive alert threshold. Must be
            >= k_gating. If None, defaults to ``k_gating`` (single-
            threshold behaviour, backward compatible).
        transform: Pre-threshold transform applied to raw samples.
        absolute_floor: Optional minimum half-width of the threshold,
            in transformed space. When only this field is provided, it
            is applied to BOTH gating and alert thresholds (legacy
            behaviour). See the design notes on "MAD collapse"
            and "tight baseline shift".
        absolute_floor_gating: Optional minimum half-width for the
            gating threshold only. Takes precedence over
            ``absolute_floor`` for the gating path. Use this when you
            want gating to stay tight (aggressive exclusion for L2/L3)
            while letting the alert band be much wider to suppress
            false-positive alarms on iper-stable metrics (MAD=0).
        absolute_floor_alert: Optional minimum half-width for the alert
            threshold only. Takes precedence over ``absolute_floor``
            for the alert path. Must be >= absolute_floor_gating (or
            absolute_floor, when the former is unset) so that alert
            strictly implies gating: otherwise the alerts.csv could
            contain entries that are not dirty in gating.csv.
    """
    name: str
    estimator_kind: str  # "mean_std" or "median_mad"
    k_gating: float
    k_alert: float | None = None
    transform: Transform = Transform.NONE
    absolute_floor: float | None = None
    absolute_floor_gating: float | None = None
    absolute_floor_alert: float | None = None

    def __post_init__(self) -> None:
        # Default k_alert to k_gating (single-threshold semantics) if not
        # explicitly set.
        if self.k_alert is None:
            self.k_alert = self.k_gating
        if self.k_alert < self.k_gating:
            raise ValueError(
                f"Metric {self.name!r}: k_alert ({self.k_alert}) must be "
                f">= k_gating ({self.k_gating}). An alert threshold wider "
                f"than the gating threshold would let samples be alerted "
                f"without being excluded from the training set, which "
                f"breaks the gating semantics."
            )
        # Resolve the effective per-path floors. The specialised keys
        # win over the legacy shared key; when both specialised keys
        # are set, the alert floor must not be stricter than the gating
        # one, otherwise the alert-implies-gating invariant breaks.
        floor_g = self.effective_floor_gating
        floor_a = self.effective_floor_alert
        if floor_g is not None and floor_a is not None and floor_a < floor_g:
            raise ValueError(
                f"Metric {self.name!r}: absolute_floor_alert ({floor_a}) "
                f"must be >= absolute_floor_gating ({floor_g}). An alert "
                f"band narrower than the gating band would let a sample "
                f"be alerted without being marked dirty in gating.csv, "
                f"which breaks the alert-implies-gating invariant."
            )

    @property
    def effective_floor_gating(self) -> float | None:
        """Floor actually applied to the gating threshold.

        Prefers the specialised ``absolute_floor_gating`` over the
        shared ``absolute_floor``. Returns None when neither is set
        (no floor is applied).
        """
        if self.absolute_floor_gating is not None:
            return self.absolute_floor_gating
        return self.absolute_floor

    @property
    def effective_floor_alert(self) -> float | None:
        """Floor actually applied to the alert threshold.

        Prefers the specialised ``absolute_floor_alert`` over the
        shared ``absolute_floor``. Returns None when neither is set.
        """
        if self.absolute_floor_alert is not None:
            return self.absolute_floor_alert
        return self.absolute_floor

    def build_gating_estimator(self) -> EstimatorProtocol:
        return build_estimator(self.estimator_kind, k=self.k_gating)

    def build_alert_estimator(self) -> EstimatorProtocol:
        return build_estimator(self.estimator_kind, k=self.k_alert)


@dataclass(slots=True)
class DetectionResult:
    """Outcome of processing a single sample.

    Attributes:
        series_key: Identifier of the time series the sample belongs to.
        metric: Name of the metric (redundant with series_key's suffix, kept
            for convenience when writing output rows).
        node_name: Name of the node (redundant with series_key's prefix,
            kept for the same reason).
        window_id: Window index the sample was observed in.
        value: Original value, before any transform.
        is_flagged: True if the sample fell outside the threshold bounds.
        lower_bound: Lower bound of the normality region, in original units.
            None if no threshold was applied (warm-up, insufficient history,
            invalid transform, unknown metric).
        upper_bound: Upper bound of the normality region, in original units.
        reason: Enum describing why this outcome was produced.
    """
    series_key: str
    metric: str
    node_name: str
    window_id: int
    value: float
    is_flagged: bool
    lower_bound: float | None
    upper_bound: float | None
    reason: Reason


@dataclass(slots=True)
class GatingEntry:
    """Per-series per-window gating information for L2/L3 consumption.

    Attributes:
        series_key: Identifier of the time series.
        metric: Metric name.
        node_name: Node name.
        window_id: Window index.
        value: Observed value (original units).
        is_clean: True if the series had strictly fewer than
            ``max_violations_per_series + 1`` flagged samples in this
            window (i.e. at most ``max_violations_per_series`` violations).
            With the default ``max_violations_per_series=0``, a single
            violation marks the series as not clean for that window.
        violations_count: Number of flagged samples for this series in this
            window. With aggregated collector input this is always 0 or 1,
            but the field is kept for forward compatibility with raw-event
            input where multiple samples per series per window are possible.
    """
    series_key: str
    metric: str
    node_name: str
    window_id: int
    value: float
    is_clean: bool
    violations_count: int


@dataclass(slots=True)
class _WindowState:
    """Accumulator for per-window state during live processing."""
    window_id: int
    window_start_ns: int
    per_series_violations: dict[str, int] = field(default_factory=dict)
    per_series_last_value: dict[str, float] = field(default_factory=dict)
    per_series_metadata: dict[str, tuple[str, str]] = field(default_factory=dict)
    # metadata entry: (metric, node_name)


class L1Detector:
    """The main L1 anomaly detector.

    The detector consumes samples one by one via ``process_sample`` and
    emits a ``DetectionResult`` for each. When all samples of a window
    have been submitted, ``close_window`` is called to produce the gating
    entries for L2/L3 and to advance the warm-up counter.

    Thread safety: not thread-safe. The intended usage is a single thread
    pulling rows from the rolling CSV and driving the detector.
    """

    def __init__(
        self,
        *,
        metric_configs: dict[str, MetricConfig],
        k_warmup_windows: int = 10,
        n_min_samples: int = 200,
        t_max_seconds: float = 600.0,
        ring_buffer_capacity: int = 2000,
        exclude_flagged_from_buffer: bool = True,
        max_violations_per_series: int = 0,
        grace_period_windows: int = 0,
    ) -> None:
        if k_warmup_windows < 0:
            raise ValueError("k_warmup_windows must be non-negative")
        if n_min_samples < 2:
            raise ValueError("n_min_samples must be >= 2")
        if t_max_seconds <= 0:
            raise ValueError("t_max_seconds must be positive")
        if ring_buffer_capacity <= 0:
            raise ValueError("ring_buffer_capacity must be positive")
        if max_violations_per_series < 0:
            raise ValueError("max_violations_per_series must be non-negative")
        if grace_period_windows < 0:
            raise ValueError("grace_period_windows must be non-negative")

        self.metric_configs = metric_configs
        self.k_warmup_windows = int(k_warmup_windows)
        self.n_min_samples = int(n_min_samples)
        self.t_max_seconds = float(t_max_seconds)
        self.exclude_flagged = bool(exclude_flagged_from_buffer)
        self.max_violations_per_series = int(max_violations_per_series)
        self.grace_period_windows = int(grace_period_windows)

        self.buffer = ReferenceBuffer(capacity=ring_buffer_capacity)

        self._windows_closed: int = 0
        self._current_window: _WindowState | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def in_warmup(self) -> bool:
        """True if the detector is still in the cold-start warm-up phase."""
        return self._windows_closed < self.k_warmup_windows

    @property
    def in_grace_period(self) -> bool:
        """True if the detector is in the grace period after warm-up.

        During the grace period, flagged samples are still admitted to
        the reference buffer so that L1 can adapt to the current
        operating regime before locking into strict detection. The
        effective flag-exclusion behaviour is controlled by
        :py:meth:`effective_exclude_flagged`.
        """
        if self.grace_period_windows == 0:
            return False
        if self.in_warmup:
            return False
        live_windows = self._windows_closed - self.k_warmup_windows
        return live_windows < self.grace_period_windows

    @property
    def effective_exclude_flagged(self) -> bool:
        """Whether flagged samples are currently excluded from the buffer.

        Returns ``False`` during the grace period (even if the configured
        ``exclude_flagged_from_buffer`` is ``True``), so the buffer can
        absorb the new regime. After the grace window closes, returns
        the configured value.
        """
        if self.in_grace_period:
            return False
        return self.exclude_flagged

    @property
    def windows_closed(self) -> int:
        return self._windows_closed

    def phase(self) -> Phase:
        """Return the current operating phase (derived, not stored)."""
        if self.in_warmup:
            return Phase.WARMUP
        stats = self.readiness_stats()
        if stats.total_series == 0 or stats.accumulating > 0:
            return Phase.ACCUMULATING
        return Phase.DETECTION

    def readiness_stats(self) -> ReadinessStats:
        """Count how many series have enough history to be flagged against."""
        total = 0
        active = 0
        accumulating = 0
        total_samples = 0
        for key in self.buffer.series_keys():
            size = self.buffer.size(key)
            span = self.buffer.span_seconds(key)
            total += 1
            total_samples += size
            if size >= self.n_min_samples or span >= self.t_max_seconds:
                active += 1
            else:
                accumulating += 1
        return ReadinessStats(
            total_series=total,
            active=active,
            accumulating=accumulating,
            total_samples=total_samples,
        )

    def ingest_baseline_sample(
        self,
        *,
        node_name: str,
        metric: str,
        value: float,
        window_start_ns: int,
    ) -> bool:
        """Add a sample directly to the reference buffer, bypassing detection.

        Used during the baseline ingestion phase (Mode A): a trusted
        baseline session is replayed through the detector to pre-populate
        the reference buffer before going live. The detector does not flag
        during this phase, does not advance the warm-up counter, and
        ignores the ``exclude_flagged_from_buffer`` policy (baseline is
        assumed to be anomaly-free by construction).

        Returns True if the sample was admitted, False if it was skipped
        (unknown metric or invalid transform).
        """
        cfg = self.metric_configs.get(metric)
        if cfg is None:
            return False
        transformed, ok = self._apply_transform(value, cfg.transform)
        if not ok:
            return False
        series_key = self.make_series_key(node_name, metric)
        self.buffer.add(series_key, transformed, window_start_ns)
        return True

    def complete_baseline(self) -> None:
        """Mark the baseline ingestion phase as complete.

        After this call, the warm-up counter is forced to at least
        ``k_warmup_windows`` so that subsequent live samples enter
        detection immediately. If the baseline did not provide enough
        history for some individual series, those series will still go
        through their per-series accumulation phase on live data.
        """
        self._windows_closed = max(self._windows_closed, self.k_warmup_windows)

    def process_sample(
        self,
        *,
        node_name: str,
        metric: str,
        value: float,
        window_id: int,
        window_start_ns: int,
    ) -> DetectionResult:
        """Run the full detection pipeline on a single sample.

        Args:
            node_name: ROS 2 node name (e.g. ``"/amcl"``).
            metric: Metric name (e.g. ``"cb_mean_us"``).
            value: Raw metric value in original units.
            window_id: Collector-assigned window index.
            window_start_ns: Wall-clock timestamp of the window start, in
                nanoseconds since the Unix epoch. Used both for buffer aging
                and as the timestamp associated with this sample.

        Returns:
            A ``DetectionResult`` describing the outcome.
        """
        series_key = self.make_series_key(node_name, metric)
        self._ensure_window(window_id=window_id, window_start_ns=window_start_ns)
        assert self._current_window is not None  # for type checkers
        self._current_window.per_series_metadata[series_key] = (metric, node_name)
        self._current_window.per_series_last_value[series_key] = float(value)

        cfg = self.metric_configs.get(metric)
        if cfg is None:
            return DetectionResult(
                series_key=series_key,
                metric=metric,
                node_name=node_name,
                window_id=window_id,
                value=value,
                is_flagged=False,
                lower_bound=None,
                upper_bound=None,
                reason=Reason.UNKNOWN_METRIC,
            )

        transformed, transform_ok = self._apply_transform(value, cfg.transform)
        if not transform_ok:
            # For example, log of a non-positive value.
            return DetectionResult(
                series_key=series_key,
                metric=metric,
                node_name=node_name,
                window_id=window_id,
                value=value,
                is_flagged=False,
                lower_bound=None,
                upper_bound=None,
                reason=Reason.INVALID_FOR_TRANSFORM,
            )

        # Warm-up: silently collect, never flag.
        if self.in_warmup:
            self.buffer.add(series_key, transformed, window_start_ns)
            return DetectionResult(
                series_key=series_key,
                metric=metric,
                node_name=node_name,
                window_id=window_id,
                value=value,
                is_flagged=False,
                lower_bound=None,
                upper_bound=None,
                reason=Reason.WARMUP,
            )

        # Post-warm-up: check per-series readiness.
        current_size = self.buffer.size(series_key)
        current_span = self.buffer.span_seconds(series_key)
        ready = (
            current_size >= self.n_min_samples
            or current_span >= self.t_max_seconds
        )
        if not ready:
            # Keep accumulating until the series has enough history.
            self.buffer.add(series_key, transformed, window_start_ns)
            return DetectionResult(
                series_key=series_key,
                metric=metric,
                node_name=node_name,
                window_id=window_id,
                value=value,
                is_flagged=False,
                lower_bound=None,
                upper_bound=None,
                reason=Reason.INSUFFICIENT_HISTORY,
            )

        # Fit BOTH estimators on the current buffer contents.
        # They share the same underlying statistics (mean/std or median/MAD)
        # but apply different k multipliers: k_gating is the conservative
        # threshold used for buffer admission and gating; k_alert is the
        # permissive threshold used only to decide if we emit an alert.
        estimator_gating = cfg.build_gating_estimator()
        estimator_gating.fit(self.buffer.get_values(series_key))
        estimator_alert = cfg.build_alert_estimator()
        estimator_alert.fit(self.buffer.get_values(series_key))
        if not estimator_gating.is_fitted():
            # Should not happen after the readiness check, but be safe.
            self.buffer.add(series_key, transformed, window_start_ns)
            return DetectionResult(
                series_key=series_key,
                metric=metric,
                node_name=node_name,
                window_id=window_id,
                value=value,
                is_flagged=False,
                lower_bound=None,
                upper_bound=None,
                reason=Reason.INSUFFICIENT_HISTORY,
            )

        lower_g, upper_g = estimator_gating.bounds()
        lower_a, upper_a = estimator_alert.bounds()

        # Apply per-path floor, independently for gating and alert.
        # The floor widens a threshold to at least [center - floor,
        # center + floor] in transformed space. Without it, metrics with
        # very stable baselines (tiny sigma or MAD=0) flag any benign
        # drift on both paths and the distinction between flag and
        # alarm collapses. Use absolute_floor_gating smaller than
        # absolute_floor_alert to keep the gating tight (for L2/L3
        # selection) while leaving the alert band wide (only truly
        # large deviations raise alarms).
        floor_g = cfg.effective_floor_gating
        if floor_g is not None and floor_g > 0:
            center_g = (lower_g + upper_g) / 2.0
            if (upper_g - lower_g) / 2.0 < floor_g:
                lower_g, upper_g = center_g - floor_g, center_g + floor_g
        floor_a = cfg.effective_floor_alert
        if floor_a is not None and floor_a > 0:
            center_a = (lower_a + upper_a) / 2.0
            if (upper_a - lower_a) / 2.0 < floor_a:
                lower_a, upper_a = center_a - floor_a, center_a + floor_a

        # Compare in the transformed space where the estimator lives.
        # Two independent checks:
        #   * is_violation_gating: controls buffer admission and gating output
        #   * is_violation_alert: controls whether we emit an alert
        is_violation_gating = (transformed < lower_g) or (transformed > upper_g)
        is_violation_alert = (transformed < lower_a) or (transformed > upper_a)

        # By construction (k_alert >= k_gating and same floor), an alert
        # implies a gating violation. The reverse is not true.
        reason = Reason.OK
        if is_violation_alert:
            reason = (
                Reason.BELOW_BOUND if transformed < lower_a else Reason.ABOVE_BOUND
            )
        elif is_violation_gating:
            # Sample is non-clean for L2/L3 but not alert-worthy.
            reason = (
                Reason.BELOW_BOUND if transformed < lower_g else Reason.ABOVE_BOUND
            )

        # Translate alert bounds back to original units for reporting.
        # The alert bounds are what matters to the operator; gating bounds
        # are an internal concern of L2/L3 data selection.
        display_lower, display_upper = self._inverse_transform_bounds(
            lower_a, upper_a, cfg.transform
        )

        # Conditional admission to the reference buffer.
        # Use the GATING violation, not the alert violation, because we
        # want to keep the reference buffer pure from all non-clean samples
        # (not just the ones big enough to alert on).
        #
        # effective_exclude_flagged honours the grace period: during the
        # first grace_period_windows after warm-up, flagged samples are
        # admitted anyway so that the buffer adapts to the live regime.
        # After the grace period, strict exclusion kicks in.
        if not (is_violation_gating and self.effective_exclude_flagged):
            self.buffer.add(series_key, transformed, window_start_ns)

        # Update per-window violation counter.
        # Gating violations (not alerts) drive the is_clean flag for L2/L3.
        if is_violation_gating:
            self._current_window.per_series_violations[series_key] = (
                self._current_window.per_series_violations.get(series_key, 0) + 1
            )

        return DetectionResult(
            series_key=series_key,
            metric=metric,
            node_name=node_name,
            window_id=window_id,
            value=value,
            is_flagged=is_violation_alert,
            lower_bound=display_lower,
            upper_bound=display_upper,
            reason=reason,
        )

    def close_window(self) -> list[GatingEntry]:
        """Finalise the current window and return its gating entries.

        Must be called once after all samples of a window have been
        submitted via ``process_sample``. Advances the warm-up counter
        and emits one ``GatingEntry`` per (series, window) pair.

        Returns:
            Gating entries for the just-closed window. Empty list if no
            window was open.
        """
        window = self._current_window
        if window is None:
            return []

        entries: list[GatingEntry] = []
        for series_key, last_value in window.per_series_last_value.items():
            metric, node_name = window.per_series_metadata[series_key]
            violations = window.per_series_violations.get(series_key, 0)
            is_clean = violations <= self.max_violations_per_series
            entries.append(
                GatingEntry(
                    series_key=series_key,
                    metric=metric,
                    node_name=node_name,
                    window_id=window.window_id,
                    value=last_value,
                    is_clean=is_clean,
                    violations_count=violations,
                )
            )

        self._current_window = None
        self._windows_closed += 1
        return entries

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def make_series_key(node_name: str, metric: str) -> str:
        """Build the series key from a (node, metric) pair.

        Kept as a static method so producers of gating input (like L2/L3
        reading the output file) can rebuild the same key consistently.
        """
        return f"{node_name}::{metric}"

    @staticmethod
    def _apply_transform(
        value: float, transform: Transform
    ) -> tuple[float, bool]:
        """Apply the configured transform. Returns (transformed, ok)."""
        if transform is Transform.NONE:
            return float(value), True
        if transform is Transform.LOG:
            if value <= 0.0:
                return 0.0, False
            return math.log(value), True
        raise ValueError(f"Unsupported transform: {transform}")

    @staticmethod
    def _inverse_transform_bounds(
        lower: float, upper: float, transform: Transform
    ) -> tuple[float, float]:
        """Translate bounds from transformed space back to original units."""
        if transform is Transform.NONE:
            return lower, upper
        if transform is Transform.LOG:
            # Note: lower may have been negative in log-space, which maps
            # to a small positive value in original space.
            return math.exp(lower), math.exp(upper)
        raise ValueError(f"Unsupported transform: {transform}")

    def _ensure_window(self, *, window_id: int, window_start_ns: int) -> None:
        """Open a new window state if none is active, or validate the current one.

        If samples from a new window arrive while a previous window is still
        open, we automatically close the previous window. This is a safety net;
        the idiomatic flow is that the caller invokes ``close_window``
        explicitly after detecting a window_id change.
        """
        if self._current_window is None:
            self._current_window = _WindowState(
                window_id=window_id,
                window_start_ns=window_start_ns,
            )
            return
        if self._current_window.window_id != window_id:
            # Auto-close previous window; discard its gating entries since
            # the caller did not request them. In practice the orchestrator
            # should always call close_window before moving on, so this path
            # is only reached as a defensive fallback.
            self._current_window = _WindowState(
                window_id=window_id,
                window_start_ns=window_start_ns,
            )
