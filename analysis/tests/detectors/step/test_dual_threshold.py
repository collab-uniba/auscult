"""Tests for dual-threshold semantics.

Verifies that:

1. A sample that violates the gating threshold but NOT the alert
   threshold is marked non-clean (excluded from L2/L3 training) but
   does NOT produce an alert.
2. A sample that violates both thresholds produces an alert AND is
   non-clean.
3. The k_alert >= k_gating invariant is enforced at construction time.
4. Backward compatibility: old single-threshold config (``k: 3.0``)
   still works and sets both thresholds to the same value.
"""

from __future__ import annotations

import pytest

from ros2_anomaly.detectors.step.detector import L1Detector, MetricConfig, Transform


def _make_detector_dual(*, k_gating: float, k_alert: float) -> L1Detector:
    cfg = MetricConfig(
        name="cb_mean_us",
        estimator_kind="mean_std",
        k_gating=k_gating,
        k_alert=k_alert,
        transform=Transform.NONE,
    )
    return L1Detector(
        metric_configs={"cb_mean_us": cfg},
        k_warmup_windows=0,
        n_min_samples=5,
        t_max_seconds=1e6,
        ring_buffer_capacity=1000,
        exclude_flagged_from_buffer=True,
        max_violations_per_series=0,
    )


def _seed_stable(detector: L1Detector, n: int = 30) -> None:
    """Feed a tight Gaussian-ish series of samples around 1.0."""
    import random
    rng = random.Random(42)
    for _ in range(n):
        detector.process_sample(
            node_name="/n",
            metric="cb_mean_us",
            value=1.0 + rng.gauss(0.0, 0.01),
            window_id=0,
            window_start_ns=0,
        )
    detector.close_window()


class TestDualThreshold:
    def test_gating_violation_without_alert_is_non_clean_but_silent(self):
        """Sample between k_gating and k_alert: non-clean, no alert."""
        det = _make_detector_dual(k_gating=3.0, k_alert=10.0)
        _seed_stable(det)
        # Sample ~5 sigma out: violates gating (3σ), not alert (10σ).
        result = det.process_sample(
            node_name="/n",
            metric="cb_mean_us",
            value=1.05,
            window_id=1,
            window_start_ns=30_000_000_000,
        )
        # No alert...
        assert not result.is_flagged
        # ...but gating marks it non-clean.
        entries = det.close_window()
        entry = next(e for e in entries if e.series_key == "/n::cb_mean_us")
        assert not entry.is_clean
        assert entry.violations_count == 1

    def test_alert_threshold_violation_produces_alert_and_non_clean(self):
        det = _make_detector_dual(k_gating=3.0, k_alert=10.0)
        _seed_stable(det)
        # Blatant outlier: violates both.
        result = det.process_sample(
            node_name="/n",
            metric="cb_mean_us",
            value=100.0,
            window_id=1,
            window_start_ns=30_000_000_000,
        )
        assert result.is_flagged  # alert fires
        entries = det.close_window()
        entry = next(e for e in entries if e.series_key == "/n::cb_mean_us")
        assert not entry.is_clean

    def test_sample_inside_gating_is_admitted_to_buffer(self):
        det = _make_detector_dual(k_gating=3.0, k_alert=10.0)
        _seed_stable(det)
        size_before = det.buffer.size("/n::cb_mean_us")
        # Normal sample, inside both thresholds.
        det.process_sample(
            node_name="/n",
            metric="cb_mean_us",
            value=1.0,
            window_id=1,
            window_start_ns=30_000_000_000,
        )
        assert det.buffer.size("/n::cb_mean_us") == size_before + 1

    def test_gating_violation_prevents_buffer_admission(self):
        """Non-clean samples (even small ones) are excluded from the buffer."""
        det = _make_detector_dual(k_gating=3.0, k_alert=10.0)
        _seed_stable(det)
        size_before = det.buffer.size("/n::cb_mean_us")
        # Small gating violation, no alert.
        result = det.process_sample(
            node_name="/n",
            metric="cb_mean_us",
            value=1.05,
            window_id=1,
            window_start_ns=30_000_000_000,
        )
        assert not result.is_flagged
        # Buffer size did NOT increase: gating violation prevented admission.
        assert det.buffer.size("/n::cb_mean_us") == size_before

    def test_invariant_enforced_at_construction(self):
        with pytest.raises(ValueError, match="k_alert.*k_gating"):
            MetricConfig(
                name="m",
                estimator_kind="mean_std",
                k_gating=5.0,
                k_alert=3.0,  # violates k_alert >= k_gating
            )

    def test_k_alert_defaults_to_k_gating(self):
        cfg = MetricConfig(
            name="m",
            estimator_kind="mean_std",
            k_gating=3.0,
            # k_alert not specified
        )
        assert cfg.k_alert == 3.0


class TestBackwardCompatibility:
    def test_legacy_k_in_yaml_still_works(self, tmp_workdir):
        """Old configs using ``k:`` instead of ``k_gating:`` must still load."""
        from ros2_anomaly.detectors.step.config import load_config
        path = tmp_workdir / "config.yaml"
        path.write_text(
            """
metrics:
  cb_mean_us:
    estimator: mean_std
    k: 3.0
    transform: none
""",
            encoding="utf-8",
        )
        cfg = load_config(path)
        m = cfg.metrics["cb_mean_us"]
        # Legacy k sets both thresholds to the same value (single-threshold
        # semantics preserved).
        assert m.k_gating == 3.0
        assert m.k_alert == 3.0

    def test_new_dual_threshold_yaml(self, tmp_workdir):
        from ros2_anomaly.detectors.step.config import load_config
        path = tmp_workdir / "config.yaml"
        path.write_text(
            """
metrics:
  cb_mean_us:
    estimator: median_mad
    k_gating: 4.45
    k_alert: 10.0
    transform: log
    absolute_floor: 0.2
""",
            encoding="utf-8",
        )
        cfg = load_config(path)
        m = cfg.metrics["cb_mean_us"]
        assert m.k_gating == 4.45
        assert m.k_alert == 10.0
        assert m.absolute_floor == 0.2
