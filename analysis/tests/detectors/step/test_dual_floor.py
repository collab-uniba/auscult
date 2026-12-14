"""Tests for the per-path absolute floor (gating vs alert).

Covers the case where a metric has a near-constant baseline (MAD=0 or
sigma=0). Without per-path floors, the gating and alert thresholds
collapse to the same interval and every violation becomes an alarm.
The specialised ``absolute_floor_gating`` / ``absolute_floor_alert``
break this tie so that only the really large deviations raise an
alarm while smaller ones stay as gating flags (excluded from L2/L3 but
not alerted to the operator).
"""

from __future__ import annotations

import pytest

from ros2_anomaly.detectors.step.config import load_config
from ros2_anomaly.detectors.step.detector import L1Detector, MetricConfig, Reason


def _feed_constant_baseline(
    detector: L1Detector,
    *,
    metric: str,
    node: str,
    value: float,
    n: int = 20,
    window_start_ns: int = 1_000_000_000,
) -> None:
    """Pre-fill the buffer with n identical samples so MAD/sigma = 0."""
    for i in range(n):
        detector.process_sample(
            node_name=node,
            metric=metric,
            value=value,
            window_id=i,
            window_start_ns=window_start_ns + i * 1_000_000_000,
        )


def _make_detector(cfg: MetricConfig) -> L1Detector:
    return L1Detector(
        metric_configs={cfg.name: cfg},
        k_warmup_windows=0,
        n_min_samples=5,
        t_max_seconds=1e6,
        ring_buffer_capacity=1000,
        exclude_flagged_from_buffer=False,
    )


# ═══════════════════════════════════════════════════════════
# MetricConfig validation
# ═══════════════════════════════════════════════════════════

class TestMetricConfigValidation:
    def test_specialised_floors_accepted_when_alert_ge_gating(self):
        cfg = MetricConfig(
            name="pub_count",
            estimator_kind="median_mad",
            k_gating=3.0, k_alert=15.0,
            absolute_floor_gating=10.0,
            absolute_floor_alert=200.0,
        )
        assert cfg.effective_floor_gating == 10.0
        assert cfg.effective_floor_alert == 200.0

    def test_specialised_floors_rejected_when_alert_lt_gating(self):
        # alert band stricter than gating would let alerts fire on
        # samples that are clean in gating → broken invariant.
        with pytest.raises(ValueError, match="absolute_floor_alert"):
            MetricConfig(
                name="pub_count",
                estimator_kind="median_mad",
                k_gating=3.0, k_alert=15.0,
                absolute_floor_gating=200.0,
                absolute_floor_alert=10.0,
            )

    def test_legacy_absolute_floor_fills_both_paths(self):
        # Old-style config with a single absolute_floor: it must apply
        # to both gating and alert transparently.
        cfg = MetricConfig(
            name="pub_count",
            estimator_kind="median_mad",
            k_gating=3.0, k_alert=15.0,
            absolute_floor=50.0,
        )
        assert cfg.effective_floor_gating == 50.0
        assert cfg.effective_floor_alert == 50.0

    def test_specialised_key_overrides_legacy_per_path(self):
        cfg = MetricConfig(
            name="pub_count",
            estimator_kind="median_mad",
            k_gating=3.0, k_alert=15.0,
            absolute_floor=50.0,
            absolute_floor_alert=500.0,
        )
        # Gating falls back to the legacy shared floor.
        assert cfg.effective_floor_gating == 50.0
        # Alert uses the specialised value.
        assert cfg.effective_floor_alert == 500.0

    def test_no_floors_both_none(self):
        cfg = MetricConfig(
            name="pub_count",
            estimator_kind="median_mad",
            k_gating=3.0, k_alert=15.0,
        )
        assert cfg.effective_floor_gating is None
        assert cfg.effective_floor_alert is None


# ═══════════════════════════════════════════════════════════
# End-to-end dual-floor detection on a collapsed baseline
# ═══════════════════════════════════════════════════════════

class TestDualFloorEndToEnd:
    """Baseline is always 498. MAD = 0. We stress the three
    regimes: inside gating, between gating and alert, outside alert.
    """

    def setup_method(self):
        self.cfg = MetricConfig(
            name="pub_count",
            estimator_kind="median_mad",
            k_gating=3.0, k_alert=15.0,
            absolute_floor_gating=10.0,
            absolute_floor_alert=200.0,
        )
        self.det = _make_detector(self.cfg)
        _feed_constant_baseline(
            self.det, metric="pub_count", node="/head_controller", value=498,
        )

    def test_sample_inside_gating_is_clean(self):
        # 498 ± 10 = [488, 508]. Value 495 is inside → no flag, no alarm.
        res = self.det.process_sample(
            node_name="/head_controller",
            metric="pub_count",
            value=495,
            window_id=100,
            window_start_ns=100_000_000_000,
        )
        assert res.reason == Reason.OK
        assert res.is_flagged is False

    def test_sample_between_gating_and_alert_is_flag_only(self):
        # Outside gating [488, 508] but inside alert [298, 698].
        # Gating violation triggers dirty-for-L2/L3 but is_flagged
        # (alert) must remain False.
        res = self.det.process_sample(
            node_name="/head_controller",
            metric="pub_count",
            value=400,
            window_id=101,
            window_start_ns=101_000_000_000,
        )
        assert res.is_flagged is False  # NOT an alarm
        # reason is set to BELOW_BOUND because gating was violated.
        assert res.reason == Reason.BELOW_BOUND

    def test_sample_outside_alert_is_alarm(self):
        # Outside alert [298, 698] → true alarm.
        res = self.det.process_sample(
            node_name="/head_controller",
            metric="pub_count",
            value=50,
            window_id=102,
            window_start_ns=102_000_000_000,
        )
        assert res.is_flagged is True
        assert res.reason == Reason.BELOW_BOUND

    def test_alert_implies_gating_violation(self):
        """Critical invariant: anything that alarms must also be dirty
        in the gating output, otherwise alerts.csv could contain rows
        that gating.csv reports as clean."""
        # Any value outside the alert band is also outside the gating
        # band (gating is always tighter).
        for v in [0, 100, 250, 700, 1000]:
            res = self.det.process_sample(
                node_name="/head_controller",
                metric="pub_count",
                value=v,
                window_id=200 + v,
                window_start_ns=(200 + v) * 1_000_000_000,
            )
            if res.is_flagged:
                # Alert implies gating violation → reason must be a bound one.
                assert res.reason in (Reason.BELOW_BOUND, Reason.ABOVE_BOUND)

    def test_legacy_single_floor_still_works(self):
        """Old YAML ``absolute_floor: 50`` still applies to both
        paths. A sample at 490 is inside [448, 548] for both → clean.
        """
        cfg = MetricConfig(
            name="pub_count",
            estimator_kind="median_mad",
            k_gating=3.0, k_alert=15.0,
            absolute_floor=50.0,
        )
        det = _make_detector(cfg)
        _feed_constant_baseline(
            det, metric="pub_count", node="/x", value=498,
        )
        res = det.process_sample(
            node_name="/x",
            metric="pub_count",
            value=490,
            window_id=300,
            window_start_ns=300_000_000_000,
        )
        assert res.reason == Reason.OK


# ═══════════════════════════════════════════════════════════
# YAML loader exposes the new keys
# ═══════════════════════════════════════════════════════════

class TestYamlParsing:
    def test_yaml_reads_both_specialised_floors(self, tmp_path):
        yaml_file = tmp_path / "cfg.yaml"
        yaml_file.write_text(
            """
metrics:
  pub_count:
    estimator: median_mad
    k_gating: 3.0
    k_alert: 15.0
    transform: none
    absolute_floor_gating: 10
    absolute_floor_alert: 200
"""
        )
        cfg = load_config(yaml_file)
        mc = cfg.metrics["pub_count"]
        assert mc.absolute_floor_gating == 10.0
        assert mc.absolute_floor_alert == 200.0
        assert mc.absolute_floor is None
        assert mc.effective_floor_gating == 10.0
        assert mc.effective_floor_alert == 200.0

    def test_yaml_legacy_key_still_accepted(self, tmp_path):
        yaml_file = tmp_path / "cfg.yaml"
        yaml_file.write_text(
            """
metrics:
  pub_count:
    estimator: median_mad
    k_gating: 3.0
    k_alert: 15.0
    transform: none
    absolute_floor: 50
"""
        )
        cfg = load_config(yaml_file)
        mc = cfg.metrics["pub_count"]
        assert mc.absolute_floor == 50.0
        assert mc.effective_floor_gating == 50.0
        assert mc.effective_floor_alert == 50.0

    def test_yaml_mixed_legacy_and_specialised(self, tmp_path):
        """User gives ``absolute_floor`` (shared) and overrides only
        the alert side with ``absolute_floor_alert``. The gating path
        inherits the shared value; the alert path uses the override."""
        yaml_file = tmp_path / "cfg.yaml"
        yaml_file.write_text(
            """
metrics:
  pub_count:
    estimator: median_mad
    k_gating: 3.0
    k_alert: 15.0
    transform: none
    absolute_floor: 50
    absolute_floor_alert: 500
"""
        )
        cfg = load_config(yaml_file)
        mc = cfg.metrics["pub_count"]
        assert mc.effective_floor_gating == 50.0
        assert mc.effective_floor_alert == 500.0
