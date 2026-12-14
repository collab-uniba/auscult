"""Tests for the ``grace_period_windows`` hybrid detection policy.

The grace period is the hybrid between Strategy A (strict detection,
``exclude_flagged=True``) and Strategy B (drift following,
``exclude_flagged=False``). For the first ``grace_period_windows``
closed after warm-up, L1 admits every sample into the reference buffer
regardless of whether it was flagged. After that window closes, L1
reverts to the configured ``exclude_flagged_from_buffer`` policy.

These tests verify the state machine: in_warmup, in_grace_period,
strict detection.
"""

from __future__ import annotations

import pytest

from ros2_anomaly.detectors.step.config import load_config
from ros2_anomaly.detectors.step.detector import L1Detector, MetricConfig, Transform


def _detector(
    *,
    warmup: int = 2,
    grace: int = 3,
    exclude: bool = True,
    n_min: int = 2,
) -> L1Detector:
    cfg = MetricConfig(
        name="pub_count",
        estimator_kind="median_mad",
        k_gating=3.0,
        k_alert=5.0,
        transform=Transform.NONE,
        absolute_floor=0.5,
    )
    return L1Detector(
        metric_configs={"pub_count": cfg},
        k_warmup_windows=warmup,
        n_min_samples=n_min,
        t_max_seconds=1e9,
        ring_buffer_capacity=1000,
        exclude_flagged_from_buffer=exclude,
        grace_period_windows=grace,
    )


def _feed_window(det: L1Detector, *, value: float, window_id: int) -> None:
    det.process_sample(
        node_name="/n",
        metric="pub_count",
        value=value,
        window_id=window_id,
        window_start_ns=window_id * 1_000_000_000,
    )
    det.close_window()


# ═══════════════════════════════════════════════════════════
# State machine: warmup → grace → strict
# ═══════════════════════════════════════════════════════════

class TestGraceStateMachine:
    def test_in_warmup_during_first_k_windows(self):
        det = _detector(warmup=2, grace=3)
        assert det.in_warmup is True
        assert det.in_grace_period is False  # warmup masks grace
        _feed_window(det, value=100, window_id=0)
        assert det.in_warmup is True
        _feed_window(det, value=100, window_id=1)
        assert det.in_warmup is False

    def test_enters_grace_after_warmup(self):
        det = _detector(warmup=2, grace=3)
        _feed_window(det, value=100, window_id=0)
        _feed_window(det, value=100, window_id=1)
        # Warm-up just closed. Next calls are in grace.
        assert det.in_warmup is False
        assert det.in_grace_period is True

    def test_leaves_grace_after_grace_windows(self):
        det = _detector(warmup=2, grace=3)
        # Close 2 warm-up + 3 grace windows.
        for wid in range(5):
            _feed_window(det, value=100, window_id=wid)
        # After 5 closed windows (2 warmup + 3 grace), grace ends.
        assert det.in_warmup is False
        assert det.in_grace_period is False

    def test_zero_grace_disables_feature(self):
        det = _detector(warmup=2, grace=0)
        _feed_window(det, value=100, window_id=0)
        _feed_window(det, value=100, window_id=1)
        assert det.in_warmup is False
        # With grace_period_windows=0, the grace window is skipped.
        assert det.in_grace_period is False

    def test_effective_exclude_flagged_inverts_during_grace(self):
        det = _detector(warmup=1, grace=2, exclude=True)
        # During warm-up, effective_exclude has no practical effect
        # because the detector short-circuits before the admission
        # block (WARMUP path adds the sample unconditionally). We
        # check post-warmup behaviour directly.
        _feed_window(det, value=100, window_id=0)
        # Now in grace.
        assert det.in_grace_period is True
        assert det.effective_exclude_flagged is False
        # Close grace windows.
        _feed_window(det, value=100, window_id=1)
        _feed_window(det, value=100, window_id=2)
        assert det.in_grace_period is False
        assert det.effective_exclude_flagged is True


# ═══════════════════════════════════════════════════════════
# Buffer admission is affected by the grace state
# ═══════════════════════════════════════════════════════════

class TestGraceBufferAdmission:
    def test_flagged_sample_admitted_during_grace(self):
        """Behaviour equivalent to exclude_flagged=False, but only
        until grace expires. A severe outlier during grace goes into
        the buffer and shifts the median."""
        det = _detector(warmup=1, grace=5, exclude=True)
        # Prime a baseline: close warm-up then two normal samples so
        # the estimator can fit.
        for wid in range(4):
            _feed_window(det, value=100, window_id=wid)
        size_before = det.buffer.size("/n::pub_count")
        # Large outlier: flagged but grace admits it.
        _feed_window(det, value=1_000_000, window_id=4)
        size_after = det.buffer.size("/n::pub_count")
        # Buffer grew by one (sample admitted).
        assert size_after == size_before + 1

    def test_flagged_sample_excluded_after_grace(self):
        det = _detector(warmup=1, grace=2, exclude=True)
        # Warm-up + consume the grace period.
        for wid in range(3):
            _feed_window(det, value=100, window_id=wid)
        # Now past grace. Next flagged sample must NOT enter the buffer.
        assert det.in_grace_period is False
        size_before = det.buffer.size("/n::pub_count")
        _feed_window(det, value=1_000_000, window_id=3)
        size_after = det.buffer.size("/n::pub_count")
        assert size_after == size_before

    def test_grace_with_exclude_false_is_idempotent(self):
        """If the user already disabled exclusion, the grace period
        has nothing to override. Behaviour is unchanged."""
        det_grace = _detector(warmup=1, grace=5, exclude=False)
        det_no_grace = _detector(warmup=1, grace=0, exclude=False)
        # Same sample stream on both.
        for wid in range(10):
            _feed_window(det_grace, value=100 + wid, window_id=wid)
            _feed_window(det_no_grace, value=100 + wid, window_id=wid)
        size_grace = det_grace.buffer.size("/n::pub_count")
        size_no_grace = det_no_grace.buffer.size("/n::pub_count")
        assert size_grace == size_no_grace


# ═══════════════════════════════════════════════════════════
# Validation
# ═══════════════════════════════════════════════════════════

class TestGraceValidation:
    def test_negative_grace_rejected(self):
        with pytest.raises(ValueError, match="grace_period_windows"):
            _detector(warmup=1, grace=-1)

    def test_zero_grace_accepted(self):
        det = _detector(warmup=1, grace=0)
        assert det.grace_period_windows == 0


# ═══════════════════════════════════════════════════════════
# YAML loader
# ═══════════════════════════════════════════════════════════

class TestGraceYaml:
    def test_yaml_reads_grace_period(self, tmp_path):
        yaml_file = tmp_path / "cfg.yaml"
        yaml_file.write_text(
            """
detector:
  k_warmup_windows: 5
  n_min_samples: 20
  grace_period_windows: 150
"""
        )
        cfg = load_config(yaml_file)
        assert cfg.detector.grace_period_windows == 150

    def test_yaml_defaults_to_zero_when_missing(self, tmp_path):
        yaml_file = tmp_path / "cfg.yaml"
        yaml_file.write_text(
            """
detector:
  k_warmup_windows: 5
"""
        )
        cfg = load_config(yaml_file)
        assert cfg.detector.grace_period_windows == 0
