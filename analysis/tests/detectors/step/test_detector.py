"""Tests for the L1 detector.

Cover the state machine transitions and the key behaviours described in
``docs/analysis/step/design_decisions.md``: warm-up, n_min gate, threshold firing,
conditional admission to the buffer, and gating output.
"""

from __future__ import annotations


import pytest

from ros2_anomaly.detectors.step.detector import L1Detector, MetricConfig, Reason, Transform


def _make_detector(
    *,
    k_warmup_windows: int = 3,
    n_min_samples: int = 5,
    t_max_seconds: float = 600.0,
    exclude_flagged: bool = True,
    max_violations: int = 0,
    metric_name: str = "cb_mean_us",
    estimator_kind: str = "mean_std",
    k: float = 3.0,
    transform: Transform = Transform.NONE,
) -> L1Detector:
    cfg = MetricConfig(
        name=metric_name,
        estimator_kind=estimator_kind,
        k_gating=k,
        transform=transform,
    )
    return L1Detector(
        metric_configs={metric_name: cfg},
        k_warmup_windows=k_warmup_windows,
        n_min_samples=n_min_samples,
        t_max_seconds=t_max_seconds,
        ring_buffer_capacity=1000,
        exclude_flagged_from_buffer=exclude_flagged,
        max_violations_per_series=max_violations,
    )


def _run_window(
    detector: L1Detector,
    *,
    window_id: int,
    window_start_ns: int,
    values: list[float],
    node_name: str = "/nav",
    metric: str = "cb_mean_us",
):
    """Feed a batch of samples for a single window, then close it.

    Returns (detection_results, gating_entries).
    """
    results = [
        detector.process_sample(
            node_name=node_name,
            metric=metric,
            value=v,
            window_id=window_id,
            window_start_ns=window_start_ns,
        )
        for v in values
    ]
    gating = detector.close_window()
    return results, gating


class TestWarmup:
    def test_warmup_windows_never_flag(self):
        det = _make_detector(k_warmup_windows=3)
        for wid in range(3):
            results, _ = _run_window(
                det,
                window_id=wid,
                window_start_ns=wid * 30_000_000_000,
                values=[2.0] * 5,
            )
            for r in results:
                assert not r.is_flagged
                assert r.reason == Reason.WARMUP

    def test_warmup_still_populates_buffer(self):
        det = _make_detector(k_warmup_windows=2)
        for wid in range(2):
            _run_window(
                det,
                window_id=wid,
                window_start_ns=wid * 30_000_000_000,
                values=[1.0, 2.0, 3.0, 4.0, 5.0],
            )
        # 10 samples across 2 warm-up windows should be in the buffer.
        assert det.buffer.size("/nav::cb_mean_us") == 10

    def test_in_warmup_flag_flips_off_after_enough_windows(self):
        det = _make_detector(k_warmup_windows=2)
        assert det.in_warmup
        for wid in range(2):
            _run_window(
                det,
                window_id=wid,
                window_start_ns=wid * 30_000_000_000,
                values=[1.0],
            )
        assert not det.in_warmup


class TestInsufficientHistory:
    def test_after_warmup_but_below_n_min_does_not_flag(self):
        det = _make_detector(k_warmup_windows=0, n_min_samples=50, t_max_seconds=1e6)
        results, _ = _run_window(
            det,
            window_id=0,
            window_start_ns=0,
            values=[1.0, 2.0, 3.0],
        )
        for r in results:
            assert not r.is_flagged
            assert r.reason == Reason.INSUFFICIENT_HISTORY

    def test_t_max_overrides_n_min(self):
        """If elapsed time exceeds t_max, detector fires even with few samples."""
        det = _make_detector(
            k_warmup_windows=0,
            n_min_samples=1000,
            t_max_seconds=100.0,
        )
        # Seed the buffer with a handful of samples spread over a long time.
        for i in range(5):
            det.process_sample(
                node_name="/nav",
                metric="cb_mean_us",
                value=2.0,
                window_id=i,
                window_start_ns=i * 30_000_000_000,
            )
            det.close_window()
        # Now push a blatant outlier on a later window; t_max of 100s is
        # well exceeded (120s span), so thresholds should be active even
        # though n_min=1000 was never reached.
        result = det.process_sample(
            node_name="/nav",
            metric="cb_mean_us",
            value=100.0,
            window_id=10,
            window_start_ns=200_000_000_000,
        )
        assert result.is_flagged
        assert result.reason == Reason.ABOVE_BOUND


class TestThresholdFiring:
    def test_flags_above_bound(self):
        det = _make_detector(
            k_warmup_windows=0, n_min_samples=5, t_max_seconds=1e6
        )
        # Seed with tight samples.
        for v in [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]:
            det.process_sample(
                node_name="/n",
                metric="cb_mean_us",
                value=v,
                window_id=0,
                window_start_ns=0,
            )
        det.close_window()

        # Next window, blatant outlier.
        result = det.process_sample(
            node_name="/n",
            metric="cb_mean_us",
            value=100.0,
            window_id=1,
            window_start_ns=30_000_000_000,
        )
        assert result.is_flagged
        assert result.reason == Reason.ABOVE_BOUND
        assert result.upper_bound is not None
        assert result.value == 100.0

    def test_does_not_flag_inside_bounds(self):
        det = _make_detector(
            k_warmup_windows=0, n_min_samples=5, t_max_seconds=1e6, k=3.0
        )
        # Seed with some variation.
        import random
        rng = random.Random(42)
        for _ in range(50):
            v = rng.gauss(10.0, 1.0)
            det.process_sample(
                node_name="/n",
                metric="cb_mean_us",
                value=v,
                window_id=0,
                window_start_ns=0,
            )
        det.close_window()

        # A value within 1 sigma should never flag.
        result = det.process_sample(
            node_name="/n",
            metric="cb_mean_us",
            value=10.5,
            window_id=1,
            window_start_ns=30_000_000_000,
        )
        assert not result.is_flagged
        assert result.reason == Reason.OK


class TestConditionalBufferAdmission:
    def test_flagged_sample_is_not_admitted_when_exclude_true(self):
        det = _make_detector(
            k_warmup_windows=0,
            n_min_samples=5,
            t_max_seconds=1e6,
            exclude_flagged=True,
        )
        # Seed tight.
        for _ in range(10):
            det.process_sample(
                node_name="/n",
                metric="cb_mean_us",
                value=1.0,
                window_id=0,
                window_start_ns=0,
            )
        det.close_window()
        series_size_before = det.buffer.size("/n::cb_mean_us")

        # Push an outlier which should be flagged.
        r = det.process_sample(
            node_name="/n",
            metric="cb_mean_us",
            value=100.0,
            window_id=1,
            window_start_ns=30_000_000_000,
        )
        assert r.is_flagged
        # Buffer size did not increase.
        assert det.buffer.size("/n::cb_mean_us") == series_size_before

    def test_flagged_sample_is_admitted_when_exclude_false(self):
        det = _make_detector(
            k_warmup_windows=0,
            n_min_samples=5,
            t_max_seconds=1e6,
            exclude_flagged=False,
        )
        for _ in range(10):
            det.process_sample(
                node_name="/n",
                metric="cb_mean_us",
                value=1.0,
                window_id=0,
                window_start_ns=0,
            )
        det.close_window()
        size_before = det.buffer.size("/n::cb_mean_us")

        det.process_sample(
            node_name="/n",
            metric="cb_mean_us",
            value=100.0,
            window_id=1,
            window_start_ns=30_000_000_000,
        )
        assert det.buffer.size("/n::cb_mean_us") == size_before + 1


class TestGating:
    def test_gating_entry_per_series_per_window(self):
        det = _make_detector(k_warmup_windows=0, n_min_samples=2)
        for v in [1.0, 2.0, 3.0]:
            det.process_sample(
                node_name="/a",
                metric="cb_mean_us",
                value=v,
                window_id=0,
                window_start_ns=0,
            )
            det.process_sample(
                node_name="/b",
                metric="cb_mean_us",
                value=v * 10,
                window_id=0,
                window_start_ns=0,
            )
        gating = det.close_window()
        keys = {g.series_key for g in gating}
        assert keys == {"/a::cb_mean_us", "/b::cb_mean_us"}
        # All clean (warm-up + insufficient history, no violations).
        assert all(g.is_clean for g in gating)

    def test_gating_marks_series_dirty_when_any_violation(self):
        det = _make_detector(
            k_warmup_windows=0, n_min_samples=5, t_max_seconds=1e6
        )
        # Seed tight.
        for _ in range(20):
            det.process_sample(
                node_name="/n",
                metric="cb_mean_us",
                value=1.0,
                window_id=0,
                window_start_ns=0,
            )
        det.close_window()

        # One outlier in the next window.
        det.process_sample(
            node_name="/n",
            metric="cb_mean_us",
            value=100.0,
            window_id=1,
            window_start_ns=30_000_000_000,
        )
        gating = det.close_window()
        assert len(gating) == 1
        assert gating[0].violations_count == 1
        assert not gating[0].is_clean

    def test_max_violations_tolerance(self):
        det = _make_detector(
            k_warmup_windows=0,
            n_min_samples=5,
            t_max_seconds=1e6,
            max_violations=1,  # tolerate up to 1 violation
            exclude_flagged=False,  # admit everything so we can inject two easily
        )
        # Seed.
        for _ in range(20):
            det.process_sample(
                node_name="/n", metric="cb_mean_us", value=1.0,
                window_id=0, window_start_ns=0,
            )
        det.close_window()
        # One violation in the next window; the series should still be clean
        # because max_violations is 1.
        det.process_sample(
            node_name="/n", metric="cb_mean_us", value=1000.0,
            window_id=1, window_start_ns=30_000_000_000,
        )
        gating = det.close_window()
        assert gating[0].violations_count == 1
        assert gating[0].is_clean


class TestTransform:
    def test_log_transform_rejects_non_positive(self):
        det = _make_detector(
            k_warmup_windows=0,
            n_min_samples=5,
            transform=Transform.LOG,
        )
        r = det.process_sample(
            node_name="/n", metric="cb_mean_us", value=0.0,
            window_id=0, window_start_ns=0,
        )
        assert r.reason == Reason.INVALID_FOR_TRANSFORM
        assert not r.is_flagged

    def test_log_transform_bounds_reported_in_original_units(self):
        det = _make_detector(
            k_warmup_windows=0,
            n_min_samples=5,
            t_max_seconds=1e6,
            transform=Transform.LOG,
        )
        # Seed with log-normal-like samples.
        for v in [10.0, 11.0, 9.0, 10.0, 10.0, 11.0, 9.0, 10.0, 12.0, 10.0]:
            det.process_sample(
                node_name="/n", metric="cb_mean_us", value=v,
                window_id=0, window_start_ns=0,
            )
        det.close_window()
        r = det.process_sample(
            node_name="/n", metric="cb_mean_us", value=10.5,
            window_id=1, window_start_ns=30_000_000_000,
        )
        # Bounds should be on the order of the original units, not in log-space.
        assert r.lower_bound is not None
        assert r.upper_bound is not None
        assert 1.0 < r.lower_bound < 100.0
        assert 1.0 < r.upper_bound < 100.0


class TestUnknownMetric:
    def test_unknown_metric_does_not_crash(self):
        det = _make_detector()
        r = det.process_sample(
            node_name="/n", metric="totally_new_metric", value=1.0,
            window_id=0, window_start_ns=0,
        )
        assert r.reason == Reason.UNKNOWN_METRIC
        assert not r.is_flagged


class TestDriftAttackScenario:
    """End-to-end check of the motivation for exclude_flagged_from_buffer.

    Walk through 10 windows: the first three seed the buffer, then a
    persistent anomaly arrives. With exclude_flagged=True the detector
    keeps flagging; without it, the threshold degrades over time.
    """

    def _run(self, exclude_flagged: bool) -> int:
        det = _make_detector(
            k_warmup_windows=2,
            n_min_samples=5,
            t_max_seconds=1e6,
            exclude_flagged=exclude_flagged,
            estimator_kind="mean_std",  # most vulnerable to drift
            k=3.0,
        )
        flags = 0
        # Windows 0, 1: warm-up with samples around 2.0.
        for wid in range(2):
            for _ in range(30):
                det.process_sample(
                    node_name="/nav",
                    metric="cb_mean_us",
                    value=2.0,
                    window_id=wid,
                    window_start_ns=wid * 30_000_000_000,
                )
            det.close_window()
        # Windows 2..9: persistent contention, every sample is 15.0.
        for wid in range(2, 10):
            for _ in range(30):
                r = det.process_sample(
                    node_name="/nav",
                    metric="cb_mean_us",
                    value=15.0,
                    window_id=wid,
                    window_start_ns=wid * 30_000_000_000,
                )
                if r.is_flagged:
                    flags += 1
            det.close_window()
        return flags

    def test_exclude_flagged_keeps_detector_alive(self):
        flags_exclude = self._run(exclude_flagged=True)
        flags_admit = self._run(exclude_flagged=False)
        # With exclusion, essentially every anomalous sample is flagged.
        # Without exclusion, the detector eventually stops flagging.
        assert flags_exclude > flags_admit
        # Sanity: with admission, detector loses sensitivity after a few windows.
        # Total samples across anomalous windows = 8 * 30 = 240.
        # With exclusion we expect near-240 flags.
        assert flags_exclude > 200
        assert flags_admit < 150


class TestInputValidation:
    def test_rejects_bad_warmup(self):
        with pytest.raises(ValueError):
            L1Detector(
                metric_configs={},
                k_warmup_windows=-1,
            )

    def test_rejects_bad_n_min(self):
        with pytest.raises(ValueError):
            L1Detector(metric_configs={}, n_min_samples=1)

    def test_rejects_bad_t_max(self):
        with pytest.raises(ValueError):
            L1Detector(metric_configs={}, t_max_seconds=0)
