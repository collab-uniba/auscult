"""Tests of the lead-time metric.

Most of them cover the cases where one of the two detectors does not fire: those are the ones that, handled badly, produce gains that do not exist.
"""

from __future__ import annotations

import numpy as np
import pytest

from ros2_anomaly.evaluation.lead_time import lead_time


class TestBasicLeadTime:
    def test_challenger_first_gives_positive_lead(self):
        #        0  1  2  3  4  5  6  7
        truth = [0, 0, 1, 1, 1, 1, 0, 0]
        chal = [0, 0, 1, 0, 0, 0, 0, 0]   # fires at window 2, right away
        ref = [0, 0, 0, 0, 1, 0, 0, 0]    # fires at window 4
        r = lead_time(truth, chal, ref, window_size_s=10.0)
        assert r.n_segments == 1
        assert r.n_both == 1
        assert r.per_segment_seconds == [20.0]
        assert r.mean_seconds == 20.0
        assert r.challenger_first_share == 1.0

    def test_reference_first_gives_negative_lead(self):
        truth = [0, 1, 1, 1, 1, 0]
        chal = [0, 0, 0, 0, 1, 0]
        ref = [0, 1, 0, 0, 0, 0]
        r = lead_time(truth, chal, ref, window_size_s=10.0)
        assert r.per_segment_seconds == [-30.0]
        assert r.challenger_first_share == 0.0

    def test_tie_gives_zero(self):
        truth = [0, 1, 1, 1, 0]
        chal = [0, 0, 1, 0, 0]
        ref = [0, 0, 1, 0, 0]
        r = lead_time(truth, chal, ref, window_size_s=10.0)
        assert r.per_segment_seconds == [0.0]
        # A tie does NOT count as a win: the share uses the strict >.
        assert r.challenger_first_share == 0.0

    def test_window_duration_scales_the_result(self):
        truth = [0, 1, 1, 1, 1, 0]
        chal = [0, 1, 0, 0, 0, 0]
        ref = [0, 0, 0, 0, 1, 0]
        assert lead_time(truth, chal, ref, 10.0).mean_seconds == 30.0
        assert lead_time(truth, chal, ref, 1.0).mean_seconds == 3.0


class TestMissedDetections:
    """The heart of the metric: a missed detection is not an infinite lead time."""

    def test_only_challenger_detects_gives_no_lead(self):
        truth = [0, 1, 1, 1, 0]
        chal = [0, 1, 0, 0, 0]
        ref = [0, 0, 0, 0, 0]   # the reference never fires
        r = lead_time(truth, chal, ref, window_size_s=10.0)
        assert r.per_segment_seconds == [None]
        assert r.n_challenger_only == 1
        assert r.n_both == 0
        # No statistic: the difference is undefined, and inventing it here
        # is how non-existent improvements are manufactured.
        assert r.mean_seconds is None
        assert r.challenger_first_share is None

    def test_only_reference_detects(self):
        truth = [0, 1, 1, 1, 0]
        chal = [0, 0, 0, 0, 0]
        ref = [0, 1, 0, 0, 0]
        r = lead_time(truth, chal, ref, window_size_s=10.0)
        assert r.n_reference_only == 1
        assert r.mean_seconds is None

    def test_neither_detects(self):
        truth = [0, 1, 1, 0]
        r = lead_time(truth, [0, 0, 0, 0], [0, 0, 0, 0], window_size_s=10.0)
        assert r.n_neither == 1
        assert r.n_both == 0

    def test_statistics_ignore_incomplete_segments(self):
        # Two segments: in the first both detect with a 20 s lead, in the
        # second only the challenger. The mean must stay 20, not inflate.
        truth = [0, 1, 1, 1, 0, 0, 1, 1, 1, 0]
        chal = [0, 1, 0, 0, 0, 0, 1, 0, 0, 0]
        ref = [0, 0, 0, 1, 0, 0, 0, 0, 0, 0]
        r = lead_time(truth, chal, ref, window_size_s=10.0)
        assert r.n_segments == 2
        assert r.n_both == 1
        assert r.n_challenger_only == 1
        assert r.mean_seconds == 20.0
        assert r.challenger_first_share == 1.0


class TestWindowsOutsideSegment:
    def test_alarm_before_fault_is_not_lead(self):
        # The challenger fires at window 0, before the fault starts: it is a
        # false positive. Inside the segment it never fires, so for this
        # metric it did not detect.
        truth = [0, 0, 1, 1, 0]
        chal = [1, 0, 0, 0, 0]
        ref = [0, 0, 1, 0, 0]
        r = lead_time(truth, chal, ref, window_size_s=10.0)
        assert r.n_reference_only == 1
        assert r.mean_seconds is None

    def test_segment_at_end_of_series(self):
        truth = [0, 0, 1, 1, 1]
        chal = [0, 0, 0, 1, 0]
        ref = [0, 0, 0, 0, 1]
        r = lead_time(truth, chal, ref, window_size_s=10.0)
        assert r.n_segments == 1
        assert r.per_segment_seconds == [10.0]


class TestEdgeCases:
    def test_no_anomaly_gives_empty_result(self):
        r = lead_time([0, 0, 0], [0, 1, 0], [0, 0, 1], window_size_s=10.0)
        assert r.n_segments == 0
        assert r.mean_seconds is None
        assert r.per_segment_seconds == []

    def test_different_lengths_are_an_error(self):
        with pytest.raises(ValueError, match="different lengths"):
            lead_time([0, 1], [0, 1, 0], [0, 1], window_size_s=10.0)

    def test_non_positive_window_duration_is_an_error(self):
        with pytest.raises(ValueError, match="window_size_s"):
            lead_time([0, 1], [0, 1], [0, 1], window_size_s=0.0)

    def test_non_binary_values_are_an_error(self):
        with pytest.raises(ValueError, match="0/1"):
            lead_time([0, 2], [0, 1], [0, 1], window_size_s=10.0)


class TestAntisymmetry:
    """Swapping the roles must flip the sign of the lead time, not its value."""

    def test_role_swap(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            truth = np.zeros(40, dtype=int)
            a, b = 5, 30
            truth[a:b] = 1
            chal = np.zeros(40, dtype=int)
            ref = np.zeros(40, dtype=int)
            chal[rng.integers(a, b)] = 1
            ref[rng.integers(a, b)] = 1
            r1 = lead_time(truth, chal, ref, 10.0)
            r2 = lead_time(truth, ref, chal, 10.0)
            assert r1.mean_seconds == pytest.approx(-r2.mean_seconds)


class TestCreep:
    """The scenario the metric exists for."""

    def test_slow_ramp_rewards_accumulation(self):
        # 120 fault windows: the sequential detector fires at minute 3 (window
        # 18 from the segment start), the per-window one at minute 12 (72),
        # because the ramp leaves the band only there.
        n = 200
        truth = np.zeros(n, dtype=int)
        truth[40:160] = 1
        seq = np.zeros(n, dtype=int)
        seq[40 + 18:160] = 1
        per_window = np.zeros(n, dtype=int)
        per_window[40 + 72:160] = 1
        r = lead_time(truth, seq, per_window, window_size_s=10.0)
        assert r.n_both == 1
        assert r.mean_seconds == pytest.approx((72 - 18) * 10.0)   # 540 s = 9 min
        assert r.challenger_first_share == 1.0
