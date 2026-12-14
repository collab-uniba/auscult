"""Tests for ros2_anomaly.evaluation.detection_latency."""

from __future__ import annotations

import numpy as np
import pytest

from ros2_anomaly.evaluation.detection_latency import detection_latency


class TestDetectionLatency:
    def test_no_anomaly_returns_no_segments(self):
        y_true = np.array([0, 0, 0, 0, 0])
        y_pred = np.array([0, 0, 0, 0, 0])
        out = detection_latency(y_true, y_pred, window_size_s=10.0)
        assert out.n_anomalies == 0
        assert out.n_detected == 0
        assert out.miss_rate == 0.0
        assert out.mean_seconds is None

    def test_immediate_detection_zero_latency(self):
        y_true = np.array([0, 0, 1, 1, 1, 0, 0])
        y_pred = np.array([0, 0, 1, 0, 0, 0, 0])
        out = detection_latency(y_true, y_pred, window_size_s=10.0)
        assert out.n_anomalies == 1
        assert out.n_detected == 1
        assert out.per_anomaly_seconds == [0.0]
        assert out.mean_seconds == pytest.approx(0.0)

    def test_delayed_detection(self):
        y_true = np.array([0, 0, 1, 1, 1, 1, 1, 0, 0, 0])  # segment starts at i=2
        y_pred = np.array([0, 0, 0, 0, 1, 0, 0, 0, 0, 0])  # first hit at i=4
        out = detection_latency(y_true, y_pred, window_size_s=10.0)
        # latency = (4 - 2) * 10 = 20s
        assert out.per_anomaly_seconds == [20.0]
        assert out.median_seconds == pytest.approx(20.0)

    def test_missed_segment_in_per_anomaly_list_is_none(self):
        y_true = np.array([0, 1, 1, 1, 0, 0, 0, 1, 1, 1])
        y_pred = np.array([0, 0, 0, 1, 0, 0, 0, 0, 0, 0])  # only first segment detected
        out = detection_latency(y_true, y_pred, window_size_s=10.0)
        assert out.n_anomalies == 2
        assert out.n_detected == 1
        assert out.n_missed == 1
        assert out.miss_rate == 0.5
        assert out.per_anomaly_seconds[0] == 20.0  # (3-1)*10
        assert out.per_anomaly_seconds[1] is None

    def test_all_missed(self):
        y_true = np.array([0, 1, 1, 1, 0])
        y_pred = np.array([0, 0, 0, 0, 0])
        out = detection_latency(y_true, y_pred, window_size_s=10.0)
        assert out.miss_rate == 1.0
        assert out.mean_seconds is None
        assert out.median_seconds is None

    def test_window_size_scales_latency(self):
        y_true = np.array([0, 0, 1, 1, 1, 0])
        y_pred = np.array([0, 0, 0, 0, 1, 0])  # latency = 2 windows
        out_10s = detection_latency(y_true, y_pred, window_size_s=10.0)
        out_5s = detection_latency(y_true, y_pred, window_size_s=5.0)
        assert out_10s.per_anomaly_seconds[0] == 20.0
        assert out_5s.per_anomaly_seconds[0] == 10.0

    def test_aggregate_stats_only_on_detected(self):
        y_true = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
        y_pred = np.array([0, 1, 0, 1, 0, 0, 0, 0, 0, 0])  # 2 detected, 3 missed
        out = detection_latency(y_true, y_pred, window_size_s=10.0)
        assert out.n_anomalies == 5
        assert out.n_detected == 2
        # mean of [0.0, 0.0] = 0
        assert out.mean_seconds == pytest.approx(0.0)

    def test_invalid_window_size(self):
        with pytest.raises(ValueError):
            detection_latency(np.array([0, 1, 0]), np.array([0, 1, 0]), window_size_s=0)

    def test_invalid_shape_mismatch(self):
        with pytest.raises(ValueError):
            detection_latency(np.array([0, 1]), np.array([0, 1, 0]), window_size_s=10.0)
