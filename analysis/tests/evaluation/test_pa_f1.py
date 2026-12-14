"""Tests for ros2_anomaly.evaluation.pa_f1."""

from __future__ import annotations

import numpy as np
import pytest

from ros2_anomaly.evaluation.pa_f1 import pa_f1, point_adjust


class TestPointAdjust:
    def test_no_anomaly_no_prediction(self):
        y_true = np.array([0, 0, 0, 0, 0])
        y_pred = np.array([0, 0, 0, 0, 0])
        out = point_adjust(y_true, y_pred)
        assert np.array_equal(out, y_pred)

    def test_anomaly_segment_partially_detected_becomes_full(self):
        y_true = np.array([0, 0, 1, 1, 1, 1, 1, 0, 0, 0])
        y_pred = np.array([0, 0, 0, 0, 1, 0, 0, 0, 0, 0])
        out = point_adjust(y_true, y_pred)
        expected = np.array([0, 0, 1, 1, 1, 1, 1, 0, 0, 0])
        assert np.array_equal(out, expected)

    def test_anomaly_segment_not_detected_stays_unchanged(self):
        y_true = np.array([0, 0, 1, 1, 1, 0, 0, 0])
        y_pred = np.array([0, 0, 0, 0, 0, 0, 0, 0])
        out = point_adjust(y_true, y_pred)
        assert np.array_equal(out, y_pred)

    def test_anomaly_segment_at_end(self):
        y_true = np.array([0, 0, 0, 1, 1, 1])
        y_pred = np.array([0, 0, 0, 0, 0, 1])
        out = point_adjust(y_true, y_pred)
        expected = np.array([0, 0, 0, 1, 1, 1])
        assert np.array_equal(out, expected)

    def test_anomaly_segment_at_start(self):
        y_true = np.array([1, 1, 1, 0, 0, 0])
        y_pred = np.array([1, 0, 0, 0, 0, 0])
        out = point_adjust(y_true, y_pred)
        expected = np.array([1, 1, 1, 0, 0, 0])
        assert np.array_equal(out, expected)

    def test_multiple_segments_independent(self):
        y_true = np.array([1, 1, 0, 0, 1, 1, 1, 0, 1, 1])
        y_pred = np.array([0, 0, 0, 0, 0, 1, 0, 0, 0, 0])
        out = point_adjust(y_true, y_pred)
        # only segment [4..6] has overlap → expanded; [0..1] and [8..9] stay 0
        expected = np.array([0, 0, 0, 0, 1, 1, 1, 0, 0, 0])
        assert np.array_equal(out, expected)

    def test_false_positive_outside_segment_not_adjusted(self):
        y_true = np.array([0, 0, 1, 1, 1, 0, 0, 0])
        y_pred = np.array([1, 0, 1, 0, 0, 0, 0, 0])  # FP at i=0
        out = point_adjust(y_true, y_pred)
        expected = np.array([1, 0, 1, 1, 1, 0, 0, 0])  # FP at i=0 stays
        assert np.array_equal(out, expected)


class TestPaF1:
    def test_perfect_detection(self):
        y_true = np.array([0, 1, 1, 1, 0])
        y_pred = np.array([0, 1, 1, 1, 0])
        assert pa_f1(y_true, y_pred) == pytest.approx(1.0)

    def test_partial_detection_pa_inflates_to_one(self):
        y_true = np.array([0, 1, 1, 1, 1, 1, 0])
        y_pred = np.array([0, 0, 0, 1, 0, 0, 0])  # one hit in middle
        assert pa_f1(y_true, y_pred) == pytest.approx(1.0)

    def test_missed_segment_zero(self):
        y_true = np.array([0, 1, 1, 1, 0])
        y_pred = np.array([0, 0, 0, 0, 0])
        assert pa_f1(y_true, y_pred) == pytest.approx(0.0)

    def test_no_true_anomaly_returns_zero(self):
        y_true = np.array([0, 0, 0, 0, 0])
        y_pred = np.array([1, 0, 0, 1, 0])
        assert pa_f1(y_true, y_pred) == pytest.approx(0.0)

    def test_no_prediction_returns_zero(self):
        y_true = np.array([0, 1, 1, 1, 0])
        y_pred = np.array([0, 0, 0, 0, 0])
        assert pa_f1(y_true, y_pred) == pytest.approx(0.0)

    def test_false_positives_lower_precision(self):
        y_true = np.array([0, 0, 1, 1, 1, 0, 0, 0, 0, 0])
        y_pred = np.array([1, 1, 0, 0, 1, 0, 1, 1, 1, 1])
        # adjusted: [1, 1, 1, 1, 1, 0, 1, 1, 1, 1]
        # tp = 3 (positions 2..4), fp = 6 (the rest), fn = 0
        # precision = 3/9 = 0.333, recall = 1.0
        # f1 = 2*0.333*1 / 1.333 = 0.5
        assert pa_f1(y_true, y_pred) == pytest.approx(0.5, rel=1e-3)

    def test_paper_example_xu2018(self):
        """Reproduce the canonical example from Xu et al. 2018 fig. 7."""
        y_true = np.array([0, 0, 0, 1, 1, 1, 0, 0, 0])
        y_pred = np.array([0, 0, 0, 0, 1, 0, 0, 0, 0])
        assert pa_f1(y_true, y_pred) == pytest.approx(1.0)

    def test_invalid_shape_mismatch(self):
        with pytest.raises(ValueError):
            pa_f1(np.array([0, 1]), np.array([0, 1, 0]))

    def test_invalid_non_binary(self):
        with pytest.raises(ValueError):
            pa_f1(np.array([0, 1, 2]), np.array([0, 1, 0]))
