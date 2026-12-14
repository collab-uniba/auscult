"""Tests for ros2_anomaly.evaluation.range_f1."""

from __future__ import annotations

import numpy as np
import pytest

from ros2_anomaly.evaluation.range_f1 import range_f1


class TestRangeF1:
    def test_perfect_detection(self):
        y_true = np.array([0, 1, 1, 1, 0])
        y_pred = np.array([0, 1, 1, 1, 0])
        assert range_f1(y_true, y_pred) == pytest.approx(1.0)

    def test_no_anomaly_no_prediction(self):
        y_true = np.array([0, 0, 0, 0, 0])
        y_pred = np.array([0, 0, 0, 0, 0])
        assert range_f1(y_true, y_pred) == pytest.approx(1.0)

    def test_anomaly_no_prediction(self):
        y_true = np.array([0, 1, 1, 1, 0])
        y_pred = np.array([0, 0, 0, 0, 0])
        assert range_f1(y_true, y_pred) == pytest.approx(0.0)

    def test_prediction_no_anomaly(self):
        y_true = np.array([0, 0, 0, 0, 0])
        y_pred = np.array([0, 1, 1, 1, 0])
        assert range_f1(y_true, y_pred) == pytest.approx(0.0)

    def test_partial_detection_lower_than_pa(self):
        # Same scenario where PA-F1 = 1.0; range_f1 should be lower.
        y_true = np.array([0, 0, 1, 1, 1, 1, 1, 0, 0, 0])
        y_pred = np.array([0, 0, 0, 1, 1, 0, 0, 0, 0, 0])
        score = range_f1(y_true, y_pred)
        assert 0 < score < 1.0

    def test_fragmented_detection_penalised(self):
        # Same total overlap but in 3 fragments → lower score.
        y_true = np.array([0, 0, 1, 1, 1, 1, 1, 0, 0, 0])
        y_pred_contiguous = np.array([0, 0, 1, 1, 1, 0, 0, 0, 0, 0])
        y_pred_fragmented = np.array([0, 0, 1, 0, 1, 0, 1, 0, 0, 0])
        score_c = range_f1(y_true, y_pred_contiguous)
        score_f = range_f1(y_true, y_pred_fragmented)
        assert score_c > score_f

    def test_alpha_existence_reward_increases_score(self):
        y_true = np.array([0, 0, 1, 1, 1, 1, 1, 0, 0, 0])
        y_pred = np.array([0, 0, 0, 0, 1, 0, 0, 0, 0, 0])  # tiny overlap
        score_no_existence = range_f1(y_true, y_pred, alpha=0.0)
        score_full_existence = range_f1(y_true, y_pred, alpha=1.0)
        assert score_full_existence > score_no_existence

    def test_no_cardinality_penalty_increases_score(self):
        y_true = np.array([0, 0, 1, 1, 1, 1, 1, 0, 0, 0])
        y_pred = np.array([0, 0, 1, 0, 1, 0, 1, 0, 0, 0])  # fragmented
        score_with = range_f1(y_true, y_pred, cardinality_penalty=True)
        score_without = range_f1(y_true, y_pred, cardinality_penalty=False)
        assert score_without > score_with

    def test_invalid_shape_mismatch(self):
        with pytest.raises(ValueError):
            range_f1(np.array([0, 1]), np.array([0, 1, 0]))

    def test_invalid_non_binary(self):
        with pytest.raises(ValueError):
            range_f1(np.array([0, 1, 2]), np.array([0, 1, 0]))
