"""Tests for score normalization, OE-AVG and the cross-node stage 2."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ros2_anomaly.detectors.broken_correlation.geometry.fusion import OEAverageFusion, RobustScoreNormalizer, Stage2Fusion


def clean_score_frame(n_windows=100, nodes=("/a", "/b", "/c"), seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for w in range(n_windows):
        for k, node in enumerate(nodes):
            rows.append(
                {
                    "window_id": w,
                    "node_name": node,
                    "score": abs(rng.normal(1.0 + k, 0.3)),
                }
            )
    return pd.DataFrame(rows)


class TestRobustScoreNormalizer:
    def test_output_in_unit_interval(self):
        rng = np.random.default_rng(1)
        train = rng.normal(5.0, 2.0, 500)
        norm = RobustScoreNormalizer().fit(train)
        out = norm.transform(rng.normal(5.0, 6.0, 500))
        # erf saturates to exactly 1.0 in float64 for extreme z.
        assert (out >= 0.0).all() and (out <= 1.0).all()

    def test_median_maps_to_zero_and_extreme_to_one(self):
        norm = RobustScoreNormalizer().fit(np.arange(100.0))
        assert norm.transform([49.5])[0] == pytest.approx(0.0, abs=0.05)
        assert norm.transform([1e4])[0] == pytest.approx(1.0, abs=1e-6)

    def test_below_median_clipped_to_zero(self):
        norm = RobustScoreNormalizer().fit(np.arange(100.0))
        assert norm.transform([-50.0])[0] == 0.0

    def test_statistics_frozen(self):
        norm = RobustScoreNormalizer().fit([0.0, 1.0, 2.0, 3.0, 4.0])
        before = norm.transform([10.0])[0]
        norm.transform(np.full(100, 1000.0))
        assert norm.transform([10.0])[0] == before


class TestOEAverageFusion:
    def test_mean_of_normalized_members(self):
        rng = np.random.default_rng(2)
        train = {"pca": rng.normal(1, 0.2, 300), "maha": rng.normal(10, 2.0, 300)}
        fusion = OEAverageFusion().fit(train)
        fused = fusion.fuse({"pca": np.array([1.0, 5.0]), "maha": np.array([10.0, 50.0])})
        assert fused[1] > fused[0]
        assert fused[1] == pytest.approx(1.0, abs=0.05)

    def test_member_mismatch_raises(self):
        fusion = OEAverageFusion().fit({"pca": np.arange(50.0)})
        with pytest.raises(ValueError):
            fusion.fuse({"maha": np.arange(50.0)})

    def test_anomalous_window_ranks_top(self):
        rng = np.random.default_rng(3)
        train = {"a": rng.normal(0, 1, 400), "b": rng.normal(0, 5, 400)}
        fusion = OEAverageFusion().fit(train)
        scores = {"a": rng.normal(0, 1, 100), "b": rng.normal(0, 5, 100)}
        scores["a"][17] = 30.0
        scores["b"][17] = 80.0
        assert int(np.argmax(fusion.fuse(scores))) == 17


class TestStage2Fusion:
    def test_cross_node_shift_scores_higher(self):
        train = clean_score_frame(seed=4)
        stage2 = Stage2Fusion().fit(train)
        probe = clean_score_frame(n_windows=50, seed=5)
        nominal = float(stage2.score(probe)["score"].median())
        # Every node slightly elevated at once: the cross-node pattern.
        shifted = probe.copy()
        shifted["score"] = shifted["score"] + 2.0
        assert float(stage2.score(shifted)["score"].median()) > 3 * nominal

    def test_absent_node_handled(self):
        stage2 = Stage2Fusion().fit(clean_score_frame(seed=6))
        probe = clean_score_frame(n_windows=10, seed=7)
        probe = probe[probe["node_name"] != "/b"]
        out = stage2.score(probe)
        assert len(out) == 10
        assert np.isfinite(out["score"]).all()

    def test_unseen_node_only_counts_in_n_active(self):
        stage2 = Stage2Fusion().fit(clean_score_frame(seed=8))
        probe = clean_score_frame(n_windows=10, nodes=("/a", "/b", "/c", "/new"), seed=9)
        out = stage2.score(probe)
        assert np.isfinite(out["score"]).all()

    def test_missing_columns_raise(self):
        with pytest.raises(ValueError):
            Stage2Fusion().fit(pd.DataFrame({"window_id": [0], "score": [1.0]}))
