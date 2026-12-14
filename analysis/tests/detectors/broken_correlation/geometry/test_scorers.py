"""Tests for the PerWindowScorer members and the NodeScorerBank."""

from __future__ import annotations

import numpy as np
import pytest

from ros2_anomaly.detectors.broken_correlation.geometry.features import FeatureBuilder
from ros2_anomaly.detectors.broken_correlation.geometry.scorers import (ECODScorer, MahaNodeScorer, NodeScorerBank, PCANodeScorer, PerWindowScorer, PooledScorer)


def make_gaussian(n=200, p=6, seed=0, scale=1.0):
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, scale, size=(n, p))


def outlier(p=6, feature=2, magnitude=8.0):
    x = np.zeros(p)
    x[feature] = magnitude
    return x


class TestProtocol:
    @pytest.mark.parametrize("cls", [PCANodeScorer, MahaNodeScorer, ECODScorer])
    def test_members_satisfy_protocol(self, cls):
        assert isinstance(cls(), PerWindowScorer)

    @pytest.mark.parametrize("cls", [PCANodeScorer, MahaNodeScorer, ECODScorer])
    def test_fit_mask_selects_rows(self, cls):
        X = make_gaussian(n=100)
        X[:10] += 50.0  # poisoned rows removed by the mask
        mask = np.ones(100, dtype=bool)
        mask[:10] = False
        scorer = cls().fit(X, mask)
        s_clean = scorer.score(np.zeros((1, X.shape[1])))
        s_out = scorer.score(np.full((1, X.shape[1]), 50.0))
        assert s_out[0] > s_clean[0]


class TestPCANodeScorer:
    def test_outlier_scores_higher(self):
        X = make_gaussian()
        scorer = PCANodeScorer().fit(X)
        nominal = float(np.median(scorer.score(X)))
        assert scorer.score(outlier().reshape(1, -1))[0] > 5 * nominal

    def test_contrib_points_at_injected_feature(self):
        scorer = PCANodeScorer().fit(make_gaussian())
        c = scorer.contrib(outlier(feature=4))
        assert int(np.argmax(c)) == 4

    def test_components_capped_at_rank(self):
        rng = np.random.default_rng(1)
        base = rng.normal(size=(50, 2))
        X = np.hstack([base, base @ rng.normal(size=(2, 4))])  # rank 2
        scorer = PCANodeScorer(n_components=4).fit(X)
        assert scorer.components_.shape[0] <= 2

    def test_constant_data_does_not_crash(self):
        X = np.full((30, 4), 7.0)
        scorer = PCANodeScorer().fit(X)
        assert scorer.score(np.full((1, 4), 7.0))[0] == pytest.approx(0.0)
        assert scorer.score(np.full((1, 4), 9.0))[0] > 0


class TestMahaNodeScorer:
    def test_outlier_scores_higher(self):
        X = make_gaussian(seed=2)
        scorer = MahaNodeScorer().fit(X)
        assert scorer.score(outlier().reshape(1, -1))[0] > 30.0

    def test_contrib_points_at_injected_feature(self):
        scorer = MahaNodeScorer().fit(make_gaussian(seed=3))
        c = scorer.contrib(outlier(feature=1))
        assert int(np.argmax(c)) == 1

    def test_contrib_sums_to_score(self):
        scorer = MahaNodeScorer().fit(make_gaussian(seed=4))
        x = outlier(feature=0, magnitude=3.0)
        assert float(scorer.contrib(x).sum()) == pytest.approx(
            float(scorer.score(x.reshape(1, -1))[0])
        )

    def test_auto_uses_mcd_when_n_large(self):
        scorer = MahaNodeScorer(method="auto").fit(make_gaussian(n=200, p=6))
        assert scorer.estimator_used_ == "mcd"

    def test_auto_uses_lw_when_n_small(self):
        scorer = MahaNodeScorer(method="auto").fit(make_gaussian(n=15, p=6))
        assert scorer.estimator_used_ == "lw"

    def test_lw_forced(self):
        scorer = MahaNodeScorer(method="lw").fit(make_gaussian(n=200, p=6))
        assert scorer.estimator_used_ == "lw"


class TestECODScorer:
    def test_tail_point_scores_higher(self):
        X = make_gaussian(seed=5)
        scorer = ECODScorer().fit(X)
        # Same point with and without the single-feature excursion: the
        # marginal-tail sum must grow (comparing against the score of a
        # random point would mix in the other features' tails).
        center = scorer.score(np.zeros((1, 6)))[0]
        assert scorer.score(outlier().reshape(1, -1))[0] > center + 3.0

    def test_contrib_points_at_injected_feature(self):
        scorer = ECODScorer().fit(make_gaussian(seed=6))
        c = scorer.contrib(outlier(feature=3))
        assert int(np.argmax(c)) == 3

    def test_both_tails_detected(self):
        scorer = ECODScorer().fit(make_gaussian(seed=7))
        low = scorer.score(outlier(feature=0, magnitude=-8.0).reshape(1, -1))[0]
        mid = scorer.score(np.zeros((1, 6)))[0]
        assert low > mid


class TestPooledScorer:
    def test_delegates_to_inner(self):
        X = make_gaussian(seed=8)
        # "lw" is deterministic; "auto" would pick MCD, whose random
        # subsampling makes two independent fits differ slightly.
        pooled = PooledScorer(MahaNodeScorer(method="lw")).fit(X)
        direct = MahaNodeScorer(method="lw").fit(X)
        x = outlier()
        assert pooled.score(x.reshape(1, -1))[0] == pytest.approx(
            direct.score(x.reshape(1, -1))[0]
        )
        np.testing.assert_allclose(pooled.contrib(x), direct.contrib(x))


class TestNodeScorerBank:
    def _batch(self, make_session, n_windows=80, **kwargs):
        df = make_session(n_windows=n_windows, **kwargs)
        fb = FeatureBuilder(k_derived=10).fit(df)
        return fb, fb.transform(df)

    def test_nodes_with_history_get_own_scorer(self, make_session):
        _, batch = self._batch(make_session)
        bank = NodeScorerBank(min_history=30).fit(batch.features)
        assert set(bank.node_scorers) == {"/ctrl", "/lidar", "/nav"}
        sf = bank.score_frame(batch.features)
        assert (sf["source"] == "node").all()

    def test_unseen_node_scored_by_pooled(self, make_session):
        fb, batch = self._batch(make_session)
        bank = NodeScorerBank(min_history=30).fit(batch.features)
        ghost = fb.transform(make_session(n_windows=10, nodes=("/ghost",), seed=42))
        sf = bank.score_frame(ghost.features)
        assert len(sf) == 10
        assert (sf["source"] == "pooled").all()
        assert np.isfinite(sf["score"]).all()

    def test_short_history_node_falls_back_to_pooled(self, make_session):
        _, batch = self._batch(make_session, n_windows=20)
        bank = NodeScorerBank(min_history=30).fit(batch.features)
        sf = bank.score_frame(batch.features)
        assert (sf["source"] == "pooled").all()

    def test_score_frame_shape_and_top_features(self, make_session):
        _, batch = self._batch(make_session)
        bank = NodeScorerBank(min_history=30, top_k_features=3).fit(batch.features)
        sf = bank.score_frame(batch.features)
        assert list(sf.columns) == [
            "window_id", "node_name", "score", "source", "top_features",
        ]
        assert len(sf) == len(batch.features)
        assert all(len(t.split("|")) == 3 for t in sf["top_features"])

    def test_column_mismatch_raises(self, make_session):
        _, batch = self._batch(make_session)
        bank = NodeScorerBank(min_history=30).fit(batch.features)
        with pytest.raises(ValueError):
            bank.score_frame(batch.features.iloc[:, :-1])
