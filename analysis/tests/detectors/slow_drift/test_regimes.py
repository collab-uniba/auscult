"""Tests for the regime layer and its admission state machine (regimes.py).

Key adversarial scenario: host-level creep is
multi-node, stable and eventually recurrent: the monotonicity veto must
keep it out of the regime door.
"""

from __future__ import annotations

from collections import deque

import numpy as np
import pytest

from ros2_anomaly.detectors.slow_drift.charts import HostLane
from ros2_anomaly.detectors.slow_drift.regimes import RegimeCandidate, RegimeConfig, RegimeLayer, RegimeStatus

DIM = 3
CENTER_0 = np.zeros(DIM)
CENTER_1 = np.full(DIM, 5.0)
CENTER_NEW = np.array([10.0, 0.0, 10.0])


def cluster(rng, center, n, scale=0.3):
    return center[None, :] + rng.normal(scale=scale, size=(n, DIM))


def layer_config() -> RegimeConfig:
    return RegimeConfig(
        n_components=2,
        min_stability=20,
        min_recurrence=2,
        min_node_fraction=0.5,
        hysteresis=3,
        grace_windows=40,
        random_state=0,
    )


def fitted_layer(seed: int = 0, host_lane=None) -> RegimeLayer:
    rng = np.random.default_rng(seed)
    train = np.vstack([cluster(rng, CENTER_0, 200), cluster(rng, CENTER_1, 200)])
    return RegimeLayer(layer_config(), host_lane=host_lane).fit(train)


def make_candidate(
    n_windows=30,
    n_episodes=2,
    node_fraction=0.8,
    trace="flat",
    seed=0,
) -> RegimeCandidate:
    rng = np.random.default_rng(seed)
    cand = RegimeCandidate(candidate_id=0, dim=DIM)
    cand.vectors = deque(maxlen=100)
    cand.n_windows = n_windows
    cand.n_episodes = n_episodes
    cand.node_fractions = [node_fraction] * n_windows
    if trace == "flat":
        cand.distance_trace = list(12.0 + rng.normal(scale=0.1, size=n_windows))
    else:  # monotone creep
        cand.distance_trace = list(np.linspace(1.0, 8.0, n_windows))
    return cand


class TestAdmissionTransitions:
    """The state machine, one guard at a time (evaluate_candidate is pure)."""

    def test_all_guards_met_is_accepted(self):
        layer = RegimeLayer(layer_config())
        decision = layer.evaluate_candidate(make_candidate())
        assert decision.status is RegimeStatus.ACCEPTED
        assert not decision.fail_loud

    def test_unstable_stays_candidate(self):
        layer = RegimeLayer(layer_config())
        decision = layer.evaluate_candidate(make_candidate(n_windows=10))
        assert decision.status is RegimeStatus.CANDIDATE
        assert any(r.startswith("unstable") for r in decision.reasons)

    def test_not_recurrent_stays_candidate(self):
        layer = RegimeLayer(layer_config())
        decision = layer.evaluate_candidate(make_candidate(n_episodes=1))
        assert decision.status is RegimeStatus.CANDIDATE
        assert any(r.startswith("not_recurrent") for r in decision.reasons)

    def test_single_node_change_stays_candidate(self):
        layer = RegimeLayer(layer_config())
        decision = layer.evaluate_candidate(make_candidate(node_fraction=0.1))
        assert decision.status is RegimeStatus.CANDIDATE
        assert any(r.startswith("not_multi_node") for r in decision.reasons)

    def test_grey_zone_fails_loud_past_grace(self):
        layer = RegimeLayer(layer_config())
        decision = layer.evaluate_candidate(
            make_candidate(n_windows=45, node_fraction=0.1)
        )
        assert decision.status is RegimeStatus.CANDIDATE
        assert decision.fail_loud  # never a silent limbo

    def test_monotone_trace_is_quarantined_even_if_admissible(self):
        layer = RegimeLayer(layer_config())
        decision = layer.evaluate_candidate(make_candidate(trace="creep"))
        assert decision.status is RegimeStatus.QUARANTINED
        assert decision.fail_loud
        assert any(r.startswith("monotonicity_veto:mk") for r in decision.reasons)

    def test_host_lane_veto_quarantines(self):
        lane = HostLane()
        for _ in range(80):
            lane.update(0.01, series="host_cpu")
        assert lane.veto_active
        layer = RegimeLayer(layer_config(), host_lane=lane)
        decision = layer.evaluate_candidate(make_candidate())
        assert decision.status is RegimeStatus.QUARANTINED
        assert "monotonicity_veto:host_lane" in decision.reasons


class TestKnownRegimes:
    def test_legitimate_shift_between_known_regimes(self):
        """A shift the GMM recognises: label switches after hysteresis, no
        candidate is ever opened, nothing fails loud."""
        layer = fitted_layer()
        rng = np.random.default_rng(10)
        updates = []
        for x in cluster(rng, CENTER_0, 30):
            updates.append(layer.update(x))
        regime_before = updates[-1].regime
        for x in cluster(rng, CENTER_1, 30):
            updates.append(layer.update(x))
        assert updates[-1].regime != regime_before
        assert layer.active_candidate is None
        assert all(not u.fail_loud for u in updates)
        assert all(u.status is RegimeStatus.ACCEPTED for u in updates)
        assert all(not u.novelty for u in updates)

    def test_hysteresis_delays_the_switch(self):
        layer = fitted_layer()
        rng = np.random.default_rng(11)
        for x in cluster(rng, CENTER_0, 10):
            layer.update(x)
        labels = [layer.update(x).regime for x in cluster(rng, CENTER_1, 6)]
        assert labels[0] == labels[1] == labels[2 - 1]  # first windows keep old label
        assert labels[-1] != labels[0]

    def test_update_before_fit_raises(self):
        layer = RegimeLayer(layer_config())
        with pytest.raises(RuntimeError):
            layer.update(np.zeros(DIM))

    def test_bic_logged_on_fit(self):
        layer = fitted_layer()
        assert layer.bic_ is not None and np.isfinite(layer.bic_)


class TestNewRegimeAdmission:
    def test_legitimate_new_regime_is_admitted(self):
        """Stable, recurrent (2 episodes), multi-node, non-monotone: the
        candidate is promoted and later windows map to the new regime id."""
        layer = fitted_layer()
        rng = np.random.default_rng(20)
        for x in cluster(rng, CENTER_0, 10):
            layer.update(x)
        # Episode 1 at the new operating point.
        for x in cluster(rng, CENTER_NEW, 15):
            layer.update(x, node_change_fraction=0.8)
        assert layer.active_candidate is not None
        assert layer.active_candidate.status is RegimeStatus.CANDIDATE
        # Back to a known regime: the episode closes.
        for x in cluster(rng, CENTER_0, 10):
            layer.update(x)
        # Episode 2: recurrence + stability satisfied, veto clear.
        last = None
        for x in cluster(rng, CENTER_NEW, 25):
            last = layer.update(x, node_change_fraction=0.8)
        assert layer.n_regimes == 3
        assert last is not None and last.regime == 2  # promoted id after K=2
        assert layer.active_candidate is None
        # Post-promotion windows at the new point are recognised, not novel.
        post = layer.update(CENTER_NEW + 0.1)
        assert not post.novelty
        assert post.regime == 2

    def test_multi_node_creep_is_rejected_by_monotonicity_veto(self):
        """Host-level creep: every node drifts together (fraction 0.9),
        stable and long-lived: the distance trajectory is monotone, so the
        candidate is QUARANTINED and never becomes a regime."""
        layer = fitted_layer()
        rng = np.random.default_rng(21)
        for x in cluster(rng, CENTER_0, 10):
            layer.update(x)
        statuses = []
        drift = np.ones(DIM) / np.sqrt(DIM)
        for t in range(1, 121):
            x = CENTER_0 + 0.05 * t * drift + rng.normal(scale=0.05, size=DIM)
            statuses.append(layer.update(x, node_change_fraction=0.9))
        assert layer.n_regimes == 2  # nothing was admitted
        cand = layer.active_candidate
        assert cand is not None
        assert cand.status is RegimeStatus.QUARANTINED
        assert cand.fail_loud
        assert any(s.status is RegimeStatus.QUARANTINED for s in statuses)
