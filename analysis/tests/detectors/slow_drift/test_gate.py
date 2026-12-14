"""Tests for the safe-update gate and the meta-monitor (gate.py)."""

from __future__ import annotations

import numpy as np
import pytest

from ros2_anomaly.detectors.slow_drift.gate import GateDecision, MetaMonitor, SafeUpdateGate


def make_gate(**kwargs) -> SafeUpdateGate:
    kwargs.setdefault("rng", np.random.default_rng(0))
    return SafeUpdateGate(**kwargs)


def nominal_setup(seed: int = 0):
    rng = np.random.default_rng(seed)
    reference = {"cpu": rng.normal(0.0, 1.0, size=400)}
    epoch0 = {"cpu": rng.normal(0.0, 1.0, size=400)}
    candidate = {"cpu": rng.normal(0.0, 1.0, size=120)}
    return reference, epoch0, candidate


class TestSafeUpdateGate:
    def test_authorizes_on_nominal_data(self):
        gate = make_gate()
        gate.register_martingale("node_a")
        gate.register_martingale("host")
        reference, epoch0, candidate = nominal_setup()
        decision = gate.authorize_retrain(candidate, reference, epoch0, [True] * 50)
        assert decision.authorized
        assert decision.reasons == []

    def test_blocks_when_martingale_is_high(self):
        gate = make_gate()
        martingale = gate.register_martingale("node_a")
        for _ in range(40):
            martingale.update(0.005)
        assert martingale.triggered
        reference, epoch0, candidate = nominal_setup()
        decision = gate.authorize_retrain(candidate, reference, epoch0, [True] * 50)
        assert not decision.authorized
        assert "martingale_triggered:node_a" in decision.reasons

    def test_blocks_on_drift_vs_current(self):
        gate = make_gate()
        reference, epoch0, _ = nominal_setup()
        shifted = {"cpu": np.random.default_rng(1).normal(3.0, 1.0, size=120)}
        decision = gate.authorize_retrain(shifted, reference, epoch0, [True] * 50)
        assert not decision.authorized
        assert "drift_vs_current:cpu" in decision.reasons
        assert "drift_vs_epoch0:cpu" in decision.reasons

    def test_blocks_on_drift_vs_epoch0_only(self):
        """The anchor case: candidate matches the (already drifted) current
        reference but not the golden epoch-0."""
        gate = make_gate()
        rng = np.random.default_rng(2)
        epoch0 = {"cpu": rng.normal(0.0, 1.0, size=400)}
        drifted_current = {"cpu": rng.normal(1.0, 1.0, size=400)}
        candidate = {"cpu": rng.normal(1.0, 1.0, size=120)}
        decision = gate.authorize_retrain(candidate, drifted_current, epoch0, [True] * 50)
        assert not decision.authorized
        assert "drift_vs_epoch0:cpu" in decision.reasons
        assert "drift_vs_current:cpu" not in decision.reasons

    def test_blocks_on_low_consensus(self):
        gate = make_gate(consensus_threshold=0.9)
        reference, epoch0, candidate = nominal_setup()
        flags = [True] * 40 + [False] * 10  # 0.8 < 0.9
        decision = gate.authorize_retrain(candidate, reference, epoch0, flags)
        assert not decision.authorized
        assert any(r.startswith("consensus_below_threshold") for r in decision.reasons)

    def test_blocks_on_missing_reference_metric(self):
        gate = make_gate()
        reference, epoch0, candidate = nominal_setup()
        del epoch0["cpu"]
        decision = gate.authorize_retrain(candidate, reference, epoch0, [True] * 50)
        assert not decision.authorized
        assert "missing_reference:epoch0:cpu" in decision.reasons

    def test_tiny_candidate_blocks_with_reason_not_crash(self):
        gate = make_gate()
        reference, epoch0, _ = nominal_setup()
        tiny = {"cpu": np.array([0.1, 0.2])}  # below two_window minimum
        decision = gate.authorize_retrain(tiny, reference, epoch0, [True, True])
        assert not decision.authorized
        assert any(r.startswith("two_window_invalid") for r in decision.reasons)

    def test_commit_resets_martingales_and_registers_targets(self):
        gate = make_gate()
        m = gate.register_martingale("node_a")
        for _ in range(10):
            m.update(0.3)
        base_threshold = m.current_threshold
        gate.commit_retrain({"cpu": 1.5})
        assert m.capital == 1.0
        assert m.n_resets == 1
        assert m.current_threshold == 2 * base_threshold  # alpha-spending
        assert gate.meta_monitor.targets("cpu") == [1.5]

    def test_meta_alarm_blocks_further_retraining(self):
        gate = make_gate(meta_monitor=MetaMonitor(alpha=0.1, min_targets=4))
        for i in range(4):
            gate.meta_monitor.add_target("cpu", 1.0 + 0.1 * i)
        reference, epoch0, candidate = nominal_setup()
        decision = gate.authorize_retrain(candidate, reference, epoch0, [True] * 50)
        assert not decision.authorized
        assert any(r.startswith("meta_monitor_alarm") for r in decision.reasons)

    def test_decision_dataclass(self):
        decision = GateDecision(authorized=False, reasons=["x"])
        assert not decision.authorized
        assert decision.reasons == ["x"]


class TestMetaMonitor:
    def test_alarm_on_four_increasing_targets(self):
        monitor = MetaMonitor()
        for v in [1.0, 1.1, 1.2, 1.3]:
            monitor.add_target("cpu", v)
        assert monitor.series_alarm("cpu")
        assert monitor.alarms == ["cpu"]
        assert monitor.meta_alarm

    def test_alarm_on_decreasing_targets_too(self):
        monitor = MetaMonitor()
        for v in [2.0, 1.8, 1.6, 1.4]:
            monitor.add_target("rss", v)
        assert monitor.meta_alarm

    def test_no_alarm_on_stationary_targets(self):
        monitor = MetaMonitor()
        for v in [1.0, 1.05, 0.97, 1.02, 0.99]:
            monitor.add_target("cpu", v)
        assert not monitor.meta_alarm

    def test_no_alarm_below_min_targets(self):
        monitor = MetaMonitor()
        for v in [1.0, 1.1, 1.2]:
            monitor.add_target("cpu", v)
        assert not monitor.meta_alarm

    def test_state_roundtrip(self):
        monitor = MetaMonitor()
        monitor.add_target("cpu", 1.0)
        monitor.add_target("cpu", 1.2)
        other = MetaMonitor()
        other.set_state(monitor.get_state())
        assert other.targets("cpu") == [1.0, 1.2]

    def test_rejects_non_finite_target(self):
        monitor = MetaMonitor()
        with pytest.raises(ValueError):
            monitor.add_target("cpu", float("nan"))
