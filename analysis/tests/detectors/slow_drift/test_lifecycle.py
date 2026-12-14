"""Tests for the reference lifecycle (lifecycle.py)."""

from __future__ import annotations

import numpy as np
import pytest

from ros2_anomaly.detectors.slow_drift.charts import PvalueCusum, RegimeAwareCusum
from ros2_anomaly.detectors.slow_drift.gate import SafeUpdateGate
from ros2_anomaly.detectors.slow_drift.lifecycle import ReferenceLifecycle


def make_lifecycle(seed: int = 0) -> ReferenceLifecycle:
    gate = SafeUpdateGate(rng=np.random.default_rng(seed))
    return ReferenceLifecycle(gate=gate)


def clean_windows(seed: int = 0, loc: float = 0.0, n: int = 400):
    rng = np.random.default_rng(seed)
    return {"cpu": rng.normal(loc, 1.0, size=n), "rss": rng.normal(loc, 1.0, size=n)}


class TestBootstrap:
    def test_bootstrap_freezes_epoch0(self):
        lc = make_lifecycle()
        lc.bootstrap(clean_windows())
        assert lc.bootstrapped
        assert lc.version == 0
        assert set(lc.epoch0) == {"cpu", "rss"}
        # Targets of epoch-0 registered in the meta-monitor.
        assert len(lc.gate.meta_monitor.targets("cpu")) == 1

    def test_bootstrap_twice_raises(self):
        lc = make_lifecycle()
        lc.bootstrap(clean_windows())
        with pytest.raises(RuntimeError):
            lc.bootstrap(clean_windows(seed=1))

    def test_frozen_reference_is_read_only(self):
        lc = make_lifecycle()
        lc.bootstrap(clean_windows())
        internal = lc._epoch0["cpu"]  # noqa: SLF001 - immutability contract
        with pytest.raises(ValueError):
            internal[0] = 99.0

    def test_request_before_bootstrap_raises(self):
        lc = make_lifecycle()
        with pytest.raises(RuntimeError):
            lc.request_retrain(clean_windows(), [True])


class TestRetrain:
    def test_nominal_retrain_authorized_and_versioned(self):
        lc = make_lifecycle()
        lc.bootstrap(clean_windows())
        lc.gate.register_martingale("node_a")
        candidates = clean_windows(seed=5, n=150)
        outcome = lc.request_retrain(candidates, [True] * 60)
        assert outcome.authorized
        assert outcome.version == 1
        assert lc.version == 1
        # Reference swapped, martingales reset with doubled threshold.
        m = lc.gate.martingales["node_a"]
        assert m.n_resets == 1
        # New targets frozen: epoch-0 target + retrain target.
        assert len(lc.gate.meta_monitor.targets("cpu")) == 2

    def test_denied_retrain_keeps_reference_and_version(self):
        lc = make_lifecycle()
        lc.bootstrap(clean_windows())
        drifted = clean_windows(seed=6, loc=3.0, n=150)
        before = lc.current_reference["cpu"]
        outcome = lc.request_retrain(drifted, [True] * 60)
        assert not outcome.authorized
        assert outcome.version == 0
        assert any(r.startswith("drift_vs_") for r in outcome.reasons)
        np.testing.assert_array_equal(lc.current_reference["cpu"], before)

    def test_epoch0_anchor_blocks_slice_absorption(self):
        """Each slice passes against the CURRENT reference, but the anchor
        sees the cumulative drift: the second slice must be blocked."""
        rng = np.random.default_rng(0)
        lc = make_lifecycle(seed=0)
        lc.bootstrap({"cpu": rng.normal(0.0, 1.0, size=1500)})
        step = 0.06  # per-slice shift small enough to slip past the current ref
        outcomes = []
        for k in range(1, 8):
            candidate = {"cpu": rng.normal(k * step, 1.0, size=400)}
            outcome = lc.request_retrain(candidate, [True] * 60)
            outcomes.append(outcome)
            if not outcome.authorized:
                break
        assert outcomes[0].authorized, outcomes[0].reasons  # slice 1 absorbed
        blocked = outcomes[-1]
        assert not blocked.authorized
        # The current reference had followed the drift slice by slice: only
        # the immutable epoch-0 anchor sees the cumulative shift.
        assert blocked.reasons == ["drift_vs_epoch0:cpu"]


class TestSnapshotRestore:
    def test_roundtrip_preserves_sequential_and_asset_state(self):
        lc = make_lifecycle()
        lc.bootstrap(clean_windows())
        m = lc.gate.register_martingale("node_a")
        for _ in range(15):
            m.update(0.2)
        cusum = PvalueCusum()
        regime_cusum = RegimeAwareCusum()
        for p in [0.1, 0.05, 0.3]:
            cusum.update(p)
            regime_cusum.update(p, "idle")
        lc.register_chart("node_a:cusum", cusum)
        lc.register_chart("node_a:regime_cusum", regime_cusum)
        snap = lc.snapshot()

        # A fresh lifecycle with fresh (regenerable) objects.
        lc2 = make_lifecycle()
        cusum2 = PvalueCusum()
        regime_cusum2 = RegimeAwareCusum()
        lc2.register_chart("node_a:cusum", cusum2)
        lc2.register_chart("node_a:regime_cusum", regime_cusum2)
        lc2.restore(snap)

        assert lc2.version == lc.version
        np.testing.assert_array_equal(lc2.epoch0["cpu"], lc.epoch0["cpu"])
        assert lc2.gate.martingales["node_a"].capital == pytest.approx(m.capital)
        assert cusum2.statistic == cusum.statistic
        assert cusum2.n_updates == cusum.n_updates
        assert regime_cusum2.chart("idle").statistic == regime_cusum.chart("idle").statistic
        assert lc2.gate.meta_monitor.targets("cpu") == lc.gate.meta_monitor.targets("cpu")

    def test_snapshot_is_isolated_from_live_state(self):
        lc = make_lifecycle()
        lc.bootstrap(clean_windows())
        cusum = PvalueCusum()
        cusum.update(0.5)
        lc.register_chart("c", cusum)
        snap = lc.snapshot()
        cusum.update(0.001)
        assert snap["charts"]["c"].n_updates == 1

    def test_restore_unknown_chart_raises(self):
        lc = make_lifecycle()
        lc.bootstrap(clean_windows())
        lc.register_chart("c", PvalueCusum())
        snap = lc.snapshot()
        lc2 = make_lifecycle()
        with pytest.raises(KeyError):
            lc2.restore(snap)
