"""Minimal end-to-end scenario.

Synthetic multi-phase stream over two nodes:

  phase 1  nominal            -> no rejections, retraining authorised
  phase 2  legitimate regime  -> label switches, no candidate, no alarm
  phase 3  creep on one node  -> charts + martingale trigger, fusion
                                 rejects the node, the gate BLOCKS the
                                 retraining (safe-update inversion)
"""

from __future__ import annotations

import numpy as np

from ros2_anomaly.detectors.slow_drift.charts import HostLane, RegimeAwareCusum
from ros2_anomaly.detectors.slow_drift.fusion import LevelFusion, NodeEvidence
from ros2_anomaly.detectors.slow_drift.gate import SafeUpdateGate
from ros2_anomaly.detectors.slow_drift.lifecycle import ReferenceLifecycle
from ros2_anomaly.detectors.slow_drift.regimes import RegimeConfig, RegimeLayer, RegimeStatus

DIM = 3
REGIME_A = np.zeros(DIM)
REGIME_B = np.full(DIM, 5.0)


def test_e2e_nominal_regime_change_creep():
    rng = np.random.default_rng(42)

    # --- Wiring -------------------------------------------------------
    gate = SafeUpdateGate(rng=np.random.default_rng(42))
    lifecycle = ReferenceLifecycle(gate=gate)
    lifecycle.bootstrap({"cpu": rng.normal(30.0, 2.0, size=400)})
    nav_mart = gate.register_martingale("nav")
    worker_mart = gate.register_martingale("worker")
    host_lane = HostLane()
    worker_chart = RegimeAwareCusum()
    lifecycle.register_chart("worker:cusum", worker_chart)
    fusion = LevelFusion(alpha=0.1, l1_baseline_rate=0.05)
    train = np.vstack(
        [
            REGIME_A[None, :] + rng.normal(scale=0.3, size=(200, DIM)),
            REGIME_B[None, :] + rng.normal(scale=0.3, size=(200, DIM)),
        ]
    )
    regimes = RegimeLayer(
        RegimeConfig(n_components=2, hysteresis=3, random_state=0)
    ).fit(train)

    def step(features, nav_p, worker_p, host_p, worker_flags=(0, 16)):
        update = regimes.update(features)
        nav_mart.update(nav_p)
        worker_mart.update(worker_p)
        host_lane.update(host_p)
        worker_chart.update(worker_p, regime=update.regime)
        result = fusion.fuse_window(
            {
                "nav": NodeEvidence(
                    l1_flags=(0, 16), l2_pvalue=nav_p, l3_capital=nav_mart.capital
                ),
                "worker": NodeEvidence(
                    l1_flags=worker_flags,
                    l2_pvalue=worker_p,
                    l3_capital=worker_mart.capital,
                ),
            }
        )
        return update, result

    # --- Phase 1: nominal in regime A --------------------------------
    phase1_rejections = []
    for _ in range(60):
        x = REGIME_A + rng.normal(scale=0.3, size=DIM)
        update, result = step(
            x, float(rng.uniform()), float(rng.uniform()), float(rng.uniform())
        )
        phase1_rejections.extend(result.rejected)
    assert phase1_rejections == []
    regime_phase1 = regimes.current_regime
    assert update.status is RegimeStatus.ACCEPTED

    # Fine-tuning is safe now: the gate authorises it.
    candidate = {"cpu": rng.normal(30.0, 2.0, size=150)}
    outcome = lifecycle.request_retrain(candidate, [True] * 60)
    assert outcome.authorized, outcome.reasons
    assert lifecycle.version == 1

    # --- Phase 2: legitimate regime change ----------------------------
    phase2_rejections = []
    fail_loud_seen = False
    for _ in range(40):
        x = REGIME_B + rng.normal(scale=0.3, size=DIM)
        update, result = step(
            x, float(rng.uniform()), float(rng.uniform()), float(rng.uniform())
        )
        phase2_rejections.extend(result.rejected)
        fail_loud_seen = fail_loud_seen or update.fail_loud
    assert regimes.current_regime != regime_phase1  # the switch happened
    assert regimes.active_candidate is None  # known regime, no candidate
    assert not fail_loud_seen
    assert phase2_rejections == []  # a legitimate change is not an anomaly
    assert not host_lane.veto_active

    # --- Phase 3: creep on the worker node ----------------------------
    creep_regime = regimes.current_regime
    rejected_windows = []
    for t in range(1, 121):
        x = REGIME_B + rng.normal(scale=0.3, size=DIM)
        worker_p = max(0.4 - 0.0033 * t, 0.01)
        flags = (6, 16) if worker_p <= 0.05 else (1, 16)
        update, result = step(
            x, float(rng.uniform()), worker_p, float(rng.uniform()), worker_flags=flags
        )
        rejected_windows.append(result.rejected)

    # Sequence of expected decisions.
    assert worker_mart.triggered
    assert not nav_mart.triggered
    assert worker_chart.chart(creep_regime).triggered
    assert rejected_windows[-1] == ["worker"]
    assert all(r in ([], ["worker"]) for r in rejected_windows)  # nav never blamed
    assert not host_lane.veto_active  # single-node creep, host stays quiet

    # The safe-update gate now BLOCKS the retraining that would absorb it.
    candidate = {"cpu": rng.normal(30.0, 2.0, size=150)}
    outcome = lifecycle.request_retrain(candidate, [True] * 60)
    assert not outcome.authorized
    assert "martingale_triggered:worker" in outcome.reasons
    assert lifecycle.version == 1  # reference stayed frozen
