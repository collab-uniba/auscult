"""AdaptationPolicy: scripted scenario crossing all four decision types."""

from __future__ import annotations

import json

import pandas as pd

from ros2_anomaly.detectors.slow_drift.adaptation.policy import AdaptationPolicy, Decision


class StubDrift:
    """Drift detector with a scripted trigger sequence (ADWIN interface)."""

    def __init__(self, script=()):
        self.script = list(script)
        self.resets = 0

    def predict(self, value):
        return self.script.pop(0) if self.script else False

    def reset(self):
        self.resets += 1


class StubPool:
    """Records the adaptation calls the policy makes."""

    def __init__(self):
        self.recalibrated = []
        self.challenger_calls = []
        self.promoted = None

    def recalibrate(self, member, rows):
        self.recalibrated.append((member, len(rows)))
        return 42.0

    def fit_challenger(self, rows):
        self.challenger_calls.append(len(rows))
        return 99

    def promote_challenger(self, cid, label):
        self.promoted = (cid, label)

    def summary(self):
        return {"members": [], "challengers": []}


def _row():
    return pd.DataFrame([{"a": 1.0}])


def test_scripted_scenario_crosses_all_decisions():
    pool = StubPool()
    # Drift triggers exactly at windows 10 and 11 (persistence = 2).
    drift = StubDrift([False] * 10 + [True, True] + [False] * 10)
    policy = AdaptationPolicy(
        pool=pool,
        drift_detector=drift,
        drift_horizon=10,
        drift_persistence=2,
        grace_windows=2,
        unknown_min_windows=3,
        recal_min_windows=2,
        recal_buffer_windows=10,
    )
    THR = 1.0
    # (window_id, score, regime, member)
    scenario = [
        *[(w, 0.5, 0, 0) for w in range(5)],   # 0-4  nominal, fills gated buffer
        (5, 5.0, 0, 0),                         # 5    spike -> ANOMALY
        (6, 0.5, 1, 1),                         # 6    stable new regime -> REGIME_CHANGE
        (7, 5.0, 1, 1),                         # 7    over threshold but in grace
        (8, 0.5, 1, 1),                         # 8    nominal
        (9, 0.5, 1, 1),                         # 9    nominal
        (10, 0.5, 1, 1),                        # 10   drift trigger #1
        (11, 0.5, 1, 1),                        # 11   trigger #2 -> DRIFT_SLOW
        (12, 0.5, -1, 0),                       # 12   stable UNKNOWN
        (13, 5.0, -1, 0),                       # 13   UNKNOWN, would have alerted
        (14, 0.5, -1, 0),                       # 14   buffer reaches 3 -> challenger
        (15, 0.5, 0, 0),                        # 15   back known -> REGIME_CHANGE
        (16, 0.5, 0, 0),                        # 16   nominal again
    ]
    recs = [
        policy.step(w, score, THR, regime, member=member, x_row=_row())
        for (w, score, regime, member) in scenario
    ]

    expected = (
        [Decision.NOMINAL.value] * 5
        + [Decision.ANOMALY.value, Decision.REGIME_CHANGE.value]
        + [Decision.NOMINAL.value] * 4
        + [Decision.DRIFT_SLOW.value]
        + [Decision.UNKNOWN_REGIME.value] * 3
        + [Decision.REGIME_CHANGE.value, Decision.NOMINAL.value]
    )
    assert [r["decision"] for r in recs] == expected

    # Alerts: only the true anomaly. The grace window and the UNKNOWN episode
    # keep an informational suppressed flag instead of alerting.
    assert [r["alert"] for r in recs] == [w == 5 for w, *_ in scenario]
    assert recs[7]["suppressed"] and "grace" in recs[7]["action"]
    assert recs[13]["suppressed"]  # over threshold while alerts suspended

    # DRIFT_SLOW recalibrated member 1 on the 4 gated windows (6, 8, 9, 10);
    # the over-threshold window 7 never enters the buffer (anti-poisoning).
    assert pool.recalibrated == [(1, 4)]
    assert "recalibrated:member=1" in recs[11]["action"]

    # UNKNOWN episode: challenger fitted once, on exactly 3 clean windows.
    assert pool.challenger_calls == [3]
    assert recs[14]["action"] == "challenger_fitted:99"
    assert policy.alerts_suspended is False  # resumed at window 15

    # Drift state was reset on both regime changes and after recalibration.
    assert drift.resets == 3

    # Promotion is an explicit passthrough API.
    policy.promote_challenger(99, 7)
    assert pool.promoted == (99, 7)

    # Exports: decisions DataFrame + policy.json contract.
    df = policy.decisions
    assert len(df) == len(scenario)
    assert set(df.columns) >= {
        "window_id", "decision", "alert", "score", "threshold", "regime",
        "member", "drift_trigger", "drift_persistent", "suppressed", "action",
    }
    state = json.loads(policy.to_json())
    assert state["schema"] == "l3-policy-state-v1"
    assert state["n_windows"] == len(scenario)
    assert state["decision_counts"] == {
        "NOMINAL": 10, "ANOMALY": 1, "REGIME_CHANGE": 2,
        "DRIFT_SLOW": 1, "UNKNOWN_REGIME": 3,
    }
    assert state["current_regime"] == 0
    assert state["alerts_suspended"] is False


def test_dirty_windows_never_feed_adaptation():
    pool = StubPool()
    policy = AdaptationPolicy(
        pool=pool, drift_detector=StubDrift(), unknown_min_windows=3,
        clean_threshold=1.0,
    )
    # UNKNOWN episode where every window is L1-dirty: no challenger, ever.
    for w in range(6):
        rec = policy.step(w, 0.5, 1.0, regime=-1, clean_fraction=0.5, x_row=_row())
        assert rec["decision"] == Decision.UNKNOWN_REGIME.value
    assert pool.challenger_calls == []
    assert json.loads(policy.to_json())["unknown_buffer_windows"] == 0
