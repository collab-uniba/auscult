"""RegimeGate: BIC selection, hysteresis anti-flapping, open-set rejection."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ros2_anomaly.detectors.slow_drift.adaptation.regime import REGIME_FEATURES, UNKNOWN, RegimeGate, build_regime_features


def _long_row(window_id, node, metric, value):
    return {
        "window_id": window_id,
        "series_key": f"{node}::{metric}",
        "node_name": node,
        "metric": metric,
        "value": value,
        "is_clean": 1,
        "violations_count": 0,
    }


def test_build_regime_features_fixed_dimension():
    long_df = pd.DataFrame([
        _long_row(0, "/nodeA", "cpu_pct_mean", 10.0),
        _long_row(0, "/nodeB", "cpu_pct_mean", 20.0),
        _long_row(0, "/nodeA", "rss_mb_mean", 100.0),
        _long_row(0, "/nodeA", "pub_count", 5.0),
        _long_row(1, "/nodeA", "cpu_pct_mean", 30.0),
    ])
    F = build_regime_features(long_df)
    # Fixed columns regardless of which nodes/metrics were observed.
    assert list(F.columns) == list(REGIME_FEATURES)
    assert list(F.index) == [0, 1]
    assert F.loc[0, "cpu_total"] == 30.0
    assert F.loc[0, "cpu_max"] == 20.0
    assert F.loc[0, "cpu_mad"] == 5.0  # median |x - median| of {10, 20}
    assert F.loc[1, "cpu_total"] == 30.0
    # Node count is itself a regime feature.
    assert F.loc[0, "n_active_nodes"] == 2.0
    assert F.loc[1, "n_active_nodes"] == 1.0
    # Absent metric = zero observed activity, never NaN.
    assert F.loc[0, "io_write_total"] == 0.0
    assert not F.isna().any().any()


def _two_regime_features(n_per=60, sep=10.0, cols=4, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(0.0, 1.0, size=(n_per, cols))
    b = rng.normal(sep, 1.0, size=(n_per, cols))
    return pd.DataFrame(
        np.vstack([a, b]), columns=[f"f{i}" for i in range(cols)]
    )


@pytest.fixture
def fitted_gate():
    F = _two_regime_features()
    gate = RegimeGate(k_range=(2, 5), min_duration=3, seed=0).fit(F)
    return gate, F


def test_bic_selects_two_regimes(fitted_gate):
    gate, F = fitted_gate
    assert gate.k_ == 2
    assert min(gate.bics_, key=gate.bics_.get) == 2
    labels, _, rejected, posterior = gate.assign(F, reject=False)
    # Correct, pure assignment of the two well-separated clusters.
    assert len(set(labels[:60])) == 1
    assert len(set(labels[60:])) == 1
    assert labels[0] != labels[-1]
    assert posterior.min() > 0.99
    # In-distribution training points are essentially never rejected.
    assert rejected.mean() < 0.05


def test_hysteresis_prevents_flapping(fitted_gate):
    gate, F = fitted_gate
    labels, _, _, _ = gate.assign(F, reject=False)
    la, lb = int(labels[0]), int(labels[-1])

    a_rows = [F.iloc[[i]] for i in range(10)]           # regime A
    blip = F.iloc[[60]]                                  # single B window
    a_again = [F.iloc[[i]] for i in range(10, 15)]
    b_rows = [F.iloc[[i]] for i in range(61, 67)]        # sustained B

    gate.reset_stream()
    for row in a_rows:
        assert gate.update(row)["regime"] == la
    # A single boundary blip must NOT switch the regime (min_duration=3).
    rec = gate.update(blip)
    assert rec["raw"] == lb
    assert rec["regime"] == la
    assert not rec["switched"]
    for row in a_again:
        assert gate.update(row)["regime"] == la
    # A sustained B run switches exactly once, after min_duration windows.
    recs = [gate.update(row) for row in b_rows]
    assert [r["regime"] for r in recs] == [la, la, lb, lb, lb, lb]
    assert [r["switched"] for r in recs] == [False, False, True, False, False, False]
    assert gate.current_regime == lb


def test_third_regime_is_rejected_to_unknown(fitted_gate):
    gate, F = fitted_gate
    rng = np.random.default_rng(1)
    novel = pd.DataFrame(
        rng.normal(30.0, 1.0, size=(10, F.shape[1])), columns=F.columns
    )
    labels, nll, rejected, _ = gate.assign(novel, reject=True)
    assert (labels == UNKNOWN).all()
    assert rejected.all()
    # Streaming: UNKNOWN goes through the same hysteresis and keeps a
    # persistence counter.
    gate.reset_stream()
    for i in range(5):
        assert gate.update(F.iloc[[i]])["regime"] != UNKNOWN
    recs = [gate.update(novel.iloc[[i]]) for i in range(len(novel))]
    assert [r["unknown_streak"] for r in recs] == list(range(1, 11))
    assert recs[1]["regime"] != UNKNOWN   # not yet: hysteresis
    assert recs[2]["regime"] == UNKNOWN   # accepted after min_duration=3
    assert recs[-1]["regime"] == UNKNOWN
