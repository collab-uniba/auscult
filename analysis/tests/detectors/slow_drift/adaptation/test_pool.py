"""RegimePool: small-regime merge, routing, unknown best-case, challenger."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ros2_anomaly.detectors.slow_drift.adaptation.pool import RegimePool

NODES = ("/nodeA", "/nodeB")
METRICS = ("cpu_pct_mean", "rss_mb_mean", "cb_mean_us")
KEYS = [f"{n}::{m}" for n in NODES for m in METRICS]
BASE = np.array([10.0, 100.0, 50.0, 12.0, 120.0, 60.0])


def _series_meta() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "node_name": [k.split("::")[0] for k in KEYS],
            "metric": [k.split("::")[1] for k in KEYS],
        },
        index=pd.Index(KEYS, name="series_key"),
    )


def _windows(rng, n, level=0.0):
    X = BASE + level + rng.normal(0.0, 1.0, size=(n, len(KEYS)))
    return pd.DataFrame(X, columns=KEYS)


def test_small_regime_is_merged_into_nearest(tmp_path):
    rng = np.random.default_rng(0)
    X = pd.concat([_windows(rng, 80, 0.0), _windows(rng, 5, 50.0)], ignore_index=True)
    regimes = np.array([0] * 80 + [1] * 5)
    pool = RegimePool(model_name="pca_whole_window", min_windows=30).fit(
        X, _series_meta(), regimes
    )
    # Regime 1 (5 windows < 30) merged into the only surviving regime.
    assert list(pool.members_) == [0]
    assert pool.member_of_ == {0: 0, 1: 0}
    assert pool.merged_ == [(1, 0)]
    assert pool.members_[0].n_train == 85
    # Windows still labelled 1 route to the merged member, not to UNKNOWN.
    out = pool.score(X.iloc[[0, 84]], np.array([0, 1]))
    assert list(out["member"]) == [0, 0]
    assert not out["unknown"].any()


@pytest.fixture
def two_regime_pool():
    rng = np.random.default_rng(0)
    X = pd.concat([_windows(rng, 60, 0.0), _windows(rng, 60, 50.0)], ignore_index=True)
    regimes = np.array([0] * 60 + [1] * 60)
    pool = RegimePool(model_name="pca_whole_window", min_windows=30).fit(
        X, _series_meta(), regimes
    )
    return pool, X


def test_routing_and_unknown_best_case(two_regime_pool):
    pool, X = two_regime_pool
    assert sorted(pool.members_) == [0, 1]
    rows = X.iloc[[0, 60, 1]]
    out = pool.score(rows, np.array([0, 1, -1]))
    # Known regimes route to their own member.
    assert list(out["member"][:2]) == [0, 1]
    assert not out["unknown"][:2].any()
    assert out["threshold"].iloc[0] == pool.members_[0].threshold
    # UNKNOWN window: scored by all champions, best case (min margin) kept.
    unk = out.iloc[2]
    assert bool(unk["unknown"])
    assert np.isfinite(unk["score"])
    # A level-0 window is best explained by the regime-0 member.
    assert int(unk["member"]) == 0


def test_challenger_fit_and_explicit_promotion(two_regime_pool):
    pool, _ = two_regime_pool
    rng = np.random.default_rng(1)
    buffer_rows = _windows(rng, 35, 100.0)
    cid = pool.fit_challenger(buffer_rows)
    assert cid == 2
    assert pool.challengers_[cid].is_challenger
    # Challengers do NOT participate in routing before promotion.
    out = pool.score(buffer_rows.iloc[[0]], np.array([5]))
    assert bool(out["unknown"].iloc[0])
    assert int(out["member"].iloc[0]) in (0, 1)
    # Promotion is explicit.
    pool.promote_challenger(cid, regime_label=5)
    assert cid in pool.members_ and cid not in pool.challengers_
    assert pool.member_of_[5] == cid
    out = pool.score(buffer_rows.iloc[[0]], np.array([5]))
    assert int(out["member"].iloc[0]) == cid
    assert not bool(out["unknown"].iloc[0])


def test_recalibrate_updates_scaler_and_threshold(two_regime_pool):
    pool, _ = two_regime_pool
    member = pool.members_[0]
    old_thr = member.threshold
    old_shift = dict(member.normalizer.shift_)
    rng = np.random.default_rng(2)
    drifted = _windows(rng, 40, 5.0)  # slow level drift of the same regime
    new_thr = pool.recalibrate(0, drifted)
    assert member.threshold == new_thr
    assert np.isfinite(new_thr)
    # Scaler statistics were refitted on the drifted windows.
    key = KEYS[0]
    assert member.normalizer.shift_[key] != old_shift[key]
    assert member.normalizer.shift_[key] > old_shift[key]
    # Threshold recomputed on the recalibration windows.
    assert new_thr != old_thr
