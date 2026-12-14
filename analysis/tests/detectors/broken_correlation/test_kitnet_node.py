"""
Tests for the kitnet_node model on synthetic correlated data.

Data recipe: each node has 4 metrics driven by one latent signal s
(m1=s, m2=s, m3=-s, m4=0.5*s plus small noise), so nominal windows live on
a 1-D manifold inside each node's 4-D space. The correlation anomaly keeps
every metric inside its marginal training band but flips the couplings,
which only a multivariate model can flag.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ros2_anomaly.detectors.broken_correlation.models import get_model

NODES = ("/nodeA", "/nodeB", "/nodeC")
METRICS = ("m1", "m2", "m3", "m4")
N_CLEAN, N_ANOM = 30, 10


def _meta(nodes=NODES) -> pd.DataFrame:
    keys = sorted(f"{nd}::{m}" for nd in nodes for m in METRICS)
    return pd.DataFrame(
        {
            "node_name": [k.split("::")[0] for k in keys],
            "metric": [k.split("::")[1] for k in keys],
        },
        index=pd.Index(keys, name="series_key"),
    )


def _node_block(s: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Metric columns m1..m4 (sorted order) from one latent signal s."""
    n = s.shape[0]
    noise = 0.05 * rng.standard_normal((n, 4))
    return np.column_stack([s, s, -s, 0.5 * s]) + noise


def _make_train(n=120, seed=7, nodes=NODES) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.hstack([
        _node_block(rng.uniform(-1, 1, n), rng) for _ in sorted(nodes)
    ])


def _make_test(seed=11):
    """N_CLEAN nominal windows then N_ANOM windows where /nodeB's metrics
    stay inside their marginal bands but the sign couplings are flipped."""
    rng = np.random.default_rng(seed)
    n = N_CLEAN + N_ANOM
    blocks = {nd: _node_block(rng.uniform(-1, 1, n), rng) for nd in sorted(NODES)}
    sb = rng.uniform(0.7, 1.0, N_ANOM)
    B = blocks["/nodeB"]
    B[N_CLEAN:, 0] = sb          # m1 ~ +s (nominal-looking)
    B[N_CLEAN:, 1] = -sb         # m2 should be +s -> broken
    B[N_CLEAN:, 2] = sb          # m3 should be -s -> broken
    B[N_CLEAN:, 3] = -0.5 * sb   # m4 should be +0.5s -> broken
    X = np.hstack([blocks[nd] for nd in sorted(NODES)])
    y = np.zeros(n, dtype=int)
    y[N_CLEAN:] = 1
    return X, y


@pytest.fixture(scope="module")
def fitted():
    model = get_model("kitnet_node")
    model.fit(_make_train(), _meta())
    X_test, y = _make_test()
    return model, X_test, y


def test_detects_correlation_anomaly(fitted):
    model, X_test, y = fitted
    scores = model.score(X_test)
    assert scores.shape == (len(y),)
    assert scores[y == 1].min() > scores[y == 0].max()


def test_node_scores_point_at_broken_node(fitted):
    model, X_test, y = fitted
    ns = model.node_scores(X_test)
    assert list(ns.columns) == sorted(NODES)
    assert (ns.loc[y == 1].idxmax(axis=1) == "/nodeB").all()


def test_contributions_localize_broken_node(fitted):
    model, X_test, y = fitted
    meta = _meta()
    contrib = model.contributions(X_test)
    assert contrib.shape == (len(y), len(meta))
    assert np.isfinite(contrib).all()
    assert (contrib >= 0).all()
    per_node = (
        pd.DataFrame(contrib, columns=meta.index)
        .T.groupby(meta["node_name"]).sum().T
    )
    anom = per_node.loc[np.flatnonzero(y == 1)]
    assert (anom["/nodeB"] > anom["/nodeA"]).all()
    assert (anom["/nodeB"] > anom["/nodeC"]).all()


def test_mahalanobis_output_mode():
    model = get_model("kitnet_node", output_mode="mahalanobis")
    model.fit(_make_train(), _meta())
    X_test, y = _make_test()
    scores = model.score(X_test)
    assert scores[y == 1].min() > scores[y == 0].max()


def test_nan_safety():
    meta = _meta()
    rng = np.random.default_rng(42)
    X_train = _make_train()
    # ~10% missing cells, one dead all-NaN series, one fully absent window.
    X_train[rng.random(X_train.shape) < 0.10] = np.nan
    dead = meta.index.get_loc("/nodeC::m4")
    X_train[:, dead] = np.nan
    X_test, _ = _make_test()
    X_test[rng.random(X_test.shape) < 0.10] = np.nan
    node_a = np.flatnonzero(meta["node_name"] == "/nodeA")
    X_test[0, node_a] = np.nan  # /nodeA inactive in window 0

    model = get_model("kitnet_node")
    model.fit(X_train, meta)
    scores = model.score(X_test)
    contrib = model.contributions(X_test)
    ns = model.node_scores(X_test)
    assert np.isfinite(scores).all()
    assert np.isfinite(contrib).all()
    assert np.isnan(ns.loc[0, "/nodeA"])  # inactive node -> NaN score
    assert (contrib[0, node_a] == 0).all()  # inactive node -> no contribution


def test_unseen_node_scored_by_pooled_ae():
    """The benchmark's anomalous node exists only in the test session: its
    columns are all-NaN at fit time, and when it appears born-anomalous the
    pooled scorer must push the window score up and localize it."""
    nodes = NODES + ("/nodeD",)
    meta = _meta(nodes)
    d_cols = np.flatnonzero(meta["node_name"] == "/nodeD")
    keep = np.flatnonzero(meta["node_name"] != "/nodeD")

    X_train = np.full((120, len(meta)), np.nan)
    X_train[:, keep] = _make_train()

    rng = np.random.default_rng(5)
    n = N_CLEAN + N_ANOM
    X_test = np.full((n, len(meta)), np.nan)
    X_test[:, keep] = np.hstack([
        _node_block(rng.uniform(-1, 1, n), rng) for _ in sorted(NODES)
    ])
    # /nodeD is absent for N_CLEAN windows, then born anomalous: far off the
    # population manifold (m3 should oppose m1, and magnitudes are extreme).
    X_test[N_CLEAN:, d_cols] = 3.0

    model = get_model("kitnet_node")
    model.fit(X_train, meta)
    scores = model.score(X_test)
    assert scores[N_CLEAN:].min() > scores[:N_CLEAN].max()

    ns = model.node_scores(X_test)
    assert ns["/nodeD"].iloc[:N_CLEAN].isna().all()
    assert (ns.iloc[N_CLEAN:].idxmax(axis=1) == "/nodeD").all()

    contrib = model.contributions(X_test)
    per_node = (
        pd.DataFrame(contrib, columns=meta.index)
        .T.groupby(meta["node_name"]).sum().T
    )
    anom = per_node.iloc[N_CLEAN:]
    assert (anom["/nodeD"] > anom[list(NODES)].max(axis=1)).all()


def test_determinism():
    X_train, meta = _make_train(), _meta()
    X_test, _ = _make_test()
    runs = []
    for _ in range(2):
        model = get_model("kitnet_node")
        model.fit(X_train, meta)
        runs.append(model.score(X_test))
    assert np.array_equal(runs[0], runs[1])


def test_save_load_roundtrip(tmp_path, fitted):
    model, X_test, _ = fitted
    path = tmp_path / "kitnet_node.json"
    model.save(path)
    restored = get_model("kitnet_node")
    restored.load(path)
    assert np.array_equal(model.score(X_test), restored.score(X_test))
    assert np.array_equal(
        model.contributions(X_test), restored.contributions(X_test)
    )
