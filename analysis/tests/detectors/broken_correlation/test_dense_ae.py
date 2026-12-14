"""
Tests for the dense autoencoder model (models/dense_ae.py).

Synthetic data lives on a low-dimensional linear manifold (features are
correlated through a shared latent). The anomaly of interest keeps every
feature marginally in band but breaks the correlation (independent draws),
which a reconstruction model must catch while per-series checks cannot.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

from ros2_anomaly.detectors.broken_correlation.models.dense_ae import DenseAEModel
from ros2_anomaly.detectors.broken_correlation.models.registry import available_models

NODES = ("/a", "/b", "/c")
METRICS = ("m0", "m1", "m2", "m3")


def _meta(nodes=NODES, metrics=METRICS) -> pd.DataFrame:
    keys = [f"{n}::{m}" for n in nodes for m in metrics]
    return pd.DataFrame(
        {
            "node_name": [k.split("::")[0] for k in keys],
            "metric": [k.split("::")[1] for k in keys],
        },
        index=pd.Index(keys, name="series_key"),
    )


def _anom_amplitude(v, stds):
    """Displacement along v capped at 2 marginal stds per feature (in band)."""
    return min(
        2.0 * float(np.median(stds)),
        float(np.min(2.0 * stds / np.maximum(np.abs(v), 1e-12))),
    )


def _null_direction(W, rng, stds, k=64):
    """Unit vector orthogonal to the row space of W (off the data manifold).

    Among k random null-space candidates, keep the one allowing the largest
    in-band amplitude, so no single weak feature strangles the displacement.
    """
    Q, _ = np.linalg.qr(W.T)
    best_v, best_amp = None, -1.0
    for _ in range(k):
        v = stds * rng.normal(size=W.shape[1])
        v -= Q @ (Q.T @ v)
        norm = np.linalg.norm(v)
        if norm < 1e-9:
            continue
        v /= norm
        amp = _anom_amplitude(v, stds)
        if amp > best_amp:
            best_amp, best_v = amp, v
    return best_v


def _correlated(seed=1, n_train=120, n_nom=40, n_anom=6, d=12):
    """Correlated nominal data + broken-correlation anomalies (in-band marginals).

    Anomalies are displaced along a direction orthogonal to the latent
    subspace: every feature stays within ~2 marginal stds, but the joint
    correlation structure is broken by construction.
    """
    rng = np.random.default_rng(seed)
    W = rng.normal(size=(2, d))

    def draw(n):
        return rng.normal(size=(n, 2)) @ W + 0.05 * rng.normal(size=(n, d))

    X_train, X_nom = draw(n_train), draw(n_nom)
    stds = X_train.std(axis=0)
    v = _null_direction(W, rng, stds)
    X_anom = 0.3 * draw(n_anom) + _anom_amplitude(v, stds) * v
    return X_train, X_nom, X_anom


def _pooled_block(rng, V, n_windows):
    """Per-node metric block: metric vectors on a shared 1-d latent manifold."""
    u = rng.normal(size=(n_windows, V.shape[0]))
    return u @ V + 0.05 * rng.normal(size=(n_windows, V.shape[1]))


def test_registered():
    assert "dense_autoencoder" in available_models()


def test_detects_correlation_anomaly():
    X_train, X_nom, X_anom = _correlated()
    model = DenseAEModel(seed=0)
    model.fit(X_train, _meta())
    s_nom = model.score(X_nom)
    s_anom = model.score(X_anom)
    assert s_anom.min() > s_nom.max()


def test_nan_safety():
    X_train, X_nom, X_anom = _correlated(seed=2)
    rng = np.random.default_rng(3)
    X_train[rng.random(X_train.shape) < 0.1] = np.nan
    X_test = np.vstack([X_nom, X_anom])
    X_test[rng.random(X_test.shape) < 0.1] = np.nan

    model = DenseAEModel(seed=0)
    model.fit(X_train, _meta())
    s = model.score(X_test)
    c = model.contributions(X_test)
    assert np.isfinite(s).all()
    assert np.isfinite(c).all()
    assert c.shape == X_test.shape
    # NaN holes must not hide the broken-correlation windows. Masking removes
    # part of the anomaly signal, so compare medians, not extremes.
    assert np.median(s[len(X_nom):]) > np.percentile(s[: len(X_nom)], 90)


def test_determinism():
    X_train, X_nom, X_anom = _correlated()
    X_test = np.vstack([X_nom, X_anom])
    scores = []
    for _ in range(2):
        model = DenseAEModel(seed=0)
        model.fit(X_train, _meta())
        scores.append(model.score(X_test))
    np.testing.assert_array_equal(scores[0], scores[1])


def test_contributions_localize_spiked_feature():
    X_train, X_nom, _ = _correlated()
    model = DenseAEModel(seed=0)
    model.fit(X_train, _meta())
    X_spiked = X_nom.copy()
    X_spiked[:, 3] += 4.0
    c = model.contributions(X_spiked)
    assert c.shape == X_spiked.shape
    assert (c >= 0).all()
    assert (np.argmax(c, axis=1) == 3).all()


def test_pooled_scores_unseen_anomalous_node():
    """A node that exists only in test and is born anomalous must score high."""
    rng = np.random.default_rng(4)
    V = rng.normal(size=(1, len(METRICS)))
    X_train = np.hstack([_pooled_block(rng, V, 100) for _ in NODES])
    # bottleneck=1 matches the 1-d latent of the synthetic metric manifold.
    model = DenseAEModel(mode="pooled", bottleneck=1, seed=0)
    model.fit(X_train, _meta())

    nodes_test = NODES + ("/d",)
    n_test = 40
    blocks = [_pooled_block(rng, V, n_test) for _ in nodes_test]
    metric_stds = X_train[:, : len(METRICS)].std(axis=0)
    v = _null_direction(V, rng, metric_stds)
    amp = _anom_amplitude(v, metric_stds)
    anom_windows = np.arange(25, 33)
    for w in anom_windows:
        # In-band marginals, correlation with the metric manifold broken.
        blocks[-1][w] = 0.3 * blocks[-1][w] + amp * v
    X_test = np.hstack(blocks)

    z = model.score_nodes(X_test, _meta(nodes_test))
    assert list(z.columns) == sorted(nodes_test)
    z_d = z["/d"].to_numpy()
    nom_windows = np.setdiff1d(np.arange(n_test), anom_windows)
    assert z_d[anom_windows].min() > 5.0
    assert z_d[anom_windows].min() > z_d[nom_windows].max()
    # /d is the top-scoring node in every anomalous window.
    d_col = list(z.columns).index("/d")
    assert (z.to_numpy()[anom_windows].argmax(axis=1) == d_col).all()


def test_pooled_protocol_score_and_contributions():
    """score()/contributions() on train-aligned columns flag the broken node."""
    rng = np.random.default_rng(5)
    V = rng.normal(size=(1, len(METRICS)))
    X_train = np.hstack([_pooled_block(rng, V, 100) for _ in NODES])
    meta = _meta()
    model = DenseAEModel(mode="pooled", bottleneck=1, seed=0)
    model.fit(X_train, meta)

    n_test = 30
    blocks = [_pooled_block(rng, V, n_test) for _ in NODES]
    metric_stds = X_train[:, : len(METRICS)].std(axis=0)
    v = _null_direction(V, rng, metric_stds)
    amp = _anom_amplitude(v, metric_stds)
    anom_windows = np.arange(10, 16)
    b_idx = NODES.index("/b")
    for w in anom_windows:
        blocks[b_idx][w] = 0.3 * blocks[b_idx][w] + amp * v
    X_test = np.hstack(blocks)

    s = model.score(X_test)
    nom_windows = np.setdiff1d(np.arange(n_test), anom_windows)
    assert s[anom_windows].min() > s[nom_windows].max()
    c = model.contributions(X_test)
    per_node = pd.DataFrame(c, columns=meta.index).T.groupby(meta["node_name"]).sum().T
    assert (per_node.iloc[anom_windows].idxmax(axis=1) == "/b").all()


def test_small_train_degrades_and_roundtrips(tmp_path, caplog):
    X_train, X_nom, X_anom = _correlated(n_train=20)
    X_test = np.vstack([X_nom, X_anom])
    with caplog.at_level(logging.WARNING):
        model = DenseAEModel(seed=0)
        model.fit(X_train, _meta())
    assert model.dims_["bottleneck"] == 2
    assert any("degrading bottleneck" in r.message for r in caplog.records)
    s = model.score(X_test)
    assert np.isfinite(s).all()

    path = tmp_path / "dense_autoencoder.pt"
    model.save(path)
    fresh = DenseAEModel()
    fresh.load(path)
    np.testing.assert_allclose(fresh.score(X_test), s, rtol=0, atol=1e-6)
