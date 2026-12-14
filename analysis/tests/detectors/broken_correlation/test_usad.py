"""
Tests for the USAD model (models/usad.py).

Same synthetic setup as test_dense_ae: correlated nominal data on a linear
manifold, anomalies with in-band marginals but broken correlation. Extra
USAD-specific coverage: the adversarial_epochs=0 ablation and the automatic
fallback to phase-1 weights when the adversarial min-max game diverges.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

from ros2_anomaly.detectors.broken_correlation.models.registry import available_models
from ros2_anomaly.detectors.broken_correlation.models.usad import USADModel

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


def test_registered():
    assert "usad" in available_models()


# bottleneck=2 matches the 2-d latent of the synthetic manifold, and 20
# adversarial epochs keep the min-max game in its useful regime: with the
# default 50 on ~120 windows the game degrades the score separation (the
# small-data fragility documented in the module docstring).
DETECT_KWARGS = {"bottleneck": 2, "adversarial_epochs": 20}


def test_detects_correlation_anomaly():
    X_train, X_nom, X_anom = _correlated()
    model = USADModel(seed=0, **DETECT_KWARGS)
    model.fit(X_train, _meta())
    assert not model.adversarial_diverged_
    s_nom = model.score(X_nom)
    s_anom = model.score(X_anom)
    assert s_anom.min() > s_nom.max()


def test_ablation_no_adversarial_detects():
    """adversarial_epochs=0 degrades to a two-headed dense AE and still works."""
    X_train, X_nom, X_anom = _correlated()
    model = USADModel(seed=0, bottleneck=2, adversarial_epochs=0)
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

    model = USADModel(seed=0, **DETECT_KWARGS)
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
        model = USADModel(seed=0)
        model.fit(X_train, _meta())
        scores.append(model.score(X_test))
    np.testing.assert_array_equal(scores[0], scores[1])


def test_contributions_localize_spiked_feature():
    X_train, X_nom, _ = _correlated()
    model = USADModel(seed=0, **DETECT_KWARGS)
    model.fit(X_train, _meta())
    X_spiked = X_nom.copy()
    X_spiked[:, 3] += 4.0
    c = model.contributions(X_spiked)
    assert c.shape == X_spiked.shape
    assert (c >= 0).all()
    assert (np.argmax(c, axis=1) == 3).all()


def test_adversarial_divergence_falls_back(caplog):
    """A diverging min-max game must not poison the model (research finding:
    with ~100 training windows the adversarial phase is fragile)."""
    X_train, X_nom, X_anom = _correlated()
    with caplog.at_level(logging.WARNING):
        model = USADModel(
            seed=0, bottleneck=2, adversarial_epochs=8, adversarial_lr=1e12
        )
        model.fit(X_train, _meta())
    assert model.adversarial_diverged_
    assert any("diverged" in r.message for r in caplog.records)
    s_nom = model.score(X_nom)
    s_anom = model.score(X_anom)
    assert np.isfinite(s_nom).all() and np.isfinite(s_anom).all()
    # Phase-1 weights were restored: detection still works.
    assert s_anom.min() > s_nom.max()


def test_pooled_scores_unseen_anomalous_node():
    """Population-pooled mode scores a test-only node born anomalous."""
    rng = np.random.default_rng(4)
    V = rng.normal(size=(1, len(METRICS)))

    def block(n):
        u = rng.normal(size=(n, V.shape[0]))
        return u @ V + 0.05 * rng.normal(size=(n, V.shape[1]))

    X_train = np.hstack([block(100) for _ in NODES])
    # bottleneck=1 matches the 1-d latent of the synthetic metric manifold.
    model = USADModel(mode="pooled", bottleneck=1, adversarial_epochs=20, seed=0)
    model.fit(X_train, _meta())

    nodes_test = NODES + ("/d",)
    n_test = 40
    blocks = [block(n_test) for _ in nodes_test]
    metric_stds = X_train[:, : len(METRICS)].std(axis=0)
    v = _null_direction(V, rng, metric_stds)
    amp = _anom_amplitude(v, metric_stds)
    anom_windows = np.arange(25, 33)
    for w in anom_windows:
        blocks[-1][w] = 0.3 * blocks[-1][w] + amp * v
    X_test = np.hstack(blocks)

    z = model.score_nodes(X_test, _meta(nodes_test))
    z_d = z["/d"].to_numpy()
    nom_windows = np.setdiff1d(np.arange(n_test), anom_windows)
    assert z_d[anom_windows].min() > 5.0
    assert z_d[anom_windows].min() > z_d[nom_windows].max()
