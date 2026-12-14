"""
Tests for the per-node Mahalanobis model (maha_node).

Synthetic data: per node, m1/m2/m3 are driven by one latent factor
(corr(m1, m2) ~ -1) and m4 is independent. The injected anomaly keeps every
marginal inside the training band but flips the m1/m2 correlation, so only
a multivariate model can catch it. A "/ghost" node absent from training
exercises the population-pooled fallback.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ros2_anomaly.detectors.broken_correlation.models import available_models, get_model

METRICS = ("m1", "m2", "m3", "m4")
NODES = ("/alpha", "/beta", "/gamma")
ANOM_NODE = "/beta"
ANOM_WINDOWS = (20, 21, 22, 23)
# Marginally in-band values with the m1/m2 correlation flipped (+, + instead
# of the trained +, - pattern).
ANOM_VALUES = {"m1": 1.5, "m2": 1.5, "m3": 0.75, "m4": 0.0}
N_TRAIN, N_TEST = 120, 30
MODEL = "mahalanobis_node_ledoit_wolf"


def make_meta(nodes=NODES) -> pd.DataFrame:
    keys = sorted(f"{n}::{m}" for n in nodes for m in METRICS)
    return pd.DataFrame(
        {
            "node_name": [k.split("::", 1)[0] for k in keys],
            "metric": [k.split("::", 1)[1] for k in keys],
        },
        index=pd.Index(keys, name="series_key"),
    )


def make_data(meta, n, rng, anomaly_windows=(), anomaly_node=ANOM_NODE, skip_nodes=()):
    pos = {k: i for i, k in enumerate(meta.index)}
    X = np.full((n, len(meta)), np.nan)
    for node in sorted(set(meta["node_name"])):
        if node in skip_nodes:
            continue
        latent = rng.normal(size=n)
        noise = rng.normal(size=(n, 3)) * 0.05
        X[:, pos[f"{node}::m1"]] = latent + noise[:, 0]
        X[:, pos[f"{node}::m2"]] = -latent + noise[:, 1]
        X[:, pos[f"{node}::m3"]] = 0.5 * latent + noise[:, 2]
        X[:, pos[f"{node}::m4"]] = rng.normal(size=n)
    for w in anomaly_windows:
        for m, v in ANOM_VALUES.items():
            X[w, pos[f"{anomaly_node}::{m}"]] = v
    return X


def _make_all():
    rng = np.random.default_rng(0)
    meta = make_meta()
    X_train = make_data(meta, N_TRAIN, rng)
    X_test = make_data(meta, N_TEST, rng, anomaly_windows=ANOM_WINDOWS)
    return meta, X_train, X_test


def test_registered():
    assert MODEL in available_models()


def test_detects_correlation_break():
    meta, X_train, X_test = _make_all()
    model = get_model(MODEL)
    model.fit(X_train, meta)
    # Sanity: the anomaly is marginally inside the training band per feature.
    pos = {k: i for i, k in enumerate(meta.index)}
    for m, v in ANOM_VALUES.items():
        assert abs(v) <= np.nanmax(np.abs(X_train[:, pos[f"{ANOM_NODE}::{m}"]]))
    s_train = model.score(X_train)
    s_test = model.score(X_test)
    anom = np.isin(np.arange(N_TEST), ANOM_WINDOWS)
    assert s_test[anom].min() > s_train.max()
    assert s_test[anom].min() > s_test[~anom].max()


def test_pooled_scores_unseen_node():
    nodes = NODES + ("/ghost",)
    rng = np.random.default_rng(0)
    meta = make_meta(nodes)
    # /ghost never appears in training (all-NaN columns).
    X_train = make_data(meta, N_TRAIN, rng, skip_nodes=("/ghost",))
    X_test = make_data(meta, N_TEST, rng)
    ghost_anom = (5, 6, 7)
    pos = {k: i for i, k in enumerate(meta.index)}
    for w in ghost_anom:
        for m in METRICS:
            X_test[w, pos[f"/ghost::{m}"]] = 6.0
    model = get_model(MODEL)
    model.fit(X_train, meta)
    s = model.score(X_test)
    mask = np.isin(np.arange(N_TEST), ghost_anom)
    # A node born anomalous must dominate the windows where it misbehaves.
    assert s[mask].min() > s[~mask].max()
    ns = model.node_scores(X_test)
    assert list(ns.columns) == sorted(nodes)
    for w in ghost_anom:
        assert ns.loc[w].idxmax() == "/ghost"


def test_nan_safety():
    meta, X_train, X_test = _make_all()
    rng = np.random.default_rng(1)
    gcols = [i for i, k in enumerate(meta.index) if k.startswith("/gamma::")]
    X_train = X_train.copy()
    hole = rng.random((N_TRAIN, len(gcols))) < 0.1
    blk = X_train[:, gcols]
    blk[hole] = np.nan
    X_train[:, gcols] = blk
    X_test = X_test.copy()
    X_test[5:9, gcols] = np.nan  # /gamma vanishes for a few windows
    model = get_model(MODEL)
    model.fit(X_train, meta)
    s = model.score(X_test)
    assert np.isfinite(s).all()
    c = model.contributions(X_test)
    assert np.isfinite(c).all()
    assert (c[5:9][:, gcols] == 0.0).all()  # absent node contributes nothing
    ns = model.node_scores(X_test)
    assert ns["/gamma"].iloc[5:9].isna().all()


def test_determinism():
    meta, X_train, X_test = _make_all()
    a = get_model(MODEL)
    b = get_model(MODEL)
    a.fit(X_train, meta)
    b.fit(X_train, meta)
    assert np.array_equal(a.score(X_test), b.score(X_test))
    assert np.array_equal(a.contributions(X_test), b.contributions(X_test))


def test_contributions_localize_anomalous_node():
    meta, X_train, X_test = _make_all()
    model = get_model(MODEL)
    model.fit(X_train, meta)
    contrib = model.contributions(X_test)
    assert contrib.shape == X_test.shape
    per_node = (
        pd.DataFrame(np.abs(contrib), columns=meta.index)
        .T.groupby(meta["node_name"]).sum().T
    )
    for w in ANOM_WINDOWS:
        assert per_node.iloc[w].idxmax() == ANOM_NODE


def test_aggregators():
    meta, X_train, X_test = _make_all()
    anom = np.isin(np.arange(N_TEST), ANOM_WINDOWS)
    for agg in ("mean", "topk_mean"):
        model = get_model(MODEL, aggregator=agg)
        model.fit(X_train, meta)
        s = model.score(X_test)
        assert np.isfinite(s).all()
        assert s[anom].min() > s[~anom].max()
    with pytest.raises(ValueError):
        get_model(MODEL, aggregator="bogus")


def test_save_load_roundtrip(tmp_path):
    meta, X_train, X_test = _make_all()
    model = get_model(MODEL)
    model.fit(X_train, meta)
    s1 = model.score(X_test)
    path = tmp_path / "mahalanobis_node_ledoit_wolf.pkl"
    model.save(path)
    fresh = get_model(MODEL)
    fresh.load(path)
    assert np.array_equal(fresh.score(X_test), s1)
