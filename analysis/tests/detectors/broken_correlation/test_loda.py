"""Tests for the loda window model on synthetic data.

Correlation anomaly: nominal windows lie on a 1-factor manifold (every
feature tracks a shared latent factor, as node metrics track load).
Anomalous windows keep every marginal in band (|x| <= 2) but decouple the
features from the factor, so only the joint structure breaks. Projections
whose weights nearly cancel along the manifold have narrow trained
histograms and blow up on off-manifold windows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ros2_anomaly.detectors.broken_correlation.models import get_model

D = 6
N_TRAIN = 150
N_TEST = 40
ANOM = np.arange(25, 33)


def _meta(d: int = D) -> pd.DataFrame:
    keys = [f"/node{i}::cpu_pct_mean" for i in range(d)]
    return pd.DataFrame(
        {"node_name": [f"/node{i}" for i in range(d)], "metric": "cpu_pct_mean"},
        index=pd.Index(keys, name="series_key"),
    )


def _blocks(rng) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Training on the full manifold; nominal test windows in its dense
    region (|factor| <= 1). Returns (x_train, x_test, test_factor)."""
    a_tr = rng.standard_normal(N_TRAIN)
    x_train = a_tr[:, None] + 0.05 * rng.standard_normal((N_TRAIN, D))
    a_te = np.clip(rng.standard_normal(N_TEST), -1.0, 1.0)
    x_test = a_te[:, None] + 0.05 * rng.standard_normal((N_TEST, D))
    return x_train, x_test, a_te


def _factor_data(seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """Anomalous windows: every feature drawn independently in band
    (+-[1, 2] with random signs), completely off-manifold."""
    rng = np.random.default_rng(seed)
    x_train, x_test, _ = _blocks(rng)
    signs = rng.choice([-1.0, 1.0], size=(ANOM.size, D))
    x_test[ANOM] = signs * rng.uniform(1.0, 2.0, size=(ANOM.size, D))
    return x_train, x_test


def _partial_decouple_data(seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """Anomalous windows: only features 0 and 1 decouple from the factor."""
    rng = np.random.default_rng(seed)
    x_train, x_test, a_te = _blocks(rng)
    for f in (0, 1):
        x_test[ANOM, f] = -np.sign(a_te[ANOM]) * rng.uniform(
            1.0, 2.0, size=ANOM.size
        )
    return x_train, x_test


def _fitted(x_train: np.ndarray, **kwargs):
    model = get_model("loda", **kwargs)
    model.fit(x_train, _meta())
    return model


def test_detects_correlation_anomaly():
    x_train, x_test = _factor_data()
    s = _fitted(x_train).score(x_test)
    nominal = np.setdiff1d(np.arange(N_TEST), ANOM)
    assert s[ANOM].min() > s[nominal].max()


def test_nan_masks_projections_touching_missing_features():
    # The distinctive LODA property: a missing feature removes exactly the
    # projections that need it, so an anomaly hidden behind a NaN is unseen.
    rng = np.random.default_rng(3)
    x_train = rng.standard_normal((N_TRAIN, D))
    model = _fitted(x_train)

    nominal = rng.standard_normal((20, D))
    s_nominal = model.score(nominal)

    row_anom = nominal[:1].copy()
    row_anom[0, 0] = 50.0            # gross anomaly on feature 0
    row_masked = row_anom.copy()
    row_masked[0, 0] = np.nan        # same window, feature 0 unobserved
    s_anom = model.score(row_anom)[0]
    s_masked = model.score(row_masked)[0]

    assert s_anom > s_nominal.max()
    assert s_masked < s_anom
    assert s_masked <= s_nominal.max()  # looks nominal without the feature
    assert np.isfinite(s_masked)

    all_nan = np.full((1, D), np.nan)
    assert model.score(all_nan)[0] == 0.0


def test_determinism():
    x_train, x_test = _factor_data()
    s1 = _fitted(x_train, seed=0).score(x_test)
    s2 = _fitted(x_train, seed=0).score(x_test)
    np.testing.assert_array_equal(s1, s2)


def test_contributions_point_at_decoupled_features():
    x_train, x_test = _partial_decouple_data()
    model = _fitted(x_train)
    c = model.contributions(x_test)
    assert c.shape == x_test.shape
    assert (c >= 0.0).all()  # one-tailed t statistics, clipped at 0
    # Aggregated over the anomalous windows (as the harness aggregates for
    # localization), the two decoupled features dominate.
    agg = c[ANOM].sum(axis=0)
    assert set(np.argsort(agg)[-2:].tolist()) == {0, 1}


def test_save_load_roundtrip(tmp_path):
    x_train, x_test = _factor_data()
    model = _fitted(x_train)
    path = tmp_path / "loda.json"
    model.save(path)
    fresh = get_model("loda")
    fresh.load(path)
    np.testing.assert_allclose(fresh.score(x_test), model.score(x_test))
