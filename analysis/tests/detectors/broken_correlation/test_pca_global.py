"""Tests for the pca_whole_window window model on synthetic data.

Correlation anomaly: the 8 features form 4 strongly correlated pairs
(f_{2i+1} tracks f_{2i}); anomalous test windows keep both marginals of the
first pair in band (|x| <= 1.6) but flip the sign of the relationship, so
only the correlation structure breaks. The pair structure gives PCA a clear
signal/noise eigen-gap, as in real normalized node metrics.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ros2_anomaly.detectors.broken_correlation.models import get_model

D = 8
N_TRAIN = 120
N_TEST = 40
ANOM = np.arange(25, 33)


def _meta(d: int = D) -> pd.DataFrame:
    keys = [f"/node{i}::cpu_pct_mean" for i in range(d)]
    return pd.DataFrame(
        {"node_name": [f"/node{i}" for i in range(d)], "metric": "cpu_pct_mean"},
        index=pd.Index(keys, name="series_key"),
    )


def _corr_data(seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)

    def block(n: int) -> np.ndarray:
        z = rng.standard_normal((n, D))
        for i in range(0, D, 2):
            z[:, i + 1] = z[:, i] + 0.05 * rng.standard_normal(n)
        return z

    x_train, x_test = block(N_TRAIN), block(N_TEST)
    signs = rng.choice([-1.0, 1.0], size=ANOM.size)
    x_test[ANOM, 0] = signs * rng.uniform(0.8, 1.6, size=ANOM.size)
    x_test[ANOM, 1] = -x_test[ANOM, 0]  # marginal in band, correlation flipped
    return x_train, x_test


def _fitted(x_train: np.ndarray):
    model = get_model("pca_whole_window")
    model.fit(x_train, _meta())
    return model


def test_detects_correlation_anomaly():
    x_train, x_test = _corr_data()
    s = _fitted(x_train).score(x_test)
    nominal = np.setdiff1d(np.arange(N_TEST), ANOM)
    assert s[ANOM].min() > s[nominal].max()


def test_nan_safety():
    x_train, x_test = _corr_data()
    x_train[::7, 3] = np.nan          # scattered training NaN
    # A whole node's series never observed (harness keeps them as NaN in
    # both matrices when the series has no training median).
    x_train[:, 6:8] = np.nan
    x_test[:, 6:8] = np.nan
    x_test[5, 2] = np.nan             # scattered test NaN
    x_test[6, :] = np.nan             # fully missing window
    model = _fitted(x_train)
    s = model.score(x_test)
    assert np.isfinite(s).all()
    # A fully missing window is imputed to "nominal", not flagged.
    nominal = np.setdiff1d(np.arange(N_TEST), ANOM)
    assert s[6] <= s[nominal].max()
    assert s[ANOM].min() > s[nominal].max()  # detection survives the NaNs


def test_determinism():
    x_train, x_test = _corr_data()
    s1 = _fitted(x_train).score(x_test)
    s2 = _fitted(x_train).score(x_test)
    np.testing.assert_array_equal(s1, s2)


def test_contributions_point_at_broken_features():
    x_train, x_test = _corr_data()
    model = _fitted(x_train)
    c = model.contributions(x_test)
    assert c.shape == x_test.shape
    top = np.argmax(np.abs(c[ANOM]), axis=1)
    assert set(top.tolist()) <= {0, 1}


def test_save_load_roundtrip(tmp_path):
    x_train, x_test = _corr_data()
    model = _fitted(x_train)
    path = tmp_path / "pca_whole_window.json"
    model.save(path)
    fresh = get_model("pca_whole_window")
    fresh.load(path)
    np.testing.assert_allclose(fresh.score(x_test), model.score(x_test))
