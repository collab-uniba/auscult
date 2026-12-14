"""Tests for the ecod_control window model on synthetic data.

ecod_control is the correlation-BLIND diagnostic control: it must catch
marginal-tail anomalies (here an "anomalous node" pushing 4 of its metrics
deep into their marginal tails) and must NOT cleanly separate a pure
correlation break (marginals in band, relationship flipped).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ros2_anomaly.detectors.broken_correlation.models import get_model

D = 8
N_TRAIN = 120
N_TEST = 40
ANOM = np.arange(25, 33)
SHIFTED = (2, 3, 4, 5)  # features pushed into the tail in anomalous windows


def _meta(d: int = D) -> pd.DataFrame:
    keys = [f"/node{i}::cpu_pct_mean" for i in range(d)]
    return pd.DataFrame(
        {"node_name": [f"/node{i}" for i in range(d)], "metric": "cpu_pct_mean"},
        index=pd.Index(keys, name="series_key"),
    )


def _marginal_data(seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """Anomalous windows push the SHIFTED features far into the tails;
    nominal test windows stay within +-2 sigma."""
    rng = np.random.default_rng(seed)
    x_train = rng.standard_normal((N_TRAIN, D))
    x_test = np.clip(rng.standard_normal((N_TEST, D)), -2.0, 2.0)
    for f in SHIFTED:
        x_test[ANOM, f] = 6.0
    return x_train, x_test


def _corr_data(seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """Pure correlation anomaly: marginals in band, relationship flipped."""
    rng = np.random.default_rng(seed)

    def block(n: int) -> np.ndarray:
        z = rng.standard_normal((n, D))
        z[:, 1] = z[:, 0] + 0.05 * rng.standard_normal(n)
        return z

    x_train, x_test = block(N_TRAIN), block(N_TEST)
    signs = rng.choice([-1.0, 1.0], size=ANOM.size)
    x_test[ANOM, 0] = signs * rng.uniform(0.8, 1.6, size=ANOM.size)
    x_test[ANOM, 1] = -x_test[ANOM, 0]
    return x_train, x_test


def _fitted(x_train: np.ndarray):
    model = get_model("ecod_simplified")
    model.fit(x_train, _meta())
    return model


def test_detects_marginal_tail_anomaly():
    x_train, x_test = _marginal_data()
    s = _fitted(x_train).score(x_test)
    nominal = np.setdiff1d(np.arange(N_TEST), ANOM)
    assert s[ANOM].min() > s[nominal].max()


def test_blind_to_pure_correlation_anomaly():
    # The diagnostic contract: a correlation break with in-band marginals
    # must NOT be cleanly separated by this model.
    x_train, x_test = _corr_data()
    s = _fitted(x_train).score(x_test)
    nominal = np.setdiff1d(np.arange(N_TEST), ANOM)
    assert s[ANOM].min() < s[nominal].max()


def test_nan_safety_and_renormalization():
    x_train, x_test = _marginal_data()
    x_train[::5, 2] = np.nan
    model = _fitted(x_train)

    row = x_test[:1].copy()
    masked = row.copy()
    masked[0, 4:] = np.nan
    s_masked = model.score(masked)
    assert np.isfinite(s_masked).all()
    # Valid terms are rescaled by d / n_valid: with half the features
    # missing, the score is exactly twice the sum of the remaining terms.
    terms = model.contributions(masked)
    assert s_masked[0] == pytest.approx(terms[0, :4].sum() * 2.0)

    all_nan = np.full((1, D), np.nan)
    assert model.score(all_nan)[0] == 0.0


def test_determinism():
    x_train, x_test = _marginal_data()
    s1 = _fitted(x_train).score(x_test)
    s2 = _fitted(x_train).score(x_test)
    np.testing.assert_array_equal(s1, s2)


def test_contributions_point_at_shifted_features():
    x_train, x_test = _marginal_data()
    model = _fitted(x_train)
    c = model.contributions(x_test)
    assert c.shape == x_test.shape
    top = np.argmax(c[ANOM], axis=1)
    assert set(top.tolist()) <= set(SHIFTED)
    # Aggregated over the anomalous windows, the 4 shifted features dominate.
    agg = c[ANOM].sum(axis=0)
    assert set(np.argsort(agg)[-4:].tolist()) == set(SHIFTED)


def test_save_load_roundtrip(tmp_path):
    x_train, x_test = _marginal_data()
    model = _fitted(x_train)
    path = tmp_path / "ecod_simplified.json"
    model.save(path)
    fresh = get_model("ecod_simplified")
    fresh.load(path)
    np.testing.assert_allclose(fresh.score(x_test), model.score(x_test))
