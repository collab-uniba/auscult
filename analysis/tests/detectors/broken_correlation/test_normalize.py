"""Tests for the robust per-series normalizer."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ros2_anomaly.detectors.broken_correlation.normalize import RobustNormalizer

CPU = "/n::cpu_pct_mean"       # linear
CB = "/n::cb_mean_us"          # heavy-tail family -> log1p
CONST = "/n::cpu_pct_max"      # constant
IQR0 = "/n::rss_mb_mean"       # IQR = 0 but nonzero spread


@pytest.fixture
def train() -> pd.DataFrame:
    return pd.DataFrame({
        CPU: [10.0, 11.0, 12.0, 13.0, 100.0],
        CB: [10.0, 100.0, 1000.0, 10000.0, 100000.0],
        CONST: [5.0] * 5,
        IQR0: [1.0, 1.0, 1.0, 1.0, 10.0],
    })


def test_constant_series_is_zero_on_training(train):
    z = RobustNormalizer().fit_transform(train)
    assert (z[CONST] == 0.0).all()


def test_median_maps_to_zero(train):
    z = RobustNormalizer().fit_transform(train)
    assert z.loc[2, CPU] == 0.0          # 12.0 is the median
    assert z.loc[2, CB] == 0.0           # median in log space


def test_log1p_applied_to_heavy_tail_family(train):
    norm = RobustNormalizer().fit(train)
    assert norm.log1p_[CB] is True
    assert norm.log1p_[CPU] is False
    # In log space the 100000 sample stays moderate; without log1p the same
    # robust scaling would put it thousands of IQRs out.
    z = norm.transform(train)
    assert abs(z.loc[4, CB]) < 10.0
    assert z.loc[4, CPU] > 40.0


def test_iqr_zero_falls_back_to_max_abs_deviation(train):
    norm = RobustNormalizer().fit(train)
    assert norm.scale_[IQR0] == pytest.approx(9.0)  # max|x - median|
    z = norm.transform(train)
    assert z.loc[4, IQR0] == pytest.approx(1.0)


def test_nan_stays_nan(train):
    x = train.copy()
    x.loc[1, CPU] = np.nan
    norm = RobustNormalizer().fit(x)
    z = norm.transform(x)
    assert np.isnan(z.loc[1, CPU])
    assert not z.drop(index=1).isna().any().any()


def test_transform_unknown_column_raises(train):
    norm = RobustNormalizer().fit(train)
    with pytest.raises(ValueError, match="not seen at fit time"):
        norm.transform(pd.DataFrame({"/other::pub_count": [1.0]}))


def test_dict_round_trip(train):
    norm = RobustNormalizer().fit(train)
    clone = RobustNormalizer.from_dict(norm.to_dict())
    pd.testing.assert_frame_equal(norm.transform(train), clone.transform(train))
