"""Tests for data loading, matrix construction, and imputation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ros2_anomaly.detectors.broken_correlation.data import (GATING_COLUMNS, build_matrix, impute, load_aggregated, load_gating)

A = "/n1::cpu_pct_mean"
B = "/n1::rss_mb_mean"
C = "/n2::cpu_pct_mean"
E = "/n2::cb_mean_us"


def _row(w, node, metric, value, is_clean=1, violations=0):
    return {
        "window_id": w,
        "series_key": f"{node}::{metric}",
        "node_name": node,
        "metric": metric,
        "value": value,
        "is_clean": is_clean,
        "violations_count": violations,
    }


@pytest.fixture
def long_df() -> pd.DataFrame:
    """
    Windows 0..9 with series that are born, die, and drop out:
      A: alive 0..9, gap at 4-5 (2 windows, inside life)
      B: born at 3 (alive 3..9)
      C: dies at 5 (alive 0..5)
      E: alive 0..9, gap at 2-4 (3 windows, longer than ffill limit)
    """
    rows = []
    for w in range(10):
        if w not in (4, 5):
            rows.append(_row(w, "/n1", "cpu_pct_mean", 10.0 + w))
        if w >= 3:
            rows.append(_row(w, "/n1", "rss_mb_mean", 100.0 + w))
        if w <= 5:
            rows.append(_row(w, "/n2", "cpu_pct_mean", 20.0 + w))
        if w not in (2, 3, 4):
            rows.append(_row(w, "/n2", "cb_mean_us", 5.0 + w))
    return pd.DataFrame(rows)


TRAIN_MEDIANS = {A: 15.0, B: 105.0, C: 22.0, E: 8.0}


def test_build_matrix_shape_and_presence(long_df):
    m = build_matrix(long_df)
    assert m.values.shape == (10, 4)
    assert list(m.values.index) == list(range(10))
    assert set(m.values.columns) == {A, B, C, E}

    assert np.isnan(m.values.loc[4, A])
    assert not m.presence.loc[4, A]
    assert m.presence.loc[3, A]
    assert not m.presence.loc[0, B]  # before birth
    assert m.presence.loc[3, B]
    assert not m.presence.loc[6, C]  # after death

    assert m.series_meta.loc[A, "node_name"] == "/n1"
    assert m.series_meta.loc[E, "metric"] == "cb_mean_us"
    assert list(m.series_meta.index) == list(m.values.columns)


def test_build_matrix_clean_only(long_df):
    df = long_df.copy()
    dirty = (df["series_key"] == A) & (df["window_id"] == 0)
    df.loc[dirty, "is_clean"] = 0

    m_all = build_matrix(df, clean_only=False)
    assert m_all.values.loc[0, A] == 10.0

    m_clean = build_matrix(df, clean_only=True)
    assert np.isnan(m_clean.values.loc[0, A])
    assert not m_clean.presence.loc[0, A]


def test_per_node(long_df):
    m = build_matrix(long_df)
    per_node = dict(m.per_node())
    assert set(per_node) == {"/n1", "/n2"}
    assert set(per_node["/n1"].columns) == {A, B}
    assert set(per_node["/n2"].columns) == {C, E}


def test_impute_policy(long_df):
    m = build_matrix(long_df)
    imputed, unseen = impute(m, TRAIN_MEDIANS)

    assert unseen == []
    assert not imputed.values.isna().any().any()

    # Gap of 2 inside life -> forward-filled from window 3.
    assert imputed.values.loc[4, A] == 13.0
    assert imputed.values.loc[5, A] == 13.0
    # Gap of 3: only the first 2 windows are ffilled, the rest gets the median.
    assert imputed.values.loc[2, E] == 6.0
    assert imputed.values.loc[3, E] == 6.0
    assert imputed.values.loc[4, E] == 8.0
    # Before birth -> training median, not ffill.
    assert (imputed.values.loc[:2, B] == 105.0).all()
    # After death -> training median, NOT the last observed value (25.0).
    assert (imputed.values.loc[6:, C] == 22.0).all()
    # Presence still records what was actually observed.
    assert not imputed.presence.loc[4, A]


def test_impute_unseen_series_left_untouched(long_df):
    m = build_matrix(long_df)
    medians = {k: v for k, v in TRAIN_MEDIANS.items() if k != C}
    imputed, unseen = impute(m, medians)

    assert unseen == [C]
    # Observed values kept, holes NOT filled.
    assert imputed.values.loc[5, C] == 25.0
    assert imputed.values.loc[6:, C].isna().all()
    # The seen series are still imputed normally.
    assert not imputed.values[[A, B, E]].isna().any().any()


def test_impute_series_absent_from_test(long_df):
    """A series in training but absent from this matrix -> full median fill."""
    m = build_matrix(long_df)
    extra = "/n3::pub_count"
    m.values[extra] = np.nan
    m.presence[extra] = False
    imputed, unseen = impute(m, {**TRAIN_MEDIANS, extra: 3.0})
    assert unseen == []
    assert (imputed.values[extra] == 3.0).all()


def test_load_gating_validates_columns(tmp_path):
    good = pd.DataFrame([_row(0, "/n1", "cpu_pct_mean", 1.0)])
    good_path = tmp_path / "gating.csv"
    good.to_csv(good_path, index=False)
    df = load_gating(good_path)
    assert list(df.columns) == GATING_COLUMNS

    bad = good.drop(columns=["value"])
    bad_path = tmp_path / "gating_bad.csv"
    bad.to_csv(bad_path, index=False)
    with pytest.raises(ValueError, match="value"):
        load_gating(bad_path)


def test_load_aggregated_wide_to_long(tmp_path):
    session = tmp_path / "session_x"
    session.mkdir()

    def _wide(window_ids):
        rows = []
        for w in window_ids:
            for i, node in enumerate(("/x", "/y")):
                rows.append({
                    "window_start": f"t{w}", "window_end": f"t{w + 1}",
                    "window_id": w, "node_name": node, "pid": 100 + i,
                    "cpu_pct_mean": 10.0 * (i + 1) + w,
                    "global_cpu_pct": 6.5,  # not in the allowlist
                })
        return pd.DataFrame(rows)

    _wide(range(5, 8)).to_csv(session / "aggregated_000.csv", index=False)
    _wide(range(8, 10)).to_csv(session / "aggregated_001.csv", index=False)

    df = load_aggregated(session)
    assert list(df.columns) == GATING_COLUMNS
    # Only the allowlisted metric survives.
    assert set(df["metric"]) == {"cpu_pct_mean"}
    # window_id renormalized from 5..9 to 0..4.
    assert df["window_id"].min() == 0
    assert df["window_id"].max() == 4
    assert len(df) == 5 * 2
    assert (df["is_clean"] == 1).all()
    assert (df["violations_count"] == 0).all()
    assert set(df["series_key"]) == {"/x::cpu_pct_mean", "/y::cpu_pct_mean"}


def test_load_aggregated_drops_nan_values(tmp_path):
    session = tmp_path / "session_nan"
    session.mkdir()
    df = pd.DataFrame([
        {"window_id": 0, "node_name": "/x", "pid": 1, "cpu_pct_mean": 1.0},
        {"window_id": 1, "node_name": "/x", "pid": 1, "cpu_pct_mean": np.nan},
    ])
    df.to_csv(session / "aggregated_000.csv", index=False)
    out = load_aggregated(session)
    assert list(out["window_id"]) == [0]
