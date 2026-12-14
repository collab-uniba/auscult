"""Tests for ConformalL2: FPR guarantee, BY behaviour under the null,
detection of injected anomalies, SRR hygiene, regimes, any-change."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest

from ros2_anomaly.detectors.broken_correlation.geometry.conformal_wrapper import ConformalL2
from ros2_anomaly.detectors.broken_correlation.geometry.features import FeatureBuilder
from ros2_anomaly.detectors.broken_correlation.geometry.injection import inject_correlated_tail, inject_ramp, inject_spike
from ros2_anomaly.detectors.broken_correlation.geometry.scorers import NodeScorerBank

K_DERIVED = 8
ALPHA = 0.1


from _l2_testdata import make_wide_session


def build(n_train=400, seed=1):
    df = make_wide_session(n_windows=n_train, seed=seed)
    fb = FeatureBuilder(k_derived=K_DERIVED).fit(df)
    bank = NodeScorerBank(min_history=30)
    wrapper = ConformalL2(bank, alpha=ALPHA)
    wrapper.fit(fb.transform(df))
    return fb, wrapper


@pytest.fixture(scope="module")
def fitted():
    return build()


@pytest.fixture
def make_session_module():
    return make_wide_session


class TestNominalBehaviour:
    def test_fpr_below_twice_alpha(self, fitted, make_session_module):
        fb, wrapper = fitted
        nominal = make_session_module(n_windows=200, seed=99)
        out = wrapper.decide(fb.transform(nominal))
        # Skip the derived-feature warm-up windows of the batch.
        steady = out[out["window_id"] >= 2 * K_DERIVED]
        assert float(steady["flagged"].mean()) <= 2 * ALPHA

    def test_by_does_not_explode_under_null(self, fitted, make_session_module):
        fb, wrapper = fitted
        nominal = make_session_module(n_windows=200, seed=77)
        out = wrapper.decide(fb.transform(nominal))
        steady = out[out["window_id"] >= 2 * K_DERIVED]
        window_alarm_rate = float(steady.groupby("window_id")["flagged"].any().mean())
        assert window_alarm_rate <= 2 * ALPHA

    def test_pvalues_roughly_uniform(self, fitted, make_session_module):
        fb, wrapper = fitted
        nominal = make_session_module(n_windows=200, seed=55)
        out = wrapper.decide(fb.transform(nominal))
        steady = out[out["window_id"] >= 2 * K_DERIVED]
        assert 0.3 <= float(steady["pvalue"].median()) <= 0.75


class TestDetection:
    def test_spike_flagged_with_right_node(self, fitted, make_session_module):
        fb, wrapper = fitted
        probe = make_session_module(n_windows=200, seed=33)
        # rss (not cpu): a cpu spike would lift the shared workload
        # covariate and legitimately implicate every node.
        rigged, _ = inject_spike(
            probe, "/nav", "rss_mb_mean", windows=[150, 160], magnitude=100.0
        )
        out = wrapper.decide(fb.transform(rigged))
        hit = out[(out["window_id"] == 150) & (out["node_name"] == "/nav")]
        assert bool(hit["flagged"].iloc[0])
        assert hit["pvalue"].iloc[0] <= 0.02
        clean_row = out[(out["window_id"] == 150) & (out["node_name"] == "/ctrl")]
        assert not bool(clean_row["flagged"].iloc[0])

    def test_ramp_detected_within_latency_budget(self, fitted, make_session_module):
        fb, wrapper = fitted
        probe = make_session_module(n_windows=250, seed=44)
        start = 120
        rigged, _ = inject_ramp(
            probe, "/nav", "cpu_pct_mean", start_window=start, slope=1.0
        )
        out = wrapper.decide(fb.transform(rigged))
        nav = out[(out["node_name"] == "/nav") & (out["window_id"] >= start)]
        first_hit = nav[nav["flagged"]]["window_id"].min()
        assert first_hit - start <= 40

    def test_unseen_node_gets_pooled_score_and_global_pvalue(
        self, fitted, make_session_module
    ):
        fb, wrapper = fitted
        ghost = make_session_module(n_windows=30, nodes=("/ghost",), seed=21)
        out = wrapper.decide(fb.transform(ghost))
        assert (out["source"] == "pooled").all()
        assert (out["cal_source"] == "global").all()
        assert np.isfinite(out["pvalue"]).all()


class TestAnyChange:
    def test_constant_series_change_clamps_pvalue_to_floor(
        self, fitted, make_session_module
    ):
        fb, wrapper = fitted
        probe = make_session_module(n_windows=60, seed=11)
        sel = (probe["node_name"] == "/ctrl") & (probe["window_id"] == 40)
        probe.loc[sel, "num_threads_mean"] = 99.0  # constant series changes
        out = wrapper.decide(fb.transform(probe))
        row = out[(out["window_id"] == 40) & (out["node_name"] == "/ctrl")]
        floor = wrapper._node_cal["/ctrl"].resolution_floor
        assert float(row["pvalue"].iloc[0]) <= floor + 1e-12
        assert bool(row["flagged"].iloc[0])


class TestRefineCalibration:
    def test_correlated_tail_rows_excluded(self, make_session_module):
        df = make_session_module(n_windows=300, seed=13)
        rigged, gt = inject_correlated_tail(
            df,
            [("/nav", "cpu_pct_mean"), ("/nav", "rss_mb_mean"), ("/nav", "vol_ctx_per_s")],
            slope=2.0,
            tail_fraction=0.04,
        )
        fb = FeatureBuilder(k_derived=K_DERIVED).fit(df)
        wrapper = ConformalL2(NodeScorerBank(min_history=30), srr_top_q=0.08)
        feats = fb.transform(rigged).features
        keep = wrapper.refine_calibration(feats)

        windows = feats.index.get_level_values("window_id")
        nodes = feats.index.get_level_values("node_name")
        bad_windows = set(gt["window_id"])
        contaminated = np.asarray(
            [(w in bad_windows) and (n == "/nav") for w, n in zip(windows, nodes)]
        )
        dropped = ~keep
        # Most of the contaminated rows go; clean rows mostly stay.
        assert dropped[contaminated].mean() >= 0.5
        assert dropped[~contaminated].mean() <= 0.10

    def test_refine_skipped_when_subsets_too_small(self, make_session_module, caplog):
        df = make_session_module(n_windows=20, seed=14)
        fb = FeatureBuilder(k_derived=K_DERIVED).fit(df)
        wrapper = ConformalL2(NodeScorerBank(min_history=10))
        with caplog.at_level(logging.WARNING):
            keep = wrapper.refine_calibration(fb.transform(df).features)
        assert keep.all()
        assert any("SRR refine skipped" in r.message for r in caplog.records)


class TestRegimes:
    def _regime_labels(self, n_windows):
        return pd.Series(
            ["idle" if w % 2 == 0 else "nav" for w in range(n_windows)],
            index=range(n_windows),
        )

    def test_per_regime_active_with_enough_calibration(self, make_session_module):
        n = 900  # ~450 cal windows -> ~225 per regime >= 200
        df = make_session_module(n_windows=n, seed=15, nodes=("/ctrl", "/nav"))
        fb = FeatureBuilder(k_derived=5).fit(df)
        wrapper = ConformalL2(NodeScorerBank(min_history=30))
        wrapper.fit(fb.transform(df), regime_labels=self._regime_labels(n))
        assert ("/nav", "idle") in wrapper._regime_cal
        out = wrapper.decide(
            fb.transform(make_session_module(n_windows=40, seed=16, nodes=("/ctrl", "/nav"))),
            regime_labels=self._regime_labels(40),
        )
        assert out["cal_source"].str.startswith("regime:").all()

    def test_fallback_to_global_when_regime_calibration_small(
        self, make_session_module, caplog
    ):
        n = 200  # ~100 cal windows -> ~50 per regime < 200
        df = make_session_module(n_windows=n, seed=17, nodes=("/ctrl", "/nav"))
        fb = FeatureBuilder(k_derived=5).fit(df)
        wrapper = ConformalL2(NodeScorerBank(min_history=30))
        with caplog.at_level(logging.INFO):
            wrapper.fit(fb.transform(df), regime_labels=self._regime_labels(n))
        assert not wrapper._regime_cal
        assert any("regime calibration fallback" in r.message for r in caplog.records)
        out = wrapper.decide(
            fb.transform(make_session_module(n_windows=40, seed=18, nodes=("/ctrl", "/nav"))),
            regime_labels=self._regime_labels(40),
        )
        assert (out["cal_source"] == "node").all()


class TestValidation:
    def test_bad_alpha_raises(self):
        with pytest.raises(ValueError):
            ConformalL2(NodeScorerBank(), alpha=1.5)

    def test_decide_before_fit_raises(self, make_session_module):
        df = make_session_module(n_windows=20, seed=19)
        fb = FeatureBuilder(k_derived=5).fit(df)
        wrapper = ConformalL2(NodeScorerBank())
        with pytest.raises(RuntimeError):
            wrapper.decide(fb.transform(df))
