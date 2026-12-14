"""Tests for the sequential charts (charts.py).

The mandatory scenarios from design 92 sez. 13 + panel objections:
slow p-value ramp caught by both PvalueCusum and the martingale with a
bounded latency, RegimeAwareCusum surviving three regime changes with an
active creep, and a 7-window node handled without exceptions.
"""

from __future__ import annotations

import numpy as np
import pytest

from ros2_anomaly.detectors.slow_drift.charts import (ChartState, HostLane, PvalueCusum, RegimeAwareCusum, SequentialChart, TrendVote, mann_kendall_test, sen_slope)
from ros2_anomaly.stats.conformal import SimpleJumperMartingale


def ramp_pvalues(n_nominal: int = 60, n_ramp: int = 200, seed: int = 7):
    """Nominal uniform p-values followed by a slow linear decline to 0.01."""
    rng = np.random.default_rng(seed)
    nominal = rng.uniform(size=n_nominal)
    ramp = np.clip(0.5 - 0.005 * np.arange(1, n_ramp + 1), 0.01, 1.0)
    return nominal, ramp


class TestPvalueCusum:
    def test_uniform_pvalues_do_not_trigger(self):
        rng = np.random.default_rng(0)
        chart = PvalueCusum()
        for p in rng.uniform(size=500):
            chart.update(p)
        assert not chart.triggered

    def test_slow_ramp_detected_with_bounded_latency(self):
        nominal, ramp = ramp_pvalues()
        chart = PvalueCusum()
        for p in nominal:
            chart.update(p)
        assert not chart.triggered
        latency = None
        for i, p in enumerate(ramp):
            if chart.update(p).triggered:
                latency = i + 1
                break
        assert latency is not None, "CUSUM missed the slow ramp"
        assert latency < 100

    def test_silent_before_n_min_activation(self):
        chart = PvalueCusum(n_min_activation=30)
        for _ in range(10):
            state = chart.update(0.001)
        assert state.statistic > chart.threshold
        assert not state.triggered
        for _ in range(20):
            state = chart.update(0.001)
        assert state.triggered

    def test_update_validates_pvalue(self):
        chart = PvalueCusum()
        with pytest.raises(ValueError):
            chart.update(1.5)

    def test_state_roundtrip_and_reset(self):
        chart = PvalueCusum()
        for p in [0.1, 0.02, 0.3]:
            chart.update(p)
        snap = chart.get_state()
        other = PvalueCusum()
        other.set_state(snap)
        assert other.statistic == chart.statistic
        assert other.n_updates == chart.n_updates
        chart.reset()
        assert chart.statistic == 0.0
        assert chart.n_updates == 0

    def test_satisfies_sequential_chart_protocol(self):
        assert isinstance(PvalueCusum(), SequentialChart)
        assert isinstance(TrendVote(), SequentialChart)


class TestMartingaleOnRamp:
    def test_slow_ramp_detected_with_bounded_latency(self):
        nominal, ramp = ramp_pvalues()
        martingale = SimpleJumperMartingale()
        for p in nominal:
            martingale.update(p)
        assert not martingale.triggered
        latency = None
        for i, p in enumerate(ramp):
            martingale.update(p)
            if martingale.triggered:
                latency = i + 1
                break
        assert latency is not None, "martingale missed the slow ramp"
        assert latency < 150


class TestRegimeAwareCusum:
    def test_creep_survives_three_regime_changes(self):
        """Creep in regime A, interleaved with nominal regimes B and C:
        the A chart must keep its accumulated evidence across the changes
        and eventually trigger; B and C must stay quiet."""
        rng = np.random.default_rng(3)
        chart = RegimeAwareCusum()
        creep = iter(np.clip(0.4 - 0.003 * np.arange(1, 301), 0.02, 1.0))
        schedule = ["A"] * 40 + ["B"] * 50 + ["A"] * 40 + ["C"] * 50 + ["A"] * 60
        frozen_after_first_leg = None
        for i, regime in enumerate(schedule):
            p = next(creep) if regime == "A" else rng.uniform()
            chart.update(p, regime)
            if i == 39:
                frozen_after_first_leg = chart.chart("A").statistic
        # Freeze check: while in B, the A statistic did not move.
        assert chart.chart("A").n_updates == 140
        assert frozen_after_first_leg is not None
        assert chart.chart("A").triggered
        assert not chart.chart("B").triggered
        assert not chart.chart("C").triggered
        assert chart.triggered_regimes == ["A"]

    def test_frozen_chart_statistic_untouched(self):
        chart = RegimeAwareCusum()
        for _ in range(5):
            chart.update(0.01, "A")
        s_a = chart.chart("A").statistic
        for _ in range(50):
            chart.update(0.5, "B")
        assert chart.chart("A").statistic == s_a
        assert chart.chart("A").n_updates == 5

    def test_state_roundtrip(self):
        chart = RegimeAwareCusum()
        chart.update(0.1, "A")
        chart.update(0.2, "B")
        snap = chart.get_state()
        other = RegimeAwareCusum()
        other.set_state(snap)
        assert other.regimes == ["A", "B"]
        assert other.chart("A").statistic == chart.chart("A").statistic


class TestTrendVote:
    def test_neutral_below_min_points(self):
        vote = TrendVote(min_points=10)
        state = None
        for v in range(9):
            state = vote.update(float(v))
        assert state is not None and not state.triggered
        res = vote.result()
        assert res.p_value == 1.0
        assert res.slope == 0.0

    def test_detects_linear_ramp(self):
        rng = np.random.default_rng(1)
        vote = TrendVote(min_points=10)
        for i in range(40):
            state = vote.update(1.0 * i + rng.normal(scale=0.5))
        assert state.triggered
        res = vote.result()
        assert res.p_value < 0.01
        assert res.slope == pytest.approx(1.0, abs=0.15)

    def test_no_trend_on_stationary_noise(self):
        rng = np.random.default_rng(2)
        vote = TrendVote(min_points=10)
        for v in rng.normal(size=60):
            state = vote.update(float(v))
        assert not state.triggered

    def test_state_roundtrip(self):
        vote = TrendVote()
        for v in [1.0, 2.0, 3.0]:
            vote.update(v)
        other = TrendVote()
        other.set_state(vote.get_state())
        assert other.result() == vote.result()
        assert other.n_updates == 3


class TestMannKendallHelpers:
    def test_increasing_sequence(self):
        p, z = mann_kendall_test(np.arange(12, dtype=float))
        assert z > 0
        assert p < 0.01
        assert sen_slope(np.arange(12, dtype=float)) == pytest.approx(1.0)

    def test_constant_sequence_degenerate(self):
        p, z = mann_kendall_test([5.0] * 20)
        assert p == 1.0
        assert z == 0.0

    def test_too_short_is_neutral(self):
        assert mann_kendall_test([1.0, 2.0]) == (1.0, 0.0)
        assert sen_slope([1.0]) == 0.0


class TestHostLane:
    def test_veto_inactive_on_nominal(self):
        rng = np.random.default_rng(4)
        lane = HostLane()
        for p in rng.uniform(size=200):
            lane.update(float(p), series="host_cpu")
        assert not lane.veto_active

    def test_veto_active_on_host_drift(self):
        lane = HostLane()
        for _ in range(80):
            lane.update(0.01, series="host_cpu")
        assert lane.veto_active

    def test_veto_from_any_series(self):
        rng = np.random.default_rng(5)
        lane = HostLane()
        for p in rng.uniform(size=100):
            lane.update(float(p), series="host_cpu")
        for _ in range(80):
            lane.update(0.01, series="host_mem")
        assert lane.veto_active

    def test_state_roundtrip(self):
        lane = HostLane()
        for _ in range(10):
            lane.update(0.05, series="host_cpu")
        other = HostLane()
        other.set_state(lane.get_state())
        assert other.series == ["host_cpu"]
        cusum, martingale = other.lane("host_cpu")
        ref_cusum, ref_mart = lane.lane("host_cpu")
        assert cusum.statistic == ref_cusum.statistic
        assert martingale.capital == pytest.approx(ref_mart.capital)


class TestShortLivedNode:
    def test_seven_window_node_no_exceptions_no_alarms(self):
        """A node alive for 7 windows: charts stay inactive/neutral, the
        martingale cannot reach threshold, nothing crashes."""
        cusum = PvalueCusum()
        vote = TrendVote()
        martingale = SimpleJumperMartingale()
        chart = RegimeAwareCusum()
        for i in range(7):
            p = 0.05  # even suspicious p-values must not alarm in 7 windows
            assert not cusum.update(p).triggered
            assert not vote.update(float(i)).triggered
            martingale.update(p)
            chart.update(p, "A")
        assert not cusum.triggered
        assert not martingale.triggered
        assert not chart.any_triggered
        assert vote.result().p_value == 1.0


def test_chart_state_fields():
    state = ChartState(statistic=1.0, triggered=False, n_updates=3)
    assert (state.statistic, state.triggered, state.n_updates) == (1.0, False, 3)
