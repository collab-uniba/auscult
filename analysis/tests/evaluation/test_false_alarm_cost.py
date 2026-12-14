"""Tests of the false-alarm cost and of the calibration of the operating point.

DECLARED TOLERANCES, used below and chosen on 17 October 2026.

1. On the calibration data the threshold must NEVER exceed the target, and must not sit below it by more than one false alarm, i.e. 360/n alarms/hour. It is not a statistical tolerance but an arithmetic one: false alarms are integers, the target is not, and the remainder of the division is all there.

2. On new data drawn from the same distribution the tolerance is binomial: the number of false alarms must stay within 4 standard deviations of the expected value. 4 and not 3 because these tests run at every commit and one in 370 failing by itself would be noise in the check. The seed is fixed, so the margin only serves not to tie the test to a numpy version.
"""

from __future__ import annotations

import numpy as np
import pytest

from ros2_anomaly.evaluation.false_alarm_cost import (ALPHA_DECLARED_COMPLIANCE, TARGET_ALARMS_PER_HOUR_PER_NODE, WINDOWS_PER_HOUR, compare_declared_measured, false_alarm_cost, calibrate_threshold_for_alarms_per_hour)

SEED = 20261017


def _clean(n_windows: int, n_nodes: int = 1):
    """Clean table: n_windows by n_nodes, all labels 0."""
    windows = np.repeat(np.arange(n_windows), n_nodes)
    nodes = np.tile([f"/node_{j}" for j in range(n_nodes)], n_windows)
    labels = np.zeros(n_windows * n_nodes, dtype=int)
    return windows, nodes, labels


class TestConversion:
    def test_ten_second_window_gives_360_windows_per_hour(self):
        assert WINDOWS_PER_HOUR == 360.0

    def test_one_false_alarm_every_360_windows_is_one_alarm_per_hour(self):
        # Fake detector at a known rate: fires on one window out of 360.
        windows, nodes, labels = _clean(3600)
        scores = np.where(np.arange(3600) % 360 == 0, 1.0, 0.0)
        c = false_alarm_cost(windows, nodes, labels, scores, threshold=0.5)
        assert c.n_false_rows == 10
        assert c.false_rate_per_row == pytest.approx(10 / 3600)
        assert c.alarms_per_hour_per_node == pytest.approx(1.0)

    def test_per_window_rate_alone_does_not_tell_the_cost(self):
        # The 0.01 per window that looks small is 3.6 alarms/hour per node.
        windows, nodes, labels = _clean(1000)
        scores = np.where(np.arange(1000) % 100 == 0, 1.0, 0.0)
        c = false_alarm_cost(windows, nodes, labels, scores, threshold=0.5)
        assert c.false_rate_per_window == pytest.approx(0.01)
        assert c.alarms_per_hour_per_node == pytest.approx(3.6)


class TestTheTwoOutputs:
    def test_window_and_row_diverge_with_several_nodes(self):
        # Two nodes, 100 windows. Node 0 fires in windows 0..9, node 1 in the
        # same ones: 10 false windows out of 100, but 20 false rows out of 200.
        windows, nodes, labels = _clean(100, n_nodes=2)
        scores = np.where(windows < 10, 1.0, 0.0)
        c = false_alarm_cost(windows, nodes, labels, scores, threshold=0.5)
        assert c.n_false_windows == 10
        assert c.false_rate_per_window == pytest.approx(0.10)
        assert c.n_false_rows == 20
        assert c.false_rate_per_row == pytest.approx(0.10)
        # Per node the cost is the same, but the stack receives twice as much.
        assert c.alarms_per_hour_per_node == pytest.approx(36.0)
        assert c.alarms_per_hour_stack == pytest.approx(72.0)

    def test_a_single_misbehaving_node_does_not_vanish_in_the_mean(self):
        windows, nodes, labels = _clean(100, n_nodes=10)
        # Only /nodo_3 fires, and it always fires.
        scores = np.where(nodes == "/node_3", 1.0, 0.0)
        c = false_alarm_cost(windows, nodes, labels, scores, threshold=0.5)
        assert c.alarms_per_hour_per_node == pytest.approx(36.0)
        assert c.worst_node == "/node_3"
        assert c.worst_node_alarms_per_hour == pytest.approx(360.0)
        assert c.worst_node_n_rows == 100

    def test_window_dirty_on_one_node_leaves_entirely(self):
        windows, nodes, labels = _clean(10, n_nodes=3)
        labels = labels.copy()
        labels[windows == 4] = [1, 0, 0]  # a single faulty node
        scores = np.ones(windows.size)  # everything fires
        c = false_alarm_cost(windows, nodes, labels, scores, threshold=0.5)
        assert c.n_windows == 10
        assert c.n_clean_windows == 9
        assert c.n_fault_windows == 1
        assert c.n_clean_rows == 27
        assert c.n_rows_excluded_fault_windows == 3
        # The 3 alarms in the faulty window are false alarms charged to nobody.
        assert c.n_false_rows == 27

    def test_without_clean_windows_the_rates_are_none_not_zero(self):
        windows = np.array([0, 0, 1, 1])
        nodes = np.array(["/a", "/b", "/a", "/b"])
        labels = np.array([1, 0, 1, 0])
        c = false_alarm_cost(windows, nodes, labels, np.ones(4), threshold=0.5)
        assert c.n_clean_windows == 0
        assert c.false_rate_per_window is None
        assert c.alarms_per_hour_per_node is None


class TestThresholdDirection:
    def test_a_tie_fires(self):
        windows, nodes, labels = _clean(4)
        c = false_alarm_cost(windows, nodes, labels, [1.0, 2.0, 3.0, 4.0], threshold=3.0)
        assert c.n_false_rows == 2  # 3.0 and 4.0


class TestCalibration:
    def test_random_detector_10000_windows_target_one_alarm_per_hour(self):
        rng = np.random.default_rng(SEED)
        scores = rng.uniform(0.0, 1.0, size=10_000)
        t = calibrate_threshold_for_alarms_per_hour(scores, target_alarms_per_hour=1.0)
        assert t.target_reached
        assert t.n_false_allowed == 27  # floor(1/360 * 10000)
        assert t.n_false_calibration == 27
        # Tolerance 1: never above the target, never below by more than one false alarm.
        assert t.calibration_alarms_per_hour <= 1.0
        assert 1.0 - t.calibration_alarms_per_hour <= t.alarms_per_hour_quantum
        assert t.alarms_per_hour_quantum == pytest.approx(0.036)
        # The number that is reported.
        assert t.threshold == pytest.approx(0.9974148, abs=1e-7)
        assert t.calibration_alarms_per_hour == pytest.approx(0.972)

    def test_calibrated_threshold_holds_on_new_data(self):
        # Calibration and verification on different samples of the same
        # distribution, which is the only way the reported number is not the
        # one that was imposed.
        rng = np.random.default_rng(SEED)
        calibration = rng.uniform(0.0, 1.0, size=10_000)
        verification = rng.uniform(0.0, 1.0, size=10_000)
        t = calibrate_threshold_for_alarms_per_hour(calibration, target_alarms_per_hour=1.0)
        windows, nodes, labels = _clean(10_000)
        c = false_alarm_cost(windows, nodes, labels, verification, threshold=t.threshold)
        expected = (1.0 - t.threshold) * 10_000
        sigma = np.sqrt(expected)
        # Tolerance 2: within 4 binomial sigmas of the expected value.
        assert abs(c.n_false_rows - expected) <= 4 * sigma
        d = compare_declared_measured(1.0, c)
        assert d.meets_declared

    def test_different_targets_give_ordered_thresholds(self):
        rng = np.random.default_rng(SEED)
        scores = rng.uniform(0.0, 1.0, size=10_000)
        thresholds = [
            calibrate_threshold_for_alarms_per_hour(scores, b).threshold
            for b in (0.5, 1.0, 5.0, 20.0)
        ]
        assert thresholds == sorted(thresholds, reverse=True)

    def test_known_rate_detector_is_calibrated_exactly(self):
        # Scores 0..999: the target 36 alarms/hour allows 100 false alarms out of 1000.
        scores = np.arange(1000, dtype=float)
        t = calibrate_threshold_for_alarms_per_hour(scores, target_alarms_per_hour=36.0)
        assert t.n_false_allowed == 100
        assert t.n_false_calibration == 100
        assert t.calibration_alarms_per_hour == pytest.approx(36.0)

    def test_zero_target_raises_the_threshold_above_everything(self):
        scores = np.array([1.0, 2.0, 3.0])
        t = calibrate_threshold_for_alarms_per_hour(scores, target_alarms_per_hour=0.0)
        assert t.n_false_calibration == 0
        assert t.target_reached
        assert t.threshold > 3.0

    def test_no_calibration_on_nothing(self):
        with pytest.raises(ValueError, match="no calibration rows"):
            calibrate_threshold_for_alarms_per_hour(np.array([]), 1.0)


class TestUnreachableTarget:
    """The edge case: it is not an error, it is a result."""

    def test_binary_score_that_fires_too_much(self):
        # Already binary detector: it cannot go beyond 1.0, and on clean data
        # it says 1 in 5% of cases, i.e. 18 alarms/hour. The target is 1.
        rng = np.random.default_rng(SEED)
        scores = (rng.uniform(size=10_000) < 0.05).astype(float)
        t = calibrate_threshold_for_alarms_per_hour(scores, 1.0, max_threshold=1.0)
        assert t.target_reached is False
        assert t.threshold == 1.0
        assert t.calibration_alarms_per_hour > 1.0
        assert t.min_alarms_per_hour == pytest.approx(t.calibration_alarms_per_hour)
        assert "cannot" in t.reason and "declared level" in t.reason

    def test_infinite_scores_on_clean_data(self):
        scores = np.concatenate([np.arange(100, dtype=float), [np.inf, np.inf]])
        t = calibrate_threshold_for_alarms_per_hour(scores, target_alarms_per_hour=1.0)
        assert t.target_reached is False
        assert t.n_false_calibration == 2
        assert t.min_alarms_per_hour == pytest.approx(2 / 102 * 360)
        assert "+inf" in t.reason

    def test_ties_that_prevent_a_fine_step(self):
        # Half of the scores equal to the maximum: either they all fire or none does.
        scores = np.concatenate([np.full(50, 7.0), np.zeros(50)])
        t = calibrate_threshold_for_alarms_per_hour(scores, target_alarms_per_hour=36.0, max_threshold=7.0)
        assert t.n_false_allowed == 10
        assert t.target_reached is False
        assert t.n_false_calibration == 50

    def test_a_missed_target_raises_no_exception(self):
        scores = np.ones(100)
        t = calibrate_threshold_for_alarms_per_hour(scores, 1.0, max_threshold=1.0)
        assert isinstance(t.reason, str) and t.reason


class TestDeclaredAndMeasured:
    def test_reports_both_numbers(self):
        windows, nodes, labels = _clean(3600)
        scores = np.where(np.arange(3600) % 360 == 0, 1.0, 0.0)
        c = false_alarm_cost(windows, nodes, labels, scores, threshold=0.5)
        d = compare_declared_measured(1.0, c)
        assert d.declared_alarms_per_hour == 1.0
        assert d.measured_alarms_per_hour == pytest.approx(1.0)
        assert d.alarms_per_hour_gap == pytest.approx(0.0)
        assert d.measured_over_declared_ratio == pytest.approx(1.0)
        assert d.meets_declared

    def test_ten_times_the_declared_is_a_violation(self):
        windows, nodes, labels = _clean(3600)
        scores = np.where(np.arange(3600) % 36 == 0, 1.0, 0.0)
        c = false_alarm_cost(windows, nodes, labels, scores, threshold=0.5)
        d = compare_declared_measured(1.0, c)
        assert d.measured_alarms_per_hour == pytest.approx(10.0)
        assert d.meets_declared is False
        assert d.p_value < ALPHA_DECLARED_COMPLIANCE

    def test_a_gap_chance_explains_is_not_a_violation(self):
        # One false alarm more than expected on few rows: 2 against 1 expected.
        windows, nodes, labels = _clean(360)
        scores = np.zeros(360)
        scores[[0, 1]] = 1.0
        c = false_alarm_cost(windows, nodes, labels, scores, threshold=0.5)
        d = compare_declared_measured(1.0, c)
        assert d.measured_alarms_per_hour == pytest.approx(2.0)
        assert d.meets_declared
        assert d.p_value >= ALPHA_DECLARED_COMPLIANCE

    def test_without_clean_data_not_verified_does_not_mean_met(self):
        windows = np.array([0, 1])
        nodes = np.array(["/a", "/a"])
        c = false_alarm_cost(windows, nodes, [1, 1], [0.0, 0.0], threshold=0.5)
        d = compare_declared_measured(1.0, c)
        assert d.measured_alarms_per_hour is None
        assert d.meets_declared is False
        assert "not verified" in d.note


class TestHolesInTheData:
    def test_nan_rejected_instead_of_counted_as_clean(self):
        windows, nodes, labels = _clean(3)
        with pytest.raises(ValueError, match="NaN"):
            false_alarm_cost(windows, nodes, labels, [1.0, np.nan, 0.0], threshold=0.5)

    def test_different_lengths(self):
        with pytest.raises(ValueError, match="different lengths"):
            false_alarm_cost([0, 1], ["/a"], [0, 0], [0.0, 0.0], threshold=0.5)

    def test_non_binary_labels(self):
        with pytest.raises(ValueError, match="0/1"):
            false_alarm_cost([0, 1], ["/a", "/a"], [0, 2], [0.0, 0.0], threshold=0.5)


class TestProjectOperatingPoint:
    def test_declared_target_is_one_alarm_per_hour_per_node(self):
        assert TARGET_ALARMS_PER_HOUR_PER_NODE == 1.0


# ---------------------------------------------------------------------------
# ADVERSARIAL CHECK of 17 October 2026. Every test below comes from a case
# built to break the module, not from a case that was supposed to work.
# Where the test pins a wrong behaviour that was NOT fixed, the docstring says
# so: it serves to make it visible, not to approve it.
# ---------------------------------------------------------------------------


class TestNodesThatDoNotLiveTheWholeRun:
    """The ephemeral node. In the robot stack nodes are born and die."""

    def test_stack_is_counted_on_the_clock_not_by_multiplying_the_mean(self):
        # /lento lives 1000 windows and stays quiet, /effimero lives 10 and
        # always fires. The operator receives 10 alarms in 1000 clean windows,
        # i.e. 3.6 per hour. The per-node mean times the number of nodes gave 7.13.
        windows = np.concatenate([np.arange(1000), np.arange(10)])
        nodes = np.array(["/slow"] * 1000 + ["/ephemeral"] * 10)
        labels = np.zeros(1010, dtype=int)
        scores = np.concatenate([np.zeros(1000), np.ones(10)])
        c = false_alarm_cost(windows, nodes, labels, scores, threshold=0.5)
        assert c.n_clean_nodes == 2
        assert c.n_clean_windows == 1000
        assert c.alarms_per_hour_stack == pytest.approx(3.6)
        assert c.alarms_per_hour_stack != pytest.approx(c.alarms_per_hour_per_node * 2)

    def test_stack_stays_as_before_with_balanced_nodes(self):
        # The new count does not change the numbers already reported: when
        # every node is alive in every window the two ways of counting agree.
        windows, nodes, labels = _clean(100, n_nodes=2)
        scores = np.where(windows < 10, 1.0, 0.0)
        c = false_alarm_cost(windows, nodes, labels, scores, threshold=0.5)
        assert c.alarms_per_hour_stack == pytest.approx(c.alarms_per_hour_per_node * 2)
        assert c.alarms_per_hour_stack == pytest.approx(72.0)

    def test_a_single_row_node_steals_the_worst_title(self):
        # TRAP NOT FIXED, reported on 17 October 2026. The worst node is chosen
        # on the rate, without a minimum number of rows: a node seen in a
        # single window that fires there makes 360 alarms/hour and beats the
        # node that really produces the alarms. On the real data ephemeral
        # nodes exist, so this number is ALWAYS read together with
        # worst_node_n_rows.
        windows = np.concatenate([np.arange(1000), [0]])
        nodes = np.array(["/true_culprit"] * 1000 + ["/ephemeral"])
        labels = np.zeros(1001, dtype=int)
        scores = np.concatenate([np.ones(900), np.zeros(100), [1.0]])
        c = false_alarm_cost(windows, nodes, labels, scores, threshold=0.5)
        assert c.worst_node == "/ephemeral"
        assert c.worst_node_alarms_per_hour == pytest.approx(360.0)
        # The only defence the module offers today: the row count.
        assert c.worst_node_n_rows == 1


class TestOverlappingWindows:
    """The window count restarts from zero at every boot."""

    def test_two_boots_with_the_same_windows_do_not_pass(self):
        # Without the check the fault in window 0 of the second recording
        # removed window 0 of the first from the count, and the false alarm
        # that was there vanished: 0 false alarms instead of 1.
        windows = [0, 1, 2, 0, 1, 2]
        nodes = ["/a"] * 6
        labels = [0, 0, 0, 1, 0, 0]
        scores = [9.0, 0.0, 0.0, 9.0, 0.0, 0.0]
        with pytest.raises(ValueError, match="repeated"):
            false_alarm_cost(windows, nodes, labels, scores, threshold=0.5)

    def test_with_the_window_made_unique_the_false_alarm_returns(self):
        windows = ["b1_0", "b1_1", "b1_2", "b2_0", "b2_1", "b2_2"]
        nodes = ["/a"] * 6
        labels = [0, 0, 0, 1, 0, 0]
        scores = [9.0, 0.0, 0.0, 9.0, 0.0, 0.0]
        c = false_alarm_cost(windows, nodes, labels, scores, threshold=0.5)
        assert c.n_windows == 6
        assert c.n_clean_windows == 5
        assert c.n_false_rows == 1

    def test_the_same_row_twice_does_not_pass(self):
        with pytest.raises(ValueError, match="repeated"):
            false_alarm_cost([0, 0, 1], ["/a", "/a", "/a"], [0, 0, 0], [9.0, 9.0, 0.0], threshold=0.5)


class TestPoisonedParameters:
    """Numbers that are not numbers, passed where nobody checked them."""

    def test_nan_threshold_does_not_give_away_zero_false_alarms(self):
        windows, nodes, labels = _clean(10)
        with pytest.raises(ValueError, match="threshold NaN"):
            false_alarm_cost(windows, nodes, labels, np.arange(10.0), threshold=np.nan)

    def test_nan_max_threshold_does_not_vanish_silently(self):
        with pytest.raises(ValueError, match="max_threshold NaN"):
            calibrate_threshold_for_alarms_per_hour([1.0, 2.0, 3.0], 1.0, max_threshold=np.nan)

    def test_nan_windows_per_hour_in_the_cost(self):
        windows, nodes, labels = _clean(4)
        with pytest.raises(ValueError, match="windows_per_hour"):
            false_alarm_cost(windows, nodes, labels, np.ones(4), threshold=0.5, windows_per_hour=np.nan)

    def test_nan_windows_per_hour_in_the_calibration(self):
        with pytest.raises(ValueError, match="windows_per_hour"):
            calibrate_threshold_for_alarms_per_hour([1.0, 2.0], 1.0, windows_per_hour=np.nan)

    def test_infinite_target_has_its_own_message(self):
        with pytest.raises(ValueError, match="finite"):
            calibrate_threshold_for_alarms_per_hour([1.0, 2.0], np.inf)

    def test_half_label_does_not_become_clean(self):
        # 0.5 truncated to integer became 0, i.e. clean, without a word.
        with pytest.raises(ValueError, match="0/1"):
            false_alarm_cost([0, 1, 2], ["/a"] * 3, [0.0, 0.5, 0.9], [9.0, 9.0, 9.0], threshold=0.5)

    def test_nan_label_says_it_is_a_nan_label(self):
        with pytest.raises(ValueError, match="NaN labels"):
            false_alarm_cost([0, 1], ["/a"] * 2, [0.0, np.nan], [9.0, 9.0], threshold=0.5)


class TestEmptyAndMinimalTable:
    def test_empty_table_does_not_explode(self):
        c = false_alarm_cost([], [], [], [], threshold=0.5)
        assert c.n_rows == 0 and c.n_windows == 0
        assert c.false_rate_per_window is None
        assert c.alarms_per_hour_per_node is None
        assert c.alarms_per_hour_stack is None
        assert c.worst_node is None

    def test_a_single_row(self):
        c = false_alarm_cost([0], ["/a"], [0], [1.0], threshold=0.5)
        assert c.false_rate_per_window == pytest.approx(1.0)
        assert c.alarms_per_hour_per_node == pytest.approx(360.0)
        assert c.alarms_per_hour_stack == pytest.approx(360.0)
        t = calibrate_threshold_for_alarms_per_hour([5.0], 1.0)
        assert t.n_false_allowed == 0 and t.n_false_calibration == 0
        assert t.alarms_per_hour_quantum == pytest.approx(360.0)


class TestTheRandomCase:
    """A metric that rewards chance is broken. This one does not reward it,
    but does not tell it apart from nothing either: it must be reported only
    together with the power."""

    def test_calibrated_random_and_mute_both_pass(self):
        rng = np.random.default_rng(SEED)
        scores = rng.uniform(size=7200)
        t = calibrate_threshold_for_alarms_per_hour(scores, 1.0)
        windows, nodes, labels = _clean(7200)
        random = false_alarm_cost(windows, nodes, labels, scores, threshold=t.threshold)
        mute = false_alarm_cost(windows, nodes, labels, np.zeros(7200), threshold=0.5)
        screaming = false_alarm_cost(windows, nodes, labels, np.ones(7200), threshold=0.5)
        assert compare_declared_measured(1.0, random).meets_declared
        # The detector that never speaks gets the best possible mark.
        assert mute.alarms_per_hour_per_node == 0.0
        assert compare_declared_measured(1.0, mute).meets_declared
        # The only one the false-alarm cost fails is the one that always screams.
        assert compare_declared_measured(1.0, screaming).meets_declared is False

    def test_result_does_not_depend_on_row_order(self):
        # At equal rate the worst node is always the same, not the first to
        # arrive: needed because datasets are reread in different orders.
        windows = np.array([0, 0, 1, 1])
        nodes = np.array(["/zeta", "/alpha", "/zeta", "/alpha"])
        labels = np.zeros(4, dtype=int)
        scores = np.array([1.0, 1.0, 0.0, 0.0])
        first = false_alarm_cost(windows, nodes, labels, scores, threshold=0.5)
        p = np.array([3, 1, 2, 0])
        second = false_alarm_cost(windows[p], nodes[p], labels[p], scores[p], threshold=0.5)
        assert first == second


class TestRowIndependence:
    """The binomial test counts every row as a trial of its own."""

    def test_with_nodes_firing_together_the_test_cries_more_than_alpha(self):
        # Ten nodes sharing CPU and network fire in the same window. The true
        # per-node rate is exactly the target, so none of these 60 trials is a
        # violation. With independent rows the test declares 3% of them, below
        # the 5% alpha. With correlated rows, which is the shape of the real
        # data, it declares 20%.
        # Threshold of the test: the correlated case must be at least twice
        # the independent one. Chosen wide on purpose on 17 October 2026, it
        # serves to pin the fact, not the figure, which depends on the number
        # of seeds.
        n_windows, n_nodes, seeds = 1800, 10, 60
        windows, nodes, labels = _clean(n_windows, n_nodes=n_nodes)
        violations = {}
        for name in ("independent", "correlated"):
            count = 0
            for seed in range(seeds):
                rng = np.random.default_rng(seed)
                if name == "correlated":
                    fires = np.repeat(rng.uniform(size=n_windows) < 1.0 / 360.0, n_nodes)
                else:
                    fires = rng.uniform(size=n_windows * n_nodes) < 1.0 / 360.0
                c = false_alarm_cost(windows, nodes, labels, fires.astype(float), threshold=0.5)
                count += not compare_declared_measured(1.0, c).meets_declared
            violations[name] = count
        assert violations["independent"] <= seeds * ALPHA_DECLARED_COMPLIANCE
        assert violations["correlated"] >= 2 * violations["independent"]
