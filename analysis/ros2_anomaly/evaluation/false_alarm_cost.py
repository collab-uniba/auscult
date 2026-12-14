"""Cost of false alarms, in the unit the operator really feels.

The false-alarm rate is computed by hand in two places, with the same line ``fp / n_neg``: ``ros2_anomaly/evaluation/labeller.py`` line 263 and ``ros2_anomaly/detectors/slow_drift/adaptation/cli.py`` line 227. Both count WINDOWS, not window-node pairs. In labeller the series have already been squashed into a single window by ``_aggregate_gating_per_window``; in the L3 cli there is by construction one score per window. So they are not two conflicting definitions, they are the same definition written twice, and neither says how much that number weighs. 0.01 false alarms per window looks small: it is 3.6 alarms per hour on ONE node, and the robot stack has hundreds.

Here we go down one level, to the (window, node) row, because the operating point is declared per node and because squashing before counting hides the node that produces all the alarms by itself. Whoever has only per-window data passes a constant node identifier and gets the same numbers as the two lines above, plus the conversion into alarms per hour.

WARNING about what is passed in ``nodes``: if the SERIES is passed instead of the node (in L1 there is more than one series per node) the result is alarms per hour per series, which is a lower number and is not the declared operating point.

WARNING also about what is passed in ``windows``: the identifier must be unique across ALL the recordings put together. The window count restarts from zero at every boot, so merging two blocks without prefixing the block merges the windows two by two, and a fault in window 0 of one block removes from the count the clean rows of window 0 of the others, false alarms included. This case does not pass silently: repeated (window, node) pairs raise ValueError.

The main operating point of the project is ONE ALARM PER HOUR PER NODE on clean data. This module serves to declare it, calibrate it and verify it, always with the same definitions:

- ``false_alarm_cost`` measures the operating point and returns the TWO outputs: false-alarm rate per window and alarms per hour per node.
- ``calibrate_threshold_for_alarms_per_hour`` finds the threshold that achieves a target of alarms per hour on the calibration data.
- ``compare_declared_measured`` reports the (declared, measured) pair, because the project rule is to always report both.

THREE CHOICES THAT CHANGE THE NUMBER, declared here and not buried in the code.

1. Alarm if ``score >= threshold``. The direction matters on ties, which on integer scores (for example L1's count of out-of-band series) are the norm and not the exception.

2. Clean data are the windows in which NO node is labelled faulty. A window with a fault on one node leaves the count, including its healthy nodes. Reason: an alarm in a window that is already faulty is not a disturbance for the operator, who is looking at that window anyway. Keeping it in would inflate the false-alarm cost with alarms nobody pays for. How many rows leave is written in the result, not hidden.

3. A NaN score is neither a clean point nor an alarm: it is a hole. The functions reject it instead of deciding in place of the caller, because treating it as "no alarm" lowers the false-alarm rate for free. A +inf score instead passes, and it is the case that makes a target unreachable: no finite threshold excludes it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import binom

# Collector window: 10 s. 3600 / 10 = 360 windows of one node in an hour. It is
# the conversion between "rate per window" and "alarms per hour per node", and
# it is the only reason the two numbers are not the same number.
SECONDS_PER_HOUR = 3600.0
WINDOW_DURATION_S = 10.0
WINDOWS_PER_HOUR = SECONDS_PER_HOUR / WINDOW_DURATION_S  # 360.0

# Main operating point of the project: one alarm per hour per node on clean
# data. It is not an estimate, it is a choice: it is the most an operator can
# look at by hand on one node.
TARGET_ALARMS_PER_HOUR_PER_NODE = 1.0

# Level of the one-sided test that decides whether the measured rate betrays the
# declared one. 0.05 is the convention, and some threshold is needed: without
# it, a measured value above the declared one by pure chance would be called a
# violation every time the expected false alarms are few.
ALPHA_DECLARED_COMPLIANCE = 0.05


def _vector(x, name: str) -> np.ndarray:
    arr = np.asarray(x)
    if arr.ndim != 1:
        raise ValueError(f"{name}: expected a one-dimensional sequence, got {arr.shape}")
    return arr


def _scores(x, name: str) -> np.ndarray:
    arr = _vector(x, name).astype(float)
    if np.isnan(arr).any():
        n_nan = int(np.isnan(arr).sum())
        raise ValueError(
            f"{name}: {n_nan} NaN scores out of {arr.size}. Decide outside of here whether "
            "they are rows to drop or to impute: treating them as 'no alarm' "
            "would lower the false-alarm rate without anyone deciding it."
        )
    return arr


def _labels(x, name: str) -> np.ndarray:
    # The value is checked BEFORE converting it to integer. After is too late:
    # 0.5 becomes 0, i.e. a half-labelled row enters the clean data, and a NaN
    # becomes a huge integer with a message about something else.
    raw = _vector(x, name)
    if raw.dtype.kind == "f":
        if np.isnan(raw).any():
            raise ValueError(
                f"{name}: {int(np.isnan(raw).sum())} NaN labels out of {raw.size}. "
                "A missing label is not a 0: it must be decided outside of here."
            )
        if not np.all(np.isin(raw, [0.0, 1.0])):
            raise ValueError(f"{name}: expected only 0/1 values, found non-integer values")
    arr = raw.astype(int)
    if not np.all(np.isin(arr, [0, 1])):
        raise ValueError(f"{name}: expected only 0/1 values")
    return arr


def _windows_per_hour(value) -> float:
    # ``value <= 0`` is FALSE for NaN too, so a NaN would pass the check and
    # come out as NaN alarms per hour, with no error and no way to see where.
    val = float(value)
    if not np.isfinite(val) or val <= 0.0:
        raise ValueError(f"windows_per_hour must be finite and > 0, got {value}")
    return val


def _threshold(value, name: str = "threshold") -> float:
    # The comparison ``score >= NaN`` is false everywhere: a NaN threshold cuts
    # nothing and returns zero false alarms, i.e. the perfect operating point
    # handed to an arithmetic error of the caller. The same holds for
    # max_threshold: ``candidate > NaN`` is false and the cap disappears.
    val = float(value)
    if np.isnan(val):
        raise ValueError(
            f"{name} NaN: no row would fire and the false-alarm cost would come out 0, "
            "which is an invented number"
        )
    return val


@dataclass(frozen=True)
class FalseAlarmCost:
    """Cost of false alarms at a fixed threshold, on clean data.

    The two outputs that matter are ``false_rate_per_window`` (how many clean windows made at least one node fire) and ``alarms_per_hour_per_node`` (the same cost in units of time, for a single node). The other fields save redoing them by hand and show how much data they stand on.
    """

    threshold: float
    windows_per_hour: float
    # Size of the input data.
    n_rows: int
    n_windows: int
    n_clean_windows: int
    n_fault_windows: int
    n_clean_rows: int
    n_rows_excluded_fault_windows: int
    n_clean_nodes: int
    # First output: the clean window that makes at least one node fire.
    n_false_windows: int
    false_rate_per_window: float | None
    # Second output: the (window, node) row that fires, and its hourly cost.
    n_false_rows: int
    false_rate_per_row: float | None
    alarms_per_hour_per_node: float | None
    # What really reaches the operator, who watches the whole stack: false
    # alarms divided by the clean time elapsed, not the per-node mean
    # multiplied by the nodes (wrong when a node does not live the whole run).
    alarms_per_hour_stack: float | None
    # The node that costs the most. The per-node mean hides the case where a
    # single node produces all the alarms, which is the typical case.
    worst_node: object | None
    worst_node_alarms_per_hour: float | None
    worst_node_n_rows: int


def false_alarm_cost(
    windows,
    nodes,
    labels,
    scores,
    threshold: float,
    windows_per_hour: float = WINDOWS_PER_HOUR,
) -> FalseAlarmCost:
    """Cost of false alarms at a fixed threshold, on (window, node) rows.

    Args:
        windows: window identifier for each row.
        nodes: node identifier for each row.
        labels: ground truth per row, 1 = that node is faulty in that window.
        scores: detector score per row, higher = more anomalous.
        threshold: alarm if ``score >= threshold``.
        windows_per_hour: time-to-windows conversion, 360 with the 10 s window.

    Returns:
        FalseAlarmCost. With zero clean windows the rates are None instead of 0: a detector that has seen no clean data has no false-alarm cost, and writing 0 there would be an invented number.
    """
    windows = _vector(windows, "windows")
    nodes = _vector(nodes, "nodes")
    labels = _labels(labels, "labels")
    scores = _scores(scores, "scores")
    n = windows.size
    if not (nodes.size == labels.size == scores.size == n):
        raise ValueError(
            f"different lengths: windows {windows.size}, nodes {nodes.size}, "
            f"labels {labels.size}, scores {scores.size}"
        )
    windows_per_hour = _windows_per_hour(windows_per_hour)
    threshold = _threshold(threshold)

    _, window_index = np.unique(windows, return_inverse=True)
    n_windows = int(window_index.max()) + 1 if n else 0

    # A (window, node) pair that appears twice means that the window identifiers
    # of two recordings have overlapped. It is not a nuisance: a fault in window
    # 0 of one block removes from the count the clean rows of window 0 of all
    # the others, and the false alarms that were there vanish without a line of
    # warning. The check costs 0.16 s on 8.2 M rows, measured on the real size
    # of the dataset (48,800 windows by 169 nodes).
    if n:
        _, all_node_index = np.unique(nodes, return_inverse=True)
        pair = (
            window_index.astype(np.int64) * (int(all_node_index.max()) + 1)
            + all_node_index
        )
        n_pairs = int(np.unique(pair).size)
        if n_pairs != n:
            raise ValueError(
                f"{n - n_pairs} repeated (window, node) pairs out of {n} rows. The "
                "dataset has one row per window and per node: when merging several "
                "recordings the window identifier must be made unique (for "
                "example block_window) before passing it, or the windows of "
                "different boots merge and the false alarms disappear."
            )

    # A window is clean only if none of its nodes is faulty (choice 2).
    faults_per_window = np.bincount(window_index, weights=labels, minlength=n_windows)
    clean_window = faults_per_window == 0
    clean_row = clean_window[window_index] if n else np.zeros(0, dtype=bool)

    alarm = scores >= threshold
    false_alarm = alarm & clean_row

    n_clean_windows = int(clean_window.sum())
    n_clean_rows = int(clean_row.sum())
    n_false_rows = int(false_alarm.sum())

    # First output: one node is enough to dirty the window, like the
    # aggregation rule already used by L1 in labeller.py.
    false_per_window = np.bincount(window_index, weights=false_alarm, minlength=n_windows)
    n_false_windows = int(((false_per_window > 0) & clean_window).sum())

    if n_clean_windows > 0:
        window_rate = n_false_windows / n_clean_windows
    else:
        window_rate = None

    if n_clean_rows > 0:
        row_rate = n_false_rows / n_clean_rows
        alarms_per_hour = row_rate * windows_per_hour
        clean_nodes = nodes[clean_row]
        node_values, node_index = np.unique(clean_nodes, return_inverse=True)
        rows_per_node = np.bincount(node_index)
        false_per_node = np.bincount(node_index, weights=false_alarm[clean_row])
        rate_per_node = false_per_node / rows_per_node
        i_worst = int(np.argmax(rate_per_node))
        n_nodes = int(node_values.size)
        worst_node = node_values[i_worst].item() if hasattr(node_values[i_worst], "item") else node_values[i_worst]
        worst_alarms_per_hour = float(rate_per_node[i_worst] * windows_per_hour)
        worst_n_rows = int(rows_per_node[i_worst])
        # What really reaches the operator is counted on the clock: the alarms
        # divided by the clean windows elapsed. The product ``alarms_per_hour *
        # n_nodes`` holds only if every node is alive in every window: with an
        # ephemeral node present in 10 windows out of 1000 it gives 7.13
        # alarms/hour instead of the true 3.6. On balanced data the two counts
        # agree.
        alarms_per_hour_stack = n_false_rows / n_clean_windows * windows_per_hour
    else:
        row_rate = None
        alarms_per_hour = None
        alarms_per_hour_stack = None
        n_nodes = 0
        worst_node = None
        worst_alarms_per_hour = None
        worst_n_rows = 0

    return FalseAlarmCost(
        threshold=float(threshold),
        windows_per_hour=float(windows_per_hour),
        n_rows=int(n),
        n_windows=int(n_windows),
        n_clean_windows=n_clean_windows,
        n_fault_windows=int(n_windows - n_clean_windows),
        n_clean_rows=n_clean_rows,
        n_rows_excluded_fault_windows=int(n - n_clean_rows),
        n_clean_nodes=n_nodes,
        n_false_windows=n_false_windows,
        false_rate_per_window=window_rate,
        n_false_rows=n_false_rows,
        false_rate_per_row=row_rate,
        alarms_per_hour_per_node=alarms_per_hour,
        alarms_per_hour_stack=alarms_per_hour_stack,
        worst_node=worst_node,
        worst_node_alarms_per_hour=worst_alarms_per_hour,
        worst_node_n_rows=worst_n_rows,
    )


@dataclass(frozen=True)
class ThresholdCalibration:
    """Outcome of the calibration of the operating point on clean data.

    ``target_reached`` false is NOT an error: it is the result of a model that cannot stay below the requested level. In that case ``threshold`` is still the highest allowed threshold, i.e. the best that model can do, and ``reason`` says why it is not enough.
    """

    target_alarms_per_hour: float
    threshold: float
    target_reached: bool
    reason: str | None
    windows_per_hour: float
    # Counts on the calibration data.
    n_calibration_rows: int
    n_false_allowed: int
    n_false_calibration: int
    calibration_alarms_per_hour: float
    # The minimum that model can do, with the highest allowed threshold.
    min_alarms_per_hour: float
    # Step of a single false alarm. It explains why the measured value falls
    # below the target instead of hitting it: with few rows the step is large.
    alarms_per_hour_quantum: float
    max_threshold: float | None


def calibrate_threshold_for_alarms_per_hour(
    clean_scores,
    target_alarms_per_hour: float = TARGET_ALARMS_PER_HOUR_PER_NODE,
    max_threshold: float | None = None,
    windows_per_hour: float = WINDOWS_PER_HOUR,
) -> ThresholdCalibration:
    """Find the threshold that keeps the false alarms below a target of alarms per hour.

    Args:
        clean_scores: scores of the clean calibration (window, node) rows only. They must be kept separate from those used for measuring, or the rate reported is the same one that was imposed.
        target_alarms_per_hour: alarms per hour per node allowed on clean data.
        max_threshold: threshold beyond which the model cannot go, for example a binary score that stops at 1. None = unbounded.
        windows_per_hour: 360 with the 10 s window.

    Returns:
        ThresholdCalibration. The threshold is always chosen NOT to exceed the target: all else equal, one errs towards fewer alarms, because exceeding a declared level is a broken promise while staying below it is only lost power, and it is visible in the other metrics.
    """
    scores = _scores(clean_scores, "clean_scores")
    n = scores.size
    if n == 0:
        raise ValueError("no calibration rows: the threshold is not calibrated on nothing")
    # ``< 0`` alone lets NaN and +inf through, which then die inside int() with
    # a numpy message that does not tell the caller what went wrong.
    if not np.isfinite(target_alarms_per_hour) or target_alarms_per_hour < 0:
        raise ValueError(
            f"target must be finite and >= 0, got {target_alarms_per_hour}"
        )
    windows_per_hour = _windows_per_hour(windows_per_hour)
    if max_threshold is not None:
        max_threshold = _threshold(max_threshold, "max_threshold")

    # False alarms allowed on this sample. It is rounded down: the target is a
    # ceiling, not a mean to hit.
    allowed = int(np.floor(target_alarms_per_hour / windows_per_hour * n))

    ordered = np.sort(scores)[::-1]
    if allowed >= n:
        # The target allows more false alarms than there are rows: any
        # threshold meets it and the calibration constrains nothing.
        candidate = -np.inf
    else:
        # First score that must NOT fire, plus one ulp: this way all ties stay
        # out and the false alarms never exceed the allowed number.
        candidate = np.nextafter(ordered[allowed], np.inf)

    if max_threshold is not None and candidate > max_threshold:
        threshold = float(max_threshold)
    else:
        threshold = float(candidate)

    n_false = int((scores >= threshold).sum())
    alarms_per_hour = n_false / n * windows_per_hour
    reached = n_false <= allowed

    # Floor of the model: with a cap on the threshold it is the count at that
    # cap; without a cap it is only the +inf scores, which no finite threshold
    # excludes.
    if max_threshold is not None:
        n_false_min = int((scores >= max_threshold).sum())
    else:
        n_false_min = int(np.isposinf(scores).sum())
    min_alarms_per_hour = n_false_min / n * windows_per_hour

    reason: str | None = None
    if not reached:
        if max_threshold is not None and threshold >= max_threshold:
            reason = (
                f"at the maximum threshold {max_threshold:g} there remain {n_false} false alarms out of "
                f"{n} clean rows, i.e. {alarms_per_hour:.4g} alarms/hour per node "
                f"against a target of {target_alarms_per_hour:g}: the model cannot "
                "stay at the declared level, and this is a result"
            )
        elif n_false_min > 0:
            reason = (
                f"{n_false_min} +inf scores on clean data out of {n}: no finite "
                f"threshold excludes them, the floor is {min_alarms_per_hour:.4g} "
                f"alarms/hour per node against a target of {target_alarms_per_hour:g}"
            )
        else:
            reason = (
                f"{n_false} false alarms against {allowed} allowed at threshold {threshold:g}: "
                "ties in the scores, the threshold step is not fine enough"
            )

    return ThresholdCalibration(
        target_alarms_per_hour=float(target_alarms_per_hour),
        threshold=threshold,
        target_reached=bool(reached),
        reason=reason,
        windows_per_hour=float(windows_per_hour),
        n_calibration_rows=int(n),
        n_false_allowed=allowed,
        n_false_calibration=n_false,
        calibration_alarms_per_hour=float(alarms_per_hour),
        min_alarms_per_hour=float(min_alarms_per_hour),
        alarms_per_hour_quantum=float(windows_per_hour / n),
        max_threshold=None if max_threshold is None else float(max_threshold),
    )


@dataclass(frozen=True)
class DeclaredAndMeasured:
    """The pair that must always be reported, never a single number.

    The declared value is the promise made when calibrating the operating point. The measured value is what that threshold produces on the data being reported. They are two different numbers by construction, and the distance between them is the result.
    """

    declared_alarms_per_hour: float
    measured_alarms_per_hour: float | None
    alarms_per_hour_gap: float | None
    measured_over_declared_ratio: float | None
    meets_declared: bool
    # One-sided test: probability of seeing at least these false alarms if the
    # true rate were the declared one. It avoids crying violation when the
    # expected false alarms are few and the difference is just binomial noise.
    n_false_expected: float
    n_false_observed: int
    n_clean_rows: int
    p_value: float | None
    alpha: float
    note: str


def compare_declared_measured(
    target_alarms_per_hour: float,
    cost: FalseAlarmCost,
    alpha: float = ALPHA_DECLARED_COMPLIANCE,
) -> DeclaredAndMeasured:
    """Report the declared and the measured rate together, with the verdict.

    Args:
        target_alarms_per_hour: the declared level, i.e. the one the threshold was calibrated on.
        cost: outcome of ``false_alarm_cost`` on the data being reported.
        alpha: level of the one-sided test.

    Returns:
        DeclaredAndMeasured. ``meets_declared`` is true if the measured value is below the declared one, or if it exceeds it by an amount that chance alone explains at level alpha.
    """
    if target_alarms_per_hour < 0:
        raise ValueError(f"negative target: {target_alarms_per_hour}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0,1), got {alpha}")

    n = cost.n_clean_rows
    measured = cost.alarms_per_hour_per_node
    if n == 0 or measured is None:
        return DeclaredAndMeasured(
            declared_alarms_per_hour=float(target_alarms_per_hour),
            measured_alarms_per_hour=None,
            alarms_per_hour_gap=None,
            measured_over_declared_ratio=None,
            meets_declared=False,
            n_false_expected=0.0,
            n_false_observed=0,
            n_clean_rows=0,
            p_value=None,
            alpha=float(alpha),
            note=(
                "no clean window in the verification data: the declared value cannot "
                "be verified here, and not verified does not mean met"
            ),
        )

    p_expected = target_alarms_per_hour / cost.windows_per_hour
    observed = cost.n_false_rows
    expected = p_expected * n

    if p_expected >= 1.0:
        # Target wider than one window: anything meets it.
        p_value = 1.0
    else:
        # P(X >= observed) with X binomial with the declared rate as parameter.
        p_value = float(binom.sf(observed - 1, n, p_expected))

    meets = bool(measured <= target_alarms_per_hour or p_value >= alpha)
    gap = float(measured - target_alarms_per_hour)
    if target_alarms_per_hour > 0:
        ratio = float(measured / target_alarms_per_hour)
    else:
        ratio = None

    if measured <= target_alarms_per_hour:
        note = "the measured value is below the declared one"
    elif meets:
        note = (
            f"the measured value exceeds the declared one but p={p_value:.3g} >= alpha={alpha:g}: "
            f"with {expected:.1f} expected false alarms the gap cannot be told apart from chance"
        )
    else:
        note = (
            f"the measured value exceeds the declared one, p={p_value:.3g} < alpha={alpha:g}: "
            f"{observed} false alarms observed against {expected:.1f} expected on {n} clean rows"
        )

    return DeclaredAndMeasured(
        declared_alarms_per_hour=float(target_alarms_per_hour),
        measured_alarms_per_hour=float(measured),
        alarms_per_hour_gap=gap,
        measured_over_declared_ratio=ratio,
        meets_declared=meets,
        n_false_expected=float(expected),
        n_false_observed=int(observed),
        n_clean_rows=int(n),
        p_value=float(p_value),
        alpha=float(alpha),
        note=note,
    )
