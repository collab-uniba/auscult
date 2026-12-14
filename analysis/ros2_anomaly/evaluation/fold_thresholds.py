#!/usr/bin/env python3
"""Calibration of the threshold PER FOLD, in place of `pooled_pot`.

WHY THIS FILE EXISTS
--------------------
`pooled_pot` is forbidden by the pre-registration of the campaign: this hygiene forbids `pooled_pot`, which calibrates a single threshold on the pool. One chooses between leakage across folds and per-run calibration: both cannot be avoided. Per-fold calibration is adopted, and tables produced with `pooled_pot` are not comparable with the per-fold ones. The choice is frozen: reopening it needs a dated amendment.

The fork cannot be dodged. `pooled_pot` avoids per-run calibration by accepting an estimate that crosses the folds; per-run calibration avoids the leakage by accepting that the threshold is calibrated on the recording it judges. The choice of the project is the third way, and it is this one: the threshold is estimated on the TRAINING and CALIBRATION boots of the current fold, never on the pool of all runs and never on the judged boot.

WHERE IT BITES, MEASURED
------------------------
VUS-PR does not depend on the threshold, so between `pooled_pot` and `quantile` it stays identical to four decimals. The policy bites on the false-alarm rate, which is the co-primary: on C2_robot / P0 `mahalanobis_node_ledoit_wolf` goes from 0.0943 with `pooled_pot` to 0.1875 with `quantile`, and `pca_node_two_stage` from 0.2198 to 0.2568 (exploratory numbers, here as the motivation of the rule and not as a result). That is, the forbidden policy is exactly the one that decides the number on which one judges at the operating point.

Measured by the per-fold path, on the same fold and the same four judged runs of C2_robot / P0 with the model `mahalanobis_node_ledoit_wolf`: mean false-alarm rate 0.0865 with per-fold calibration against 0.1218 with `pooled_pot`, i.e. 1.41 times, and VUS-PR identical at 0.8360 in both. On a single run, `04_node_cpu_runaway`, the gap is 0.0423 against 0.1831, i.e. 4.3 times, because there the pool threshold sits 20 per cent below the fold one.

THE OPERATING POINT, AND THEY ARE TWO QUANTITIES
------------------------------------------------
The main one is ONE ALARM PER HOUR on clean data, with the per-window alpha alongside. It is declared as a quantile of the score and not as a count of cells, because a threshold on an absolute count is not scale invariant: the same value two is 0.17 per cent over 1151 cells and 1.2 per cent over 169. And the direction of the computation is fixed: the alarm quantile is NOT calibrated, it is derived from the declared budget of false alarms per hour. Here the alpha comes out of the budget and not the other way round, and this is why there is no quantile knob in this module.

It must be declared in TWO quantities in the same row, per node and for the system. With the 10 s window there are 360 windows per hour, the measured nodes are median 31 in the C1 baselines and median 151 in the C2 ones, so one alarm per hour per node makes one system alarm every 116 s in simulation and every 23.8 s on the TIAGo. One alarm per hour per node sounds reasonable and one alarm every 24 seconds sounds unusable, and they are the same number: this is why the two quantities are in the same row and not in a note.

A LIMIT DECLARED, NOT DODGED
----------------------------
The operating point should be PER NODE and not global, because a global absolute threshold is calibrated by the agitated nodes while the culprit is quiet. The Broken Correlation bench does not allow it as it stands: `eval_harness` emits ONE score per window for the whole system (`model.score` returns a vector as long as the windows), so the alarm it emits is a SYSTEM alarm. This module therefore calibrates on the unit the detector really decides on, declares it in the field `decision_unit`, and reports the per-node quantity alongside as a consequence. The per-node threshold can be calibrated when the bench emits a score per node: the per-series contributions exist (`eval_harness._localize`) but they are computed only on the judged session, not on the reference, so there is no clean material to calibrate it. «Not measurable» is a first-class outcome, and this is one of those cases.

THE INTERNAL CONDITION, WHICH IS THE NEW RULE
---------------------------------------------
Every arm declares a verifiable condition on its own internal state, and if the condition is not satisfied the cell is FAILED, not a result. The rule comes from a real error: a name-free arm returned 0.224, which was exactly the null floor, because the threshold had killed the name-free model too. Here the condition is six checks, listed in `internal_check`, and the most important is the fifth: if the quantile that becomes the threshold coincides with the MAXIMUM of the reference sample, the threshold is not an operating point, it is the observed maximum, and nothing crosses it. The 0.995 quantile over seventy-two windows is the maximum of the sample, and its measured effect is: in sample less than 1 per cent of false alarms, out of sample between 63 and 80 per cent on the same clean recording a few minutes apart.

THE OUT-OF-SAMPLE CALIBRATION
-----------------------------
In version 1 the pool was the `scores_train`, i.e. the scores on the very windows each model had adapted on: in sample, and the code declared it. Version 2 sets the threshold on clean windows of TRAINING boots that the model did not use to learn, never on the judged ones. There are two sources, and the choice is made from the meta of the run, not from the protocol name:
  - the model learns from the `__pre` of the run (P0): the stretch is the baseline of the run's block, scored by the model of that run with a pseudo-run, i.e. a temporary meta with the same `baseline_session` and the baseline as `input_session`. Same boot, windows never seen by the model;
  - the model learns from a baseline (P1, on the robot of the block, in simulation of another training boot): the stretch is the `__test` of the run before the fault, which the model has never seen.
Centre and scale stay those of version 1, i.e. median and MAD of the model's scores on ITS adaptation reference: they are in sample by construction, and it is declared in the row. The only thing that changes is what decides the operating point, the sample from which the quantile comes. On C3 the pool is split per machine, because a robot threshold calibrated also on simulation would have the units of two different benches (31 median nodes against 151).

WHAT IT DOES NOT DO
-------------------
It rewrites no detector. It calls `_prepare_run` and `_finalize_run` of `eval_harness`, i.e. the same two functions that `evaluate_all` calls for its `pooled_pot` strategy: the model path is identical, only who decides the threshold changes. A fidelity check reproduces the numbers of `evaluate_all` on the same cell: 21 fields out of 21 of `SUMMARY_FIELDS` identical, zero different.

INTERFACE NAMES
---------------
The field names of Reference, OperatingPoint and Calibration, the keyword parameters of the public functions (called by orchestration/worker.py, orchestration/run_mechanisms.py and detectors/name_free/run_name_free.py with these names), the keys of the rows, of the diagnostics and of the cache files, and the policy and mode values are an interface. `Reference`, `operating_point` and `EXPECTED_MIN_FALSE_ALARMS` are looked up by name from run_name_free.py.

HOW IT RUNS
-----------
As a library, from the worker.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from ros2_anomaly.orchestration import protocol as core

# 2 is the out-of-sample calibration. It enters the cache key (references_key
# and out_of_sample_calibration_key) and every row: a reference computed by
# version 1 must not be served to a cell of version 2, because the two quantiles
# come from different samples.
THRESHOLDS_VERSION = 2

# --------------------------------------------------------------- the policies

# The primary one, and the only one that enters a ranking.
PRIMARY_POLICY = "per_fold"

# The two forms of per-fold calibration. They differ in ONE thing only, and
# the difference must be declared because it moves the number:
#   per_fold           the quantile is estimated on the clean scores
#                       STANDARDISED per run and brought back to the units of
#                       the judged run with the centre and scale of ITS
#                       reference. The standardisation is needed because the
#                       model is refitted on every reference and the scores of
#                       two runs are not on the same scale: it is the same
#                       reason why pooled_pot standardises (thresholds.py:143-170),
#                       and here the pool it is estimated from does NOT contain
#                       the judged run.
#   per_absolute_fold  the quantile is estimated on the RAW scores of the
#                       calibration pool and applied as it is. No statistic of
#                       the judged run enters the threshold, at the price that
#                       the threshold is in the units of other runs.
PER_FOLD_POLICIES = ("per_fold", "per_absolute_fold")

# The per-run policies of the harness: the other horn of the fork of
# PREREGISTRAZIONE:34. They stay runnable and are reported side by side, never
# as a substitute for the primary one.
PER_RUN_POLICIES = {"per_run_quantile": "quantile", "per_run_pot": "pot"}

# The placeholder that plan.py puts on the test cells: the threshold is chosen
# by the validation, so a test cell has no threshold of its own. Running it as
# it is produced 48 error rows and an 'ok' outcome, and it is written in the
# comment of `worker.ada_broken_correlation`.
CHOICE_PLACEHOLDER = "__choice_on_validation__"

FORBIDDEN_POLICIES = {
    "pooled_pot": (
        "forbidden by the pre-registration of the campaign: it calibrates "
        "a single threshold on the pool of all the runs, the judged one "
        "included. Admitted ONLY as a row marked not_comparable, "
        "outside every ranking"),
}

# --------------------------------------------- which pool the threshold comes from
# THIS IS AN OPEN DECISION, and it is not closed here. The sources say three
# different things: the pre-registration and the contract put the threshold among
# the statistics of the TRAINING BRANCH of the current fold, «never on cal, never
# on eval»; another rule wants THREE DISJOINT POOLS and puts «the quantile that
# becomes the threshold» in the CALIBRATION pool, i.e. in the validation boots; the
# protocol says validation, the model catalogue under `per_fold` says training
# branch. The task of this module says «only the training and calibration boots of
# the current fold», which is the union of the two pools: it is the default value
# below, and it is marked in the row as a choice with an open contradiction. The
# three sources are all measured on the same terrain, and the difference between
# the three numbers is in the check.
# A fact that narrows it by itself: in a cell with the VALIDATION role the judged
# boots ARE the validation ones, so calibrating on the validation would mean
# calibrating inside what is judged, which is forbidden (updating because it rings
# is the operational definition of absorbing the fault). For that role the union
# reduces by itself to the training branch, without anybody choosing anything: the
# judged runs leave the pool by construction.
CALIBRATION_SOURCES = ("training_and_validation", "only_validation",
                       "only_training")
DECLARED_CALIBRATION_SOURCE = "training_and_validation"

# ------------------------------------- the out-of-sample stretches
# TWO MODES, one per way the model learns, and the mode is read from the meta of the run
# (like `_internal_boundary`), not from the protocol name: P1 of simulation and P1 of the
# robot have references of different nature under the same name, and a new protocol must
# not inherit a mode by homonymy.
# P0_MODE  baseline_session is the `__pre` of the run. The stretch is the baseline of the
# run's BLOCK: same boot as the run, as for the judged run whose model learns from its
# `__pre` and judges the rest of the same boot. A stretch of another boot would measure
# something else, the shift between boots, and would raise the threshold for a reason the
# judged run does not have. The orphan baseline of block 141, 720 windows of the TIAGo
# without runs, does not enter for this reason: it has no model of its own.
# P1_MODE  baseline_session is a `__baseline`. The stretch is the `__test` of the run
# before the first fault window, already scored by the harness: the model has seen it only
# in judgment. The windows are those of the `__pre` (210 runs out of 210: the `__pre` ends
# where the fault begins, protocol.material), so clean with the same definition with which
# the project calls the `__pre` clean. The pool reference of P3 and P4 has no declared
# stretch and the run leaves the pool with the reason: per_fold on P3 already fails by
# construction.
P0_MODE = "baseline_of_block"
P1_MODE = "prefix_of_test"
OUT_OF_SAMPLE_MODES = (P0_MODE, P1_MODE)

# The declaration that enters the out-of-sample cache key: if the definition of
# a stretch changes, the key changes, and no cell serves the vector of another
# definition.
OUT_OF_SAMPLE_DECLARATION = (
    "out_of_sample/v1: P0 baseline of the block with a pseudo-run on the __pre; "
    "P1 __test before the first fault window and not beyond the end of the "
    "__pre; centre and scale from the adaptation reference after the embargo; "
    "pool per machine")

# What the centre and the scale that remain mean, in the row.
DECLARED_CENTRE_AND_SCALE = (
    "median and 1.4826 MAD of the model's scores on ITS adaptation "
    "reference, after the embargo: in sample by construction, as in "
    "version 1. They bring the quantile back to the units of each run, "
    "because every model is refitted on its reference; the quantile, which "
    "decides the operating point, comes only from the out-of-sample stretches")

# ------------------------------------------------------- the operating point

# The main one, declared beforehand: one alarm per hour on clean data. The second
# value is not a second choice: it is the second point DECLARED BEFOREHAND,
# because it is the one at which the lead time on the robot exists, plus 330 s
# and 71 per cent first against minus 20 s at one alarm per hour. Two points
# declared beforehand are not selection; choosing one after seeing them would be.
DECLARED_ALARMS_PER_HOUR = (1.0, 6.0)
MAIN_ALARMS_PER_HOUR = DECLARED_ALARMS_PER_HOUR[0]

# The collector window. It is always read from the meta of the run: this
# constant serves only when the meta does not carry it, and in that case the
# row says so.
DECLARED_WINDOW_S = 10.0

# The operating point is declared at the lowest false-alarm rate that the bench
# can resolve WITH AT LEAST FIVE EXPECTED FALSE ALARMS. Below this threshold the
# number is not wrong, it is below the resolution of the instrument, and the row
# must say so. run_name_free.py looks this name up as a string.
EXPECTED_MIN_FALSE_ALARMS = 5


def embargo_windows() -> int:
    """The embargo, read from `core` (orchestration/protocol.py). ONE constant and ONE name, in one place only.

    The embargo of thirty windows per side is applied at every fold boundary, with a single constant and a single name in the code. Its place is the protocol module, next to `K_INNER` and `MIN_CALIBRATION_BOOTS`. Here it is read and not redeclared: a second constant with the same meaning is how the two diverge.

    If it is missing, an error is raised instead of calibrating without embargo. The reason is measured: with windows of 30 steps and a stride of 5 (`WINDOW_STEPS` and `STRIDE` of the Slow Drift bench) every row enters six contiguous cells, the paired autocorrelation is plus 0.653 for contiguous cells against minus 0.008 for disjoint cells, and the effective n is about 0.21 n.
    """
    value = getattr(core, "EMBARGO_WINDOWS_PER_SIDE", None)
    if value is None:
        raise RuntimeError(
            "EMBARGO_WINDOWS_PER_SIDE does not exist in orchestration/protocol.py. The "
            "embargo of thirty windows per side is mandatory "
            "and must be declared there, in a "
            "single place: this module reads it and does not copy it. Without "
            "that constant the calibration does not start, instead of running with "
            "the temporal leakage open.")
    return int(value)


@dataclass(frozen=True)
class OperatingPoint:
    """The operating point, with the two quantities always together.

    `alarms_per_hour` (alarms per hour) refers to `decision_unit` (decision unit), which is the unit on which the detector really emits an alarm. The other quantities are derived, and `riga()` (row) puts them all in the same row: one alarm per hour per node and one system alarm every 23.8 seconds are the same number.
    """

    alarms_per_hour: float
    decision_unit: str          # 'system' or 'node'
    window_s: float
    n_nodes: int
    window_from_meta: bool = True

    def __post_init__(self):
        if self.decision_unit not in ("system", "node"):
            raise ValueError(
                f"decision_unit must be 'system' or 'node', not "
                f"{self.decision_unit!r}: it is the field that says what the "
                "alarm rate refers to, and guessing it changes the number "
                "by a factor equal to the number of nodes")
        if not self.alarms_per_hour > 0:
            raise ValueError(f"alarms_per_hour must be positive: {self.alarms_per_hour}")
        if not self.window_s > 0:
            raise ValueError(f"window_s must be positive: {self.window_s}")
        if self.n_nodes < 1:
            raise ValueError(
                f"n_nodes must be at least 1: {self.n_nodes}. The number of nodes "
                "is MEASURED on the reference (series_meta.node_name), not "
                "assumed: the C1 baselines have a median of 31 and the C2 ones "
                "a median of 151, so between the two the "
                "system quantity changes by almost five times")

    @property
    def windows_per_hour(self) -> float:
        return 3600.0 / self.window_s

    @property
    def alpha(self) -> float:
        """The per-window alpha on the declared unit. It is the 1-alpha quantile."""
        return self.alarms_per_hour / self.windows_per_hour

    @property
    def system_alarms_per_hour(self) -> float:
        return (self.alarms_per_hour if self.decision_unit == "system"
                else self.alarms_per_hour * self.n_nodes)

    @property
    def alarms_per_hour_per_node(self) -> float:
        return (self.alarms_per_hour if self.decision_unit == "node"
                else self.alarms_per_hour / self.n_nodes)

    @property
    def seconds_between_alarms_of_system(self) -> float:
        return 3600.0 / self.system_alarms_per_hour

    def riga(self) -> dict:
        return {
            "decision_unit_point": self.decision_unit,
            "unit_alarms_per_hour_point": round(self.alarms_per_hour, 6),
            "point_alpha_per_window": round(self.alpha, 8),
            "point_alarms_per_hour_per_node": round(self.alarms_per_hour_per_node, 6),
            "point_alarms_per_hour_of_system": round(self.system_alarms_per_hour, 4),
            "point_seconds_between_alarms_of_system": round(
                self.seconds_between_alarms_of_system, 2),
            "window_point_s": self.window_s,
            "point_window_from_meta": self.window_from_meta,
            "point_n_nodes_measured": self.n_nodes,
            "point_commanded_from": self.decision_unit,
            "point_per_node_available": self.decision_unit == "node",
            "source_point": ("one alarm per hour from the declared operating point; "
                            "the two quantities from the measured nodes"),
        }


# ------------------------------------------------------------- the reference

@dataclass(frozen=True)
class Reference:
    """The clean scores of ONE run, after the embargo ("reference"). The building block of the calibration.

    `scores` are the model's scores on the windows of that run's reference, i.e. `scores_train` of `_prepare_run`. They are IN SAMPLE for the model of that run, because the model is fitted exactly there: the field `in_sample` declares it, and the measured consequence is that the false-alarm rate realised out of sample is higher. The out-of-sample number is not estimated here: it is given by the `fpr` column of the judged run, which is a RESULT and not an input of the calibration.

    The class name and its field names are part of the interface: they are looked up by name (run_name_free.py) and passed by keyword (run_mechanisms.py), and the fields are the keys of the cache files.
    """

    run: str
    boot: str
    scores: np.ndarray
    n_raw: int
    removed_windows: int
    inner_boundary: bool
    n_nodes: int
    reference_session: str
    # Whether the sample FROM WHICH THE QUANTILE COMES is in sample. In
    # version 1 the sample was `scores`, and it always was; since the
    # screening the sample is `calibration_scores`, and it never is.
    in_sample: bool = True
    # --- the out-of-sample stretch ---------------------
    # `scores` stay the scores on the adaptation reference, and serve ONLY the
    # centre and the scale. `calibration_scores` are the scores of the same
    # model on the windows of the stretch, which the model did not see while
    # learning. None means a version-1 reference, and then every property below
    # falls back on version 1.
    calibration_scores: np.ndarray | None = None
    calibration_mode: str = ""
    machine: str = ""
    # the exact names, without the `sessions/` folder, as in the manifest and in
    # protocol.Boot: the downstream check compares them with those
    adaptation_session: str = ""
    calibration_session: str = ""
    calibration_recording: str = ""
    # the windows of the stretch, half open, in the coordinates of the
    # recording as load_aggregated renumbers them (first window = 0):
    # `__pre` and `__test` of the same run start from the same
    # first_window_id, so the two sessions are compared directly
    calibration_stretch: tuple[int, int] = (0, 0)
    n_raw_calibration: int = 0
    n_series_never_seen_calibration: int = 0

    @property
    def n(self) -> int:
        return int(self.scores.size)

    @property
    def out_of_sample(self) -> bool:
        return self.calibration_scores is not None

    @property
    def n_calibration(self) -> int:
        """The windows of the stretch that enter the quantile."""
        if self.calibration_scores is None:
            return 0
        return int(np.asarray(self.calibration_scores).size)

    def raw_sample(self) -> np.ndarray:
        """The sample the quantile comes from, in the units of the model."""
        if self.calibration_scores is None:
            return self.scores
        return np.asarray(self.calibration_scores, dtype=float)

    def calibration_standardized(self) -> np.ndarray:
        """The stretch with the centre and scale of the adaptation reference.

        Centre and scale are NOT estimated on the stretch: the judged run has no stretch of its own, it has only the reference its model adapted on, and the threshold is brought back to its units with those two numbers (`Calibration.soglia_per`). Estimating them here on the stretch would make the quantile of the pool and the threshold of the judged run two different quantities.
        """
        return (self.raw_sample() - self.centre) / self.scale

    @property
    def centre(self) -> float:
        return float(np.median(self.scores))

    @property
    def scale(self) -> float:
        """1.4826 times the MAD, with the floor. It is imported, not rewritten.

        `thresholds.robust_std` is the function `pooled_pot` uses for the same thing: using a copy of it here would mean that between the per-fold threshold and the pooled one TWO things change instead of one, and the comparison between the two policies would no longer be attributable.
        """
        from ros2_anomaly.detectors.broken_correlation import thresholds as T
        return float(T.robust_std(self.scores))

    def standardized(self) -> np.ndarray:
        return (self.scores - self.centre) / self.scale


def _internal_boundary(meta: dict, run_id: str) -> bool:
    """True if the reference lies in the SAME recording as the judgment.

    It is the condition that says whether at the fold boundary there is an overlap of windows to close with the embargo. It is decided from the meta and not from the protocol name: on C2 the `baseline_session` of P0 is the `__pre` of the run itself, that of P1 is the `__baseline` of the block and that of P3 is a pool, and only in the first case do the last windows of the reference border on the judged segment. Verified on the three meta.json of one run of the TIAGo.
    """
    session = str(meta.get("baseline_session", ""))
    return Path(session).name == f"{run_id}__pre"


def apply_embargo(scores, *, inner_boundary: bool) -> tuple[np.ndarray, int]:
    """Remove the embargo from the TAIL of the reference, and say how many windows were removed.

    It is removed from the tail because the boundary is there: the `__pre` ends where the injection starts. If the reference is shorter than the embargo no remainder is kept: it returns empty, and the caller discards it. A reference of ten windows after an embargo of thirty is not a short reference, it is a reference that does not exist.

    Without an internal boundary nothing is removed, and zero is NOT a fault: it is the P1 and P3 case, where the reference is another recording. The negative check of the embargo is for this reason conditioned on `inner_boundary`.
    """
    arr = np.asarray(scores, dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    if not inner_boundary:
        return arr, 0
    e = embargo_windows()
    if arr.size <= e:
        return arr[:0], int(arr.size)
    return arr[: arr.size - e], e


def reference_from_prep(prep: dict, *, boot: str, meta: dict,
                        run_id: str) -> Reference:
    """Build the Reference from the clean scores of `_prepare_run`."""
    boundary = _internal_boundary(meta, run_id)
    # the non-finite scores are counted out: a window without a score is not a
    # reference window, and keeping it in the denominator would inflate the
    # expected false alarms and the resolution. The count `n_raw` is
    # therefore that of the USABLE windows before the embargo, so `n_raw`
    # minus `removed_windows` always equals `n`.
    raw = np.asarray(prep["scores_train"], dtype=float).ravel()
    raw = raw[np.isfinite(raw)]
    kept, removed = apply_embargo(raw, inner_boundary=boundary)
    lm = prep.get("loc_meta")
    n_nodes = int(lm["node_name"].nunique()) if lm is not None else 0
    return Reference(
        run=run_id,
        boot=boot,
        scores=kept,
        n_raw=int(raw.size),
        removed_windows=int(removed),
        inner_boundary=boundary,
        n_nodes=n_nodes,
        reference_session=str(meta.get("baseline_session", "")),
    )


def first_fault_window(meta: dict) -> int | None:
    """The first window of the fault declared in the meta, or None if there is none.

    It is read with the same function the harness uses to build `y_true` (`_ground_truth` calls `parse_time_intervals`), and not from `y_true`: if the fault windows were all missing from the session, `y_true` would be all zero and «before the fault» would become the whole recording, faulty tail included. The index is the one renumbered by load_aggregated, i.e. first window = 0, and on the robot this is right: the absolute fault window is first_window_id plus floor(start/10), and renumbered it goes back to floor(start/10), because on the robot the first window_id is not zero.
    """
    # importing the harness puts the repository root in the path, and that is
    # where `shared` becomes importable: the same order as eval_harness.py
    from ros2_anomaly.detectors.broken_correlation import eval_harness  # noqa: F401
    from ros2_anomaly.evaluation.labeller import parse_time_intervals
    spec = str((meta.get("anomaly") or {}).get("time_range_seconds", "") or "")
    intervals = parse_time_intervals(
        spec, window_size_s=float(meta.get("window_size_s", DECLARED_WINDOW_S)))
    return min(a for a, _ in intervals) if intervals else None


def out_of_sample_reference(prep: dict, *, boot: str, meta: dict,
                            run_id: str, mode: str, machine: str,
                            adaptation_session: str,
                            calibration_session: str,
                            calibration_recording: str,
                            clean_limit: int | None = None) -> Reference:
    """The version-2 Reference: centre and scale as in version 1, out-of-sample stretch.

    `prep` is the result of `_prepare_run`, on the real run for P1_MODE and on the pseudo-run for P0_MODE: in both cases `scores_train` are the scores on the adaptation reference and `scores` those on the input session, which for the pseudo-run is the baseline. `meta` is that of the REAL run: it decides the internal boundary and therefore the embargo on the reference, exactly as for the judged run, so the centre and scale of the pool and of the judged run come from the same rule.

    The stretch takes no embargo, and it is not an oversight. The embargo closes the overlap of windows at a FOLD boundary (M15), and here there are no boundaries: the baseline is a recording of its own, and the stretch before the fault borders only on the faulty tail of the same training run, which no cell of this fold judges.

    `clean_limit` (clean limit) is the end of the `__pre` of the run in the same coordinates (P1_MODE), and the stretch stops at the first of the two limits. It is not generic caution, it is measured: the meta declares the fault in rounded whole seconds (429.613 becomes «430-636»), so in 3 runs out of 26 of the P1 of C2 the first fault window read from the meta is 43 while the fault starts inside 42. The `__pre` of the manifest is cut at floor(start_seconds/10) and stops at 41: 105 runs out of 105 of C1 and C2 have n_pre_windows equal to floor(start_seconds/10).
    """
    if mode not in OUT_OF_SAMPLE_MODES:
        raise ValueError(f"undeclared mode {mode!r}: the two are "
                         f"{OUT_OF_SAMPLE_MODES}")
    base = reference_from_prep(prep, boot=boot, meta=meta,
                               run_id=run_id)
    scores = np.asarray(prep["scores"], dtype=float).ravel()
    windows = np.asarray(prep["window_ids"], dtype=int).ravel()
    if scores.size != windows.size:
        raise RuntimeError(
            f"{run_id}: {scores.size} scores against {windows.size} "
            "windows in the input session, and without the alignment the "
            "stretch cannot be cut")
    if mode == P1_MODE:
        fault = first_fault_window(meta)
        if fault is None:
            # without a declared fault «before the fault» does not exist:
            # keeping the whole recording would mean calibrating on windows
            # nobody has certified as clean
            keep = np.zeros(windows.size, dtype=bool)
        else:
            keep = windows < int(fault)
            if clean_limit is not None:
                keep &= windows < int(clean_limit)
            # The negative check of the frontier: no kept window can be marked
            # faulty by the harness. If one is, the reading of the meta and
            # that of the harness diverge, and the stretch is not valid.
            y = np.asarray(prep.get("y_true", np.zeros(windows.size)), dtype=int)
            if y.size == windows.size and int((y[keep] == 1).sum()):
                raise RuntimeError(
                    f"{run_id}: {int((y[keep] == 1).sum())} windows of the "
                    "stretch before the fault are marked faulty by y_true: "
                    "the first fault window of the meta and that of the "
                    "harness do not coincide")
    else:
        # the pseudo-run carries an empty fault: the baseline is clean by
        # construction, and it is the same definition of clean as the project
        keep = np.ones(windows.size, dtype=bool)
    n_raw = int(keep.sum())
    keep &= np.isfinite(scores)
    used = windows[keep]
    stretch = ((int(used.min()), int(used.max()) + 1) if used.size else (0, 0))
    return replace(
        base,
        in_sample=False,
        calibration_scores=scores[keep],
        calibration_mode=mode,
        machine=str(machine),
        adaptation_session=str(adaptation_session),
        calibration_session=str(calibration_session),
        calibration_recording=str(calibration_recording),
        calibration_stretch=stretch,
        n_raw_calibration=n_raw,
        n_series_never_seen_calibration=len(prep.get("unseen_series") or ()),
    )


# ---------------------------------------------------------------- the calibration

@dataclass(frozen=True)
class Calibration:
    """The threshold of the fold, with everything needed to judge it.

    `standardized_threshold` is the quantile estimated on the standardised pool and it is the one `per_fold` brings back to the units of every judged run. `absolute_threshold` is the quantile on the raw scores of the same pool, and it is the one `per_absolute_fold` applies as it is. Both are always computed, because the difference between the two is a measurement and not a variant: it is in the row, and it costs nothing.

    The field names are read by the callers (for example `absolute_threshold` in run_mechanisms.py).
    """

    policy: str
    point: OperatingPoint
    standardized_threshold: float
    absolute_threshold: float
    quantile_used: float
    n_run: int
    n_boots: int
    n_windows: int
    n_raw_windows: int
    removed_windows_embargo: int
    run_with_boundary: int
    saturate_max: bool
    realized_in_sample: float
    calibration_run: tuple[str, ...]
    calibration_boots: tuple[str, ...]
    judged_boots: tuple[str, ...]
    judged_runs: tuple[str, ...]
    n_median_nodes: int
    # DEGENERATE sample: all the clean scores equal, so every quantile is the
    # maximum and no threshold exists. It is the case of the null model, which
    # is a floor and keeps its row, marked.
    degenerate_sample: bool = False
    calibration_source: str = DECLARED_CALIBRATION_SOURCE
    calibration_sessions: tuple[str, ...] = ()
    judged_sessions: tuple[str, ...] = ()
    not_comparable: bool = False
    threshold_crosses_runs: bool = False
    # THE EXCLUSION OF THE JUDGED REFERENCES, counted. On P1 the reference
    # session is the `__baseline` of the BLOCK, so the same baseline serves
    # several runs: if one of those runs is judged, the pool would contain the
    # material on which the judged model is fitted. The runs with that session
    # leave the pool, and here it is written how many they were and which
    # sessions were removed: an exclusion that is not counted is not verified.
    runs_excluded_for_judged_session: int = 0
    judged_excluded_sessions: tuple[str, ...] = ()
    # The pool runs whose reference session cannot be read. They do not enter:
    # a run that cannot be VERIFIED to be outside the judged material is not
    # approved, it is rejected.
    runs_excluded_for_unreadable_session: int = 0
    # --- the out-of-sample calibration ----------------
    # True for version 1 and for pooled_pot, False for calibrate_out_of_sample.
    # Check 7 of `internal_check` holds only when it is False.
    in_sample: bool = True
    # The machine of the pool: on C3 there is one per machine, and the judged
    # run takes the one of its boot.
    machine: str = ""
    # The DISTINCT windows of the stretch: on P0 several models of the same
    # boot score the same baseline, so `n_windows` counts (model, window)
    # pairs and this counts the windows. The expected false alarms are given
    # on both.
    n_distinct_windows: int = 0
    calibration_modes: tuple[str, ...] = ()
    # (run, session, recording, first, past_end, n): the stretches that calibrate
    calibration_stretches: tuple[tuple, ...] = ()
    # (run, session, recording, first, past_end): what the models of the pool
    # and those of the judged runs adapted on
    adaptation_stretches: tuple[tuple, ...] = ()
    judged_adaptation_stretches: tuple[tuple, ...] = ()
    # the recordings the judged runs judge: no stretch falls on them
    judged_recordings: tuple[str, ...] = ()

    @property
    def resolution(self) -> float:
        """`1/(n_R+1)`, the resolution of the bench at the reference it has.

        It is always written, by protocol.
        """
        return 1.0 / (self.n_windows + 1.0)

    @property
    def expected_false_alarms(self) -> float:
        return self.point.alpha * self.n_windows

    @property
    def resolvable(self) -> bool:
        return self.expected_false_alarms >= EXPECTED_MIN_FALSE_ALARMS

    @property
    def expected_false_alarms_on_distinct_windows(self) -> float:
        """The expected false alarms counting every window once.

        On version 1 it coincides with `expected_false_alarms`. On the P0 stretch it does not: three to six models of the same boot score the same baseline of 90-92 windows, and their scores on an agitated window are correlated, so the number of pairs overestimates how many independent windows support the quantile. Both are reported.
        """
        n = self.n_distinct_windows or self.n_windows
        return self.point.alpha * n

    @property
    def resolvable_minima_alpha(self) -> float:
        """The lowest alpha this reference can resolve with five false alarms."""
        return EXPECTED_MIN_FALSE_ALARMS / self.n_windows if self.n_windows else float("nan")

    @property
    def resolvable_min_alarms_per_hour(self) -> float:
        return self.resolvable_minima_alpha * self.point.windows_per_hour

    def threshold_per(self, ref: Reference) -> float:
        """The threshold in the units of the judged run.

        With `per_fold` it is remapped with the centre and scale of THAT RUN's reference. The run's own reference is material allowed for that run and for no other (protocol.Material), and it is the same material on which the harness has already fitted the model: it adds no information the model has not already seen. The quantile, i.e. the part that decides the operating point, stays estimated only on the calibration pool.

        With `per_absolute_fold` nothing is remapped.
        """
        if self.policy == "per_absolute_fold":
            return float(self.absolute_threshold)
        return float(ref.centre + self.standardized_threshold * ref.scale)

    def riga(self) -> dict:
        d = {
            "policy_threshold": self.policy,
            "primary_threshold": self.policy == PRIMARY_POLICY,
            "calibration_source_threshold": self.calibration_source,
            # with the out-of-sample calibration the source is decided, and the
            # row says by whom
            "open_decision_source_threshold": self.in_sample,
            "threshold_source_three_sources": (
                "the pre-registration and the contract say training branch, another rule says "
                "calibration pool, i.e. validation, the protocol says "
                "validation and the model catalogue says training: here the "
                "union is used, as the task asks, and the choice must be written with "
                "its date") if self.in_sample else (
                "decided by the author of the protocol "
                "(amendment of the screening, decision 3): clean stretches "
                "of the training boots that the model did not use to "
                "learn, never the judged boots"),
            "calibration_n_distinct_references": len(self.calibration_sessions),
            "calibration_runs_excluded_for_judged_session":
                self.runs_excluded_for_judged_session,
            "judged_excluded_session_calibration":
                list(self.judged_excluded_sessions),
            "calibration_runs_excluded_for_unreadable_session":
                self.runs_excluded_for_unreadable_session,
            "standardized_threshold": round(self.standardized_threshold, 6),
            "calibration_pool_absolute_threshold": round(self.absolute_threshold, 6),
            "threshold_quantile_used": round(self.quantile_used, 8),
            "threshold_crosses_runs": self.threshold_crosses_runs,
            "not_comparable": self.not_comparable,
            "calibration_n_runs": self.n_run,
            "calibration_n_boots": self.n_boots,
            "calibration_n_windows": self.n_windows,
            "calibration_n_windows_before_embargo": self.n_raw_windows,
            "calibration_removed_windows_embargo": self.removed_windows_embargo,
            "calibration_run_with_inner_boundary": self.run_with_boundary,
            "calibration_embargo_per_side": (embargo_windows()
                                          if self.run_with_boundary else 0),
            "calibration_quantile_saturate_max": self.saturate_max,
            "degenerate_sample_calibration": self.degenerate_sample,
            # With a degenerate sample the threshold is the maximum and fires
            # nothing: the operating point DOES NOT EXIST and the row is read
            # with this mark alongside, never as «zero false alarms».
            "nonexistent_operating_point": self.degenerate_sample,
            # on the sample the quantile comes from, so it is about alpha by
            # construction: it is the check that the quantile happened, not an
            # estimate of the false alarms of the judged run
            "calibration_false_alarms_in_sample": round(self.realized_in_sample, 6),
            # the field tells whether the quantile sample is in sample
            "calibration_in_sample": self.in_sample,
            "resolution_1_over_n_plus_1": round(self.resolution, 8),
            "expected_false_alarms_on_reference": round(self.expected_false_alarms, 3),
            "resolvable_operating_point": self.resolvable,
            "resolvable_minima_alpha": round(self.resolvable_minima_alpha, 8),
            "resolvable_min_alarms_per_hour": round(
                self.resolvable_min_alarms_per_hour, 3),
            "boot_calibration": list(self.calibration_boots),
            "boot_judged": list(self.judged_boots),
            "run_judged": list(self.judged_runs),
            "threshold_version": THRESHOLDS_VERSION,
        }
        if not self.in_sample:
            # The fields of the out-of-sample calibration. The exact names of
            # the sessions and stretches are in the trace of the diagnostics;
            # here the counts, which go into every per-run row.
            d.update({
                "mode_calibration": "out_of_sample",
                "calibration_modes_of_stretches": list(self.calibration_modes),
                "machine_calibration": self.machine,
                "calibration_centre_and_scale": DECLARED_CENTRE_AND_SCALE,
                "calibration_n_distinct_windows": self.n_distinct_windows,
                "expected_false_alarms_on_distinct_windows": round(
                    self.expected_false_alarms_on_distinct_windows, 3),
                "operating_point_resolvable_on_distinct_windows": bool(
                    self.expected_false_alarms_on_distinct_windows >= EXPECTED_MIN_FALSE_ALARMS),
                "calibration_n_stretches": len(self.calibration_stretches),
                "calibration_sessions_of_stretches": sorted(
                    {t[1] for t in self.calibration_stretches}),
                "calibration_embargo_on_stretches": 0,
                "calibration_embargo_on_stretches_why": (
                    "no fold boundary: the baseline is a recording of its "
                    "own, and the stretch before the fault borders only on the "
                    "faulty tail of the same training run, which "
                    "this fold does not judge. The embargo stays on the "
                    "adaptation reference, from which centre and scale come"),
            })
        else:
            d["mode_calibration"] = "in_sample"
        d.update(self.point.riga())
        return d


def operating_point(references: list[Reference], *,
                    alarms_per_hour: float = MAIN_ALARMS_PER_HOUR,
                    decision_unit: str = "system",
                    window_s: float = DECLARED_WINDOW_S,
                    window_from_meta: bool = True) -> OperatingPoint:
    """The operating point, with the number of nodes MEASURED on the reference.

    The name is part of the interface: run_name_free.py looks it up as a string.
    """
    nodes = sorted(r.n_nodes for r in references if r.n_nodes > 0)
    if not nodes:
        raise ValueError(
            "no reference carries the number of nodes: the system quantity "
            "cannot be declared, and declaring only one of the two "
            "is the defect that the two quantities in one row close")
    median = int(np.median(nodes))
    return OperatingPoint(alarms_per_hour=alarms_per_hour,
                          decision_unit=decision_unit,
                          window_s=window_s, n_nodes=median,
                          window_from_meta=window_from_meta)


def _fold_quantile(raw: np.ndarray, std: np.ndarray, policy: str,
                   point: OperatingPoint):
    """The quantile and its two saturations, in one place only.

    Extracted from `calibrate` without changing a line of arithmetic, because `calibrate_out_of_sample` uses it too, and two copies of the same rule diverge. Return (q, standardised threshold, absolute threshold, sample used, saturates, false alarms realised on the sample, degenerate).
    """
    q = 1.0 - point.alpha
    threshold_std = float(np.quantile(std, q))
    threshold_abs = float(np.quantile(raw, q))
    # Saturation is judged on the sample the threshold really comes from.
    sample = std if policy == "per_fold" else raw
    threshold_used = threshold_std if policy == "per_fold" else threshold_abs
    saturates = bool(threshold_used >= float(np.max(sample)))
    realised = float(np.mean(sample > threshold_used))
    # TWO WAYS OF SATURATING, AND THEY ARE NOT THE SAME THING. If the sample is
    # DEGENERATE, i.e. all the clean scores are equal, every quantile is the
    # maximum and no threshold exists: it is a property of the model, not of the
    # fold. It happens to the null model, which is a FLOOR and must keep its row,
    # because a number without its floor next to it is not published. That row is
    # MARKED and not thrown away, and it is read knowing that its zero false
    # alarms is zero by construction: zero false alarms is never reported as
    # zero. If instead the sample has spread and the quantile still falls on the
    # maximum, the fault lies with the LENGTH of the reference at that alpha, and
    # the operating point does not exist on this bench: there the cell fails.
    degenerate = bool(float(np.max(sample)) <= float(np.min(sample)))
    return q, threshold_std, threshold_abs, sample, saturates, realised, degenerate


def calibrate(references: list[Reference], point: OperatingPoint, *,
              policy: str = PRIMARY_POLICY,
              judged_boots: tuple[str, ...] = (),
              judged_runs: tuple[str, ...] = (),
              judged_sessions: tuple[str, ...] = (),
              calibration_source: str = DECLARED_CALIBRATION_SOURCE,
              calibration_pool_counts: dict | None = None) -> Calibration:
    """The threshold of the fold from the references of the calibration pool.

    The quantile is the empirical `1 - alpha`, not an extrapolated tail. The POT with the GPD branch is not used here, and the reason is arithmetic and measured: at the initial quantile 0.98 with five exceedances at least 251 reference windows are needed, and zero runs out of 57 reach them, minimum 41, maximum 233, median 106. A POT that always falls back on the quantile is the quantile with a name that promises something else.
    """
    if policy not in PER_FOLD_POLICIES:
        raise ValueError(
            f"policy {policy!r} is not a per-fold calibration: the two are "
            f"{PER_FOLD_POLICIES}")
    if calibration_source not in CALIBRATION_SOURCES:
        raise ValueError(
            f"undeclared calibration_source {calibration_source!r}: the three are "
            f"{CALIBRATION_SOURCES}")
    usable = [r for r in references if r.n > 0]
    if not usable:
        raise ValueError(
            "the calibration pool is empty after the embargo: there is nothing "
            "to estimate the threshold on, and estimating it elsewhere would be pooled_pot")

    raw = np.concatenate([r.scores for r in usable])
    std = np.concatenate([r.standardized() for r in usable])
    (q, threshold_std, threshold_abs, sample, saturates, realised,
     degenerate) = _fold_quantile(raw, std, policy, point)

    boots = tuple(sorted({r.boot for r in usable}))
    return Calibration(
        policy=policy,
        point=point,
        standardized_threshold=threshold_std,
        absolute_threshold=threshold_abs,
        quantile_used=q,
        n_run=len(usable),
        n_boots=len(boots),
        n_windows=int(sample.size),
        n_raw_windows=int(sum(r.n_raw for r in usable)),
        removed_windows_embargo=int(sum(r.removed_windows for r in references)),
        run_with_boundary=int(sum(1 for r in references if r.inner_boundary)),
        saturate_max=saturates,
        degenerate_sample=degenerate,
        realized_in_sample=realised,
        calibration_run=tuple(sorted(r.run for r in usable)),
        calibration_boots=boots,
        judged_boots=tuple(sorted(judged_boots)),
        judged_runs=tuple(sorted(judged_runs)),
        n_median_nodes=point.n_nodes,
        calibration_source=calibration_source,
        calibration_sessions=tuple(sorted({r.reference_session for r in usable})),
        judged_sessions=tuple(sorted(judged_sessions)),
        not_comparable=False,
        threshold_crosses_runs=False,
        # the counts of the exclusion come from `calibration_pool`, which is the
        # only place where the exclusion happens: if the caller does not pass
        # them, the row declares it with a zero and check 3b stays the net
        runs_excluded_for_judged_session=int(
            (calibration_pool_counts or {}).get("runs_excluded_for_judged_session", 0)),
        judged_excluded_sessions=tuple(sorted(
            (calibration_pool_counts or {}).get("judged_excluded_sessions", ()))),
        runs_excluded_for_unreadable_session=int(
            (calibration_pool_counts or {}).get("runs_excluded_for_unreadable_session", 0)),
    )


def calibrate_out_of_sample(references: list[Reference], point: OperatingPoint, *,
                            policy: str = PRIMARY_POLICY,
                            machine: str = "",
                            judged_boots: tuple[str, ...] = (),
                            judged_runs: tuple[str, ...] = (),
                            judged_sessions: tuple[str, ...] = (),
                            calibration_source: str = DECLARED_CALIBRATION_SOURCE,
                            calibration_pool_counts: dict | None = None,
                            adaptation_stretches: tuple[tuple, ...] = (),
                            judged_adaptation_stretches: tuple[tuple, ...] = (),
                            judged_recordings: tuple[str, ...] = (),
                            ) -> Calibration:
    """The threshold of the fold from the out-of-sample STRETCHES of the pool of one machine.

    Same arithmetic as `calibrate` (`_fold_quantile`), a different sample: every reference enters with the scores of its stretch, standardised with the centre and scale of its adaptation reference (`Reference.standardizzati_taratura`). A reference without a stretch does not enter: it belongs to version 1, and mixing it in here would put back a piece of in-sample sample.
    """
    if policy not in PER_FOLD_POLICIES:
        raise ValueError(
            f"policy {policy!r} is not a per-fold calibration: the two are "
            f"{PER_FOLD_POLICIES}")
    if calibration_source not in CALIBRATION_SOURCES:
        raise ValueError(
            f"undeclared calibration_source {calibration_source!r}: the three are "
            f"{CALIBRATION_SOURCES}")
    without = [r.run for r in references if not r.out_of_sample]
    if without:
        raise ValueError(
            f"{len(without)} references without an out-of-sample stretch "
            f"({sorted(without)[:3]}): they belong to version 1 and their sample "
            "is in sample, so they are not mixed in here")
    usable = [r for r in references if r.n_calibration > 0 and r.n > 0]
    if not usable:
        raise ValueError(
            "no out-of-sample stretch with windows: there is nothing to "
            "estimate the threshold on, and estimating it on the adaptation reference "
            "would be the in-sample calibration this version removes")
    raw = np.concatenate([r.raw_sample() for r in usable])
    std = np.concatenate([r.calibration_standardized() for r in usable])
    (q, threshold_std, threshold_abs, sample, saturates, realised,
     degenerate) = _fold_quantile(raw, std, policy, point)
    # the distinct windows: (recording, window), counted once even when
    # several models score the same baseline
    distinct: set[tuple[str, int]] = set()
    for r in usable:
        first, past_end = r.calibration_stretch
        # the stretch is an interval: the missing windows inside are counted
        # from the real number of scores, not from the width, so as not to inflate
        if past_end - first == r.n_calibration:
            distinct.update((r.calibration_recording, w) for w in range(first, past_end))
        else:
            distinct.update((r.calibration_recording + "#" + r.run, i)
                            for i in range(r.n_calibration))
    boots = tuple(sorted({r.boot for r in usable}))
    return Calibration(
        policy=policy,
        point=point,
        standardized_threshold=threshold_std,
        absolute_threshold=threshold_abs,
        quantile_used=q,
        n_run=len(usable),
        n_boots=len(boots),
        n_windows=int(sample.size),
        # the windows of the stretches before removing the non-finite scores: the row
        # writes them under the name
        # `calibration_n_windows_before_embargo`, but on the stretches there is no
        # embargo (out_of_sample_reference)
        n_raw_windows=int(sum(r.n_raw_calibration for r in usable)),
        # the embargo counted is the one on the adaptation reference, i.e. on
        # the centre-and-scale sample: check 6 verifies it
        removed_windows_embargo=int(sum(r.removed_windows for r in references)),
        run_with_boundary=int(sum(1 for r in references if r.inner_boundary)),
        saturate_max=saturates,
        degenerate_sample=degenerate,
        realized_in_sample=realised,
        calibration_run=tuple(sorted(r.run for r in usable)),
        calibration_boots=boots,
        judged_boots=tuple(sorted(judged_boots)),
        judged_runs=tuple(sorted(judged_runs)),
        n_median_nodes=point.n_nodes,
        calibration_source=calibration_source,
        # `calibration_sessions` stays what it was: the distinct references on
        # which the models of the pool adapted. The sessions of the stretches
        # are in `calibration_stretches`.
        calibration_sessions=tuple(sorted({r.reference_session for r in usable})),
        judged_sessions=tuple(sorted(judged_sessions)),
        not_comparable=False,
        threshold_crosses_runs=False,
        runs_excluded_for_judged_session=0,
        judged_excluded_sessions=(),
        runs_excluded_for_unreadable_session=int(
            (calibration_pool_counts or {}).get("runs_excluded_for_unreadable_session", 0)),
        in_sample=False,
        machine=str(machine),
        n_distinct_windows=len(distinct),
        calibration_modes=tuple(sorted({r.calibration_mode for r in usable})),
        calibration_stretches=tuple(sorted(
            (r.run, r.calibration_session, r.calibration_recording,
             int(r.calibration_stretch[0]), int(r.calibration_stretch[1]), r.n_calibration)
            for r in usable)),
        adaptation_stretches=tuple(sorted(adaptation_stretches)),
        judged_adaptation_stretches=tuple(sorted(judged_adaptation_stretches)),
        judged_recordings=tuple(sorted(judged_recordings)),
    )


def calibrate_pooled_pot(references: list[Reference], point: OperatingPoint, *,
                         judged_boots: tuple[str, ...] = (),
                         judged_runs: tuple[str, ...] = ()) -> Calibration:
    """The FORBIDDEN policy, marked, to measure how much it moved the false alarms.

    It exists for one reason only: without the marked row one does not know by how much the tables of the night are off scale. The pool here contains ALL the runs passed, the judged one included, and the row says so with `not_comparable=true` and `threshold_crosses_run=true`. It enters no ranking and is not in the same row as a number produced with per-fold calibration.

    TWO WARNINGS, because this is not the `pooled_pot` of the harness. First: here the scores arrive AFTER the embargo, while `evaluate_all` uses the whole scores. It serves to isolate a single variable, the stacking rule, instead of comparing two things that differ in two points. Second: `thresholds.pooled_pot` aims at its `q_risk=1e-3` hard-wired in the signature and not at the declared alpha, so its nominal level is a THIRD number with respect to the operating point: with the 10 s window there are 360 windows in an hour, so `1e-3` per window is 0.36 alarms per hour and not 1. For the comparison as shipped one calls `evaluate_all(threshold='pooled_pot')`, and that is what test 10 does.
    """
    from ros2_anomaly.detectors.broken_correlation import thresholds as T
    usable = [r for r in references if r.n > 0]
    if not usable:
        raise ValueError("pooled_pot without runs: nothing to stack")
    thr_std, _ = T.pooled_pot([r.scores for r in usable])
    raw = np.concatenate([r.scores for r in usable])
    std = np.concatenate([r.standardized() for r in usable])
    boots = tuple(sorted({r.boot for r in usable}))
    return Calibration(
        policy="pooled_pot",
        point=point,
        standardized_threshold=float(thr_std),
        absolute_threshold=float(np.quantile(raw, 1.0 - point.alpha)),
        # pooled_pot does NOT aim at the declared alpha: it aims at its q_risk=1e-3
        # hard-wired in thresholds.pooled_pot, which is a third number. Declared.
        quantile_used=float("nan"),
        n_run=len(usable),
        n_boots=len(boots),
        n_windows=int(std.size),
        n_raw_windows=int(sum(r.n_raw for r in usable)),
        removed_windows_embargo=int(sum(r.removed_windows for r in references)),
        run_with_boundary=int(sum(1 for r in references if r.inner_boundary)),
        saturate_max=bool(thr_std >= float(np.max(std))),
        degenerate_sample=bool(float(np.max(std)) <= float(np.min(std))),
        realized_in_sample=float(np.mean(std > thr_std)),
        calibration_run=tuple(sorted(r.run for r in usable)),
        calibration_boots=boots,
        judged_boots=tuple(sorted(judged_boots)),
        judged_runs=tuple(sorted(judged_runs)),
        n_median_nodes=point.n_nodes,
        calibration_source="all_runs_including_judged",
        calibration_sessions=tuple(sorted({r.reference_session for r in usable})),
        judged_sessions=tuple(sorted(judged_boots)),
        not_comparable=True,
        threshold_crosses_runs=True,
    )


# ------------------------------------------------------- the internal condition

def internal_check(calibration: Calibration, references: list[Reference], *,
                   min_boots: int | None = None,
                   ) -> tuple[bool, tuple[str, ...]]:
    """The verifiable condition on the internal state of the calibration.

    Six checks (seven with the out-of-sample one). If one does not pass the cell is FAILED and the row is not a result: it is the rule born from the error of a threshold that had killed the name-free model too.
    """
    if min_boots is None:
        min_boots = core.MIN_CALIBRATION_BOOTS
    reasons: list[str] = []

    # 1. The pool exists.
    if calibration.n_run < 1 or calibration.n_windows < 1:
        reasons.append(
            f"empty calibration pool: {calibration.n_run} runs, "
            f"{calibration.n_windows} windows")

    # 2. Enough boots. With a single calibration boot the 95 per cent relative
    # error on the threshold in simulation is 39.1 per cent, i.e. the operating
    # point declared at one alarm per hour would be worth between 0.6 and 1.4.
    if calibration.n_boots < min_boots:
        # if the exclusion of the judged references removed material, its
        # number goes into the reason: «few boots» without the why would send
        # one looking for the fault in the wrong place
        why = ""
        if calibration.runs_excluded_for_judged_session:
            why = (f", after {calibration.runs_excluded_for_judged_session} "
                   "runs left the pool because their reference session "
                   "is that of a judged run "
                   f"{list(calibration.judged_excluded_sessions)}")
        reasons.append(
            f"{calibration.n_boots} calibration boots against the "
            f"{min_boots} the threshold requires: with only one the 95 per "
            f"cent relative error on the threshold is 39.1 per cent"
            f"{why}")

    # 3. No overlap between who calibrates and who is judged. It is the check
    #    that tells this policy apart from pooled_pot, and it is done on the
    #    lists, not on trust.
    common_boots = set(calibration.calibration_boots) & set(calibration.judged_boots)
    if common_boots:
        reasons.append(
            f"boots that calibrate and are judged together: {sorted(common_boots)}")
    common_runs = set(calibration.calibration_run) & set(calibration.judged_runs)
    if common_runs:
        reasons.append(f"runs that calibrate and are judged together: {sorted(common_runs)}")

    # 3b. No reference SESSION in common between who calibrates and who is
    # judged. The check on the run names is not enough, and the reason is in the
    # data: the `baseline_session` of P3 is `sessions/pool_robot` for ALL the
    # runs, so the threshold would be estimated on the same material on which
    # the judged run's model is fitted. P3 and P4 contain the baseline of the
    # SAME boot as the test run, and here the cell fails instead of producing a
    # number. On P0 the references are the `__pre` of different runs and on P1
    # the `__baseline` of different blocks: there the check passes. Verified on
    # the three meta.json of the same run.
    # 3b holds for the IN-SAMPLE calibration, where the quantile sample WAS the
    # adaptation reference. Out of sample the quantile comes from the stretches,
    # and two models adapting on the same training baseline (P1 of simulation,
    # where the judged run of 120 and a training run can both have the baseline
    # of 122) carry nothing of the judged run into the threshold: there the
    # danger is that a STRETCH falls on the adaptation material of a judged run,
    # and that is check 7.
    common_sessions = set(calibration.calibration_sessions) & set(calibration.judged_sessions)
    if common_sessions and calibration.in_sample:
        reasons.append(
            "the reference session of a judged run is also in the calibration "
            f"pool: {sorted(common_sessions)}. The threshold would be estimated "
            "on the material on which the judged model is fitted")

    # 4. The threshold is a number.
    threshold = (calibration.standardized_threshold
                 if calibration.policy != "per_absolute_fold"
                 else calibration.absolute_threshold)
    if not np.isfinite(threshold):
        reasons.append(f"non-finite threshold: {threshold!r}")

    # 5. The quantile is not the maximum of the sample. If it is, the threshold
    #    is not an operating point: it is the observed maximum, and nothing
    #    crosses it. It is the measured mechanism of the 0.995 quantile on
    #    short references. DECLARED EXCEPTION: a DEGENERATE sample, i.e. all
    #    the clean scores equal, is not a defect of the fold but a property of
    #    the model, and it happens to the null model, which is a FLOOR and
    #    must keep its row. That row passes MARKED, and the mark says that its
    #    zero false alarms is zero by construction.
    if calibration.saturate_max and not calibration.degenerate_sample:
        reasons.append(
            f"the quantile {calibration.quantile_used:.6f} coincides with the maximum "
            f"of the calibration sample over {calibration.n_windows} windows: at "
            f"this alpha the reference has no resolution (at least "
            f"{EXPECTED_MIN_FALSE_ALARMS} expected false alarms are needed, there are "
            f"{calibration.expected_false_alarms:.2f})")

    # 6. The embargo happened where there was a boundary. It is the negative
    # check of the mechanism: an embargo that removes nothing where the boundary
    # exists did not happen, and the row must be thrown away, not interpreted
    # (the same form as the check of the adapter that counts the loaded
    # modules).
    with_boundary = [r for r in references if r.inner_boundary]
    if with_boundary:
        expected = embargo_windows()
        wrong = [r.run for r in with_boundary
                 if r.removed_windows not in (expected, r.n_raw)]
        if wrong:
            reasons.append(
                f"embargo not applied on {len(wrong)} references with an "
                f"internal boundary in the recording: {sorted(wrong)[:3]}")
        if calibration.removed_windows_embargo == 0:
            reasons.append(
                f"{len(with_boundary)} references have the boundary inside the "
                "recording and the embargo removed zero windows: "
                "the embargo did not happen")

    # 7. No calibration window inside those used to adapt, and none inside what
    # is judged. It holds for the out-of-sample calibration, and it is the
    # condition that makes it so: without this check «out of sample» would be a
    # name. It is done on the WINDOWS and not on the session names, for the
    # reason protocol.Bench writes: the `__pre` and the `__test` of a run are
    # two sessions with two names and the same recording, and the `__pre` is a
    # prefix of the `__test`. A stretch taken from the `__test` of P0 would pass
    # a check on the names and would be entirely in sample.
    if not calibration.in_sample:
        reasons.extend(_out_of_sample_check(calibration, references))

    return (not reasons), tuple(reasons)


def _overlap(a: tuple, b: tuple) -> bool:
    """Do two half-open stretches (recording, first, past_end) touch?"""
    return a[0] == b[0] and a[1] < b[2] and b[1] < a[2]


def _out_of_sample_check(calibration: Calibration,
                         references: list[Reference]) -> list[str]:
    """Check 7, in full. Return the reasons, empty if it passes."""
    reasons: list[str] = []
    without = [r.run for r in references if not r.out_of_sample]
    if without:
        reasons.append(
            f"7. {len(without)} pool references without an out-of-sample "
            f"stretch: {sorted(without)[:3]}")
    if not calibration.calibration_stretches:
        reasons.append("7. the calibration declares itself out of sample and carries "
                       "no stretch: it cannot be verified, so it does not pass")
        return reasons
    # 7a. every stretch against EVERY adaptation material, of the pool and of
    #     the judged runs. A stretch inside the adaptation of ITS model is the
    #     in-sample sample; inside that of another pool model it is a piece of
    #     threshold estimated on windows a pool model has learnt; inside that
    #     of a judged run it is the threshold estimated on the material on
    #     which the judged model is fitted, i.e. 3b.
    adaptation = ([("calibration_pool",) + tuple(t) for t in calibration.adaptation_stretches]
                  + [("judged",) + tuple(t)
                     for t in calibration.judged_adaptation_stretches])
    if not calibration.adaptation_stretches:
        reasons.append("7a. the adaptation stretches of the calibration pool are not "
                       "declared: the overlap cannot be verified")
    overlapping = []
    for run, session, rec, first, past_end, _n in calibration.calibration_stretches:
        for who, run_a, sess_a, rec_a, first_a, past_end_a in adaptation:
            if _overlap((rec, first, past_end), (rec_a, first_a, past_end_a)):
                overlapping.append(
                    f"stretch {session}[{first},{past_end}) of {run} inside "
                    f"the {who} adaptation {sess_a}[{first_a},{past_end_a}) of {run_a}")
    if overlapping:
        reasons.append(f"7a. {len(overlapping)} calibration stretches fall on "
                       f"windows used to adapt: {overlapping[:3]}")
    # 7b. no stretch in a judged recording: the judged run never calibrates
    #     itself, not even on the clean part before its fault (T19: the
    #     `__pre` of a judged run serves only that run)
    judged = set(calibration.judged_recordings)
    self_calibrated = sorted({t[2] for t in calibration.calibration_stretches if t[2] in judged})
    if self_calibrated:
        reasons.append(f"7b. calibration stretches inside judged recordings: "
                       f"{self_calibrated[:3]}")
    if not judged:
        reasons.append("7b. the judged recordings are not declared: "
                       "that the judged run does not calibrate itself cannot be verified")
    # 7c. no empty stretch or stretch of an undeclared mode
    empty = [t[0] for t in calibration.calibration_stretches if t[5] <= 0 or t[4] <= t[3]]
    if empty:
        reasons.append(f"7c. {len(empty)} stretches without windows: {sorted(empty)[:3]}")
    unknown = sorted(set(calibration.calibration_modes) - set(OUT_OF_SAMPLE_MODES))
    if unknown:
        reasons.append(f"7c. undeclared calibration modes: {unknown}")
    # 7d. one pool, one machine: on C3 the threshold of one machine is not
    #     estimated on the stretches of the other
    machines = sorted({r.machine for r in references if r.out_of_sample})
    if len(machines) > 1 or (calibration.machine and machines
                             and machines != [calibration.machine]):
        reasons.append(f"7d. the calibration pool of machine {calibration.machine!r} "
                       f"contains stretches of {machines}")
    return reasons


# ------------------------------------------------- the calibration pool, from the folds

def _run_boot_map(dataset: Path) -> dict[str, str]:
    """run -> boot, from `folds.json` and from nowhere else.

    `train_all.load_folds` is the function declared for this, and it raises an error if `folds.json` is missing instead of falling back on the block name. It is imported, not copied.
    """
    from ros2_anomaly.pipeline import train_all as train_all
    return dict(train_all.load_folds(dataset))


def calibration_pool(split, bench, *, present_runs: set[str],
                     judged_runs: set[str],
                     source: str = DECLARED_CALIBRATION_SOURCE,
                     judged_sessions: frozenset[str] | set[str] | None = None,
                     session_of=None,
                     ) -> tuple[tuple[str, ...], dict]:
    """The runs that calibrate the threshold of this fold, and the count of what stays out.

    They are the runs of the TRAINING and VALIDATION boots of the fold, intersected with those the protocol really has on disk. The validation boots are the declared calibration pool (protocol.material); the training ones are there because the task asks for «only the training and calibration boots of the current fold», and because the pre-registration puts the threshold among the statistics of the training branch. The difference between the two pools, i.e. how many windows come from one and how many from the other, is in the count this function returns: if it is decided to calibrate on the validation only, the number to say so is already there.

    THE EXCLUSION OF THE JUDGED REFERENCE SESSIONS, and why it is here. The filter on the run names is not enough. The model is fitted on the `baseline_session` of the meta, and that session does not always belong to a single run: on P1 it is the `__baseline` of the BLOCK, measured on C2_robot/P1 as 19 sessions for 57 runs, up to 4 runs per session; on P3 and P4 it is a single one for the whole protocol (`sessions/pool_sim`, `sessions/pool_robot`, `sessions/pool_robot_sim`). So a training run can bring into the pool the same baseline on which the judged run's model is fitted, and the threshold would be estimated on that material. The runs with a judged reference session leave the pool, here and not later: the pool is the place where it is decided who calibrates, and check 3b of `internal_check` stays the net that rejects if this exclusion did not happen.

    `judged_sessions` (judged sessions) are the reference sessions of the judged runs and `session_of` (session of) is the function that returns the session of a run. The two go together: asking for the exclusion without giving the way to read the sessions is an exclusion that cannot be verified, and here it raises an error instead of passing. Both omitted, the pool comes out unfiltered, as it was before, and check 3b rejects the cell.
    """
    if source not in CALIBRATION_SOURCES:
        raise ValueError(f"undeclared source {source!r}: the three are {CALIBRATION_SOURCES}")
    forbidden_sessions = frozenset(judged_sessions or ())
    if forbidden_sessions and session_of is None:
        raise ValueError(
            "judged_sessions passed without session_of: the exclusion of the "
            "judged reference sessions cannot be verified, and a "
            "condition that is not verified rejects instead of approving")
    index = bench.per_name()
    if source == "only_validation":
        boots = tuple(split.validation)
    elif source == "only_training":
        boots = tuple(split.training)
    else:
        boots = tuple(split.training) + tuple(split.validation)
    wanted: list[str] = []
    count = {"source": source,
             "training_boots": len(split.training),
             "validation_boots": len(split.validation),
             "run_from_training": 0, "run_from_validation": 0,
             "runs_absent_from_protocol": [],
             "active_judged_session_exclusion": bool(forbidden_sessions),
             "n_judged_sessions": len(forbidden_sessions),
             "runs_excluded_for_judged_session": 0,
             "excluded_runs_list": [],
             "judged_excluded_sessions": [],
             "runs_excluded_for_unreadable_session": 0,
             "run_without_readable_session": []}
    excluded_sessions: set[str] = set()
    for name in boots:
        from_validation = name in set(split.validation)
        for r in index[name].run:
            if r in judged_runs:
                # it cannot happen if check_leak has passed, and if it does,
                # check 3 of the internal condition declares it
                continue
            if r not in present_runs:
                count["runs_absent_from_protocol"].append(r)
                continue
            if forbidden_sessions:
                try:
                    session = str(session_of(r))
                except Exception as exc:        # noqa: BLE001
                    session = ""
                    count["run_without_readable_session"].append(
                        f"{r}: {str(exc)[:120]}")
                if not session:
                    # It cannot be established what material the model of this
                    # run is fitted on: it does not enter. Keeping it would be
                    # approving a condition that was not verified.
                    count["runs_excluded_for_unreadable_session"] += 1
                    if f"{r}: " not in "".join(
                            count["run_without_readable_session"]):
                        count["run_without_readable_session"].append(
                            f"{r}: empty baseline_session in the meta")
                    continue
                if session in forbidden_sessions:
                    count["runs_excluded_for_judged_session"] += 1
                    count["excluded_runs_list"].append(r)
                    excluded_sessions.add(session)
                    continue
            wanted.append(r)
            count["run_from_validation" if from_validation
                  else "run_from_training"] += 1
    count["judged_excluded_sessions"] = sorted(excluded_sessions)
    # a run of a sealed or test boot is never in the pool (decision 5)
    core.check_pool_without_sealed(bench, wanted, "thresholds.calibration_pool")
    return tuple(sorted(set(wanted))), count


# ------------------------------------- the out-of-sample pool

def boot_of_session(bench) -> dict[str, str]:
    """session -> boot, only for the boots the bench contains.

    The sealed boots and the reserved are not there (protocol.load_boots keeps them out by default), so a session of theirs has no boot, and the caller treats it as forbidden: it is how the ban on reading them becomes a check and not a promise.
    If they are there (launch datasets, test stage) the verified seal is required.
    """
    core.check_sealed_in_bench(bench, "thresholds.boot_of_session")
    return {s: a.name for a in bench.boots for s in a.sessions()}


def boot_of_run(bench) -> dict[str, str]:
    """run -> boot, from the bench (i.e. from folds.json, like _run_boot_map)."""
    core.check_sealed_in_bench(bench, "thresholds.boot_of_run")
    return {r: a.name for a in bench.boots for r in a.run}


def block_baseline(run_id: str, boot) -> str:
    """The baseline of the run's BLOCK, inside its boot. Empty if there is none.

    A boot can carry several blocks: boot_1790878598 has 153 and 154, with one baseline each. The block is read from the name with `protocol.blocks_in_name`, i.e. matched on `block<digits>` and never by substring. If the block has no baseline of its own and the boot has ONE only, that one is used, which belongs to the same boot: with several baselines and none of the block one does not choose at random, one excludes.
    """
    blocks = set(core.blocks_in_name(run_id))
    own = [b for b in boot.baseline
           if blocks & set(core.blocks_in_name(b))]
    if len(own) == 1:
        return own[0]
    if not own and len(boot.baseline) == 1:
        return boot.baseline[0]
    return ""


def session_stretch(bench, session: str) -> tuple[str, int, int] | None:
    """(recording, first, past_end) of a whole session, in the coordinates of the recording.

    From the geometry of the manifest (protocol.Bench), brought back to the first window of the recording: `__pre` and `__test` of the same run start from the same first_window_id, so the `__pre` becomes [0, n_pre) and the `__test` [0, n_test), which is also how load_aggregated renumbers them. None if the manifest does not carry the session: an overlap that cannot be measured is not approved.
    """
    g = bench.windows.get(session)
    if g is None:
        return None
    return (bench.recording.get(session, session), 0, int(g[1] - g[0]))


def out_of_sample_stretches(split, bench, *, present_runs: set[str],
                            judged_runs: set[str],
                            source: str = DECLARED_CALIBRATION_SOURCE,
                            read_meta=None) -> tuple[list[dict], dict]:
    """The version-2 pool: for every run, what it learns on and what it calibrates on.

    The runs are those of `calibration_pool` (the boots of the source, minus the judged ones), called WITHOUT the per-session exclusion: that exclusion serves version 1, where the quantile sample is the reference itself, and out of sample the verification that counts is on the windows (check 7). Then every run goes through three filters, and whoever does not pass leaves with its reason and its name in the count:
      1. the model adapts on a session of ITS boot or of a TRAINING boot of the split. It is the rule of the P1 of simulation (rule 1 of the screening): the reference is the baseline of another boot, which must be a training one. A sealed or reserved session has no boot in the bench and falls here, BEFORE being read: the P1 of C1 carries four runs of 127 on the sealed baseline of 128, three on the baseline of the test 123 and six on that of the validation 126;
      2. the mode exists (P0_MODE or P1_MODE) and the stretch is a session of the same boot as the run;
      3. the stretch has its geometry in the manifest, for check 7.
    No data is read here: only the metas and the bench. `read_meta` (read meta) is the function that returns the meta of a run.
    """
    if read_meta is None:
        raise ValueError("read_meta is missing: without the metas one does not know "
                         "what each model learns on, and the pool cannot be verified")
    pool, count = calibration_pool(split, bench, present_runs=present_runs,
                                   judged_runs=judged_runs, source=source)
    index = bench.per_name()
    boot_of_sess = boot_of_session(bench)
    boot_of_r = boot_of_run(bench)
    training = set(split.training)
    plan: list[dict] = []
    excluded: dict[str, list[str]] = {
        "adaptation_outside_admitted_boots": [],
        "without_baseline_of_block": [],
        "reference_without_declared_stretch": [],
        "stretch_outside_boot": [],
        "absent_geometry": [],
        "unreadable_meta": [],
    }
    for r in pool:
        boot_name = boot_of_r.get(r)
        if boot_name is None:
            excluded["stretch_outside_boot"].append(f"{r}: run without a boot")
            continue
        a = index[boot_name]
        try:
            meta = read_meta(r)
        except Exception as exc:            # noqa: BLE001
            excluded["unreadable_meta"].append(f"{r}: {str(exc)[:120]}")
            continue
        adapt_path = str(meta.get("baseline_session", ""))
        input_path = str(meta.get("input_session", ""))
        adapt = Path(adapt_path).name
        adapt_boot = boot_of_sess.get(adapt)
        limit = None
        if adapt_boot is None or (adapt_boot != boot_name and adapt_boot not in training):
            excluded["adaptation_outside_admitted_boots"].append(
                f"{r}: {adapt} ({adapt_boot or 'fuori dal banco: sigillata, riservata o ignota'})")
            continue
        if adapt == f"{r}__pre":
            mode = P0_MODE
            stretch = block_baseline(r, a)
            if not stretch:
                excluded["without_baseline_of_block"].append(
                    f"{r}: baseline {list(a.baseline)}")
                continue
            # the pseudo-run reads the baseline from the same folder as the
            # sessions of the meta: it is the only way `repo_root` resolves it
            stretch_path = str(Path(adapt_path).parent / stretch)
        elif adapt.endswith("__baseline"):
            mode = P1_MODE
            stretch = Path(input_path).name
            stretch_path = input_path
            # the end of the `__pre` of the run, in the coordinates of its
            # recording: the stretch does not go beyond it (out_of_sample_reference)
            g_pre = session_stretch(bench, f"{r}__pre")
            limit = (int(g_pre[2]) if g_pre is not None
                     and g_pre[0] == bench.recording.get(stretch, stretch) else None)
        else:
            excluded["reference_without_declared_stretch"].append(f"{r}: {adapt}")
            continue
        if boot_of_sess.get(stretch) != boot_name:
            excluded["stretch_outside_boot"].append(
                f"{r}: {stretch} ({boot_of_sess.get(stretch)})")
            continue
        geo_stretch = session_stretch(bench, stretch)
        geo_adapt = session_stretch(bench, adapt)
        if geo_stretch is None or geo_adapt is None:
            excluded["absent_geometry"].append(f"{r}: {stretch} o {adapt}")
            continue
        plan.append({
            "run": r, "boot": boot_name, "machine": a.machine,
            "mode": mode,
            "adaptation_session": adapt, "adaptation_path": adapt_path,
            "calibration_session": stretch, "calibration_path": stretch_path,
            "calibration_recording": geo_stretch[0],
            "adaptation_stretch": (r, adapt) + tuple(geo_adapt),
            "adaptation_boot": adapt_boot,
            "clean_limit": limit,
        })
    count["out_of_sample"] = {
        "run_in_plan": len(plan),
        "excluded_runs": {k: v for k, v in excluded.items() if v},
        "n_excluded_runs": sum(len(v) for v in excluded.values()),
        "run_with_adaptation_in_other_boot": sorted(
            v["run"] for v in plan if v["adaptation_boot"] != v["boot"]),
    }
    return plan, count


# ------------------------------------------------------- the full round

def _write_pseudo_run(tmp_folder: Path, entry: dict, meta: dict) -> Path:
    """The temporary meta of P0_MODE: same reference, the baseline as input.

    `_prepare_run` reads a meta and nothing else, so the pseudo-run is the REAL meta of the run with two fields changed: the input becomes the baseline of the block and the fault becomes empty, because the baseline is clean by construction. Everything else (reference, window, minimum support) stays that of the run, so the model that scores the stretch is exactly the one that would judge the run. The folder lives in a temporary directory and NEVER in the dataset, which is shared. `entry` is one entry of the plan of out_of_sample_stretches.
    """
    pseudo = dict(meta)
    pseudo["input_session"] = entry["calibration_path"]
    pseudo["anomaly"] = {"time_range_seconds": ""}
    pseudo["fold_thresholds_pseudo_run"] = {
        "run_vera": entry["run"], "threshold_version": THRESHOLDS_VERSION,
        "mode": entry["mode"],
        "why": ("out-of-sample stretch of P0: the model learns from the __pre "
                   "of the run and scores the baseline of the block, which it has "
                   "never seen (thresholds.MODE_P0)")}
    d = Path(tmp_folder) / f"{entry['run']}__pseudo__{entry['calibration_session']}"
    d.mkdir(parents=True, exist_ok=False)
    (d / "meta.json").write_text(json.dumps(pseudo, sort_keys=True))
    return d


def _item_key(entry: dict) -> str:
    """The cache entry of a pool run: run, adaptation, stretch and mode."""
    return "|".join((entry["run"], entry["adaptation_session"],
                     entry["calibration_session"], entry["mode"]))


def calibrate_out_of_sample_per_fold(*, dataset: Path, protocol: str, model: str,
                                     split, bench,
                                     judged_boots: tuple[str, ...],
                                     policy: str = PRIMARY_POLICY,
                                     model_kwargs: dict | None = None,
                                     metric_allowlist=None,
                                     alarms_per_hour: float = MAIN_ALARMS_PER_HOUR,
                                     decision_unit: str = "system",
                                     calibration_source: str = DECLARED_CALIBRATION_SOURCE,
                                     cache: Path | str | None = None,
                                     md5_dataset: str = "", code_md5: str = ""
                                     ) -> dict:
    """Pass 1 of version 2: one threshold per machine, and the trace.

    It is the first half of `evaluate_per_fold`, separated so that one can calibrate without judging: of the judged runs only the metas are read here, no data and no metric. It returns a dict with `calibrations` (machine -> Calibration), `references` (machine -> list of Reference), `judged`, `judged_info`, `window_s` and `diagnostics`, which carries the fields the worker copies plus `trace` and `calibration_per_machine`.
    """
    import tempfile
    import time
    from ros2_anomaly.detectors.broken_correlation.eval_harness import _prepare_run

    dataset = Path(dataset)
    folder = dataset / protocol
    if not folder.is_dir():
        raise FileNotFoundError(f"missing protocol: {folder}")
    present = {d.name for d in folder.iterdir() if (d / "meta.json").is_file()}
    if not present:
        raise FileNotFoundError(f"no run with meta.json in {folder}")

    run_boot = _run_boot_map(dataset)
    index = bench.per_name()
    boot_of_sess = boot_of_session(bench)
    boot_of_r = boot_of_run(bench)
    training = set(split.training)
    judged: list[str] = []
    for name in judged_boots:
        judged.extend(r for r in index[name].run if r in present)
    judged = sorted(set(judged))
    if not judged:
        raise ValueError(
            f"no judged run present in {protocol} for the boots "
            f"{list(judged_boots)}: the cell has nothing to measure")

    extra = {}
    if metric_allowlist:
        extra["metric_allowlist"] = tuple(metric_allowlist)

    def _read_meta(run_id: str) -> dict:
        return json.loads((folder / run_id / "meta.json").read_text())

    # --- the judged runs: meta, machine and rule 1, BEFORE reading data ---
    # A meta that cannot be read makes the cell fail, as in version 1. Then rule
    # 1 of the screening: the model of the judged run adapts on a session of its
    # boot or of a training boot. The P1 of C1 violates it in two runs of 160,
    # which adapt on the baseline of 164, i.e. on the TEST of the split: the
    # cell fails here, with the names of the runs, instead of reading the test
    # and producing a number with the validation label. The repair is to rewrite
    # the metas of the P1 of simulation.
    window = DECLARED_WINDOW_S
    from_meta = False
    judged_info: dict[str, dict] = {}
    judged_sessions: list[str] = []
    forbidden: list[str] = []
    for run_id in judged:
        try:
            m = _read_meta(run_id)
        except Exception as exc:        # noqa: BLE001
            raise RuntimeError(
                f"meta.json of the judged run {run_id} unreadable "
                f"({str(exc)[:160]}): without its reference session one "
                "does not know what material its model is fitted on, and the "
                "cell fails instead of calibrating on an unverified pool") from exc
        path = str(m.get("baseline_session", ""))
        if not path:
            raise RuntimeError(
                f"the judged run {run_id} does not declare baseline_session: "
                "one does not know what material its model is fitted on")
        adapt = Path(path).name
        boot = boot_of_r.get(run_id) or run_boot.get(run_id, "FOLD_UNKNOWN")
        adapt_boot = boot_of_sess.get(adapt)
        if adapt_boot is None or (adapt_boot != boot and adapt_boot not in training):
            forbidden.append(f"{run_id} adapts on {adapt} "
                             f"({adapt_boot or 'outside the bench: sealed, reserved or unknown'})")
        judgment = Path(str(m.get("input_session", ""))).name
        judged_info[run_id] = {
            "boot": boot,
            "machine": index[boot].machine if boot in index else "?",
            "adaptation_session": adapt,
            "adaptation_boot": adapt_boot,
            "judgement_session": judgment,
        }
        judged_sessions.append(path)
        if m.get("window_size_s") and not from_meta:
            window = float(m["window_size_s"])
            from_meta = True
    if forbidden:
        raise RuntimeError(
            "RULE 1 OF THE SCREENING VIOLATED, the cell failed before "
            f"reading any data: {len(forbidden)} judged runs adapt outside "
            "their boot and the training boots (test of the split, sealed "
            "boots and reserved are never read): "
            + "; ".join(forbidden))
    distinct_judged_sessions = frozenset(judged_sessions)

    # The material of the judged runs for check 7: what they adapt on and
    # which recordings they judge. The geometry comes from the bench: a judged
    # session the manifest does not carry cannot be verified.
    judged_adapt_stretches = []
    judged_recordings: set[str] = set()
    for run_id, info in sorted(judged_info.items()):
        g = session_stretch(bench, info["adaptation_session"])
        if g is None:
            raise RuntimeError(
                f"the adaptation session {info['adaptation_session']} "
                f"of the judged run {run_id} has no geometry in the manifest: "
                "that no calibration stretch falls on it cannot be verified")
        judged_adapt_stretches.append((run_id, info["adaptation_session"]) + g)
        # the recording the run JUDGES: on P0 it coincides with that of its
        # reference, on P1 the reference is a baseline and its overlap is
        # verified on the windows (7a), not here (7b)
        judged_recordings.add(bench.recording.get(info["judgement_session"],
                                                      info["judgement_session"]))
    machines = sorted({info["machine"] for info in judged_info.values()})

    # --- the pool, BEFORE the fits ------------------------------------------
    plan, calibration_pool_counts = out_of_sample_stretches(
        split, bench, present_runs=present, judged_runs=set(judged),
        source=calibration_source, read_meta=_read_meta)
    # THE POOL IS SPLIT PER MACHINE. On C3 the threshold of a robot run is
    # estimated on the robot stretches and that of a simulation run on the
    # simulation stretches: the two machines have 151 and 31 median nodes and
    # scores of different scale, and a quantile on the mixed pool would be
    # calibrated on the more agitated bench. On C1 and C2 the machine is one
    # and the split changes nothing. Only the machines with judged runs are
    # calibrated: the fits of a pool nobody uses are wasted time.
    per_machine = {m: [v for v in plan if v["machine"] == m] for m in machines}
    for m in machines:
        boots_m = sorted({v["boot"] for v in per_machine[m]})
        if len(boots_m) < core.MIN_CALIBRATION_BOOTS:
            raise RuntimeError(
                "CALIBRATION POOL BELOW THE MINIMUM, the cell failed and the "
                f"row is not a result: machine {m!r} has "
                f"{len(boots_m)} calibration boots ({boots_m}) against the "
                f"{core.MIN_CALIBRATION_BOOTS} the protocol requires "
                "(protocol, MIN_CALIBRATION_BOOTS). Runs excluded from the out-of-sample pool: "
                f"{calibration_pool_counts['out_of_sample']['excluded_runs']}")

    key = ""
    from_cache: dict[str, Reference] = {}
    use_cache = bool(cache) and bool(md5_dataset) and bool(code_md5)
    if use_cache:
        key = out_of_sample_calibration_key(
            dataset=dataset.name, protocol=protocol, model=model,
            model_kwargs=model_kwargs, metric_allowlist=metric_allowlist,
            md5_dataset=md5_dataset, code_md5=code_md5)
        from_cache = read_calibration_cache(cache, key)

    # --- pass 1: one model per pool run, and its stretch ---------------------
    # ONE REFERENCE PER RUN, NOT PER SESSION, and the count does not inflate.
    # The quantile sample are the STRETCHES, and the stretch belongs to the run:
    # on P1 two runs on the same baseline have the same model but two different
    # `__test`. On P0 several models of the same boot score the same baseline,
    # and there the windows are counted twice, as pairs and as distinct windows
    # (Calibration.n_finestre_distinte).
    references: dict[str, list[Reference]] = {m: [] for m in machines}
    new: dict[str, Reference] = {}
    failed: dict[str, str] = {}
    empty: list[str] = []
    n_from_cache = 0
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="run_pseudo_thresholds_") as tmp:
        for m in machines:
            for item in per_machine[m]:
                k = _item_key(item)
                if k in from_cache:
                    r = from_cache[k]
                    n_from_cache += 1
                else:
                    try:
                        meta = _read_meta(item["run"])
                        rd = (_write_pseudo_run(Path(tmp), item, meta)
                              if item["mode"] == P0_MODE else folder / item["run"])
                        prep = _prepare_run(rd, model,
                                            model_kwargs=(model_kwargs or None),
                                            repo_root=dataset, **extra)
                        r = out_of_sample_reference(
                            prep, boot=item["boot"], meta=meta,
                            run_id=item["run"], mode=item["mode"], machine=m,
                            adaptation_session=item["adaptation_session"],
                            calibration_session=item["calibration_session"],
                            calibration_recording=item["calibration_recording"],
                            clean_limit=item.get("clean_limit"))
                    except Exception as exc:    # noqa: BLE001
                        # a reference that cannot be prepared is COUNTED, with its name
                        failed[item["run"]] = str(exc)[:200]
                        continue
                    new[k] = r
                if r.n_calibration == 0 or r.n == 0:
                    empty.append(item["run"])
                    continue
                references[m].append(r)
    seconds = time.monotonic() - t0
    if use_cache and new:
        write_calibration_cache(cache, key, {**from_cache, **new})

    # --- one threshold per machine, each with its check ----------------------
    used = {r.run for rs in references.values() for r in rs}
    calibration_pool_adapt_stretches = tuple(v["adaptation_stretch"] for v in plan
                                 if v["run"] in used)
    calibrations: dict[str, Calibration] = {}
    for m in machines:
        refs = references[m]
        if not refs:
            raise RuntimeError(
                f"none of the {len(per_machine[m])} pool references "
                f"of machine {m!r} was prepared with a stretch: "
                f"first error {next(iter(failed.values()), '')}; empty "
                f"stretches {empty[:3]}")
        point = operating_point(refs, alarms_per_hour=alarms_per_hour,
                                decision_unit=decision_unit,
                                window_s=window, window_from_meta=from_meta)
        t = calibrate_out_of_sample(
            refs, point, policy=policy, machine=m,
            judged_boots=tuple(judged_boots),
            judged_runs=tuple(judged),
            judged_sessions=tuple(sorted(distinct_judged_sessions)),
            calibration_source=calibration_source, calibration_pool_counts=calibration_pool_counts,
            adaptation_stretches=calibration_pool_adapt_stretches,
            judged_adaptation_stretches=tuple(judged_adapt_stretches),
            judged_recordings=tuple(sorted(judged_recordings)))
        ok, reasons = internal_check(t, refs)
        if not ok:
            raise RuntimeError(
                "INTERNAL CONDITION OF THE CALIBRATION NOT SATISFIED, the cell "
                f"failed and the row is not a result [machine {m}]: "
                + "; ".join(reasons))
        calibrations[m] = t

    # --- the trace, with the exact names (rule 4 of the screening) -----------
    # The downstream check of the worker reads HERE which runs were judged, what
    # the pool models adapted on and on which sessions and stretches the
    # calibration was made. The names are those of the manifest and of
    # protocol.Boot, without the `sessions/` folder. `read_sessions` is the
    # union of everything this cell reads or has read, including the failed fits
    # and the references served from the cache: the threshold depends on those
    # too, and the check must see them.
    attempted = [v for m in machines for v in per_machine[m]]
    trace = {
        "judged_runs": list(judged),
        "judged": {k: dict(v) for k, v in sorted(judged_info.items())},
        "judged_adaptation_sessions": sorted(
            {v["adaptation_session"] for v in judged_info.values()}),
        "judgement_sessions": sorted(
            {v["judgement_session"] for v in judged_info.values()}),
        "calibration_pool_per_machine": {
            m: [{"run": r.run, "boot": r.boot,
                 "mode": r.calibration_mode,
                 "adaptation_session": r.adaptation_session,
                 "calibration_session": r.calibration_session,
                 "calibration_stretch": [int(r.calibration_stretch[0]),
                                     int(r.calibration_stretch[1])],
                 "n_calibration_windows": r.n_calibration,
                 "n_windows_calibration_before_not_finite": r.n_raw_calibration,
                 "n_series_never_seen_in_stretch": r.n_series_never_seen_calibration}
                for r in sorted(references[m], key=lambda x: x.run)]
            for m in machines},
        "calibration_pool_adapted_runs": sorted(used),
        "calibration_pool_adaptation_sessions": sorted(
            {r.adaptation_session for rs in references.values() for r in rs}),
        "calibration_sessions": sorted(
            {r.calibration_session for rs in references.values() for r in rs}),
        "read_sessions": sorted(
            {v["adaptation_session"] for v in judged_info.values()}
            | {v["judgement_session"] for v in judged_info.values()}
            | {v["adaptation_session"] for v in attempted}
            | {v["calibration_session"] for v in attempted}),
        "runs_excluded_from_calibration_pool": calibration_pool_counts["out_of_sample"]["excluded_runs"],
        "calibration_pool_failed_runs": dict(failed),
        "run_with_empty_stretch": sorted(empty),
    }
    calibration_rows = {m: t.riga() for m, t in calibrations.items()}
    if len(machines) == 1:
        calibration_row = calibration_rows[machines[0]]
    else:
        calibration_row = {"calibration_pool_per_machine": True, "machines": machines,
                           "per_machine": calibration_rows,
                           "calibration_in_sample": False,
                           "threshold_version": THRESHOLDS_VERSION}
    everything = [r for m in machines for r in references[m]]
    diagnostics = {
        "calibration": calibration_row,
        "calibration_per_machine": calibration_rows,
        "pool": calibration_pool_counts,
        "failed_references": failed,
        "n_runs_in_calibration_pool": len(plan),
        "n_boots_in_calibration_pool": len({r.boot for r in everything}),
        "boots_in_calibration_pool": sorted({r.boot for r in everything}),
        "judged_sessions": sorted(distinct_judged_sessions),
        "n_sessions_of_distinct_reference": len(
            {r.reference_session for r in everything}),
        "n_used_references": len(everything),
        "key_cache": key,
        "used_cache": use_cache,
        "n_references_from_cache": n_from_cache,
        "n_computed_references": len(new),
        "calibration_seconds": round(seconds, 2),
        "references": [
            {"run": r.run, "boot": r.boot, "machine": r.machine,
             "n": r.n, "n_before_embargo": r.n_raw, "removed": r.removed_windows,
             "inner_boundary": r.inner_boundary, "n_nodes": r.n_nodes,
             "mode": r.calibration_mode, "n_calibration": r.n_calibration,
             "calibration_session": r.calibration_session,
             "calibration_stretch": [int(r.calibration_stretch[0]),
                                 int(r.calibration_stretch[1])]}
            for r in everything],
        "trace": trace,
    }
    return {"calibrations": calibrations, "references": references,
            "judged": judged, "judged_info": judged_info,
            "window_s": window, "diagnostics": diagnostics}


def evaluate_per_fold(*, dataset: Path, protocol: str, model: str,
                      split, bench, judged_boots: tuple[str, ...],
                      policy: str = PRIMARY_POLICY,
                      model_kwargs: dict | None = None,
                      metric_allowlist=None,
                      alarms_per_hour: float = MAIN_ALARMS_PER_HOUR,
                      decision_unit: str = "system",
                      calibration_source: str = DECLARED_CALIBRATION_SOURCE,
                      also_pooled_pot: bool = False,
                      cache: Path | str | None = None,
                      md5_dataset: str = "", code_md5: str = ""):
    """Two passes: the out-of-sample thresholds of the fold, then the judgment of the judged runs.

    Return `(DataFrame, diagnostics)`. The DataFrame has the columns of `evaluate_all` plus those of the calibration, and ONE ROW PER JUDGED RUN: the calibrating runs produce no metric row.

    The signature is that of version 1, the quantile sample is not. Pass 1 is `calibrate_out_of_sample_per_fold` (out-of-sample stretches, one threshold per machine, trace with the exact names); pass 2 is the judgement, and every judged run takes the threshold of the machine of its boot, brought back to its units with the centre and scale of its reference.

    The model path is that of the harness: `_prepare_run` and `_finalize_run` are called, i.e. the same functions `evaluate_all` calls for `pooled_pot`. If their signature changes, this module must be re-verified against `evaluate_all`. The keyword parameters are passed by name by orchestration/worker.py.
    """
    import pandas as pd
    from ros2_anomaly.detectors.broken_correlation.eval_harness import SUMMARY_FIELDS, _finalize_run, _prepare_run

    state = calibrate_out_of_sample_per_fold(
        dataset=dataset, protocol=protocol, model=model,
        split=split, bench=bench,
        judged_boots=judged_boots, policy=policy,
        model_kwargs=model_kwargs, metric_allowlist=metric_allowlist,
        alarms_per_hour=alarms_per_hour, decision_unit=decision_unit,
        calibration_source=calibration_source, cache=cache,
        md5_dataset=md5_dataset, code_md5=code_md5)
    dataset = Path(dataset)
    folder = dataset / protocol
    calibrations = state["calibrations"]
    info = state["judged_info"]
    diagnostics = state["diagnostics"]
    extra = {}
    if metric_allowlist:
        extra["metric_allowlist"] = tuple(metric_allowlist)

    def _prep(run_id: str) -> tuple[dict, dict]:
        meta = json.loads((folder / run_id / "meta.json").read_text())
        prep = _prepare_run(folder / run_id, model,
                            model_kwargs=(model_kwargs or None),
                            repo_root=dataset, **extra)
        return prep, meta

    # --- pass 2: the judged runs, each with the threshold of its machine ---
    rows = []
    judged_refs: dict[str, Reference] = {}
    for run_id in state["judged"]:
        machine = info[run_id]["machine"]
        calibration = calibrations[machine]
        try:
            prep, meta = _prep(run_id)
        except Exception as exc:        # noqa: BLE001
            rows.append({"run_id": run_id, "model": model, "error": str(exc)})
            continue
        ref = reference_from_prep(prep, boot=info[run_id]["boot"],
                                  meta=meta, run_id=run_id)
        judged_refs[run_id] = ref
        thr = calibration.threshold_per(ref)
        res = _finalize_run(prep, thr, policy)
        row = {**{k: res[k] for k in SUMMARY_FIELDS}, "error": ""}
        row.update(calibration.riga())
        row["reference_n_windows"] = ref.n
        row["reference_removed_windows_embargo"] = ref.removed_windows
        row["inner_boundary_reference"] = ref.inner_boundary
        row["session_reference"] = ref.reference_session
        row["centre_reference"] = round(ref.centre, 6)
        row["scale_reference"] = round(ref.scale, 6)
        row["n_run_nodes"] = ref.n_nodes
        row["calibration_machine_of_run"] = machine
        rows.append(row)

    df = pd.DataFrame(rows).sort_values("run_id").reset_index(drop=True)

    if also_pooled_pot:
        # the marked row of the forbidden policy, to measure the gap. It does
        # not enter the results DataFrame. It is estimated, as in version 1, on
        # the IN-SAMPLE adaptation references, one per session: it is the
        # policy being measured, and its defect is part of the measurement.
        # One per machine, because on C3 it too does not cross the benches.
        marked = {}
        for machine, calibration in calibrations.items():
            seen: dict[str, Reference] = {}
            for r in state["references"][machine]:
                seen.setdefault(r.reference_session, r)
            for run_id, r in judged_refs.items():
                if info[run_id]["machine"] == machine:
                    seen.setdefault(r.reference_session, r)
            marked[machine] = calibrate_pooled_pot(
                list(seen.values()), calibration.point,
                judged_boots=tuple(judged_boots),
                judged_runs=tuple(state["judged"])).riga()
        diagnostics["pooled_pot_marked"] = (
            next(iter(marked.values())) if len(marked) == 1 else marked)
    return df, diagnostics


# ------------------------------------------- the cache of the clean references
#
# WHY IT IS NEEDED, with the number. The result of `_prepare_run` on a run does
# NOT depend on the fold: it depends on (protocol, run, model, hyperparameters,
# metric set). The per-fold threshold instead changes at every fold, and the
# folds are 36 on C1_sim, 39 on C2_robot and 125 on C3_sim_robot, measured with
# `protocol.nested_splits` on the development bench. Without a cache every cell
# redoes the fit of every reference of its pool, i.e. 38 fits per fold on
# C2_robot / P0 instead of the 42 distinct references of the whole protocol: the
# cost is multiplied by the number of folds. With the cache a single pass is
# paid per (protocol, model, hyperparameters, metrics) and every fold computes a
# quantile on a subset.
#
# WHY IT IS OPT-IN AND WITH THE LONG KEY. A cache that serves the wrong vector
# produces a plausible number, and it is the worst fault of all. The key carries
# ALL that changes the scores, including the fingerprints of the dataset and of
# the code when the cell declares them, plus the embargo and the version of this
# file. If one of the two fingerprints is missing, the cache is not used: a
# number without its six coordinates is not reproducible, and a cache without
# them is not verifiable.

def references_key(*, dataset: str, protocol: str, model: str,
                   model_kwargs: dict | None, metric_allowlist,
                   md5_dataset: str, code_md5: str) -> str:
    import hashlib
    identity = json.dumps({
        "dataset": dataset, "protocol": protocol, "model": model,
        "model_kwargs": model_kwargs or {},
        # THE ORDER OF THE ALLOWLIST ENTERS THE KEY, and it is not sorted: the
        # models index by POSITION and not by name, so two cells with the same
        # names in a different order can give different scores (V23, V24 of
        # the CONTRACT). Sorting, the two cells would swap the reference inside
        # the cache without any visible error.
        "metric_allowlist": list(metric_allowlist) if metric_allowlist else None,
        "md5_dataset": md5_dataset, "code_md5": code_md5,
        "embargo": embargo_windows(), "threshold_version": THRESHOLDS_VERSION,
    }, sort_keys=True)
    return hashlib.sha256(identity.encode()).hexdigest()[:24]


def _reference_from_dict(d: dict) -> Reference:
    r = Reference(
        run=d["run"], boot=d["boot"],
        scores=np.asarray(d["scores"], dtype=float),
        n_raw=int(d["n_raw"]), removed_windows=int(d["removed_windows"]),
        inner_boundary=bool(d["inner_boundary"]), n_nodes=int(d["n_nodes"]),
        reference_session=d["reference_session"])
    # the stretch, if the entry carries it. A version-1 entry does not carry it
    # and stays an in-sample reference.
    if d.get("calibration_scores") is not None:
        r = replace(
            r, in_sample=False,
            calibration_scores=np.asarray(d["calibration_scores"], dtype=float),
            calibration_mode=d.get("calibration_mode", ""),
            machine=d.get("machine", ""),
            adaptation_session=d.get("adaptation_session", ""),
            calibration_session=d.get("calibration_session", ""),
            calibration_recording=d.get("calibration_recording", ""),
            calibration_stretch=tuple(int(x) for x in d.get("calibration_stretch", (0, 0))),
            n_raw_calibration=int(d.get("n_raw_calibration", 0)),
            n_series_never_seen_calibration=int(d.get("n_series_never_seen_calibration", 0)))
    return r


def _dict_from_reference(r: Reference) -> dict:
    d = {"run": r.run, "boot": r.boot,
         "scores": [float(x) for x in r.scores],
         "n_raw": r.n_raw, "removed_windows": r.removed_windows,
         "inner_boundary": r.inner_boundary, "n_nodes": r.n_nodes,
         "reference_session": r.reference_session}
    if r.out_of_sample:
        d.update({"calibration_scores": [float(x) for x in r.raw_sample()],
                  "calibration_mode": r.calibration_mode, "machine": r.machine,
                  "adaptation_session": r.adaptation_session,
                  "calibration_session": r.calibration_session,
                  "calibration_recording": r.calibration_recording,
                  "calibration_stretch": [int(x) for x in r.calibration_stretch],
                  "n_raw_calibration": r.n_raw_calibration,
                  "n_series_never_seen_calibration": r.n_series_never_seen_calibration})
    return d


# The cache of the out-of-sample stretches. A different file and a different key
# from those of version 1, for two reasons: the entry is per RUN and not per
# session (on P1 two runs on the same baseline have two stretches), and the key
# carries OUT_OF_SAMPLE_DECLARATION, so if the definition of a stretch changes
# no cell serves the vector of the old definition. THRESHOLDS_VERSION is already
# inside, through references_key.

def out_of_sample_calibration_key(*, dataset: str, protocol: str, model: str,
                                  model_kwargs: dict | None, metric_allowlist,
                                  md5_dataset: str, code_md5: str) -> str:
    import hashlib
    base = references_key(
        dataset=dataset, protocol=protocol, model=model,
        model_kwargs=model_kwargs, metric_allowlist=metric_allowlist,
        md5_dataset=md5_dataset, code_md5=code_md5)
    identity = json.dumps({"base": base, "threshold_version": THRESHOLDS_VERSION,
                           "calibration": OUT_OF_SAMPLE_DECLARATION},
                          sort_keys=True)
    return hashlib.sha256(identity.encode()).hexdigest()[:24]


def read_calibration_cache(folder: Path | str, key: str) -> dict[str, Reference]:
    """The out-of-sample references already computed, per entry (`_item_key`)."""
    f = Path(folder) / f"out_of_sample_calibration_{key}.json"
    if not f.is_file():
        return {}
    try:
        d = json.loads(f.read_text())
    except Exception:                   # noqa: BLE001
        return {}
    if (d.get("key") != key or d.get("embargo") != embargo_windows()
            or d.get("threshold_version") != THRESHOLDS_VERSION):
        return {}
    entries = {}
    for k, v in (d.get("entries") or {}).items():
        r = _reference_from_dict(v)
        # an entry without a stretch in this file is a broken file: the entry
        # is ignored and recomputed, instead of serving an in-sample one
        if r.out_of_sample:
            entries[k] = r
    return entries


def write_calibration_cache(folder: Path | str, key: str,
                            entries: dict[str, Reference]) -> Path:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    f = folder / f"out_of_sample_calibration_{key}.json"
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(
        {"key": key, "embargo": embargo_windows(),
         "threshold_version": THRESHOLDS_VERSION,
         "declaration": OUT_OF_SAMPLE_DECLARATION,
         "entries": {k: _dict_from_reference(r)
                  for k, r in sorted(entries.items())}},
        sort_keys=True))
    tmp.replace(f)
    return f


def read_cache(folder: Path | str, key: str) -> dict[str, Reference]:
    """The references already computed, per session. Empty if there are none."""
    f = Path(folder) / f"references_{key}.json"
    if not f.is_file():
        return {}
    try:
        d = json.loads(f.read_text())
    except Exception:                   # noqa: BLE001
        return {}
    if d.get("key") != key or d.get("embargo") != embargo_windows():
        # a cache that does not match is not fixed: it is ignored and redone
        return {}
    return {r["reference_session"]: _reference_from_dict(r)
            for r in d.get("references", [])}


def write_cache(folder: Path | str, key: str,
                references: dict[str, Reference]) -> Path:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    f = folder / f"references_{key}.json"
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(
        {"key": key, "embargo": embargo_windows(),
         "threshold_version": THRESHOLDS_VERSION,
         "references": [_dict_from_reference(r)
                         for _, r in sorted(references.items())]},
        sort_keys=True))
    tmp.replace(f)
    return f


def harness_policy(policy: str) -> str:
    """Translate a per-run policy into the name the harness knows.

    It serves to keep the project names in the rows and the harness names in the calls: `per_run_quantile` says what it is about, `quantile` only says what the function is called.
    """
    if policy in FORBIDDEN_POLICIES:
        raise ValueError(f"policy {policy!r}: {FORBIDDEN_POLICIES[policy]}")
    if policy == CHOICE_PLACEHOLDER:
        raise ValueError(
            f"the cell carries the threshold {CHOICE_PLACEHOLDER!r}, which is a "
            "placeholder: the threshold of a test cell is written by the "
            "validation, and until it is there the cell is not run. Running it "
            "like this produces one error row per run and an 'ok' outcome")
    if policy in PER_RUN_POLICIES:
        return PER_RUN_POLICIES[policy]
    if policy in PER_FOLD_POLICIES:
        raise ValueError(
            f"{policy!r} is a per-fold calibration: it is not passed to the harness, "
            "it is run with fold_thresholds.evaluate_per_fold")
    return policy
