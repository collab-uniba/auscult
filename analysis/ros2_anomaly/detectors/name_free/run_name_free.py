#!/usr/bin/env python3
"""Executor of the NAME-FREE LANE: a single model, no node name.

WHY IT EXISTS. The by-name lane binds the correlation models to the node name: ros2_anomaly/detectors/broken_correlation/data.py:196 builds series_key = node_name + "::" + metric, and after the pivot the COLUMNS of the matrix are the node names. Measured: between the TIAGo and the TIAGo Pro only 52% of the node names exist on both machines, while message types are shared at 89-90% and 84-87% of the nodes have a type signature that is present on the other machine too. On a never-seen machine half of the columns would be empty, and the model could not even be applied, and a never-seen machine is exactly the test.

WHAT CHANGES HERE. A row is not a window with one column per node: a row is (window, node), the columns are features without names, and ONE SINGLE model is trained on ALL the rows of the reference put together. Not one model per node: one model per node would go back to depending on names, because a new node would not have its own. The node name stays only as a label to aggregate the scores at the end.

The representation, that is HOW the name-free features are built, is not here: it lives in ros2_anomaly/detectors/name_free/representation.py. This file imports it and puts an adapter in front of it, because the possible interfaces are two:

  per run       load_run(dataset, protocol, run_name) and RepresentationBuilder, the representation module's interface. That module transforms ONLY the test, and here the reference is needed in the same space too: the reference is split into head and tail as run_l3.py does with --calib-frac, the statistics are taken from the head and the model is trained on the tail. See RunSource.
  per session   build(session) and align(a, b), the contract this executor declares and that ros2_anomaly/detectors/name_free/_stub_representation.py satisfies, the fallback for when the real representation is not there.

Which of the two is in use goes into the log and into summary.json: the fallback is never silent.

USAGE
    python -m ros2_anomaly.detectors.name_free.run_name_free \\
        --dataset <campaign datasets>/C2_robot \\
        --protocols P0 --models mahalanobis pca --seeds 0 \\
        --out <name-free output>/C2_P0

THE SIX REQUIRED ARGUMENTS
    --dataset      the dataset root (inside: manifest.json, folds.json, sessions/, and one folder per protocol)
    --protocols   P0 P1 P3 (P4 only in C3). A protocol changes only WHICH reference is used, not the rest.
    --models      one or more of: mahalanobis pca iforest lof ocsvm nsigma null random
    --out          output folder, created if missing
    --seeds        one or more integers. The seed enters the stochastic models (iforest) and the random control. It does NOT enter the subsampling of the reference, which uses the first seed and stays the same for all cells of the run: two models must see the same training rows.
    --min-tied     how many PEER nodes (other nodes in the same window) are needed for a comparison to make sense. See MIN_TIED_DEFAULT.

THE OTHER ARGUMENTS AND THE THREE MODES
    --run          the runs to judge, with the folder names of the protocol. Present but empty, or with a name that is not in the folder, stops the cell: an empty --run would judge the whole folder, sealed runs included.
    --training-folds
                   the TRAINING boots of the split. They serve the threshold and the reference check: with --run they are mandatory, unless --without-calibration.
    --hyper         KEY=VALUE, the four model constants turned into levers (MODEL_LEVERS), one per model.
    --without-calibration
                   with --run judges only those runs, without a threshold. For manual trials, never for the screening.

    historical  neither --run nor --training-folds: the whole folder, no threshold, the numbers of the pre-screening runs.
    trial       --run and --without-calibration.
    screening   --run and --training-folds: the references are checked by name BEFORE reading any data, the threshold is calibrated outside the judged boots, every cell writes outcome.json.

    THE SCREENING THRESHOLD (decision 3). It is set on clean windows of training boots that the model did not use to learn, never on the judged boots:
      P0  the model of each training run learns from its __pre and scores the baseline of its block;
      P1  the model learns from the baseline and scores the stretch of the __test before the fault.
    Which of the two is decided from the meta, not from the protocol name: if the reference is the run's __pre the block baseline is scored, otherwise the __test before the fault. The WINDOW score is the maximum over the nodes that do not abstain, with the abstention of node_scores.csv. The operating point is one alarm per system hour (operating_point of the fold-thresholds module), the threshold the 1 - alpha quantile of the pool.

=======================================================================
SCHEMA OF THE TWO OUTPUTS. Another program reads it: do not change it without changing that one too.
=======================================================================

node_scores.csv, one row per (protocol, model, seed, run, node)

    protocol            P0 | P1 | P3 | P4
    model               model name as passed to --models
    seed                integer
    run                 name of the run folder
    fold                the BOOT of the run (from folds.json)
    node                node_name, a label: it never entered the model
    target_name         1 if this node is the culprit of the run, 0 otherwise
    n_windows          test windows in which the node appears
    n_valid_rows      how many of those rows have enough observed features (see FRACTION_MIN_OBSERVED)
    median_tied        median of the peer nodes in the node's windows
    abstained           1 if the node was not judged
    reason              why it abstained, empty if it was judged
    score               THE SCORE. It is peak_score, see WINDOWS_OF_PEAK. Empty if abstained.
    peak_score     mean of the WINDOWS_OF_PEAK highest windows
    mean_score     mean of the node's window scores
    median_score   median
    score_p95       95th percentile
    score_max       maximum
    score_pre       median over the test windows BEFORE the injection
    anom_score       median over the windows of the injection
    delta               anom_score minus score_pre, empty if one of the two parts has no windows

cells.csv, one row per (protocol, model, seed, run)

    protocol, model, seed, run, fold
    outcome             ok | failed
    error               type and error, empty if ok
    anomaly             anomaly_type from the manifest
    target_name         the culprit, with the leading slash
    present_target  1 if the culprit appears among the test nodes
    reference           the session used as reference
    pool_ref            1 if the reference is a pool of several boots
    n_ref_fold          distinct boots found in the reference
    n_ref_rows         reference rows available, that is after removing the test's boot and the unobserved rows
    n_removed_ref_rows   rows removed because they belong to the SAME boot as the test
    n_rows_fit         rows actually given to the model: equal to n_ref_rows except when the --max-rows-fit cap kicks in
    n_feature           columns of the name-free matrix
    n_test_rows        test rows scored
    n_test_windows     test windows
    n_anomalous_windows  windows inside the injection
    n_test_nodes         distinct nodes in the test
    n_judged_nodes    nodes that received a score
    n_abstained_nodes     nodes that did not receive one
    target_score score of the culprit, empty if abstained or absent
    median_score   median of the scores of the judged nodes
    target_rank     1 = the culprit has the highest score. Ties get the AVERAGE rank, so a detector that gives everybody the same score comes out at (n+1)/2 and not at 1
    n_tied     how many nodes have exactly the culprit's score, the NULL control has them all
    rank_delta         the same rank but sorting by delta
    anom_rank           the same rank but sorting by anom_score, that is knowing when the injection happened
    top1, top3          1/0, from the rank by score
    top1_delta, top3_delta  1/0, from the rank by delta
    anom_top1, anom_top3  1/0, from the rank by anom_score
    preparation_seconds, model_seconds

    screening, at the END so that whoever reads by name sees no difference. The threshold fields stay empty outside the screening mode.
    hyper               the model's lever with the value used, JSON; {} for the models that have none
    effective_hyper      what the model actually used, JSON: for lof the neighbours after the min with n-1, for pca the components
    n_jobs              threads granted to iforest and lof (-1 = all cores)
    threshold           the cell's threshold, from the calibration pool
    threshold_n_windows_calibration  windows with a score in the pool
    n_windows_with_score    test windows with at least one judged node
    detected            1 if there is an alarm inside the fault
    latency_s           from the first window of the fault to the first alarm inside, in seconds
    n_alarms, n_alarms_inside
    windows_preonset   windows with a score before the fault
    false_alarms_preonset, false_alarms_per_hour_preonset  alarms before the fault, and per hour
    preonset_in_sample 1 if the reference is the run's __pre (P0): the __pre is a prefix of the __test (T09), so the model has seen those windows
    negatives_session   the baseline of the judged block, scored with the run's model as a negative
    reason_negatives     why the negatives are missing, empty if they are there
    negatives_windows, negatives_false_alarms, negatives_false_alarms_per_hour

errors.json      the failed cells, with the traceback
outcome.json       screening, in all three modes: status, reason, trace (judged_run, adaptation_sessions, calibration_sessions, plus judged_sessions and read_sessions), counters, calibration per model and seed, columns used, effective hyperparameters, n_jobs. It is deleted at start, so that a refused cell does not let the previous one be read.
summary.json   arguments, representation version, counts, times
in_progress.pid     exists only while the execution is running: it prevents a second execution from writing on the same CSVs
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import logging
import os
import re
import sys
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from ros2_anomaly.compat import OLD_MODULES

log = logging.getLogger("name_free")

# ---------------------------------------------------------------------------
# CONSTANTS, each with its reason.
# The names of the constants written under "constants" in summary.json are interface names: the scheduler's catalogue sets them on this module by name (setattr), so they keep their names.
# ---------------------------------------------------------------------------

# How many PEER nodes are needed for a comparison between nodes to make sense. "Peer" is the project's vocabulary for the other nodes of the same window. The value 10 is the MIN_PEERS declared in the representation module for channel 2, and here it must be the same number: if the executor judged with a lower threshold it would give a score to nodes that channel 2 has already decided not to look at.
# MEASURED on 10 test sessions of C2_robot: the nodes per window are between 115 and 159, median 148, so on this dataset the threshold removes nothing. It is a guard for degenerate windows and for machines with few nodes.
MIN_PEERS_DEFAULT = 10

# How much of the reference is kept as the TAIL, that is as rows to train on, leaving the head to the computation of the statistics. It is the same fraction as run_l3.py (--calib-frac, default 0.4) and for the same reason: training on the rows from which medians and MADs were taken gives residuals that are too small, the model tightens and the false alarms become an artefact of the way of measuring. The tail is the FINAL part, not a random sample: it is the direction of real operation, where one learns from the old and judges the new.
FRACTION_TAIL_REFERENCE = 0.4

# How much of the features must be OBSERVED for a row to count.
# MEASURED on three test sessions of C2_robot, 40 features: the observed fraction per row is bimodal, one group at 0.20 and one at 0.425-0.55, with a gap in between. The group at 0.20 are the rows in which nothing is known about the node and only the machine columns are left (global_*, load_avg_*), which in a window are IDENTICAL for all nodes: such a row says nothing about the node and its score is the machine's. They are 7.5-19.6% of the rows. The threshold 0.25 falls in the gap between the two groups.
FRACTION_MIN_OBSERVED = 0.25

# Cap on the rows fed to the model. MEASURED on the pool_robot of C2_robot (441,031 rows, 40 features): One-Class SVM takes 0.7 s at 20,000 rows, 6.5 s at 50,000 and 64.8 s at 100,000, that is it grows more than linearly; at 441,031 it would be some twenty minutes PER CELL, and there are 57 cells per protocol. At 50,000 the same cell costs 6.5 s of training and 2.4 s of scoring. The subsampling uses the FIRST seed passed, not the cell's: it is done once per run, before the model and the seed come into play, and it must stay the same for both. If it changed with the seed, two models would see different training rows and the comparison between models would measure that too.
MAX_ROWS_FIT_DEFAULT = 50_000

# THE PER-NODE AGGREGATION, and why it is not a statistic of the whole run.
#
# MEASURED on two runs of C2_robot/P0 (blocco140 02 and 03, models mahalanobis and pca): the injections last 3 and 4 windows inside runs of 169 and 190 windows, that is 2%. With a statistic over the whole run the culprit ends up at rank 92, 94, 92 and 66 out of about 130 judged nodes, that is worse than chance; with a statistic concentrated on the event it ends up at rank 4, 6, 5 and 10. Mean and median drown the event, and the p95 of 169 windows is the eighth highest value, so an injection of 4 windows sits below it by construction.
#
# The node score is therefore the mean of its PEAK WINDOWS: the three highest. Three because it is the duration of the injections of this catalogue (35.66 s on the measured run, with 10 s windows), and because the mean of three is not moved by an isolated spike as the maximum is. The statistic does not use the label, so it holds also where the time of the fault is not known. Mean, median, p95, maximum, the two medians before and inside the injection and their delta still go into the CSV: whoever evaluates will make the choice again.
WINDOWS_OF_PEAK = 3
QUANTILE_SCORE = 0.95

# Model parameters. They are sklearn's defaults where the defaults make sense; where they do not, the value is here with the reason.
#  - PCA at 95% of variance: it is what the task asks for.
#  - IsolationForest with 200 trees instead of 100: the double costs 0.13 s instead of 0.09 (measured on 20,000 rows) and the score is less noisy from one seed to the other, which matters here because the seeds are the control.
#  - LOF with 20 neighbours: it is sklearn's default.
#  - One-Class SVM with nu 0.05: the reference is clean by construction, so the expected fraction of outliers is small.
N_TREES_IFOREST = 200
N_NEIGHBOURS_LOF = 20
NU_OCSVM = 0.05
VARIANCE_PCA = 0.95
MODELS_KNOWN = ("mahalanobis", "pca", "iforest", "lof", "ocsvm", "nsigma",
                "null", "random")

# screening. THE FOUR CONSTANTS ABOVE BECOME LEVERS.
# The catalogue declares a grid on all four (entries name_free_pca, name_free_isolation_forest, name_free_lof, name_free_one_class_svm), and without a command line to receive them 960 cells out of 1,840 of a wave are copies (measured). They arrive with --hyper KEY=VALUE, the key is the name of the constant as the catalogue writes it, and each model admits ONE. A key of a model that is not among --models, one of the four lane levers that already have their own flag, or anything else stops the cell BEFORE reading any data: a lever that arrives and does not act is exactly the defect to close.
# Without --hyper the values above stay. The kind says what is accepted: integer >= 1, fraction in the open (0, 1) (PCA with a fraction outside that changes meaning and counts components), share in (0, 1] (the nu of One-Class SVM).
MODEL_LEVERS: dict[str, dict[str, tuple[str, float]]] = {
    "pca": {"VARIANCE_PCA": ("fraction", VARIANCE_PCA)},
    "iforest": {"N_TREES_IFOREST": ("whole", N_TREES_IFOREST)},
    "lof": {"N_NEIGHBOURS_LOF": ("whole", N_NEIGHBOURS_LOF)},
    "ocsvm": {"NU_OCSVM": ("quota", NU_OCSVM)},
}
LANE_LEVERS = ("min_peers", "max_rows_fit", "representation", "role")

# screening. The operating point of the screening, a declared decision: ONE ALARM PER SYSTEM HOUR, with the definition of operating_point in the fold-thresholds module (alpha per window = alarms per hour / windows per hour, that is 1/360 with the 10 s window). SYSTEM because the window score here is the maximum over the nodes that do not abstain, so the decision is one per window and not one per node: it is the decision_unit field of the thresholds.
ALARMS_PER_HOUR_SCREENING = 1.0

# THE METER. With the `__meter` placeholder the cell removes the edges of every session read, also scores the __test of the runs of the training boots (the POOL, fitted as in the protocol) and writes the per-window scalar of pool and judged runs into <out>/meter_scores*.npz; the threshold is set downstream by the event-metrics module. Threshold, alarms and false alarms of the cell stay those of the cell, so its outcome stays readable.
METER_ALLOWED = ("v2",)
METER_SCALAR = ("maximum over the judged (not abstained) nodes of the row "
                "score of the model in the window, before the threshold "
                "(scores_of_window, the same one fields_of_screening "
                "decides on); NaN where no node is judged")

# screening. It goes into outcome.json and summary.json: cells made before and after the screening are not comparable, and the difference must be in the file and not in a chat.
EXECUTOR_VERSION = "run_name_free 2 (screening)"

# How many sessions to keep in memory. The pool_robot is 441,031 rows, 157 MB of CSV: rereading it for each of the 57 runs of P3 is three minutes of reading thrown away. Three entries are enough: the reference in use stays inside while the test sessions evict one another.
MAX_CACHED_SESSIONS = 3


# ---------------------------------------------------------------------------
# The representation: the real one if it is there, otherwise the stub.
# ---------------------------------------------------------------------------

@dataclass
class Matrices:
    """The two matrices of a run, already in the same feature space.

    X_ref are the rows of the REFERENCE, X_test those of the test. NaNs are allowed in both: the Scaler removes them, with the statistics of the reference.
    """

    X_ref: np.ndarray
    X_test: np.ndarray
    test_rows: pd.DataFrame           # window_id, node_name
    names_feature: list[str]
    base_columns: np.ndarray          # which columns count for a "valid row"
    anomalous: np.ndarray             # boolean per test row
    target: str
    reference: str
    ref_pool: bool
    n_ref_folds: int
    n_ref_rows_removed: int
    note: dict
    # Other sessions in the SAME feature space as the reference, to be scored with this run's model (the block baseline as negatives, or as calibration pool). Empty for whoever does not ask for them, that is for all the previous callers. The field name is read by name (getattr(m, "other")), so it stays.
    other: dict = field(default_factory=dict)


@dataclass
class OtherRows:
    """screening. The raw rows of another session.

    Raw means before the Scaler: prepare_run applies it with the statistics of the reference, as for the test. `session` is the folder name in datasets/<ds>/sessions, which is what goes into the trace.
    """

    session: str
    X: np.ndarray
    rows: pd.DataFrame                # window_id, node_name


def _drop_test_boot(df_ref: pd.DataFrame, fold: str,
                    time_fold: dict[str, frozenset[str]]
                    ) -> tuple[pd.DataFrame, int, int]:
    """Removes from the reference the rows of the SAME boot as the test.

    The exact string of window_start is compared, not the time in seconds: see time_fold_map. The map is applied to the UNIQUE values and then mapped back, because a pool has half a million rows and three thousand windows.
    """
    if "window_start" not in df_ref.columns:
        return df_ref, 0, 1
    times = df_ref["window_start"].astype(str)
    unique_times = times.unique()
    folds_by_time = {t: time_fold.get(t, frozenset()) for t in unique_times}
    found_folds: set[str] = set()
    for v in folds_by_time.values():
        found_folds |= set(v)
    n_folds = max(len(found_folds), 1)
    is_bad = {t: (fold in v) for t, v in folds_by_time.items()}
    drop_mask = times.map(is_bad).to_numpy(dtype=bool)
    if not drop_mask.any():
        return df_ref, 0, n_folds
    return df_ref[~drop_mask], int(drop_mask.sum()), n_folds


class SessionSource:
    """Source for the modules with the build(session) contract.

    It is the contract this executor had declared and that the stub representation satisfies: a session in, a matrix out, reference and test transformed the same way and then aligned.
    """

    def __init__(self, module, dataset: Path, manifest: dict, args) -> None:
        self.m = module
        self.dataset = dataset
        self.manifest = manifest
        self.args = args
        self.build = next(
            getattr(module, n) for n in
            ("build", "build_matrix", "build_representation")
            if callable(getattr(module, n, None)))
        self.align = getattr(module, "align")
        self._cache: dict[str, object] = {}
        self._order: list[str] = []

    def _reference(self, session: Path):
        key = str(session)
        if key in self._cache:
            self._order.remove(key)
            self._order.append(key)
            return self._cache[key]
        m = self.build(session)
        self._cache[key] = m
        self._order.append(key)
        while len(self._order) > MAX_CACHED_SESSIONS:
            self._cache.pop(self._order.pop(0), None)
        return m

    def matrices(self, protocol: str, run_name: str, fold: str, ctx: dict) -> Matrices:
        run_dir = self.dataset / protocol / run_name
        meta = read_meta(run_dir, self.dataset, self.manifest)
        sess_ref = self.dataset / meta["baseline_session"]
        sess_test = self.dataset / meta["test_session"]
        m_ref = self._reference(sess_ref)
        m_test = self.build(sess_test)
        m_ref, m_test = self.align(m_ref, m_test)

        ref_pool = sess_ref.name.startswith("pool")
        n_removed, n_folds = 0, 1
        X_ref = m_ref.X
        if ref_pool:
            if ctx.get("fold_time") is None:
                ctx["fold_time"] = time_fold_map(self.dataset, ctx["run_fold"])
            key = str(sess_ref)
            if key not in ctx["window_fold"]:
                ctx["window_fold"][key] = folds_of_windows(
                    sess_ref, ctx["fold_time"])
            per_window = ctx["window_fold"][key]
            found_folds: set[str] = set()
            for v in per_window.values():
                found_folds |= set(v)
            n_folds = max(len(found_folds), 1)
            w = m_ref.rows["window_id"].to_numpy(dtype=np.int64)
            bad = np.array([fold in per_window.get(int(x), frozenset())
                            for x in w], dtype=bool)
            if bad.any():
                n_removed = int(bad.sum())
                X_ref = X_ref[~bad]

        window_s = float(meta.get("window_size_s", 10.0))
        windows = m_test.rows["window_id"].to_numpy(dtype=np.int64)
        w_unique = np.unique(windows)
        anomaly_map = dict(zip(w_unique.tolist(),
                               anomalous_windows(w_unique, meta, window_s).tolist()))
        anomalous = np.array([anomaly_map[int(w)] for w in windows], dtype=bool)

        return Matrices(
            X_ref=X_ref, X_test=m_test.X,
            test_rows=m_test.rows[["window_id", "node_name"]].copy(),
            names_feature=list(m_ref.names_feature),
            base_columns=np.arange(m_ref.X.shape[1]),
            anomalous=anomalous, target=target_of(meta),
            reference=sess_ref.name, ref_pool=ref_pool, n_ref_folds=n_folds,
            n_ref_rows_removed=n_removed,
            note={"source": "session", "test_session": sess_test.name},
        )


class RunSource:
    """Source for the representation module: load_run + RepresentationBuilder.

    THAT MODULE TRANSFORMS ONLY THE TEST, and this executor must train on the reference: the reference rows are needed in the SAME feature space. They are obtained by splitting the reference in two, as run_l3.py does with --calib-frac:

        head  the first windows, from which medians, MADs and lines are computed
        tail  the last ones, which are transformed AGAINST the head

    The tail rows are therefore out of sample with respect to the statistics that normalise them, and it is on them that the model is trained. The real test is transformed against the same head, so the two matrices live in the same space. Transforming the reference against itself would give residuals that are too small, the model would tighten too much and the false alarms would be an artefact of the way of measuring, not of the detector.
    """

    def __init__(self, module, dataset: Path, manifest: dict, args) -> None:
        self.m = module
        self.dataset = dataset
        self.manifest = manifest
        self.args = args
        self.builder = module.RepresentationBuilder(
            role_definition=args.role, min_peers=args.min_peers)
        self._cache: dict[str, pd.DataFrame] = {}
        self._order: list[str] = []
        self._install_cache()
        # The lists of the sessions read live on the module's functions and survive between two executions in the same process. A new source clears them, so the trace is that of this execution and not also of the previous one.
        for name in ("load_session", "_load_graph"):
            read_set = getattr(getattr(self.m, name, None), "read", None)
            if isinstance(read_set, set):
                read_set.clear()

    def _install_cache(self) -> None:
        """Memoises the module's load_session, without touching its file.

        load_run rereads the reference session at every run. With P3 the reference is the pool_robot, 157 MB: rereading it 57 times is three minutes of reading thrown away. The module attribute is replaced with a version that remembers the last reads. A shallow copy is returned because whoever receives it rewrites the window_id column, and rewriting a column on the copy does not touch the original.

        The names patched on the module (load_session, _load_graph) and the markers set on the wrappers (lette, _name_free_memo, _name_free_annotated) are read by name, so they keep their names.
        """
        # The graph is tracked separately, in its own block and not inside the memo's, because that one returns early when the memo is already installed.
        self._track_graphs()
        original = getattr(self.m, "load_session", None)
        if original is None or getattr(original, "_name_free_memo", False):
            return

        def memo(folder):
            key = str(folder)
            # Every session REQUESTED is recorded, whether it comes from disk or from memory. It is the `read_sessions` entry of the trace: what the code really opened, next to what the plan says it requested. The list lives on the function and not on the instance, because a second RunSource finds the memo already installed and does not install it again.
            memo.read.add(Path(folder).name)
            if key in self._cache:
                self._order.remove(key)
                self._order.append(key)
                return self._cache[key].copy(deep=False)
            df = original(folder)
            self._cache[key] = df
            self._order.append(key)
            while len(self._order) > MAX_CACHED_SESSIONS:
                self._cache.pop(self._order.pop(0), None)
            return df.copy(deep=False)

        memo._name_free_memo = True
        memo.read = set()
        self.m.load_session = memo

    def _track_graphs(self) -> None:
        """screening: records the sessions whose graph was read.

        The graph gives the peer roles to the run's model, so it is material read even when the CSV of that session is not opened: it happens in the calibration on P0, where of the __test of a training run only the graph.json is needed. If it were not recorded, the trace would say less than what the code touched.
        """
        original = getattr(self.m, "_load_graph", None)
        if original is None or getattr(original, "_name_free_annotated", False):
            return

        def track(dataset, test_session, manifest):
            track.read.add(Path(str(test_session)).name)
            return original(dataset, test_session, manifest)

        track._name_free_annotated = True
        track.read = set()
        self.m._load_graph = track

    def read_sessions(self) -> dict[str, list[str]]:
        """screening: the sessions touched, CSVs and graphs. Looked up by name (getattr), so it keeps its name."""
        csv_ = getattr(getattr(self.m, "load_session", None), "read", set())
        graphs = getattr(getattr(self.m, "_load_graph", None), "read", set())
        return {"csv": sorted(csv_), "graph": sorted(graphs)}

    def matrices(self, protocol: str, run_name: str, fold: str, ctx: dict, *,
                 other: dict[str, str] | None = None,
                 test: str = "whole") -> Matrices:
        """The matrices of the run. The two keyword arguments are from the screening, and with their defaults everything stays as it was.

        other  {role: session}: other sessions transformed against the SAME head of the reference and with the SAME graph as the test, that is in the space of this run's model. The graph stays that of the run's __test also for the baseline: the model of a run is one, and the block baseline must be seen by it, not by a model rebuilt with the roles of another graph. The final columns are those common to all.
        test   "whole" as before; "before_fault" keeps only the windows before the first window of the fault, and it is the calibration pool on P1; "none" does not read the test CSV, and it is the calibration on P0, where of the test only the graph is needed.
        """
        from dataclasses import replace

        if test not in ("whole", "before_fault", "none"):
            raise ValueError(f"test={test!r}: admitted whole, before_fault, none")
        # With the meter placeholder load_run removes the edges of reference and test. Without it, the call is the previous one, without new arguments.
        edges_kw = {"edges": True} if getattr(self.args, "meter", None) else {}
        if test == "none":
            run = self.m.load_run(self.dataset, protocol, run_name,
                                    read_test=False, **edges_kw)
        else:
            run = self.m.load_run(self.dataset, protocol, run_name, **edges_kw)
        if test == "before_fault":
            # The clean stretch of the __test is the one before the FIRST window of the fault, with the fault windows computed by load_run as for the judgment. Without fault windows the stretch cannot be delimited, and calibrating on a whole __test would mean calibrating inside the fault: the run is discarded, not guessed.
            if not run.anomalous_windows.any():
                raise ValueError("fault windows unknown: the stretch before "
                                 "the fault cannot be delimited")
            onset = int(run.id_windows[int(np.argmax(run.anomalous_windows))])
            df_pre = run.df_test[run.df_test["window_id"] < onset]
            if df_pre.empty:
                raise ValueError("no window of the __test before the fault")
            ids = np.sort(df_pre["window_id"].unique())
            run = replace(run, df_test=df_pre, id_windows=ids,
                          anomalous_windows=np.zeros(len(ids), dtype=bool),
                          culprit=None)
        df_ref = run.df_ref
        ref_pool = Path(run.ref_session).name.startswith("pool")
        n_removed, n_folds = 0, 1
        if ref_pool:
            if ctx.get("fold_time") is None:
                ctx["fold_time"] = time_fold_map(self.dataset, ctx["run_fold"])
            df_ref, n_removed, n_folds = _drop_test_boot(
                df_ref, fold, ctx["fold_time"])
            if df_ref.empty:
                raise ValueError(
                    f"with the boot {fold} removed the reference is empty")

        # ---- head and tail of the reference ----
        w = np.sort(df_ref["window_id"].unique())
        n_head = int(round(len(w) * (1.0 - FRACTION_TAIL_REFERENCE)))
        n_head = max(1, min(n_head, len(w) - 1)) if len(w) > 1 else 1
        head = set(w[:n_head].tolist())
        df_head = df_ref[df_ref["window_id"].isin(head)]
        df_tail = df_ref[~df_ref["window_id"].isin(head)]
        if df_tail.empty:
            # Reference of a single window: it cannot be split. The model is trained on the whole reference against itself and it is declared, instead of dropping the run.
            df_head, df_tail = df_ref, df_ref
        # With the meter on P0 (point 1b of the meter contract) the head/tail split stays and applies to the reference already shortened by the hold-out, so the training rows are not normalised with their own statistics.

        r_tail = self.builder.adapt_and_transform(replace(
            run, df_ref=df_head, df_test=df_tail,
            id_windows=np.sort(df_tail["window_id"].unique()),
            anomalous_windows=np.zeros(df_tail["window_id"].nunique(), dtype=bool),
            culprit=None,
            test_session=f"{run.ref_session} [coda]"))
        r_test = (self.builder.adapt_and_transform(replace(run, df_ref=df_head))
                  if test != "none" else None)

        # The other sessions, against the same head and with the run's graph (run.graph is that of its __test, see the docstring).
        r_others: dict[str, object] = {}
        other_windows: dict[str, tuple] = {}
        for role, session in (other or {}).items():
            df_a = self.m.load_session(self.dataset / "sessions" / session)
            if edges_kw:
                # The other sessions too (block baseline for the negatives and for the calibration on P0) lose their edges
                w0_a = int(df_a["window_id"].min()) if len(df_a) else 0
                df_a = self.m.remove_edges(df_a, session)
                other_windows[role] = (w0_a, np.sort(df_a["window_id"].unique()))
            ids = np.sort(df_a["window_id"].unique())
            r_others[role] = self.builder.adapt_and_transform(replace(
                run, df_ref=df_head, df_test=df_a, id_windows=ids,
                anomalous_windows=np.zeros(len(ids), dtype=bool),
                culprit=None, test_session=f"sessions/{session}"))

        # ---- alignment by column name ----
        # The order is that of the test, as before; without a test, that of the first extra session. The columns are those common to ALL matrices: with the test only, it is the intersection with the tail as before, that is the same list in the same order.
        order = r_test if r_test is not None else next(iter(r_others.values()), None)
        if order is None:
            raise ValueError("nothing to score: neither test nor other sessions")
        common = set(r_tail.columns)
        for r in ([r_test] if r_test is not None else []) + list(r_others.values()):
            common &= set(r.columns)
        names = [c for c in order.columns if c in common]
        order_pos = {c: i for i, c in enumerate(order.columns)}
        channels = [order.channels[order_pos[c]] for c in names]
        base = np.array([i for i, k in enumerate(channels) if k == "C1"], dtype=int)
        if base.size == 0:
            base = np.arange(len(names))

        def columns_of(r) -> list[int]:
            pos = {c: i for i, c in enumerate(r.columns)}
            return [pos[c] for c in names]

        if r_test is not None:
            row_index = r_test.index
            anomalous = (row_index["anomalous_window"].to_numpy(dtype=bool)
                         if "anomalous_window" in row_index.columns
                         else np.zeros(len(row_index), dtype=bool))
            X_test = np.asarray(r_test.X[:, columns_of(r_test)], dtype=np.float64)
        else:
            row_index = pd.DataFrame({"window_id": np.zeros(0, dtype=np.int64),
                                      "node_name": np.zeros(0, dtype=object)})
            anomalous = np.zeros(0, dtype=bool)
            X_test = np.zeros((0, len(names)), dtype=np.float64)
        target = run.culprit or ""
        if target and not str(target).startswith("/"):
            target = "/" + str(target)

        return Matrices(
            X_ref=np.asarray(r_tail.X[:, columns_of(r_tail)], dtype=np.float64),
            X_test=X_test,
            test_rows=row_index[["window_id", "node_name"]].copy(),
            names_feature=names, base_columns=base,
            anomalous=anomalous, target=str(target),
            reference=Path(run.ref_session).name, ref_pool=ref_pool,
            n_ref_folds=n_folds, n_ref_rows_removed=n_removed,
            note={"source": "run", "anomaly_type": run.anomaly_type,
                  "n_head_windows": int(len(head)),
                  "n_tail_windows": int(df_tail["window_id"].nunique()),
                  "channels": sorted(set(channels)),
                  # The census of the columns, for the `columns` entry of outcome.json, and which test was used
                  "columns": (getattr(order, "diagnostics", {}) or {}).get("columns"),
                  "test": test,
                  "test_session": Path(run.test_session).name,
                  "window_size_s": float(run.window_size_s),
                  # Only with the meter placeholder: the origin of the labels and all the test windows after the edges
                  **({"w0_test": run.w0_test,
                      "id_test_windows": np.asarray(run.id_windows),
                      "other_windows": other_windows}
                     if edges_kw else {})},
            other={role: OtherRows(
                       session=session,
                       X=np.asarray(r_others[role].X[:, columns_of(r_others[role])],
                                    dtype=np.float64),
                       rows=r_others[role].index[["window_id", "node_name"]].copy())
                   for role, session in (other or {}).items()},
        )


def load_source(choice: str, dataset: Path, manifest: dict, args):
    """Imports the representation module and puts the adapter in front of it.

    `choice` is "auto", "vera" or "sham". With "auto" the real one is taken if it is there and exposes one of the two interfaces. With "vera" it is required: believing one has measured the real name-free lane while having measured the fallback is the way to throw away a night, so there an absence is an error.

    The interfaces are two because they were born in parallel:
      per session  build(session) + align(a, b), the contract declared in the stub representation module
      per run      load_run(dataset, protocol, run_name) + RepresentationBuilder, the representation module's
    """

    module = None
    if choice in ("auto", "real"):
        try:
            from ros2_anomaly.detectors.name_free import representation as module  # type: ignore
        except Exception as exc:  # noqa: BLE001
            # Not only ImportError: the module is written in parallel with this one and a half-written file raises SyntaxError, which is not an ImportError and would slip through to the traceback.
            if choice == "real":
                raise SystemExit(
                    "--representation real but the representation module "
                    f"cannot be imported: "
                    f"{type(exc).__name__}: {exc}") from exc
            log.warning("the representation module cannot be imported (%s: %s): "
                        "FALLING BACK on the stub module, the numbers are NOT "
                        "those of the real name-free lane", type(exc).__name__, exc)
    if module is None:
        from ros2_anomaly.detectors.name_free import _stub_representation as module  # type: ignore

    per_run = (callable(getattr(module, "load_run", None))
               and getattr(module, "RepresentationBuilder", None) is not None)
    per_session = any(callable(getattr(module, n, None)) for n in
                      ("build", "build_matrix",
                       "build_representation")) \
        and callable(getattr(module, "align", None))

    if per_run:
        source = RunSource(module, dataset, manifest, args)
        which = "per run (load_run + RepresentationBuilder)"
    elif per_session:
        source = SessionSource(module, dataset, manifest, args)
        which = "per session (build + align)"
    else:
        raise SystemExit(
            f"{_old_module_name(module)} exposes neither of the two interfaces: neither "
            "build(session)+align(a,b) nor load_run+"
            "RepresentationBuilder. The contract is in the docstring of "
            "_stub_representation.py")

    log.info("representation: %s, interface %s", module.__name__, which)
    log.info("   version %s", getattr(module, "VERSION", "not declared"))
    return module, source


def _old_module_name(module) -> str:
    """The module's name as written in outputs and checks before the restructure.

    summary.json and outcome.json record the representation module by its old top-level name (`representation`, `_representation_sham`), and the screening refuses the stub by that name; the package name is mapped back so that both stay as they were.
    """
    for old, new in OLD_MODULES.items():
        if new == module.__name__:
            return old
    return module.__name__


# ---------------------------------------------------------------------------
# Reading the dataset. The logic is copied from ros2_anomaly/pipeline/run_slow_drift.py lines 169-260, not reinvented.
# ---------------------------------------------------------------------------

def read_meta(run_dir: Path, dataset: Path, manifest: dict) -> dict:
    """The run's meta.json, with the fields that run_l3.py adds by hand.

    build_dataset._write_meta writes four fields (baseline_session, input_session, window_size_s, anomaly) and writes neither test_session nor anomaly_range_seconds: run_l3.py derives them, and here the same is done instead of inventing a new schema.
    """
    meta = json.loads((run_dir / "meta.json").read_text())
    # The reference of the cell, on P1. The launch worker imports the module
    # only when the cell needs it, so its presence in sys.modules (under its package name) is the switch.
    if "ros2_anomaly.orchestration.launch.p1_reference" in sys.modules:
        meta = sys.modules["ros2_anomaly.orchestration.launch.p1_reference"].apply(meta, dataset, run_dir.parent.name, run_dir.name)
    if "test_session" not in meta and "input_session" in meta:
        meta["test_session"] = meta["input_session"]
    if "anomaly_range_seconds" not in meta:
        anomaly = meta.get("anomaly") or {}
        if anomaly.get("time_range_seconds"):
            meta["anomaly_range_seconds"] = anomaly["time_range_seconds"]
    entry = (manifest.get("runs") or {}).get(run_dir.name)
    if entry:
        for key_name in ("anomaly_type", "target", "target_name", "duration_s"):
            if key_name in entry:
                meta.setdefault(key_name, entry[key_name])
    return meta


def anomalous_windows(window_ids: np.ndarray, meta: dict, window_s: float) -> np.ndarray:
    """Mask of the windows inside the injection.

    Two traps, both already paid for in run_l3.py and documented there: anomaly.time_range_seconds is a STRING "start-end", not a pair of numbers, and the origin is already relative to the first window of the test session, so it must NOT be subtracted a second time.
    """
    mask = np.zeros(len(window_ids), dtype=bool)
    rng = meta.get("anomaly_range_seconds")
    if isinstance(rng, str):
        onset, _, end = rng.partition("-")
        rng = (float(onset), float(end)) if end else None
    if not rng or len(rng) != 2:
        return mask
    w0 = int(window_ids[0])
    i0 = int(np.floor(float(rng[0]) / window_s))
    i1 = int(np.ceil(float(rng[1]) / window_s))
    for i, w in enumerate(window_ids):
        if i0 <= (int(w) - w0) < i1:
            mask[i] = True
    return mask


def target_of(meta: dict) -> str:
    """The culprit of the run, with the leading slash like the node_name values.

    In the manifest the `target_name` field already has it for the production nodes (/move_group) and does not for the probes (creep_probe, perception_logic). VERIFIED on C2_robot: adding the slash, all 57 targets appear as a node in their own test session.
    """
    b = meta.get("target_name") or meta.get("target") or ""
    b = str(b).strip()
    if b and not b.startswith("/"):
        b = "/" + b
    return b


def load_folds(dataset: Path) -> dict[str, str]:
    """From run name to fold name. The fold is the BOOT, never the block.

    Same rule as the training pipeline's fold loader: if folds.json is missing an error is raised, there is no fallback on the block name. A block can straddle several boots, so falling back would silently open a leak between training and test.
    """
    f = dataset / "folds.json"
    if not f.is_file():
        raise SystemExit(
            f"folds.json missing in {dataset}. The fold is NOT derived from the name "
            "of the block: the blocks share the boots.")
    mapping: dict[str, str] = {}
    for name, run in json.loads(f.read_text()).items():
        for r in run:
            mapping[r] = name
    return mapping


def folds_of_session(name: str, run_fold: dict[str, str]) -> frozenset[str]:
    """The boots a session comes from.

    The names are <run>__pre, <run>__test and <block>__baseline. For the first two the fold is the run's. For the block baseline there is no run, but there is the block, so the folds of all the runs of that block are taken: if they are more than one the block straddles a reboot and all of them are kept, because excluding more is safe while excluding less opens the leak.
    """
    for suffix in ("__pre", "__test"):
        if name.endswith(suffix):
            run = name[: -len(suffix)]
            f = run_fold.get(run)
            return frozenset([f]) if f else frozenset()
    if name.endswith("__baseline"):
        block = name[: -len("__baseline")]
        return frozenset(f for r, f in run_fold.items()
                         if r.startswith(block + "__"))
    return frozenset()


def time_fold_map(dataset: Path, run_fold: dict[str, str]) -> dict[str, frozenset[str]]:
    """From window start time to the boots that produced it.

    It is needed only for POOL references. build_dataset.pool_sessions merges several sessions shifting the window_id so that they do not collide, so in the pool the window_id does not say which boot the row comes from. The window_start instead is the real time and survives the merge: comparing the exact STRING (microseconds) with that of the single sessions leads back to the session, and from the session to the boot.

    The string is compared on purpose and not the time in seconds: an interval comparison would be wrong in C3, where robot and simulation record in the same hours on two different machines and the intervals overlap.

    SESSIONS WITHOUT A BOOT ARE DECLARED. folds_of_session derives the boot from the NAME: for <block>__baseline it takes the folds of the runs of that block, and if all the runs of the block ended up among the discarded ones of the manifest none is left. Those rows stay in the pool and cannot be removed from any reference, that is if that block shared its boot with an evaluated run the leak would be silent. MEASURED on C2_robot: 2 baselines out of 21 (2026-09-23_blocco141 and 2026-10-12_blocco173, together 187,403 rows, 42.5% of pool_robot) have no fold. On this dataset it is not a leak, their boots estimated from host.uptime_s (15:09:28 on 23/9 and 16:23:08 on 12/10) do not coincide with any of the 19 evaluated. The code does not make that check, though, so here it warns instead of keeping quiet.
    """
    found: dict[str, set[str]] = {}
    folders = sorted(p for p in (dataset / "sessions").iterdir() if p.is_dir())
    files_read = 0
    without_boot: list[str] = []
    for session in folders:
        if session.name.startswith("pool"):
            continue
        fold = folds_of_session(session.name, run_fold)
        if not fold:
            without_boot.append(session.name)
            continue
        for f in sorted(session.glob("aggregated_*.csv")):
            column = pd.read_csv(f, usecols=["window_start"])["window_start"]
            for t in column.astype(str).unique():
                found.setdefault(t, set()).update(fold)
            files_read += 1
    log.info("   time->boot map: %d files read, %d distinct times",
             files_read, len(found))
    if without_boot:
        log.warning("   WARNING: %d sessions without a recognised boot, their "
                    "rows can NOT be removed from a pool reference: %s",
                    len(without_boot), without_boot)
    return {t: frozenset(v) for t, v in found.items()}


def folds_of_windows(session: Path, time_fold: dict[str, frozenset[str]]
                     ) -> dict[int, frozenset[str]]:
    """From the session's window_id to the boots that window comes from."""
    out: dict[int, frozenset[str]] = {}
    for f in sorted(session.glob("aggregated_*.csv")):
        d = pd.read_csv(f, usecols=["window_id", "window_start"]).drop_duplicates("window_id")
        for w, t in zip(d["window_id"].to_numpy(dtype=np.int64),
                        d["window_start"].astype(str).to_numpy()):
            out[int(w)] = time_fold.get(t, frozenset())
    return out


# ---------------------------------------------------------------------------
# Normalisation. It is fitted ONLY on the reference.
# ---------------------------------------------------------------------------

@dataclass
class Scaler:
    """Median and MAD per column, taken from the reference only.

    Robust and not Gaussian: a column like cb_max_us has long tails and with mean and standard deviation a single spike of the reference moves the scale of everything. Where the MAD is zero (a column constant in the reference) the scale stays 1, so a column that never moved in the reference and moves in the test still produces a large residual, which is correct.
    """

    median: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, X: np.ndarray) -> "Scaler":
        with np.errstate(invalid="ignore"):
            med = np.nanmedian(X, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        with np.errstate(invalid="ignore"):
            mad = np.nanmedian(np.abs(X - med), axis=0)
        mad = np.where(np.isfinite(mad), mad, 0.0)
        scale = np.where(mad > 1e-12, 1.4826 * mad, 1.0)
        return cls(median=med, scale=scale)

    def apply(self, X: np.ndarray) -> np.ndarray:
        """Imputes with the reference values and standardises. The output is always finite.

        A gap is filled with the median of the REFERENCE, not with that of the session: filling with the test would mean normalising the test with itself, and an all-missing row would come out perfectly normal instead of unknown.
        """
        Z = np.where(np.isfinite(X), X, self.median)
        Z = (Z - self.median) / self.scale
        Z[~np.isfinite(Z)] = 0.0
        return Z


# ---------------------------------------------------------------------------
# The models. All from sklearn or scipy, no node name in input.
# ---------------------------------------------------------------------------

def train_and_score(name: str, X_fit: np.ndarray, X_test: np.ndarray,
                         seed: int, *, hyper: dict | None = None,
                         n_jobs: int | None = None) -> np.ndarray:
    """Trains on the reference and returns one score per test row.

    The direction is always the same: a HIGH score means more anomalous. The sklearn models that give a margin (decision_function, score_samples) give high=normal, so the sign is flipped.

    It is fit_model followed by a single scoring. `hyper` and `n_jobs` are keyword arguments with the previous defaults (the module constants and n_jobs=-1), so whoever called with four arguments gets the same numbers. The function name and the keyword `hyper` are named in the catalogue and kept.
    """
    score_fn, _ = fit_model(name, X_fit, seed, hyper=hyper, n_jobs=n_jobs)
    return score_fn(X_test)


def fit_model(name: str, X_fit: np.ndarray, seed: int, *,
              hyper: dict | None = None, n_jobs: int | None = None):
    """screening: trains ONCE and returns (score function, effective values).

    WHY TRAINING IS SEPARATED FROM SCORING. In the screening the model of a run scores its __test and also the baseline of its block as negatives: it must be the same model, not two trainings. Every score is per row, so scoring two matrices one after the other gives the same numbers as scoring them alone. The only exception is the random control, which has a single generator per model: the test is scored first, and its numbers stay those of before.

    The effective values are what the model actually used, for cells.csv and outcome.json: the lever requested and, where the code corrects it, the real value (LOF takes min(neighbours, n-1), and models.yaml asks to report the cell with the real number; PCA says how many components it kept).
    """
    hyper = dict(hyper or {})
    jobs = -1 if n_jobs is None else int(n_jobs)
    n, d = X_fit.shape

    if name == "null":
        # NULL control: constant score. It shows what a metric measures when the detector says nothing. Any number different from zero will have to come from the aggregation or from the metric, not from the model.
        return (lambda X: np.zeros(len(X), dtype=float)), {}

    if name == "random":
        # RANDOM control with the declared seed: it is the chance level. A model that does not beat it is detecting nothing.
        rng = np.random.default_rng(seed)
        return (lambda X: rng.standard_normal(len(X))), {}

    if name == "nsigma":
        # The N-Sigma floor. X is already standardised robustly on the reference, so |x| in a column IS the number of robust sigmas of deviation, and the maximum across columns is the per-series rule of the Step class reduced to a single row. It has nothing to train: the reference is already all inside the Scaler. It is the model to beat: if the multivariate models do not beat it, the multivariate part is not needed.
        return (lambda X: np.nanmax(np.abs(X), axis=1)), {}

    if name == "mahalanobis":
        from sklearn.covariance import LedoitWolf
        # Ledoit-Wolf and not the empirical covariance: with 40 features correlated with one another (cb_mean_us and cb_p95_us, rss_mb_mean and rss_mb_max) the empirical covariance is almost singular and its inverse explodes. Shrinkage makes it invertible without choosing a parameter by hand.
        lw = LedoitWolf().fit(X_fit)
        return (lambda X: np.sqrt(np.maximum(lw.mahalanobis(X), 0.0))), {}

    if name == "pca":
        from sklearn.decomposition import PCA
        # n_components as a fraction requires svd_solver="full". With fewer than three rows the variance fraction makes no sense and sklearn raises an obscure error: a single component is requested and the run goes on, because a degenerate cell must be recorded as poor, not as broken.
        variance = float(hyper.get("VARIANCE_PCA", VARIANCE_PCA))
        n_comp = variance if min(n, d) >= 3 else 1
        p = PCA(n_components=n_comp, svd_solver="full", random_state=seed).fit(X_fit)

        def score_pca(X):
            recon = p.inverse_transform(p.transform(X))
            return np.linalg.norm(X - recon, axis=1)

        return score_pca, {"VARIANCE_PCA": variance,
                           "n_requested_components": n_comp,
                           "n_kept_components": int(p.n_components_)}

    if name == "iforest":
        from sklearn.ensemble import IsolationForest
        trees = int(hyper.get("N_TREES_IFOREST", N_TREES_IFOREST))
        m = IsolationForest(n_estimators=trees, random_state=seed,
                            n_jobs=jobs).fit(X_fit)
        return ((lambda X: -np.asarray(m.score_samples(X), dtype=float)),
                {"N_TREES_IFOREST": trees, "n_jobs": jobs})

    if name == "lof":
        from sklearn.neighbors import LocalOutlierFactor
        neighbours = int(hyper.get("N_NEIGHBOURS_LOF", N_NEIGHBOURS_LOF))
        used = min(neighbours, max(n - 1, 1))
        m = LocalOutlierFactor(n_neighbors=used, novelty=True,
                               n_jobs=jobs).fit(X_fit)
        return ((lambda X: -np.asarray(m.score_samples(X), dtype=float)),
                {"N_NEIGHBOURS_LOF": neighbours, "n_neighbours_used": used,
                 "n_jobs": jobs})

    if name == "ocsvm":
        from sklearn.svm import OneClassSVM
        nu = float(hyper.get("NU_OCSVM", NU_OCSVM))
        m = OneClassSVM(kernel="rbf", nu=nu, gamma="scale").fit(X_fit)
        return ((lambda X: -np.asarray(m.decision_function(X), dtype=float)),
                {"NU_OCSVM": nu})

    raise ValueError(f"modello sconosciuto: {name}. Noti: {list(MODELS_KNOWN)}")


def model_hyper(hyper: dict | None, model: str) -> dict:
    """screening: the model's lever with the value it will use.

    The one requested with --hyper if there is one, otherwise the module constant: cells.csv gets the value used, not only the one requested, because a cell without --hyper and one with the explicit default are the same cell.
    """
    hyper = hyper or {}
    return {k: hyper.get(k, default)
            for k, (_, default) in MODEL_LEVERS.get(model, {}).items()}


# ---------------------------------------------------------------------------
# Preparation of a run: it is done ONCE and all models and seeds reuse it.
# ---------------------------------------------------------------------------

@dataclass
class RowSet:
    """screening. Rows to score with the model of a run.

    Already scaled with the Scaler of the run's reference, with the same masks as the test: valid row with the same FRACTION_MIN_OBSERVED, peers counted on the valid rows of the same window. It serves the block baseline (negatives of the judgment, calibration on P0) and the __test before the fault (calibration on P1).
    """

    session: str
    X: np.ndarray
    nodes: np.ndarray
    windows: np.ndarray
    valid: np.ndarray
    peers_per_window: dict[int, int]


@dataclass
class Prepared:
    # A prepared run. The fields read by the invariance check (X_fit, X_test, test_nodes, test_windows, names_feature) keep their names.
    run: str
    fold: str
    anomaly: str
    reference: str
    ref_pool: bool
    n_ref_folds: int
    X_fit: np.ndarray
    n_ref_rows: int
    n_ref_rows_removed: int
    names_feature: list[str]
    X_test: np.ndarray
    test_nodes: np.ndarray
    test_windows: np.ndarray
    valid: np.ndarray
    anomalous: np.ndarray
    peers_per_window: dict[int, int]
    target: str
    seconds: float
    # screening, with defaults so that whoever built a Prepared with the previous fields still builds it.
    other: dict = field(default_factory=dict)      # role -> RowSet
    note: dict = field(default_factory=dict)


def _peers_per_window(windows: np.ndarray, nodes: np.ndarray,
                      valid: np.ndarray) -> dict[int, int]:
    """The peer nodes of each window, counted on the valid rows only.

    It lives outside prepare_run because the other sessions to score must count the peers the same way as the test, and a second copy of the rule is the way the two diverge.
    """
    peers: dict[int, int] = {}
    if valid.any():
        d = pd.DataFrame({"w": windows[valid], "n": nodes[valid]})
        peers = {int(k): int(v) for k, v in
                 d.groupby("w")["n"].nunique().to_dict().items()}
    return peers


def prepare_run(protocol: str, run_name: str, run_fold: dict[str, str],
                ctx: dict, args, *, other: dict[str, str] | None = None,
                test: str = "whole") -> Prepared:
    """Asks the source for the two matrices, normalises them, prepares the masks.

    It is done ONCE per run and all models and all seeds reuse it: the expensive part is reading the CSVs and building the representation, not training.

    THE FOLDS. With P0 the reference is the run's own pre and with P1 the baseline of its block: a single recording, that is a single boot, the same as the test by construction, and there the rule does not apply because nothing would be left. With P3 and P4 the reference is a pool of different boots, among which there is also the test's: the source removes those rows, and how many it removed ends up in n_removed_ref_rows.

    `other` and `test` are passed to the source (see RunSource.matrices) and the other sessions come out in Prepared.other as RowSet, scaled and masked like the test. With the defaults the source is called without these arguments, so a source that does not know them works too.
    """
    t0 = time.time()
    fold = run_fold.get(run_name, "FOLD_UNKNOWN")
    if other is None and test == "whole":
        m = ctx["source"].matrices(protocol, run_name, fold, ctx)
    else:
        m = ctx["source"].matrices(protocol, run_name, fold, ctx,
                                     other=other, test=test)

    # ---- normalisation, fitted ONLY on the reference rows ----
    scaler = Scaler.fit(m.X_ref)
    X_ref = scaler.apply(m.X_ref)
    X_test = scaler.apply(m.X_test)

    # ---- valid rows ----
    #
    # Only the block of base columns is looked at (the channel that sees the node's quantities): a row in which none of those is observed is a row in which nothing is known about the node, and its score would be the machine's, the same for all the nodes of that window.
    base = m.base_columns
    obs_ref = np.isfinite(m.X_ref[:, base]).mean(axis=1)
    valid_ref = obs_ref >= FRACTION_MIN_OBSERVED
    if int(valid_ref.sum()) >= args.min_peers:
        X_ref = X_ref[valid_ref]
    else:
        log.warning("   %s: only %d reference rows above the observation "
                    "threshold, keeping them all", run_name,
                    int(valid_ref.sum()))
    obs_test = np.isfinite(m.X_test[:, base]).mean(axis=1)
    valid_test = obs_test >= FRACTION_MIN_OBSERVED

    # ---- declared subsampling ----
    #
    # THE FIRST SEED OF THE LIST DECIDES THE TRAINING ROWS, and this ties a cell's number to the order of --seeds. MEASURED on C2_robot/P3, run 2026-09-23_blocco140__02, mahalanobis: with --seeds 0 7 and with --seeds 7 0 the same cell (same model, same seed) gives target score 9.694429 against 9.669292, and 146 nodes out of 158 change score. Two half campaigns launched with different seed lists therefore cannot be merged. The order is in summary.json inside arguments.semi, and here it is also written in the log: the choice stays the one declared in the constant, the effect does not stay silent.
    if len(X_ref) > args.max_rows_fit:
        rng = np.random.default_rng(args.seeds[0])
        # CANONICAL NAME-FREE ORDER BEFORE DRAWING, and the `np.sort(idx)` below is NOT enough on its own.
        #
        # MEASURED: `rng.choice` draws POSITIONS, and the rows of X_ref arrive sorted by (window_id, node_name). Renaming the nodes changes the order, so position 7 is a different row and the subsample is another one: under renaming the maximum score difference reaches 400.8 on P3 and 1,227.0 on P4, while on P0 and P1, where the subsampling does not kick in, it stays at zero or 1e-9. `np.sort(idx)` sorted the positions already chosen, that is it took care of the order of the result and not of the identity of the rows.
        #
        # Here the rows are reordered by their CONTENT, which the name does not touch: the same matrix gives the same sample whatever the nodes are called. The order of the rows does not matter for fitting, so reordering is free from the model's point of view.
        order = np.lexsort(np.nan_to_num(X_ref, nan=-1e18).T)
        X_can = X_ref[order]
        idx = np.sort(rng.choice(len(X_can), args.max_rows_fit, replace=False))
        X_fit = np.ascontiguousarray(X_can[idx])
        log.info("   %s: %d reference rows cut to %d with seed %d "
                 "(the FIRST of --seeds: changing their order changes the numbers)",
                 run_name, len(X_ref), args.max_rows_fit, args.seeds[0])
    else:
        X_fit = X_ref

    windows = m.test_rows["window_id"].to_numpy(dtype=np.int64)
    nodes = m.test_rows["node_name"].astype(str).to_numpy()

    # The peer nodes of a window: how many distinct nodes appear in that window with a valid row. A node alone compares with nothing, and its score is not comparable with the others'.
    peers = _peers_per_window(windows, nodes, valid_test)

    # The other sessions, with the SAME Scaler and the same valid-row rule as the test. The observed fraction is looked at on the raw rows, as for the test, not on those already imputed.
    row_sets: dict[str, RowSet] = {}
    for role, a in (getattr(m, "other", None) or {}).items():
        win_a = a.rows["window_id"].to_numpy(dtype=np.int64)
        nodes_a = a.rows["node_name"].astype(str).to_numpy()
        valid_a = np.isfinite(a.X[:, base]).mean(axis=1) >= FRACTION_MIN_OBSERVED
        row_sets[role] = RowSet(
            session=a.session, X=scaler.apply(a.X), nodes=nodes_a,
            windows=win_a, valid=valid_a,
            peers_per_window=_peers_per_window(win_a, nodes_a, valid_a))

    return Prepared(
        run=run_name, fold=fold, anomaly=str(m.note.get("anomaly_type") or ""),
        reference=m.reference, ref_pool=m.ref_pool,
        n_ref_folds=m.n_ref_folds, X_fit=X_fit, n_ref_rows=int(len(X_ref)),
        n_ref_rows_removed=m.n_ref_rows_removed,
        names_feature=list(m.names_feature), X_test=X_test, test_nodes=nodes,
        test_windows=windows, valid=valid_test, anomalous=m.anomalous,
        peers_per_window=peers, target=m.target,
        seconds=time.time() - t0, other=row_sets, note=dict(m.note),
    )


# ---------------------------------------------------------------------------
# One cell: one model, one seed, on an already prepared run.
# ---------------------------------------------------------------------------

def run_cell(p: Prepared, protocol: str, model: str, seed: int,
             args) -> tuple[list[dict], dict]:
    """Trains, scores, aggregates per node. Returns (node rows, cell row)."""
    rows, cell, _ = run_cell_full(p, protocol, model, seed, args)
    return rows, cell


def run_cell_full(p: Prepared, protocol: str, model: str,
                  seed: int, args) -> tuple[list[dict], dict, dict]:
    """run_cell plus the per-row scores. screening.

    The third value is {"test": test scores, role: scores of each RowSet in p.other}, all from the SAME model trained once: the screening uses them for the threshold and the negatives. The levers come from args.hyper and the threads from args.n_jobs, read with getattr: whoever calls with an args without those two fields (the invariance check) gets the defaults.
    """
    t0 = time.time()
    hyper = model_hyper(getattr(args, "hyper", None), model)
    score_fn, effective = fit_model(model, p.X_fit, seed, hyper=hyper,
                                    n_jobs=getattr(args, "n_jobs", None))
    scores = np.asarray(score_fn(p.X_test), dtype=float)
    if len(scores) != len(p.X_test):
        raise ValueError(
            f"{model}: {len(scores)} scores for {len(p.X_test)} rows")
    model_seconds = time.time() - t0
    per_set: dict[str, np.ndarray] = {"test": scores}
    for role, ins in p.other.items():
        s = np.asarray(score_fn(ins.X), dtype=float)
        if len(s) != len(ins.X):
            raise ValueError(f"{model}: {len(s)} scores for {len(ins.X)} "
                             f"rows of {ins.session}")
        per_set[role] = s

    tab = pd.DataFrame({
        "node": p.test_nodes,
        "window": p.test_windows,
        "score": scores,
        "valid": p.valid,
        "anomalous": p.anomalous,
    })
    peers = tab["window"].map(p.peers_per_window).fillna(0).to_numpy()
    tab["peers"] = peers

    node_rows: list[dict] = []
    n_judged = n_abstained = 0
    for node, g in tab.groupby("node", sort=True):
        good = g[g["valid"]]
        peer_median = float(np.median(good["peers"])) if len(good) else 0.0
        reason = ""
        if len(good) == 0:
            reason = "no valid row"
        elif peer_median < args.min_peers:
            reason = f"fewer than {args.min_peers} peer nodes in its windows"
        abstained = bool(reason)

        row = {
            "protocol": protocol, "model": model, "seed": seed,
            "run": p.run, "fold": p.fold, "node": str(node),
            "target_name": int(str(node) == p.target),
            "n_windows": int(g["window"].nunique()),
            "n_valid_rows": int(len(good)),
            "median_peers": round(peer_median, 1),
            "abstained": int(abstained), "reason": reason,
            "score": "", "peak_score": "", "mean_score": "",
            "median_score": "", "score_p95": "", "score_max": "",
            "score_pre": "", "anom_score": "", "delta": "",
        }
        if abstained:
            n_abstained += 1
        else:
            v = good["score"].to_numpy(dtype=float)
            pre = good.loc[~good["anomalous"], "score"].to_numpy(dtype=float)
            anom_scores = good.loc[good["anomalous"], "score"].to_numpy(dtype=float)
            top_scores = np.sort(v)[::-1][:WINDOWS_OF_PEAK]
            row["score"] = float(np.mean(top_scores))
            row["peak_score"] = float(np.mean(top_scores))
            row["mean_score"] = float(np.mean(v))
            row["median_score"] = float(np.median(v))
            row["score_p95"] = float(np.quantile(v, QUANTILE_SCORE))
            row["score_max"] = float(np.max(v))
            if len(pre):
                row["score_pre"] = float(np.median(pre))
            if len(anom_scores):
                row["anom_score"] = float(np.median(anom_scores))
            if len(pre) and len(anom_scores):
                row["delta"] = float(np.median(anom_scores) - np.median(pre))
            n_judged += 1
        node_rows.append(row)

    judged_nodes = pd.DataFrame([r for r in node_rows if not r["abstained"]])
    cell = {
        "protocol": protocol, "model": model, "seed": seed,
        "run": p.run, "fold": p.fold, "outcome": "ok", "error": "",
        "anomaly": p.anomaly,
        "target_name": p.target,
        "present_target": int(p.target in set(tab["node"].astype(str))),
        "reference": p.reference, "pool_ref": int(p.ref_pool),
        "n_ref_fold": p.n_ref_folds,
        "n_ref_rows": p.n_ref_rows,
        "n_removed_ref_rows": p.n_ref_rows_removed,
        "n_rows_fit": int(len(p.X_fit)),
        "n_feature": len(p.names_feature),
        "n_test_rows": int(len(p.X_test)),
        "n_test_windows": int(len(np.unique(p.test_windows))),
        "n_anomalous_windows": int(len(np.unique(p.test_windows[p.anomalous]))),
        "n_test_nodes": int(tab["node"].nunique()),
        "n_judged_nodes": n_judged,
        "n_abstained_nodes": n_abstained,
        "target_score": "", "median_score": "",
        "target_rank": "", "rank_delta": "", "anom_rank": "",
        "n_tied": "",
        "top1": "", "top3": "", "top1_delta": "", "top3_delta": "",
        "anom_top1": "", "anom_top3": "",
        "preparation_seconds": round(p.seconds, 2),
        "model_seconds": round(model_seconds, 2),
        # The lever with the value used and what the model really did, in every mode and not only in the screening.
        "hyper": json.dumps(hyper, sort_keys=True),
        "effective_hyper": json.dumps(effective, sort_keys=True),
        "n_jobs": -1 if getattr(args, "n_jobs", None) is None else int(args.n_jobs),
    }

    if len(judged_nodes):
        cell["median_score"] = float(judged_nodes["score"].median())
        # Rank 1 = highest score, and ties get the AVERAGE rank. It is not a detail: with the NULL control all scores are equal, and with the minimum rank the target would come out first in every run, that is the detector that says nothing would look perfect. With the average rank it comes out at (n+1)/2, which is the level of not knowing. How many nodes share the target's score is in n_tied anyway, because a close tie must be visible.
        for column, (key, top1, top3) in RANK_FIELDS.items():
            v = pd.to_numeric(judged_nodes[column], errors="coerce")
            if v.notna().sum() == 0:
                continue
            ranks = v.rank(ascending=False, method="average")
            target_row = judged_nodes["node"] == p.target
            if target_row.any() and v[target_row].notna().all():
                r = float(ranks[target_row].iloc[0])
                cell[key] = round(r, 1)
                if column == "score":
                    cell["n_tied"] = int(
                        (v == v[target_row].iloc[0]).sum())
                cell[top1] = int(r == 1)
                cell[top3] = int(r <= 3)
        target_row = judged_nodes["node"] == p.target
        if target_row.any():
            cell["target_score"] = float(judged_nodes.loc[target_row, "score"].iloc[0])
    return node_rows, cell, per_set


# ---------------------------------------------------------------------------

# the culprit is ranked by three columns of the node rows; each fills its rank and its two top flags in the cell
RANK_FIELDS = {"score": ("target_rank", "top1", "top3"),
               "delta": ("rank_delta", "top1_delta", "top3_delta"),
               "anom_score": ("anom_rank", "anom_top1", "anom_top3")}

NODE_FIELDS = ["protocol", "model", "seed", "run", "fold", "node",
               "target_name", "n_windows", "n_valid_rows", "median_peers",
               "abstained", "reason", "score", "peak_score",
               "mean_score", "median_score", "score_p95",
               "score_max", "score_pre", "anom_score", "delta"]

CELL_FIELDS = ["protocol", "model", "seed", "run", "fold", "outcome",
               "error", "anomaly", "target_name", "present_target",
               "reference", "pool_ref", "n_ref_fold", "n_ref_rows",
               "n_removed_ref_rows", "n_rows_fit", "n_feature",
               "n_test_rows", "n_test_windows", "n_anomalous_windows",
               "n_test_nodes", "n_judged_nodes", "n_abstained_nodes",
               "target_score", "median_score", "target_rank",
               "rank_delta", "anom_rank", "n_tied",
               "top1", "top3", "top1_delta",
               "top3_delta", "anom_top1", "anom_top3",
               "preparation_seconds", "model_seconds",
               # screening, at the end: whoever reads by name sees no difference, whoever reads by position finds the old ones in their place. The meaning is in the docstring at the top.
               "hyper", "effective_hyper", "n_jobs",
               "threshold", "threshold_n_windows_calibration",
               "n_windows_with_score", "detected", "latency_s",
               "n_alarms", "n_alarms_inside",
               "windows_preonset", "false_alarms_preonset", "false_alarms_per_hour_preonset",
               "preonset_in_sample",
               "negatives_session", "reason_negatives",
               "negatives_windows", "negatives_false_alarms", "negatives_false_alarms_per_hour"]


# ---------------------------------------------------------------------------
# Threshold, operating point, reference check, trace. Nothing in this section runs in the historical and trial modes.
# ---------------------------------------------------------------------------

def cell_jobs() -> tuple[int, str]:
    """How many threads IsolationForest and LOF may open, and where that comes from.

    Before, they had n_jobs=-1, that is all cores, whatever tokens the cell had. The scheduler imposes the tokens in the environment (OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and three others) and the worker calls this main() in the same process, so the variable is already there: the same one is read and no extra argument is invented. Without the variable, for whoever launches by hand, it stays -1 as before.
    """
    raw = os.environ.get("OMP_NUM_THREADS", "")
    try:
        k = int(raw)
    except ValueError:
        k = 0
    if k >= 1:
        return k, f"OMP_NUM_THREADS={raw}"
    return -1, "OMP_NUM_THREADS missing or not valid: n_jobs=-1, all the cores"


def read_hyper(pairs: list[str] | None, models: list[str]) -> dict:
    """--hyper KEY=VALUE, value in JSON, each one checked against MODEL_LEVERS.

    The form is that of the Step executor's hyperparameter reader, which is the one with which the scheduler passes hyperparameters (k=json.dumps(v)). Here, though, nothing passes without a check: an unknown lever, one of an absent model, a repeated one, one of the wrong kind or out of range stops the cell, because a lever that arrives and does not act is the defect that made 960 copies.
    """
    owner = {k: m for m, levers in MODEL_LEVERS.items() for k in levers}
    parsed: dict = {}
    for c in pairs or ():
        if "=" not in c:
            raise SystemExit(f"--hyper wants KEY=VALUE, received {c!r}")
        k, _, v = c.partition("=")
        k = k.strip()
        try:
            value = json.loads(v)
        except json.JSONDecodeError:
            value = v
        if k in parsed:
            raise SystemExit(f"--hyper {k} passed twice")
        if k in LANE_LEVERS:
            raise SystemExit(
                f"--hyper {k}: it is a lane lever and has its own flag "
                f"(--{k.replace('_', '-')}); passed here it would arrive twice")
        if k not in owner:
            raise SystemExit(
                f"--hyper {k}: no model of the classic lane has this "
                f"lever. The levers are {sorted(owner)}, one per model "
                f"({ {m: list(l) for m, l in MODEL_LEVERS.items()} }); "
                "mahalanobis, nsigma, null and random have none")
        if owner[k] not in models:
            raise SystemExit(
                f"--hyper {k}: it is the lever of {owner[k]}, which is not among "
                f"--models {models}: it would arrive and not act")
        kind = MODEL_LEVERS[owner[k]][k][0]
        is_number = (isinstance(value, (int, float))
                     and not isinstance(value, bool) and np.isfinite(value))
        if kind == "whole":
            if not (is_number and isinstance(value, int) and value >= 1):
                raise SystemExit(f"--hyper {k}={v}: an integer >= 1 is required")
        elif kind == "fraction":
            if not (is_number and 0.0 < float(value) < 1.0):
                raise SystemExit(f"--hyper {k}={v}: a fraction in (0, 1) is required")
            value = float(value)
        elif kind == "quota":
            if not (is_number and 0.0 < float(value) <= 1.0):
                raise SystemExit(f"--hyper {k}={v}: a number in (0, 1] is required")
            value = float(value)
        parsed[k] = value
    return parsed


def load_thresholds():
    """The fold-thresholds module, imported only here and only in the screening.

    Lazy because it imports the protocol module, which imports the bench builder: a chain that the historical and trial modes must neither pay for nor be able to break. If it is not there, the error says so instead of falling back on a copy of the definition, which is the way two operating points diverge.
    """
    try:
        from ros2_anomaly.evaluation import fold_thresholds  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(
            "the screening calibrates the threshold with fold_thresholds.operating_point, and "
            f"ros2_anomaly.evaluation.fold_thresholds does not import ({type(exc).__name__}: {exc}): "
            "the package must be importable (installed, or its checkout in PYTHONPATH)") from exc
    for name in ("operating_point", "Reference"):
        if not callable(getattr(fold_thresholds, name, None)):
            raise SystemExit(f"fold_thresholds does not expose {name}: the definition of the "
                             "operating point is not the one this executor is written on")
    return fold_thresholds


_BLOCK_RE = re.compile(r"block(\d+)")


def block_number(name: str) -> int | None:
    """The block number written in the name of a run or a session."""
    m = _BLOCK_RE.search(str(name))
    return int(m.group(1)) if m else None


def block_of_run(run_name: str) -> str:
    """'2026-09-23_blocco122__01_cpu_creep' -> '2026-09-23_blocco122'."""
    return run_name.split("__", 1)[0]


@dataclass
class RunPlan:
    """What the screening does with a run, decided from the NAMES before reading.

    `mode` is "judgement" for the runs of --run and, for the calibration ones, "baseline" (P0: the model learns from the __pre and scores the block baseline) or "before_fault" (P1: it learns from the baseline and scores the __test before the fault).
    """

    run: str
    fold: str
    mode: str
    reference: str
    test_session: str
    scored: str | None            # the session that goes into the pool or into the negatives
    reason: str                   # why `scored` is missing, if it is
    window_s: float
    window_from_meta: bool
    preonset_in_sample: bool


def plan_run(dataset: Path, protocol: str, run_name: str,
             run_fold: dict[str, str], manifest: dict, *,
             training: set[str], judged_boots: set[str],
             sessions: set[str], forbidden: set[int],
             judged: bool) -> tuple[RunPlan | None, list[str]]:
    """The plan of a run and the problems found, looking only at meta and names.

    The boots the REFERENCE may come from: for a judged run its own (P0, and P1 on the robot) plus the training ones (P1 in simulation, where the reference is the baseline of another boot); for a calibration run only the training ones. The session scored besides the test comes from the judged boots for the negatives and from the training ones for the calibration. A pool reference never passes: the pools of these datasets merge sealed, reserved and judged boots, and separating them would require reading the sealed sessions. Only the run's meta.json and folder names are read.
    """
    problems: list[str] = []
    fold = run_fold.get(run_name)
    if not fold:
        return None, [f"{run_name}: boot unknown in folds.json"]
    admitted = (training | {fold}) if judged else set(training)
    admitted_scored = set(judged_boots) if judged else set(training)
    meta = read_meta(dataset / protocol / run_name, dataset, manifest)
    ref = Path(str(meta.get("baseline_session", ""))).name
    test = Path(str(meta.get("test_session", ""))).name
    if not ref or not test:
        return None, [f"{run_name}: meta.json without baseline_session or test_session"]

    def boots_of(name: str) -> frozenset[str]:
        return folds_of_session(name, run_fold)

    if ref.startswith("pool"):
        problems.append(f"{run_name}: pool reference {ref}, not admitted in the "
                        "screening (it merges boots that are not admitted)")
    else:
        b = boots_of(ref)
        if not b:
            problems.append(f"{run_name}: reference {ref} without a recognised "
                            "boot, it cannot be checked")
        elif not b <= admitted:
            problems.append(f"{run_name}: reference {ref} from the boot "
                            f"{sorted(b - admitted)}, not admitted")
    if boots_of(test) != frozenset([fold]):
        problems.append(f"{run_name}: test session {test} with boots "
                        f"{sorted(boots_of(test))} instead of {fold}")
    for name in (run_name, ref, test):
        if block_number(name) in forbidden:
            problems.append(f"{run_name}: {name} is in a sealed or "
                            "reserved block")

    window_meta = meta.get("window_size_s")
    in_sample = ref == f"{run_name}__pre"
    scored: str | None = None
    reason = ""
    if judged or in_sample:
        # The block baseline: negatives for the judged runs, pool for the calibration on P0. For the judged runs it is never the reference itself (P1 on the robot), which would make it in sample.
        candidate = f"{block_of_run(run_name)}__baseline"
        b = boots_of(candidate)
        if candidate not in sessions:
            reason = f"the baseline of the block {candidate} is not in sessions"
        elif candidate == ref:
            reason = ("the baseline of the block is the reference of the run: "
                      "scoring it would be in sample")
        elif not b:
            reason = f"the baseline {candidate} has no recognised boot"
        elif not b <= admitted_scored:
            reason = (f"the baseline {candidate} comes from {sorted(b)}, not "
                      "admitted for this use")
        elif block_number(candidate) in forbidden:
            reason = f"the baseline {candidate} is in a forbidden block"
        else:
            scored = candidate
        mode = "judgement" if judged else "baseline"
    else:
        # P1: the reference is a baseline, the __test of the training run before the fault is scored. The stretch is delimited by the fault windows, so the meta must declare them.
        mode = "before_fault"
        if not meta.get("anomaly_range_seconds"):
            reason = "the meta does not declare the interval of the fault"
        else:
            scored = test
    if not judged and scored is None and not problems:
        problems.append(f"{run_name}: nothing to score for the calibration: {reason}")
    return RunPlan(
        run=run_name, fold=fold, mode=mode, reference=ref, test_session=test,
        scored=scored, reason=reason,
        window_s=float(window_meta) if window_meta else 10.0,
        window_from_meta=bool(window_meta), preonset_in_sample=in_sample,
    ), problems


def window_scores(scores: np.ndarray, nodes: np.ndarray,
                  windows: np.ndarray, valid: np.ndarray,
                  peers_per_window: dict[int, int],
                  min_peers: int) -> tuple[np.ndarray, np.ndarray, int]:
    """The WINDOW score: the maximum over the nodes that do not abstain.

    The abstention is that of run_cell, row by row the same rule: a node abstains if it has no valid rows or if the median of its peers, on its valid rows, is below min_peers. Inside a window the maximum of the valid rows of the judged nodes is taken. The maximum and not the mean because the alarm is a system alarm and the fault is a node's: the mean over thirty or a hundred and fifty nodes would drown exactly that node.

    Returns (sorted windows, score per window, judged nodes). A window without judged nodes has NaN: it does not ring and does not enter the pool.
    """
    all_windows = np.unique(windows)
    if len(scores) == 0:
        return all_windows, np.full(len(all_windows), np.nan), 0
    tab = pd.DataFrame({"node": nodes, "window": windows,
                        "score": scores, "valid": valid})
    tab["peers"] = tab["window"].map(peers_per_window).fillna(0).to_numpy()
    good = tab[tab["valid"]]
    median = good.groupby("node")["peers"].median()
    judged_nodes = median.index[median >= min_peers]
    chosen = good[good["node"].isin(judged_nodes)]
    s = chosen.groupby("window")["score"].max().reindex(all_windows)
    return all_windows, s.to_numpy(dtype=float), int(len(judged_nodes))


def node_scores(scores: np.ndarray, nodes: np.ndarray,
                windows: np.ndarray, valid: np.ndarray,
                peers_per_window: dict[int, int],
                min_peers: int) -> pd.DataFrame:
    """The NODE score.

    The same filter as `window_scores` (valid rows of the nodes that do not abstain), and for each (window, node) the maximum of its rows (two processes with the same name give two rows). Returns a table of windows x judged nodes, NaN where the node has no valid rows: the row maximum is by construction the window score.
    """
    if len(scores) == 0:
        return pd.DataFrame(index=np.unique(windows), dtype=float)
    tab = pd.DataFrame({"node": nodes, "window": windows,
                        "score": scores, "valid": valid})
    tab["peers"] = tab["window"].map(peers_per_window).fillna(0).to_numpy()
    good = tab[tab["valid"]]
    median = good.groupby("node")["peers"].median()
    judged_nodes = median.index[median >= min_peers]
    chosen = good[good["node"].isin(judged_nodes)]
    return (chosen.groupby(["window", "node"])["score"].max()
            .unstack("node").reindex(np.unique(windows)).astype(float))


def calibrate_protocol(protocol: str, plans: list[RunPlan],
                       run_fold: dict[str, str], ctx: dict, args,
                       thresholds_mod, trace: dict) -> dict:
    """The threshold of each (model, seed) on the protocol's calibration pool.

    Each calibration run is prepared ONCE and all models and seeds reuse it, as for the judged runs. For each model the run trains ITS model on its reference, as it would if it were judged, and scores the plan's session: windows that model has not seen. The pool is the window scores of all runs; the threshold is the 1 - alpha quantile, with the alpha of operating_point of the fold-thresholds module at one alarm per system hour. The matrices are thrown away after each run: only the window scores are kept, which are few.
    """
    keys = [(m, s) for m in args.models for s in args.seeds]
    pool: dict[tuple, list[np.ndarray]] = {k: [] for k in keys}
    references: dict[tuple, list] = {k: [] for k in keys}
    runs_used: dict[tuple, list[str]] = {k: [] for k in keys}
    nan_per_key: dict[tuple, int] = {k: 0 for k in keys}
    failed: dict[str, str] = {}
    failed_model: dict[tuple, dict[str, str]] = {k: {} for k in keys}
    effective: dict[tuple, dict[str, int]] = {k: {} for k in keys}
    t0 = time.time()
    for i, plan in enumerate(plans, 1):
        trace["adaptation_sessions"].add(plan.reference)
        trace["calibration_sessions"].add(plan.scored)
        try:
            if plan.mode == "baseline":
                p = prepare_run(protocol, plan.run, run_fold, ctx, args,
                                other={"calibration": plan.scored},
                                test="none")
                ins = p.other["calibration"]
            else:
                p = prepare_run(protocol, plan.run, run_fold, ctx, args,
                                test="before_fault")
                ins = RowSet(session=plan.scored, X=p.X_test,
                             nodes=p.test_nodes, windows=p.test_windows,
                             valid=p.valid,
                             peers_per_window=p.peers_per_window)
        except Exception as exc:  # noqa: BLE001
            failed[plan.run] = f"preparazione: {type(exc).__name__}: {exc}"
            log.warning("   calibration %s [%d/%d] %s: PREPARATION FAILED %s",
                        protocol, i, len(plans), plan.run, failed[plan.run])
            continue
        for k in keys:
            model, seed = k
            try:
                score_fn, eff = fit_model(
                    model, p.X_fit, seed,
                    hyper=model_hyper(args.hyper, model), n_jobs=args.n_jobs)
                s = np.asarray(score_fn(ins.X), dtype=float)
                _, s_w, n_judged = window_scores(
                    s, ins.nodes, ins.windows, ins.valid,
                    ins.peers_per_window, args.min_peers)
            except Exception as exc:  # noqa: BLE001
                failed_model[k][plan.run] = f"{type(exc).__name__}: {exc}"
                continue
            finite = s_w[np.isfinite(s_w)]
            nan_per_key[k] += int((~np.isfinite(s_w)).sum())
            for kk, vv in eff.items():
                if kk != "n_jobs":
                    entry = f"{kk}={vv}"
                    effective[k][entry] = effective[k].get(entry, 0) + 1
            if finite.size == 0 or n_judged == 0:
                failed_model[k][plan.run] = "no window with a judged node"
                continue
            pool[k].append(finite)
            runs_used[k].append(plan.run)
            references[k].append(thresholds_mod.Reference(
                run=plan.run, boot=plan.fold, scores=finite,
                n_raw=int(finite.size), removed_windows=0,
                inner_boundary=False, n_nodes=n_judged,
                reference_session=str(plan.scored), in_sample=False))
        log.info("   calibration %s [%2d/%2d] %-46s %s, %d rows, %.1f s", protocol,
                 i, len(plans), plan.run[:46], plan.mode, len(ins.X),
                 time.time() - t0)

    window_sizes = sorted({pp.window_s for pp in plans})
    from_meta = all(pp.window_from_meta for pp in plans)
    min_false_alarms = int(getattr(thresholds_mod, "EXPECTED_MIN_FALSE_ALARMS", 5))
    per_key: dict[str, dict] = {}
    for k in keys:
        model, seed = k
        entry: dict = {"model": model, "seed": seed,
                       "hyper": model_hyper(args.hyper, model),
                       "effective_values": effective[k],
                       "used_runs": runs_used[k],
                       "runs_failed_in_model": failed_model[k],
                       "n_windows_without_score": nan_per_key[k]}
        if not pool[k]:
            entry.update(threshold=None, reason="calibration pool empty")
        elif len(window_sizes) != 1:
            entry.update(threshold=None, reason=f"windows of different duration {window_sizes}: "
                         "one alarm per hour has no single alpha")
        else:
            sample = np.concatenate(pool[k])
            point = thresholds_mod.operating_point(
                references[k], alarms_per_hour=ALARMS_PER_HOUR_SCREENING,
                decision_unit="system", window_s=window_sizes[0],
                window_from_meta=from_meta)
            q = 1.0 - float(point.alpha)
            threshold = float(np.quantile(sample, q))
            entry.update(
                threshold=threshold, quantile=q, alpha=float(point.alpha),
                n_windows=int(sample.size), n_run=len(runs_used[k]),
                boots=sorted({run_fold.get(r, "") for r in runs_used[k]}),
                expected_false_alarms=round(float(point.alpha) * sample.size, 3),
                resolvable=bool(float(point.alpha) * sample.size >= min_false_alarms),
                min_expected_false_alarms=min_false_alarms,
                saturate_max=bool(threshold >= float(np.max(sample))),
                degenerate_sample=bool(float(np.max(sample)) <= float(np.min(sample))),
                realized_on_pool=round(float(np.mean(sample > threshold)), 6),
                operating_point=point.riga())
        per_key[f"{model}/{seed}"] = entry
    return {"protocol": protocol,
            "run_candidate": [pp.run for pp in plans],
            "runs_failed_in_preparation": failed,
            "mode": sorted({pp.mode for pp in plans}),
            "seconds": round(time.time() - t0, 1),
            "per_model": per_key}


def screening_fields(p: Prepared, scores: dict[str, np.ndarray],
                     entry: dict | None, plan: RunPlan, args) -> dict:
    """The threshold fields for a row of cells.csv.

    On the test: window score, alarm above the threshold (strict, as in the fold-thresholds calibration), detected if there is an alarm between the first and the last window of the fault, latency from the first window of the fault to the first alarm inside, false alarms before the fault. They are the definitions of the Step executor's per-run row, because two arms that count the same names in two ways cannot be compared. On the negatives: the alarms on the block baseline, which is clean by construction.
    """
    window_s = plan.window_s
    fields: dict = {"preonset_in_sample": int(plan.preonset_in_sample),
                    "negatives_session": plan.scored or "",
                    "reason_negatives": plan.reason}
    w, s_w, _ = window_scores(scores["test"], p.test_nodes,
                              p.test_windows, p.valid,
                              p.peers_per_window, args.min_peers)
    has_score = np.isfinite(s_w)
    fields["n_windows_with_score"] = int(has_score.sum())
    if entry is None or entry.get("threshold") is None:
        fields["reason_negatives"] = fields["reason_negatives"] or "threshold missing"
        return fields
    threshold = float(entry["threshold"])
    fields["threshold"] = threshold
    fields["threshold_n_windows_calibration"] = int(entry["n_windows"])

    anomalous_win = (pd.Series(p.anomalous).groupby(p.test_windows).any()
                     .reindex(w, fill_value=False).to_numpy(dtype=bool))
    alarm = has_score & (s_w > threshold)
    pos = np.flatnonzero(anomalous_win)
    n = len(w)
    inside = np.zeros(n, dtype=bool)
    if pos.size:
        inside[pos[0]:pos[-1] + 1] = True
        before = np.arange(n) < pos[0]
    else:
        before = np.ones(n, dtype=bool)
    detected = np.flatnonzero(alarm & inside)
    if pos.size:
        fields["detected"] = int(detected.size > 0)
        if detected.size:
            fields["latency_s"] = float((w[detected[0]] - w[pos[0]]) * window_s)
    fields["n_alarms"] = int(alarm.sum())
    fields["n_alarms_inside"] = int((alarm & inside).sum())
    pre_scored = before & has_score
    fields["windows_preonset"] = int(pre_scored.sum())
    fields["false_alarms_preonset"] = int((alarm & before).sum())
    hours = pre_scored.sum() * window_s / 3600.0
    if hours > 0:
        fields["false_alarms_per_hour_preonset"] = round(fields["false_alarms_preonset"] / hours, 4)

    if "negatives" in scores and "negatives" in p.other:
        ins = p.other["negatives"]
        _, s_n, _ = window_scores(scores["negatives"], ins.nodes,
                                  ins.windows, ins.valid,
                                  ins.peers_per_window, args.min_peers)
        has_score_n = np.isfinite(s_n)
        false_alarms = int((has_score_n & (s_n > threshold)).sum())
        fields["negatives_windows"] = int(has_score_n.sum())
        fields["negatives_false_alarms"] = false_alarms
        hours_n = has_score_n.sum() * window_s / 3600.0
        if hours_n > 0:
            fields["negatives_false_alarms_per_hour"] = round(false_alarms / hours_n, 4)
    return fields


def _on_windows(w: np.ndarray, s_w: np.ndarray, all_ids: np.ndarray,
                w0: int | None) -> tuple[np.ndarray, np.ndarray]:
    """The scalar put back on all the windows of the session after the edges (NaN where no node is judged), in label coordinates."""
    all_ids = np.asarray(all_ids, dtype=np.int64)
    outside = np.setdiff1d(w, all_ids)
    if outside.size:
        raise ValueError(f"meter: {outside.size} windows scored outside the "
                         f"session without edges (the first {int(outside[0])})")
    if w0 is None:
        raise ValueError("meter: the source did not remove the edges (w0 missing)")
    s = pd.Series(s_w, index=w).reindex(all_ids).to_numpy(dtype=np.float64)
    return (all_ids - int(w0)).astype(np.int64), s


def _nodes_on_windows(tab: pd.DataFrame, all_ids: np.ndarray,
                      w0: int | None) -> pd.DataFrame:
    """The node table put back on the rows of `_on_windows` (all the windows of the session after the edges, NaN where missing)."""
    return tab.reindex(np.asarray(all_ids, dtype=np.int64))


def meter_scalar(p: Prepared, scores: np.ndarray, args
                 ) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """The meter scalar on all the windows of the test.

    It is the `window_scores` of the cell, put back on ALL the windows of the __test left after the edges (NaN where no node is judged), with the label coordinates: window_id minus the first window of the session before the edges. Returns (window_id, score).

    It also returns the windows x nodes table of `node_scores`, on the same rows (third element).
    """
    w, s_w, _ = window_scores(scores, p.test_nodes, p.test_windows,
                              p.valid, p.peers_per_window, args.min_peers)
    all_ids = p.note.get("id_test_windows", w)
    wid, s = _on_windows(w, s_w, all_ids, p.note.get("w0_test"))
    tn = node_scores(scores, p.test_nodes, p.test_windows, p.valid,
                     p.peers_per_window, args.min_peers)
    return wid, s, _nodes_on_windows(tn, all_ids, p.note.get("w0_test"))


def meter_scalar_other(p: Prepared, role: str, scores: np.ndarray, args
                       ) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """The same scalar on another session of the run (the block baseline on P0), with the baseline's window_id."""
    ins = p.other[role]
    w0, all_ids = p.note["other_windows"][role]
    w, s_w, _ = window_scores(scores, ins.nodes, ins.windows, ins.valid,
                              ins.peers_per_window, args.min_peers)
    wid, s = _on_windows(w, s_w, all_ids, w0)
    # The nodes, on the same rows
    tn = node_scores(scores, ins.nodes, ins.windows, ins.valid,
                     ins.peers_per_window, args.min_peers)
    return wid, s, _nodes_on_windows(tn, all_ids, w0)


def meter_windows(ctx: dict, session: str
                  ) -> tuple[np.ndarray, np.ndarray, None]:
    """The windows of a session after the edges, for the NaN rows of a run the model could not score (a shortened reference that is too short, a failed preparation): the run stays in the file, «not judgeable», instead of disappearing."""
    src = ctx["source"]
    df = src.m.load_session(src.dataset / "sessions" / session)
    w0 = int(df["window_id"].min())
    df = src.m.remove_edges(df, session)
    all_ids = np.sort(df["window_id"].unique()).astype(np.int64)
    # Third element, no nodes (NaN rows in the nodes too)
    return (all_ids - w0).astype(np.int64), np.full(len(all_ids), np.nan), None


def meter_calibration_pool(protocol: str, calibration_pool_runs: list[str],
               run_fold: dict[str, str], ctx: dict, args,
               training: set[str], trace: dict,
               baselines: dict[str, str], test_of: dict[str, str]) -> dict:
    """The meter POOL: the runs of the training boots.

    Each run is prepared like a judged one (the reference is that of its meta, that is the __pre held to 60% on P0 and the baseline on P1; whole test, edges removed) and the model of each (model, seed) learns from the reference and scores its __test, as it would if the run were judged. On P0 the same model also scores the block baseline (`baselines`), row `pool_base`. A run that cannot be prepared, or a model that cannot be fitted, gives NaN rows with the reason. Returns {"per_key": {(model, seed): [(run, role, window_id, score)]}, "without_score": {...}}.
    """
    keys = [(m, s) for m in args.models for s in args.seeds]
    per_key: dict[tuple, list] = {k: [] for k in keys}
    missing_scores: dict[str, str] = {}
    t0 = time.time()

    def nan_rows(name: str, role: str, session: str, reason: str, ks) -> None:
        try:
            wid, sc, tn = meter_windows(ctx, session)
        except Exception as exc:  # noqa: BLE001
            missing_scores[f"{name}/{role}"] = f"{reason}; windows unreadable: {exc}"
            return
        for k in ks:
            per_key[k].append((name, role, wid, sc, tn))
            missing_scores[f"{name}/{role}/{k[0]}/{k[1]}"] = reason[:300]

    for i, name in enumerate(calibration_pool_runs, 1):
        if run_fold.get(name) not in training:
            raise ValueError(f"meter: {name} is not of a training boot "
                             "and it is in the pool")
        base = baselines.get(name)
        try:
            p = prepare_run(protocol, name, run_fold, ctx, args,
                            other={"base": base} if base else None)
        except Exception as exc:  # noqa: BLE001
            reason = f"preparazione: {type(exc).__name__}: {exc}"
            nan_rows(name, "calibration_pool", test_of[name], reason, keys)
            if base:
                nan_rows(name, "calibration_pool_baseline", base, reason, keys)
            continue
        trace["adaptation_sessions"].add(p.reference)
        trace["calibration_sessions"].add(p.note.get("test_session"))
        if base:
            trace["calibration_sessions"].add(base)
        for k in keys:
            model, seed = k
            try:
                score_fn, _ = fit_model(
                    model, p.X_fit, seed,
                    hyper=model_hyper(args.hyper, model), n_jobs=args.n_jobs)
                s = np.asarray(score_fn(p.X_test), dtype=float)
                per_key[k].append((name, "calibration_pool", *meter_scalar(p, s, args)))
                if base:
                    sb = np.asarray(score_fn(p.other["base"].X), dtype=float)
                    per_key[k].append(
                        (name, "calibration_pool_baseline", *meter_scalar_other(p, "base", sb, args)))
            except Exception as exc:  # noqa: BLE001
                reason = f"modello: {type(exc).__name__}: {exc}"
                done = {q for n_, q, *_ in per_key[k] if n_ == name}
                if "calibration_pool" not in done:
                    nan_rows(name, "calibration_pool", test_of[name], reason, [k])
                if base and "calibration_pool_baseline" not in done:
                    nan_rows(name, "calibration_pool_baseline", base, reason, [k])
        log.info("   meter pool %s [%2d/%2d] %-46s %d rows, %.1f s",
                 protocol, i, len(calibration_pool_runs), name[:46], len(p.X_test),
                 time.time() - t0)
    return {"per_key": per_key, "without_score": missing_scores,
            "seconds": round(time.time() - t0, 1)}


def write_meter(out: Path, dataset: Path, args, entries: dict,
                judged_runs: set[str], run_fold: dict[str, str],
                training: set[str], manifest: dict, extra: dict) -> list[str]:
    """One .npz per (protocol, model, seed), written atomically.

    `entries` is {(protocol, model, seed): [(run, role, window_id, score, nodes)]}. A run that is neither judged nor of a training boot stops the cell.

    `nodes` is the windows x nodes table of `node_scores` (None for the NaN rows), and the file also carries `nodes` (str, sorted union) and `node_score` (float32, rows x nodes, NaN where the node is absent or not judged).
    """
    run_man = manifest.get("runs") or {}
    single = len(entries) <= 1
    written = []
    for (protocol, model, seed), rows in sorted(entries.items()):
        pieces = {k: [] for k in ("run", "role", "window_id", "score",
                                  "time_s", "n_prefix")}
        counts = {"calibration_pool": 0, "judged": 0, "calibration_pool_baseline": 0, "judged_baseline": 0}
        node_blocks: list = []
        for name, role, wid, sc, tn in rows:
            if (run_man.get(name) or {}).get("sham"):
                continue
            if role not in counts:
                raise ValueError(f"meter: role {role!r} unknown")
            if (role.startswith("judged")
                    and (name not in judged_runs
                         or run_fold.get(name) in training)) \
                    or (role.startswith("calibration_pool")
                        and run_fold.get(name) not in training):
                raise ValueError(f"meter: the run {name} ({run_fold.get(name)}) "
                                 f"as {role} belongs neither to the pool nor to the "
                                 "judged ones")
            n = len(wid)
            pieces["run"].append(np.full(n, name, dtype=object))
            pieces["role"].append(np.full(n, role, dtype=object))
            pieces["window_id"].append(np.asarray(wid, dtype=np.int64))
            pieces["score"].append(np.asarray(sc, dtype=np.float64))
            pieces["time_s"].append(np.asarray(wid, dtype=np.float64) * 10.0)
            pieces["n_prefix"].append(np.full(
                n, (int((run_man.get(name) or {}).get("n_pre_windows", -1))
                    if not role.endswith("_baseline") else -1), dtype=np.int64))
            counts[role] += 1
            if tn is not None and len(tn) != n:
                raise ValueError(f"meter: {name} {role}: {len(tn)} rows of "
                                 f"nodes against {n} windows")
            node_blocks.append((n, tn))
        if not counts["calibration_pool"] or not counts["judged"]:
            raise ValueError(f"meter {protocol}/{model}/{seed}: pool "
                             f"{counts['calibration_pool']} runs and judged "
                             f"{counts['judged']}, the file cannot be used")
        arr = {k: np.concatenate(v) for k, v in pieces.items()}
        arr["run"] = arr["run"].astype(str)
        arr["role"] = arr["role"].astype(str)
        # The two attribution keys
        node_names = sorted({str(c) for _, tn in node_blocks if tn is not None
                             for c in tn.columns})
        node_col = {c: j for j, c in enumerate(node_names)}
        pn = np.full((len(arr["window_id"]), len(node_names)), np.nan, dtype=np.float32)
        i0 = 0
        for n, tn in node_blocks:
            if tn is not None and tn.shape[1]:
                pn[i0:i0 + n, [node_col[str(c)] for c in tn.columns]] = (
                    tn.to_numpy(dtype=np.float64).astype(np.float32))
            i0 += n
        arr["nodes"] = np.asarray(node_names, dtype=str)
        arr["node_score"] = pn
        is_control = model in ("null", "random")
        info = {"signature": out.name, "arm": "name_free",
                "executor": "run_name_free", "model": model,
                "protocol": protocol, "seed": int(seed),
                "dataset": str(dataset), "meter": args.meter,
                "scalar": METER_SCALAR, "window_s": 10.0,
                "edges": "removed the first window of every session read and "
                         "the last one except for the __pre "
                         "(representation.remove_edges)",
                "window_id": "window of the __test minus its first window "
                             "before the edges, the coordinates of the labels",
                "n_run": counts, "hyper": model_hyper(args.hyper, model),
                "holdout": ("on P0 the reference is the first 60% of the __pre "
                           "(window_id < ceil(0.6 * n_pre_windows)) without the "
                           "first window; inside it, statistics on the head and "
                           "model on the tail of 40%"
                           if protocol == "P0" else "does not apply"),
                "calibration_pool_in_sample": False,
                "calibration_pool_in_sample_why": ("every run of the pool has its own "
                                             "model, adapted only on its own "
                                             "reference"),
                "baseline_rows": ("roles *_baseline: the baseline of the block with the "
                               "model adapted on the __pre of the run, "
                               "window_id of the baseline minus its first "
                               "window" if protocol == "P0" else "none"),
                "training_folds": sorted(training),
                "attribution": "node",
                "node_score": (
                    "maximum of the rows of the node in the window (the row "
                    "score of the model), on the judged nodes and valid rows "
                    "of scores_of_window only: the maximum over the nodes is the "
                    "window score; NaN where the node has no valid rows "
                    "or abstains"
                    + ("; NULL OR RANDOM CONTROL: the order of the nodes has no "
                       "meaning and serves only as a bar" if is_control else "")),
                "exact_node_score": True,
                "meaningful_node_score": not is_control,
                "attribution_version": "attribution_20261026 v1", **extra}
        arr["info"] = np.array(json.dumps(info, default=str))
        if single:
            file_name = "meter_scores.npz"
        elif len(args.models) > 1:
            file_name = f"meter_scores__{protocol}__{model}__s{int(seed)}.npz"
        else:
            file_name = f"meter_scores__{protocol}__s{int(seed)}.npz"
        tmp = out / f".{file_name}.{os.getpid()}.tmp"
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, **arr)  # lossless: the per-node scores are heavy (register 3.16)
        os.replace(tmp, out / file_name)
        written.append(file_name)
        log.info("   meter: %s, calibration pool %d runs, judged %d, %d rows", file_name,
                 counts["calibration_pool"], counts["judged"], len(arr["window_id"]))
    return written


def write_outcome(out: Path, outcome: dict) -> None:
    """outcome.json written in full and then renamed: never half a file."""
    tmp = out / "outcome.json.tmp"
    tmp.write_text(json.dumps(outcome, indent=2, ensure_ascii=False, default=str))
    tmp.replace(out / "outcome.json")


def guard_output(out: Path) -> Path:
    """Prevents two executions from writing into the same folder.

    Measured without it: two executions with the same --out write together on cells.csv and one row comes out half, "...,14.05,20P0,maP0,mahalanobis". The CSV can no longer be read and the damage shows only later, when the evaluating program opens it.

    The guard is a file with the PID. If it exists and that process is alive, execution stops; if it exists and the process is gone (a killed execution) it is taken over, because blocking forever after a Ctrl-C would be worse than the problem.
    """
    lock = out / "in_progress.pid"
    if lock.is_file():
        try:
            old = int(lock.read_text().split()[0])
        except (ValueError, IndexError):
            old = -1
        alive = False
        if old > 0:
            try:
                os.kill(old, 0)
                alive = True
            except (ProcessLookupError, PermissionError):
                alive = False
        if alive:
            raise SystemExit(
                f"{out} is already in use by process {old}. Two executions "
                "on the same folder overwrite each other's rows halfway and the "
                "CSV becomes unreadable. Use a different --out, or wait.")
        log.warning("guard of a dead execution (pid %d), taking it over",
                    old)
    lock.write_text(f"{os.getpid()} {datetime.now().isoformat(timespec='seconds')}\n")
    return lock


def _check_arguments(args) -> None:
    """screening: the combinations of --run, --training-folds and --without-calibration that make the cell judge or calibrate the wrong thing."""
    if args.run is not None and not args.run:
        raise SystemExit("--run present but empty: it could be read as "
                         "the WHOLE folder, sealed runs included. The runs to "
                         "judge must be written out")
    if args.training_folds is not None and not args.training_folds:
        raise SystemExit("--training-folds present but empty: without training "
                         "boots the threshold has no pool")
    if args.training_folds is not None and args.run is None:
        raise SystemExit("--training-folds without --run: the whole protocol "
                         "folder would be judged, sealed and reserved runs "
                         "included. The screening judges only the runs passed")
    if args.run is not None and args.training_folds is None \
            and not args.without_calibration:
        raise SystemExit("--run without --training-folds: the screening "
                         "threshold is calibrated on the training boots "
                         "and without them there is none. For a trial without a "
                         "threshold there is --without-calibration")
    if args.without_calibration and args.training_folds is not None:
        raise SystemExit("--without-calibration and --training-folds together: either "
                         "calibrate or not")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, type=Path)
    ap.add_argument("--protocols", nargs="+", default=["P0"])
    ap.add_argument("--models", nargs="+", default=["mahalanobis", "pca"])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--min-peers", type=int, default=MIN_PEERS_DEFAULT,
                    dest="min_peers",
                    help="minimum peer nodes in a window for the comparison "
                         "to make sense")
    ap.add_argument("--max-rows-fit", type=int, default=MAX_ROWS_FIT_DEFAULT,
                    dest="max_rows_fit")
    ap.add_argument("--representation", choices=("auto", "real", "stub"),
                    default="auto")
    ap.add_argument("--role", default="cascade",
                    help="role definition for the peer channel, used by the "
                         "representation module: type_signature, packages_signature, "
                         "class_pub_sub, coarse_class, cascata")
    ap.add_argument("--run", nargs="*", default=None,
                    help="the only runs to judge (screening: "
                         "present but empty, or with a name absent from the "
                         "protocol folder, stops the cell)")
    ap.add_argument("--run-limit", type=int, default=0, dest="run_limit",
                    help="stop after N runs per protocol, 0 = all")
    # The three new arguments, explained in the docstring.
    ap.add_argument("--training-folds", nargs="*", default=None,
                    dest="training_folds", metavar="BOOT",
                    help="the training boots of the split: threshold and "
                         "reference check")
    ap.add_argument("--hyper", nargs="*", default=None, metavar="KEY=VALUE",
                    help=f"model levers, one per model: "
                         f"{ {m: list(l) for m, l in MODEL_LEVERS.items()} }")
    ap.add_argument("--without-calibration", action="store_true", dest="without_calibration",
                    help="with --run: judges only those runs without a threshold. "
                         "Never in the screening")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    unknown = [m for m in args.models if m not in MODELS_KNOWN]
    if unknown:
        raise SystemExit(f"unknown models: {unknown}. Known: {list(MODELS_KNOWN)}")

    # The arguments are checked before touching the output folder. Every wrong combination stops the cell, because each of them, accepted, makes it judge or calibrate the wrong thing. The reason goes into the log too: the worker calls main() in the same process and keeps only the exit code of the SystemExit.
    try:
        _check_arguments(args)
        # The placeholder of the meter arrives among the hyperparameters, `--hyper __meter="v2"` (scheduler, classic-lane branch), and is removed here, before read_hyper refuses it as an unknown lever. Without the placeholder args stays as it is, without even the `meter` attribute.
        meter, pairs = None, []
        for c in args.hyper or ():
            k, _, v = c.partition("=")
            if k.strip() == "__meter":
                try:
                    meter = json.loads(v)
                except json.JSONDecodeError:
                    meter = v
            else:
                pairs.append(c)
        if meter is not None:
            if str(meter) not in METER_ALLOWED:
                raise SystemExit(f"--hyper __metro={meter!r}: only "
                                 f"{list(METER_ALLOWED)} can be written")
            if args.training_folds is None:
                raise SystemExit("__metro without --training-folds: the meter "
                                 "pool is the runs of the training boots, and "
                                 "without them there is none")
            args.hyper = pairs
            args.meter = str(meter)
        args.hyper = read_hyper(args.hyper, args.models)
    except SystemExit as e:
        log.error("ARGUMENTS REFUSED: %s", e.code)
        raise
    screening = args.training_folds is not None
    mode = ("screening" if screening else
            "trial" if args.run is not None else "historical")
    args.n_jobs, jobs_source = cell_jobs()
    training = set(args.training_folds or ())

    dataset: Path = args.dataset
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    lock = guard_output(out)
    # The outputs of a previous attempt on the same folder are removed now: a refused cell must not leave the worker the outcome.json of the previous one, which would say "ok" on a cell that never ran.
    for old in ("outcome.json", "outcome.json.tmp", "cells.csv",
                "node_scores.csv", "summary.json", "errors.json"):
        (out / old).unlink(missing_ok=True)
    # The meter files too, for the same reason
    for old in out.glob("meter_scores*.npz"):
        old.unlink(missing_ok=True)

    t_start = time.time()
    trace: dict = {"judged_runs": [], "adaptation_sessions": set(),
                   "calibration_sessions": set(), "judged_sessions": set()}
    outcome: dict = {
        "executor_version": EXECUTOR_VERSION,
        "written": datetime.now().isoformat(timespec="seconds"),
        "state": "in_progress", "reason": "", "mode": mode,
        "dataset": str(dataset), "dataset_name": dataset.name,
        "protocols": list(args.protocols), "models": list(args.models),
        "seeds": list(args.seeds),
        "arguments": {k: (str(v) if isinstance(v, Path) else v)
                      for k, v in vars(args).items()},
        "n_jobs": args.n_jobs, "n_source_jobs": jobs_source,
    }

    def trace_ready(source=None, ctx=None) -> dict:
        t = {"judged_runs": list(trace["judged_runs"]),
             "adaptation_sessions": sorted(x for x in trace["adaptation_sessions"] if x),
             "calibration_sessions": sorted(x for x in trace["calibration_sessions"] if x),
             "judged_sessions": sorted(x for x in trace["judged_sessions"] if x)}
        read_set = getattr(source, "read_sessions", None)
        t["read_sessions"] = read_set() if callable(read_set) else None
        # The time -> boot map of the pools reads the window_start of ALL the sessions of the dataset: it does not go through load_session, so it is stated separately here. In the screening it is never built.
        t["map_time_boot_on_all_sessions"] = bool(
            ctx is not None and ctx.get("fold_time") is not None)
        return t

    def refuse(reason: str, **extra_fields) -> None:
        # `source` and `ctx` are main's at the time of the call: before they exist they are None and the trace says so. The keyword names of extra_fields become keys of outcome.json.
        outcome.update(state="refused", reason=reason,
                       trace=trace_ready(source, ctx), **extra_fields)
        write_outcome(out, outcome)
        log.error("CELL REFUSED: %s", reason)
        raise SystemExit(f"CELL REFUSED: {reason}")

    f_node = f_cell = None
    source = ctx = module = None
    try:
        manifest = json.loads((dataset / "manifest.json").read_text())
        run_fold = load_folds(dataset)
        module, source = load_source(args.representation, dataset,
                                     manifest, args)
        forbidden_columns = tuple(getattr(module, "FORBIDDEN_COLUMNS", ()) or ())

        thresholds_mod = None
        forbidden: set[int] = set()
        if screening:
            if not isinstance(source, RunSource) or \
                    _old_module_name(module) == "_stub_representation":
                refuse(f"the screening wants the real representation, "
                       f"{_old_module_name(module)} arrived: --representation vera")
            if not forbidden_columns:
                refuse("the representation does not declare FORBIDDEN_COLUMNS: it is "
                       "a version without the screening columns rule, with io_write_kbs "
                       "and the d30_* inside")
            thresholds_mod = load_thresholds()
            # The sealed and reserved runs by block number, from the protocol module that the fold-thresholds module already imports. It is a second net under the boot rule: if one day the split passed were wrong, a session of those blocks would not be opened anyway. The protocol module is imported here directly instead of being read as the `core` attribute of the fold-thresholds module, an alias of that module that its own translation may rename.
            core = importlib.import_module("ros2_anomaly.orchestration.protocol")
            forbidden = {int(x) for x in (
                tuple(getattr(core, "SEALED_BLOCKS", ()) or ())
                + tuple(getattr(core, "RESERVED_BLOCKS", ()) or ()))}
            outcome["checked_forbidden_blocks"] = sorted(forbidden)
            present = set(run_fold.values())
            outcome["boots"] = {
                "training": sorted(training),
                "training_without_run_in_folds": sorted(training - present)}

        ctx = {"source": source, "run_fold": run_fold,
               "fold_time": None, "window_fold": {}}
        sessions = {d.name for d in (dataset / "sessions").iterdir() if d.is_dir()}

        # ---- BEFORE READING ANY DATA: which runs, with which sessions ----
        protocol_plans: list[tuple] = []
        # The meter: the pool per protocol and the rows to write
        meter_calibration_pools: dict[str, tuple] = {}
        meter_entries: dict[tuple, list] = {}
        meter_info: dict[str, dict] = {}

        def meter_nan(protocol_, model_, seed_, name_, plan_, reason_):
            """A judged run the model could not score goes into the file with NaN and the reason, it does not disappear."""
            sess = [("judged", plan_.test_session if plan_ else None)]
            if plan_ is not None and plan_.preonset_in_sample and plan_.scored:
                sess.append(("judged_baseline", plan_.scored))
            where = meter_info.setdefault(protocol_, {}).setdefault(
                "without_score", {})
            for role_, s_ in sess:
                try:
                    meter_entries.setdefault((protocol_, model_, seed_), []).append(
                        (name_, role_, *meter_windows(ctx, s_)))
                    where[f"{name_}/{role_}/{model_}/{seed_}"] = reason_[:300]
                except Exception as exc_f:  # noqa: BLE001
                    where[f"{name_}/{role_}/{model_}/{seed_}"] = (
                        f"{reason_[:200]}; windows unreadable: {exc_f}")
        for protocol in args.protocols:
            folder = dataset / protocol
            if not folder.is_dir():
                if args.run is not None:
                    refuse(f"protocol {protocol} missing in {dataset}: the "
                           "runs asked with --run are not there")
                log.warning("protocol %s missing in %s, skipping", protocol, dataset)
                continue
            run_dirs = sorted(d for d in folder.iterdir() if d.is_dir())
            if args.run is not None:
                present_names = {d.name for d in run_dirs}
                missing = sorted(set(args.run) - present_names)
                if missing:
                    refuse(f"{len(missing)} runs of --run do not exist in "
                           f"{folder}: {missing}")
                wanted = set(args.run)
                run_dirs = [d for d in run_dirs if d.name in wanted]
            if args.run_limit:
                run_dirs = run_dirs[: args.run_limit]

            plans_judged: dict[str, RunPlan] = {}
            plans_calib: list[RunPlan] = []
            discarded_t: dict[str, str] = {}
            if screening:
                judged_boots = {run_fold.get(d.name, "") for d in run_dirs}
                problems: list[str] = []
                for d in run_dirs:
                    f = run_fold.get(d.name)
                    if f in training:
                        problems.append(f"{d.name}: its boot {f} is among "
                                        "the training ones, that is in the pool "
                                        "of the threshold")
                    plan, found_problems = plan_run(
                        dataset, protocol, d.name, run_fold, manifest,
                        training=training, judged_boots=judged_boots,
                        sessions=sessions, forbidden=forbidden, judged=True)
                    problems.extend(found_problems)
                    if plan is not None:
                        plans_judged[d.name] = plan
                if problems:
                    refuse(f"{len(problems)} problems on the judged runs of "
                           f"{protocol}, no data read: "
                           + " | ".join(problems), problems=problems)
                # the calibration runs: all those of the folder that come from a training boot. The name is enough to discard the others, so the meta.json of a sealed run is not opened.
                for d in sorted(x for x in folder.iterdir() if x.is_dir()):
                    if run_fold.get(d.name) not in training:
                        continue
                    plan, found_problems = plan_run(
                        dataset, protocol, d.name, run_fold, manifest,
                        training=training, judged_boots=judged_boots,
                        sessions=sessions, forbidden=forbidden, judged=False)
                    if found_problems or plan is None:
                        discarded_t[d.name] = " | ".join(found_problems) or "without a plan"
                    else:
                        plans_calib.append(plan)
                if not plans_calib:
                    refuse(f"no usable calibration run on {protocol}: "
                           f"{len(discarded_t)} discarded", discarded_runs=discarded_t)
                # One alarm per hour becomes an alpha per window through the window duration: if judged and calibration runs do not have the same one, the calibrated threshold does not hold for the judged runs.
                durations = sorted({x.window_s for x in list(plans_judged.values()) + plans_calib})
                if len(durations) != 1:
                    refuse(f"windows of different duration on {protocol}: {durations}")
                # The meter pool: every run of the training boots, not fake, whose reference passes the same checks as a judged one (plan_run with judged=True: with its own boot already among the training ones the admitted boots are the same, and the block baseline is not needed, so a run without a baseline stays in the pool).
                if getattr(args, "meter", None):
                    calibration_pool_m: list[str] = []
                    discarded_m: dict[str, str] = {}
                    baselines_m: dict[str, str] = {}
                    test_m: dict[str, str] = {}
                    run_man = manifest.get("runs") or {}
                    for d in sorted(x for x in folder.iterdir() if x.is_dir()):
                        if run_fold.get(d.name) not in training:
                            continue
                        if (run_man.get(d.name) or {}).get("sham"):
                            discarded_m[d.name] = "sham in the manifest"
                            continue
                        plan_m, problems_m = plan_run(
                            dataset, protocol, d.name, run_fold, manifest,
                            training=training, judged_boots=judged_boots,
                            sessions=sessions, forbidden=forbidden, judged=True)
                        if plan_m is None or problems_m:
                            discarded_m[d.name] = " | ".join(problems_m) or "without a plan"
                            continue
                        calibration_pool_m.append(d.name)
                        test_m[d.name] = plan_m.test_session
                        if plan_m.preonset_in_sample:
                            # On P0 also the block baseline, with the calibration rules (training boots, block not forbidden, never the reference itself)
                            plan_b, _ = plan_run(
                                dataset, protocol, d.name, run_fold, manifest,
                                training=training, judged_boots=judged_boots,
                                sessions=sessions, forbidden=forbidden,
                                judged=False)
                            if plan_b is not None and plan_b.scored:
                                baselines_m[d.name] = plan_b.scored
                    if not calibration_pool_m:
                        refuse(f"meter: pool empty on {protocol}",
                               discarded_runs=discarded_m)
                    meter_calibration_pools[protocol] = (calibration_pool_m, discarded_m, baselines_m, test_m)
            protocol_plans.append((protocol, run_dirs, plans_judged, plans_calib, discarded_t))

        f_node = (out / "node_scores.csv").open("w", newline="")
        w_node = csv.DictWriter(f_node, fieldnames=NODE_FIELDS)
        w_node.writeheader()
        f_cell = (out / "cells.csv").open("w", newline="")
        w_cell = csv.DictWriter(f_cell, fieldnames=CELL_FIELDS)
        w_cell.writeheader()

        errors: dict[str, dict] = {}
        n_cells = n_ok = n_ko = 0
        calibrations: dict[str, dict] = {}
        missing_thresholds: list[str] = []
        columns: dict | None = None
        n_features_seen: set[int] = set()
        effective_judgment: dict[str, dict[str, int]] = {}
        negatives: dict[str, dict] = {}
        runs_prepared = runs_failed = 0
        judgment_seconds = 0.0

        for protocol, run_dirs, plans_judged, plans_calib, discarded_t in protocol_plans:
            log.info("== %s: %d runs, %d models, %d seeds, mode %s", protocol,
                     len(run_dirs), len(args.models), len(args.seeds), mode)
            if screening:
                log.info("   calibration on %d training runs (%d discarded)",
                         len(plans_calib), len(discarded_t))
                calib = calibrate_protocol(protocol, plans_calib, run_fold, ctx, args,
                                           thresholds_mod, trace)
                calib["runs_discarded_before_reading"] = discarded_t
                calibrations[protocol] = calib
                if getattr(args, "meter", None):
                    # The meter pool, after the calibration
                    calibration_pool_m, discarded_m, baselines_m, test_m = meter_calibration_pools[protocol]
                    log.info("   meter pool on %d training runs (%d "
                             "discarded, %d with the baseline)", len(calibration_pool_m),
                             len(discarded_m), len(baselines_m))
                    pm = meter_calibration_pool(protocol, calibration_pool_m, run_fold, ctx, args,
                                    training, trace, baselines_m, test_m)
                    for (mod_, seed_), lst in pm["per_key"].items():
                        meter_entries.setdefault((protocol, mod_, seed_), []).extend(lst)
                    meter_info.setdefault(protocol, {}).update(
                        calibration_pool_runs=calibration_pool_m, discarded_calibration_pool_runs=discarded_m,
                        calibration_pool_baselines=baselines_m, calibration_pool_seconds=pm["seconds"])
                    meter_info[protocol].setdefault("without_score", {}).update(
                        pm["without_score"])
                for key, entry in calib["per_model"].items():
                    if entry.get("threshold") is None:
                        missing_thresholds.append(f"{protocol}/{key}: {entry.get('reason')}")

            t_judge = time.time()
            for i, run_dir in enumerate(run_dirs, 1):
                name = run_dir.name
                if name not in trace["judged_runs"]:
                    trace["judged_runs"].append(name)
                plan = plans_judged.get(name)
                if plan is not None:
                    trace["adaptation_sessions"].add(plan.reference)
                    trace["judged_sessions"].add(plan.test_session)
                    trace["judged_sessions"].add(plan.scored)
                    negatives[f"{protocol}/{name}"] = {
                        "session": plan.scored or "", "reason": plan.reason}
                else:
                    # historical and trial modes: the trace from the meta, as the source reads it. An unreadable meta will be reported by the preparation.
                    try:
                        m_ = read_meta(run_dir, dataset, manifest)
                        trace["adaptation_sessions"].add(
                            Path(str(m_.get("baseline_session", ""))).name)
                        trace["judged_sessions"].add(
                            Path(str(m_.get("test_session", ""))).name)
                    except Exception:  # noqa: BLE001
                        pass
                try:
                    if plan is not None and plan.scored:
                        p = prepare_run(protocol, name, run_fold, ctx, args,
                                        other={"negatives": plan.scored})
                    else:
                        p = prepare_run(protocol, name, run_fold, ctx, args)
                    if screening:
                        dirty = [c for c in p.names_feature
                                 if set(re.split(r"__|\|", c)) & set(forbidden_columns)]
                        if dirty:
                            raise ValueError(
                                f"{len(dirty)} features from columns forbidden by the "
                                f"CONTRACT reach the model: {dirty[:5]}")
                    runs_prepared += 1
                    n_features_seen.add(len(p.names_feature))
                    if columns is None:
                        columns = {"census": p.note.get("columns"),
                                   "n_feature": len(p.names_feature),
                                   "feature": list(p.names_feature),
                                   "forbidden_from_contract": list(forbidden_columns),
                                   "from_run": name}
                except Exception as exc:  # noqa: BLE001
                    runs_failed += 1
                    # A run that cannot be prepared drops all its cells, but they are recorded one by one: so the cell count stays the expected one and the gap shows.
                    for model in args.models:
                        for seed in args.seeds:
                            n_cells += 1
                            n_ko += 1
                            key = f"{protocol}/{name}/{model}/{seed}"
                            errors[key] = {
                                "error": f"{type(exc).__name__}: {exc}",
                                "where": "preparation",
                                "traceback": traceback.format_exc()}
                            w_cell.writerow({
                                **{c: "" for c in CELL_FIELDS},
                                "protocol": protocol, "model": model,
                                "seed": seed, "run": name,
                                "fold": run_fold.get(name, "FOLD_UNKNOWN"),
                                "outcome": "failed",
                                "error": f"{type(exc).__name__}: {exc}"})
                            if getattr(args, "meter", None):
                                meter_nan(protocol, model, seed, name, plan,
                                          f"preparazione: {type(exc).__name__}: {exc}")
                    log.warning("[%3d/%3d] %-46s PREPARATION FAILED  %s: %s",
                                i, len(run_dirs), name, type(exc).__name__, exc)
                    f_cell.flush()
                    continue

                for model in args.models:
                    for seed in args.seeds:
                        n_cells += 1
                        key = f"{protocol}/{name}/{model}/{seed}"
                        try:
                            rows, cell, scores = run_cell_full(
                                p, protocol, model, seed, args)
                            if screening:
                                entry = calibrations[protocol]["per_model"].get(
                                    f"{model}/{seed}")
                                cell.update(screening_fields(
                                    p, scores, entry, plan, args))
                                if getattr(args, "meter", None):
                                    # The scalar for the event-metrics module, in a step of its own: if it breaks, the row of the cell stays and the run goes into the file with NaN
                                    try:
                                        rows_m = [(name, "judged",
                                                   *meter_scalar(p, scores["test"], args))]
                                        if plan.preonset_in_sample and \
                                                "negatives" in scores:
                                            # On P0 the block baseline, that is the negatives of the cell, same model
                                            rows_m.append((name, "judged_baseline",
                                                           *meter_scalar_other(
                                                               p, "negatives",
                                                               scores["negatives"], args)))
                                        meter_entries.setdefault(
                                            (protocol, model, seed), []).extend(rows_m)
                                    except Exception as exc_m:  # noqa: BLE001
                                        meter_nan(protocol, model, seed, name, plan,
                                                  f"scalare: {type(exc_m).__name__}: {exc_m}")
                            for r in rows:
                                w_node.writerow(r)
                            w_cell.writerow(cell)
                            n_ok += 1
                            tally = effective_judgment.setdefault(f"{model}/{seed}", {})
                            for kk, vv in json.loads(cell["effective_hyper"]).items():
                                if kk != "n_jobs":
                                    tally[f"{kk}={vv}"] = tally.get(f"{kk}={vv}", 0) + 1
                            log.info("[%3d/%3d] %-46s %-12s s%-2d  %4.1fs  "
                                     "nodes %3d (%d abstained)  target rank %s",
                                     i, len(run_dirs), name[:46], model,
                                     seed, cell["model_seconds"],
                                     cell["n_test_nodes"], cell["n_abstained_nodes"],
                                     cell["target_rank"] or "-")
                        except Exception as exc:  # noqa: BLE001
                            n_ko += 1
                            errors[key] = {
                                "error": f"{type(exc).__name__}: {exc}",
                                "where": "cell",
                                "traceback": traceback.format_exc()}
                            w_cell.writerow({
                                **{c: "" for c in CELL_FIELDS},
                                "protocol": protocol, "model": model,
                                "seed": seed, "run": name, "fold": p.fold,
                                "outcome": "failed",
                                "error": f"{type(exc).__name__}: {exc}"})
                            log.warning("[%3d/%3d] %-46s %-12s s%-2d  FAILED  "
                                        "%s: %s", i, len(run_dirs),
                                        name[:46], model, seed,
                                        type(exc).__name__, exc)
                            if getattr(args, "meter", None):
                                meter_nan(protocol, model, seed, name, plan,
                                          f"cell: {type(exc).__name__}: {exc}")
                f_node.flush()
                f_cell.flush()
            judgment_seconds += time.time() - t_judge
        if getattr(args, "meter", None):
            # The meter files, one per (protocol, model, seed)
            written = write_meter(
                out, dataset, args, meter_entries,
                {d.name for _, rd, _, _, _ in protocol_plans for d in rd},
                run_fold, training, manifest,
                {"per_protocol": {k: {"n_calibration_pool": len(v.get("calibration_pool_runs", ())),
                                        "without_score": v.get("without_score", {})}
                                    for k, v in meter_info.items()}})
            outcome["meter"] = {"version": args.meter, "file": written,
                                "per_protocol": meter_info}
    except BaseException as exc:
        # A failure nobody foresaw still leaves an outcome.json that says so: without it, the worker would find only the absence of the file. A refusal has already written it, and it is not rewritten.
        if outcome.get("state") == "in_progress":
            log.error("CELL FAILED: %s: %s", type(exc).__name__, exc)
            outcome.update(state="failed", reason=f"{type(exc).__name__}: {exc}",
                           trace=trace_ready(source, ctx))
            try:
                write_outcome(out, outcome)
            except Exception:  # noqa: BLE001
                pass
        raise
    finally:
        for f in (f_node, f_cell):
            if f is not None:
                f.close()
        lock.unlink(missing_ok=True)

    summary = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "executor_version": EXECUTOR_VERSION,
        "mode": mode,
        "dataset": str(dataset),
        "representation": {
            "modulo": _old_module_name(module),
            "version": getattr(module, "VERSION", "unknown"),
            "channels": list(getattr(module, "CHANNELS", ())),
            "is_sham": _old_module_name(module) == "_stub_representation",
        },
        "arguments": {k: (str(v) if isinstance(v, Path) else v)
                      for k, v in vars(args).items()},
        "constants": {
            "MIN_PEERS_DEFAULT": MIN_PEERS_DEFAULT,
            "FRACTION_MIN_OBSERVED": FRACTION_MIN_OBSERVED,
            "MAX_ROWS_FIT_DEFAULT": MAX_ROWS_FIT_DEFAULT,
            "WINDOWS_OF_PEAK": WINDOWS_OF_PEAK,
            "QUANTILE_SCORE": QUANTILE_SCORE,
            "FRACTION_TAIL_REFERENCE": FRACTION_TAIL_REFERENCE,
            "N_TREES_IFOREST": N_TREES_IFOREST,
            "N_NEIGHBOURS_LOF": N_NEIGHBOURS_LOF,
            "NU_OCSVM": NU_OCSVM,
            "VARIANCE_PCA": VARIANCE_PCA,
            "ALARMS_PER_HOUR_SCREENING": ALARMS_PER_HOUR_SCREENING,
        },
        "cells": {"totals": n_cells, "ok": n_ok, "failed": n_ko},
        "seconds": round(time.time() - t_start, 1),
    }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False))
    (out / "errors.json").write_text(
        json.dumps(errors, indent=2, ensure_ascii=False))

    # ---- outcome.json ----
    if n_ok == 0:
        status, reason = "failed", f"no cell succeeded out of {n_cells}"
    elif missing_thresholds:
        status, reason = "failed", ("threshold missing for "
                                     + "; ".join(missing_thresholds))
    elif n_ko:
        status, reason = "partial", f"{n_ko} cells failed out of {n_cells}, see errors.json"
    else:
        status, reason = "ok", ""
    outcome.update(
        state=status, reason=reason,
        trace=trace_ready(source, ctx),
        counters={
            "judged_runs": len(trace["judged_runs"]),
            "judged_runs_prepared": runs_prepared,
            "judged_runs_failed_in_preparation": runs_failed,
            "total_cells": n_cells, "cells_ok": n_ok, "failed_cells": n_ko,
            "run_with_negatives": sum(1 for v in negatives.values() if v["session"]),
            "run_without_negatives": sum(1 for v in negatives.values() if not v["session"]),
            "calibration": {pr: {
                "run_candidate": len(t["run_candidate"]),
                "runs_discarded_before_reading": len(t["runs_discarded_before_reading"]),
                "runs_failed_in_preparation": len(t["runs_failed_in_preparation"]),
                "windows_per_model": {k: v.get("n_windows")
                                         for k, v in t["per_model"].items()},
                "runs_used_per_model": {k: len(v.get("used_runs") or ())
                                          for k, v in t["per_model"].items()},
                "seconds": t["seconds"]} for pr, t in calibrations.items()},
            "judgement_seconds": round(judgment_seconds, 1),
            "total_seconds": summary["seconds"],
        },
        calibration=calibrations,
        negatives=negatives,
        columns=dict(columns or {}, n_distinct_feature=sorted(n_features_seen)),
        hyperparameters={
            "requested_with_hyper": args.hyper,
            "used_per_model": {m: model_hyper(args.hyper, m)
                                  for m in args.models},
            "effective_in_judgement": effective_judgment,
            "effective_in_calibration": {
                pr: {k: v.get("effective_values") for k, v in t["per_model"].items()}
                for pr, t in calibrations.items()},
            "system_alarms_per_hour": ALARMS_PER_HOUR_SCREENING if screening else None,
        },
        representation={"modulo": _old_module_name(module),
                          "version": getattr(module, "VERSION", "unknown")},
    )
    write_outcome(out, outcome)

    log.info("")
    log.info("cells %d: %d ok, %d failed, %.1f s, outcome %s", n_cells, n_ok,
             n_ko, summary["seconds"], status)
    log.info("outputs in %s", out)
    return 0 if (n_ok and not missing_thresholds) else 1


if __name__ == "__main__":
    raise SystemExit(main())
