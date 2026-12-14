#!/usr/bin/env python3
"""The decisive test of name-freeness: rename everything and see whether anything changes.

WHY THIS FILE EXISTS.

ros2_anomaly/detectors/name_free/representation.py and ros2_anomaly/detectors/name_free/run_name_free.py make a single promise: the result does not depend on the NAME of the nodes. The promise matters because today the correlation models are bound to the name: ros2_anomaly/detectors/broken_correlation/data.py:196 builds series_key = node_name + "::" + metric and after the pivot the columns of the matrix ARE the node names. Between the TIAGo 238 and the TIAGo Pro only 52% of the node names exist on both machines, while the message types are shared at 89-90%. A new Pro is coming soon: on that machine half of the columns would be empty.

A promise written in a comment is not a proof. Here the promise is put to the test in the most brutal way possible: a real run is taken, the names of ALL nodes are changed, the WHOLE lane is run again (the same one as run_name_free, not a copy) and the scores are compared row by row.

WHAT IT REALLY RUNS. Not a reimplementation: this file imports run_name_free and calls its functions (RunSource, prepare_run, train_and_score, run_cell). The only thing that changes is that representation.load_run is replaced, INSIDE THIS PROCESS and only for the duration of the test, with a function that returns the already renamed run. No file on disk is touched. So what is measured is the real lane, including the Scaler, the subsampling and the models.

THE FIVE TESTS.

  1. NAME PERMUTATION. The names stay the same as a SET but change node: /move_group becomes /gzserver and vice versa. It is the nastiest of the two renamings, because any line of code that recognises a precise name keeps finding it, only attached to the wrong node, and any statistic computed on the set of names stays identical. If the lane looks at names, it shows here and it cannot be blamed on a strange string.

  2. INVENTED NAMES. Every node becomes /nodo_0001, /nodo_0002 and so on. No slash, no namespace, no words of the domain: it is the never-seen machine.

  3. INVENTED NAMES WITHOUT THE SLASH. The same as above but written nodo_0001, without the leading slash. The CSV of this campaign always has it (measured: 158 names out of 158 in the run of block 140), but a different collector might not add it, and a name-free lane must not depend on a writing convention.

  4. ORDER PERMUTATION. The names stay and the ROWS of the CSV, reference and test, are shuffled. A CSV is a set of rows: the order in which they are written is not data.

  5. NEVER-SEEN NODE. A node is removed from the reference and left in the test. It must be scored anyway, or the abstention must be declared: no exceptions and no silent NaNs.

HOW THE COMPARISON IS MADE. The rows of the matrix are sorted by (window, node name), so renaming reshuffles them by construction: it is not a difference, it is the same row in another place. Before comparing, every row is realigned on the key (window, ORIGINAL node name). After the realignment a name-free lane must give the same numbers.

THE VERDICT, in three steps and not two. Two sequences of floating-point sums on the same set of rows in a different order do not give the same bits: it is a property of arithmetic, not a defect of the lane. So:

    identica            same bits, difference exactly 0
    invariante          difference below the declared tolerance AND no decision changed (ranks, top1, abstentions)
    NON invariante      everything else, and it says where

Usage:

    python -m ros2_anomaly.detectors.name_free.invariance_check \\
        --dataset <campaign datasets>/C2_robot \\
        --run 2026-09-23_blocco140__02_congelamento_nodo_vero \\
        --protocols P0 --models nsigma mahalanobis pca iforest lof ocsvm \\
        --out <output folder>/invariance_trial
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import json
import logging
import random
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd

from ros2_anomaly.config import CAMPAIGN_DATASETS_DIR
from ros2_anomaly.detectors.name_free import run_name_free as E          # noqa: E402
from ros2_anomaly.detectors.name_free import representation as R          # noqa: E402

log = logging.getLogger("invariance_check")

TEST_VERSION = "invariance check 1.0"

# ──────────────────────────────────────────────────────────────────────────
# CONSTANTS. Each with its reason.
# ──────────────────────────────────────────────────────────────────────────

#: RELATIVE tolerance below which a difference is called numerical error and not loss of identity.
#: REASON: a 64-bit float has a relative resolution of 2.2e-16. Summing the rows of a session (about 25,000 in this campaign) in a different order accumulates in the worst case n times that resolution, that is 5.5e-12. 1e-9 is taken, which leaves more than two orders of magnitude of margin above the worst case and stays very far from any difference that could change a ranking. It is not a number to take on trust: the test MEASURES the minimum gap between two consecutive nodes in the ranking and prints it next to the tolerance, so it shows by how many orders of magnitude the tolerance is below it.
RELATIVE_TOLERANCE = 1e-9

#: ABSOLUTE tolerance, for the numbers close to zero where the relative one means nothing. REASON: it is four orders of magnitude below the RATIO_EPS (1e-6) of the representation module, that is below the smallest quantity that file adds on purpose.
ABSOLUTE_TOLERANCE = 1e-12

#: The seed of all the renamings and all the shuffles of this test.
#: REASON: it is the date. It only serves to make the test repeatable, and the test runs with several seeds precisely so as not to depend on one.
TEST_SEED = 20261017

#: How many different renaming seeds are tried for each mode.
#: REASON: a single permutation can be lucky. Three independent permutations cost three times the lane (about 50 s per protocol on this machine) and remove the doubt of coincidence.
RENAMING_SEEDS = 3

#: How many columns of the matrix are listed when a difference shows up. REASON: the matrix has 701 columns in the P0 lane; listing them all would make the report unreadable, and the first twenty by difference are enough to say WHICH channel loses identity.
COLUMNS_TO_LIST = 20

#: Models tried if no others are asked for. REASON: they are all six real ones of run_name_free (leaving out null and random, which do not even look at the data). All are needed because invariance is not a property of the representation alone: a model that subsamples the training rows can lose identity by itself, even if the matrix is identical bit for bit.
DEFAULT_MODELS = ("nsigma", "mahalanobis", "pca", "iforest", "lof", "ocsvm")

#: The renaming modes tried, in the order they are run. The values are written in the report and accepted by --modes, so they stay as they are.
MODES = ("permutation", "invented", "shuffled_invented",
         "invented_without_bar", "order")


# ──────────────────────────────────────────────────────────────────────────
# RENAMINGS AND SHUFFLES. None touches the disk: the work is done on in-memory copies of the representation module's Run dataclass.
# ──────────────────────────────────────────────────────────────────────────

def _graph_nodes(graph: dict) -> set[str]:
    """All the node names that appear in graph.json."""
    out: set[str] = set()
    for t in graph.get("topics") or []:
        for role in ("publisher", "subscriber"):
            for entry in t.get(role) or []:
                if entry.get("node"):
                    out.add(str(entry["node"]))
    return out


def _all_names(run) -> list[str]:
    """The node names of reference, test and graph, in a stable order."""
    names = set(run.df_test["node_name"].astype(str))
    names |= set(run.df_ref["node_name"].astype(str))
    names |= _graph_nodes(run.graph)
    return sorted(names)


def build_translation(run, mode: str, seed: int) -> dict[str, str]:
    """The map old name -> new name, for one of the renaming modes.

    PERMUTAZIONE. The new names are the same old ones, shuffled. A permutation without fixed points (a derangement) is sought, because a node that keeps its name is a node on which the test proves nothing; it is retried a finite number of times and, if a fixed point remains, it is declared in the report instead of looping forever.

    invented. /nodo_0001, /nodo_0002 and so on, in the alphabetical order of the real names. There is nothing of the domain inside: no namespace, no word a rule could recognise.

    INVENTATI MESCOLATI. The same numbers, assigned at random: so the alphabetical ORDER changes too, which the previous mode left intact.

    invented_without_bar. The same, written without the leading slash. It serves to separate the dependence on the NAME from the dependence on the CONVENTION with which the name is written: they are two different defects and are fixed in two different places.

    ORDINE. No translation, the map is the identity: the changed world is built by shuffle_rows, which touches the rows and not the names.
    """
    names = _all_names(run)
    if mode == "permutation":
        rng = random.Random(seed)
        new_names = list(names)
        for _ in range(100):
            rng.shuffle(new_names)
            if all(a != b for a, b in zip(names, new_names)) or len(names) < 2:
                break
        return dict(zip(names, new_names))
    if mode == "invented":
        # the numbers follow the alphabetical order of the real names, so the alphabetical order does NOT change: it is on purpose. Compared with the shuffled_invented mode it separates two different questions. If here the result is identical and there it is not, the lane does not read the STRING, it reads the ORDER the string imposes, and the defect is where things are sorted, not where they are read.
        return {n: f"/node_{i:04d}" for i, n in enumerate(names, 1)}
    if mode == "shuffled_invented":
        rng = random.Random(seed)
        numbers = list(range(1, len(names) + 1))
        rng.shuffle(numbers)
        return {n: f"/node_{i:04d}" for n, i in zip(names, numbers)}
    if mode == "invented_without_bar":
        return {n: f"node_{i:04d}" for i, n in enumerate(names, 1)}
    if mode == "order":
        return {n: n for n in names}
    raise ValueError(f"unknown renaming mode: {mode}")


def apply_translation(run, translate: dict[str, str]):
    """A copy of the run with the names translated in the CSV, in the graph and in the target.

    The three things are translated together, because they are the same identity seen through three files: if only the CSV were translated, the roles of channel 2 would disappear and the test would measure the breaking of the graph, not the dependence on names.

    attribution_source, psutil_owner and generation are NOT touched. They are out of the matrix by declaration (NON_QUANTITY_COLUMNS in the representation module), and leaving them with the old name is on purpose: if someone read them on the sly, the difference would show up right here instead of being covered by a kind translation.
    """
    graph2 = json.loads(json.dumps(run.graph))
    for t in graph2.get("topics") or []:
        for role in ("publisher", "subscriber"):
            for entry in t.get(role) or []:
                if entry.get("node"):
                    entry["node"] = translate.get(str(entry["node"]), str(entry["node"]))
    df_test = run.df_test.copy()
    df_test["node_name"] = df_test["node_name"].astype(str).map(
        lambda n: translate.get(n, n))
    df_ref = run.df_ref.copy()
    df_ref["node_name"] = df_ref["node_name"].astype(str).map(
        lambda n: translate.get(n, n))
    culprit = translate.get(run.culprit) if run.culprit else run.culprit
    return dataclasses.replace(run, df_ref=df_ref, df_test=df_test, graph=graph2,
                               culprit=culprit)


def shuffle_rows(run, seed: int):
    """A copy of the run with the ROWS of the two CSVs shuffled.

    Shuffling the rows changes no data: an aggregated CSV is a set of (window, node) pairs, and the order in which they appear in the file is an accident of the collector. If the result changes, the lane is reading something that is not in the data.
    """
    rng = np.random.default_rng(seed)
    df_ref = run.df_ref.iloc[rng.permutation(len(run.df_ref))].reset_index(drop=True)
    df_test = run.df_test.iloc[rng.permutation(len(run.df_test))].reset_index(drop=True)
    return dataclasses.replace(run, df_ref=df_ref, df_test=df_test)


def drop_from_reference(run, node: str):
    """A copy of the run without that node in the REFERENCE, but with the node in the test.

    It is the never-seen node: it exists on the new machine and did not exist on the one the reference was built with. The lane must score it anyway, relying on its role peers or on the global reference, or abstain and say so. What it must not do is crash or return an empty score without a reason.
    """
    df_ref = run.df_ref[run.df_ref["node_name"].astype(str) != node]
    return dataclasses.replace(run, df_ref=df_ref.reset_index(drop=True))


@contextlib.contextmanager
def fake_run(run):
    """Makes representation.load_run return the given run, and then restores everything.

    It is needed because the real lane reads from disk and the renamed run is not on disk. The MODULE attribute is replaced in memory, the work is done, and the original is put back even if something blows up. No file changes.
    """
    original = R.load_run

    def fake(dataset, protocol, run_name):   # noqa: ARG001
        # a copy at every call: the lane calls dataclasses.replace on the run and must not be able to dirty the object the test keeps aside.
        return dataclasses.replace(run)

    R.load_run = fake
    try:
        yield
    finally:
        R.load_run = original


# ──────────────────────────────────────────────────────────────────────────
# THE LANE. The functions of run_name_free are called, not rewritten.
# ──────────────────────────────────────────────────────────────────────────

class PassResult:
    """Everything one pass of the lane produces, ready to be compared.

    `key` holds for each row the pair (window, ORIGINAL node name): it is the identity of the row, the one the renaming must not change. The scores are in `per_row` (one per model) and in `per_node` (the table that run_name_free really writes into the CSV).
    """

    def __init__(self, label: str, prepared, key, X_test, per_row,
                 per_node, cells, seconds):
        self.label = label
        self.p = prepared
        self.key = key                        # list of (int, str)
        self.X_test = X_test
        self.per_row = per_row                # model -> np.ndarray
        self.per_node = per_node              # model -> DataFrame
        self.cells = cells                    # model -> dict
        self.seconds = seconds


def row_fingerprints(X: np.ndarray) -> list[str]:
    """The sorted fingerprint of the rows of a matrix.

    It answers a single question: are the rows fed to the model the SAME, apart from the order? Each row's bytes are hashed and the list is sorted. Two matrices with the same set of rows give the same list even if the rows are in a different order; two matrices with different sets do not. It is the way to tell "the model saw the same rows in another order" from "the model saw different rows", which are two different defects.
    """
    A = np.ascontiguousarray(X, dtype=np.float64)
    return sorted(hashlib.blake2b(A[i].tobytes(), digest_size=8).hexdigest()
                  for i in range(A.shape[0]))


def run_pass(label: str, run, dataset: Path, manifest: dict, protocol: str,
             run_name: str, run_fold: dict, args, models, model_seed: int,
             inverse: dict[str, str] | None) -> PassResult:
    """One complete pass of the lane on a run (renamed or not).

    A new RunSource is built at every pass: that class memoises the sessions read, and a cache surviving between two different worlds would return the wrong CSV.
    """
    t0 = time.time()
    with fake_run(run):
        source = E.RunSource(R, dataset, manifest, args)
        ctx = {"source": source, "run_fold": run_fold,
               "fold_time": None, "window_fold": {}}
        p = E.prepare_run(protocol, run_name, run_fold, ctx, args)
        per_row, per_node, cells = {}, {}, {}
        for model in models:
            scores = np.asarray(
                E.train_and_score(model, p.X_fit, p.X_test, model_seed),
                dtype=float)
            rows, cell = E.run_cell(p, protocol, model, model_seed, args)
            per_row[model] = scores
            per_node[model] = pd.DataFrame(rows)
            cells[model] = cell

    inv = inverse or {}
    key = [(int(w), inv.get(str(n), str(n)))
           for w, n in zip(p.test_windows, p.test_nodes)]
    return PassResult(label, p, key, p.X_test, per_row, per_node, cells,
                      time.time() - t0)


# ──────────────────────────────────────────────────────────────────────────
# THE COMPARISON.
# ──────────────────────────────────────────────────────────────────────────

def _difference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """|a - b| with NaNs treated as equal to each other.

    A NaN in the matrix is information (channel 2 abstained, the cell was not observed), not a hole to ignore: two NaNs in the same place are equal, a NaN against a number is an infinite difference and must be seen, not hidden.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    both_nan = np.isnan(a) & np.isnan(b)
    only_one = np.isnan(a) ^ np.isnan(b)
    d = np.abs(np.where(np.isnan(a), 0.0, a) - np.where(np.isnan(b), 0.0, b))
    d = np.where(both_nan, 0.0, d)
    return np.where(only_one, np.inf, d)


def _within_tolerance(d: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """True where the difference is below the declared tolerance."""
    ref = np.abs(np.asarray(ref, dtype=np.float64))
    ref = np.where(np.isfinite(ref), ref, 0.0)
    return d <= (ABSOLUTE_TOLERANCE + RELATIVE_TOLERANCE * ref)


def align(a: PassResult, b: PassResult) -> tuple[np.ndarray, dict]:
    """The order that brings the rows of b onto those of a, with the notes.

    If the keys do not coincide nothing is compared: a lost or appeared row is already a defect, and reporting it as a "huge difference" would tell it badly.
    """
    pos = {}
    duplicates = 0
    for i, c in enumerate(b.key):
        if c in pos:
            duplicates += 1
        else:
            pos[c] = i
    missing = [c for c in a.key if c not in pos]
    note = {"n_rows_a": len(a.key), "n_rows_b": len(b.key),
            "duplicate_keys_in_b": duplicates, "keys_of_a_missing_in_b": len(missing),
            "missing_examples": [list(c) for c in missing[:5]]}
    if missing or len(a.key) != len(b.key):
        return np.array([], dtype=int), note
    return np.array([pos[c] for c in a.key], dtype=int), note


def compare_matrices(a: PassResult, b: PassResult, order: np.ndarray) -> dict:
    """The matrix the models see, column by column."""
    if a.p.names_feature != b.p.names_feature:
        only_a = [c for c in a.p.names_feature if c not in set(b.p.names_feature)]
        only_b = [c for c in b.p.names_feature if c not in set(a.p.names_feature)]
        return {"comparable": False,
                "why": "the column names do not match",
                "only_in_a": only_a[:COLUMNS_TO_LIST],
                "only_in_b": only_b[:COLUMNS_TO_LIST],
                "n_only_in_a": len(only_a), "n_only_in_b": len(only_b)}
    A = np.asarray(a.X_test, dtype=np.float64)
    B = np.asarray(b.X_test, dtype=np.float64)[order]
    D = _difference(A, B)
    inside = _within_tolerance(D, A)
    per_column = D.max(axis=0)
    worst_cols = np.argsort(-np.nan_to_num(per_column, nan=0.0, posinf=1e300))
    listing = [{"column": a.p.names_feature[int(i)],
                "channel": a.p.names_feature[int(i)].split("__")[0],
                "max_difference": float(per_column[int(i)]),
                "different_rows": int((D[:, int(i)] > 0).sum())}
               for i in worst_cols[:COLUMNS_TO_LIST]
               if per_column[int(i)] > 0]
    return {
        "comparable": True,
        "shape": list(A.shape),
        "identical": bool((D == 0).all()),
        "max_difference": float(D.max()) if D.size else 0.0,
        "different_cells": int((D > 0).sum()),
        "cells_outside_tolerance": int((~inside).sum()),
        "different_rows": int((D > 0).any(axis=1).sum()),
        "different_columns": int((D > 0).any(axis=0).sum()),
        "n_columns": int(A.shape[1]),
        "column_worst": listing,
    }


def compare_fit(a: PassResult, b: PassResult) -> dict:
    """The TRAINING rows: the same rows, or different rows?

    It is the question that separates two defects. The same rows in a different order mean floating-point sums in a different order, that is noise at the last bit. Different rows mean that the subsampling chose based on the order, that is based on the names, and that is a real defect.
    """
    A, B = np.asarray(a.p.X_fit), np.asarray(b.p.X_fit)
    out = {"shape_a": list(A.shape), "shape_b": list(B.shape)}
    if A.shape != B.shape:
        out.update({"same_set": False, "why": "different shapes"})
        return out
    ia, ib = row_fingerprints(A), row_fingerprints(B)
    # the count in COMMON as a multiset, not as a set: rows identical bit for bit really exist (an idle node gives equal windows), and counting them once would make rows that are there look missing.
    from collections import Counter
    ca, cb = Counter(ia), Counter(ib)
    common = sum((ca & cb).values())
    out.update({
        "same_set": ia == ib,
        "same_order": bool(np.array_equal(A, B)),
        "rows_in_common": int(common),
        "rows_only_in_a": int(sum((ca - cb).values())),
        "fraction_in_common": round(common / max(len(ia), 1), 6),
    })
    return out


def compare_scores(a: PassResult, b: PassResult, order: np.ndarray, model: str) -> dict:
    """The scores row by row, which is the question of the task."""
    sa = np.asarray(a.per_row[model], dtype=float)
    sb = np.asarray(b.per_row[model], dtype=float)[order]
    D = _difference(sa, sb)
    inside = _within_tolerance(D, sa)
    worst_idx = np.argsort(-np.nan_to_num(D, nan=0.0, posinf=1e300))[:5]
    return {
        "n_rows": int(len(sa)),
        "identical": bool((D == 0).all()),
        "max_difference": float(D.max()) if D.size else 0.0,
        "max_relative_difference": float(
            np.max(D / np.maximum(np.abs(sa), ABSOLUTE_TOLERANCE))) if D.size else 0.0,
        "different_rows": int((D > 0).sum()),
        "rows_outside_tolerance": int((~inside).sum()),
        "score_width": [float(np.nanmin(sa)), float(np.nanmax(sa))],
        "row_worst": [
            {"window": a.key[int(i)][0], "node": a.key[int(i)][1],
             "a": float(sa[int(i)]), "b": float(sb[int(i)]),
             "difference": float(D[int(i)])}
            for i in worst_idx if D[int(i)] > 0],
    }


def _node_table(e: PassResult, model: str, inverse: dict[str, str] | None) -> pd.DataFrame:
    """The per-node table with the names brought back to the original ones."""
    t = e.per_node[model].copy()
    inv = inverse or {}
    t["node"] = t["node"].astype(str).map(lambda n: inv.get(n, n))
    return t.set_index("node").sort_index()


def compare_per_node(a: PassResult, b: PassResult, model: str,
                     inverse: dict[str, str] | None) -> dict:
    """The per-node table: score, abstentions and, above all, the ORDER.

    The order of the nodes is what decides: a detector is judged by whom it puts at the top. Two identical rankings with scores different at the last bit are the same answer. Two different rankings must be looked at more closely before shouting: if the two nodes that swap were separated by 1e-12 the answer did not change, a tie was broken in another way. This is why the inversions are counted twice here, all of them and only those between nodes really apart.
    """
    ta = _node_table(a, model, None)
    tb = _node_table(b, model, inverse)
    common = ta.index.intersection(tb.index)
    out = {
        "n_nodes_a": int(len(ta)), "n_nodes_b": int(len(tb)),
        "n_common_nodes": int(len(common)),
        "nodes_only_in_a": sorted(set(ta.index) - set(tb.index))[:10],
        "nodes_only_in_b": sorted(set(tb.index) - set(ta.index))[:10],
    }
    if len(common) == 0:
        out["comparable"] = False
        return out
    pa = pd.to_numeric(ta.loc[common, "score"], errors="coerce").to_numpy()
    pb = pd.to_numeric(tb.loc[common, "score"], errors="coerce").to_numpy()
    D = _difference(pa, pb)
    aa = ta.loc[common, "abstained"].to_numpy()
    ab = tb.loc[common, "abstained"].to_numpy()
    # the ranking: sorted by decreasing score, then the two lists of nodes are compared. Abstained nodes have no score and stay out.
    def ranking(t):
        v = pd.to_numeric(t.loc[common, "score"], errors="coerce")
        v = v.dropna().sort_values(ascending=False)
        return list(v.index)
    ga, gb = ranking(ta), ranking(tb)
    gaps = np.diff(np.sort(pa[np.isfinite(pa)])[::-1])
    min_gap = float(np.min(np.abs(gaps[gaps != 0]))) if (gaps != 0).any() else 0.0

    # THE INVERSIONS, and why saying "the ranking changed" is not enough.
    # Two nodes separated by 1e-12 are tied for any use: if they swap, the answer did not change, a tie was only broken in another way. An inversion counts when the two nodes were separated by more than the declared tolerance. Here the two things are counted separately, because confusing them means either crying wolf or hiding a real defect.
    pos_b = {n: i for i, n in enumerate(gb)}
    common_order = [n for n in ga if n in pos_b]
    score_a = dict(zip(common, pa))
    inversions = 0
    true_inversions = 0
    worst_gap = 0.0
    worst_pair = None
    for x in range(len(common_order)):
        for y in range(x + 1, len(common_order)):
            n1, n2 = common_order[x], common_order[y]
            if pos_b[n1] > pos_b[n2]:
                inversions += 1
                gap = abs(float(score_a.get(n1, np.nan))
                          - float(score_a.get(n2, np.nan)))
                if np.isfinite(gap) and gap > (ABSOLUTE_TOLERANCE
                                               + RELATIVE_TOLERANCE
                                               * abs(float(score_a.get(n1, 0.0)))):
                    true_inversions += 1
                    if gap > worst_gap:
                        worst_gap = gap
                        worst_pair = [n1, n2]
    out.update({
        "comparable": True,
        "identical": bool((D == 0).all()),
        "max_difference": float(np.nanmax(D)) if D.size else 0.0,
        "different_nodes": int(np.nansum(D > 0)),
        "nodes_outside_tolerance": int((~_within_tolerance(D, pa)).sum()),
        "different_abstentions": int((aa != ab).sum()),
        "identical_standings": ga == gb,
        "first_identical_ten": ga[:10] == gb[:10],
        "inverted_pairs": inversions,
        "pairs_inverted_beyond_tolerance": true_inversions,
        "gap_of_worst_inversion": worst_gap,
        "inverted_worst_pair": worst_pair,
        "first_five_a": ga[:5], "first_five_b": gb[:5],
        "min_gap_in_standings": min_gap,
    })
    return out


def compare_cells(a: PassResult, b: PassResult, model: str,
                  inverse: dict[str, str] | None) -> dict:
    """The row of cells.csv: the verdict that ends up in the tables of the paper."""
    ca, cb = a.cells[model], b.cells[model]
    inv = inverse or {}
    fields = ("present_target", "n_judged_nodes", "n_abstained_nodes",
              "target_rank", "rank_delta", "anom_rank", "top1", "top3",
              "n_tied", "n_rows_fit", "n_feature", "n_test_rows")
    different = {}
    for c in fields:
        if str(ca.get(c)) != str(cb.get(c)):
            different[c] = {"a": ca.get(c), "b": cb.get(c)}
    return {
        "target_a": ca.get("target_name"),
        "target_b_translated": inv.get(str(cb.get("target_name")), cb.get("target_name")),
        "different_fields": different,
        "identical_decision": not different,
    }


def verdict_of(block: dict) -> str:
    """Three steps: identica, invariante, NON invariante.

    `broken` collects the reasons why the answer CHANGED, not those why it differs at the last bit: a difference below the tolerance does not enter, nor does an inversion between two tied nodes. `identical` says the other thing, whether the bits were the same, and serves to separate "equal" from "equal enough".
    """
    broken = []
    identical = True
    m = block.get("matrix", {})
    if not m.get("comparable", True):
        return "NON invariante"
    if not m.get("identical", True):
        identical = False
        if m.get("cells_outside_tolerance", 0) > 0:
            broken.append("matrix")
    for model, d in (block.get("scores") or {}).items():
        if not d.get("identical", True):
            identical = False
            if d.get("rows_outside_tolerance", 0) > 0:
                broken.append(f"scores/{model}")
    for model, d in (block.get("per_node") or {}).items():
        if not d.get("comparable", True):
            broken.append(f"standings/{model}")
        # only the inversions between nodes that were NOT tied count as a changed answer: swapping two nodes separated by 1e-12 is breaking a tie, not changing one's mind.
        elif d.get("pairs_inverted_beyond_tolerance", 0) > 0:
            broken.append(f"standings/{model}")
        if d.get("different_abstentions", 0):
            broken.append(f"abstentions/{model}")
        if not d.get("identical", True):
            identical = False
    for model, d in (block.get("cells") or {}).items():
        if not d.get("identical_decision", True):
            broken.append(f"decision/{model}")
    fit = block.get("fit") or {}
    if fit and not fit.get("same_set", True):
        broken.append("rows_of_training")
    block["why_not_invariant"] = sorted(set(broken))
    if broken:
        return "NON invariante"
    return "identical" if identical else "invariant"


# ──────────────────────────────────────────────────────────────────────────
# THE PROBES. When something changes, these say WHERE in the code. The "where" texts are part of the report and cite the code as it was when the probes were written, so they stay as they are.
# ──────────────────────────────────────────────────────────────────────────

def probe_pool_sampling() -> dict:
    """GUARD: _sample must not depend on the order of the rows.

    rng.choice chooses by POSITION, not by value: the same set of rows listed in another order would give another sample. The array of the peer pools is built by _pool_rows concatenating the members in the order they have in the roles' members, which is the ALPHABETICAL order of the node names, so renaming the nodes would change the sample.

    THIS REALLY HAPPENED. Measured with the first draft of this test: 15,980 choices in common out of 20,000 between two orders of the same set, that is 20.1% of the reference rows of channel 3 changed just because the nodes were renamed. _sample was then fixed at 01:25 of the same day by adding np.sort(rows) before the draw, and its docstring declares it. The probe stays here as a guard: if someone removed that sort, the count would go back to 15,980 and the test would say so. It runs on fake numbers, so it holds without a dataset too.
    """
    n = R.MAX_POOL_REFERENCE_ROWS + 5_000
    rows = np.arange(n, dtype=np.int64)
    shuffled = np.random.default_rng(TEST_SEED).permutation(rows)
    a = set(R._sample(rows).tolist())
    b = set(R._sample(shuffled).tolist())
    small = np.arange(R.MAX_POOL_REFERENCE_ROWS - 1, dtype=np.int64)
    out = {
        "where": "ros2_anomaly/detectors/name_free/representation.py _sample, "
                "used by adapt_and_transform for the pools of peers",
        "threshold": int(R.MAX_POOL_REFERENCE_ROWS),
        "tried_rows": int(n),
        "choices_in_common": len(a & b),
        "total_choices": len(a),
        "fraction_in_common": round(len(a & b) / max(len(a), 1), 6),
        "below_threshold_and_identical": bool(np.array_equal(
            R._sample(small), small)),
        "guard_passed": None,   # filled in below
        "consequence": "if the choices in common are not all of them, above the threshold "
                       "the pool of peers depends on the order of the members, and "
                       "the order of the members is the alphabetical order of the names",
    }
    out["guard_passed"] = out["choices_in_common"] == out["total_choices"]
    return out


def probe_fit_sampling(args) -> dict:
    """run_name_free.prepare_run subsamples the training rows.

    It does it with rng.choice(len(X_ref), max_rows_fit) and so it chooses POSITIONS. The rows of X_ref come out of the representation sorted by (window, node name): renaming the nodes reshuffles them, and above the cap the model sees a different set of rows. Below the cap nothing happens, and it is the case of P0 and P1 in this campaign.
    """
    cap = int(args.max_rows_fit)
    n = cap + 10_000
    rng = np.random.default_rng(args.seeds[0])
    a = np.sort(rng.choice(n, cap, replace=False))
    rng2 = np.random.default_rng(args.seeds[0])
    b = np.sort(rng2.choice(n, cap, replace=False))
    return {
        "where": "ros2_anomaly/detectors/name_free/run_name_free.py "
                "prepare_run: idx = np.sort(rng.choice(len(X_ref), args.max_rows_fit, replace=False))",
        "ceiling": cap,
        "identical_positions_between_two_calls": bool(np.array_equal(a, b)),
        "consequence": "the positions are always the same, so if the rows "
                       "change order the training set changes; "
                       "it happens only when the reference rows exceed the ceiling",
    }


def probe_model_order(X_fit: np.ndarray, X_test: np.ndarray, models,
                      seed: int) -> dict:
    """How much each model changes if the same rows arrive in another order.

    This probe does not touch the names: it only shuffles the training rows. It serves to separate the responsibility. If the matrix comes out identical after the renaming but the scores do not, the culprit is here: a model that depends on the order of the rows necessarily depends on the names, because the order of the rows is decided by the node name.
    """
    rng = np.random.default_rng(TEST_SEED)
    order = rng.permutation(len(X_fit))
    X2 = np.ascontiguousarray(X_fit[order])
    out = {}
    for m in models:
        a = np.asarray(E.train_and_score(m, X_fit, X_test, seed), dtype=float)
        b = np.asarray(E.train_and_score(m, X2, X_test, seed), dtype=float)
        D = _difference(a, b)
        out[m] = {
            "max_difference": float(D.max()) if D.size else 0.0,
            "max_relative_difference": float(
                np.max(D / np.maximum(np.abs(a), ABSOLUTE_TOLERANCE))) if D.size else 0.0,
            "different_rows": int((D > 0).sum()),
            "rows_outside_tolerance": int((~_within_tolerance(D, a)).sum()),
            "identical": bool((D == 0).all()),
        }
    return {
        "where": "ros2_anomaly/detectors/name_free/run_name_free.py:800 train_and_score; IsolationForest a riga 854, OneClassSVM a riga 866",
        "rows_of_training": int(len(X_fit)),
        "per_model": out,
    }


def probe_lines_per_node(run) -> dict:
    """The reference line of EVERY node, with its rows in another order.

    It is the probe that explains all the rest. _fit_lines solves the least squares in the NON-CENTRED form: den = N*Sjj - Sj*Sj, and then keeps the line if den > 0. When column j is CONSTANT on the reference rows, the true denominator is exactly zero and the line does not exist; the non-centred form however computes the difference of two huge and almost equal numbers, and what is left is the rounding error, which is positive. The guard den > 0 lets it through and the slope that comes out is pure noise: it changes if the same rows arrive in another order.

    This probe measures it on the real data: how many nodes have a line that moves when their own rows are permuted, by how much, and on which pair; and for the worst pair how many decimal digits are lost in the subtraction.
    """
    col = R.census_columns(run.df_ref)
    base = [c for c in col.pair_base_columns if c in run.df_ref.columns]
    i_c, j_c = R._pairs(len(base))
    rng = np.random.default_rng(TEST_SEED)
    nodes = list(pd.unique(run.df_ref["node_name"].astype(str)))
    worst = {"difference": 0.0}
    n_changed = 0
    n_zero_scale = 0
    n_pairs_total = 0
    for n in nodes:
        A = run.df_ref.loc[run.df_ref["node_name"].astype(str) == n,
                           base].to_numpy(dtype=np.float64)
        if len(A) < 2:
            continue
        fa = R._fit_lines(A, i_c, j_c)
        fb = R._fit_lines(np.ascontiguousarray(A[rng.permutation(len(A))]),
                          i_c, j_c)
        n_zero_scale += int((fa["scale"] == 0).sum())
        n_pairs_total += len(fa["scale"])
        d = np.abs(np.nan_to_num(fa["beta"]) - np.nan_to_num(fb["beta"]))
        if (d > 0).any():
            n_changed += 1
        p = int(np.argmax(d))
        if float(d[p]) > worst["difference"]:
            i, j = int(i_c[p]), int(j_c[p])
            x = A[:, j]
            valid = np.isfinite(x) & np.isfinite(A[:, i])
            x = x[valid]
            N = len(x)
            Sx = float(x.sum())
            Sxx = float((x * x).sum())
            den = N * Sxx - Sx * Sx
            worst = {
                "difference": float(d[p]), "node": n,
                "pair": f"{base[i]}|{base[j]}",
                "original_order_beta": float(fa["beta"][p]),
                "permuted_order_beta": float(fb["beta"][p]),
                "rows": int(len(A)),
                "column_j_is_constant": bool(N > 0 and float(x.std()) == 0.0),
                "N_per_Sxx": N * Sxx, "Sx_to_square": Sx * Sx,
                "denominator": den,
                "lost_decimal_digits": (
                    round(float(np.log10(abs(N * Sxx) / abs(den))), 1)
                    if den != 0 and N * Sxx != 0 else None),
            }
    return {
        "where": "ros2_anomaly/detectors/name_free/representation.py "
                "_fit_lines: den = N*Sjj - Sj*Sj and the guard den > 0",
        "examined_nodes": len(nodes),
        "nodes_with_line_that_changes": n_changed,
        "pairs_with_scale_of_zero_reference": n_zero_scale,
        "total_pairs": n_pairs_total,
        "zero_scale_fraction": round(n_zero_scale / max(n_pairs_total, 1), 4),
        "worst_case": worst,
        "consequence": "a constant column in the reference passes the guard "
                       "den > 0 with the rounding error alone, and the "
                       "slope that comes out depends on the order of the rows",
    }


def probe_zero_scale() -> dict:
    """What _score does when the reference scale is zero.

    Answer: it returns the sign of the difference times the clip, that is +50 or -50. Between the two there is a gap of 100, and which of the two is decided by the SIGN of a difference that can be 1e-16. It is the multiplier that turns the rounding error of _fit_lines into a difference visible in the matrix.
    """
    med = np.array([1.0, 1.0, 1.0])
    scale = np.array([0.0, 0.0, 0.0])
    X = np.array([[1.0 + 1e-15, 1.0 - 1e-15, 1.0]])
    z = R._score(X, med, scale)
    return {
        "where": "ros2_anomaly/detectors/name_free/representation.py _score",
        "cut": float(R.SCORE_CLIP),
        "with_zero_scale_e_difference_+1e-15": float(z[0, 0]),
        "with_zero_scale_e_difference_-1e-15": float(z[0, 1]),
        "with_zero_scale_e_difference_zero": float(z[0, 2]),
        "jump": float(abs(z[0, 0] - z[0, 1])),
        "consequence": "the sign of a difference as large as the rounding "
                       "error decides between +cut and -cut",
    }


def probe_target_slash() -> dict:
    """The slash in front of the name: a writing convention, not data.

    The executor of the name-free lane puts the slash in front of the culprit's name if it does not have one, but does NOT put it in front of the node names that come from the CSV. As long as the collector always writes the slash (measured on this campaign: 158 names out of 158 have it) the two forms coincide and nothing happens. On a machine that wrote names without the slash the comparison node == target would fail on all nodes: the culprit would be absent, target_rank and top1 would come out empty, and the detector would seem never to find anything while having given the right scores. It is a defect of the EVALUATION, not of the model, and that is why it is insidious: the scores are identical and the results table is empty.
    """
    return {
        "where": "ros2_anomaly/detectors/name_free/run_name_free.py, the culprit name "
                "and its comparisons with the node names",
        "names_of_csv_with_bar": "158 out of 158, measured "
                                     "on the run of block 140",
        "consequence": "with names without the slash the target is not recognised: "
                       "present_target 0, target_rank empty, top1 empty",
    }


def probe_lines_order(run) -> dict:
    """_fit_lines sums the rows in the order in which they arrive.

    The least squares are computed with matrix products: M.T @ M and the other three. A floating-point sum depends on the order of the addends, so the same data in a different order give lines different at the last bit. Here it is measured BY HOW MUCH, on the real columns of the reference of this run, so the number in the report is not an eyeball estimate.
    """
    col = R.census_columns(run.df_ref)
    base = [c for c in col.pair_base_columns if c in run.df_ref.columns]
    A = run.df_ref[base].to_numpy(dtype=np.float64)
    if len(A) > R.MAX_POOL_REFERENCE_ROWS:
        A = A[: R.MAX_POOL_REFERENCE_ROWS]
    i_c, j_c = R._pairs(len(base))
    order = np.random.default_rng(TEST_SEED).permutation(len(A))
    fa = R._fit_lines(A, i_c, j_c)
    fb = R._fit_lines(np.ascontiguousarray(A[order]), i_c, j_c)
    out = {"where": "ros2_anomaly/detectors/name_free/representation.py _fit_lines",
           "rows": int(len(A)), "pairs": int(len(i_c))}
    for field_name in ("alpha", "beta", "med", "scale"):
        D = _difference(fa[field_name], fb[field_name])
        rel = D / np.maximum(np.abs(np.asarray(fa[field_name], dtype=float)),
                             ABSOLUTE_TOLERANCE)
        out[field_name] = {"max_difference": float(np.nanmax(D)),
                           "max_relative_difference": float(np.nanmax(rel)),
                           "different_values": int(np.nansum(D > 0))}
    return out


def compare_representation_directly(run, translate: dict[str, str],
                                    args) -> dict:
    """The representation alone, without the executor in the middle.

    The lane of run_name_free uses only X, index and columns of the representation. Two things the module produces stay out, and another program might use them: machine_matrix and the diagnostics. Here adapt_and_transform is called on the two worlds and EVERYTHING that comes out is compared, because a loss of identity in a piece unused today remains a loss of identity the day someone uses it.

    THE SUSPICION that makes this function exist: the machine matrix is built with groupby("window_id")[...].agg(["first", ...]) in the representation module, and "first" takes the FIRST row of the group, that is that of the node that comes first in alphabetical order, because the rows were sorted by (window, name). If inside a window a machine column were not constant, the value chosen would depend on the name. The module knows this and counts it in diagnostica["machine_windows_not_constants"]: the test reports that count next to the comparison, so one sees whether the suspicion is active or only latent.
    """
    builder = R.RepresentationBuilder(role_definition=args.role,
                                            min_peers=args.min_peers)
    a = builder.adapt_and_transform(run)
    b = builder.adapt_and_transform(apply_translation(run, translate))
    inverse = {v: k for k, v in translate.items()}
    out = {"identical_columns": a.columns == b.columns,
           "identical_channels": a.channels == b.channels}

    # X, realigned on the key (window, original name)
    ka = list(zip(a.index.window_id.tolist(),
                  [str(n) for n in a.index.node_name]))
    kb = list(zip(b.index.window_id.tolist(),
                  [inverse.get(str(n), str(n)) for n in b.index.node_name]))
    pos = {c: i for i, c in enumerate(kb)}
    if a.columns == b.columns and len(pos) == len(kb) and all(c in pos for c in ka):
        order = np.array([pos[c] for c in ka])
        D = _difference(np.asarray(a.X, dtype=np.float64),
                        np.asarray(b.X, dtype=np.float64)[order])
        out["X"] = {"identical": bool((D == 0).all()),
                    "max_difference": float(D.max()) if D.size else 0.0,
                    "different_cells": int((D > 0).sum()),
                    "shape": list(a.X.shape)}
        abst = a.abstention_c2
        astb = b.abstention_c2[order]
        out["abstention_c2"] = {
            "identical": bool(np.array_equal(abst, astb)),
            "different_rows": int((abst != astb).sum()),
            "abstained_rows": int(abst.sum())}
    else:
        out["X"] = {"comparable": False}

    # the machine matrix: one row per window, no node inside
    ma, mb = a.machine_matrix, b.machine_matrix
    if list(ma.columns) == list(mb.columns) and ma.index.equals(mb.index):
        D = _difference(ma.to_numpy(dtype=np.float64), mb.to_numpy(dtype=np.float64))
        out["machine_matrix"] = {
            "identical": bool((D == 0).all()),
            "max_difference": float(D.max()) if D.size else 0.0,
            "different_cells": int((D > 0).sum()),
            "shape": list(ma.shape),
            "windows_not_constants": a.diagnostics.get(
                "machine_windows_not_constants"),
            "note": "the value is taken with 'first' on the group of the window, "
                    "that is from the alphabetically first node: it depends on the name "
                    "only if inside a window the column is not constant"}
    else:
        out["machine_matrix"] = {"identical": False,
                                   "why": "different columns or index"}

    # the diagnostics: the fields that are numbers must coincide, those that are lists of names must coincide AFTER the inverse translation.
    numeric_fields = {}
    for k, v in a.diagnostics.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            if b.diagnostics.get(k) != v:
                numeric_fields[k] = {"a": v, "b": b.diagnostics.get(k)}
    for k in ("used_levels_roles", "c1_cell_reference_source",
              "c3_row_reference_source", "c2_abstained_rows",
              "c3_n_pairs", "n_peer_groups", "n_test_nodes"):
        if k in a.diagnostics and a.diagnostics[k] != b.diagnostics.get(k):
            numeric_fields[k] = {"a": a.diagnostics[k], "b": b.diagnostics.get(k)}
    lists = {}
    for k in ("nodes_without_role", "c2_always_abstaining_nodes",
              "nodes_without_reference_own"):
        va = sorted(a.diagnostics.get(k) or [])
        vb = sorted(inverse.get(str(x), str(x)) for x in (b.diagnostics.get(k) or []))
        if va != vb:
            lists[k] = {"only_a": sorted(set(va) - set(vb))[:5],
                        "only_b": sorted(set(vb) - set(va))[:5]}
    out["different_field_diagnostics"] = numeric_fields
    out["different_list_diagnostics"] = lists
    # The counts in the clear, not only the differences. They tell whether the risky path is taken: the "peers" reference of channel 3 is the only one that goes through _pool_rows, that is the only one whose row order depends on the alphabetical order of the names. If that count is zero, on this run that path is not taken and the risk stays latent instead of active.
    out["sources_of_reference"] = {
        "c1_cells": a.diagnostics.get("c1_cell_reference_source"),
        "c3_rows": a.diagnostics.get("c3_row_reference_source"),
        "c2_abstained_rows": a.diagnostics.get("c2_abstained_rows"),
        "nodes_without_reference_own": len(
            a.diagnostics.get("nodes_without_reference_own") or []),
        "used_levels_roles": a.diagnostics.get("used_levels_roles"),
    }
    return out


# ──────────────────────────────────────────────────────────────────────────
# THE NEVER-SEEN NODE TEST.
# ──────────────────────────────────────────────────────────────────────────

def unseen_node_test(base: PassResult, run, dataset, manifest, protocol,
                     run_name, run_fold, args, models, seed, node) -> dict:
    """A node is removed from the reference and one looks at what happens to it.

    Three things must be true, and they are checked one by one:
      - the lane raises no exceptions;
      - the node receives a score, or the reason for the abstention is written in the `reason` column of node_scores.csv;
      - the score is not NaN and the row is not silently empty.
    """
    without = drop_from_reference(run, node)
    rows_removed = int(len(run.df_ref) - len(without.df_ref))
    out = {"node": node, "removed_rows_from_reference": rows_removed,
           "node_in_test": bool((run.df_test["node_name"].astype(str) == node).any())}
    try:
        e2 = run_pass(f"without {node} in the reference", without, dataset, manifest,
                      protocol, run_name, run_fold, args, models, seed, None)
    except Exception as exc:   # noqa: BLE001
        out.update({"exception": f"{type(exc).__name__}: {exc}", "passes": False})
        return out
    out["exception"] = None
    per_model = {}
    for m in models:
        t = e2.per_node[m].set_index("node")
        if node not in t.index:
            per_model[m] = {"present_in_table": False}
            continue
        r = t.loc[node]
        p = r["score"]
        numeric = pd.to_numeric(pd.Series([p]), errors="coerce").iloc[0]
        abstained = bool(int(r["abstained"]))
        # the same node in the reference pass, to see how much its score moves when it loses its own reference
        t0 = base.per_node[m].set_index("node")
        p0 = pd.to_numeric(pd.Series([t0.loc[node, "score"]]),
                           errors="coerce").iloc[0] if node in t0.index else np.nan
        # the RANK, which is what decides: a node that is scored but pushed to the bottom of the ranking is a node lost all the same.
        def rank_of(tab):
            v = pd.to_numeric(tab["score"], errors="coerce").dropna()
            if node not in v.index or not len(v):
                return None, len(v)
            return (float(v.rank(ascending=False, method="average").loc[node]),
                    int(len(v)))
        rank_without, n_without = rank_of(t)
        rank_with, n_with = rank_of(t0) if node in t0.index else (None, 0)
        per_model[m] = {
            "present_in_table": True,
            "abstained": abstained,
            "rank_without_reference_own": rank_without,
            "rank_with_reference_own": rank_with,
            "nodes_in_standings": n_without,
            "reason": str(r["reason"]),
            "score": None if pd.isna(numeric) else float(numeric),
            "score_with_reference_own": None if pd.isna(p0) else float(p0),
            "n_valid_rows": int(r["n_valid_rows"]),
            "silent_nan": bool(not abstained and pd.isna(numeric)),
            "scored_or_declared": bool(
                (not abstained and not pd.isna(numeric))
                or (abstained and str(r["reason"]).strip() != "")),
        }
    rows = np.array([n == node for n in e2.p.test_nodes])
    X = np.asarray(e2.p.X_test, dtype=np.float64)
    out.update({
        "per_model": per_model,
        "rows_of_test_of_node": int(rows.sum()),
        "cells_not_finite_in_sue_rows": int((~np.isfinite(X[rows])).sum()),
        "passes": all(v.get("scored_or_declared", False)
                     and not v.get("silent_nan", True)
                     for v in per_model.values()) if per_model else False,
    })
    # How much the rest of the world changes: removing a node from the reference also changes the pool statistics, and it is right that it does. It is measured, not judged.
    t_a = _node_table(base, models[0], None)
    t_b = _node_table(e2, models[0], None)
    common = [n for n in t_a.index.intersection(t_b.index) if n != node]
    pa = pd.to_numeric(t_a.loc[common, "score"], errors="coerce").to_numpy()
    pb = pd.to_numeric(t_b.loc[common, "score"], errors="coerce").to_numpy()
    D = _difference(pa, pb)
    out["effect_on_other_nodes"] = {
        "model": models[0], "n_nodes": len(common),
        "max_difference": float(np.nanmax(D)) if D.size else 0.0,
        "changed_nodes": int(np.nansum(D > 0)),
    }
    return out


# ──────────────────────────────────────────────────────────────────────────
# PRINTING.
# ──────────────────────────────────────────────────────────────────────────

def print_block(name: str, b: dict) -> None:
    m = b.get("matrix", {})
    if not m.get("comparable", True):
        log.info("   matrix NOT comparable: %s", m.get("why"))
    else:
        log.info("   matrix %s: max diff %.3g on %d cells of %d (%d out of tolerance)",
                 "IDENTICAL" if m.get("identical") else "different",
                 m.get("max_difference", 0.0), m.get("different_cells", 0),
                 m["shape"][0] * m["shape"][1], m.get("cells_outside_tolerance", 0))
    f = b.get("fit") or {}
    if f:
        log.info("   training rows: %s set, %s order, %d/%d in common",
                 "same" if f.get("same_set") else "DIFFERENT",
                 "same" if f.get("same_order") else "different",
                 f.get("rows_in_common", 0), f.get("shape_a", [0])[0])
    for model, d in (b.get("scores") or {}).items():
        n = b.get("per_node", {}).get(model, {})
        log.info("   %-12s max diff %.3g on %d rows of %d | per node %.3g on %d "
                 "| ranking %s | decision %s",
                 model, d.get("max_difference", 0.0),
                 d.get("different_rows", 0), d.get("n_rows", 0),
                 n.get("max_difference", 0.0), n.get("different_nodes", 0),
                 ("equal" if n.get("identical_standings")
                  else "ties broken (%d pairs, 0 true)"
                  % n.get("inverted_pairs", 0)
                  if not n.get("pairs_inverted_beyond_tolerance")
                  else "CHANGED (%d true inversions, the worst separated by %.3g)"
                  % (n.get("pairs_inverted_beyond_tolerance", 0),
                     n.get("gap_of_worst_inversion", 0.0))),
                 "equal" if b.get("cells", {}).get(model, {}).get(
                     "identical_decision") else "CHANGED")
    log.info("   VERDICT %s: %s%s", name, b.get("verdict"),
             "" if b.get("verdict") != "NON invariante"
             else "  <- " + ", ".join(b.get("why_not_invariant", [])))


# ──────────────────────────────────────────────────────────────────────────

def module_fingerprints() -> dict:
    """Which VERSION of the files was tested.

    It is needed because the representation module and the executor can change while this test is running. A number measured on one version and read as if it were of another is worse than no number. Size, date of last modification and fingerprint of the content of the files go into the report here.

    The keys are the old file names, as the report has always written them; the files are the modules actually imported (located from their own __file__, which is code and not data).
    """
    out = {}
    files = {"representation.py": Path(R.__file__),
             "run_name_free.py": Path(E.__file__),
             "invariance_check.py": Path(__file__)}
    for name, p in files.items():
        if not p.is_file():
            out[name] = {"absent": True}
            continue
        data = p.read_bytes()
        out[name] = {
            "byte": len(data),
            "modified": time.strftime("%Y-%m-%d %H:%M:%S",
                                        time.localtime(p.stat().st_mtime)),
            "fingerprint": hashlib.blake2b(data, digest_size=8).hexdigest(),
        }
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path,
                    default=CAMPAIGN_DATASETS_DIR / "C2_robot")
    ap.add_argument("--protocols", nargs="+", default=["P0"])
    ap.add_argument("--run", nargs="+", default=None,
                    help="the runs to test; without it, the first of the protocol")
    ap.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    ap.add_argument("--modes", nargs="+", default=list(MODES))
    ap.add_argument("--seeds-rename", type=int, default=RENAMING_SEEDS,
                    dest="seeds_rename")
    ap.add_argument("--model-seed", type=int, default=0, dest="model_seed")
    ap.add_argument("--min-peers", type=int, default=E.MIN_PEERS_DEFAULT, dest="min_peers")
    ap.add_argument("--max-rows-fit", type=int, default=E.MAX_ROWS_FIT_DEFAULT,
                    dest="max_rows_fit")
    ap.add_argument("--role", default="cascade")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--probe-no", action="store_true", dest="probe_no")
    a = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    # the arguments the functions of run_name_free expect (attribute names as on its command line)
    args = types.SimpleNamespace(role=a.role, min_peers=a.min_peers,
                                 max_rows_fit=a.max_rows_fit,
                                 seeds=[a.model_seed])

    dataset: Path = a.dataset
    manifest = json.loads((dataset / "manifest.json").read_text())
    run_fold = E.load_folds(dataset)

    report = {
        "check_version": TEST_VERSION,
        "representation_version": getattr(R, "VERSION", "unknown"),
        "tried_modules": module_fingerprints(),
        "executed": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": str(dataset),
        "relative_tolerance": RELATIVE_TOLERANCE,
        "absolute_tolerance": ABSOLUTE_TOLERANCE,
        "models": list(a.models),
        "arguments": {k: (str(v) if isinstance(v, Path) else v)
                      for k, v in vars(a).items()},
        "prove": [],
        "probes": {},
    }

    for name, v in report["tried_modules"].items():
        log.info("module tested: %-24s %s  %s", name, v.get("modified"),
                 v.get("fingerprint"))
    if not a.probe_no:
        log.info("== PROBES on the code (they do not need the dataset)")
        report["probes"]["pool_sampling"] = probe_pool_sampling()
        report["probes"]["sampling_fit"] = probe_fit_sampling(args)
        report["probes"]["bar_of_target"] = probe_target_slash()
        report["probes"]["zero_scale"] = probe_zero_scale()
        s = report["probes"]["pool_sampling"]
        log.info("   _sample above the threshold: %d choices in common out of %d "
                 "between two different orders of the same set",
                 s["choices_in_common"], s["total_choices"])

    for protocol in a.protocols:
        folder = dataset / protocol
        if not folder.is_dir():
            log.warning("protocol %s missing in %s, skipping", protocol, dataset)
            continue
        names = a.run or [sorted(d.name for d in folder.iterdir()
                                 if d.is_dir())[0]]
        for run_name in names:
            if not (folder / run_name / "meta.json").is_file():
                log.warning("%s/%s does not exist, skipping", protocol, run_name)
                continue
            log.info("")
            log.info("=" * 74)
            log.info("== %s  %s", protocol, run_name)
            log.info("=" * 74)

            real = R.load_run(dataset, protocol, run_name)
            log.info("   reference %s (%d rows), test %s (%d rows), "
                     "%d nodes, culprit %s",
                     Path(real.ref_session).name, len(real.df_ref),
                     Path(real.test_session).name, len(real.df_test),
                     real.df_test["node_name"].nunique(), real.culprit)

            base = run_pass("original", real, dataset, manifest, protocol,
                            run_name, run_fold, args, a.models, a.model_seed, None)
            log.info("   reference pass: X_fit %s, X_test %s, %.1f s",
                     list(base.p.X_fit.shape), list(base.p.X_test.shape),
                     base.seconds)

            run_block = {"protocol": protocol, "run": run_name,
                         "culprit": real.culprit,
                         "anomaly_type": real.anomaly_type,
                         "n_test_nodes": int(real.df_test["node_name"].nunique()),
                         "n_test_rows": int(len(real.df_test)),
                         "n_reference_rows": int(len(real.df_ref)),
                         "shape_X_fit": list(base.p.X_fit.shape),
                         "shape_X_test": list(base.p.X_test.shape),
                         "renames": {}, "node_never_seen": {}}

            for mode in a.modes:
                seeds = ([TEST_SEED + i for i in range(a.seeds_rename)]
                         if mode in ("permutation", "order",
                                     "shuffled_invented") else [TEST_SEED])
                for seed in seeds:
                    label = f"{mode}/seed{seed}"
                    log.info("")
                    log.info("-- %s", label)
                    translate = build_translation(real, mode, seed)
                    fixed_points = sum(1 for k, v in translate.items() if k == v)
                    if mode == "order":
                        run2 = shuffle_rows(real, seed)
                        inverse = None
                    else:
                        run2 = apply_translation(real, translate)
                        inverse = {v: k for k, v in translate.items()}
                    e2 = run_pass(label, run2, dataset, manifest, protocol,
                                  run_name, run_fold, args, a.models,
                                  a.model_seed, inverse)
                    order, note = align(base, e2)
                    b = {"mode": mode, "seed": seed,
                         "translated_names": len(translate),
                         "fixed_points_of_permutation": fixed_points,
                         "translation_example": dict(list(translate.items())[:3]),
                         "alignment": note,
                         "seconds": round(e2.seconds, 1)}
                    if order.size == 0 and len(base.key):
                        b["matrix"] = {"comparable": False,
                                        "why": "the rows do not realign: "
                                                  + json.dumps(note)}
                        b["verdict"] = "NON invariante"
                        b["why_not_invariant"] = ["rows"]
                    else:
                        b["matrix"] = compare_matrices(base, e2, order)
                        b["fit"] = compare_fit(base, e2)
                        b["scores"] = {m: compare_scores(base, e2, order, m)
                                         for m in a.models}
                        b["per_node"] = {m: compare_per_node(base, e2, m, inverse)
                                         for m in a.models}
                        b["cells"] = {m: compare_cells(base, e2, m, inverse)
                                      for m in a.models}
                        b["verdict"] = verdict_of(b)
                    run_block["renames"][label] = b
                    print_block(label, b)

            # ---- never-seen node ----
            log.info("")
            log.info("-- node never seen in the reference")
            candidates = []
            if real.culprit:
                candidates.append(real.culprit)
            counts = real.df_ref["node_name"].value_counts()
            in_test = set(real.df_test["node_name"].astype(str))
            # a node very present in the reference: removing it is the hard case
            for n in counts.index:
                if str(n) in in_test and str(n) not in candidates:
                    candidates.append(str(n))
                    break
            for node in candidates:
                r = unseen_node_test(base, real, dataset, manifest, protocol,
                                     run_name, run_fold, args, a.models,
                                     a.model_seed, node)
                run_block["node_never_seen"][node] = r
                log.info("   %s: removed %d rows from the reference, exception %s, "
                         "passes %s", node, r["removed_rows_from_reference"],
                         r.get("exception"), r.get("passes"))
                for m, v in (r.get("per_model") or {}).items():
                    log.info("      %-12s abstained %s  reason '%s'  score %s "
                             "(with own reference %s)  rank %s -> %s of %s",
                             m, v.get("abstained"), v.get("reason"),
                             v.get("score"),
                             v.get("score_with_reference_own"),
                             v.get("rank_with_reference_own"),
                             v.get("rank_without_reference_own"),
                             v.get("nodes_in_standings"))

            if not a.probe_no:
                log.info("")
                log.info("-- probes with the data of this run")
                run_block["direct_representation"] = \
                    compare_representation_directly(
                        real, build_translation(real, "permutation",
                                                TEST_SEED), args)
                rd = run_block["direct_representation"]
                log.info("   representation alone: X %s, machine %s, "
                         "abstentions %s, diagnostics %s",
                         "identical" if rd.get("X", {}).get("identical") else "DIFFERENT",
                         "identical" if rd["machine_matrix"].get("identical")
                         else "DIFFERENT",
                         "identical" if rd.get("abstention_c2", {}).get("identical")
                         else "DIFFERENT",
                         "equal" if not rd["different_field_diagnostics"]
                         and not rd["different_list_diagnostics"] else "DIFFERENT")
                log.info("   reference sources: c1 %s, c3 %s, "
                         "nodes without own reference %s",
                         rd["sources_of_reference"]["c1_cells"],
                         rd["sources_of_reference"]["c3_rows"],
                         rd["sources_of_reference"]["nodes_without_reference_own"])
                run_block["order_model_probe"] = probe_model_order(
                    base.p.X_fit, base.p.X_test, a.models, a.model_seed)
                for m, v in run_block["order_model_probe"]["per_model"].items():
                    log.info("   %-12s with the SAME rows in another order: "
                             "max diff %.3g on %d rows", m,
                             v["max_difference"], v["different_rows"])
                run_block["order_lines_probe"] = probe_lines_order(real)
                sr = run_block["order_lines_probe"]
                log.info("   _fit_lines on the pool, rows in another order: beta "
                         "max diff %.3g, scale max diff %.3g",
                         sr["beta"]["max_difference"],
                         sr["scale"]["max_difference"])
                run_block["probe_lines_per_node"] = probe_lines_per_node(real)
                sn = run_block["probe_lines_per_node"]
                log.info("   _fit_lines per node: %d nodes out of %d change line "
                         "when their own rows are permuted; pairs with zero scale "
                         "%d of %d (%.1f%%)",
                         sn["nodes_with_line_that_changes"], sn["examined_nodes"],
                         sn["pairs_with_scale_of_zero_reference"],
                         sn["total_pairs"], 100 * sn["zero_scale_fraction"])
                cp = sn["worst_case"]
                if cp.get("node"):
                    log.info("      worst: %s on %s, beta %.6g against %.6g, "
                             "constant column %s, digits lost %s",
                             cp["node"], cp["pair"], cp["original_order_beta"],
                             cp["permuted_order_beta"],
                             cp["column_j_is_constant"],
                             cp["lost_decimal_digits"])
                run_block["zero_scale_probe"] = probe_zero_scale()
                sz = run_block["zero_scale_probe"]
                log.info("   _score with zero scale: %+.0f against %+.0f, "
                         "jump %.0f, for a difference of 1e-15",
                         sz["with_zero_scale_e_difference_+1e-15"],
                         sz["with_zero_scale_e_difference_-1e-15"], sz["jump"])

            report["prove"].append(run_block)

    # ---- overall verdict ----
    all_verdicts = [b["verdict"] for p in report["prove"]
                    for b in p["renames"].values()]
    # The two questions are kept separate. "Renaming" are the modes that change the NAMES; "order" is the mode that shuffles the ROWS and touches no name. A single number for both would say something wrong: the task asks for the difference after the RENAMING, and the order one is a different defect to be reported separately.
    def _worst(modes, field_name):
        values = [b.get("scores", {}).get(m, {}).get(field_name, 0)
                  for p in report["prove"] for b in p["renames"].values()
                  if b.get("mode") in modes for m in a.models]
        return max(values) if values else 0
    renaming_modes = tuple(x for x in MODES if x != "order")
    diff_max = _worst(renaming_modes, "max_difference")
    rows_different = _worst(renaming_modes, "different_rows")
    diff_max_order = _worst(("order",), "max_difference")
    rows_different_order = _worst(("order",), "different_rows")
    # The number that decides: how much the culprit's RANK moves.
    rank_jump = 0.0
    rank_details = []
    for p in report["prove"]:
        for et, b in p["renames"].items():
            if b.get("mode") == "order":
                continue
            for m, c in (b.get("cells") or {}).items():
                v = (c.get("different_fields") or {}).get("target_rank")
                if not v:
                    continue
                try:
                    jump = abs(float(v["a"]) - float(v["b"]))
                except (TypeError, ValueError):
                    continue
                rank_details.append(
                    {"check": f"{p['protocol']}/{p['run']}/{et}",
                     "model": m, "rank_before": v["a"], "rank_after": v["b"]})
                rank_jump = max(rank_jump, jump)
    unseen_ok = all(r.get("passes") for p in report["prove"]
                    for r in p["node_never_seen"].values())
    if any(v == "NON invariante" for v in all_verdicts):
        overall = "NON invariante"
    elif all(v == "identical" for v in all_verdicts) and all_verdicts:
        overall = "identical"
    elif all_verdicts:
        overall = "invariant"
    else:
        overall = "no check run"
    gaps = [n.get("min_gap_in_standings", 0.0)
            for p in report["prove"] for b in p["renames"].values()
            for n in (b.get("per_node") or {}).values()
            if n.get("min_gap_in_standings")]
    min_gap = min(gaps) if gaps else 0.0
    report["verdict"] = overall
    report["score_max_difference"] = diff_max
    report["max_different_rows"] = rows_different
    report["row_order_score_max_difference"] = diff_max_order
    report["row_order_max_different_rows"] = rows_different_order
    report["max_jump_of_rank_of_target"] = rank_jump
    report["ranks_of_changed_target"] = rank_details
    report["node_never_seen_passes"] = unseen_ok
    # The tolerance is worth something only if it is FAR below the smallest gap separating two nodes in the ranking: below that a difference cannot change the order of any pair.
    report["min_gap_between_two_nodes_in_standings"] = min_gap
    report["orders_of_magnitude_below_gap"] = (
        round(float(np.log10(min_gap / RELATIVE_TOLERANCE)), 1)
        if min_gap > 0 else None)

    log.info("")
    log.info("=" * 74)
    log.info("OVERALL VERDICT: %s", overall)
    log.info("  RENAMING: maximum difference between scores before and after %.3g, "
             "on %d rows", diff_max, rows_different)
    log.info("  RENAMING: maximum jump of the target's rank %.0f positions "
             "(%d cells change it)", rank_jump, len(rank_details))
    log.info("  ROW ORDER: maximum difference %.3g on %d rows",
             diff_max_order, rows_different_order)
    log.info("  never-seen node: %s", "passes" if unseen_ok else "does NOT pass")
    if min_gap and min_gap < RELATIVE_TOLERANCE:
        log.info("  WARNING: the minimum gap between two nodes in the ranking is "
                 "%.3g, that is TIGHTER than the tolerance %.3g: there are nodes "
                 "tied in practice, and two of them can swap for nothing. This is "
                 "why inversions are counted only between nodes separated by more "
                 "than the tolerance.", min_gap, RELATIVE_TOLERANCE)
    else:
        log.info("  minimum gap between two nodes in the ranking: %.3g, that is %s "
                 "orders of magnitude above the tolerance", min_gap,
                 report["orders_of_magnitude_below_gap"])
    log.info("=" * 74)

    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
        f = a.out / "invariance_check.json"
        f.write_text(json.dumps(report, indent=1, ensure_ascii=False,
                                default=str))
        log.info("report in %s", f)
    return 0 if overall != "NON invariante" else 2


if __name__ == "__main__":
    raise SystemExit(main())
