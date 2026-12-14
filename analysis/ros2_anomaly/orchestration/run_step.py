#!/usr/bin/env python3
"""run_step.py: the wrapper of the two Step executors.

WHY IT EXISTS.
The plan generates 530 cells of the `step` arm, and the two Step executors cannot run them as they are: for `median_mad_band` the `executor` field of the cell contains a sentence and not a path ("ros2_anomaly/pipeline/evaluate_step.py, SENZA leve: serve un involucro", the executor has no levers and needs a wrapper), and for `zscore` the arguments would be an empty list, so argparse exits with 2 and the cell dies. Declaring those cells not launchable would declare a failure without repairing it: this file is the repair.

THE CHOICE IS THE CATALOGUE'S: the model catalogue declares it above the Step arm, in the blocking warning. None of the three executors has a hyperparameter lever: `valuta_l1.py` reads the specification from the constructor DEFAULTS with `inspect` (lines 65-71) and then ASSERTS it; `voting_ensemble.py` accepts only paths and `--phases`. The two roads are "(a) a new lever on the command line of valuta_l1.py, or (b) an orchestrator wrapper that instantiates L1StatGateDetector with its arguments and redoes the counts, importing the package. (b) does not touch the repository and for this reason it is the one to prefer". This file is (b).

WHAT IT IMPORTS AND WHAT IT DOES NOT COPY.
The material, the columns, the cut of the baselines, the labels and the metric come from the two real executors and from the repository, imported:

    evaluate_step.ALLOW            the 22 columns (allowlist of the remeasure + r_*)
    evaluate_step.SPLIT_BASELINE   the cut at 52 of the frozen remeasure
    evaluate_step.WINDOW_S         the 10 s window
    evaluate_step.K_GATING/N_MIN   the specification read by introspection
    evaluate_step.load_aggregated  the loading (it is `broken_correlation.data`)
    evaluate_step.build_matrix     the windows x cells matrix
    evaluate_step.labels           the labels from the `time_range_seconds` of the meta
    evaluate_step.select           the frozen corr / creep taxonomy
    evaluation.vus_pr.vus_pr       the metric
    detectors.step.series_detector.L1StatGateDetector
    detectors.step.baselines.make_detector      zscore, spot, adwin
    detectors.step.baselines.ensemble.VOTING_RULES, make_threshold_rule

What this file writes by itself is the LOOP: which runs are judged, with which reference, with which detector arguments. That is exactly the three pieces the two executors do not expose.

THE THREE HOLES OF THE EXECUTORS, MEASURED, THAT THIS FILE CLOSES.

1. THE PROTOCOL IS HARD-WIRED TO P0. `valuta_l1.py:214` and `voting_ensemble.py:210` read `dataset / "P0" / run_id / "meta.json"`. A cell on P1 or P3 would run on P0 and write "P0" in the column. Measured on the three meta.json of the same run of C2_robot: the protocols differ ONLY by `baseline_session`, that is by the reference (`__pre` of the run on P0, block baseline on P1, `sessions/pool_robot` on P3), and the protocol folder contains only `meta.json`. So here the meta is read from the folder of the protocol the cell declares, and the real protocol ends up in every row.

2. THE FOLDS DO NOT EXIST AS A LEVER. Neither executor has `--judged-fold`: they judge all the runs their taxonomy selects. Measured on C2_robot: `valuta_l1.seleziona(ds, False)` takes 33 runs out of 57, and the screening plan asks for 9 runs in 3 boots. Without the lever the cell would run on 33 runs including the sealed ones, that is the fold written in the row would not act. Here the runs are taken from the dataset's `folds.json` filtering on the cell's boots, and the requested count and the count read end up in the counters: if they do not coincide the cell is FAILED.

   AND THE RUNS ARE NOT FILTERED WITH THE SCRIPT'S TAXONOMY. `valuta_l1` selects only the five `corr_*` types plus `cpu_creep`: on C2_robot that is 33 runs out of 57, and of the 9 runs the screening asks for it would take 5. The other 4 are not discarded for a reason of method, they are outside a list of `anomaly_type` names written for an earlier L1 table. Here ALL the runs of the requested boots are judged, and the family of the frozen taxonomy stays as a column, so the comparison with the old tables is still possible and nothing disappears silently.

3. THE DEFAULT DATASET. `voting_ensemble.py:291` has `--ds-overt` with default `REPO / "experiments/dataset"`, which reads the JULY data. Here no path has a default: the dataset is passed in full, it is checked that it exists, and every folder that is opened is recorded and compared with the declared root. A folder outside ends up in `read_roots_outside_dataset` and the condition rejects the cell.

THE THINGS FOR WHICH A LEVER DOES NOT EXIST, SAID AND NOT WORKED AROUND.

  `sota_regola_intervallo.moltiplicatore`: the 3.0 is a literal hard-wired in three places of `spot.py` (:87 fallback for n<50, :98 fallback for sparse tail, :114 fallback inside the tail branch, where it multiplies sigma and not the range). It is not a constructor argument, checked on the signature: `SPOTDetector(q, initial_threshold_quantile)`. So a cell with `multiplier` other than 3.0 is NOT launched and says why. It is the same thing the model catalogue prescribes under that entry: "until the lever exists, this entry runs with the single column moltiplicatore=3.0 and the other nine cells are declared NOT RUNNABLE, they are not skipped silently".

  `l1_regola_k.persistenza` beyond 1: in the package persistence is `max_violations_per_series`, which counts the flagged samples INSIDE a window (`detector.py:676`: `is_clean = violations <= max_violations`). In the offline representation every series has ONE sample per window, so a value greater than zero would make every series never flaggable: in the package that lever does not exist for this data. `median_mad_band_k_series` is not a class of the package, it is the campaign's decision rule (model catalogue: "it is not a class: it is the rule 'at least K cells out of band'"), and its unit is the window, declared by `valuta_l1` itself: "Persistence = 1 window". So here `persistence` is CONSECUTIVE windows, and it is written in every row as `unit_persistence=windows`.

  `training_folds` and `calibration_fold`: the Step arm trains nothing and calibrates no threshold on other boots. The band is estimated on the reference the run's protocol declares, and the threshold of the K rule is a grid value, not a calibrated quantile. The two lists are recorded as INERT with the reason, instead of being accepted as if they acted. On P3 the reference is `sessions/pool_robot`, that is "union: long sessions + block baselines" (read from the manifest): it is a reference that crosses the blocks, including the baselines of the judged blocks, and every row carries it as `reference_crosses_i_blocks=true`. It is not a threshold calibrated on the judged run, and it is a fact to be read next to the number.

  `seed`: all six Step entries are `stochastic: false` with `seeds: [0]`, and the five detectors are deterministic (`voting_ensemble` writes `mm_determinism.csv` on purpose). The seed is recorded and declared inert. A seed other than 0 or None makes the cell fail, instead of letting one believe it changed something.

THE SCORE, ONE ONLY FOR ALL SIX.
The per-window score is the number of (node, metric) cells flagged by the detector, and for the ensemble it is the number of votes: it is the convention of `l1_multimetodo.configurazioni`, and it is needed because the comparison between our band detector and the three from the literature must run "on the same continuous score, hence a fair comparison". A different score per entry would measure the score.

OUTPUT in `--out`:
  step_per_run.csv     one row per judged run
  false_alarms_step.csv       one row per baseline of the judged blocks
  step_per_cell.csv   the mean fraction of flagged cells, per run
  outcome.json           the cell's fields, the inert or lever-less hyperparameters, and `condition_counters` that conditions.py reads
  meter_scores.npz   ONLY with the placeholder `__meter="v2"`: the per-window scalar of the pool runs (training boots) and of the judged ones, edges removed. The scalar is the ratio to the detector's threshold computed before predict, as count plus fraction (n_above + 0.999 * mean of clip(r, 0, 1)), and the number of votes for the ensemble: >= k reproduces the decision of the cell. Without the placeholder nothing changes.

The strings written into these files (column names, values, notes, the reasons of the refusals in outcome.json) are the output of the cell.

Usage (campaign_dir is the configured campaign folder, see configs/paths.example.toml):
  python -m ros2_anomaly.orchestration.run_step \\
      --dataset <campaign_dir>/datasets/C2_robot \\
      --protocol P0 --model median_mad_band \\
      --judged-fold boot_1790687248 boot_1790866526 boot_1791355091 \\
      --judged-run 9 --hyper k_gating=3.0 n_min_samples=20 \\
      --out <output_folder>/<signature>
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

# The thread limits must be set before numpy is imported, so they stay at module level.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# The two real executors and the repository: imported, not copied.
from ros2_anomaly.pipeline import evaluate_step as L1                                          # noqa: E402
from ros2_anomaly.evaluation.vus_pr import vus_pr                           # noqa: E402
from ros2_anomaly.detectors.step.baselines import make_detector                 # noqa: E402
from ros2_anomaly.detectors.step.baselines.ensemble import VOTING_RULES, make_threshold_rule  # noqa: E402
from ros2_anomaly.detectors.step.series_detector import L1StatGateDetector  # noqa: E402

# From 1 to 2, for the columns and for the trace below.
WRAPPER_VERSION = 2

# THE STEP COLUMNS, WITHOUT io_write_kbs.
# evaluate_step.ALLOW is 22 columns (the 16 of the remeasure plus the six r_*) and among these there is io_write_kbs,
# which lights up only in the probes and betrays the culprit (V10 of the contract): a detector that looks at it sees
# the injector, not the fault. It is removed
# HERE, inside the wrapper, and not in evaluate_step, which is frozen and gives the numbers of the old tables. The
# d30_* are not in ALLOW: the check below verifies it instead of assuming it.
FORBIDDEN_COLUMNS = ("io_write_kbs",)
ALLOW = tuple(c for c in L1.ALLOW if c not in FORBIDDEN_COLUMNS
              and not str(c).startswith("d30_"))
if len(ALLOW) != len(L1.ALLOW) - 1:
    raise ImportError(
        f"evaluate_step.ALLOW changed: {len(L1.ALLOW)} columns, and removing "
        f"{FORBIDDEN_COLUMNS} leaves {len(ALLOW)} instead of "
        f"{len(L1.ALLOW) - 1}. The Step does not run on columns that nobody has "
        "recounted")
# With BENCH_SET equal to one of the wider column sets (detectors/broken_correlation/column_sets.py) the Step reads that
# set plus the six ratios, without io_write_kbs and d30_*, the same rule as scheduler.resolve_metrics for the Broken
# Correlation. With BENCH_SET=v1_launch (the launch), v1, v2 or without the variable ALLOW stays the one above.
COLUMN_SET = os.environ.get("BENCH_SET", "")
if COLUMN_SET and COLUMN_SET not in ("v1", "v2", "v1_launch"):
    from ros2_anomaly.detectors.broken_correlation import column_sets as _CS  # noqa: E402
    if COLUMN_SET not in _CS.column_sets():
        raise ImportError(f"BENCH_SET={COLUMN_SET!r} is not a known column set ({sorted(_CS.column_sets())})")
    ALLOW = tuple(dict.fromkeys(c for c in tuple(_CS.column_sets()[COLUMN_SET]) + tuple(L1.R_COLS)
                                if c not in FORBIDDEN_COLUMNS and not str(c).startswith("d30_")))

# The placeholder that `plan.py:1799` puts on the TEST cells: the choice of the hyperparameters is made by validation,
# so a test cell does not have hyperparameters of its own yet. Running it as it was produced error rows with outcome
# `ok` (`fold_thresholds.SEGNAPOSTO_SCELTA`, and the comment in `worker.run_broken_correlation`). Here the cell is not
# launched.
CHOICE_PLACEHOLDER = "__chosen_on_validation__"

# THE METER (meter contract). The placeholder arrives as `--hyper __meter="v2"` (the scheduler passes all the
# hyperparameters) and is removed BEFORE sorting the levers, so it is not an unknown hyperparameter and does not reach
# the constructor. Without the placeholder none of the meter lines runs. With the placeholder: edges removed after the
# renumbering, the pool
# pass on the runs of the training boots, and the per-window scalar in `<out>/meter_scores.npz`.
METER_KEY = "__meter"
METER_VERSIONS = ("v2",)
METER_FILE = "meter_scores.npz"

# THE CEILING OF THE RATIO TO THE THRESHOLD. A series with MAD zero and no floor has half-width zero, and
# every deviation flags it: the ratio is infinite. event_metrics.py (alarms, :98) treats every non-finite value as
# -inf, that is the most anomalous window would never alarm, and the CUSUM would read it as zero. A finite and large
# value is then written: the order among the windows under the ceiling stays, and so does the ">= 1" of the cell's
# decision, because the ceiling is above 1. The scalar written is count plus fraction (window_scalar), where the ratio
# enters only clipped at 1; the ceiling stays on the internal matrix and does not reach the file.
MAX_RATIO = 1.0e6

# For the vote the scalar is the number of votes and the decision of the cell is "votes >= m". The thresholds are
# read from ensemble.VOTING_RULES (any 1, majority 2, strict 3, unanimous = all four) and `threshold` is k_threshold:
# they serve only the reproduction check.
MIN_VOTES = {"any": 1, "majority": 2, "strict": 3, "unanimous": 4, "all": 4}

# The four detectors of the ensemble, in the order of `l1_multimetodo.QUATTRO`.
FOUR = ("l1", "zscore", "spot", "adwin")

# --------------------------------------------------------------------------
# THE SIX CATALOGUE ENTRIES, AND WHAT THEY REALLY CORRESPOND TO.
#
# `model` in the cell is an `id` of the catalogue, and an id must be unique across all the arms: for this reason the
# literature floors are called `zscore`, `adaptive_window`, `peaks_over_threshold_interval_rule`. The names
# `make_detector` knows
# are the bare ones (`detectors/step/baselines/__init__`: zscore, zscore_robust, spot, adwin, l1, median_mad_band). The
# prefix is stripped HERE, in one place only, as for the name-free arm.
#
# `levers` are the arguments that really reach a constructor or the decision rule. Everything the cell carries that is
# not here is refused by name: a hyperparameter ignored silently makes two cells with two signatures and one number.
# --------------------------------------------------------------------------
#
# `to_builder` says whether the cell's levers go to the detector's constructor or to the decision rule. Where they
# belong to the rule, the detector runs with the FROZEN BAND of the specification: `median_mad_band_k_series` "is
# computed on the
# cells out of band already produced" (source_cost of the catalogue), so the band is not one of its degrees of freedom,
# and in the ensemble the `l1` member is the frozen band of `evaluate_step`, not the moving buffer.
#
# These entries are written into outcome.json: `translated_executor` names the executors by the path of the frozen
# launch (in the package, ros2_anomaly.pipeline.evaluate_step and step_multi_method).
ENTRIES: dict[str, dict] = {
    "median_mad_band": {
        "detector": "median_mad_band",
        "translated_executor": "experiments/pipeline/evaluate_l1.py",
        "levers": ("estimator", "k_gating", "transform", "absolute_floor_gating",
                 "n_min_samples", "ring_buffer_capacity",
                 "exclude_flagged_from_buffer", "freeze_buffer"),
        "to_builder": True,
        "rule": "at_least_one_cell",
    },
    "median_mad_band_k_series": {
        "detector": "median_mad_band",
        "translated_executor": "experiments/pipeline/evaluate_l1.py",
        "levers": ("k_cells", "persistence"),
        "to_builder": False,
        "rule": "k_cells_with_persistence",
    },
    "voting_ensemble": {
        "detector": "four_set",
        "translated_executor": "experiments/pipeline/voting_ensemble.py",
        "levers": ("voting_rule", "k_threshold"),
        "to_builder": False,
        "rule": "vote",
    },
    "zscore": {
        "detector": "zscore",
        "translated_executor": "experiments/pipeline/voting_ensemble.py",
        "levers": ("k_threshold", "use_robust"),
        "to_builder": True,
        "rule": "at_least_one_cell",
    },
    "peaks_over_threshold_interval_rule": {
        "detector": "spot",
        "translated_executor": "experiments/pipeline/voting_ensemble.py",
        "levers": ("q", "initial_threshold_quantile"),
        "without_lever": {
            "multiplier": (
                "the 3.0 is a literal hard-wired in three places of spot.py (:87, "
                ":98, :114) and it is not an argument of the constructor, checked "
                "on the signature SPOTDetector(q, initial_threshold_quantile). "
                "Only the value 3.0 is admitted, and the other cells are declared "
                "not runnable instead of running with 3 pretending the requested "
                "value (model catalogue, entry peaks_over_threshold_interval_rule)"),
        },
        "without_admitted_lever": {"multiplier": (3.0, 3)},
        "to_builder": True,
        "rule": "at_least_one_cell",
    },
    "adaptive_window": {
        "detector": "adwin",
        "translated_executor": "experiments/pipeline/voting_ensemble.py",
        "levers": ("delta",),
        "to_builder": True,
        "rule": "at_least_one_cell",
    },
}

# The sentinel that says "this detector runs with the frozen band of the specification": the buffer capacity is
# decided per series, on the length of the reference, and for this reason it cannot live in a fixed dictionary.
FROZEN_BAND = "__frozen_band__"


def frozen_band(n_ref: int) -> dict:
    """The frozen specification of `evaluate_step`, as constructor arguments.

    `valuta_l1:65-71` reads `k_gating`, `n_min_samples`, `estimator`, `transform` and `absolute_floor_gating` from the signature of `L1StatGateDetector` with `inspect` and then ASSERTS them: here the same values read from there are reused, not a second copy written by hand.

    THE BUFFER CAPACITY IS THE ONLY THING THAT IS RAISED, AND THE REASON IS SAID. The band of `evaluate_step.l1_bands` is median and MAD over the WHOLE reference; the per-series detector keeps a circular buffer of 500 samples, so on a longer reference it would use the last 500 and it would not be the same band. On C2_robot it bites on P3: the reference `sessions/pool_robot` has 2,970 windows, measured just now, against 233 on P0 and 90 on P1. The capacity is raised to the number of reference windows ONLY here, where the band must reproduce that of the frozen executor, and never on the `median_mad_band` entry, where `ring_buffer_capacity` is a declared value of the cell (`fixed`: 500, with the reason that the internal default of the code is 2,000 and the two diverge).
    """
    return dict(estimator=L1.ESTIMATOR, k_gating=L1.K_GATING,
                transform=L1.TRANSFORM, absolute_floor_gating=L1.FLOOR,
                n_min_samples=L1.N_MIN, freeze_buffer=True,
                exclude_flagged_from_buffer=True,
                ring_buffer_capacity=max(500, int(n_ref)))


# The table name of the interval rule. It is not written SPOT: the extreme-value branch needs 251 reference windows
# with quantile 0.98 and here the measured maximum is 233, so the fallback always runs, and attributing the result of
# our fallback to a method from the literature is a mistake of substance. `conditions.check_table_name` enforces it.
TABLE_NAME = {"peaks_over_threshold_interval_rule": "interval_rule"}


class Refusal(Exception):
    """The cell cannot be built. It is not a number, it is a failure.

    It is raised BEFORE opening any data, so the cell does not leave half an output around: a folder with three rows and a missing outcome.json is the way in which a downstream reader takes the first file it finds and approves. The message goes into outcome.json.
    """


# ==========================================================================
# the register of the opened folders
# ==========================================================================
class Reader:
    """Records every folder that is opened and compares it with the root.

    WHY. "A cell that runs on the wrong dataset produces a plausible number, and that is the worst fault of all" (engine design, trap 2), and the real case is `--ds-overt` which without an argument reads July. Here passing the path is not enough: what was opened is recorded, and the internal condition compares the declared with the read. A check that leaves no trace cannot be verified by anyone.
    """

    def __init__(self, root: Path):
        self.root = root.resolve()
        # The screening copy of a dataset is made of LINKS to the originals (P0, sessions, manifest.json, folds.json;
        # only P1 is a real copy). Resolved, they fall into datasets/<ds>, and the check would reject all five Step
        # cells for "folders read outside". The targets of the links that are DIRECT CHILDREN of the declared root are
        # the declared dataset; every other folder, including the original P1 that the screening does not link, stays
        # outside.
        self.roots = [self.root] + sorted(
            {c.resolve() for c in Path(root).iterdir() if c.is_symlink()})
        self.opened: list[str] = []
        self.outside: list[str] = []
        # The paths AS THEY WERE ASKED FOR, without resolving the links. The protocol read is derived from here: from
        # the resolved ones, P0 (a link) would fall outside the root and no protocol would be read on C1 P0.
        self.requested: list[str] = []

    def inside(self, p: Path) -> Path:
        q = Path(p).resolve()
        self.opened.append(str(q))
        self.requested.append(os.path.abspath(str(p)))
        if not any(q == r or r in q.parents for r in self.roots):
            self.outside.append(str(q))
        return q

    def session(self, dataset_root: Path, relative: str) -> Path:
        q = self.inside(dataset_root / relative)
        if not q.is_dir():
            raise Refusal(f"session declared in the meta and missing on disk: {q}")
        return q


# ==========================================================================
# hyperparameters
# ==========================================================================
def read_hyper(pairs: list[str]) -> dict:
    """`key=value` with the value in JSON, and a non-JSON value is a string.

    The scheduler passes the hyperparameters this way to the name-free arm too: one form for both arms, and the type arrives whole instead of becoming the string `"true"`.
    """
    out: dict = {}
    for c in pairs or ():
        if "=" not in c:
            raise Refusal(f"hyperparameter without '=': {c!r}")
        k, _, v = c.partition("=")
        k = k.strip()
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


def sort_hyper(entry: dict, model: str, hyper: dict) -> tuple[dict, dict, list]:
    """Splits the hyperparameters into: real levers, lever-less, and inert.

    It refuses by name what is neither a lever nor a declared lever-less one. A hyperparameter ignored silently produces two cells with two different signatures and the same number, which is the fault the name-free arm has already paid for (note in the scheduler).
    """
    if CHOICE_PLACEHOLDER in hyper:
        raise Refusal(
            f"the cell carries the placeholder {CHOICE_PLACEHOLDER!r}: it is a TEST "
            "cell and its hyperparameters will be chosen by the validation. "
            "Running it now would mean choosing on the test")
    levers = set(entry["levers"])
    without = dict(entry.get("without_lever") or {})
    admitted = dict(entry.get("without_admitted_lever") or {})
    good, blocking = {}, {}
    from ros2_anomaly.orchestration.launch import perimeter  # noqa: PLC0415
    for k, v in perimeter.hyperparameter_items(model, hyper):
        if k in levers:
            good[k] = v
        elif k in without:
            if v in admitted.get(k, ()):
                blocking[k] = None          # the only admitted value: kept quiet
            else:
                raise Refusal(
                    f"{model}: the hyperparameter {k}={v!r} has no lever. "
                    + without[k])
        else:
            raise Refusal(
                f"{model}: unknown hyperparameter {k}={v!r}. The levers of "
                f"this entry are {sorted(levers)}: a hyperparameter ignored "
                "silently makes two cells with two signatures and a single number")
    inert = inert_of(model, good)
    return good, blocking, inert


def inert_of(model: str, levers: dict) -> list[dict]:
    """Which levers, in THIS configuration, change nothing.

    WHY IT IS WRITTEN. Two cells that differ by an inert lever give the same number with two different signatures, and whoever reads the table believes they are looking at two measurements. Read from the package source, not inferred:

      `series_detector.py:251` skips the readiness rule when `freeze_buffer` is true, so with a frozen buffer `n_min_samples` does not decide readiness (it stays only as the support threshold of the reference, which here is applied separately and acts);
      `:262` admits into the buffer only with a non-frozen buffer, so with a frozen buffer `exclude_flagged_from_buffer` and `ring_buffer_capacity` touch nothing;
      `spot.py:90-97` counts five strict exceedances above the quantile: below the window threshold it falls back and `q` does not enter the count.
    """
    out = []
    if model in ("median_mad_band",) and levers.get("freeze_buffer") is True:
        for k in ("exclude_flagged_from_buffer", "ring_buffer_capacity"):
            if k in levers:
                out.append({"lever": k, "why":
                            "with a frozen buffer no sample enters the "
                            "buffer (series_detector.py:262)"})
    if model == "voting_ensemble" and str(levers.get("voting_rule")) != "threshold":
        pass        # k_threshold always acts: it is the K per cell, not the vote
    return out


# ==========================================================================
# material: which runs, and with which reference
# ==========================================================================
def which_runs(ds: Path, protocol: str, judged: list[str],
               reader: Reader) -> tuple[list[dict], dict]:
    """The runs of the requested boots, from `folds.json`, not from the taxonomy.

    `folds.json` is the dataset's declaration of which run belongs to which boot, and it is the same file that `train_all.load_folds` reads. The frozen taxonomy of `evaluate_step.select` stays as a COLUMN (`family`), because it serves to compare with the old tables, and not as a filter, because it would exclude 4 of the 9 requested runs without a reason of method.
    """
    man = json.loads(reader.inside(ds / "manifest.json").read_text())
    folds = json.loads(reader.inside(ds / "folds.json").read_text())
    unknown = [b for b in judged if b not in folds]
    if unknown:
        raise Refusal(
            f"boots requested and missing from folds.json: {unknown}. The "
            f"boots of the dataset are {sorted(folds)}")
    corr, creep = L1.select(ds, False)
    family = {r["run_id"]: "corr" for r in corr}
    family.update({r["run_id"]: "creep" for r in creep})
    out = []
    for boot in judged:
        for rid in sorted(folds[boot]):
            info = (man.get("runs") or {}).get(rid)
            if info is None:
                raise Refusal(
                    f"the run {rid} is in folds.json and not in the manifest: the "
                    "dataset contradicts itself and the cell is not built")
            folder = ds / protocol / rid
            if not folder.is_dir():
                # The long clean runs are P0 only
                if protocol == "P1" and info.get("long_clean"):
                    continue
                raise Refusal(
                    f"the run {rid} has no folder on the protocol "
                    f"{protocol}: {folder}")
            out.append(dict(
                run_id=rid, fold=boot, block=rid.split("__")[0],
                type=info.get("anomaly_type") or "",
                route=info.get("route") or "",
                target_name=info.get("target_name") or info.get("target") or "",
                family=family.get(rid, "outside_taxonomy_evaluate_l1"),
                first_window_id=info.get("first_window_id"),
            ))
    return out, man


def drop_edges(df: pd.DataFrame, session_name: str) -> tuple[pd.DataFrame, dict]:
    """Meter: away with the first and the last window of the session.

    On the long format of `load_aggregated`, AFTER its renumbering, and without renumbering again: the `window_id`s stay those of the labels (evaluate_step.labels, :87). For a `__pre` session only the first is removed, because its last one is a cut and not an edge (contract, point 1). It also returns the two extremes, for the contiguity check.
    """
    name = Path(str(session_name)).name
    if df.empty:
        return df, dict(session=name, first=None, last=None, removed=[])
    w = df["window_id"].astype(int)
    first, last = int(w.min()), int(w.max())
    removed = [first] if name.endswith("__pre") else sorted({first, last})
    return (df[~w.isin(removed)].reset_index(drop=True),
            dict(session=name, first=first, last=last, removed=removed))


def block_baseline(run_id: str, boot_baselines) -> str:
    """The baseline of the run's BLOCK, inside its boot.

    The same rule as fold_thresholds.block_baseline (:1547), which is the session that fold_thresholds.py scores in the P0 pseudo-run: the block from the name with protocol.blocks_in_name (never by substring, V13); if the block has no baseline of its own and the boot has only one, that one; otherwise none. Copied and not imported because fold_thresholds.py brings with it the Broken Correlation harness, which the Step does not use.
    """
    from ros2_anomaly.orchestration import protocol
    blocks = set(protocol.blocks_in_name(run_id))
    own = [b for b in boot_baselines
           if blocks & set(protocol.blocks_in_name(b))]
    if len(own) == 1:
        return own[0]
    if not own and len(boot_baselines) == 1:
        return boot_baselines[0]
    return ""


def material(ds: Path, protocol: str, rid: str,
             reader: Reader, edges: bool = False, n_pre: int | None = None):
    """Reference and test of a run, with the meta of the REQUESTED protocol.

    Here lies the difference with the two executors: they open `dataset/"P0"/run/meta.json` whatever protocol the cell has. The protocol changes only `baseline_session`, that is the reference, and reading it from the wrong folder is the way to produce a P0 number under the P1 label.

    With `edges` (only with the meter placeholder) the edge windows of reference and test are removed before building the matrices, and the fifth element says what was removed. Without, the fifth is empty and the rest is as before.

    THE P0 HOLD-OUT (meter contract, point 1b): with the meter, when the reference is a `__pre`, only its first 60% is kept, that is the windows with window_id < ceil(0.6 * n_pre_windows) of the manifest, after removing the first. The rest of the `__pre` is out-of-sample clean data for event_metrics.py, which reads it in the `__test` (the `__test` stays whole).
    """
    mp = reader.inside(ds / protocol / rid / "meta.json")
    if not mp.is_file():
        raise Refusal(f"meta.json missing: {mp}")
    meta = json.loads(mp.read_text())
    # The reference of the cell, on P1. The key is the full name of the module in sys.modules:
    # the module is there only if the launch cell imported it (worker.run_launch on P1).
    if "ros2_anomaly.orchestration.launch.p1_reference" in sys.modules:
        meta = sys.modules["ros2_anomaly.orchestration.launch.p1_reference"].apply(meta, ds, protocol, rid)
    ref = reader.session(ds, meta["baseline_session"])
    test = reader.session(ds, meta["input_session"])
    # The wrapper's ALLOW, without io_write_kbs.
    if not edges:
        m_ref = L1.build_matrix(L1.load_aggregated(ref, ALLOW))
        m_te = L1.build_matrix(L1.load_aggregated(test, ALLOW))
        return m_ref, m_te, meta, meta["baseline_session"], {}
    d_ref, b_ref = drop_edges(L1.load_aggregated(ref, ALLOW),
                              meta["baseline_session"])
    if Path(str(meta["baseline_session"])).name.endswith("__pre"):
        if n_pre is None:
            raise Refusal(f"the run {rid} has no n_pre_windows in the manifest: "
                          "the P0 hold-out cannot be cut")
        limit = int(math.ceil(0.6 * int(n_pre)))
        d_ref = d_ref[d_ref["window_id"].astype(int) < limit].reset_index(drop=True)
        b_ref.update(holdout_limit=limit, n_pre_windows=int(n_pre),
                     kept_windows=int(d_ref["window_id"].nunique()))
    d_te, b_te = drop_edges(L1.load_aggregated(test, ALLOW),
                            meta["input_session"])
    m_ref = L1.build_matrix(d_ref)
    m_te = L1.build_matrix(d_te)
    return m_ref, m_te, meta, meta["baseline_session"], dict(
        reference=b_ref, test=b_te)


# ==========================================================================
# the per-cell count, one detector per series
# ==========================================================================
def _create(name: str, levers: dict):
    """A new detector for every series, with the cell's levers.

    New per series and not reused: `fit` fills the buffer and `predict` updates it, so reusing an object across two series would mix the references. It is the same discipline as the dirty count of the multi-method Step pipeline.
    """
    if name == "median_mad_band":
        return L1StatGateDetector(**levers)
    return make_detector(name, **levers)


# ==========================================================================
# Meter: the ratio to the threshold, per (series, window)
# ==========================================================================
# It is computed BEFORE `predict`, because `predict` updates the state (the buffer of the moving band, the ADWIN
# window). The package is not touched (changing it would change code_md5 of all the cells): the detector's attributes
# are read and its own arithmetic is redone, in the same order, and the real `predict` decides. If ratio and
# decision do not agree on ">= 1" (an exact tie, or a rounding) the cell aligns with the decision and the disagreement
# is COUNTED, not hidden. NaN means "this cell in this window is not judged": the band still accumulating, the
# logarithm of a non-positive value, a reference without a centre. In those cases `predict` always returns false.

def _band_ratio(det, v: float, cache: dict) -> float:
    """|x' - centre| / half-width, with the bounds of series_detector.py:157-209.

    It redoes the steps of `predict` (:236-261): transformation, readiness rule with a moving buffer, `_estimator_bounds`, `_apply_floor`. With a frozen buffer the bounds never change and are computed once per series.
    """
    t, ok = det._apply_transform(v)
    if not ok:
        return float("nan")
    if not det.freeze_buffer and len(det._buffer) < det.n_min_samples:
        return float("nan")
    if det.freeze_buffer and "limits" in cache:
        lim = cache["limits"]
    else:
        lim = det._estimator_bounds()
        if lim is not None:
            lim = det._apply_floor(*lim)
        if det.freeze_buffer:
            cache["limits"] = lim
    if lim is None:
        return float("nan")
    lo, hi = lim
    centre, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
    dev = abs(t - centre)
    if half > 0:
        return dev / half
    return float("inf") if dev > 0 else 0.0


def _zscore_ratio(det, v: float) -> float:
    """|z| / k, with z as in zscore.py:57."""
    if det._center is None or det._scale is None:
        return float("nan")
    z = (float(v) - det._center) / det._scale
    k = float(det.k_threshold)
    if k > 0:
        return abs(z) / k
    return float("inf") if abs(z) > k else 0.0


def _spot_ratio(det, v: float, median: float) -> float:
    """(x - median of the reference) / (zq - median), upper tail as in spot.py:121."""
    if det.zq is None:
        return float("nan")
    d = float(det.zq) - median
    if d > 0:
        return (float(v) - median) / d
    return float("inf") if float(v) > det.zq else 0.0


def _adwin_ratio(det, v: float) -> float:
    """The maximum over all cuts of |mu1 - mu0| / eps_cut, as in adwin.py:67-121.

    On the window that `predict` will test: the current values plus the new one, with the history cap. The variance is summed in Python, in the same order as the package; the cuts are vectorised with the same element-wise operations.
    """
    vals = det._values + [float(v)]
    if len(vals) > det._max_history:
        vals = vals[1:]
    n = len(vals)
    if n < 10:
        return float("nan")
    prefix = [0.0]
    for x in vals:
        prefix.append(prefix[-1] + x)
    total = prefix[-1]
    mean_full = total / n
    var_full = sum((x - mean_full) ** 2 for x in vals) / max(1, n - 1)
    delta_prime = det.delta / max(1, n)
    log_term = math.log(2.0 / max(delta_prime, 1e-300))
    stride = max(1, n // 32)
    split = np.arange(stride, n - stride, stride)
    if split.size == 0:
        return 0.0
    pre = np.asarray(prefix)[split]
    n0 = split.astype(float)
    n1 = (n - split).astype(float)
    mean0 = pre / n0
    mean1 = (total - pre) / n1
    m = 1.0 / (1.0 / n0 + 1.0 / n1)
    eps = np.sqrt(2.0 / m * var_full * log_term) + (2.0 / (3.0 * m)) * log_term
    return float(np.max(np.abs(mean1 - mean0) / eps))


def _reconcile(r: float, flagged: bool) -> tuple[float, int, int]:
    """Aligns the ratio with the real decision on ">= 1" and applies the ceiling.

    The third element says whether the disagreement was FAR from the edge (beyond 1e-9 from 1, or a NaN on a flagged cell): that would be a mistake of the arithmetic redone here. The near ones are the exact ties: the package flags with the strict inequality (x > bound), the contract reads ">= 1", and an integer value exactly on the band's bound (even MAD, k 1.5) gives ratio exactly 1 without being flagged.
    """
    disc = far = 0
    if flagged and not (r >= 1.0):
        far = int(not (abs(r - 1.0) <= 1e-9))
        r, disc = 1.0, 1
    elif not flagged and r >= 1.0:
        far = int(not (abs(r - 1.0) <= 1e-9))
        r, disc = float(np.nextafter(1.0, 0.0)), 1
    if r > MAX_RATIO:
        r = MAX_RATIO
    return r, disc, far


def window_scalar(R: np.ndarray) -> np.ndarray:
    """Count plus fraction, per row over the judged cells.

    score = n_above + 0.999 * mean over the series of clip(ratio, 0, 1), with n_above the number of series with ratio >= 1, that is the count on which the cell decides (n_dirty, after the reconciliation it is the same number). The fraction lies in [0, 1): it breaks the ties between windows with the same count without ever crossing a unit, so "score >= k" is exactly "at least k flagged series". The clip at zero from below serves the interval rule, where the ratio is negative below the median: a negative fraction would make a window with one flagged series go below 1. Series with MAD zero count 1 when they fire and do not saturate the window (the maximum and the k-th maximum, with the ceiling, sit at the ceiling in 49-100% of the windows). NaN where no cell is judged.
    """
    fin = np.isfinite(R)
    n_fin = fin.sum(axis=1)
    above = (np.where(fin, R, -np.inf) >= 1.0).sum(axis=1).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.where(fin, np.clip(R, 0.0, 1.0), 0.0).sum(axis=1) / n_fin
    s = above + 0.999 * frac
    s[n_fin == 0] = np.nan
    return s


def count_all(m_ref, m_te, names, levers_per_name, min_support,
              scale: bool = False, per_member: bool = False) -> dict:
    """The same count for several detectors, with ONE single loop over the series.

    One loop per detector would redo four times the cut of the columns and the fit of the reference. The result is the same, the cost is a quarter.

    With `scale` (only with the meter placeholder, and only for the entries with a single detector) the windows x cells matrix of the ratio to the threshold, `ratio`, is also filled, and the disagreements between ratio and decision are counted. Without, the loop is the one of before.

    With `per_member` (only with the meter and only for the vote) the same ratio is filled for EVERY member of the ensemble, `member_ratios`, because the node of the vote is named with the agreeing voters. The ratio is read BEFORE predict and does not touch the detector's state: the counts, and hence the votes, stay those of the cell. With `scale` or `per_member` it also returns `node_of_column`.
    """
    V = m_ref.values.to_numpy(dtype=float)
    P = m_ref.presence.to_numpy(dtype=bool)
    cols = list(m_ref.values.columns)
    judged = P.sum(axis=0) >= int(min_support)
    Vt = m_te.values.reindex(columns=cols).to_numpy(dtype=float)
    Pt = m_te.presence.reindex(columns=cols, fill_value=False).to_numpy(dtype=bool)
    wid = np.asarray(m_te.values.index, dtype=int)
    obs = Pt & np.isfinite(np.where(Pt, Vt, np.nan)) & judged[None, :]
    n_dirty = {n: np.zeros(len(wid), dtype=int) for n in names}
    evaluated = 0
    not_observed = 0
    branch = {"tail": 0, "few_fallback": 0, "sparse_tail_fallback": 0}
    # The ratio matrix, only with the meter
    if scale and len(names) != 1:
        raise Refusal("the ratio to the threshold is computed for a single "
                      f"detector, here there are {names}: for the vote the scalar is "
                      "the number of votes")
    R = np.full((len(wid), len(cols)), np.nan) if scale else None
    # One ratio matrix per member, only for the vote
    if per_member and scale:
        raise Refusal("per_member and scale together: the ratio per member belongs "
                      "to the vote, the single one to the detectors alone")
    Rm = ({n: np.full((len(wid), len(cols)), np.nan) for n in names}
          if per_member else None)
    disagreements = far = 0
    for j in np.flatnonzero(judged):
        rok = P[:, j] & np.isfinite(V[:, j])
        ref = V[rok, j]
        rows = np.flatnonzero(obs[:, j])
        if ref.size == 0 or rows.size == 0:
            not_observed += 1
            continue
        evaluated += 1
        vals = Vt[rows, j]
        for n in names:
            spec = levers_per_name.get(n, {})
            if spec == FROZEN_BAND:
                spec = frozen_band(ref.size)
            det = _create(n, spec)
            det.fit(ref.tolist())
            if n == "spot":
                # The detector's STATE is read instead of redoing its count: `u` stays None only in the branch of the
                # few windows, and `_n_excesses < 5` is the branch of the sparse tail, which is the one that really
                # fires and that the repository's counter did not count.
                if getattr(det, "u", None) is None:
                    branch["few_fallback"] += 1
                elif int(getattr(det, "_n_excesses", 0)) < 5:
                    branch["sparse_tail_fallback"] += 1
                else:
                    branch["tail"] += 1
            boot = n_dirty[n]
            if R is None and Rm is None:
                for i, v in zip(rows, vals):
                    if det.predict(float(v)):
                        boot[i] += 1
                continue
            # For the vote the matrix is the member's
            Rn = R if R is not None else Rm[n]
            # Ratio BEFORE predict, then the real decision
            cache: dict = {}
            median = float(np.median(ref)) if n == "spot" else 0.0
            for i, v in zip(rows, vals):
                fv = float(v)
                # The `l1` member of the vote is the frozen band
                if n in ("median_mad_band", "l1"):
                    r = _band_ratio(det, fv, cache)
                elif n == "zscore":
                    r = _zscore_ratio(det, fv)
                elif n == "spot":
                    r = _spot_ratio(det, fv, median)
                elif n == "adwin":
                    r = _adwin_ratio(det, fv)
                else:
                    raise Refusal(f"ratio to the threshold not written for {n!r}")
                flagged = bool(det.predict(fv))
                if flagged:
                    boot[i] += 1
                Rn[i, j], d, lo = _reconcile(r, flagged)
                disagreements += d
                far += lo
    out = dict(wid=wid, n_dirty=n_dirty, n_obs=obs.sum(axis=1).astype(int),
               evaluated_cells=evaluated,
               cells_without_band=int((~judged).sum()),
               cells_not_observed=not_observed,
               reference_cells=len(cols),
               reference_windows=int(V.shape[0]),
               interval_rule_branches=branch)
    if R is not None:
        out.update(ratio=R, ratio_discrepancies=int(disagreements),
                   far_discrepancies=int(far))
    if Rm is not None:
        out.update(member_ratios=Rm, ratio_discrepancies=int(disagreements),
                   far_discrepancies=int(far))
    if R is not None or Rm is not None:
        # The node of every column, in the order of the columns
        out["node_of_column"] = (m_ref.series_meta["node_name"]
                                  .reindex(cols).astype(str).to_numpy())
    return out


# ==========================================================================
# from the count to the decision
# ==========================================================================
def decision(res: dict, model: str, levers: dict) -> tuple[np.ndarray, np.ndarray]:
    """(continuous score, binary decision) per window.

    The score is the number of flagged cells, and for the ensemble the number of votes: one convention for all six entries, so the comparison between the band detector and the three from the literature is not a comparison between two different scores.
    """
    rule = ENTRIES[model]["rule"]
    nd = res["n_dirty"]                 # always a dictionary by name
    if rule == "at_least_one_cell":
        c = nd[ENTRIES[model]["detector"]]
        return c.astype(float), (c >= 1).astype(int)
    if rule == "k_cells_with_persistence":
        c = nd["median_mad_band"]
        k = int(levers.get("k_cells", 1))
        p = int(levers.get("persistence", 1))
        return c.astype(float), window_persistence((c >= k).astype(int), p)
    if rule == "vote":
        k = int(levers.get("k_threshold", 5))
        votes = np.stack([(nd[n] >= k).astype(int) for n in FOUR], axis=1)
        name = str(levers.get("voting_rule", "majority"))
        vote_rule = resolve_vote(name, k)
        dec = np.array([vote_rule(list(votes[i])) for i in range(votes.shape[0])],
                       dtype=int)
        return votes.sum(axis=1).astype(float), dec
    raise Refusal(f"unknown decision rule: {rule!r}")


def resolve_vote(name: str, k_threshold: int):
    """The grid name becomes a rule of `ensemble.py`, or the cell falls.

    MEASURED on the real keys: `VOTING_RULES` has `any`, `majority`, `strict`, `unanimous`. The catalogue grid writes `[majority, any, all, threshold]`, and two of those names are not keys:

      `all`        is `unanimous`, that is the sum of the votes equal to the number of voters: the translation is exact and it is DECLARED, because the column must say which function decided;
      `threshold`  is `make_threshold_rule(min_votes)`, and the number of votes required is the cell's `k_threshold`.

    `configs/models.yaml` asks for this check in writing: "the admitted values of voting_rule must be checked in ensemble.py before the launch".
    """
    if name in VOTING_RULES:
        return VOTING_RULES[name]
    if name == "all":
        return VOTING_RULES["unanimous"]
    if name == "threshold":
        return make_threshold_rule(int(k_threshold))
    raise Refusal(
        f"voting_rule={name!r} is not a rule of ensemble.py. The real keys "
        f"are {sorted(VOTING_RULES)}, plus 'all' (= unanimous) and "
        f"'threshold' (= make_threshold_rule(k_threshold))")


def translated_vote_name(name: str) -> str:
    return {"all": "unanimous (the name in the grid is 'all')",
            "threshold": "make_threshold_rule(k_threshold)"}.get(name, name)


def window_persistence(above: np.ndarray, p: int) -> np.ndarray:
    """Alarm only after `p` consecutive windows above the threshold.

    The unit is the window and not the sample inside the window: in the package persistence is `max_violations_per_series`, which counts the flagged samples INSIDE a window, and in the offline representation every series has one sample per window, so at p greater than zero no series would ever be flaggable. The unit in windows is the one `evaluate_step` declares of itself: "Persistence = 1 window".
    """
    p = max(1, int(p))
    if p == 1:
        return above.astype(int)
    out = np.zeros(len(above), dtype=int)
    runs = 0
    for i, s in enumerate(above):
        runs = runs + 1 if s else 0
        out[i] = 1 if runs >= p else 0
    return out


# ==========================================================================
# Meter: the per-window scalar and its file
# ==========================================================================
def meter_scalar(res: dict, model: str, levers: dict,
                 dec: np.ndarray) -> tuple[np.ndarray, dict]:
    """The scalar on which the entry decides, before the threshold.

    at_least_one_cell   the maximum over the series of the ratio to the threshold;
    k_cells            the k-th maximum (persistence is NOT in the scalar: the persistence rules are applied by event_metrics.py);
    voto               the number of votes of the four members.

    The second element is the reproduction check: the decision of the cell before persistence against "scalar >= threshold", window by window.
    """
    rule = ENTRIES[model]["rule"]
    nd = res["n_dirty"]
    if rule == "vote":
        k = int(levers.get("k_threshold", 5))
        votes = np.stack([(nd[n] >= k).astype(int) for n in FOUR], axis=1)
        s = votes.sum(axis=1).astype(float)
        name = str(levers.get("voting_rule", "majority"))
        m = k if name == "threshold" else MIN_VOTES[name]
        today = np.asarray(dec, dtype=int) == 1
        new = s >= m
        return s, dict(threshold_of_scalar=float(m), windows=int(len(s)),
                       discordant_windows=int((today != new).sum()),
                       cells_discordant_before_reconciliation=0,
                       cells_discordant_far_from_edge=0)
    k = int(levers.get("k_cells", 1)) if rule == "k_cells_with_persistence" else 1
    s = window_scalar(res["ratio"])
    c = nd[ENTRIES[model]["detector"]]
    today = c >= k
    new = np.where(np.isfinite(s), s, -np.inf) >= float(k)
    # the count inside the scalar must be the cell's one
    n_above = (np.where(np.isfinite(res["ratio"]), res["ratio"], -np.inf)
               >= 1.0).sum(axis=1)
    return s, dict(threshold_of_scalar=float(k), windows=int(len(s)),
                   different_count_windows=int((n_above != c).sum()),
                   discordant_windows=int((today != new).sum()),
                   windows_nan=int((~np.isfinite(s)).sum()),
                   cells_discordant_before_reconciliation=int(
                       res.get("ratio_discrepancies", 0)),
                   cells_discordant_far_from_edge=int(
                       res.get("far_discrepancies", 0)))


# Attribution rule, section 1: next to the scalar, which does not change, the file carries `nodes` and `node_score`.
ATTRIBUTION_VERSION = "attribution_20261026 v1"


def _per_node(Rs: list, node_of_column: np.ndarray):
    """Count, sum of the clipped ratio and judged cells per node.

    `Rs` are windows x columns matrices of the reconciled ratio (>= 1 means "flagged", like the real decision). Returns (sorted node names, three windows x nodes matrices for every R: cells >= 1, sum of clip(R, 0, 1) over the finite cells, finite cells).
    """
    names, inv = np.unique(np.asarray(node_of_column, dtype=str),
                           return_inverse=True)
    G = np.zeros((len(inv), len(names)))
    G[np.arange(len(inv)), inv] = 1.0
    out = []
    for R in Rs:
        fin = np.isfinite(R)
        above = (np.where(fin, R, -np.inf) >= 1.0).astype(float)
        clipped = np.where(fin, np.clip(R, 0.0, 1.0), 0.0)
        out.append((above @ G, clipped @ G, fin.astype(float) @ G))
    return [str(x) for x in names], out


def step_node_scores(res: dict, model: str, levers: dict):
    """The per-window node score, before the threshold.

    Single detector (band, k rule, the three from the literature): the EXACT decomposition of the scalar of `window_scalar` over the nodes,
        node = n_above of the node + 0.999 * sum over the node's series of clip(r, 0, 1) / judged series of the window,
    so the sum over the nodes is the window score. The fraction of a node is below 1, so the order is by number of series above the threshold and, for equal number, by sum of the normalised deviations clipped at 1.

    Vote of the four (the paper's rule, pre-registration V1): "the node with more exceeding series among the agreeing voters, for equal number the larger sum of the normalised deviations". The per-node vote matrix is not in the count of the cell and is rebuilt from the voters: in the window the agreeing voters are the members that vote (at least k_threshold flagged cells); if nobody votes they are all four (agreeing on no), so the clean data also has an order of the nodes. The score has the same shape as the single detector, with count and sum taken over the agreeing voters:
        node = sum over the agreeing voters of the node's flagged series + 0.999 * sum of the node's clip(r, 0, 1) over those voters / judged cells of those voters in the window.
    A series flagged by three voters counts three. NaN where the node has no judged cell (in the agreeing voters) or the window none. Returns (names, windows x nodes float64 matrix), or (None, None) if the ratio is not there.
    """
    rule = ENTRIES[model]["rule"]
    node_col = res.get("node_of_column")
    if node_col is None:
        return None, None
    if rule == "vote":
        Rm = res.get("member_ratios")
        if Rm is None:
            return None, None
        k = int(levers.get("k_threshold", 5))
        nd = res["n_dirty"]
        names, parts = _per_node([Rm[n] for n in FOUR], node_col)
        votes = np.stack([(nd[n] >= k) for n in FOUR], axis=1)
        nobody = ~votes.any(axis=1)
        weights = np.where(nobody[:, None], True, votes).astype(float)
        count = sum(weights[:, [q]] * parts[q][0] for q in range(len(FOUR)))
        total = sum(weights[:, [q]] * parts[q][1] for q in range(len(FOUR)))
        cells = sum(weights[:, [q]] * parts[q][2] for q in range(len(FOUR)))
    else:
        R = res.get("ratio")
        if R is None:
            return None, None
        names, parts = _per_node([R], node_col)
        count, total, cells = parts[0]
    n_fin = cells.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        s = count + 0.999 * total / n_fin
    s[(cells == 0) | (n_fin == 0)] = np.nan
    return names, s


def node_sentence(model: str, levers: dict) -> str:
    """The `node_score` sentence of the file's info."""
    if ENTRIES[model]["rule"] == "vote":
        return ("vote of the four, rule of the paper: sum over the agreeing "
                "voters (members with at least k_threshold="
                f"{int(levers.get('k_threshold', 5))} flagged cells in the "
                "window; all four if nobody votes) of the flagged series of the "
                "node, plus 0.999 * sum of the clip(ratio to the "
                "threshold, 0, 1) of the node over those voters divided by the judged "
                "cells of those voters in the window (ties are broken "
                "by the normalised deviations); NaN where the node has no judged "
                "cells. It is not a decomposition of the scalar (the number "
                "of votes)")
    return ("exact decomposition of the scalar over the nodes: series of the node with "
            "ratio >= 1 plus 0.999 * sum over the series of the node of "
            "clip(ratio, 0, 1) divided by the judged series of the window; "
            "the sum over the nodes is the window score; NaN where the node "
            "has no judged series. The series with MAD zero (ceiling of the ratio) "
            "count 1 when they fire: a node with many still metrics can "
            "rise by count")


def scalar_sentence(model: str, levers: dict) -> str:
    """The `scalar` sentence of the file's info (contract, point 3)."""
    rule = ENTRIES[model]["rule"]
    det = ENTRIES[model]["detector"]
    if rule == "vote":
        return ("number of votes per window of the four members (l1 with frozen "
                "band, zscore, spot, adwin), one vote if the member flags "
                f"at least k_threshold={int(levers.get('k_threshold', 5))} cells; "
                "the decision of the cell is votes >= the threshold of voting_rule="
                f"{levers.get('voting_rule', 'majority')}")
    what = {
        "median_mad_band": "|x' - centre| / half-width of the band (bounds of "
                        "_estimator_bounds plus _apply_floor, in the transformed "
                        "space)",
        "zscore": "|z| / k_threshold",
        "spot": "(x - median of the reference) / (zq - median of the reference)",
        "adwin": "maximum over the cuts of |mu1 - mu0| / eps_cut, on the window "
                 "that predict tests",
    }[det]
    k = int(levers.get("k_cells", 1)) if rule == "k_cells_with_persistence" else 1
    return ("score = n_above + 0.999 * mean over the judged series of "
            "clip(r, 0, 1), with r the ratio to the threshold " + what + ", "
            "computed before predict, and n_above the number of series with "
            f"r >= 1 (the count on which the cell decides); score >= {k} "
            "reproduces the decision of the cell before persistence; NaN where "
            "no series is judged")


def write_meter_scores(path: Path, blocks: list[dict], info: dict) -> int:
    """The contract's file, written atomically (point 3).

    A temporary with the pid in the same folder and then `os.replace`; `np.savez` is given an open handle, because with a name it would add `.npz`.
    """
    def join(key, dtype):
        if not blocks:
            return np.array([], dtype=dtype)
        return np.concatenate([np.asarray(b[key], dtype=dtype) for b in blocks])

    run = np.array([b["run"] for b in blocks for _ in range(len(b["wid"]))],
                   dtype=str)
    role = np.array([b["role"] for b in blocks for _ in range(len(b["wid"]))],
                    dtype=str)
    wid = join("wid", np.int64)
    score = join("score", np.float64)
    # `nodes` (str, the sorted union) and `node_score` (float32, rows x nodes, NaN where the node is not
    # there or is not judged)
    names = sorted({n for b in blocks for n in (b.get("nodes") or ())})
    col = {n: j for j, n in enumerate(names)}
    pn = np.full((len(wid), len(names)), np.nan, dtype=np.float32)
    i0 = 0
    for b in blocks:
        rows = len(b["wid"])
        if b.get("nodes"):
            m = np.asarray(b["pn"], dtype=np.float64)
            if m.shape != (rows, len(b["nodes"])):
                raise Refusal(f"ATTRIBUTION: {b['run']} {b['role']}: matrix "
                              f"{m.shape} against {rows} rows")
            pn[i0:i0 + rows, [col[n] for n in b["nodes"]]] = m.astype(np.float32)
        i0 += rows
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, run=run, role=role, window_id=wid, score=score,
                            nodes=np.asarray(names, dtype=str), node_score=pn,
                            info=np.array(json.dumps(info, ensure_ascii=False)))
    os.replace(tmp, path)
    return int(len(wid))


# ==========================================================================
def run_row(r: dict, res: dict, y: np.ndarray, score: np.ndarray,
            dec: np.ndarray, protocol: str, reference: str,
            model: str) -> dict:
    wid = res["wid"]
    n = len(wid)
    pos = np.flatnonzero(y == 1)
    onset = int(pos[0]) if pos.size else -1
    end = int(pos[-1]) if pos.size else -1
    inside = np.zeros(n, bool)
    if onset >= 0:
        inside[onset:end + 1] = True
    pre = np.arange(n) < onset if onset >= 0 else np.ones(n, bool)
    idx = np.flatnonzero((dec == 1) & inside)
    w_det = int(idx[0]) if idx.size else -1
    n_all = int(dec.sum())
    n_inside = int(dec[inside].sum())
    v = (float(vus_pr(np.asarray(score, dtype=float), y))
         if 0 < y.sum() < n else float("nan"))
    return dict(
        model=model, name_in_table=TABLE_NAME.get(model, model),
        protocol=protocol, reference=reference,
        run_id=r["run_id"], fold=r["fold"], block=r["block"],
        type=r["type"], route=r["route"], target_name=r["target_name"],
        family_evaluate_l1=r["family"],
        n_windows=n, n_segment_windows=int(y.sum()),
        prevalence=round(float(y.mean()), 4) if n else "",
        vus_pr=round(v, 4) if np.isfinite(v) else "",
        detected=int(w_det >= 0),
        latency_s=((wid[w_det] - wid[onset]) * L1.WINDOW_S
                   if w_det >= 0 and onset >= 0 else ""),
        n_alarms=n_all, n_alarms_inside=n_inside,
        alarm_precision=(round(n_inside / n_all, 4) if n_all else ""),
        windows_preonset=int(pre.sum()),
        preonset_flagged=int(dec[pre].sum()),
        fraction_preonset=(round(float(dec[pre].mean()), 4)
                           if pre.sum() else ""),
        evaluated_cells=res["evaluated_cells"],
        cells_without_band=res["cells_without_band"],
        cells_not_observed=res["cells_not_observed"],
        reference_cells=res["reference_cells"],
        reference_windows=res["reference_windows"],
        first_window_id=r.get("first_window_id"),
    )


# ==========================================================================

def _dataset_location(text: str) -> Path:
    """The folder named by --dataset, read like every other location of the launch (perimeter.location)."""
    from ros2_anomaly.orchestration.launch import perimeter  # noqa: PLC0415
    return perimeter.location(text)

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=_dataset_location, required=True,
                    help="the dataset: a full path or a location of the launch configuration (campaign:<relative>, "
                         "repo:<relative>); no default")
    ap.add_argument("--protocol", required=True,
                    help="P0, P1, P3...: the folder the meta is read from")
    ap.add_argument("--model", required=True, help="the catalogue id")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--judged-folds", nargs="*", default=[])
    ap.add_argument("--excluded-fold", nargs="*", default=[])
    ap.add_argument("--training-folds", nargs="*", default=[],
                    help="INERT on the Step without the meter placeholder; "
                         "with __meter it is the pool")
    ap.add_argument("--calibration-fold", nargs="*", default=[],
                    help="INERT on the Step: recorded, it does not act")
    ap.add_argument("--judged-runs", type=int, default=None,
                    help="how many runs the plan declares: it is compared")
    ap.add_argument("--seed", default=None)
    ap.add_argument("--hyper", nargs="*", default=[],
                    help="key=value with the value in JSON")
    ap.add_argument("--run-limit", type=int, default=0,
                    help="for tests only: 0 means all")
    args = ap.parse_args(argv)

    t0 = time.time()
    out = args.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    outcome: dict = {
        "wrapper": "run_step.py", "version": WRAPPER_VERSION,
        "model": args.model,
        "dataset_declared": str(args.dataset.expanduser().resolve()),
        "declared_protocol": args.protocol,
        "requested_judged_fold": list(args.judged_folds),
        "judged_runs_requested": args.judged_runs,
    }

    def write(state: str, reason: str = "") -> None:
        outcome["state"] = state
        if reason:
            outcome["reason"] = reason
        outcome["duration_s"] = round(time.time() - t0, 2)
        (out / "outcome.json").write_text(json.dumps(outcome, indent=2,
                                                   ensure_ascii=False))

    try:
        ds = args.dataset.expanduser().resolve()
        if not ds.is_dir():
            raise Refusal(f"dataset missing: {ds}")
        if not (ds / args.protocol).is_dir():
            raise Refusal(
                f"protocol missing in the dataset: {ds / args.protocol}. The "
                f"protocols of this dataset are "
                f"{sorted(p.name for p in ds.iterdir() if p.is_dir() and p.name.startswith('P'))}")
        entry = ENTRIES.get(args.model)
        if entry is None:
            raise Refusal(
                f"model {args.model!r} is not an entry of the Step. The entries "
                f"with an executor are {sorted(ENTRIES)}. `mahalanobis_published_package` "
                "is outside the perimeter by declaration of the catalogue "
                "(cardinality 0: the package has no src/ and the model it "
                "implements is already in the campaign as mahalanobis_node_ledoit_wolf and maha_window)")
        if not args.judged_folds:
            raise Refusal(
                "the cell does not declare judged_folds: without the judged "
                "boots the wrapper would run on all the runs of the dataset, "
                "sealed ones included, and the fold written in the row would "
                "not act")
        seed = args.seed
        if seed not in (None, "", "None", "0", 0, "deterministic"):
            raise Refusal(
                f"seed={seed!r}: all six entries of the Step are "
                "`stochastic: false` with `seeds: [0]` and the five detectors "
                "are deterministic. A different seed changes nothing and "
                "letting it pass would make people believe the opposite")

        # The meter placeholder is removed BEFORE sorting the levers, so it does not reach the constructor
        # and is not an unknown hyperparameter. Without the placeholder `meter` is None and nothing changes.
        cell_hyper = read_hyper(args.hyper)
        meter = cell_hyper.pop(METER_KEY, None)
        if meter is not None and meter not in METER_VERSIONS:
            raise Refusal(
                f"{METER_KEY}={meter!r}: the versions of the meter that this "
                f"wrapper can write are {list(METER_VERSIONS)}")
        levers, blocking, inert = sort_hyper(entry, args.model, cell_hyper)
        # THE NAME OF THE VOTING RULE IS RESOLVED BEFORE OPENING ANY DATA. Inside `decision` it would be too late: the
        # cell would already have read nine runs and left half an output on disk, and a folder with three rows and a
        # missing outcome.json is exactly what makes a downstream reader approve by absence.
        if "voting_rule" in levers:
            resolve_vote(str(levers["voting_rule"]),
                         int(levers.get("k_threshold", 5)))
        outcome.update(
            translated_executor=entry["translated_executor"],
            detector=entry["detector"], rule=entry["rule"],
            passed_levers=levers,
            hyperparameters_without_lever_to_value_admitted=sorted(blocking),
            inert_hyperparameters=inert,
            inert_training_fold=list(args.training_folds),
            inert_calibration_fold=list(args.calibration_fold),
            inert_seed=seed,
            fold_inertia_reason=(
                "the Step arm trains nothing and calibrates no threshold on other "
                "boots: the band is estimated on the reference that the "
                "protocol of the run declares, and the threshold of the K rule is "
                "a grid value"),
            score=("number of flagged cells per window; for the ensemble "
                       "the number of votes (convention of "
                       "voting_ensemble.configurations)"),
        )
        if meter:
            # With the meter training_folds ACTS, it is the pool.
            outcome.pop("inert_training_fold", None)
            outcome.pop("fold_inertia_reason", None)
            outcome.update(
                calibration_pool_folds=list(args.training_folds),
                fold_reason=(
                    "with the meter placeholder training_folds is the calibration "
                    "pool: its non-sham runs are fitted as the "
                    "protocol of the cell says and their __test is scored; the "
                    "threshold is calibrated downstream by the meter. calibration_fold stays "
                    "inert"))

        # THE MINIMUM SUPPORT OF THE REFERENCE. For `median_mad_band` it is the cell's lever, because it is its
        # hyperparameter. For the other five entries it is `evaluate_step.N_MIN`, that is the 20 read by introspection
        # from the constructor: it is the convention with which the old tables are measured, and changing it secretly
        # would make the numbers not comparable.
        if args.model == "median_mad_band":
            n_min = int(levers.get("n_min_samples", L1.N_MIN))
            n_min_source = "hyperparameter of the cell"
        else:
            n_min = int(L1.N_MIN)
            n_min_source = "evaluate_l1.N_MIN, read by introspection (20)"
        outcome.update(reference_min_support=n_min,
                       source_min_support=n_min_source)

        reader = Reader(ds)
        run, man = which_runs(ds, args.protocol, list(args.judged_folds),
                              reader)
        if args.run_limit:
            run = run[: int(args.run_limit)]
        if not run:
            raise Refusal(
                f"no run in the boots {list(args.judged_folds)}: "
                "the judged set is empty and the cell is not a number")

        # Meter: THE POOL. The non-fake runs of the training boots, from the same folds.json as the
        # judged ones. A training boot absent from this dataset's folds.json (on C2_robot boot_1790176137, measured on
        # It is in the split and has no runs here) has nothing to score: it is recorded, it does not stop
        # the cell.
        calibration_pool: list[dict] = []
        meter_info: dict = {}
        if meter:
            overlapping = sorted(set(args.training_folds)
                                 & set(args.judged_folds))
            if overlapping:
                raise Refusal(
                    f"boots both of training and judged: "
                    f"{overlapping}. The pool would calibrate on the judged runs")
            ds_folds = json.loads(reader.inside(ds / "folds.json").read_text())
            train_here = [b for b in args.training_folds if b in ds_folds]
            train_absent = [b for b in args.training_folds
                            if b not in ds_folds]
            if train_here:
                calibration_pool, _ = which_runs(ds, args.protocol, train_here, reader)
            fakes = [r["run_id"] for r in calibration_pool
                     if ((man.get("runs") or {}).get(r["run_id"]) or {}).get("sham")]
            calibration_pool = [r for r in calibration_pool if r["run_id"] not in set(fakes)]
            if args.run_limit:
                calibration_pool = calibration_pool[: int(args.run_limit)]
            if not calibration_pool:
                raise Refusal(
                    "with the meter placeholder the pool is needed, and in the "
                    f"training boots {list(args.training_folds)} "
                    "there is no non-sham run: the meter would have nothing "
                    "to calibrate on")
            meter_info.update(training_boots_without_runs=train_absent,
                              sham_runs_excluded_from_calibration_pool=fakes)
            # ADDITION TO THE METER CONTRACT (point 3): on P0 the out-of-sample clean data is the
            # baseline of the run's block, because the __pre ends where the injection starts. The baselines of every
            # boot are read from the protocol, as fold_thresholds.py does.
            from ros2_anomaly.orchestration import protocol
            reader.inside(ds / "manifest.json")
            meter_bench = protocol.load_boots(ds)
            baselines_of_boot = {a.name: tuple(a.baseline)
                                 for a in meter_bench.boots}
            # an old file of this signature must not survive a cell that then fails: event_metrics.py would read it
            # as good
            old = out / METER_FILE
            if old.exists():
                old.unlink()
        entry_rule = entry["rule"]
        scale = bool(meter) and entry_rule != "vote"
        # For the vote the per-member ratio, only with the meter
        per_member = bool(meter) and entry_rule == "vote"

        # WHO RECEIVES THE LEVERS. The ensemble cell carries the levers of the VOTE, not of the four members: the
        # members run at their specification, and `l1` is the frozen band of `evaluate_step`, not the moving buffer
        # (which in the frozen file is a fifth separate detector, `l1_mobile`). The K-rule cell carries the levers of
        # the RULE, and the band is the frozen one, because the catalogue declares that the rule "is computed on the
        # cells out of band already produced".
        if entry["detector"] == "four_set":
            names = list(FOUR)
            levers_per_name = {"l1": FROZEN_BAND, "zscore": {},
                               "spot": {}, "adwin": {}}
        elif entry["to_builder"]:
            names = [entry["detector"]]
            levers_per_name = {entry["detector"]: levers}
        else:
            names = [entry["detector"]]
            levers_per_name = {entry["detector"]: FROZEN_BAND}
        outcome["levers_to_builder"] = bool(entry["to_builder"])
        outcome["specification_of_detector"] = {
            n: ("frozen band of evaluate_l1 (estimator "
                f"{L1.ESTIMATOR}, k {L1.K_GATING}, transform {L1.TRANSFORM}, "
                f"floor {L1.FLOOR}, n_min {L1.N_MIN}, freeze_buffer True, "
                "ring_buffer_capacity raised to the windows of the reference)"
                if levers_per_name[n] == FROZEN_BAND
                else levers_per_name[n] or "the defaults of the constructor")
            for n in names}

        rows, cells, false_alarms = [], [], []
        branches = {"tail": 0, "few_fallback": 0, "sparse_tail_fallback": 0}
        # THE COUNTERS ARE KEPT PER RUN, NOT ONLY IN TOTAL. A positive total hides the run that judged nothing, and that
        # run enters the mean as if it had said "no alarm": it is the fake zero. The total serves the declared
        # condition, the per-run minimum serves to see the hole.
        evaluated_per_run: list[int] = []
        abstained_per_run: list[int] = []
        references: set[str] = set()
        # The baselines really read for the false alarms, for the trace. They are counted when
        # they are opened, not afterwards from the list of blocks: a missing baseline was not read.
        negatives_read: list[str] = []
        # The blocks of the meter file and the reproduction counts, empty without the placeholder
        blocks: list[dict] = []
        reproduction = {"windows": 0, "discordant_windows": 0,
                        "windows_nan": 0, "different_count_windows": 0,
                        "cells_discordant_before_reconciliation": 0,
                        "cells_discordant_far_from_edge": 0}

        nan_runs: dict[str, str] = {}
        # The attribution checks, in the file's info
        attribution_check = {"node_sum_max_gap": 0.0,
                             "blocks_without_nodes": 0}
        bases_read: set[str] = set()
        calibration_pool_bases: set[str] = set()
        without_base: list[str] = []

        def p0_base(r: dict, role: str, m_ref, meta: dict) -> None:
            """On P0 the block baseline, with the same model.

            The same model means the same fitting on the run's __pre: the fit is redone on the same reference (the detectors are deterministic, the wrapper checks it on the seed) and the baseline is scored from scratch, without the state left by the __test.
            """
            if Path(str(meta["baseline_session"])).name != f"{r['run_id']}__pre":
                return
            name = block_baseline(r["run_id"],
                                  baselines_of_boot.get(r["fold"], ()))
            ses = ds / "sessions" / name if name else None
            if ses is None or not ses.is_dir():
                without_base.append(r["run_id"])
                return
            reader.inside(ses)
            d_b, b_b = drop_edges(L1.load_aggregated(ses, ALLOW), name)
            res_b = count_all(m_ref, L1.build_matrix(d_b), names,
                              levers_per_name, n_min, scale=scale,
                              per_member=per_member)
            _, dec_b = decision(res_b, args.model, levers)
            to_meter(r, role + "_baseline", res_b, dec_b, {"test": b_b})
            (calibration_pool_bases if role == "calibration_pool" else bases_read).add(name)

        def to_meter(r: dict, role: str, res: dict, dec, run_edges: dict):
            """The run's scalar into the file, and the reproduction."""
            s, rep = meter_scalar(res, args.model, levers, dec)
            for k in reproduction:
                reproduction[k] += int(rep.get(k, 0))
            reproduction["threshold_of_scalar"] = rep["threshold_of_scalar"]
            # A run whose reference (the P0 hold-out, up to 24 windows) is not enough for the
            # detector stays in the file with NaN, and the reason goes into the info; the cell goes on
            if len(s) and not np.isfinite(s).any():
                nan_runs[f'{r["run_id"]}|{role}'] = (
                    f"no judged cell: {res['evaluated_cells']} series "
                    f"evaluated out of {res['reference_cells']}, reference of "
                    f"{res['reference_windows']} windows (minimum support "
                    f"{n_min}; P0 hold-out if the reference is a __pre)")
            # The node score, from the same count
            node_names, pn = step_node_scores(res, args.model, levers)
            if node_names is not None and entry_rule != "vote":
                # the decomposition must give back the scalar
                tot = np.nansum(pn, axis=1)
                ok = np.isfinite(s)
                gap = float(np.max(np.abs(tot[ok] - s[ok]))) if ok.any() else 0.0
                attribution_check["node_sum_max_gap"] = max(
                    attribution_check["node_sum_max_gap"], gap)
            if node_names is None:
                attribution_check["blocks_without_nodes"] += 1
            blocks.append(dict(run=r["run_id"], role=role, fold=r["fold"],
                               wid=np.asarray(res["wid"], dtype=np.int64),
                               score=s, edges=run_edges,
                               discordant=rep["discordant_windows"],
                               nodes=node_names, pn=pn))

        for r in run:
            m_ref, m_te, meta, ref_rel, run_edges = material(
                ds, args.protocol, r["run_id"], reader, edges=bool(meter),
                n_pre=((man.get("runs") or {}).get(r["run_id"]) or {}).get(
                    "n_pre_windows") if meter else None)
            references.add(ref_rel)
            res = count_all(m_ref, m_te, names, levers_per_name, n_min,
                            scale=scale, per_member=per_member)
            for k, v in res["interval_rule_branches"].items():
                branches[k] += v
            y = L1.labels(meta, res["wid"])
            score, dec = decision(res, args.model, levers)
            if meter:
                to_meter(r, "judged", res, dec, run_edges)
                p0_base(r, "judged", m_ref, meta)
            rows.append(run_row(r, res, y, score, dec, args.protocol,
                                ref_rel, args.model))
            n_obs = np.maximum(res["n_obs"], 1)
            nd = res["n_dirty"][names[0]]
            cells.append(dict(run_id=r["run_id"], fold=r["fold"],
                              protocol=args.protocol,
                              cell_mean_fraction=round(
                                  float(np.mean(nd / n_obs)), 4),
                              evaluated_cells=res["evaluated_cells"],
                              cells_without_band=res["cells_without_band"]))
            evaluated_per_run.append(int(res["evaluated_cells"]))
            abstained_per_run.append(int(res["cells_without_band"]
                                         + res["cells_not_observed"]))
            print(f"  {r['run_id']} [{time.time() - t0:.0f}s] "
                  f"evaluated {res['evaluated_cells']}", flush=True)

        # Meter: THE POOL PASS. Same fitting as the cell's protocol (P0: the __pre of the run itself; P1: the baseline
        # the meta declares), same edges, the __test is scored. No row in step_per_run.csv: the outcome of the cell
        # stays that of the judged runs.
        calibration_pool_references: set[str] = set()
        calibration_pool_tests: set[str] = set()
        for r in calibration_pool:
            m_ref, m_te, meta, ref_rel, run_edges = material(
                ds, args.protocol, r["run_id"], reader, edges=True,
                n_pre=((man.get("runs") or {}).get(r["run_id"]) or {}).get(
                    "n_pre_windows"))
            calibration_pool_references.add(ref_rel)
            calibration_pool_tests.add(meta["input_session"])
            res = count_all(m_ref, m_te, names, levers_per_name, n_min,
                            scale=scale, per_member=per_member)
            _, dec = decision(res, args.model, levers)
            to_meter(r, "calibration_pool", res, dec, run_edges)
            p0_base(r, "calibration_pool", m_ref, meta)
            print(f"  calibration pool {r['run_id']} [{time.time() - t0:.0f}s] "
                  f"evaluated {res['evaluated_cells']}", flush=True)

        # THE FALSE ALARMS ON THE BASELINES OF THE JUDGED BLOCKS ONLY, with the cut of the frozen remeasure: the first
        # 52 windows are the reference and the rest is evaluated. The cut is inside the baseline itself, so it does not
        # depend on the protocol, and the row says so instead of leaving it to be understood.
        for b in sorted({r["block"] for r in run}):
            ses = ds / "sessions" / f"{b}__baseline"
            if not ses.is_dir():
                false_alarms.append(dict(session=f"{b}__baseline", outcome="absent",
                                         note="baseline of the block missing, "
                                              "declared and not replaced"))
                continue
            reader.inside(ses)
            df = L1.load_aggregated(ses, ALLOW)      # screening
            if meter:
                # Edges on the baseline too, before the cut
                df, _ = drop_edges(df, f"{b}__baseline")
            negatives_read.append(f"{b}__baseline")
            wids = np.asarray(sorted(df["window_id"].unique()), dtype=int)
            if len(wids) <= L1.SPLIT_BASELINE:
                false_alarms.append(dict(session=f"{b}__baseline", outcome="too_short",
                                         n_windows=len(wids),
                                         note=f"fewer than SPLIT_BASELINE={L1.SPLIT_BASELINE} "
                                              "windows: it is not evaluated"))
                continue
            w = wids[L1.SPLIT_BASELINE]
            m_ref = L1.build_matrix(df[df["window_id"] < w])
            m_te = L1.build_matrix(df[df["window_id"] >= w])
            res = count_all(m_ref, m_te, names, levers_per_name, n_min)
            _, dec = decision(res, args.model, levers)
            false_alarms.append(dict(
                session=f"{b}__baseline", outcome="evaluated",
                n_evaluated_windows=len(res["wid"]),
                flagged_windows=int(dec.sum()),
                window_fraction=round(float(dec.mean()), 4),
                evaluated_cells=res["evaluated_cells"],
                cells_without_band=res["cells_without_band"],
                reference_windows=res["reference_windows"],
                note=f"reference: the first {L1.SPLIT_BASELINE} windows "
                     "of the baseline itself, not the protocol"))
            print(f"  {b}__baseline [{time.time() - t0:.0f}s]", flush=True)

        pd.DataFrame(rows).to_csv(out / "step_per_run.csv", index=False)
        pd.DataFrame(cells).to_csv(out / "step_per_cell.csv", index=False)
        pd.DataFrame(false_alarms).to_csv(out / "false_alarms_step.csv", index=False)

        # Meter: THE SCORES FILE. First the two checks that stop the cell: a run outside the pool and
        # the judged ones does not enter the file (contract, point 2), and a run cannot have two roles. Then the
        # contiguity of the window_ids between first+1 and last-1 of the __test, which is counted and written: a hole in
        # the collector is a fact of the data, not a mistake of the wrapper.
        if meter:
            admitted = {"calibration_pool": set(args.training_folds),
                        "judged": set(args.judged_folds),
                        "calibration_pool_baseline": set(args.training_folds),
                        "judged_baseline": set(args.judged_folds)}
            outside_lists = [(b["run"], b["role"], b["fold"]) for b in blocks
                             if b["fold"] not in admitted[b["role"]]]
            if outside_lists:
                raise Refusal(
                    "runs outside the pool and the judged ones that reached the "
                    f"scoring: {outside_lists[:5]}")
            roles_per_run: dict[str, set] = {}
            for b in blocks:
                # the block baseline carries the run's name: the real role is the one without `_base`
                roles_per_run.setdefault(b["run"], set()).add(
                    b["role"].removesuffix("_baseline"))
            doubles = sorted(k for k, v in roles_per_run.items() if len(v) > 1)
            if doubles:
                raise Refusal(f"runs with two roles in the file of the meter: {doubles}")
            non_contiguous = []
            for b in blocks:
                bt = (b["edges"] or {}).get("test") or {}
                if bt.get("first") is None:
                    continue
                expected = np.arange(bt["first"] + 1, bt["last"])
                if not np.array_equal(np.asarray(b["wid"]), expected):
                    missing = np.setdiff1d(expected, b["wid"])
                    non_contiguous.append(dict(
                        run=b["run"], role=b["role"],
                        windows=int(len(b["wid"])), expected=int(len(expected)),
                        missing=[int(x) for x in missing[:10]],
                        foreign=[int(x) for x in np.setdiff1d(b["wid"], expected)[:10]]))
            info = dict(
                signature=out.name, arm="step", model=args.model,
                protocol=args.protocol, seed=args.seed, dataset=str(ds),
                scalar=scalar_sentence(args.model, levers),
                meter=meter, rule=entry_rule, levers=levers,
                cell_persistence=(int(levers.get("persistence", 1))
                                         if entry_rule == "k_cells_with_persistence"
                                         else None),
                persistence_in_scalar=False,
                max_ratio=MAX_RATIO,
                edges=("removed the first and the last window of every session "
                       "after the renumbering of load_aggregated, of the __pre "
                       "only the first"),
                wrapper_version=WRAPPER_VERSION,
                attribution="node",
                node_score=node_sentence(args.model, levers),
                exact_node_score=(entry_rule != "vote"),
                attribution_checks=attribution_check,
                attribution_version=ATTRIBUTION_VERSION,
                p0_holdout=("on P0 the reference is the first 60% of the __pre "
                           "(window_id < ceil(0.6 * n_pre_windows)), first "
                           "window removed; the whole __test, edges removed"),
                run_nan=nan_runs)
            n_rows = write_meter_scores(out / METER_FILE, blocks, info)
            meter_info.update(
                version=meter, file=str(out / METER_FILE), rows=n_rows,
                calibration_pool_runs=[b["run"] for b in blocks if b["role"] == "calibration_pool"],
                scored_block_baselines=sorted(bases_read | calibration_pool_bases),
                judged_runs=[b["run"] for b in blocks
                               if b["role"] == "judged"],
                scalar=info["scalar"], reproduction=dict(reproduction),
                runs_with_discordant_windows=[b["run"] for b in blocks
                                           if b["discordant"]],
                rows_per_role={k: int(sum(len(b["wid"]) for b in blocks
                                            if b["role"] == k))
                                 for k in sorted({b["role"] for b in blocks})},
                p0_runs_without_block_baseline=without_base,
                runs_all_nan=nan_runs,
                non_contiguous_runs=non_contiguous,
                removed_edges={f'{b["run"]}|{b["role"]}': b["edges"]
                             for b in blocks})
            outcome["meter"] = meter_info

        # --------------------------------------------------- the counters
        # They are written ALWAYS, even when they say something bad: the internal condition reads them and decides, and
        # a missing counter does not count as a passed condition.
        read = sorted({str(Path(p).parent if Path(p).name == "meta.json" else p)
                       for p in reader.opened})
        outcome["condition_counters"] = {
            "evaluated_cells": int(sum(evaluated_per_run)),
            "abstained_cells": int(sum(abstained_per_run)),
            "cells_evaluated_per_run": evaluated_per_run,
            "run_without_cells_evaluated": int(sum(1 for v in evaluated_per_run
                                                if v == 0)),
            "dataset_declared": str(ds),
            "dataset_read": str(ds),
            "read_roots_outside_dataset": reader.outside,
            "declared_protocol": args.protocol,
            # From the requested paths, not from the resolved ones (Reader.requested): P0 in the
            # screening copy is a link and resolved it is not under ds
            "read_protocols": sorted({
                Path(p).relative_to(ds).parts[0] for p in reader.requested
                if Path(p).is_relative_to(ds)
                and Path(p).relative_to(ds).parts
                and Path(p).relative_to(ds).parts[0].startswith("P")}),
            "requested_judged_fold": sorted(args.judged_folds),
            "read_judged_fold": sorted({r["fold"] for r in run}),
            "judged_runs_requested": args.judged_runs,
            "judged_runs_read": len(run),
            "judged_runs_list": [r["run_id"] for r in run],
            "applied_run_limit": int(args.run_limit or 0),
            "wrapper": "run_step.py",
            "wrapper_version": WRAPPER_VERSION,
        }
        outcome.update(
            n_run=len(run), open_folders=read[:40],
            n_open_folders=len(reader.opened),
            used_references=sorted(references)[:8],
            reference_crosses_blocks=any("pool" in x
                                                 for x in references),
            interval_rule_branches=branches,
            translated_voting_rule=(translated_vote_name(str(levers["voting_rule"]))
                                  if "voting_rule" in levers else None),
            unit_persistence=("windows" if args.model == "median_mad_band_k_series"
                               else None),
            evaluated_cells=int(sum(evaluated_per_run)),
            abstained_cells=int(sum(abstained_per_run)),
            cells_min_evaluated_per_run=(min(evaluated_per_run)
                                           if evaluated_per_run else 0),
            evaluated_baseline=int(sum(1 for f in false_alarms
                                      if f.get("outcome") == "evaluated")),
            baseline_not_evaluated=[f["session"] for f in false_alarms
                                   if f.get("outcome") != "evaluated"],
        )
        # screening. THE TRACE FOR THE DOWNSTREAM CHECK: what the cell judged and from which sessions it
        # learned, with the bare session names, as the manifest writes them. The worker compares it with the screening
        # split: judged runs inside the boots of judged_fold, fitting inside training or the run's own reference (P0,
        # its __pre), and no sealed, test or reserved boots. The Step calibrates no threshold on other boots (the band
        # is estimated on the run's reference and the threshold of the K rule is a grid value), so calibration_sessions
        # is
        # empty BY DECLARATION, and `calibration` says so. The baselines of the judged blocks, on which the false alarms
        # are
        # counted, are kept apart in sessions_negative: they are the judged boots, not training.
        outcome["trace"] = {
            "judged_runs": [r["run_id"] for r in run],
            "adaptation_sessions": sorted({Path(x).name for x in references}),
            "calibration_sessions": [],
            "sessions_negative": sorted(set(negatives_read)),
            "calibration": ("none: band on the reference of the run, threshold "
                         "of the K rule from the grid"),
            "columns": list(ALLOW),
            "forbidden_columns": list(FORBIDDEN_COLUMNS),
        }
        outcome["condition_counters"]["used_columns"] = len(ALLOW)
        if meter:
            # The pool in the trace. The pool references (training boots) are fitting, their __test are the
            # calibration that event_metrics.py will do downstream.
            outcome["trace"]["adaptation_sessions"] = sorted(
                {Path(x).name for x in references | calibration_pool_references})
            outcome["trace"]["calibration_sessions"] = sorted(
                {Path(x).name for x in calibration_pool_tests} | calibration_pool_bases)
            outcome["trace"]["sessions_negative"] = sorted(
                set(outcome["trace"]["sessions_negative"]) | bases_read)
            outcome["trace"]["calibration"] = (
                "with the meter placeholder: no threshold in the cell; "
                "the meter calibrates it downstream on the after-prefix of the __test of the "
                "pool (training boots)")
            outcome["trace"]["calibration_pool_runs"] = [r["run_id"] for r in calibration_pool]
        write("ok")
        print(f"== run_step: {len(rows)} runs, {len(false_alarms)} baselines, "
              f"{sum(evaluated_per_run)} evaluated cells (minimum per run "
              f"{min(evaluated_per_run) if evaluated_per_run else 0}), "
              f"{time.time() - t0:.0f}s -> {out}")
        return 0

    except Refusal as e:
        # A CELL THAT CANNOT BE BUILT IS FAILED, NOT A NUMBER. outcome.json is written anyway, with state `refused` and
        # WITHOUT `condition_counters`: so whoever reads downstream does not find the verdict columns and cannot
        # approve by absence.
        write("refused", str(e))
        print(f"== run_step REFUSES the cell: {e}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
