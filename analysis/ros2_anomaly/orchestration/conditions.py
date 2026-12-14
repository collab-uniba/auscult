"""The verifiable conditions: every arm declares a test on its own state.

WHY IT EXISTS
-------------
A number from an arm is a result only if the arm did what it declares. A name-free arm that returns exactly the null floor may be measuring nothing: raising `min_windows` to switch off the by-name models also switches off the canonical model. The check on the internal state catches it, and the good arm prints and verifies: zero models tied to a name, every run scored with the canonical model.

Without that check such a number would read as "the name-free lane fails", and it would be false.

The same rule holds for the adaptation of pretrained models, where `randomly_initialize_backbone=True` of momentfm can still load the checkpoint and `init_weights()` on Chronos-2 can leave all 170 tensors unchanged: the adapter counts how many modules it loaded and how many optimisers it reduced, and if a count is zero the adaptation did NOT happen, so the row is thrown away, not interpreted. Here the rule is generalised to every arm.

WHAT IT DOES
------------
One function per arm. It takes the counters the arm wrote during the run and says whether that cell is a result or a failure. It does not look at the metric's numbers: it looks at whether the mechanism happened.

The seven conditions are those of the table of the campaign protocol (section 4), row by row, plus the negative control of the mechanism that adaptation requires separately.

AND THE CONDITIONS OF THE EIGHT NAME-FREE MECHANISMS.
Every mechanism of `detectors/name_free/mechanisms/` declared its conditions BEFORE measuring, and five out of eight fail them. Those conditions live in `CONDITIONS_MECHANISMS`, 53 rows with the name, the declared threshold, the counters that verify it, the line of the card that declares it and the measured outcome. They are checked with `check_mechanism(name, counters)` and summarised with `mechanism_outcome`. The written table is generated from `conditions_table()`, so it cannot diverge from the code.

Here also lives `pool_stacked_by_content`, the three-line repair of the defect that makes C5 of M1 fail and with it every number of the canonical lane, bar included: `pooled_training_samples` stacks the blocks in alphabetical order of the names (`maha_node.py:111-132`). The repository is not touched: the repair lives here and whoever uses it declares it in the outcome row.

THE SAFE DEFAULT RULE
---------------------
A missing counter is NOT a counter in order. If the arm did not write the counter, the condition is `internal_condition_not_verifiable`, and an unverifiable cell does not enter a table, exactly like a failed one. They are two different labels because they are two different facts: a failed cell said something false, an unverifiable one did not say whether it did. It is the same discipline as the efficacy check of the injectors, where a check that cannot judge says no.

WHAT IT DOES NOT DO
-------------------
It does not count on behalf of the arm. Counting the loaded modules is the job of whoever runs the adaptation, because only they see the object: here there are the contract of the counter names, the checks, and two generic helpers (`counters_from_maha` and `count_changed_tensors`) for the cases in which the state can be read from outside.

It does not decide the cell's outcome in place of the scheduler: it returns verdicts, and `worker.py` writes `outcome=internal_condition_not_satisfied` instead of a number when a verdict is not valid.

HOW TO RUN IT
-------------
As a library. To see the self-tests on the real data:
    python -m ros2_anomaly.orchestration.conditions
The tests run on `datasets/C2_robot` and measure the real counters of `maha_node` in its two modes, by name and canonical, then apply the conditions of the eight to the real counters of the screening.

    python -m ros2_anomaly.orchestration.conditions mechanisms
runs ONLY the tests of the eight: about a minute, because it reads the mechanisms' files instead of redoing the measurements. The two exceptions are measured now, and they are the repair of C5 on the real pool of a run and the gates G5 and G6 of M7, which the cells do not carry.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping, Optional, Sequence

import numpy as np

from ros2_anomaly.config import CAMPAIGN_DATASETS_DIR, NAME_FREE_DIR, REPO_ROOT


# --------------------------------------------------------------------------
# The states of a verdict.
# --------------------------------------------------------------------------
VALID = "valid"
FAILED = "internal_condition_not_satisfied"
UNVERIFIABLE = "internal_condition_not_verifiable"

# The arm names, as they appear in the model catalogue under `internal_condition`.
ARM_CORR_BY_NAME = "broken_correlation_by_name"
ARM_CORR_CANONICAL = "canonical_correlation_broken"
ARM_STEP = "step"
ARM_SLOW_DRIFT = "slow_drift"
ARM_ADAPTATION = "adaptation"
ARM_INTERVAL_RULE = "interval_rule"
ARM_MATERIAL = "material"

# The four adaptation arms that must pass the condition. A0 is the cold one and adapts nothing, so for it the
# condition is the opposite: zero modules loaded and zero optimisers reduced.
ADAPTATION_ARMS = ("A1", "A1_first", "A2", "A3")
COLD_ARM = "A0"


# Life threshold of a node in the Slow Drift bench. It is imported from `bench.MIN_NODE_WINDOWS`, because a second
# copy of the number would diverge from the bench that really applies it (bench.py:65, :142-145).
def min_node_windows() -> int:
    """`bench.MIN_NODE_WINDOWS`, imported and not copied."""
    from ros2_anomaly.detectors.slow_drift import bench  # noqa: PLC0415
    return int(bench.MIN_NODE_WINDOWS)


# --------------------------------------------------------------------------
# The name of the detector that is NOT SPOT.
# --------------------------------------------------------------------------
# What the files call `spot` is not SPOT. The extreme-value branch needs 251 reference windows to have five
# exceedances, and our references have between 41 and 233 with median 106: the fallback always runs, that is the
# maximum plus three times the range. In the tables it is called the INTERVAL RULE, the multiplier three is a grid
# parameter, and the words "extreme values" do not appear.
INTERVAL_RULE_TABLE_NAME = "interval_rule"
INTERVAL_RULE_FORBIDDEN_WORDS = (
    "valori estremi", "extreme value", "evt", "gpd",
    "generalized pareto", "pareto generalizzata", "spot",
)


def check_table_name(text: str) -> None:
    """Raises ValueError if a table calls the interval rule SPOT.

    It is needed because attributing a result of our fallback to a method from the literature is a mistake of substance, not of style: the extreme-value branch was never exercised, and the fallback counter is blind and reports zero where the truth is one hundred per cent.
    """
    lower = str(text).lower()
    found = [p for p in INTERVAL_RULE_FORBIDDEN_WORDS if p in lower]
    if found:
        raise ValueError(
            "the interval rule is not called that in a table: found "
            + ", ".join(repr(t) for t in found)
            + f". Its name is '{INTERVAL_RULE_TABLE_NAME}', and the "
            "multiplier three is a grid parameter")


# --------------------------------------------------------------------------
# The verdict.
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Verdict:
    """The outcome of an internal condition, with the counters that decided it.

    `outcome_fields` are the columns that go into the ledger row: without them two cells with the same name may measure two different models and nobody notices. The comment of the model configuration already says so, because with `min_history=60` and a median of 64 reference windows many nodes fall on the population model anyway.

    `state`, `valid` and `riga()` keep their names: the worker reads them.
    """

    arm: str
    condition: str
    state: str
    reason: str
    counters: dict = field(default_factory=dict)
    outcome_fields: dict = field(default_factory=dict)

    @property
    def valid(self) -> bool:
        return self.state == VALID

    def riga(self) -> dict:
        return {
            "arm": self.arm,
            "condition": self.condition,
            "state": self.state,
            "reason": self.reason,
            **{f"ci_{k}": v for k, v in self.outcome_fields.items()},
        }


def _missing(counters: Mapping, keys: Sequence[str]) -> list[str]:
    """The keys that are absent or not numeric. A None is not a zero."""
    out = []
    for k in keys:
        if k not in counters or counters[k] is None:
            out.append(k)
    return out


def _unverifiable(arm: str, condition: str, absent: Sequence[str],
                  counters: Mapping) -> Verdict:
    return Verdict(
        arm=arm, condition=condition, state=UNVERIFIABLE,
        reason=("the arm did not write the counters "
                + ", ".join(absent)
                + ": the condition cannot be verified and the cell enters "
                  "no table"),
        counters=dict(counters),
        outcome_fields={k: counters.get(k) for k in counters})


# --------------------------------------------------------------------------
# The counters every condition requires. The model catalogue declares them and `worker.py` writes them: having the
# list in one place avoids a counter changing name and the condition always passing.
# --------------------------------------------------------------------------
REQUIRED_COUNTERS: dict[str, tuple[str, ...]] = {
    ARM_CORR_BY_NAME: ("models_per_name", "nodes_with_canonical_model",
                       "alive_nodes"),
    ARM_CORR_CANONICAL: ("models_per_name", "runs_with_canonical_model",
                         "total_runs"),
    # THE STEP WANTS SEVEN OF THEM, AND FIVE ARE NEW. The two old ones say whether the arm judged anything; the five
    # new ones say ON WHAT, and that is the part that was missing: the two Step executors read `dataset/"P0"/run/
    # meta.json` hard-wired and have no lever for the folds, so without a written proof nobody knows on which protocol
    # or on which boots the cell ran. `run_step.py` writes them.
    ARM_STEP: ("evaluated_cells", "abstained_cells",
               "dataset_declared", "dataset_read",
               "declared_protocol", "read_protocols",
               "requested_judged_fold", "read_judged_fold",
               "judged_runs_requested", "judged_runs_read",
               "read_roots_outside_dataset"),
    ARM_SLOW_DRIFT: ("nodes_entered", "nodes_seen"),
    ARM_ADAPTATION: ("loaded_modules", "reduced_optimizers"),
    ARM_INTERVAL_RULE: ("extreme_value_branch_cells",
                        "fallback_branch_cells"),
    ARM_MATERIAL: ("reference_rows", "calibration_rows", "judged_rows"),
}


# --------------------------------------------------------------------------
# 1. Broken Correlation, by-name lane
# --------------------------------------------------------------------------
def check_corr_by_name(counters: Mapping) -> Verdict:
    """The two branches of `maha_node` are counted, and their sum must cover the live nodes.

    `maha_node` keeps TWO models: `_node_models`, one entry per node NAME (`maha_node.py:217`, `:231-235`), and `_pooled`, a single model in the canonical metric space (`_fit_pooled`, `:254`), used for every node that has no model of its own (`_evaluate`, `:338-360`). How many nodes take one branch and how many the other depends on `min_windows` and on the length of the reference, so two cells with the same model name may measure two different models.

    The cell is FAILED if the sum of the two branches does not cover the live nodes: it means that some nodes were scored by neither, and that silent hole is exactly the fallback one wants to see.
    """
    absent = _missing(counters, REQUIRED_COUNTERS[ARM_CORR_BY_NAME])
    if absent:
        return _unverifiable(ARM_CORR_BY_NAME, "coverage of the two branches",
                             absent, counters)
    by_name = int(counters["models_per_name"])
    canonical = int(counters["nodes_with_canonical_model"])
    alive = int(counters["alive_nodes"])
    fields = {"models_per_name": by_name,
              "nodes_with_canonical_model": canonical,
              "alive_nodes": alive,
              "share_per_name": (by_name / alive) if alive else None}
    if alive <= 0:
        return Verdict(ARM_CORR_BY_NAME, "coverage of the two branches", FAILED,
                       "zero live nodes in the run: nothing to score",
                       dict(counters), fields)
    if by_name + canonical < alive:
        return Verdict(
            ARM_CORR_BY_NAME, "coverage of the two branches", FAILED,
            f"the two branches cover {by_name + canonical} nodes out of {alive} live ones: "
            f"{alive - by_name - canonical} nodes were scored by "
            "neither of the two models",
            dict(counters), fields)
    return Verdict(ARM_CORR_BY_NAME, "coverage of the two branches", VALID,
                   f"{by_name} nodes with their own model and {canonical} with the "
                   f"canonical one cover the {alive} live nodes",
                   dict(counters), fields)


# --------------------------------------------------------------------------
# 2. Broken Correlation, canonical lane, that is name-free
# --------------------------------------------------------------------------
def check_corr_canonical(counters: Mapping) -> Verdict:
    """Zero models tied to a name, and the canonical model alive on every run.

    It is the condition that keeps a null floor from passing as a result. The name-free arm is obtained by raising `min_windows` above the windows of a recording, so `_fit_node` returns None for every node and only the canonical one is left. The valid threshold lies BETWEEN the maximum windows of a recording and the samples of the canonical model: measured 233 and 38,911, threshold used 2,000. Above 38,911 the canonical model dies too, and the arm returns the null floor disguised as a result.

    Two ways of failing, and they are opposite:
      a single by-name model   the lane is not name-free;
      zero runs with canonical nothing is left that scores.
    """
    absent = _missing(counters, REQUIRED_COUNTERS[ARM_CORR_CANONICAL])
    if absent:
        return _unverifiable(ARM_CORR_CANONICAL,
                             "zero names and canonical alive", absent, counters)
    by_name = int(counters["models_per_name"])
    with_canonical = int(counters["runs_with_canonical_model"])
    total = int(counters["total_runs"])
    fields = {"models_per_name": by_name,
              "runs_with_canonical_model": with_canonical,
              "total_runs": total,
              "run_max_windows": counters.get("run_max_windows"),
              "canonical_samples": counters.get("canonical_samples"),
              "min_windows": counters.get("min_windows")}
    if by_name != 0:
        return Verdict(
            ARM_CORR_CANONICAL, "zero names and canonical alive", FAILED,
            f"{by_name} models are tied to a node name: this is not "
            "the canonical lane, and the number does not measure the name-free arm",
            dict(counters), fields)
    if total <= 0:
        return Verdict(ARM_CORR_CANONICAL, "zero names and canonical alive",
                       FAILED, "zero runs in the cell",
                       dict(counters), fields)
    if with_canonical == 0:
        return Verdict(
            ARM_CORR_CANONICAL, "zero names and canonical alive", FAILED,
            "the canonical model is alive in no run: with min_windows "
            f"{counters.get('min_windows')} it died too, and the number "
            "that comes out is the null floor, not a result",
            dict(counters), fields)
    if with_canonical < total:
        return Verdict(
            ARM_CORR_CANONICAL, "zero names and canonical alive", FAILED,
            f"the canonical model is alive in {with_canonical} runs out of {total}: "
            "in the others nobody scored, and the mean would be over a "
            "set different from the declared one",
            dict(counters), fields)
    return Verdict(ARM_CORR_CANONICAL, "zero names and canonical alive", VALID,
                   f"zero models tied to a name, canonical alive on "
                   f"{with_canonical} runs out of {total}",
                   dict(counters), fields)


# --------------------------------------------------------------------------
# 3. Step
# --------------------------------------------------------------------------
STEP_CONDITION = ("declared data equal to the data read, requested folds "
                  "equal to the judged folds, evaluated cells not zero")


def check_step(counters: Mapping) -> Verdict:
    """Three questions, and a single missing answer rejects the cell.

    1. ON WHICH DATA DID IT RUN. The two Step executors read `dataset / "P0" / run_id / "meta.json"` hard-wired (`valuta_l1.py:214`, `voting_ensemble.py:210`) and `voting_ensemble` has `--ds-overt` with a default that reads the JULY data. So the dataset declared by the cell and the dataset really opened are two different things until somebody compares them. `run_step.py` records every folder it opens and writes the comparison; here it is read.

    2. WHICH FOLDS DID IT JUDGE. Neither executor has `--judged-fold`: they judge the runs their taxonomy selects. Measured on C2_robot: `valuta_l1.seleziona` takes 33 out of 57, and of those the screening asks for it would take 5 out of 9. If the cell judged a set different from the one asked, the number is not that of the fold written in the row, it is another number.

    3. DID IT JUDGE ANYTHING. The arm judges per cell, that is per (node, metric) pair, and a cell without an estimable band abstains. Zero evaluated cells means it judged nothing, and a false-alarm rate over zero cells is a fake zero: zero false alarms is never reported as zero. The same holds for ONE single run of the set: a run that judges nothing enters the mean as if it had said "no alarm".

    A MISSING COUNTER REJECTS, IT DOES NOT ACQUIT, and here the choice differs from the other conditions of this file. The others leave `internal_condition_not_verifiable` when a counter is missing, because the counter lives inside a model of the repository that does not expose it and the absence is our ignorance. Not here: the seven counters are written by the orchestrator's wrapper, always, even when they say something bad. If they are not there, whoever ran was not the wrapper, and nobody knows on which data: a condition that cannot verify does not approve. Otherwise two cells declared FAILED by the mechanism itself can enter a table because the reader does not find the verdict columns and approves.
    """
    absent = _missing(counters, REQUIRED_COUNTERS[ARM_STEP])
    if absent:
        return Verdict(
            ARM_STEP, STEP_CONDITION, FAILED,
            "the counters " + ", ".join(absent)
            + " are missing. `run_step.py` always writes them in outcome.json: if they are not "
              "there, this cell was not run by the wrapper and nobody knows on "
              "which data or on which boots. A condition that cannot "
              "verify rejects, it does not approve",
            dict(counters),
            {k: counters.get(k) for k in REQUIRED_COUNTERS[ARM_STEP]})

    evaluated = int(counters["evaluated_cells"])
    abstained = int(counters["abstained_cells"])
    tot = evaluated + abstained
    declared = str(counters["dataset_declared"])
    read = str(counters["dataset_read"])
    outside = list(counters["read_roots_outside_dataset"] or ())
    pd_, pl = str(counters["declared_protocol"]), list(
        counters["read_protocols"] or ())
    fc = sorted(str(x) for x in (counters["requested_judged_fold"] or ()))
    fl = sorted(str(x) for x in (counters["read_judged_fold"] or ()))
    rc, rl = counters["judged_runs_requested"], int(
        counters["judged_runs_read"])
    without = int(counters.get("run_without_cells_evaluated") or 0)
    fields = {"evaluated_cells": evaluated, "abstained_cells": abstained,
              "abstained_share": (abstained / tot) if tot else None,
              "dataset_read": read, "read_protocols": pl,
              "read_judged_fold": fl, "judged_runs_read": rl,
              "run_without_cells_evaluated": without,
              "roots_outside": outside,
              "applied_run_limit": counters.get("applied_run_limit")}

    def no(reason: str) -> Verdict:
        return Verdict(ARM_STEP, STEP_CONDITION, FAILED, reason,
                       dict(counters), fields)

    # 1. the data
    if read != declared:
        return no(f"the cell declares the dataset {declared} and read {read}: "
                  "the number is not of the declared data")
    if outside:
        return no(f"{len(outside)} folders read OUTSIDE the declared dataset, "
                  f"the first is {outside[0]}. It is the fault of --ds-overt, which "
                  "without an argument reads the July data: a plausible "
                  "number on the wrong data")
    if pl != [pd_]:
        return no(f"the cell declares the protocol {pd_} and the protocols read "
                  f"are {pl or 'none'}: the two executors read P0 "
                  "hard-wired, and a P0 number under the label of another "
                  "protocol cannot be told from a right number")

    # 2. the folds
    if fl != fc:
        return no(f"requested boots {fc} and judged boots {fl}: the "
                  "cell judged a set different from the one of its "
                  "fold, so the number is of another set")
    if rc is not None and int(rc) != rl:
        return no(f"the plan declares {int(rc)} judged runs and "
                  f"{rl} were read: the difference is the taxonomy of the executor, "
                  "which chooses by itself, or a trial limit left "
                  "on (applied_run_limit "
                  f"{counters.get('applied_run_limit')})")

    # 3. it judged
    if evaluated == 0:
        return no(f"zero evaluated cells, {abstained} abstained: the arm "
                  "judged nothing and its false alarm rate would be a "
                  "fake zero")
    if without:
        return no(f"{without} runs out of {rl} have no evaluated cell: "
                  "they enter the mean as if they had said «no "
                  "alarm», and it is the fake zero on a part of the set")

    return Verdict(
        ARM_STEP, STEP_CONDITION, VALID,
        f"{evaluated} cells evaluated and {abstained} abstained over {rl} runs, "
        f"dataset {read} protocol {pd_}, boots {fl}: declared and "
        "read coincide",
        dict(counters), fields)


# --------------------------------------------------------------------------
# 4. Slow Drift
# --------------------------------------------------------------------------
def check_slow_drift(counters: Mapping) -> Verdict:
    """The nodes that entered the bench, counted, with the bench's life threshold.

    A node enters the Slow Drift bench only with at least `MIN_NODE_WINDOWS` cells of life (`bench.py:142-145`). On a 90-window baseline many nodes do not enter at all, so the count of the first crossings per series must be read with its denominator next to it, and the denominator is this number.
    """
    absent = _missing(counters, REQUIRED_COUNTERS[ARM_SLOW_DRIFT])
    if absent:
        return _unverifiable(ARM_SLOW_DRIFT, "nodes that entered the bench",
                             absent, counters)
    entered = int(counters["nodes_entered"])
    seen = int(counters["nodes_seen"])
    fields = {"nodes_entered": entered, "nodes_seen": seen,
              "min_node_windows": counters.get("min_node_windows"),
              "entered_share": (entered / seen) if seen else None}
    if entered == 0:
        return Verdict(
            ARM_SLOW_DRIFT, "nodes that entered the bench", FAILED,
            f"zero nodes entered out of {seen} seen: no series reached "
            "the life threshold of the bench, so there is nothing to measure",
            dict(counters), fields)
    return Verdict(ARM_SLOW_DRIFT, "nodes that entered the bench", VALID,
                   f"{entered} nodes entered out of {seen} seen",
                   dict(counters), fields)


# --------------------------------------------------------------------------
# 5. Adaptation
# --------------------------------------------------------------------------
def check_adaptation(counters: Mapping, arm: str = "A1") -> Verdict:
    """Modules loaded and optimisers reduced, counted. A zero throws the row away.

    Verbatim from the rule: "the adapter counts how many modules it loaded and how many optimisers it reduced. If a count is zero the adaptation did NOT happen: the corresponding row is thrown away, not interpreted".

    For arm A0, the cold one, the condition is reversed: there the two counts must be ZERO, because A0 adapts nothing and an A0 that loaded a module is no longer the control.

    If the arm also declares `changed_tensors` and `total_tensors`, zero changed tensors makes the cell fail: `init_weights()` on Chronos-2 can print "tensors changed 0 out of 170" while the row ends up in a table.
    """
    absent = _missing(counters, REQUIRED_COUNTERS[ARM_ADAPTATION])
    if absent:
        return _unverifiable(ARM_ADAPTATION,
                             "modules loaded and optimisers reduced",
                             absent, counters)
    modules = int(counters["loaded_modules"])
    optim = int(counters["reduced_optimizers"])
    changed = counters.get("changed_tensors")
    total = counters.get("total_tensors")
    fields = {"adaptation_arm": arm, "loaded_modules": modules,
              "reduced_optimizers": optim,
              "changed_tensors": changed, "total_tensors": total}
    cond_name = "modules loaded and optimisers reduced"
    if arm == COLD_ARM:
        if modules != 0 or optim != 0:
            return Verdict(
                ARM_ADAPTATION, cond_name, FAILED,
                f"the cold arm {COLD_ARM} loaded {modules} "
                f"modules and reduced {optim} optimisers: it is not the "
                "control any more, and the paired comparison loses its reference",
                dict(counters), fields)
        return Verdict(ARM_ADAPTATION, cond_name, VALID,
                       f"{COLD_ARM} adapted nothing, as it must",
                       dict(counters), fields)
    if modules == 0 or optim == 0:
        return Verdict(
            ARM_ADAPTATION, cond_name, FAILED,
            f"modules loaded {modules}, optimisers reduced {optim}: a "
            "count is zero, so the adaptation did not happen and the "
            "row is thrown away, not interpreted",
            dict(counters), fields)
    if changed is not None and int(changed) == 0:
        return Verdict(
            ARM_ADAPTATION, cond_name, FAILED,
            f"changed tensors 0 out of {total}: the weights did not move, and it is "
            "the defect that produces numbers to be withdrawn",
            dict(counters), fields)
    return Verdict(ARM_ADAPTATION, cond_name, VALID,
                   f"{modules} modules loaded, {optim} optimisers reduced"
                   + (f", {changed} tensors out of {total} changed"
                      if changed is not None else ""),
                   dict(counters), fields)


def mechanism_negative_control(
        cold_rows: Mapping[str, float],
        adapted_rows: Mapping[str, float],
        stateless_models: Sequence[str],
        tolerance: float = 0.0) -> Verdict:
    """A model without state outside the weights must give rows IDENTICAL to the cold arm.

    It is mandatory in every adaptation run. `lstm_ae_forecast` does it, 32 rows out of 32 identical. If a model that has nothing to reload changes number between cold and adapted, what changed is not the adaptation: it is something else, and the whole run cannot be interpreted.

    `tolerance` is zero by default, because identical means identical. A value above zero is declared and written next to the number.
    """
    missing = [m for m in stateless_models
               if m not in cold_rows or m not in adapted_rows]
    if missing:
        return _unverifiable(
            ARM_ADAPTATION, "negative control of the mechanism",
            missing, {"models_without_state": list(stateless_models)})
    different = {}
    for m in stateless_models:
        d = abs(float(cold_rows[m]) - float(adapted_rows[m]))
        if d > float(tolerance):
            different[m] = d
    fields = {"n_checked_models": len(stateless_models),
              "n_different": len(different), "tolerance": float(tolerance),
              "gaps": different}
    if different:
        return Verdict(
            ARM_ADAPTATION, "negative control of the mechanism", FAILED,
            "models without state outside the weights that change between cold and "
            "adapted: " + ", ".join(f"{m} gap {d:.6g}"
                                     for m, d in sorted(different.items())),
            {}, fields)
    return Verdict(ARM_ADAPTATION, "negative control of the mechanism",
                   VALID,
                   f"{len(stateless_models)} models without state give "
                   "rows identical to the cold arm", {}, fields)


def count_changed_tensors(before: Mapping, after: Mapping) -> dict:
    """How many tensors changed between two states, and how many there were in all.

    The adapter needs it to fill `changed_tensors` and `total_tensors`. It accepts dictionaries of arrays or of tensors: a tensor with `detach` is brought to numpy, the rest is compared as an array.

    Why it exists: `init_weights()` on Chronos-2 can print "tensors changed 0 out of 170" while the row ends up in a table anyway. The count is the difference between a declared adaptation and an adaptation that happened.
    """
    def _np(v):
        if hasattr(v, "detach"):
            v = v.detach()
        if hasattr(v, "cpu"):
            v = v.cpu()
        return np.asarray(v)

    keys = sorted(set(before) | set(after))
    changed, only_before, only_after, other_shape = 0, 0, 0, 0
    for k in keys:
        if k not in after:
            only_before += 1
            continue
        if k not in before:
            only_after += 1
            continue
        a, b = _np(before[k]), _np(after[k])
        if a.shape != b.shape:
            other_shape += 1
            changed += 1
            continue
        if not np.array_equal(np.nan_to_num(a, nan=0.0),
                              np.nan_to_num(b, nan=0.0)):
            changed += 1
    return {"changed_tensors": int(changed),
            "total_tensors": int(len(keys)),
            "tensors_only_before": int(only_before),
            "tensors_only_after": int(only_after),
            "different_shape_tensors": int(other_shape)}


# --------------------------------------------------------------------------
# 6. Interval rule, the one that is NOT SPOT
# --------------------------------------------------------------------------
def check_interval_rule(counters: Mapping) -> Verdict:
    """The two branches are counted separately, and the fallback is declared.

    The extreme-value branch needs 251 reference windows to have five exceedances, and zero runs out of 57 get there: minimum 41, maximum 233, median 106. So the fallback always runs, the maximum plus three times the range, and the counter of the frozen code is BLIND: it reports zero where the truth is one hundred per cent.

    The cell is FAILED if the counter does not tell the two branches apart, that is if the two numbers are missing or their sum does not cover the judged cells: a counter that adds everything into one entry is precisely what made the fallback invisible.

    A fallback at one hundred per cent does NOT make the cell fail: it is the measured and expected behaviour, it only has to be written next to the number, together with the right name in the table.
    """
    absent = _missing(counters, REQUIRED_COUNTERS[ARM_INTERVAL_RULE])
    if absent:
        return _unverifiable(ARM_INTERVAL_RULE,
                             "the two branches counted apart", absent,
                             counters)
    extreme = int(counters["extreme_value_branch_cells"])
    fallback = int(counters["fallback_branch_cells"])
    judged = counters.get("judged_cells")
    tot = extreme + fallback
    fields = {"extreme_value_branch_cells": extreme,
              "fallback_branch_cells": fallback,
              "judged_cells": judged,
              "fallback_share": (fallback / tot) if tot else None,
              "name_in_table": INTERVAL_RULE_TABLE_NAME,
              "multiplier": counters.get("multiplier")}
    if tot == 0:
        return Verdict(
            ARM_INTERVAL_RULE, "the two branches counted apart", FAILED,
            "zero cells in both branches: the counter saw nothing",
            dict(counters), fields)
    if judged is not None and tot != int(judged):
        return Verdict(
            ARM_INTERVAL_RULE, "the two branches counted apart", FAILED,
            f"the two branches add up to {tot} cells against {int(judged)} "
            "judged: the counter does not tell the two branches apart on all the "
            "cells, and it is the defect that makes the fallback invisible",
            dict(counters), fields)
    return Verdict(
        ARM_INTERVAL_RULE, "the two branches counted apart", VALID,
        f"extreme-value branch {extreme} cells, fallback {fallback} cells, "
        f"that is {100.0 * fallback / tot:.1f} per cent in the fallback",
        dict(counters), fields)


# --------------------------------------------------------------------------
# 7. Every arm: the material used
# --------------------------------------------------------------------------
def check_material(counters: Mapping) -> Verdict:
    """Reference, calibration and judged rows: none of the three at zero.

    It is the condition that holds for EVERY arm. The three pools are disjoint and never in contact, and a number obtained by violating the separation is treated as not produced. Disjointness is not checked here, that is the protocol's job: here it is checked that all three exist, because a cell with zero calibration rows used a threshold that was not estimated, and one with zero judged rows measured nothing.
    """
    absent = _missing(counters, REQUIRED_COUNTERS[ARM_MATERIAL])
    if absent:
        return _unverifiable(ARM_MATERIAL, "the three pools not empty",
                             absent, counters)
    ref = int(counters["reference_rows"])
    cal = int(counters["calibration_rows"])
    jud = int(counters["judged_rows"])
    fields = {"reference_rows": ref, "calibration_rows": cal,
              "judged_rows": jud}
    empty = [n for n, v in (("reference", ref), ("calibration", cal),
                            ("judged", jud)) if v <= 0]
    if empty:
        return Verdict(
            ARM_MATERIAL, "the three pools not empty", FAILED,
            "empty pool: " + ", ".join(empty)
            + f" (reference {ref}, calibration {cal}, judged {jud})",
            dict(counters), fields)
    return Verdict(ARM_MATERIAL, "the three pools not empty", VALID,
                   f"reference {ref} rows, calibration {cal}, judged {jud}",
                   dict(counters), fields)


# --------------------------------------------------------------------------
# The registry of the conditions and the cell's outcome
# --------------------------------------------------------------------------
CONDITIONS: dict[str, Callable[..., Verdict]] = {
    ARM_CORR_BY_NAME: check_corr_by_name,
    ARM_CORR_CANONICAL: check_corr_canonical,
    ARM_STEP: check_step,
    ARM_SLOW_DRIFT: check_slow_drift,
    ARM_ADAPTATION: check_adaptation,
    ARM_INTERVAL_RULE: check_interval_rule,
    ARM_MATERIAL: check_material,
}


def condition_names() -> tuple[str, ...]:
    """The names the model catalogue may write in `internal_condition`.

    The seven arms of the table of the campaign protocol, plus the nine names of the name-free mechanisms (`CONDITIONS_MECHANISMS`), which have from four to nine conditions each and are checked with `check_mechanism`.
    """
    return tuple(CONDITIONS) + tuple(CONDITIONS_MECHANISMS)


def check(arm: str, counters: Mapping, **kw) -> Verdict:
    """The condition of an arm, by name.

    An unknown name raises KeyError and does not pass: a condition written wrongly in the model catalogue must stop the cell, not silently switch the check off.
    """
    if arm in CONDITIONS_MECHANISMS:
        return single_mechanism_verdict(arm, counters, **kw)
    if arm not in CONDITIONS:
        raise KeyError(
            f"unknown internal condition: {arm!r}. The declared ones "
            f"are {', '.join(condition_names())}")
    return CONDITIONS[arm](counters, **kw)


def check_cell(arm: Optional[str], counters: Mapping,
               **kw) -> list[Verdict]:
    """The conditions of a cell: the arm's one, plus the material.

    The material is always checked, because it is the "every arm" row of the table of the campaign protocol. With `arm` set to None only that one is left.
    """
    out = [check_material(counters)]
    if arm in CONDITIONS_MECHANISMS:
        # A name-free mechanism does not have ONE condition: it has from four to nine, declared in its card. They are
        # all returned, and `mechanism_outcome` summarises the outcome.
        return out + check_mechanism(arm, counters, **kw)
    if arm:
        out.append(check(arm, counters, **kw))
    return out


def cell_outcome(verdicts: Sequence[Verdict]) -> tuple[str, dict]:
    """The outcome to write in the ledger row, plus the fields.

    Returns `('ok', fields)` if all the conditions are valid, otherwise the name of the worst state: a failed cell said something false, an unverifiable one did not say whether it did, and neither enters a table.
    """
    fields: dict = {}
    for v in verdicts:
        fields.update(v.riga())
    for state in SEVERITY:
        culprits = [v for v in verdicts if v.state == state]
        if not culprits:
            continue
        if state == VALID:
            return "ok", fields
        fields["ci_worst_reason"] = culprits[0].reason
        fields["ci_enters_in_table"] = state not in EXCLUDED_FROM_TABLE
        return state, fields
    # No known state: it does not pass as "ok". A state that is not in `SEVERITY` is a mistake of whoever wrote it, and
    # a mistake is not a valid cell.
    fields["ci_worst_reason"] = (
        "states not declared in SEVERITY: "
        + ", ".join(sorted({v.state for v in verdicts})))
    fields["ci_enters_in_table"] = False
    return UNVERIFIABLE, fields


# --------------------------------------------------------------------------
# Reading the counters from the real state of `maha_node`
# --------------------------------------------------------------------------
def counters_from_maha(model, run_id: str = "", n_windows: int = 0,
                       canonical_samples: Optional[int] = None) -> dict:
    """The counters of the two branches, read from the internal state of `maha_node`.

    It reads `_node_models` (one entry per name, `maha_node.py:217`), `_pooled` (the canonical model, `:254`) and `_nodes` (the nodes seen in training, `:228`). It is the same reading that the pooled arm of the name-free trial does.

    The attributes are private, and reading them from outside is a declared choice: the alternative is modifying the repository, which is not touched here.

    A LIMIT OF THIS COUNT, to be closed when needed. The numbers are taken at FIT time, so `alive_nodes` are the nodes seen in training and `canonical_model_col_nodes` is the difference, that is the nodes that did not exceed `min_windows`. The nodes that appear only at test time also go to the canonical model (`_evaluate`, `maha_node.py:333-360`) and are not seen here: whoever holds the score counts them and fills `nodi_solo_a_prova`. With `nodi_solo_a_prova` missing the condition stays true, because the sum of the two branches covers the fit's nodes by construction, and the cell fails only when the canonical model died leaving some nodes with no model at all, which is the failure mode that matters.
    """
    by_name = len(getattr(model, "_node_models", {}) or {})
    pooled = getattr(model, "_pooled", None)
    nodes = list(getattr(model, "_nodes", None) or [])
    return {
        "run_id": run_id,
        "models_per_name": int(by_name),
        "alive_nodes": int(len(nodes)),
        "nodes_without_model_own": int(len(nodes) - by_name),
        "nodes_with_canonical_model": int(len(nodes) - by_name
                                         if pooled is not None else 0),
        "canonical_alive": bool(pooled is not None),
        "min_windows": int(getattr(model, "min_windows", 0) or 0),
        "run_max_windows": int(n_windows),
        "canonical_samples": (int(canonical_samples)
                              if canonical_samples is not None else None),
    }


# ==========================================================================
# THE EIGHT NAME-FREE MECHANISMS: the conditions of the cards, in production.
# ==========================================================================
# WHY THEY LIVE HERE AND NOT IN THEIR SCRIPTS.
# Each of the eight mechanisms declared its conditions BEFORE being measured, and five out of eight fail them: M1 and
# M2 on invariance to renaming, M3 on the coverage gates, M4 on seven gates out of seven, M5 on the stability of the
# calibration, M6 on the share of judgeable nodes. Those conditions are worth more than the numbers, because they are
# the reason why five numbers are not published.
#
# Inside a script, a condition is checked only by whoever wrote the script. Here it is a function of the scheduler: a
# cell that violates the threshold goes out FAILED and the number is not interpreted, whoever produces it and by
# whatever path.
#
# WHAT IS INSIDE EVERY ENTRY, and they are the four things the mandate asks for: the NAME of the condition, the
# declared THRESHOLD, HOW IT IS MEASURED (the names of the counters the mechanism really writes in its files), and the
# SOURCE with card and line. Plus a fifth, which avoids redoing the work: the OUTCOME MEASURED, with its
# card line.
#
# THE SAFE DEFAULT RULE APPLIES HERE TOO. A missing counter is not a counter in order: the condition goes out
# `internal_condition_not_verifiable` and the cell enters no table. It is the reason why the registry declares the field
# names one by
# one instead of making do with what it finds.
#
# THE FIVE OUTCOMES THAT ARE NEITHER "valid" NOR "failed", and why they exist. Three cards out of eight declared
# intermediate outcomes BEFORE measuring, and flattening them onto failed would be a mistake of substance:
#   NOT_JUDGEABLE   M4 G1: the target has no row in the CSV or in the graph, so there is nothing to judge. It is not a
#                   verdict on the mechanism (card of M4, line 104).
#   INERT           M2 C9 and M6 C1: the mechanism is off, not wrong. The cell enters the table LABELLED inert and is not
#                   averaged with the active ones, which is the same mistake P43 describes for floors averaged across
#                   classes (cards of M2, line 91, and of M6, line 51).
#   RECLASSIFIED    M2 C3: the denominator is per node and not local, so the cell measures another mechanism and changes
#                   row, it does not die (card of M2, line 85).
#   LABELLED        M5 C5: the target was projected onto the SDP cone, so the number holds but carries the words
#                   "reconstructed target" (card of M5, line 93).
# The first two exclude the cell from the table, the last two do not. The list lives in `EXCLUDED_FROM_TABLE` and the
# scheduler reads it, not good will.

NOT_JUDGEABLE = "cell_not_judgeable"
INERT = "inert_cell"
RECLASSIFIED = "reclassified_cell"
LABELLED = "valid_with_label"

# The states that keep the cell out of every table. A failed cell said something false, an unverifiable one did not
# say whether it did, a not-judgeable one had nothing to say.
EXCLUDED_FROM_TABLE = (FAILED, UNVERIFIABLE, NOT_JUDGEABLE)

# The order of severity, from worst to best. `mechanism_outcome` needs it to say in one word how a cell with six
# conditions went.
SEVERITY = (FAILED, UNVERIFIABLE, NOT_JUDGEABLE, RECLASSIFIED,
            INERT, LABELLED, VALID)

# The resolution of the instrument, declared in the mandate and repeated by the verdict: no winner under 0.08 of VUS-PR
# gap. It is not a cell condition, it is the floor with which the deltas are read, and
# it lives here so that whoever writes a table finds it in the same place as the conditions.
VUS_PR_RESOLUTION = 0.08


def _n(counters: Mapping, key: str) -> Optional[float]:
    """The counter as a number, or None. A None is not a zero."""
    v = counters.get(key)
    if v is None or (isinstance(v, str) and not v.strip()):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if f != f else f          # NaN is not a measured number


_TRUE = {"1", "true", "si", "si'", "ok", "passes", "passed", "y", "yes",
         "identical", "intact"}
_FALSE = {"0", "false", "false", "no", "n", "failed", "different"}


def _b(counters: Mapping, key: str) -> Optional[bool]:
    """The counter as a truth value, or None. Accepts 1/0, True, 'si', 'ok'."""
    v = counters.get(key)
    if isinstance(v, bool):
        return v
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return None if v != v else bool(v)
    s = str(v).strip().lower()
    try:                      # a CSV writes 1.0, not True
        f = float(s)
        return None if f != f else bool(f)
    except ValueError:
        pass
    if s in _TRUE:
        return True
    if s in _FALSE:
        return False
    return None


def _empty(counters: Mapping, key: str) -> bool:
    """The field is not there, is None, or is an empty string."""
    if key not in counters:
        return True
    v = counters[key]
    if v is None:
        return True
    return isinstance(v, str) and not v.strip()


@dataclass(frozen=True)
class DeclaredCondition:
    """A condition as the card wrote it, plus the test that applies it.

    `threshold` is the threshold declared in words, as it is in the card, and it is not recomputed: it serves to read the row of a failed cell without reopening the card. `source` is card and line, because a threshold without its line becomes a threshold of ours after two weeks.
    """

    mechanism: str
    code: str
    name: str
    threshold: str
    how_measured: str
    fields: tuple[str, ...]
    source: str
    outcome_17_october: str
    test: Callable[[Mapping], tuple[str, str, dict]]
    # A condition WITHDRAWN by its author stays in the registry and no longer acts as a gate: it is read with
    # `historical=True`. Deleting it would lose the piece worth the most, that is that it had been declared beforehand
    # and why it fell; applying it would reject every cell with a threshold its author showed to be unreachable (M8 C2,
    # card line 274).
    in_force: bool = True

    @property
    def label(self) -> str:
        return f"{self.code} {self.name}"


def _verdict(cd: DeclaredCondition, counters: Mapping) -> Verdict:
    """Applies a declared condition to the counters of a cell."""
    absent = [k for k in cd.fields if _empty(counters, k)]
    if absent:
        return Verdict(
            arm=cd.mechanism, condition=cd.label,
            state=UNVERIFIABLE,
            reason=(f"{cd.mechanism} did not write "
                    + ", ".join(absent)
                    + f": the declared threshold is «{cd.threshold}» ({cd.source}) and "
                      "without those counters it cannot be verified, so the cell "
                      "enters no table"),
            counters=dict(counters),
            outcome_fields={"threshold": cd.threshold, "source": cd.source,
                            "absent": ",".join(absent)})
    state, reason, fields = cd.test(counters)
    fields = {"threshold": cd.threshold, "source": cd.source, **fields}
    return Verdict(arm=cd.mechanism, condition=cd.label,
                   state=state, reason=reason, counters=dict(counters),
                   outcome_fields=fields)


# --------------------------------------------------------------------------
# M1. The canonical model that exists, plus the two repairs
# Card of M1, seven conditions declared at lines 100-114, measured on the counters of the 57 runs of C2_robot.
# --------------------------------------------------------------------------
def _m1_c1(c: Mapping) -> tuple[str, str, dict]:
    names = _n(c, "c1_models_with_name")
    alive = _b(c, "c1_pooled_alive")
    fields = {"c1_models_with_name": names, "c1_pooled_alive": alive,
             "c1_samples_pooled": _n(c, "c1_samples_pooled"),
             "c1_reference_windows": _n(c, "c1_reference_windows"),
             "c1_min_used_windows": _n(c, "c1_min_used_windows")}
    if names is None or alive is None:
        return (UNVERIFIABLE, "counters not numeric", fields)
    if names != 0:
        return (FAILED,
                f"{int(names)} models are tied to a node name: this "
                "is not the canonical lane and the number does not measure the name-free "
                "arm", fields)
    if not alive:
        return (FAILED,
                "the canonical model is not alive: with min_windows "
                f"{fields['c1_min_used_windows']} it died too, and the "
                "number that comes out is the null floor 0.224, not a "
                "result", fields)
    windows, samples = fields["c1_reference_windows"], fields["c1_samples_pooled"]
    mw = fields["c1_min_used_windows"]
    sandwich = (None if None in (windows, samples, mw) or mw == 0
                else bool(windows < mw <= samples))
    fields["c1_threshold_between_the_two"] = sandwich
    return (VALID,
            f"zero models with a name, canonical alive; threshold {mw} between the "
            f"{windows} windows of the reference and the {samples} samples of the pool"
            + ("" if sandwich is not False else
               ", BUT the threshold does not lie between the two and must be declared"), fields)


def _m1_c2(c: Mapping) -> tuple[str, str, dict]:
    d = _n(c, "c2_max_difference")
    fields = {"c2_max_difference": d,
             "c2_measured_bar": _n(c, "c2_measured_bar"),
             "c2_expected_bar": _n(c, "c2_expected_bar")}
    if d is None:
        return (UNVERIFIABLE, "the maximum difference is not a number",
                fields)
    if d != 0.0:
        return (FAILED,
                f"the absolute lane does not reproduce the model: max|diff| {d:.3e} "
                "against the declared exact zero, so the comparison is not between "
                "two readings of the same model and no number holds", fields)
    bm, ba = fields["c2_measured_bar"], fields["c2_expected_bar"]
    if bm is not None and ba is not None and round(bm, 4) != round(ba, 4):
        return (FAILED,
                f"the model is reproduced bit for bit but the bar comes out {bm:.4f} "
                f"against {ba:.4f} expected: this is how C2 catches a "
                "real confounder", fields)
    return (VALID, "max|diff| 0.000e+00 against the model"
            + (f", bar {bm:.4f} as expected" if bm is not None else ""),
            fields)


def _m1_c3(c: Mapping) -> tuple[str, str, dict]:
    q = _n(c, "c3_share_with_reference")
    fields = {"c3_share_with_reference": q,
             "c3_nodes_born_in_test": _n(c, "c3_nodes_born_in_test"),
             "numeric_threshold": 0.70}
    if q is None:
        return (UNVERIFIABLE, "the share is not a number", fields)
    if q < 0.70:
        return (FAILED,
                f"only {100 * q:.1f} per cent of the training nodes have "
                "at least 20 reference windows of their own, against the declared 70 per "
                "cent: the others take the shared statistic "
                "silently", fields)
    return (VALID, f"share with a reference of their own {q:.4f}, above 0.70"
            + (f"; {int(fields['c3_nodes_born_in_test'])} nodes born in the test "
               "declared out of the threshold"
               if fields["c3_nodes_born_in_test"] is not None else ""), fields)


def _m1_c4(c: Mapping) -> tuple[str, str, dict]:
    sd = _n(c, "c4_sd_between_nodes")
    fields = {"c4_sd_between_nodes": sd, "c4_sd_inside_node": _n(c, "c4_sd_inside_node"),
             "numeric_threshold": 0.20}
    if sd is None:
        return (UNVERIFIABLE, "the deviation between nodes is not a number",
                fields)
    if sd < 0.20:
        return (FAILED,
                f"the deviation between nodes of loc_n is {sd:.4f} against the declared "
                "0.20: the canonical score does not carry the level of the "
                "node, so there is nothing to subtract and the mechanism is "
                "empty. Cell FAILED, not «no gain»", fields)
    return (VALID, f"deviation between nodes {sd:.4f}, above 0.20", fields)


def _m1_c5(c: Mapping) -> tuple[str, str, dict]:
    tried = _n(c, "c5_tried_renames")
    identical = _n(c, "c5_identical_renames")
    fields = {"c5_tried_renames": tried, "c5_identical_renames": identical,
             "c5_rename_that_drops": c.get("c5_rename_that_drops"),
             "c5_max_diff": _n(c, "c5_max_diff")}
    if tried is None or identical is None:
        return (UNVERIFIABLE, "the renamings are not counted", fields)
    if tried <= 0:
        return (UNVERIFIABLE,
                "zero renamings tried: the invariance was not put to the "
                "test, and not tested does not mean passed", fields)
    if identical < tried:
        return (FAILED,
                f"{int(identical)} identical renamings out of {int(tried)}: "
                "the invariance to renaming is not bit for bit. The measured "
                "cause is `pooled_training_samples` "
                "(mahalanobis_node_ledoit_wolf.py:111-132), which stacks the blocks with "
                "sorted(groups), that is in alphabetical order of the names: the "
                "repair is `pool_stacked_by_content` below",
                fields)
    return (VALID, f"{int(identical)} renamings out of {int(tried)} identical "
            "bit for bit", fields)


def _m1_c6(c: Mapping) -> tuple[str, str, dict]:
    mode = str(c.get("c6_threshold_mode", "")).strip().lower()
    distinct = _n(c, "c6_distinct_thresholds")
    sealed = _n(c, "c6_sealed_in_stack")
    fields = {"c6_threshold_mode": mode, "c6_distinct_thresholds": distinct,
             "c6_sealed_in_stack": sealed, "c6_folds": _n(c, "c6_folds")}
    if "pooled_pot" in mode:
        return (FAILED,
                "the threshold is `pooled_pot`, which constraint V49 of the contract "
                "FORBIDS: the tables made with pooled_pot are not comparable "
                "with the others", fields)
    if distinct is not None and distinct < 2:
        return (FAILED,
                f"a single threshold over all the folds ({int(distinct)} distinct "
                "value): the per-fold calibration is per fold in name only",
                fields)
    if sealed is not None and sealed != 0:
        return (FAILED,
                f"{int(sealed)} sealed runs entered the calibration "
                "stack: the six sealed boots stay out of "
                "training, validation and calibration", fields)
    return (VALID, f"threshold per fold, mode «{mode}»"
            + (f", {int(distinct)} distinct thresholds" if distinct else "")
            + (", zero sealed runs in the stack" if sealed == 0 else ""), fields)


def _m1_c7(c: Mapping) -> tuple[str, str, dict]:
    windows = _n(c, "c7_windows_in_embargo")
    reason = str(c.get("c7_reason_embargo", "") or "").strip()
    fields = {"c7_windows_in_embargo": windows, "c7_reason_embargo": reason}
    if not reason:
        return (FAILED,
                f"embargo of {windows} windows without the written reason: a "
                "rule that does not apply must be DECLARED, not omitted "
                "silently", fields)
    return (VALID, f"declared embargo: {int(windows)} windows, reason «"
            + (reason[:90] + ("..." if len(reason) > 90 else "")) + "»", fields)


CONDITIONS_M1 = (
    DeclaredCondition(
        "M1", "C1", "zero models by name and canonical alive",
        "n_models_with_name == 0 and pooled alive, with the threshold between the windows "
        "of the reference and the samples of the pool",
        "`check_inner_state`: fields c1_models_with_name, c1_pooled_alive, "
        "c1_samples_pooled",
        ("c1_models_with_name", "c1_pooled_alive"),
        "M1_variation_canonical.md:100",
        "PASSES: 0 models with a name, canonical alive 57/57 on the robot and 48/48 in "
        "simulation",
        _m1_c1),
    DeclaredCondition(
        "M1", "C2", "the absolute lane reproduces the model and the bar",
        "max|s_absolute - model.score| == 0 exactly, and the bar to four "
        "decimals 0.6673",
        "assert on the maximum of the absolute difference, not a tolerance; "
        "field c2_max_difference",
        ("c2_max_difference",),
        "M1_variation_canonical.md:104",
        "PASSES: 0.000e+00 on 57 runs and bar 0.6673 against 0.6673 expected",
        _m1_c2),
    DeclaredCondition(
        "M1", "C3", "a reference of their own exists for most of the nodes",
        "at least 70 per cent of the training nodes with at least 20 "
        "windows of their own with finite z; the nodes born in the test out of the threshold",
        "field c3_share_with_reference, with c3_nodes_born_in_test next to it",
        ("c3_share_with_reference",),
        "M1_variation_canonical.md:106",
        "PASSES: share 1.000 on every run, 0 nodes born in the test",
        _m1_c3),
    DeclaredCondition(
        "M1", "C4", "the canonical score carries the level of the node",
        "standard deviation between nodes of loc_n on the reference >= 0.20",
        "field c4_sd_between_nodes, with the ratio to the spread inside the node",
        ("c4_sd_between_nodes",),
        "M1_variation_canonical.md:108",
        "FAILED on 4 runs out of 57 and 6 out of 48: sd between nodes 0.082-0.684, median "
        "0.618",
        _m1_c4),
    DeclaredCondition(
        "M1", "C5", "invariance to renaming, bit for bit",
        "four renamings (permutation, invented names, without the slash, shuffled "
        "rows) and the matrix s(n,w) identical bit for bit, not within a "
        "tolerance",
        "np.array_equal on the bytes plus sha256 of the reordered matrix; fields "
        "c5_tried_renames and c5_identical_renames",
        ("c5_tried_renames", "c5_identical_renames"),
        "M1_variation_canonical.md:110",
        "FAILED: three renamings out of four pass, the permutation of the names "
        "comes out different in 8 runs out of 8, max|diff| 5.57e-12 and identical decision",
        _m1_c5),
    DeclaredCondition(
        "M1", "C6", "threshold per fold, never from the current fold",
        "POT per fold on the training boots of that fold "
        "only; `pooled_pot` FORBIDDEN by constraint V49; zero sealed runs in the stack",
        "fields c6_threshold_mode, c6_distinct_thresholds, c6_sealed_in_stack",
        ("c6_threshold_mode",),
        "M1_variation_canonical.md:112",
        "PASSES: 19 folds, 57 runs mapped, 16 distinct thresholds between 48.0 and 50.2, "
        "12 sealed runs never in the stack",
        _m1_c6),
    DeclaredCondition(
        "M1", "C7", "the embargo is declared even when it cuts nothing",
        "windows in embargo ALWAYS written, with the reason; 30 per side as soon as a "
        "boundary falls inside a recording",
        "fields c7_windows_in_embargo and c7_reason_embargo",
        ("c7_windows_in_embargo", "c7_reason_embargo"),
        "M1_variation_canonical.md:114",
        "PASSES as declared: 0 windows cut, with the reason, because in P0 "
        "reference and test are two distinct sessions and the windows are "
        "disjoint",
        _m1_c7),
)


# --------------------------------------------------------------------------
# M2. Normalisation of the score by local density
# Card of M2, nine conditions at lines 83-91, with two declared exceptions: C3 reclassifies and C9 marks the cell
# inert. Measured on the counters of the runs of C2_robot.
# --------------------------------------------------------------------------
def _m2_c1(c: Mapping) -> tuple[str, str, dict]:
    nd = _n(c, "diag_C1_cells_not_definite")
    fields = {"diag_C1_cells_not_definite": nd}
    if nd is None:
        return (UNVERIFIABLE, "the undefined cells are not counted", fields)
    if nd > 0:
        return (FAILED,
                f"{int(nd)} cells with an undefined denominator (g <= 1e-9): the "
                "normalised score does not exist on those cells", fields)
    return (VALID, "zero cells with an undefined denominator", fields)


def _m2_c2(c: Mapping) -> tuple[str, str, dict]:
    q = _n(c, "C2_share_distance_from_imputed")
    s = _n(c, "C2_overlap_with_mask")
    fields = {"C2_share_distance_from_imputed": q,
             "C2_overlap_with_mask": s,
             "share_threshold": 0.05, "overlap_threshold": 0.20}
    if q is None or s is None:
        return (UNVERIFIABLE, "the two quantities of C2 are not numbers",
                fields)
    out = []
    if q > 0.05:
        out.append(f"{100 * q:.1f} per cent of the squared distance comes "
                     "from imputed coordinates, against the declared 5 per cent")
    if s > 0.20:
        out.append(f"the overlap of the first K neighbours with those of the "
                     f"missingness mask alone is {s:.3f} against 0.20")
    if out:
        return (FAILED,
                "the denominator is largely a function of which "
                "metrics the node exports, that is prohibition 2 of the mandate "
                "inside a divisor: " + "; ".join(out), fields)
    return (VALID, f"share from imputed {q:.4f} and overlap {s:.4f}, "
            "both under the threshold", fields)


def _m2_c2ter(c: Mapping) -> tuple[str, str, dict]:
    q = _n(c, "C2_first_K_with_identical_mask")
    floor = _n(c, "C2_mask_same_row_share")
    fields = {"C2_first_K_with_identical_mask": q,
             "C2_mask_same_row_share": floor}
    if q is None or floor is None:
        return (UNVERIFIABLE, "the share of the first K with an identical mask "
                "or its floor are not numbers", fields)
    if q > floor:
        return (FAILED,
                f"{100 * q:.1f} per cent of the first K neighbours have the missingness "
                f"mask IDENTICAL to the query, against a floor of "
                f"{100 * floor:.1f} per cent given by the share of rows with the "
                "same mask: the neighbours are chosen by the coverage "
                "class, not by the geometry", fields)
    return (VALID, f"first K with an identical mask {q:.4f}, at the level of its "
            f"floor {floor:.4f}", fields)


def _m2_c3(c: Mapping) -> tuple[str, str, dict]:
    q = _n(c, "diag_C3_share_same_node")
    fields = {"diag_C3_share_same_node": q,
             "diag_C3_floor_draw": _n(c, "diag_C3_floor_draw"),
             "numeric_threshold": 0.90}
    if q is None:
        return (UNVERIFIABLE, "the share of neighbours of the same node is not "
                "a number", fields)
    if q >= 0.90:
        return (RECLASSIFIED,
                f"{100 * q:.1f} per cent of the K neighbours come from the same "
                "node as the query, against the declared 90 per cent: the "
                "denominator is per node and not local, so the cell "
                "measures the per-node divisor that V20 already rejected and "
                "changes row, it does not die", fields)
    return (VALID, f"share of neighbours of the same node {q:.4f}, under 0.90"
            + (f" against a draw floor of "
               f"{fields['diag_C3_floor_draw']:.4f}"
               if fields["diag_C3_floor_draw"] is not None else ""),
            fields)


def _m2_c4(c: Mapping) -> tuple[str, str, dict]:
    q = _n(c, "diag_C4_share_outside_cluster")
    fields = {"diag_C4_share_outside_cluster": q, "numeric_threshold": 0.15}
    if q is None:
        return (UNVERIFIABLE, "the share outside the cluster is not a number",
                fields)
    if q > 0.15:
        return (FAILED,
                f"{100 * q:.1f} per cent of the clean cells lie beyond the "
                "ceiling of the output, against the declared 15 per cent: the "
                "reference does not cover the test session", fields)
    return (VALID, f"clean cells outside the cluster {q:.4f}, under 0.15",
            fields)


def _m2_c5(c: Mapping) -> tuple[str, str, dict]:
    ok = _b(c, "diag_C5_sufficient_ref")
    fields = {"diag_C5_sufficient_ref": ok, "diag_n_ref": _n(c, "diag_n_ref"),
             "n_used_anchors": _n(c, "n_used_anchors"), "diag_K": _n(c, "diag_K")}
    if ok is None:
        return (UNVERIFIABLE, "the sufficiency of the reference is not "
                "written", fields)
    if not ok:
        return (FAILED,
                f"reference or anchors under 20*K (K {fields['diag_K']}, "
                f"n_ref {fields['diag_n_ref']}, anchors "
                f"{fields['n_used_anchors']}): the neighbourhood is not small "
                "compared with the reference and cannot be called local", fields)
    return (VALID, f"n_ref {fields['diag_n_ref']} and anchors "
            f"{fields['n_used_anchors']} above 20*K with K {fields['diag_K']}",
            fields)


def _m2_c6(c: Mapping) -> tuple[str, str, dict]:
    ok = _b(c, "diag_C6_identical_alpha0")
    fields = {"diag_C6_identical_alpha0": ok}
    if ok is None:
        return (UNVERIFIABLE, "the check at alpha zero is not written",
                fields)
    if not ok:
        return (FAILED,
                "with alpha = 0 the mechanism does NOT return the input scores "
                "bit for bit: the internal floor of the mechanism is not "
                "the bar, so the comparison is not paired", fields)
    return (VALID, "alpha = 0 returns the input scores bit for bit",
            fields)


def _m2_c7(c: Mapping) -> tuple[str, str, dict]:
    diff = _n(c, "c7_different_cells")
    fields = {"c7_different_cells": diff,
             "c7_changed_decision": _b(c, "c7_changed_decision"),
             "c7_denominator_relative_gap":
                 _n(c, "c7_denominator_relative_gap")}
    if diff is None:
        return (UNVERIFIABLE, "the cells that differ after the renaming are not "
                "counted", fields)
    if diff > 0:
        extra = ""
        if fields["c7_changed_decision"]:
            extra = (", and the DECISION changes: it is not only the last bit")
        return (FAILED,
                f"{int(diff)} cells differ after the renaming{extra}. The measured "
                "cause is the subsample of the anchors by INDEX on rows "
                "stacked in alphabetical order: subsample by "
                "content, or do not subsample", fields)
    return (VALID, "zero cells differ after the renaming", fields)


def _m2_c8(c: Mapping) -> tuple[str, str, dict]:
    n = _n(c, "c8_labels_in_signature")
    fields = {"c8_labels_in_signature": n}
    if n is None:
        return (UNVERIFIABLE, "the labels in the signature are not counted",
                fields)
    if n > 0:
        return (FAILED,
                f"{int(n)} label arguments in the signature of the mechanism: "
                "it is the oracle inside the model, and the number cannot be obtained "
                "in operation", fields)
    return (VALID, "no label argument in the signature", fields)


def _m2_c9(c: Mapping) -> tuple[str, str, dict]:
    d = _n(c, "diag_C9_dispersion_g")
    fields = {"diag_C9_dispersion_g": d, "numeric_threshold": 0.05}
    if d is None:
        return (UNVERIFIABLE, "the dispersion of the denominator is not a "
                "number", fields)
    if d < 0.05:
        return (INERT,
                f"the relative dispersion of the denominator is {d:.4f}, under "
                "0.05: the denominator does not move, so the mechanism is "
                "off and the cell enters the table LABELLED inert, not "
                "averaged with the active ones", fields)
    return (VALID, f"dispersion of the denominator {d:.4f}, active cell",
            fields)


CONDITIONS_M2 = (
    DeclaredCondition(
        "M2", "C1", "positive denominator and non-negative numerator",
        "cells with an undefined denominator (g <= 1e-9) equal to zero",
        "`normalize_per_density` raises ValueError on min(s) < 0; field "
        "diag_C1_cells_not_definite",
        ("diag_C1_cells_not_definite",),
        "M2_local_density.md:83",
        "PASSES on 57 runs out of 57",
        _m2_c1),
    DeclaredCondition(
        "M2", "C2", "the denominator is not the missingness vector",
        "share of squared distance from imputed coordinates <= 0.05 AND "
        "overlap of the first K neighbours with the mask alone <= 0.20",
        "`verify_C2`: fields C2_share_distance_from_imputed and "
        "C2_overlap_with_mask",
        ("C2_share_distance_from_imputed", "C2_overlap_with_mask"),
        "M2_local_density.md:84",
        "FAILED: 42.9-64.9 per cent of the squared distance comes from "
        "missing coordinates against 0.05, and 57.6-69.4 per cent of the first "
        "ten neighbours have the identical mask against a floor of "
        "14.3-16.9 per cent",
        _m2_c2),
    DeclaredCondition(
        "M2", "C2-ter", "the first K are not chosen by the coverage class",
        "share of the first K neighbours with the missingness mask identical to the "
        "query not above its floor, that is the share of rows of the "
        "reference with the same mask",
        "fields C2_first_K_with_identical_mask and "
        "C2_mask_same_row_share of `M2_c2_banco_*.csv`",
        ("C2_first_K_with_identical_mask", "C2_mask_same_row_share"),
        "M2_local_density_MEASURE.md:299",
        "ADDED WHILE MEASURING, not declared beforehand, and M2 declares it: it is needed "
        "because the second quantity of C2 does not decide. FAILED: 0.576-0.694 "
        "against a floor of 0.143-0.169, that is four times",
        _m2_c2ter),
    DeclaredCondition(
        "M2", "C3", "the denominator is local, not per node",
        "share of the K neighbours of the same node under 0.90; at 0.90 or above the "
        "cell is RECLASSIFIED, it does not fail",
        "field diag_C3_share_same_node against the draw floor "
        "1/n_nodes",
        ("diag_C3_share_same_node",),
        "M2_local_density.md:85",
        "it does not reclassify but warns: 0.604 / 0.691 / 0.737 against 0.90",
        _m2_c3),
    DeclaredCondition(
        "M2", "C4", "the reference covers the test session",
        "share of clean cells beyond the ceiling of the output <= 0.15",
        "field diag_C4_share_outside_cluster, ceiling calibrated on the reference",
        ("diag_C4_share_outside_cluster",),
        "M2_local_density.md:86",
        "A1 per point FAILED on 11 runs out of 57 (0.044/0.111/0.247); A2 and A3 "
        "pass",
        _m2_c4),
    DeclaredCondition(
        "M2", "C5", "the neighbourhood is small compared with the reference",
        "n_ref >= 20*K and n_anchors >= 20*K",
        "field diag_C5_sufficient_ref, with diag_n_ref, n_used_anchors and "
        "diag_K next to it",
        ("diag_C5_sufficient_ref",),
        "M2_local_density.md:87",
        "PASSES 57 out of 57, but tight at K=50: the poorest run has 1,322 rows "
        "and 20*K is 1,000",
        _m2_c5),
    DeclaredCondition(
        "M2", "C6", "alpha zero returns the input scores",
        "with alpha = 0 the output scores are identical to the input ones, bit "
        "for bit",
        "`verify_C6` with np.array_equal; field diag_C6_identical_alpha0",
        ("diag_C6_identical_alpha0",),
        "M2_local_density.md:88",
        "PASSES on all the measured cells",
        _m2_c6),
    DeclaredCondition(
        "M2", "C7", "invariance to renaming, bit for bit",
        "zero cells differ after renaming all the nodes",
        "`verify_C7`: the run is loaded twice, comparison by remapped "
        "key; field c7_different_cells",
        ("c7_different_cells",),
        "M2_local_density.md:89",
        "FAILED: different in 8 runs out of 8, the DECISION changes in 3 runs out of 8 "
        "(rank of the target from 67 to 27) and the denominator changes by up to "
        "444 per cent relative",
        _m2_c7),
    DeclaredCondition(
        "M2", "C8", "no oracle",
        "zero label arguments in the signature of the mechanism",
        "inspection of the signature of `normalize_per_density`; field "
        "c8_labels_in_signature",
        ("c8_labels_in_signature",),
        "M2_local_density.md:90",
        "PASSES, declared structural: the signature has no label arguments",
        _m2_c8),
    DeclaredCondition(
        "M2", "C9", "the denominator moves",
        "IQR(g)/median(g) >= 0.05; under 0.05 the cell is INERT, not failed",
        "field diag_C9_dispersion_g",
        ("diag_C9_dispersion_g",),
        "M2_local_density.md:91",
        "57 cells out of 57 ACTIVE on the robot (0.517/0.855/1.301 on A1), against the "
        "19 inert out of 45 the card expected",
        _m2_c9),
)


# --------------------------------------------------------------------------
# M3. Conformal calibration pooled across nodes
# Card of M3, five gates at lines 236, 255, 273, 297, 314, measured on the 720 cells of C2_robot.
# --------------------------------------------------------------------------
def _m3_c1(c: Mapping) -> tuple[str, str, dict]:
    npool = _n(c, "n_pool")
    nodes = _n(c, "pool_nodes")
    out = _n(c, "nodes_outside_pool")
    fields = {"n_pool": npool, "pool_nodes": nodes, "nodes_outside_pool": out,
             "dropped_nodes": _n(c, "dropped_nodes"),
             "threshold_n_pool": 1000, "node_threshold": 50}
    if npool is None or nodes is None:
        return (UNVERIFIABLE, "the pool is not counted", fields)
    if npool < 1000:
        return (FAILED,
                f"the pool has {int(npool)} rows against the declared 1,000: the "
                "shared calibration has no material", fields)
    if nodes < 50:
        return (FAILED,
                f"{int(nodes)} nodes in the pool against the declared 50: it is not "
                "a pooling, it is a node with some neighbours", fields)
    if out is not None and out > 0:
        return (FAILED,
                f"{int(out)} nodes scored OUTSIDE the pool: somebody "
                "escaped from the pool and the cell measures two lanes together",
                fields)
    return (VALID, f"pool of {int(npool)} rows over {int(nodes)} nodes, none "
            "scored outside the pool", fields)


def _m3_c2(c: Mapping) -> tuple[str, str, dict]:
    kmin = _n(c, "k_min_by")
    m = _n(c, "m_alive")
    floor = _n(c, "pool_floor")
    alpha = _n(c, "alpha")
    fields = {"k_min_by": kmin, "m_alive": m, "pool_floor": floor,
             "alpha": alpha, "k_min_bh": _n(c, "k_min_bh")}
    if kmin is None or m is None:
        return (UNVERIFIABLE, "k_min or the live nodes are not numbers", fields)
    if kmin > m:
        return (FAILED,
                f"k_min under BY is {int(kmin)} against {int(m)} live nodes: there is "
                "NO rank at which the procedure can reject, so the "
                "cell failed by arithmetic before running", fields)
    if alpha is not None and floor is not None and floor > alpha:
        return (FAILED,
                f"the floor of the p is {floor:.4g}, above alpha {alpha:.4g}: the "
                "p cannot express the declared level", fields)
    return (VALID, f"k_min {int(kmin)} nodes at the floor at the same time "
            f"against {int(m)} live ones: the rejection is reachable", fields)


def _m3_c3(c: Mapping) -> tuple[str, str, dict]:
    r = _n(c, "covgap_cal_ratio")
    fields = {"covgap_cal_ratio": r, "covgap_cal": _n(c, "covgap_cal"),
             "covgap_cal_expected": _n(c, "covgap_cal_expected"),
             "numeric_threshold": 2.0}
    if r is None:
        return (UNVERIFIABLE, "the CovGap ratio is not a number",
                fields)
    if r > 2.0:
        return (FAILED,
                f"the coverage gap of the calibration is {r:.3f} times its "
                "binomial expectation, against 2.0 declared beforehand: "
                "the alignment does not hold and the exchangeability of the pool is "
                "violated in a measured way", fields)
    return (VALID, f"measured CovGap {r:.3f} times the expected one, under 2.0",
            fields)


def _m3_c4(c: Mapping) -> tuple[str, str, dict]:
    cop = _n(c, "cop_pool")
    lo, hi = _n(c, "cop_lo"), _n(c, "cop_hi")
    fields = {"cop_pool": cop, "cop_lo": lo, "cop_hi": hi,
             "n_hold": _n(c, "n_hold")}
    if None in (cop, lo, hi):
        return (UNVERIFIABLE, "the coverage or its interval are not "
                "numbers", fields)
    if not (lo <= cop <= hi):
        return (FAILED,
                f"the coverage on the held-out clean data is {cop:.4f}, outside "
                f"the 99 per cent binomial interval [{lo:.4f}, "
                f"{hi:.4f}]: the loss of exchangeability is real and the number "
                "cannot be called «calibrated at alpha»", fields)
    return (VALID, f"coverage {cop:.4f} inside [{lo:.4f}, {hi:.4f}]", fields)


def _m3_c5(c: Mapping) -> tuple[str, str, dict]:
    diff = _n(c, "c5_different_cells")
    fields = {"c5_different_cells": diff, "c5_p_compared": _n(c, "c5_p_compared")}
    if diff is None:
        return (UNVERIFIABLE, "the cells that differ after the renaming are not "
                "counted", fields)
    if diff > 0:
        return (FAILED,
                f"{int(diff)} cells differ after the renaming: the matrix of the p, "
                "the mask of the rejected ones or the first place depend on the names",
                fields)
    return (VALID, "zero cells differ after the renaming"
            + (f", over {int(fields['c5_p_compared'])} p compared"
               if fields["c5_p_compared"] else ""), fields)


CONDITIONS_M3 = (
    DeclaredCondition(
        "M3", "C1", "the pool exists and nobody escapes from the pool",
        "n_pool >= 1,000, at least 50 nodes in the pool, zero nodes scored outside "
        "the pool",
        "columns n_pool, pool_nodes, dropped_nodes; in production the field "
        "`cal_source` of ConformalL2.decide must say `pool` on all the cells",
        ("n_pool", "pool_nodes"),
        "M3_conformal_in_common.md:236",
        "PASSES: pool and nodes above the threshold on all the cells run",
        _m3_c1),
    DeclaredCondition(
        "M3", "C2", "the floor is reachable, checked before running",
        "1/(n_pool+1) <= alpha, and a rejection rank exists: "
        "k_min = ceil(floor * H_m * m / alpha) <= m",
        "`gate_C2`, arithmetic before reading a score; columns "
        "k_min_by, k_min_bh, m_alive, pool_floor",
        ("k_min_by", "m_alive"),
        "M3_conformal_in_common.md:255",
        "CONFIRMED: with the per-node calibration a node cannot be rejected at "
        "any rank in 97.8 per cent of the cells (k_min 343-420 against 150 "
        "live nodes); with the shared calibration 3 are enough under BY",
        _m3_c2),
    DeclaredCondition(
        "M3", "C3", "the alignment holds, measured on the calibration itself",
        "measured CovGap <= 2.0 times the CovGap expected under the binomial "
        "null, with the expectation computed on the true counts of the run",
        "`gate_C3` computes the expectation in closed form, the measure and the ratio; "
        "column covgap_cal_ratio",
        ("covgap_cal_ratio",),
        "M3_conformal_in_common.md:273",
        "REJECTED: 2.249 and 2.097 against the threshold 2.0 declared beforehand",
        _m3_c3),
    DeclaredCondition(
        "M3", "C4", "the true coverage on the held-out clean data",
        "share of cells with p <= alpha inside the 99 per cent binomial interval "
        "around alpha",
        "`gate_C4` with binom.interval(0.99, N_hold, alpha); columns "
        "cop_pool, cop_lo, cop_hi, n_hold",
        ("cop_pool", "cop_lo", "cop_hi"),
        "M3_conformal_in_common.md:297",
        "REJECTED: it passes in 25-27 per cent of the cells, with 2.2 times the "
        "binomial dispersion",
        _m3_c4),
    DeclaredCondition(
        "M3", "C5", "invariance to renaming, bit for bit",
        "zero cells differ on the matrix of the p, the mask of the rejected ones, the first "
        "place and the normalised rank",
        "`gate_C5` runs the run twice with opaque labels that also change "
        "the alphabetical order; field c5_different_cells",
        ("c5_different_cells",),
        "M3_conformal_in_common.md:314",
        "PASSED: 62 columns and 25,688 identical p, attribution included",
        _m3_c5),
)


# --------------------------------------------------------------------------
# M4. The jump with respect to the parent, on the ROS graph
# Card of M4, seven gates at lines 104-110, measured on the counters of 19 runs.
# --------------------------------------------------------------------------
def _m4_g1(c: Mapping) -> tuple[str, str, dict]:
    csv_ok = _b(c, "target_in_csv")
    graph_ok = _b(c, "target_in_graph")
    fields = {"target_in_csv": csv_ok, "target_in_graph": graph_ok,
             "target_name": c.get("target_name")}
    if csv_ok is None or graph_ok is None:
        return (UNVERIFIABLE, "the presence of the target is not written",
                fields)
    if not csv_ok or not graph_ok:
        missing = ("in the CSV" if not csv_ok else "") + \
                (" and in the graph" if not graph_ok and not csv_ok else
                 ("in the graph" if not graph_ok else ""))
        return (NOT_JUDGEABLE,
                f"the target {fields['target_name']!r} has no row {missing}: "
                "there is nothing to judge, and it is not a verdict on the "
                "mechanism. The target is read ONLY from the manifest, with no "
                "fallback on the name of the run", fields)
    return (VALID, f"target {fields['target_name']!r} declared by the manifest, "
            "with a row in the CSV and in the graph", fields)


def _m4_g2(c: Mapping) -> tuple[str, str, dict]:
    g = _n(c, "target_parents")
    fields = {"target_parents": g, "phi": _n(c, "phi")}
    if g is None:
        return (UNVERIFIABLE, "the parents of the target are not counted",
                fields)
    if g == 0:
        return (FAILED,
                "the decided node has no live parent at the declared "
                f"phi ({fields['phi']}): M4-B abstains and M4-A degenerates "
                "into the ranking by score, so the graph does not enter the "
                "number", fields)
    return (VALID, f"{int(g)} live parents at phi {fields['phi']}", fields)


def _m4_g3(c: Mapping) -> tuple[str, str, dict]:
    q = _n(c, "different_jump_share")
    fields = {"different_jump_share": q, "numeric_threshold": 0.50}
    if q is None:
        return (UNVERIFIABLE, "the share of different jumps is not a number",
                fields)
    if q < 0.50:
        return (FAILED,
                f"the jump differs from the score only in {100 * q:.1f} per "
                "cent of the marked nodes, against the declared 50 per cent: the "
                "graph is doing nothing", fields)
    return (VALID, f"the jump differs from the score in {100 * q:.1f} per "
            "cent of the marked nodes", fields)


def _m4_g4(c: Mapping) -> tuple[str, str, dict]:
    r = _n(c, "m4a_rank")
    null = _n(c, "rank_null_min")
    fields = {"m4a_rank": r, "rank_null_min": null}
    if r is None or null is None:
        return (UNVERIFIABLE, "the rank or the minimum of the null are not "
                "numbers", fields)
    if r >= null:
        return (FAILED,
                f"the rank of M4-A is {int(r)} and does NOT strictly beat the "
                f"minimum of the cardinality null over the eight seeds ({int(null)}): "
                "the gain comes from subtracting a high order statistic over "
                "k peers, not from the edges of the graph", fields)
    return (VALID, f"rank {int(r)} against the minimum of the null {int(null)}",
            fields)


def _m4_g5(c: Mapping) -> tuple[str, str, dict]:
    at_ceiling = _n(c, "nodes_to_ceiling")
    target_at_ceiling = _b(c, "target_to_ceiling")
    fields = {"nodes_to_ceiling": at_ceiling, "target_to_ceiling": target_at_ceiling}
    if at_ceiling is None or target_at_ceiling is None:
        return (UNVERIFIABLE,
                "the gate wants TWO counters, how many nodes are at the ceiling "
                "ZMAX and whether the target is among them: the outcome JSON of the screening "
                "writes the first and puts the second in prose inside "
                "`gate_reasons`, so the field `target_to_ceiling` "
                "must be added", fields)
    if target_at_ceiling and at_ceiling > 1:
        return (FAILED,
                f"the target and {int(at_ceiling) - 1} other nodes are tied "
                "at the ceiling ZMAX: the comparison does not exist, it is a tie, and a "
                "tie at the ceiling counted as first place is false", fields)
    return (VALID, f"{int(at_ceiling)} nodes at the ceiling ZMAX and the target is not "
            "in a tie at the ceiling", fields)


def _m4_g6(c: Mapping) -> tuple[str, str, dict]:
    diff = _n(c, "g6_different_cells")
    fields = {"g6_different_cells": diff,
             "g6_identical_runs": _n(c, "g6_identical_runs"),
             "g6_tried_runs": _n(c, "g6_tried_runs")}
    if diff is None:
        return (UNVERIFIABLE, "the cells that differ after the renaming are not "
                "counted", fields)
    if diff > 0:
        return (FAILED,
                f"{int(diff)} cells differ after the renaming: with this "
                "gate red the WHOLE table is void, not only the cell. "
                "The two known defects are breaking ties by name and "
                "sampling the null from a list sorted by name",
                fields)
    return (VALID, "zero cells differ after the renaming, SHA-256 fingerprint "
            "on the eight bytes of every float", fields)


def _m4_g7(c: Mapping) -> tuple[str, str, dict]:
    k = _n(c, "class_cardinality")
    fields = {"class_cardinality": k, "numeric_threshold": 10}
    if k is None:
        return (UNVERIFIABLE, "the cardinality of the class is not a "
                "number", fields)
    if k < 10:
        return (FAILED,
                f"the structural class of the decided node has cardinality "
                f"{int(k)} against the declared 10: a class this fine is the "
                "name written in numbers, and the predicate becomes a hash of the "
                "name", fields)
    return (VALID, f"structural class of cardinality {int(k)}", fields)


CONDITIONS_M4 = (
    DeclaredCondition(
        "M4", "G1", "the target is declared and present",
        "the manifest declares the target and that node has a row in the CSV AND "
        "one in graph.json; otherwise NOT JUDGEABLE, not failed",
        "`evaluate_run`, fields target_in_csv and target_in_graph in plain view",
        ("target_in_csv", "target_in_graph"),
        "M4_jump_on_graph.md:104",
        "passes where run; there is no fallback of the kind «if the run is called stack_node then it is "
        "/move_group» (card line 112)",
        _m4_g1),
    DeclaredCondition(
        "M4", "G2", "the decided node has at least one live parent",
        "target_parents >= 1 at the declared phi",
        "field target_parents of the outcome JSON",
        ("target_parents",),
        "M4_jump_on_graph.md:105",
        "TRIGGERS in 18 runs out of 19 on the robot, 0 out of 16 in simulation",
        _m4_g2),
    DeclaredCondition(
        "M4", "G3", "the jump is not degenerate",
        "the jump differs from the score on at least 50 per cent of the marked "
        "nodes",
        "field different_jump_share against SHARE_NOT_DEGENERATE",
        ("different_jump_share",),
        "M4_jump_on_graph.md:106",
        "passes: 0.600 in simulation, 0 runs out of 16 rejected",
        _m4_g3),
    DeclaredCondition(
        "M4", "G4", "the rank strictly beats the cardinality null",
        "m4a_rank < minimum of the null ranks over the eight seeds; a tie with the "
        "best case of the null is not enough",
        "fields m4a_rank and rank_null_min, from the null that samples INDICES on "
        "a list of scores, not names",
        ("m4a_rank", "rank_null_min"),
        "M4_jump_on_graph.md:107",
        "TRIGGERS in 19 runs out of 19 on the robot and 16 out of 16 in simulation",
        _m4_g4),
    DeclaredCondition(
        "M4", "G5", "the target is not in a tie at the ceiling",
        "not (target at the ceiling ZMAX and nodes at the ceiling > 1)",
        "fields nodes_to_ceiling and target_to_ceiling; the second is not "
        "written as a field yet and must be added",
        ("nodes_to_ceiling", "target_to_ceiling"),
        "M4_jump_on_graph.md:108",
        "TRIGGERS in 12 runs out of 19 on the robot and 16 out of 16 in simulation; nodes at the "
        "ceiling 1/4/12 on the robot and 5/5/6 in simulation",
        _m4_g5),
    DeclaredCondition(
        "M4", "G6", "invariance to renaming, bit for bit",
        "identical scores, rank and ties; one different cell voids the WHOLE "
        "table, not only the cell",
        "`rename_check` with a SHA-256 fingerprint on the eight bytes of every float; "
        "field g6_different_cells",
        ("g6_different_cells",),
        "M4_jump_on_graph.md:109",
        "PASSES: 19 runs out of 19 in the form of the mechanism and 38 comparisons out of 38 "
        "in the strengthened form",
        _m4_g6),
    DeclaredCondition(
        "M4", "G7", "the structural class is not the name in numbers",
        "cardinality of the class of the decided node >= 10",
        "field class_cardinality against CARD_ROLE_MIN",
        ("class_cardinality",),
        "M4_jump_on_graph.md:110",
        "passes: 59 on the robot and 18 in simulation, 0 runs rejected",
        _m4_g7),
)


# --------------------------------------------------------------------------
# M5. Borrowing the correlation only, not the centre
# Card of M5, five conditions at lines 55, 63, 75, 83, 93, with the band across seeds at line 107, measured on the
# counters of the runs of C2_robot.
# --------------------------------------------------------------------------
def _m5_c1(c: Mapping) -> tuple[str, str, dict]:
    broken_correlation = _n(c, "C1_centre_bias")
    bs = _n(c, "C1_scale_bias")
    fields = {"C1_centre_bias": broken_correlation, "C1_scale_bias": bs}
    if broken_correlation is None or bs is None:
        return (UNVERIFIABLE, "the two biases are not numbers", fields)
    if broken_correlation != 0.0 or bs != 0.0:
        return (FAILED,
                f"bias on the centre {broken_correlation:.6g} and on the scale {bs:.6g} against the declared "
                "exact zero: mu and sd of the node were touched, and the "
                "mechanism that borrows the centre is the one the mandate "
                "already killed", fields)
    return (VALID, "bias on the centre and on the scale exactly zero, as by "
            "construction", fields)


def _m5_c2(c: Mapping) -> tuple[str, str, dict]:
    d2 = _n(c, "C2_d2_on_p_med")
    band = _n(c, "C2_seed_band")
    fields = {"C2_d2_on_p_med": d2, "C2_seed_band": band,
             "low_band": 0.50, "high_band": 1.50, "seed_band_threshold": 0.30}
    if d2 is None or band is None:
        return (UNVERIFIABLE, "d2/p or the band across the seeds are not numbers",
                fields)
    if not (0.50 <= d2 <= 1.50):
        return (FAILED,
                f"d2/p on the held-out clean data is {d2:.4f}, outside the declared band "
                "0.50-1.50: the borrowed reference is not honest, "
                f"and it {'inflates' if d2 > 1.5 else 'squashes'} the distance",
                fields)
    if band > 0.30:
        return (FAILED,
                f"the band of d2/p across the eight seeds is {band:.4f} against the declared "
                "0.30: the calibration is not stable and M5 is cited as "
                "unstable, not with its number", fields)
    return (VALID, f"d2/p {d2:.4f} in the band and band across the seeds {band:.4f} "
            "under 0.30", fields)


def _m5_c3(c: Mapping) -> tuple[str, str, dict]:
    lam = _n(c, "C3_median_lambda")
    fields = {"C3_median_lambda": lam, "low_band": 0.10, "high_band": 0.90}
    if lam is None:
        return (UNVERIFIABLE, "the median of lambda is not a number",
                fields)
    if lam > 0.90:
        return (FAILED,
                f"median lambda {lam:.4f} above 0.90: the reference of the node itself "
                "is destroyed and M5 IS the pool arm, so it has no right to "
                "a new name", fields)
    if lam < 0.10:
        return (FAILED,
                f"median lambda {lam:.4f} under 0.10: M5 is `mahalanobis_node_ledoit_wolf` with "
                "more rows and must be declared as such", fields)
    return (VALID, f"median lambda {lam:.4f} inside 0.10-0.90, the borrowing "
            "is not degenerate on either side", fields)


def _m5_c4(c: Mapping) -> tuple[str, str, dict]:
    ident = _b(c, "C4_identical")
    diff = _n(c, "C4_n_different_cells")
    fields = {"C4_identical": ident, "C4_n_different_cells": diff,
             "C4_max_diff": _n(c, "C4_max_diff")}
    if ident is None and diff is None:
        return (UNVERIFIABLE, "the invariance to renaming is not written",
                fields)
    if ident is False or (diff is not None and diff > 0):
        return (FAILED,
                f"the matrix of the scores does not come out identical bit for bit "
                f"({diff} different cells): the target is a sum over a "
                "set of nodes, and in floating point the addition is not "
                "associative, so the order of accumulation must come from the "
                "DATA and not from the names", fields)
    return (VALID, "scores identical bit for bit after the renaming", fields)


def _m5_c5(c: Mapping) -> tuple[str, str, dict]:
    av = _n(c, "C5_eigval_min_pre")
    fields = {"C5_eigval_min_pre": av,
             "C5_active_projection": _n(c, "C5_active_projection"),
             "label_threshold": -0.05}
    if av is None:
        return (UNVERIFIABLE, "the minimum eigenvalue is not a number", fields)
    if av < -0.05:
        return (LABELLED,
                f"minimum eigenvalue {av:.4f} under minus 0.05 before the "
                "projection: the cell has NOT failed, but the target is "
                "declared RECONSTRUCTED and the number carries that label",
                fields)
    return (VALID, f"minimum eigenvalue {av:.4f}, the target is a "
            "true correlation", fields)


CONDITIONS_M5 = (
    DeclaredCondition(
        "M5", "C1", "the centre was not borrowed",
        "centre_bias and scale_bias exactly 0.0, not a tolerance",
        "the executor recomputes mu and sd from the rows of the node and compares "
        "with np.array_equal; fields C1_centre_bias and C1_scale_bias",
        ("C1_centre_bias", "C1_scale_bias"),
        "M5_correlation_borrowed.md:55",
        "passed in the executor (0.000000 and 0.000000, 45 runs out of 45) and FAILED "
        "in the standalone meter, where scale_bias comes out exactly 1.0 on 0/57: "
        "cause diagnosed, two different paths",
        _m5_c1),
    DeclaredCondition(
        "M5", "C2", "the borrowed reference is honest on unseen clean data",
        "0.50 <= d2/p <= 1.50 on the held-out clean windows, AND band of "
        "d2/p across the eight seeds <= 0.30",
        "reference cut in two halves with 30 embargo windows, estimate "
        "on A and judgement on B; fields C2_d2_on_p_med and C2_seed_band",
        ("C2_d2_on_p_med", "C2_seed_band"),
        "M5_correlation_borrowed.md:63 and :107",
        "FAILED for instability: median d2/p 1.205 in the band on 17 runs out of 19, "
        "but median band across the seeds 0.479 against 0.30, stable only in 2 runs "
        "out of 19",
        _m5_c2),
    DeclaredCondition(
        "M5", "C3", "the borrowing is not degenerate",
        "0.10 <= median(lambda) <= 0.90; above 0.90 M5 is the pool arm, "
        "under 0.10 it is mahalanobis_node_ledoit_wolf",
        "field C3_median_lambda, with the declared side",
        ("C3_median_lambda",),
        "M5_correlation_borrowed.md:75",
        "passed on the robot (0.4497, 45 out of 45 in the band) and FAILED in "
        "simulation, where the median lambda comes out 1.0000 on 48 runs out of 48",
        _m5_c3),
    DeclaredCondition(
        "M5", "C4", "invariance to renaming, bit for bit",
        "np.array_equal on the bytes, not np.allclose",
        "mode --rename-check, which prints only the verdict of equality; "
        "fields C4_identical and C4_n_different_cells",
        ("C4_identical",),
        "M5_correlation_borrowed.md:83",
        "passed: window scores identical bit for bit on 3 runs out of 3, max "
        "diff 0.000e+00",
        _m5_c4),
    DeclaredCondition(
        "M5", "C5", "the target is a true correlation",
        "minimum eigenvalue >= 0 after the projection; under minus 0.05 before "
        "the projection the cell has not failed but the target is "
        "declared reconstructed",
        "the machine target is projected onto the SDP cone, and the executor always reports "
        "C5_eigval_min_pre and C5_active_projection",
        ("C5_eigval_min_pre",),
        "M5_correlation_borrowed.md:93",
        "not failed, but the target is DECLARED RECONSTRUCTED in 44 runs out of "
        "45: median minimum eigenvalue minus 0.1530, minimum minus 2.5062",
        _m5_c5),
)


# --------------------------------------------------------------------------
# M6. Self-history: the node against itself over time
# Card of M6, six conditions at lines 51-61, plus C1-bis added at line 113 with its declared threshold, measured on
# the counters per run.
# --------------------------------------------------------------------------
def _m6_c1(c: Mapping) -> tuple[str, str, dict]:
    r2 = _n(c, "r2_outside_fold")
    fields = {"r2_outside_fold": r2, "numeric_threshold": 0.05}
    if r2 is None:
        return (UNVERIFIABLE, "R2 outside the fold is not a number", fields)
    if r2 <= 0.05:
        return (INERT,
                f"R2 outside the fold {r2:.4f} under 0.05: there is no direction "
                "of benign drift to project out, so the PRETEXT IS "
                "INERT. It is not a failure of the arm, and only the ablation "
                "goes in the table, with a note that the pretext did not "
                "contribute", fields)
    return (VALID, f"R2 outside the fold {r2:.4f}, the pretext can be learnt", fields)


def _m6_c1bis(c: Mapping) -> tuple[str, str, dict]:
    auc = _n(c, "pair_auc_full_rank")
    fields = {"pair_auc_full_rank": auc, "numeric_threshold": 0.52, "chance": 0.5}
    if auc is None:
        return (UNVERIFIABLE, "the AUC on the pairs is not a number", fields)
    if auc <= 0.52:
        return (INERT,
                f"AUC on the pairs inside the node {auc:.4f} under 0.52, with "
                "chance at 0.5 by construction: the pretext carries no "
                "information on the order of time", fields)
    return (VALID, f"AUC on the pairs {auc:.4f}, above 0.52", fields)


def _m6_c2(c: Mapping) -> tuple[str, str, dict]:
    v = _n(c, "c2_won_out_of_six")
    fields = {"c2_won_out_of_six": v, "numeric_threshold": 4}
    if v is None:
        return (UNVERIFIABLE, "the runs won on the triage are not counted",
                fields)
    if v < 4:
        return (FAILED,
                f"the pretext beats its own ablation in {int(v)} runs out of 6 "
                "of triage, against the declared 4: the cell FAILED as a "
                "self-supervised mechanism and only the ablation goes in the "
                "table", fields)
    return (VALID, f"the pretext beats the ablation in {int(v)} runs out of 6",
            fields)


def _m6_c3(c: Mapping) -> tuple[str, str, dict]:
    q = _n(c, "judged_share")
    fields = {"judged_share": q, "numeric_threshold": 0.60,
             "n_judged_nodes": _n(c, "n_judged_nodes"),
             "n_test_nodes": _n(c, "n_test_nodes")}
    if q is None:
        return (UNVERIFIABLE, "the share of judged nodes is not a number",
                fields)
    if q <= 0.60:
        return (FAILED,
                f"the judged nodes are {100 * q:.2f} per cent of the test "
                "nodes, against the declared 60 per cent: with too few "
                "judged nodes a ranking is not a ranking. The null of the "
                "node wants at least 40 clean windows, 4 folds, 8 live columns "
                "and a scale q95-q50 above 1e-9", fields)
    return (VALID, f"judged nodes {q:.4f}, above 0.60", fields)


def _m6_c4(c: Mapping) -> tuple[str, str, dict]:
    sd = _n(c, "sd_clean_score")
    dist = _n(c, "n_distinct_scores")
    fields = {"sd_clean_score": sd, "n_distinct_scores": dist,
             "distinct_threshold": 10}
    if sd is None or dist is None:
        return (UNVERIFIABLE, "the deviation or the distinct scores are not "
                "numbers", fields)
    if sd <= 0.0 or dist < 10:
        return (FAILED,
                f"deviation of the score on the clean data {sd:.6g} and {int(dist)} "
                "distinct scores: the arm is the null floor "
                "in disguise, and it is the check that catches the 0.224",
                fields)
    return (VALID, f"deviation on the clean data {sd:.4f} and {int(dist)} scores "
            "distinct", fields)


def _m6_c5(c: Mapping) -> tuple[str, str, dict]:
    u = _n(c, "fingerprint_u")
    raw = _n(c, "raw_fingerprint")
    fields = {"fingerprint_u": u, "raw_fingerprint": raw}
    if u is None or raw is None:
        return (UNVERIFIABLE, "the two fingerprints are not numbers", fields)
    if u > raw:
        return (FAILED,
                f"the 1-NN on the vector standardised inside the node recovers "
                f"the identity in {100 * u:.2f} per cent of the cases, MORE than the "
                f"{100 * raw:.2f} per cent of the raw columns: the "
                "standardisation built an identifier instead of "
                "removing one", fields)
    return (VALID, f"standardised fingerprint {u:.4f} under the raw one "
            f"{raw:.4f}", fields)


def _m6_c6(c: Mapping) -> tuple[str, str, dict]:
    diff = _n(c, "different_cell_invariance")
    fields = {"different_cell_invariance": diff,
             "compared_nodes": _n(c, "compared_nodes"),
             "compared_rows": _n(c, "compared_rows")}
    if diff is None:
        return (UNVERIFIABLE, "the cells that differ after the renaming are not "
                "counted", fields)
    if diff > 0:
        return (FAILED,
                f"{int(diff)} cells differ after the renaming: the order "
                "of the rows must come from the data, with a closed-form solver on the "
                "full batch, not a descent in batches", fields)
    return (VALID, "zero cells differ after the renaming"
            + (f", over {int(fields['compared_nodes'])} nodes and "
               f"{int(fields['compared_rows'])} rows"
               if fields["compared_nodes"] and fields["compared_rows"]
               else ""), fields)


CONDITIONS_M6 = (
    DeclaredCondition(
        "M6", "C1", "the pretext must be learnable",
        "R2 outside the fold > 0.05; at 0.05 or under the arm is declared PRETEXT "
        "INERT, which is not a failure of the arm",
        "shared ridge evaluated on the held-out time folds; field "
        "r2_outside_fold",
        ("r2_outside_fold",),
        "M6_self_history.md:51",
        "NOT satisfied: median minus 0.1964 (min minus 9.0415, max 0.0107) on the "
        "robot and median minus 0.5461 in simulation; and the statistic is ill "
        "posed, which is why C1-bis exists",
        _m6_c1),
    DeclaredCondition(
        "M6", "C1-bis", "the AUC on the pairs inside the node",
        "AUC on the pairs «which window comes first», inside the same fold "
        "and the same node, > 0.52 with chance at 0.5 by construction",
        "field pair_auc_full_rank, plus auc_of_r_chosen",
        ("pair_auc_full_rank",),
        "M6_self_history.md:113",
        "WEAKLY satisfied on the robot (median 0.5408, 296 cells out of 360 "
        "above the threshold) and NOT satisfied in simulation (0.5118, 126 out of 328)",
        _m6_c1bis),
    DeclaredCondition(
        "M6", "C2", "the pretext must beat its own ablation",
        "first places on /move_group and median of the normalised rank both better "
        "in at least 4 runs out of 6 of triage",
        "fields c2_won_out_of_six and c2_passed",
        ("c2_won_out_of_six",),
        "M6_self_history.md:53",
        "NOT satisfied: 0 out of 6 of triage and 0 out of 45 on all of them, identical numbers "
        "on 36 runs out of 45; in simulation 0 out of 41 with identity on 41 out of 41",
        _m6_c2),
    DeclaredCondition(
        "M6", "C3", "the null of the node must exist",
        "judged nodes above 60 per cent of the test nodes; a node "
        "enters with at least 40 clean windows, 4 folds, 8 live columns and a scale "
        "of the null q95-q50 > 1e-9",
        "field judged_share, with the abstention motivated node by node",
        ("judged_share",),
        "M6_self_history.md:55",
        "NOT satisfied on EVERY cell of the robot: median 0.5621 (0.4910-0.5867), "
        "360 cells out of 360 FAILED; in simulation 0.8750 and zero failed cells",
        _m6_c3),
    DeclaredCondition(
        "M6", "C4", "the arm is not the null floor in disguise",
        "standard deviation of the system score on the clean data > 0 AND at least "
        "10 distinct node scores",
        "fields sd_clean_score and n_distinct_scores",
        ("sd_clean_score", "n_distinct_scores"),
        "M6_self_history.md:57",
        "satisfied: sd 1.399 and at least 80 distinct scores on the robot, 1.770 and "
        "27 in simulation",
        _m6_c4),
    DeclaredCondition(
        "M6", "C5", "the fingerprint check",
        "the 1-NN on the vector standardised inside the node recovers the identity "
        "LESS than the raw canonical columns",
        "fields fingerprint_u and raw_fingerprint, measured on the same runs",
        ("fingerprint_u", "raw_fingerprint"),
        "M6_self_history.md:59",
        "satisfied: u 0.2200-0.2585 against raw 0.7220-0.7550, with "
        "chance at 0.0077",
        _m6_c5),
    DeclaredCondition(
        "M6", "C6", "invariance to renaming, bit for bit",
        "zero different cells, not within a tolerance",
        "bijection over all the names of the CSV and the count redone; field "
        "different_cell_invariance",
        ("different_cell_invariance",),
        "M6_self_history.md:61",
        "satisfied: 0 different cells on 6 runs, 517 nodes and 94,945 rows on the "
        "robot; 0 on 4 runs in simulation",
        _m6_c6),
)


# --------------------------------------------------------------------------
# M7 and M7b. Per-entity quantiles, with two aggregators
# Card of M7, six gates at lines 46-51. M7b has THE SAME gates and changes only the aggregator over the cells (card
# line 307), so there is one registry. Measured on the cells of C2 on P0 for M7 and M7b.
# --------------------------------------------------------------------------
def _m7_g1(c: Mapping) -> tuple[str, str, dict]:
    q = _n(c, "share_outside_max_A")
    fields = {"share_outside_max_A": q, "numeric_threshold": 0.25,
             "n_windows_A": _n(c, "n_windows_A"),
             "n_windows_B": _n(c, "n_windows_B")}
    if q is None:
        return (UNVERIFIABLE, "the share outside the maximum of the first "
                "half is not a number", fields)
    if q >= 0.25:
        return (FAILED,
                f"the second half of the reference breaks the maximum of the "
                f"first in {100 * q:.1f} per cent of the windows, against the declared "
                "25 per cent: the reference is not stationary and "
                "the rank is invariant to the scale but NOT to the regime", fields)
    return (VALID, f"share outside the maximum of the first half {q:.4f}, under "
            "0.25", fields)


def _m7_g2(c: Mapping) -> tuple[str, str, dict]:
    m = _n(c, "m_ref_windows")
    fields = {"m_ref_windows": m, "resolution_p": _n(c, "resolution_p"),
             "numeric_threshold": 40}
    if m is None:
        return (UNVERIFIABLE, "the reference windows are not counted",
                fields)
    if m < 40:
        return (FAILED,
                f"{int(m)} reference windows against the declared 40: the "
                "resolution of the conformal p would be coarser than 0.0244 and the "
                "level cannot be expressed", fields)
    return (VALID, f"{int(m)} reference windows, resolution of the p "
            f"{fields['resolution_p']}", fields)


def _m7_g3(c: Mapping) -> tuple[str, str, dict]:
    n = _n(c, "n_judged_nodes")
    q = _n(c, "valid_row_share")
    fields = {"n_judged_nodes": n, "valid_row_share": q,
             "node_threshold": 10, "share_threshold": 0.50}
    if n is None or q is None:
        return (UNVERIFIABLE, "the judged nodes or the share of valid rows "
                "are not numbers", fields)
    if n < 10:
        return (FAILED,
                f"{int(n)} judged nodes against the declared 10: there is no "
                "ranking to make", fields)
    if q < 0.50:
        return (FAILED,
                f"valid rows {q:.4f} against the declared 0.50: half of the "
                "rows cannot be judged and the number does not cover the run", fields)
    return (VALID, f"{int(n)} judged nodes and valid rows {q:.4f}", fields)


def _m7_g4(c: Mapping) -> tuple[str, str, dict]:
    p = _n(c, "parameters_bound_to_name")
    fields = {"parameters_bound_to_name": p}
    if p is None:
        return (UNVERIFIABLE, "the parameters tied to a name are not "
                "counted", fields)
    if p != 0:
        return (FAILED,
                f"{int(p)} parameters tied to a node name: the state must "
                "die with the recording, and if it survives the mechanism "
                "carries a name from one run to the next", fields)
    return (VALID, "zero parameters tied to a name, the state dies with the "
            "recording", fields)


def _m7_g5(c: Mapping) -> tuple[str, str, dict]:
    diff = _n(c, "g5_different_cells")
    fields = {"g5_different_cells": diff, "g5_md5_before": c.get("g5_md5_before"),
             "g5_md5_after": c.get("g5_md5_after")}
    if diff is None:
        return (UNVERIFIABLE, "the cells that differ after the renaming are not "
                "counted", fields)
    if diff > 0:
        return (FAILED,
                f"{int(diff)} cells differ after the renaming: the matrix of the "
                "scores does not come out identical bit for bit", fields)
    return (VALID, "matrix of the scores identical bit for bit after the "
            "renaming, compared by md5 of the bytes", fields)


def _m7_g6(c: Mapping) -> tuple[str, str, dict]:
    n = _n(c, "g6_distinct_fingerprints")
    fields = {"g6_distinct_fingerprints": n, "g6_semi": _n(c, "g6_semi"),
             "g6_md5": c.get("g6_md5")}
    if n is None:
        return (UNVERIFIABLE, "the distinct fingerprints over the eight seeds are not "
                "counted", fields)
    if n != 1:
        return (FAILED,
                f"{int(n)} distinct fingerprints over the eight frozen seeds: the "
                "mechanism declares itself deterministic and is not, so "
                "minimum, median and maximum of the eight seeds are not three copies "
                "of the same number", fields)
    return (VALID, "a single fingerprint over the eight frozen seeds: "
            "deterministic, proved and not only declared", fields)


CONDITIONS_M7 = (
    DeclaredCondition(
        "M7", "G1", "regime: the reference is stationary",
        "the second half of the reference breaks the maximum of the first in "
        "LESS than 25 per cent of the windows",
        "`gate_of_regime`: reference split by window_id, map "
        "built on the first half and second half scored; field "
        "share_outside_max_A",
        ("share_outside_max_A",),
        "M7_quantiles_per_entity.md:46",
        "2 cells FAILED out of 45, with 0.793 and 0.429 against the ceiling 0.25; on the "
        "43 good ones 0.0000/0.0000/0.0427",
        _m7_g1),
    DeclaredCondition(
        "M7", "G2", "resolution of the conformal p",
        "at least 40 reference windows, that is p not coarser than 0.0244",
        "diag['m_ref_windows'] >= M_REF_MIN; fields m_ref_windows and "
        "resolution_p",
        ("m_ref_windows",),
        "M7_quantiles_per_entity.md:47",
        "passes: 41 / 101 / 233 windows and resolution 0.0043 / 0.0098 / 0.0238 "
        "on the 43 good cells",
        _m7_g2),
    DeclaredCondition(
        "M7", "G3", "judgeability'",
        "at least 10 judged nodes AND at least 50 per cent of valid rows",
        "count on the scored rows; fields n_judged_nodes and "
        "valid_row_share",
        ("n_judged_nodes", "valid_row_share"),
        "M7_quantiles_per_entity.md:48",
        "passes: 80 / 87 / 100 judged nodes out of 146-167 live ones and valid rows "
        "0.5516 / 0.5820 / 0.6705. The threshold 0.50 was fixed AFTER the "
        "probe and BEFORE the forecast, on clean data, because at 0.60 the "
        "robot would be rejected by construction (card line 57)",
        _m7_g3),
    DeclaredCondition(
        "M7", "G4", "no names in the state",
        "zero parameters tied to a name, and the state dies with the recording",
        "the state is local to `run_run`, no module variable "
        "keeps it; field parameters_bound_to_name",
        ("parameters_bound_to_name",),
        "M7_quantiles_per_entity.md:49",
        "passes: 0 in all the 43 cells",
        _m7_g4),
    DeclaredCondition(
        "M7", "G5", "invariance to renaming, bit for bit",
        "matrix of the scores identical bit for bit, compared by md5 of the "
        "bytes and not within a tolerance",
        "mode `invariance`; field g5_different_cells",
        ("g5_different_cells",),
        "M7_quantiles_per_entity.md:50",
        "passes: identical on 2 runs, 0 different cells on 158 and 154 nodes, the same md5 "
        "before and after (card line 214)",
        _m7_g5),
    DeclaredCondition(
        "M7", "G6", "determinism over the eight seeds",
        "a single fingerprint over the eight frozen seeds",
        "mode `seeds`: one fingerprint out of 8; field g6_distinct_fingerprints",
        ("g6_distinct_fingerprints",),
        "M7_quantiles_per_entity.md:51",
        "passes: a single md5 over the eight seeds, 1da2e31e3d0f3cf4eb5154d3529dc7a6 "
        "for M7b (card line 333)",
        _m7_g6),
)


# --------------------------------------------------------------------------
# M8. SET output with a guarantee
# Card of M8, four conditions at lines 44, 101, 109, 115, the revision of C2 at line 276 and the primary number at
# line 188, measured on the counters of the robot runs.
# --------------------------------------------------------------------------
def _m8_c1(c: Mapping) -> tuple[str, str, dict]:
    floor = _n(c, "c1_floor")
    bar = _n(c, "c1_rank1_bar")
    fields = {"c1_floor": floor, "c1_rank1_bar": bar,
             "r_episode": _n(c, "r_episode"), "n_cal": _n(c, "n_median_cal"),
             "m_candidates": _n(c, "m_candidates")}
    if floor is None or bar is None:
        return (UNVERIFIABLE, "the reachable floor or the bar of "
                "rank 1 are not numbers", fields)
    if floor > bar:
        return (FAILED,
                f"the reachable floor of the combination is {floor:.4g}, above "
                f"the bar of rank 1 ({bar:.4g}): no node can be "
                "rejected at any rank and the set is empty by "
                "arithmetic, so the cell failed BEFORE running",
                fields)
    return (VALID, f"floor {floor:.4g} under the bar of rank 1 "
            f"{bar:.4g}: the rejection is reachable", fields)


def _m8_c2_declared(c: Mapping) -> tuple[str, str, dict]:
    rmax = _n(c, "c2_rho_max")
    fields = {"c2_rho_max": rmax, "numeric_threshold": 0.05,
             "n_cal": _n(c, "n_median_cal")}
    if rmax is None:
        return (UNVERIFIABLE, "the maximum autocorrelation is not a number",
                fields)
    if rmax > 0.05:
        return (FAILED,
                f"maximum lag-1 autocorrelation across the nodes {rmax:.4f} against "
                "the threshold 0.05 declared beforehand. THIS THRESHOLD WAS "
                "WITHDRAWN by its author, because its null "
                "under EXACT independence is 0.272-0.423 at n_cal 40-105: "
                "a threshold that no data can satisfy is not a "
                "condition. The condition in force is C2a and C2b", fields)
    return (VALID, f"maximum autocorrelation {rmax:.4f} under 0.05", fields)


def _m8_c2a(c: Mapping) -> tuple[str, str, dict]:
    q = _n(c, "c2_dependent_node_share")
    fields = {"c2_dependent_node_share": q, "numeric_threshold": 0.25,
             "c2_target_passes": _b(c, "c2_target_passes")}
    if q is None:
        return (UNVERIFIABLE, "the share of dependent nodes is not a "
                "number", fields)
    if q > 0.25:
        return (FAILED,
                f"{100 * q:.1f} per cent of the nodes break |rho| <= "
                "3/sqrt(n_cal) and go to Bonferroni inside the node, against the declared "
                "25 per cent: too large a part of the cell cannot be "
                "treated with Fisher", fields)
    return (VALID, f"dependent nodes {q:.4f}, under 0.25"
            + ("; and the target passes C2a, so the revision is not a way "
               "of not seeing it" if fields["c2_target_passes"] else ""), fields)


def _m8_c2b(c: Mapping) -> tuple[str, str, dict]:
    med = _n(c, "c2_median_rho")
    threshold = _n(c, "c2_threshold_median_rho")
    fields = {"c2_median_rho": med, "c2_threshold_median_rho": threshold}
    if med is None or threshold is None:
        return (UNVERIFIABLE, "the median of rho or its threshold are not "
                "numbers", fields)
    if med > threshold:
        return (FAILED,
                f"the median of the lag-1 autocorrelation is {med:.4f}, above "
                f"1.5/sqrt(n_cal) = {threshold:.4f}: the typical node is "
                "dependent, not a minority", fields)
    return (VALID, f"median of rho {med:.4f} under 1.5/sqrt(n_cal) = "
            f"{threshold:.4f}, that is the typical node cannot be told apart "
            "from independence", fields)


def _m8_c3(c: Mapping) -> tuple[str, str, dict]:
    ok = _b(c, "c3_intact_channel")
    fields = {"c3_intact_channel": ok,
             "channel_vus_pr": _n(c, "channel_vus_pr"),
             "channel_fpr": _n(c, "channel_fpr"),
             "channel_range_f1": _n(c, "channel_range_f1")}
    if ok is None:
        return (UNVERIFIABLE, "the integrity of the channel is not written",
                fields)
    if not ok:
        return (FAILED,
                "VUS-PR, range F1, FPR or y_pred moved: M8 sits downstream "
                "of the detection and must not touch it. If it moves, somebody "
                "will read a decision mechanism as a gain of "
                "ordering", fields)
    return (VALID, "detection channel identical bit for bit: M8 did not "
            "touch VUS-PR, range F1, FPR or y_pred", fields)


def _m8_c4(c: Mapping) -> tuple[str, str, dict]:
    diff = _n(c, "c4_different_fields")
    fields = {"c4_different_fields": diff, "c4_tried_runs": _n(c, "c4_tried_runs")}
    if diff is None:
        return (UNVERIFIABLE, "the fields that differ after the renaming are not "
                "counted", fields)
    if diff > 0:
        return (FAILED,
                f"{int(diff)} fields differ after the renaming: the vector of the p, "
                "the one of the e or the set S reported back depend on the "
                "names", fields)
    return (VALID, "p, e and the set S identical after the renaming"
            + (f", on {int(fields['c4_tried_runs'])} runs"
               if fields["c4_tried_runs"] else ""), fields)


CONDITIONS_M8 = (
    DeclaredCondition(
        "M8", "C1", "the arithmetic gate of the reachable step",
        "reachable floor of the combination <= bar of rank 1 "
        "(alpha/(H_m*m) under BY, alpha/m under BH, m/alpha for e-BH)",
        "`gate_aritmetico`, computed BEFORE running; fields c1_floor, "
        "c1_rank1_bar, r_episode, n_median_cal, m_candidates",
        ("c1_floor", "c1_rank1_bar"),
        "M8_guaranteed_ensemble.md:44",
        "17 valid cells and 5 FAILED out of 22, 4 of them by arithmetic: with the "
        "shortest reference and the shortest episode the door is closed",
        _m8_c1),
    DeclaredCondition(
        "M8", "C2", "independence between the windows of the same node, as "
                    "declared and then WITHDRAWN",
        "maximum |lag-1 autocorrelation| across the nodes under 0.05",
        "autocorrelation of the p of every node on the clean reference, per "
        "fold; field c2_rho_max",
        ("c2_rho_max",),
        "M8_guaranteed_ensemble.md:101",
        "FAILED as declared: maximum 0.641-0.859 against 0.05. And the threshold "
        "was ill posed, because its null under exact independence is "
        "0.272-0.423 at n_cal 40-105: the author withdrew it by looking at the null "
        "of the statistic, not at a result (card lines 250-274)",
        _m8_c2_declared, in_force=False),
    DeclaredCondition(
        "M8", "C2a", "independence per node, the condition in force",
        "share of nodes with |rho| > 3/sqrt(n_cal) not above 0.25; whoever "
        "breaks it goes to Bonferroni inside the node",
        "fields c2_dependent_node_share and c2_target_passes",
        ("c2_dependent_node_share",),
        "M8_guaranteed_ensemble.md:276",
        "passes, and the check that makes it legitimate is measured: /move_group "
        "passes C2a in 18 runs out of 18, with |rho| 0.034-0.307 against thresholds "
        "0.293-0.507 (card line 278)",
        _m8_c2a),
    DeclaredCondition(
        "M8", "C2b", "the typical node is not dependent",
        "median of the lag-1 autocorrelation not beyond 1.5/sqrt(n_cal)",
        "fields c2_median_rho and c2_threshold_median_rho, with the threshold computed "
        "on the true n_cal of the run",
        ("c2_median_rho", "c2_threshold_median_rho"),
        "M8_guaranteed_ensemble.md:276",
        "passes: measured median 0.098-0.150 against the null 1/sqrt(n_cal) of "
        "0.098-0.158, that is under its null in three runs out of four "
        "(card lines 268-272)",
        _m8_c2b),
    DeclaredCondition(
        "M8", "C3", "the detection channel was not touched",
        "VUS-PR, range F1, FPR and the vector y_pred identical bit for bit to "
        "those of the channel M8 rests on",
        "np.array_equal on y_pred and exact equality of the floats on the three "
        "metrics; field c3_intact_channel",
        ("c3_intact_channel",),
        "M8_guaranteed_ensemble.md:109",
        "verified on 17 out of 17, 28 out of 28 and 36 out of 36 cells",
        _m8_c3),
    DeclaredCondition(
        "M8", "C4", "invariance to renaming, bit for bit",
        "p per node, vector of the e and set S reported back identical; "
        "np.array_equal and equality of sets, not a tolerance",
        "renaming in reverse alphabetical order with labels /n0000...; field "
        "c4_different_fields over 19 compared fields",
        ("c4_different_fields",),
        "M8_guaranteed_ensemble.md:115",
        "PASSES 18 out of 18, proved not vacuous on four axes",
        _m8_c4),
)


# --------------------------------------------------------------------------
# M8, the primary number: zero non-empty sets on the clean blocks
# --------------------------------------------------------------------------
def upper_limit_95(non_empty: int, blocks: int) -> Optional[float]:
    """The one-sided 95 per cent upper limit on a proportion.

    At zero events it is the rule of three in its exact form, `1 - 0.05 ** (1/N)`: with 147 blocks and zero non-empty sets the true value lies below 2.02 per cent. Above zero events Clopper-Pearson is needed, taken here from scipy; if scipy is not there the limit is not invented and None is returned, because an approximate limit next to a declared alpha is worse than no limit.
    """
    if blocks <= 0:
        return None
    if non_empty <= 0:
        return float(1.0 - 0.05 ** (1.0 / blocks))
    try:
        from scipy.stats import beta  # noqa: PLC0415
    except ImportError:
        return None
    return float(beta.ppf(0.95, non_empty + 1, blocks - non_empty))


def check_m8_empty_set_on_clean(non_empty: int, blocks: int,
                                         alpha: float = 0.1) -> Verdict:
    """THE PRIMARY NUMBER OF M8, and the only one the constant node does not tie.

    Threshold declared before measuring: share of non-empty sets on the clean windows BELOW 0.10 with BY at alpha 0.1, and the prediction is refuted above 0.25 (card of M8, line 188). An attributor that always answers `/move_group` answers `/move_group` on the clean data too, so on this axis it gets 1.0000 and cannot be repaired.

    It is an AGGREGATE condition, not a cell condition: a single cell has a median of one clean block, so the count is made by summing the blocks of all the cells.
    """
    share = (float(non_empty) / float(blocks)) if blocks else None
    lim = upper_limit_95(int(non_empty), int(blocks))
    fields = {"clean_not_empty": int(non_empty), "clean_blocks": int(blocks),
             "share_clean": share, "limit_upper_95": lim,
             "alpha": float(alpha), "confirmation_threshold": 0.10,
             "refutation_threshold": 0.25,
             "constant_node_floor": 1.0,
             "source": "M8_guaranteed_ensemble.md:188"}
    name = "primary number: non-empty sets on the clean data"
    if blocks <= 0:
        return Verdict("M8", name, UNVERIFIABLE,
                        "zero clean blocks: the primary number cannot be "
                        "computed, and it is the case of the creep class, where with r "
                        "from 93 to 133 windows the reference does not contain a "
                        "disjoint block of that length", {}, fields)
    if share > 0.25:
        return Verdict("M8", name, FAILED,
                        f"non-empty sets on the clean data {non_empty} out of "
                        f"{blocks}, share {share:.4f} above 0.25: M8 does not have "
                        "the property it exists for, and it is reported as failed "
                        "even with a high coverage", {}, fields)
    if lim is not None and lim <= alpha:
        return Verdict("M8", name, VALID,
                        f"{non_empty} non-empty sets out of {blocks} clean "
                        f"blocks, share {share:.4f}, 95 per cent upper limit "
                        f"{lim:.4f} against alpha {alpha:g}, and against "
                        "1.0000 of the constant node", {}, fields)
    if share < 0.10:
        return Verdict("M8", name, LABELLED,
                        f"share {share:.4f} under 0.10 as predicted, but the "
                        f"95 per cent upper limit ({lim}) does not lie "
                        f"under alpha {alpha:g}: the number holds and carries "
                        "the note that the clean blocks are not enough to close it",
                        {}, fields)
    return Verdict("M8", name, LABELLED,
                    f"share {share:.4f} between the two declared thresholds 0.10 and "
                    "0.25: neither confirmed nor refuted, and the cell carries "
                    "the label instead of a verdict", {}, fields)


# --------------------------------------------------------------------------
# THE REPAIR OF C5, three lines, and the repository is NOT touched
# --------------------------------------------------------------------------
def pool_stacked_by_content(X, groups, col_metrics, metric_index):
    """`pooled_training_samples` with the rows sorted by CONTENT.

    THE DEFECT. `pooled_training_samples` (`maha_node.py:111-132`) stacks the blocks with `for node in sorted(groups)`, that is in ALPHABETICAL order of the node names. The rows of the canonical model change place when the nodes are renamed, and `LedoitWolf` sums in floating point, where addition is not associative: the covariance changes in the last bit. It is the isolated cause of the failure of C5 of M1, measured on three independent cards (M1, M2 and the verdict of the eight).

    THE REPAIR. Stack by content: `np.lexsort` on the columns puts the rows in an order that depends ONLY on the numbers, so two different node orders give the same matrix bit for bit. Three lines, and the measurement says they are enough: identical covariance, identical `d_mean` and `d_std`.

    WHY IT LIVES HERE AND NOT IN THE MODEL. The model module is not modified. The executor of the eight mechanisms calls this function instead of the repository's when it wants the invariant canonical lane, and the outcome row declares it with `pool_per_contenuto=True`: a number obtained with the repair and one obtained without it are not the same cell.

    It does NOT change the statistical result: the stacked matrix is the same multiset of rows, so medians, covariance and distances are the same up to the order of summation. The only change is that they stop depending on the names.
    """
    from ros2_anomaly.detectors.broken_correlation.models.maha_node import pooled_training_samples
    out = pooled_training_samples(X, groups, col_metrics, metric_index)
    if out is None:
        return None
    samples, medians = out
    return samples[np.lexsort(samples.T[::-1])], medians


# --------------------------------------------------------------------------
# The registry of the eight, and how it is used
# --------------------------------------------------------------------------
# M7b has no registry of its own: the card declares that the gates are those of M7 and that only the aggregator over
# the cells changes (card of M7, line 307). Giving M7b six new conditions with the same numbers would mean
# having two copies that can diverge.
# ------------------------------------------------- M12 and M13, the few-shot ones
# The two conditions are IDENTICAL for the flat and for the deep one, on purpose: M13 is M12 with the deep embedding in
# place of the 43 weights, and if the gates were different the comparison between the two numbers would not measure
# the price of the network but the difference between two rulebooks.

def _m12_g1(c: Mapping) -> tuple[str, str, dict]:
    """G1: the prototype has a real centre, not a disguised value.

    The prototype is built column by column, and a column voted by few rows is not a centre.
    """
    v = _n(c, "medians_votes")
    n = _n(c, "n_test_rows")
    fields = {"medians_votes": v, "n_test_rows": n,
              "vote_threshold": 10, "row_threshold": 50}
    if v is None or n is None:
        return (UNVERIFIABLE,
                "medians_votes or n_test_rows are not in the row", fields)
    if n < 50:
        return (FAILED, f"{int(n)} test rows against the declared 50",
                fields)
    if v < 10:
        return (FAILED, f"the prototype has {int(v)} median votes per column "
                "against the declared 10: it is not a centre", fields)
    return (VALID, f"{int(n)} test rows, {int(v)} median votes per "
            "column", fields)


def _m12_g2(c: Mapping) -> tuple[str, str, dict]:
    """G2: it is not reading the mask of absences. It is the gate that matters.

    42.4 per cent of the cells are all empty, and that pattern of absences is an identity fingerprint: the first ten neighbours given by the embedding coincide at 41 per cent with those given by the binary vector of absences ALONE, against a random-draw floor of 0.068. If the rank correlation between score and cardinality is high, the mechanism orders the nodes by how many metrics they populate: it is the trap that killed M9.
    """
    v = _n(c, "mask_selectivity")
    fields = {"mask_selectivity": v, "numeric_threshold": 0.5,
              "draw_floor": 0.068}
    if v is None:
        return (UNVERIFIABLE,
                "the selectivity of the mask was not computed", fields)
    if v != v:
        return (UNVERIFIABLE, "fewer than 30 live rows: the selectivity cannot "
                "be computed on this run", fields)
    if v > 0.5:
        return (FAILED, f"the cardinality alone explains {v:.3f} of the score "
                "against the ceiling 0.5: it is reading the identity of the node instead "
                "of its behaviour", fields)
    return (VALID, f"the cardinality explains {v:.3f} of the score, under the "
            "ceiling 0.5", fields)


CONDITIONS_M12 = (
    DeclaredCondition(
        "M12", "G1", "the prototype has a real centre",
        "at least 50 test rows and at least 10 median votes per column",
        "gate() in M12_few_shot; fields medians_votes and n_test_rows",
        ("medians_votes", "n_test_rows"),
        "M12_few_shot.py, docstring of gate()",
        "not part of the screening of the eight. Tried on C1_sim "
        "P0, 3 good cells out of 3, with 41-233 reference windows",
        _m12_g1),
    DeclaredCondition(
        "M12", "G2", "it does not read the mask of the absences",
        "rank correlation between score and cardinality not above 0.5",
        "mask_selectivity() in M12_few_shot; field mask_selectivity",
        ("mask_selectivity",),
        "M12_few_shot.py, docstring of mask_selectivity()",
        "not part of the screening of the eight. The random-draw floor of the "
        "overlap between neighbours is 0.068 and the measure on our data is "
        "0.41: without this gate the trap passes and the number comes out pretty",
        _m12_g2),
)

CONDITIONS_M13 = tuple(
    DeclaredCondition("M13", c.code, c.name, c.threshold, c.how_measured,
                      c.fields, c.source, c.outcome_17_october, c.test)
    for c in CONDITIONS_M12)


# M14, M15 and M16 declare the same two conditions as M12, and for the same reason as M13: they
# emit a ranking of nodes with the common adapter (run_mechanisms._run_adapter), which writes the same counters,
# medians_votes, n_test_rows and mask_selectivity, and the mask-fingerprint trap is the same. Copies by
# construction, not rewritten: if the threshold of G2 changes in M12, it changes for all of them. On C2, M14 and the
# affine M15 have selectivity 0.70-0.75, above the 0.5 ceiling: G2 rejects them, and that is the gate doing its job.
def _copy_conditions(mechanism: str) -> tuple[DeclaredCondition, ...]:
    return tuple(
        DeclaredCondition(mechanism, c.code, c.name, c.threshold,
                          c.how_measured, c.fields, c.source,
                          c.outcome_17_october, c.test)
        for c in CONDITIONS_M12)


CONDITIONS_M14 = _copy_conditions("M14")
CONDITIONS_M15 = _copy_conditions("M15")
CONDITIONS_M16 = _copy_conditions("M16")


# The name stays: worker.py and run_mechanisms.py refer to it, and the keys are mechanism names written in the cells.
CONDITIONS_MECHANISMS: dict[str, tuple[DeclaredCondition, ...]] = {
    "M1": CONDITIONS_M1,
    "M2": CONDITIONS_M2,
    "M3": CONDITIONS_M3,
    "M4": CONDITIONS_M4,
    "M5": CONDITIONS_M5,
    "M6": CONDITIONS_M6,
    "M7": CONDITIONS_M7,
    "M7b": CONDITIONS_M7,
    "M8": CONDITIONS_M8,
    "M12": CONDITIONS_M12,
    "M13": CONDITIONS_M13,
    # screening
    "M14": CONDITIONS_M14,
    "M15": CONDITIONS_M15,
    "M16": CONDITIONS_M16,
}


def mechanism_names() -> tuple[str, ...]:
    """The names the model catalogue may write in `internal_condition`."""
    return tuple(CONDITIONS_MECHANISMS)


def conditions_of(mechanism: str) -> tuple[DeclaredCondition, ...]:
    """The conditions declared by a mechanism. An unknown name raises."""
    if mechanism not in CONDITIONS_MECHANISMS:
        raise KeyError(
            f"unknown mechanism: {mechanism!r}. Those with conditions "
            f"in production are {', '.join(mechanism_names())}")
    return CONDITIONS_MECHANISMS[mechanism]


def check_mechanism(mechanism: str, counters: Mapping,
                    historical: bool = False) -> list[Verdict]:
    """All the conditions of a mechanism on the counters of a cell.

    Returns one verdict per condition, in the order in which the card declared them. It does not decide the cell's outcome: `mechanism_outcome` does that, and the ledger row carries both.

    `historical=True` adds the conditions WITHDRAWN by their authors, which do not act as gates: it serves to read the history of a threshold, not to reject a cell.
    """
    return [_verdict(cd, counters) for cd in conditions_of(mechanism)
            if historical or cd.in_force]


def mechanism_outcome(verdicts: Sequence[Verdict]) -> tuple[str, dict]:
    """The outcome of a cell with many conditions, plus the fields for the ledger.

    The MOST SEVERE state wins, in the order of `SEVERITY`. The fields carry one column per condition (`ci_C3_state`), so a failed cell says WHICH condition rejected it and with which number, without reopening the files.
    """
    fields: dict = {}
    for v in verdicts:
        code = v.condition.split()[0] if v.condition else "?"
        fields[f"ci_{code}_state"] = v.state
        fields[f"ci_{code}_reason"] = v.reason
        for k, val in v.outcome_fields.items():
            if k not in ("threshold", "source"):
                fields[f"ci_{code}_{k}"] = val
    for state in SEVERITY:
        culprits = [v for v in verdicts if v.state == state]
        if not culprits:
            continue
        if state == VALID:
            fields["ci_outcome"] = "ok"
            fields["ci_conditions_passed"] = len(culprits)
            return "ok", fields
        fields["ci_outcome"] = state
        fields["ci_worst_condition"] = culprits[0].condition
        fields["ci_worst_reason"] = culprits[0].reason
        fields["ci_enters_in_table"] = state not in EXCLUDED_FROM_TABLE
        return state, fields
    return UNVERIFIABLE, {"ci_outcome": UNVERIFIABLE,
                          "ci_worst_reason":
                              "no condition verified"}


def single_mechanism_verdict(mechanism: str, counters: Mapping,
                             **kw) -> Verdict:
    """The conditions of a mechanism summarised in ONE verdict.

    `check` needs it, because by contract it returns only one. The verdict carries the most severe state and, in the fields, one column per condition: so a ledger row says which threshold fell and with which number even when the cell has nine conditions.
    """
    verdicts = check_mechanism(mechanism, counters, **kw)
    state, fields = mechanism_outcome(verdicts)
    worst = fields.get("ci_worst_condition", "all passed")
    return Verdict(
        arm=mechanism,
        condition=f"{len(verdicts)} conditions declared in the card",
        state=(VALID if state == "ok" else state),
        reason=(fields.get("ci_worst_reason")
                or f"all {len(verdicts)} conditions are satisfied"),
        counters=dict(counters),
        outcome_fields={"worst_condition": worst, **fields})


def conditions_table() -> list[dict]:
    """The conditions of the eight as rows, for the written table of the conditions.

    The document's table is generated from here and is not written by hand: a threshold copied by hand diverges from the code that applies it, and then nobody knows which of the two holds.
    """
    rows = []
    for mech, conds in CONDITIONS_MECHANISMS.items():
        if mech == "M7b":
            continue
        for cd in conds:
            rows.append({"mechanism": mech, "code": cd.code,
                         "condition": cd.name, "threshold": cd.threshold,
                         "as_si_measure": cd.how_measured,
                         "fields": ", ".join(cd.fields), "source": cd.source,
                         "in_force": cd.in_force,
                         "outcome_17_october": cd.outcome_17_october})
    return rows


# --------------------------------------------------------------------------
# From the mechanisms' files to the declared names: one place for the translations
# --------------------------------------------------------------------------
# The eight write their counters with the names they chose, and two of them write them with alpha inside the name
# (`cop_pool_0.1`). The translations live here and not inside the tests: so the executor uses the same ones, and a
# counter that changes name is fixed in one place.
TRANSLATIONS: dict[str, dict[str, str]] = {
    "M3": {"cop_pool_0.1": "cop_pool", "cop_lo_0.1": "cop_lo",
           "cop_hi_0.1": "cop_hi"},
    # Two paths write the same counters with two prefixes: the standalone measurer without prefix, the executor with
    # `st_`. The two cells are NOT the same cell, and C1 proves it: 0.0 in the executor and 1.0 in the measurer.
    "M5": {"C2_d2_on_p_M5_med": "C2_d2_on_p_med",
           "C2_band_seeds_M5": "C2_seed_band",
           "st_C1_bias_centre": "C1_centre_bias",
           "st_C1_scale_bias": "C1_scale_bias",
           "st_C3_median_lambda": "C3_median_lambda",
           "st_C5_eigval_min_pre": "C5_eigval_min_pre"},
    "M6": {"measured_raw_fingerprint": "raw_fingerprint",
           "different_node_cells": "different_cell_invariance"},
    # On the bench a missing coordinate is worth the POOL MEDIAN, that is a constant, while in the card's
    # representation it was worth zero and did not contribute. It is the same quantity under a different name, and M2
    # writes it by itself in the row "median share of squared distance from missing coordinates, threshold <= 0.05".
    "M2": {"C2_share_distance_from_constants": "C2_share_distance_from_imputed"},
}


def translate(mechanism: str, row: Mapping) -> dict:
    """The mechanism's row with the names the conditions declare.

    The fields without a translation pass unchanged: translating does not mean filtering, and a condition that does not find its field must say so.
    """
    mapping = TRANSLATIONS.get(mechanism, {})
    out = dict(row)
    for src, dst in mapping.items():
        if src in row and dst not in row:
            out[dst] = row[src]
    return out


# --------------------------------------------------------------------------
# The self-tests of the eight, on the real data
# --------------------------------------------------------------------------
def _read_csv(p: Path) -> list[dict]:
    import csv  # noqa: PLC0415
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def _count(verdicts_per_cell: Sequence[tuple[str, str]]) -> dict:
    out: dict = {}
    for _, state in verdicts_per_cell:
        out[state] = out.get(state, 0) + 1
    return out


def _cell_line(name: str, state: str, reason: str, width: int = 50,
               from_right: bool = True) -> str:
    """One outcome line. Run names are cut on the left, because the tail tells them apart; condition names on the
    right, because the head tells them apart.
    """
    label = {VALID: "ok", FAILED: "FAILED",
             UNVERIFIABLE: "unverif.", NOT_JUDGEABLE: "not judg.",
             INERT: "INERT", RECLASSIFIED: "RECLASS.",
             LABELLED: "labelled"}.get(state, state)
    short = name[-width:] if from_right else name[:width]
    return f"    {short:{width}s} {label:11s} {reason[:100]}"


def _reference_matrix(ds: Path, run: str):
    """The reference matrix of a run, in the shape `maha_node` wants.

    One column per (node, metric) pair and a `series_meta` indexed on the column names. It is the same preparation as `main`, and it is needed because the test of the C5 repair must run on the REAL pool of a real run.
    """
    import pandas as pd  # noqa: PLC0415
    from ros2_anomaly.data import build_campaign_bench as cbc  # noqa: PLC0415
    met = list(cbc.METRICS)
    meta = json.loads((ds / "P0" / run / "meta.json").read_text())
    df = _load_matrix(ds, meta["baseline_session"], met)
    long = df.melt(id_vars=["window_id", "node_name"], value_vars=met,
                   var_name="metric", value_name="v")
    long["col"] = long["node_name"] + "::" + long["metric"]
    wide = long.pivot_table(index="window_id", columns="col", values="v",
                            aggfunc="mean").sort_index()
    columns = [str(c) for c in wide.columns]
    sm = pd.DataFrame(
        {"node_name": [c.split("::", 1)[0] for c in columns],
         "metric": [c.split("::", 1)[1] for c in columns]}, index=columns)
    return wide.to_numpy(float), sm, meta


def check_c5_repair(ds: Path, run: str) -> bool:
    """C5 of M1: the measured cause and the repair, on the real pool of a run.

    First: the same set of rows stacked in two different name orders gives a different covariance, and that is the failure of C5.
    Second: stacking by content the bytes coincide, and that is the repair.
    """
    from sklearn.covariance import LedoitWolf  # noqa: PLC0415
    from ros2_anomaly.detectors.broken_correlation.models.maha_node import MahaNodeModel, pooled_training_samples

    Xw, sm, _ = _reference_matrix(ds, run)
    mod = MahaNodeModel()
    mod.fit(Xw, sm)
    nodes = sorted(mod._groups)
    print(f"    run {run}")
    print(f"    {Xw.shape[0]} windows by {Xw.shape[1]} series, "
          f"{len(nodes)} nodes in the pool")

    # The permutation of C5: every node takes the name of the next one, so the alphabetical order of the NEW names
    # stacks THE SAME blocks in another order. The data does not change by one bit: only the names change.
    perm = dict(zip(nodes, list(nodes[1:]) + [nodes[0]]))
    perm_groups = {perm[n]: mod._groups[n] for n in nodes}

    A, _ = pooled_training_samples(Xw, mod._groups, mod._col_metrics,
                                   mod._metric_index)
    B, _ = pooled_training_samples(Xw, perm_groups, mod._col_metrics,
                                   mod._metric_index)
    print(f"    same shapes: {A.shape} and {B.shape}")
    print(f"    1. identical rows in the two stacking orders     : "
          f"{np.array_equal(A, B)}")
    la, lb = LedoitWolf().fit(A), LedoitWolf().fit(B)
    equal_before = np.array_equal(la.covariance_, lb.covariance_)
    dmax = float(np.max(np.abs(la.covariance_ - lb.covariance_)))
    print(f"       covariance identical bit for bit              : "
          f"{equal_before} | max|diff| {dmax:.3e}")

    C, _ = pool_stacked_by_content(Xw, mod._groups, mod._col_metrics,
                                   mod._metric_index)
    D, _ = pool_stacked_by_content(Xw, perm_groups, mod._col_metrics,
                                   mod._metric_index)
    equal_rows = np.array_equal(C, D)
    lc, ld = LedoitWolf().fit(C), LedoitWolf().fit(D)
    equal_after = np.array_equal(lc.covariance_, ld.covariance_)
    print(f"    2. with the repair, identical rows               : "
          f"{equal_rows}")
    print(f"       covariance identical bit for bit              : "
          f"{equal_after}")
    from ros2_anomaly.detectors.broken_correlation.models.maha_node import dist_stats  # noqa: PLC0415
    dc = np.sqrt(np.maximum(lc.mahalanobis(C), 0.0))
    dd = np.sqrt(np.maximum(ld.mahalanobis(D), 0.0))
    print(f"       d_mean and d_std identical                    : "
          f"{dist_stats(dc) == dist_stats(dd)}  {dist_stats(dc)}")
    print(f"       shrinkage identical                           : "
          f"{lc.shrinkage_ == ld.shrinkage_}")
    outcome = (not equal_before) and equal_rows and equal_after
    print("    -> the cause is the ORDER OF THE ROWS, not the name, and the "
          "three-line repair holds up to the measurement" if outcome else
          "    -> WARNING: the test did not reproduce the defect, and it must be "
          "reread before trusting the repair")
    return outcome


def mechanism_checks(ds: Optional[Path] = None) -> int:
    """The conditions of the eight, applied to the real counters of the screening.

    It does not rerun any mechanism: it reads the files they wrote and checks that the conditions brought into production give THE SAME verdict that their card declares. Where a counter is missing, the cell comes out unverifiable and the test prints it: it is a counter to add to the mechanism's output, not a gate to switch off.
    """
    ds = ds or (CAMPAIGN_DATASETS_DIR / "C2_robot")
    faults = 0

    print("\n=== 10. M1 C5: THE MEASURED CAUSE AND THE THREE-LINE REPAIR")
    run = sorted(json.loads((ds / "manifest.json").read_text())["runs"])[0]
    if not check_c5_repair(ds, run):
        faults += 1

    print("\n=== 11. M7 and M7b: the gates on the real cells")
    for mech, folder in (("M7", "MIS_M7_C2_P0"), ("M7b", "MIS_M7b_C2_P0")):
        p = NAME_FREE_DIR / folder / "cells.csv"
        if not p.exists():
            print(f"    {p} missing: test skipped")
            faults += 1
            continue
        rows = _read_csv(p)
        outcomes, disagreements = [], []
        for r in rows:
            v = check_mechanism(mech, translate(mech, r))
            # G5 and G6 are not in `cells.csv` by the mechanism's choice: the `invariance` and `seeds` modes measure
            # them, once per cell and not per run. Here the four per-cell gates are judged, and the two missing rows
            # are seen at point 14.
            per_cell = [x for x in v if x.condition.split()[0] in
                        ("G1", "G2", "G3", "G4")]
            state, _ = mechanism_outcome(per_cell)
            outcomes.append((r["run"], state))
            its_own = "ok" if r["outcome"] == "ok" else FAILED
            if (state == "ok") != (its_own == "ok"):
                disagreements.append((r["run"], state, r["outcome"], r.get("reason")))
            if state != "ok":
                worst = next(x for x in per_cell
                             if x.state in EXCLUDED_FROM_TABLE)
                print(_cell_line(r["run"], worst.state, worst.reason))
        c = _count(outcomes)
        print(f"    {mech}: {len(rows)} cells, "
              + ", ".join(f"{k} {v}" for k, v in sorted(c.items())))
        print(f"    disagreements with the mechanism's verdict: {len(disagreements)}")
        if disagreements:
            for d in disagreements[:4]:
                print(f"      {d}")
            faults += 1

    print("\n=== 11-bis. G5 AND G6 OF M7, MEASURED NOW")
    # `cells.csv` does not carry G5 and G6, because M7 measures them in two separate modes, `invariance` and `seeds`.
    # Here those two functions of the mechanism are called, not rewritten, and the number they return enters the
    # conditions: it is the only honest way to close the last two gates.
    try:
        import importlib  # noqa: PLC0415
        M7mod = importlib.import_module(
            "ros2_anomaly.detectors.name_free.mechanisms.M7_per_entity_quantiles")
    except Exception as e:                                     # noqa: BLE001
        print(f"    M7 cannot be imported: {type(e).__name__}: {e}")
        M7mod = None
        faults += 1
    if M7mod is not None:
        rr = sorted(json.loads((ds / "manifest.json").read_text())["runs"])[:2]
        for mech, agg in (("M7", "max"), ("M7b", "share_outside")):
            for r in rr:
                t0 = time.time()
                inv = M7mod.invariance(ds, "P0", r, aggregator=agg)
                sem = M7mod.seed_check(ds, "P0", r, aggregator=agg)
                row = {"g5_different_cells": inv["n_different_cells"],
                       "g5_md5_before": inv["md5_before"],
                       "g5_md5_after": inv["md5_after"],
                       "g6_distinct_fingerprints": sem["distinct_fingerprints"],
                       "g6_semi": len(sem["seeds"]), "g6_md5": sem["md5"]}
                for code in ("G5", "G6"):
                    cd = next(x for x in conditions_of(mech)
                              if x.code == code)
                    vv = _verdict(cd, row)
                    print(f"    {mech:4s} {r[-30:]:32s} "
                          + _cell_line(vv.condition, vv.state,
                                       vv.reason, width=38,
                                       from_right=False).strip())
                    if vv.state != VALID:
                        faults += 1
                print(f"         md5 {inv['md5_before'][:16]} -> "
                      f"{inv['md5_after'][:16]}, {sem['distinct_fingerprints']} "
                      f"fingerprint over {len(sem['seeds'])} seeds, "
                      f"{time.time() - t0:.1f} s")

    print("\n=== 12. M8: the gates and THE PRIMARY NUMBER")
    p = NAME_FREE_DIR / "M8_measure" / "robot_by_22tutte.csv"
    if not p.exists():
        print(f"    {p} missing: test skipped")
        faults += 1
    else:
        rows = _read_csv(p)
        outcomes, disagreements, blocks, non_empty = [], [], 0.0, 0.0
        for r in rows:
            v = check_mechanism("M8", translate("M8", r))
            per_cell = [x for x in v if x.condition.split()[0] in
                        ("C1", "C2a", "C2b", "C3")]
            state, _ = mechanism_outcome(per_cell)
            outcomes.append((r["run_id"], state))
            its_ok = str(r.get("outcome", "")).strip().upper() == "OK"
            if (state == "ok") != its_ok:
                disagreements.append((r["run_id"], state, r.get("outcome")))
            if state != "ok":
                worst = next(x for x in per_cell
                             if x.state in EXCLUDED_FROM_TABLE)
                print(_cell_line(r["run_id"], worst.state, worst.reason))
            b = _n(r, "clean_blocks") or 0.0
            q = _n(r, "clean_share_not_empty")
            blocks += b
            if q is not None:
                non_empty += q * b
        c = _count(outcomes)
        print(f"    M8: {len(rows)} cells, "
              + ", ".join(f"{k} {v}" for k, v in sorted(c.items())))
        print(f"    disagreements with the mechanism's verdict: {len(disagreements)}")
        if disagreements:
            for d in disagreements[:4]:
                print(f"      {d}")
            faults += 1
        vp = check_m8_empty_set_on_clean(round(non_empty),
                                         round(blocks), alpha=0.1)
        print(f"    [{vp.state}] {vp.condition}: {vp.reason}")
        print(f"    fields: {vp.outcome_fields}")
        # The WITHDRAWN condition is read with `historical=True`, and it rejects everything: that is why it does not
        # act as a gate.
        hist = check_mechanism("M8", translate("M8", rows[0]), historical=True)
        c2 = next(x for x in hist if x.condition.startswith("C2 "))
        print(f"    WITHDRAWN condition, read for the record: [{c2.state}] "
              f"{c2.reason[:200]}")

    print("\n=== 13. M1, M2, M3, M4, M5, M6: the real counters of the cards")
    sources = {
        "M1": (NAME_FREE_DIR / "M1_measure_C2_robot" / "checks.csv", "run_id"),
        "M2": (NAME_FREE_DIR / "M2_measure_C2_robot" / "diagnostics.csv", "run_id"),
        "M3": (NAME_FREE_DIR / "_M3_cells_C2_robot.csv", "run"),
        "M5": (NAME_FREE_DIR / "M5_C2_robot.csv", "run"),
    }
    for mech, (p, key) in sources.items():
        if not p.exists():
            print(f"    {mech}: {p} missing")
            faults += 1
            continue
        rows = _read_csv(p)
        per_condition: dict = {}
        for r in rows:
            for v in check_mechanism(mech, translate(mech, r)):
                code = v.condition.split()[0]
                d = per_condition.setdefault(code, {})
                d[v.state] = d.get(v.state, 0) + 1
        print(f"    {mech}: {len(rows)} rows from {p.name}")
        for code, counts in per_condition.items():
            print(f"      {code:7s} " + "  ".join(
                f"{k} {v}" for k, v in sorted(counts.items())))

    pm5 = NAME_FREE_DIR / "M5_outcome_C2_robot_M5" / "run_outcome.csv"
    if pm5.exists():
        rows = [translate("M5", r) for r in _read_csv(pm5)]
        counts: dict = {}
        for r in rows:
            for v5 in check_mechanism("M5", r):
                code = v5.condition.split()[0]
                counts.setdefault(code, {})
                counts[code][v5.state] = counts[code].get(v5.state, 0) + 1
        print(f"    M5 on the EXECUTOR's path, {len(rows)} rows from "
              f"{pm5.parent.name}/{pm5.name}")
        for code, c in counts.items():
            print(f"      {code:7s} " + "  ".join(f"{k} {x}"
                                                  for k, x in sorted(c.items())))
        print("      C1 passes here and falls in the standalone measurer: two "
              "paths, two cells, and the card declares it")
    pm5b = NAME_FREE_DIR / "M5_C2_robot.csv"
    if pm5b.exists():
        # The same strict comparison made for M3: M5 writes its own verdict columns, and our condition must say the
        # same thing.
        rows = [translate("M5", r) for r in _read_csv(pm5b)]
        disc, seen = 0, 0
        for r in rows:
            ok = _b(r, "C2_ok_M5")
            st = _b(r, "C2_stable_M5")
            if ok is None or st is None:
                continue
            cd = next(x for x in conditions_of("M5") if x.code == "C2")
            mine = _verdict(cd, r)
            if mine.state == UNVERIFIABLE:
                continue
            seen += 1
            if (mine.state == VALID) != bool(ok and st):
                disc += 1
        print(f"    M5 C2 against the mechanism's columns C2_ok_M5 and C2_stable_M5: "
              f"{seen} cells compared, disagreements {disc}")
        if disc:
            faults += 1

    print("\n=== 13-bis. THE COUNTERS THAT LIVE IN OTHER FILES")
    # Three conditions cannot be checked from the main table of their mechanism, because the mechanism measures them in
    # a separate mode: M1 C5 and C6, M2 C2 and C7. They are read from there, and the point is that the condition does
    # not change: only where the counters come from changes.
    pc5 = NAME_FREE_DIR / "M1_measure_C5" / "c5_rename.csv"
    if pc5.exists():
        rows = _read_csv(pc5)
        ident = sum(1 for r in rows if (_n(r, "identical_bit_per_bit") or 0) > 0)
        falls = [r["rename"] for r in rows
                 if (_n(r, "identical_bit_per_bit") or 0) <= 0]
        v5 = _verdict(conditions_of("M1")[4],
                      {"c5_tried_renames": len(rows),
                       "c5_identical_renames": ident,
                       "c5_rename_that_drops": ",".join(falls)})
        print(f"    M1 C5 from {pc5.name}: {ident} identical out of {len(rows)}, "
              f"falling {falls}")
        print(_cell_line(v5.condition, v5.state, v5.reason, width=40,
                         from_right=False))
        if v5.state != FAILED:
            print("      TEST ERROR: C5 should be FAILED")
            faults += 1
    pper = NAME_FREE_DIR / "M1_measure_C2_robot" / "per_run.csv"
    if pper.exists():
        rows = _read_csv(pper)
        for mode in sorted({r["mode_threshold"] for r in rows}):
            those = [r for r in rows if r["mode_threshold"] == mode]
            v6 = _verdict(conditions_of("M1")[5],
                          {"c6_threshold_mode": mode,
                           "c6_distinct_thresholds": len({r["threshold"] for r in those}),
                           "c6_sealed_in_stack": 0})
            print(f"    M1 C6, mode «{mode}» on {len(those)} rows of "
                  f"{pper.name}")
            print(_cell_line(v6.condition, v6.state, v6.reason, width=40,
                             from_right=False))
    pc2 = NAME_FREE_DIR / "M2_c2_bench_C2_robot.csv"
    if pc2.exists():
        rows = [translate("M2", r) for r in _read_csv(pc2)]
        counts: dict = {}
        for r in rows:
            for code in ("C2", "C2-ter"):
                cd = next(x for x in conditions_of("M2") if x.code == code)
                vv = _verdict(cd, r)
                counts.setdefault(code, {})
                counts[code][vv.state] = counts[code].get(vv.state, 0) + 1
        print(f"    M2 C2 and C2-ter from {pc2.name}, {len(rows)} runs")
        for code, c in counts.items():
            print(f"      {code:7s} " + "  ".join(f"{k} {x}"
                                                  for k, x in sorted(c.items())))
        cd = next(x for x in conditions_of("M2") if x.code == "C2")
        print("      " + _verdict(cd, rows[0]).reason[:190])
    plog = NAME_FREE_DIR / "M2_rename_C2_robot.log"
    if plog.exists():
        import re  # noqa: PLC0415
        counts = {}
        for line in plog.read_text().splitlines():
            m = re.search(r"(\S+)\s+permutazione\s+s diverse\s+(\d+)\s+"
                          r"s max\s+\S+\s+decisione (\S+)", line)
            if not m:
                continue
            cd = next(x for x in conditions_of("M2") if x.code == "C7")
            vv = _verdict(cd, {"c7_different_cells": int(m.group(2)),
                               "c7_changed_decision":
                                   1 if m.group(3) == "CAMBIA" else 0})
            counts[vv.state] = counts.get(vv.state, 0) + 1
        print(f"    M2 C7 from {plog.name}, renaming «permutazione»: "
              + "  ".join(f"{k} {v}" for k, v in sorted(counts.items())))

    print("\n=== 13-ter. THE CONDITIONS OF M3 AGAINST THE VERDICT OF M3 ITSELF")
    # The strictest test that can be made: the mechanism writes its verdict column for every gate, and our condition
    # must say the same thing. If it does not, one of the two is wrong.
    pm3 = NAME_FREE_DIR / "_M3_cells_C2_robot.csv"
    if pm3.exists():
        rows = _read_csv(pm3)
        pairs = {"C1": "C1", "C2": "C2", "C3": "C3", "C4": "C4_0.1"}
        disc = {k: 0 for k in pairs}
        seen = {k: 0 for k in pairs}
        for r in rows:
            rr = translate("M3", r)
            for code, column in pairs.items():
                its_own = _b(r, column)
                if its_own is None:
                    continue
                cd = next(x for x in conditions_of("M3") if x.code == code)
                mine = _verdict(cd, rr)
                if mine.state == UNVERIFIABLE:
                    continue
                seen[code] += 1
                if (mine.state == VALID) != bool(its_own):
                    disc[code] += 1
        for code in pairs:
            print(f"      {code:4s} compared {seen[code]:5d} cells, "
                  f"disagreements {disc[code]}")
            if disc[code]:
                faults += 1

    # M4 writes a JSON with nested fields: they are flattened here, and the missing field shows.
    p = NAME_FREE_DIR / "M4_measure" / "outcomes_phi050_toll1.json"
    if p.exists():
        outcomes = json.loads(p.read_text())
        per_condition = {}
        for e in outcomes:
            row = {"target_in_csv": e.get("target_in_csv"),
                   "target_in_graph": e.get("target_in_graph"),
                   "target_name": e.get("target_name"),
                   "target_parents": e.get("target_parents"),
                   "phi": e.get("phi"),
                   "different_jump_share": e.get("different_jump_share"),
                   "m4a_rank": (e.get("m4a_rank") or {}).get("rank"),
                   "rank_null_min": (e.get("null") or {}).get("min"),
                   "nodes_to_ceiling": e.get("nodes_to_ceiling"),
                   "class_cardinality": e.get("class_cardinality")}
            for v in check_mechanism("M4", row):
                code = v.condition.split()[0]
                d = per_condition.setdefault(code, {})
                d[v.state] = d.get(v.state, 0) + 1
        print(f"    M4: {len(outcomes)} runs from {p.name}")
        for code, counts in per_condition.items():
            print(f"      {code:7s} " + "  ".join(
                f"{k} {v}" for k, v in sorted(counts.items())))
    else:
        print(f"    M4: {p} missing")
        faults += 1

    # M6 writes its conditions in a single JSON, with one entry per condition; C2 lives in a separate text file, and is
    # read from there.
    p = NAME_FREE_DIR / "outcome_M6_measure" / "M6_conditions.json"
    pc2 = NAME_FREE_DIR / "M6_c2_C2_robot.txt"
    if p.exists():
        d = json.loads(p.read_text())
        won = None
        if pc2.exists():
            import re  # noqa: PLC0415
            m = re.search(r"migliora SIA il rango SIA i primi posti: (\d+)/6",
                          pc2.read_text())
            won = int(m.group(1)) if m else None
        c5 = (d.get("C5") or [{}])[0]
        row = {"r2_outside_fold": (d.get("C1") or {}).get("r2_outside_median_fold"),
               "pair_auc_full_rank": (d.get("C1bis") or {}).get("auc_median_pairs"),
               "c2_won_out_of_six": won,
               "judged_share": (d.get("C3") or {}).get("median_judged_share"),
               "sd_clean_score": (d.get("C4") or {}).get("sd_clean_minima"),
               "n_distinct_scores": (d.get("C4") or {}).get("min_distinct_scores"),
               "fingerprint_u": c5.get("fingerprint_u"),
               "measured_raw_fingerprint": c5.get("measured_raw_fingerprint"),
               "different_node_cells": (d.get("C6") or {}).get("different_node_cells"),
               "compared_nodes": (d.get("C6") or {}).get("compared_nodes"),
               "compared_rows": (d.get("C6") or {}).get(
                   "compared_window_rows")}
        verdicts = check_mechanism("M6", translate("M6", row))
        print(f"    M6: the robot cell, from the counters of {p.name}"
              + (f" and {pc2.name}" if won is not None else ""))
        for v in verdicts:
            print(_cell_line(v.condition, v.state, v.reason, width=40,
                             from_right=False))
        state, fields = mechanism_outcome(verdicts)
        print(f"    outcome of the M6 cell: {state}, enters the table "
              f"{fields.get('ci_enters_in_table')}")
        print(f"    worst condition: {fields.get('ci_worst_condition')}")
    else:
        print(f"    M6: {p} missing")
        faults += 1

    print("\n=== 14. THE GATES HAVE TEETH: a cell that violates every threshold")
    bad = {
        "M1": {"c1_models_with_name": 3, "c1_pooled_alive": 0,
               "c2_max_difference": 1e-9, "c3_share_with_reference": 0.41,
               "c4_sd_between_nodes": 0.07, "c5_tried_renames": 4,
               "c5_identical_renames": 3, "c6_threshold_mode": "pooled_pot",
               "c7_windows_in_embargo": 0, "c7_reason_embargo": ""},
        "M2": {"diag_C1_cells_not_definite": 12,
               "C2_share_distance_from_imputed": 0.649,
               "C2_overlap_with_mask": 0.694,
               "diag_C3_share_same_node": 0.95,
               "diag_C4_share_outside_cluster": 0.247,
               "diag_C5_sufficient_ref": 0, "diag_C6_identical_alpha0": 0,
               "c7_different_cells": 118, "c7_changed_decision": 1,
               "c8_labels_in_signature": 1, "diag_C9_dispersion_g": 0.003},
        "M3": {"n_pool": 900, "pool_nodes": 40, "nodes_outside_pool": 2,
               "k_min_by": 343, "m_alive": 150, "covgap_cal_ratio": 2.249,
               "cop_pool": 0.31, "cop_lo": 0.06, "cop_hi": 0.15,
               "c5_different_cells": 7},
        "M4": {"target_in_csv": 1, "target_in_graph": 0,
               "target_name": "/move_group", "target_parents": 0, "phi": 0.5,
               "different_jump_share": 0.12, "m4a_rank": 1,
               "rank_null_min": 1, "nodes_to_ceiling": 4,
               "target_to_ceiling": 1, "g6_different_cells": 3,
               "class_cardinality": 1},
        "M5": {"C1_centre_bias": 0.0, "C1_scale_bias": 1.0,
               "C2_d2_on_p_med": 2.78, "C2_seed_band": 0.479,
               "C3_median_lambda": 1.0, "C4_identical": 0,
               "C4_n_different_cells": 5, "C5_eigval_min_pre": -0.153},
        "M6": {"r2_outside_fold": -0.1964, "pair_auc_full_rank": 0.5118,
               "c2_won_out_of_six": 0, "judged_share": 0.5621,
               "sd_clean_score": 0.0, "n_distinct_scores": 3,
               "fingerprint_u": 0.81, "raw_fingerprint": 0.72,
               "different_cell_invariance": 9},
        "M7": {"share_outside_max_A": 0.793, "m_ref_windows": 31,
               "n_judged_nodes": 8, "valid_row_share": 0.41,
               "parameters_bound_to_name": 2, "g5_different_cells": 4,
               "g6_distinct_fingerprints": 8},
        "M8": {"c1_floor": 1.635e-4, "c1_rank1_bar": 1.211e-4,
               "c2_dependent_node_share": 0.41, "c2_median_rho": 0.30,
               "c2_threshold_median_rho": 0.18, "c2_rho_max": 0.859,
               "c3_intact_channel": 0, "c4_different_fields": 6},
    }
    for mech, cont in bad.items():
        verdicts = check_mechanism(mech, cont)
        state, fields = mechanism_outcome(verdicts)
        how_many = sum(1 for v in verdicts if v.state in EXCLUDED_FROM_TABLE)
        print(f"    {mech:4s} outcome {state:38s} rejecting conditions "
              f"{how_many}/{len(verdicts)}")
        if state == "ok":
            print("      TEST ERROR: a bad cell passed")
            faults += 1

    print("\n=== 15. A MISSING COUNTER IS NOT A COUNTER IN ORDER")
    for mech in ("M7", "M8"):
        verdicts = check_mechanism(mech, {})
        state, fields = mechanism_outcome(verdicts)
        print(f"    {mech} without counters: outcome {state}, enters the table "
              f"{fields.get('ci_enters_in_table')}")
        print(f"      {verdicts[0].reason[:170]}")
        if state != UNVERIFIABLE:
            print("      TEST ERROR: without counters the state "
                  "should be unverifiable")
            faults += 1
    try:
        conditions_of("M9")
        print("    TEST ERROR: it accepted an unknown mechanism")
        faults += 1
    except KeyError as e:
        print(f"    unknown mechanism refused, as it should be: {e}")

    print("\n=== 16. THE REGISTRY, in numbers")
    rows = conditions_table()
    print(f"    {len(rows)} conditions declared over "
          f"{len(set(r['mechanism'] for r in rows))} mechanisms, "
          f"{sum(1 for r in rows if not r['in_force'])} withdrawn by its "
          "author")
    for mech in mechanism_names():
        n = len(conditions_of(mech))
        print(f"    {mech:4s} {n} conditions: "
              + ", ".join(cd.code for cd in conditions_of(mech)))
    print(f"    declared VUS-PR resolution: {VUS_PR_RESOLUTION}")
    print(f"    states that exclude from the table: "
          f"{', '.join(EXCLUDED_FROM_TABLE)}")
    return 1 if faults else 0


# --------------------------------------------------------------------------
# The self-tests, on the real data
# --------------------------------------------------------------------------
def _load_matrix(dataset: Path, session: str, metrics: Sequence[str]):
    import pandas as pd  # noqa: PLC0415
    csv = sorted((dataset / session).glob("aggregated_*.csv"))
    if not csv:
        raise FileNotFoundError(f"no aggregated_*.csv in {session}")
    return pd.concat([pd.read_csv(c, usecols=["window_id", "node_name"]
                                  + list(metrics)) for c in csv],
                     ignore_index=True)


def main() -> int:
    """Self-tests on `datasets/C2_robot`, with the real counters of `maha_node`."""
    from ros2_anomaly.data import build_campaign_bench as cbc
    from ros2_anomaly.detectors.broken_correlation.models.maha_node import MahaNodeModel, pooled_training_samples

    ds = CAMPAIGN_DATASETS_DIR / "C2_robot"
    met = list(cbc.METRICS)
    man = json.loads((ds / "manifest.json").read_text())["runs"]
    rid = sorted(man)[0]
    meta = json.loads((ds / "P0" / rid / "meta.json").read_text())
    print(f"=== DATASET {ds}")
    print(f"    run {rid}")
    print(f"    reference {meta['baseline_session']}")

    df = _load_matrix(ds, meta["baseline_session"], met)
    X = df[met].to_numpy(float)
    # `maha_node` wants the shape of the harness: one column per (node, metric) pair, and a `series_meta` with the
    # columns `node_name` and `metric` indexed on the column names (`node_groups`, `maha_node.py:60-66`). The CSV is
    # per (window, node) row, so it is turned here, and it is turned with `pivot_table` because a node can have more
    # than one row in the same window when it has two processes.
    import pandas as pd  # noqa: PLC0415
    long = df.melt(id_vars=["window_id", "node_name"], value_vars=met,
                   var_name="metric", value_name="v")
    long["col"] = long["node_name"] + "::" + long["metric"]
    wide = long.pivot_table(index="window_id", columns="col", values="v",
                            aggfunc="mean").sort_index()
    Xw = wide.to_numpy(float)
    columns = [str(c) for c in wide.columns]
    series_meta = pd.DataFrame(
        {"node_name": [c.split("::", 1)[0] for c in columns],
         "metric": [c.split("::", 1)[1] for c in columns]}, index=columns)
    print(f"    reference matrix: {Xw.shape[0]} windows by "
          f"{Xw.shape[1]} series, {series_meta['node_name'].nunique()} nodes")

    print("\n=== 1. BY-NAME LANE, min_windows of the constructor")
    m1 = MahaNodeModel()
    m1.fit(Xw, series_meta)
    samp = pooled_training_samples(Xw, m1._groups, m1._col_metrics,
                                   m1._metric_index)
    n_samp = int(samp[0].shape[0]) if samp is not None else 0
    c1 = counters_from_maha(m1, rid, Xw.shape[0], n_samp)
    print(f"    counters: {c1}")
    c1.update({"reference_rows": int(X.shape[0]), "calibration_rows": 1,
               "judged_rows": 1})
    for v in check_cell(ARM_CORR_BY_NAME, c1):
        print(f"    [{v.state}] {v.condition}: {v.reason}")

    print("\n=== 2. CANONICAL LANE, min_windows 2,000, the threshold that works")
    m2 = MahaNodeModel(min_windows=2000)
    m2.fit(Xw, series_meta)
    c2 = counters_from_maha(m2, rid, Xw.shape[0], n_samp)
    c2.update({"runs_with_canonical_model": int(bool(c2["canonical_alive"])),
               "total_runs": 1, "reference_rows": int(X.shape[0]),
               "calibration_rows": 1, "judged_rows": 1})
    print(f"    counters: {c2}")
    print(f"    the valid threshold lies BETWEEN the run's windows "
          f"({Xw.shape[0]}) and the canonical samples ({n_samp})")
    for v in check_cell(ARM_CORR_CANONICAL, c2):
        print(f"    [{v.state}] {v.condition}: {v.reason}")

    print("\n=== 3. CANONICAL LANE, min_windows 100,000: THE CASE OF THAT MORNING")
    m3 = MahaNodeModel(min_windows=100000)
    m3.fit(Xw, series_meta)
    c3 = counters_from_maha(m3, rid, Xw.shape[0], n_samp)
    c3.update({"runs_with_canonical_model": int(bool(c3["canonical_alive"])),
               "total_runs": 1, "reference_rows": int(X.shape[0]),
               "calibration_rows": 1, "judged_rows": 1})
    print(f"    counters: {c3}")
    for v in check_cell(ARM_CORR_CANONICAL, c3):
        print(f"    [{v.state}] {v.condition}: {v.reason}")
    state, fields = cell_outcome(check_cell(ARM_CORR_CANONICAL, c3))
    print(f"    cell outcome: {state}")
    print("    it is the arm that returned 0.224, that is the null floor: "
          "without this check that number became a result")

    print("\n=== 4. ADAPTATION, the four ways of getting it wrong")
    cases = [
        ("A1 done right", "A1", {"loaded_modules": 7, "reduced_optimizers": 1}),
        ("A3 without modules", "A3", {"loaded_modules": 0, "reduced_optimizers": 1}),
        ("A2 without optimisers", "A2", {"loaded_modules": 7, "reduced_optimizers": 0}),
        ("A3 with frozen weights", "A3", {"loaded_modules": 7, "reduced_optimizers": 1,
                                          "changed_tensors": 0, "total_tensors": 170}),
        ("A0 cold, as it should", "A0", {"loaded_modules": 0, "reduced_optimizers": 0}),
        ("A0 that adapted", "A0", {"loaded_modules": 3, "reduced_optimizers": 1}),
        ("A1 without counters", "A1", {}),
    ]
    for name, arm, cont in cases:
        v = check_adaptation(cont, arm=arm)
        print(f"    {name:26s} [{v.state}] {v.reason[:96]}")

    print("\n=== 5. NEGATIVE CONTROL OF THE MECHANISM")
    v = mechanism_negative_control(
        {"lstm_ae_forecast": 0.6123, "other": 0.5},
        {"lstm_ae_forecast": 0.6123, "other": 0.7},
        ["lstm_ae_forecast"])
    print(f"    identical     [{v.state}] {v.reason}")
    v = mechanism_negative_control(
        {"lstm_ae_forecast": 0.6123},
        {"lstm_ae_forecast": 0.6130},
        ["lstm_ae_forecast"])
    print(f"    changed       [{v.state}] {v.reason}")

    print("\n=== 6. CHANGED TENSORS, the generic count")
    a = {"w1": np.zeros(4), "w2": np.ones(3)}
    print(f"    identical state : {count_changed_tensors(a, dict(a))}")
    b = {"w1": np.zeros(4), "w2": np.full(3, 2.0)}
    print(f"    one tensor off  : {count_changed_tensors(a, b)}")

    print("\n=== 7. INTERVAL RULE, the one that is NOT SPOT")
    for name, cont in (
            ("all in the fallback", {"extreme_value_branch_cells": 0,
                                     "fallback_branch_cells": 1151,
                                     "judged_cells": 1151,
                                     "multiplier": 3}),
            ("blind counter", {"extreme_value_branch_cells": 0,
                               "fallback_branch_cells": 0,
                               "judged_cells": 1151}),
            ("sum that does not add up", {"extreme_value_branch_cells": 10,
                                          "fallback_branch_cells": 100,
                                          "judged_cells": 1151})):
        v = check_interval_rule(cont)
        print(f"    {name:22s} [{v.state}] {v.reason[:110]}")
    try:
        check_table_name("SPOT stima la coda con la teoria dei valori estremi")
        print("    TEST ERROR: it accepted the wrong name")
        return 1
    except ValueError as e:
        print(f"    table name refused, as it should be: {e}")

    print("\n=== 8. STEP, SLOW DRIFT, MATERIAL")
    print(f"    MIN_NODE_WINDOWS of the bench: {min_node_windows()}")
    # THE STEP: the good base, and then the six ways of falling, one at a time. The first is the most important: missing
    # counters REJECT, because a condition that cannot verify does not approve.
    good = {"evaluated_cells": 1624, "abstained_cells": 3,
            "dataset_declared": str(CAMPAIGN_DATASETS_DIR / "C2_robot"),
            "dataset_read": str(CAMPAIGN_DATASETS_DIR / "C2_robot"),
            "declared_protocol": "P0", "read_protocols": ["P0"],
            "requested_judged_fold": ["boot_1790687248", "boot_1790866526"],
            "read_judged_fold": ["boot_1790687248", "boot_1790866526"],
            "judged_runs_requested": 6, "judged_runs_read": 6,
            "read_roots_outside_dataset": [],
            "run_without_cells_evaluated": 0}
    print("    --- Step, the good base and the six ways of falling")
    for name, cont in (
            ("good", good),
            ("missing counters", {"evaluated_cells": 900,
                                  "abstained_cells": 251}),
            ("different dataset read",
             {**good, "dataset_read": str(REPO_ROOT / "experiments" / "dataset")}),
            ("folder outside the dataset",
             {**good, "read_roots_outside_dataset":
                 [str(REPO_ROOT / "experiments" / "dataset" / "P0")]}),
            ("P1 declared and P0 read",
             {**good, "declared_protocol": "P1"}),
            ("judged folds different from the asked ones",
             {**good, "read_judged_fold": ["boot_1790687248"]}),
            ("fewer runs read than asked",
             {**good, "judged_runs_read": 5}),
            ("zero evaluated cells", {**good, "evaluated_cells": 0}),
            ("a run without any evaluated cell",
             {**good, "run_without_cells_evaluated": 1})):
        v = check_step(cont)
        print(f"    {name:42s} [{v.state}] {v.reason[:92]}")
    for f, cont in ((check_slow_drift, {"nodes_entered": 0, "nodes_seen": 72}),
                    (check_slow_drift, {"nodes_entered": 48, "nodes_seen": 72}),
                    (check_material, {"reference_rows": 20398,
                                      "calibration_rows": 0,
                                      "judged_rows": 24993}),
                    (check_material, {"reference_rows": 20398,
                                      "calibration_rows": 8811,
                                      "judged_rows": 24993})):
        v = f(cont)
        print(f"    {v.arm:12s} [{v.state}] {v.reason[:100]}")

    print("\n=== 9. A WRONG CONDITION NAME STOPS THE CELL")
    try:
        check("lane_without_names", {})
        print("    TEST ERROR: it accepted an unknown name")
        return 1
    except KeyError as e:
        print(f"    refused, as it should be: {e}")
    print(f"    the declared conditions are {len(condition_names())}: "
          f"{', '.join(condition_names())}")
    return mechanism_checks(ds)


if __name__ == "__main__":
    # `conditions mechanisms` runs ONLY the tests of the eight, which read the files of the screening and refit
    # nothing: 15 seconds instead of a few minutes.
    if len(sys.argv) > 1 and sys.argv[1] == "mechanisms":
        raise SystemExit(mechanism_checks())
    raise SystemExit(main())
