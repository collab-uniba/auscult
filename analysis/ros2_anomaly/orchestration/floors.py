"""The mandatory floors of the campaign, all of them, called by name.

WHY IT EXISTS
-------------
`ros2_anomaly/evaluation/floors.py` of the repository returns FOUR of them from `all_floors()`: null, random, stopwatch, n_sigma. Whoever writes a new table puts four in and believes they put them all in. The table of mandatory floors of the campaign protocol (section 2.5) declares NINE, plus three to report where they bite. The constant node, the blind prior of the attribution and the best per-column univariate detector are not in that module, and the positional oracle and the blind decider of the frozen layout live in two scripts of `experiments/pipeline/`.

The missing floor that weighs more than all the others is the CONSTANT NODE. In the forty-four recordings of the real-node arm of the second pass the target is always `/move_group`, so an attributor that always answers `/move_group` has accuracy one on that arm. No attribution number is published without that floor in the same row.

The second defect closed here: a random floor of ONE DRAW. Measured over 400 seeds against the labels of `creep_slow_05`, 900 windows, prevalence 0.801, the random VUS-PR lies between 0.7672 and 0.8517 with median 0.8068, and the default seed of the repository module falls at the 7.5th percentile. A single draw is not a floor: here the random floor comes out as a DISTRIBUTION with its spread.

WHAT IT DOES
------------
One function per floor, three separate families because they are measured differently and mixing them is the mistake that made three of the project's numbers irreproducible:

  score        one number per window, judged with the ranking metric (null, random, stopwatch, positional oracle, n_sigma, best univariate, stillness, node presence, one-line rule).
  decision     an alarm yes or no per window, judged with the operational criterion, that is alarm inside the segment AND precision at least twice the prevalence (blind decider).
  attribution  a node name per window, judged with the nine localisation metrics (constant node, blind prior).

WHAT IT DOES NOT DO
-------------------
It trains nothing, opens no model, chooses no threshold. It does not decide how many rows a table must have: `check_completeness` only refuses a table missing a declared row, instead of silently printing four.

It does not copy the repository. Null, random, stopwatch and n_sigma come from `ros2_anomaly/evaluation/floors.py`, the oracle's template from `ros2_anomaly/evaluation/positional_oracle_loo.py`, the template and the threshold of the blind decider from `placebo_decider_check.py` and `count_broken_correlation.py`, the operational criterion from `count_broken_correlation.l1_criterion`, the nine attribution metrics from `ros2_anomaly/evaluation/localization.py`. Only two formulas are rewritten here, stillness and node presence, and the reason is written next to each.

The keys of the returned rows and the MISSING and NOT_VERIFIABLE states stay as they are: the worker and run_mechanisms write these rows into their outputs, together with the notes and the messages of the exceptions that set_floors catches. The `riga()` methods and the keyword names of the functions that other modules call keep their names.

HOW TO RUN IT
-------------
As a library. To see the real numbers on the real data:
    python -m ros2_anomaly.orchestration.floors
The tests run on `datasets/C2_robot`, 57 runs, and print every floor with its denominator.
"""

from __future__ import annotations

import json
import math
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping, Optional, Sequence

import numpy as np

from ros2_anomaly.config import CAMPAIGN_DATASETS_DIR

# --------------------------------------------------------------------------
# The paths. The repository is IMPORTED, not copied and not modified.
# --------------------------------------------------------------------------
DATASET_ROOT = CAMPAIGN_DATASETS_DIR


from ros2_anomaly.evaluation.floors import (MIN_REFERENCE_SAMPLES, RANDOM_SEED, fit_n_sigma, random_floor, stopwatch_floor, null_floor)  # noqa: E402
from ros2_anomaly.evaluation.floors import n_sigma_floor as _repo_n_sigma  # noqa: E402
from ros2_anomaly.evaluation.vus_pr import vus_pr  # noqa: E402
from ros2_anomaly.evaluation.localization import (DECLARED_K, LocalizationCase, LocalizationResult, localization_metrics)  # noqa: E402
from ros2_anomaly.evaluation import positional_oracle_loo as OPL  # noqa: E402

# --------------------------------------------------------------------------
# Declared constants, each with its source.
# --------------------------------------------------------------------------

# The random floor as a distribution. 400 is the number of the measurement that found the defect
# (taken up in section 2.5 of the campaign protocol as a rule). The seeds are 0..399 and are DECLARED here: drawing a
# floor must be reproducible, and the original measurement does not write which seeds it used, so this file fixes the
# list and it does not change.
N_RANDOM_SEEDS = 400
RANDOM_SEEDS = tuple(range(N_RANDOM_SEEDS))

# The eight frozen seeds of the pre-registration. They are needed twice: the spread over these eight is the one
# comparable with the dispersion of the stochastic models, which run on these and not on 400.
FROZEN_SEEDS = (0, 1, 7, 42, 101, 555, 2024, 8888)

# The node of the constant floor. Declared, not chosen on the data: the target of the real-node arm is `/move_group`
# in 44 runs out of 44 of the second pass.
DECLARED_CONSTANT_NODE = "/move_group"

# Threshold of the blind decider's template. Value of the repository, not rewritten:
# count_broken_correlation.TEMPLATE_THRESHOLD = 0.5, and the comparison is `>=`, not `>`. It is
# read at runtime from there, this is only the declared copy for the case in which the heavy import is not wanted.
DECLARED_TEMPLATE_THRESHOLD = 0.5

# Multiplier of the operational criterion: precision >= 2 times the prevalence (LIFT of the multi-method Step
# pipeline).
DECLARED_LIFT = 2.0

# The mandatory rows, in the order of the table of the campaign protocol (section 2.5).
#
# HOW MANY THEY ARE IS AN OPEN DECISION, AND IT IS HOLE B11 OF THE CONTRACT. The warning before launching the models
# lists FIVE mandatory floors, among which the random one. The plan of models and launches says "four are already
# frozen" without naming the random one, then adds three and gets to seven. Four plus three makes seven, five plus
# three would make eight, and no line writes why the random one dropped out. Then per-metric N-Sigma, stillness and
# node presence are added.
#
# Here the count is fixed at NINE, which is the table of the campaign protocol, with the random floor inside as a
# distribution. It is not an arbitration: it is one single place where the number is written, as the contract asks,
# and a different decision changes this tuple and nothing else.
MANDATORY_ROWS: tuple[str, ...] = (
    "null",
    "random",
    "clock",
    "positional_oracle",
    "blind_decider",
    "n_sigma",
    "constant_node",
    "blind_prior",
    "best_univariate",
)

# The rows that are reported WHERE THEY BITE, not everywhere, and the reason is in the docstring of each. They are not
# optional in their place: stillness is the real floor of the name-free lane, not the null one.
ROWS_WHERE_THEY_BITE: tuple[str, ...] = (
    "steadiness",
    "node_presence",
    "rule_io_write",
)

# The three families. A score floor and a decision floor are not compared: the first lives on a ranking metric, the
# second on an operational count.
FAMILY: dict[str, str] = {
    "null": "score",
    "random": "score",
    "clock": "score",
    "positional_oracle": "score",
    "n_sigma": "score",
    "best_univariate": "score",
    "steadiness": "score",
    "node_presence": "score",
    "rule_io_write": "score",
    "blind_decider": "decision",
    "constant_node": "attribution",
    "blind_prior": "attribution",
}

MISSING = "MISSING"
UNVERIFIABLE = "NOT_VERIFIABLE"


# --------------------------------------------------------------------------
# The return types. A floor always carries its denominator with it: a number without a denominator cannot be read.
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Spread:
    """The distribution of a floor over several seeds, not a draw.

    `width` is maximum minus minimum, and it is the number that decides whether a difference between models can be cited: the spread of the random floor over eight seeds is 0.125 against a first-second distance of 0.0234.

    `declared_seed_percentile` says where the default seed of the repository module falls. It serves not to repeat the mistake found: that seed fell at the 7.5th percentile, that is it gave a floor lower than the typical one.
    """

    name: str
    n_seeds: int
    minimum: float
    p2_5: float
    median: float
    p97_5: float
    maximum: float
    width: float
    declared_seed_percentile: Optional[float]
    seeds: tuple[int, ...]
    values: tuple[float, ...]

    def riga(self) -> dict:
        """The shape that goes into a table column."""
        return {
            "floor": self.name,
            "family": "score",
            "n_semi": self.n_seeds,
            "min": self.minimum,
            "p2_5": self.p2_5,
            "median": self.median,
            "p97_5": self.p97_5,
            "max": self.maximum,
            "width": self.width,
            "declared_seed_percentile": self.declared_seed_percentile,
        }


@dataclass(frozen=True)
class ScoreFloor:
    """A score floor: one number per window, plus its value."""

    name: str
    score: np.ndarray
    value: Optional[float]
    n_windows: int
    note: str = ""
    detail: dict = field(default_factory=dict)

    def riga(self) -> dict:
        return {
            "floor": self.name,
            "family": "score",
            "value": self.value,
            "n_windows": self.n_windows,
            "note": self.note,
            **{f"d_{k}": v for k, v in self.detail.items()},
        }


@dataclass(frozen=True)
class DecisionFloor:
    """A decision floor: alarm yes or no, judged with the operational criterion.

    `judgement` is the dictionary of `count_broken_correlation.l1_criterion`, word for word: `operating_caught`, `detected`, `n_false_alarms`, `fpr_run`, `alarm_precision`, `precision_threshold`. It is not rewritten, because two copies of the same arithmetic diverge.
    """

    name: str
    decision: np.ndarray
    judgement: dict
    n_windows: int
    n_other_units: int
    note: str = ""

    def riga(self) -> dict:
        return {
            "floor": self.name,
            "family": "decision",
            "n_windows": self.n_windows,
            "n_other_unit": self.n_other_units,
            "note": self.note,
            **{k: v for k, v in self.judgement.items()},
        }


@dataclass(frozen=True)
class AttributionFloor:
    """An attribution floor: the nine localisation metrics.

    `node_used` is in the row because a declared constant floor and a constant floor chosen on the data are two different numbers, and the second is an oracle. `chosen_on_data` says so.
    """

    name: str
    node_used: Optional[str]
    chosen_on_data: bool
    result: LocalizationResult
    note: str = ""
    detail: dict = field(default_factory=dict)

    def riga(self) -> dict:
        r = self.result
        return {
            "floor": self.name,
            "family": "attribution",
            "used_node": self.node_used,
            "chosen_on_data": self.chosen_on_data,
            **{f"d_{k}": v for k, v in self.detail.items()},
            "accuracy_at_1": r.accuracy_at_k.get(1),
            "accuracy_at_3": r.accuracy_at_k.get(3),
            "attribution_precision": r.attribution_precision,
            "attribution_recall": r.attribution_recall,
            "attribution_false_rate": r.false_attribution_rate,
            "abstention_rate": r.abstention_rate,
            "conditional_accuracy": r.conditional_accuracy,
            "n_cases": r.n_cases,
            "n_evaluable": r.n_evaluable,
            "n_k_covers_list": dict(r.n_k_covers_list),
            "note": self.note,
        }


# --------------------------------------------------------------------------
# Family 1: the score floors
# --------------------------------------------------------------------------
def _vector(y) -> np.ndarray:
    v = np.asarray(y)
    if v.ndim != 1:
        raise ValueError(f"expected a one-dimensional series of labels, received {v.shape}")
    return v


def _matrix(x, name: str) -> np.ndarray:
    m = np.asarray(x, dtype=float)
    if m.ndim == 1:
        m = m.reshape(-1, 1)
    if m.ndim != 2:
        raise ValueError(f"{name}: expected a windows by columns matrix, received {m.shape}")
    return m


def null_score_floor(n: int, metric: Callable = vus_pr,
                     y=None) -> ScoreFloor:
    """Constant score. What it measures is NOT zero, it is the prevalence.

    The null floor is worth about 1.41 times the prevalence on both benches, so on a creep run it is high by construction and not because the bench is easy.
    """
    s = null_floor(int(n))
    value = float(metric(s, _vector(y))) if y is not None else None
    return ScoreFloor("null", s, value, int(n),
                      note="constant score, no column opened")


def stopwatch_score_floor(n: int, metric: Callable = vus_pr,
                          y=None) -> ScoreFloor:
    """Score equal to the window index: position only.

    When it wins, the injections always fall at the same point and the model is learning the protocol. On the data of the second pass the stopwatch gets F1 0.6037 with precision 0.4785 and recall 0.8177 against a prevalence of 0.2399, so here it bites. The convention is the repository's, `score = index`, and it is not changed because changing it would make the numbers not comparable.
    """
    s = stopwatch_floor(int(n))
    value = float(metric(s, _vector(y))) if y is not None else None
    return ScoreFloor("clock", s, value, int(n),
                      note="window index, no column opened")


def random_spread(y, metric: Callable = vus_pr,
                  seeds: Sequence[int] = RANDOM_SEEDS,
                  name: str = "random") -> Spread:
    """The random floor as a DISTRIBUTION, which is the only honest form.

    A single draw is a sample of one. Measured over 400 seeds, the VUS-PR of the random floor lay between 0.7672 and 0.8517 with median 0.8068 and the default seed fell at the 7.5th percentile.

    It also returns where the repository's default seed falls, because the old tables use that one and the comparison serves to know how low they were.
    """
    yv = _vector(y)
    n = len(yv)
    values = []
    for s in seeds:
        values.append(float(metric(random_floor(n, int(s)), yv)))
    arr = np.asarray(values, dtype=float)
    v_declared = float(metric(random_floor(n, RANDOM_SEED), yv))
    perc = float(100.0 * np.mean(arr <= v_declared)) if len(arr) else None
    return Spread(
        name=name,
        n_seeds=len(arr),
        minimum=float(arr.min()),
        p2_5=float(np.percentile(arr, 2.5)),
        median=float(np.median(arr)),
        p97_5=float(np.percentile(arr, 97.5)),
        maximum=float(arr.max()),
        width=float(arr.max() - arr.min()),
        declared_seed_percentile=perc,
        seeds=tuple(int(s) for s in seeds),
        values=tuple(float(v) for v in arr),
    )


def n_sigma_score_floor(x, reference, metric: Callable = vus_pr,
                        y=None,
                        min_samples: int = MIN_REFERENCE_SAMPLES,
                        ) -> ScoreFloor:
    """Per-metric N-Sigma, mandatory: the simplest rule there is.

    Median and robust deviation per column on the reference, score equal to the maximum normalised deviation. With the fault time known that trivial floor ties or beats everything: 0.86 against 0.86, 0.96 against 0.95, 0.77 against 0.81. The three numbers are cited, not measured here.

    It carries in the detail how many columns were discarded and why: a column constant in the reference cannot say how many sigmas one is worth, and discarding it silently would change the score without saying so.
    """
    ns = _repo_n_sigma(x, reference, min_samples=min_samples)
    value = float(metric(ns.score, _vector(y))) if y is not None else None
    ref = ns.reference
    return ScoreFloor(
        "n_sigma", ns.score, value, len(ns.score),
        note="maximum normalised deviation across the columns",
        detail={
            "n_used_columns": int(len(ref.used_columns)),
            "n_discarded_columns": int(len(ref.discarded_columns)),
            "n_reference": int(ref.n_reference),
            "n_windows_without_data": int(len(ns.no_data_indices)),
        },
    )


def leave_out_template(other_labels: Sequence[np.ndarray], n: int,
                       alignment: str = "fraction") -> np.ndarray:
    """The template of the OTHER units' labels, imported from the repository and not rewritten.

    `fraction` brings the other labels onto the axis of the recording fraction, `tail` aligns them to the end. The two are `positional_oracle_loo.fraction_template` and `tail_template`, identical to the fraction template of `placebo_decider_check`.
    """
    others = [np.asarray(a, dtype=float) for a in other_labels]
    if alignment == "fraction":
        return OPL.fraction_template(others, int(n))
    if alignment == "tail":
        return OPL.tail_template(others, int(n))
    raise ValueError(f"allineamento sconosciuto: {alignment}")


def positional_oracle_floor(other_labels: Sequence[np.ndarray], n: int,
                            metric: Callable = vus_pr, y=None,
                            alignment: str = "fraction",
                            unit: str = "boot",
                            ) -> ScoreFloor:
    """Positional oracle with one unit left out.

    It opens no column: it only knows where the fault fell in the OTHER recordings. On the old data it was worth 0.9997 and 1.0000, on the consolidated second pass 0.6403 on average and 0.9999 at most over all runs, 0.9144 on average with median 0.9764 on the probe arm.

    `unit` says what was left out, and it is not a detail: the declared statistical unit is the BOOT. Leaving out the single run gives a higher floor, because the other runs of the same boot have the same template. Both are reported, never only one, as `positional_oracle_loo.misura` does.

    With empty `other_labels` it does NOT return zero: the template would be a vector of zeros and the floor would come out mute, that is fake. It raises ValueError, and the caller declares the row NOT_VERIFIABLE.
    """
    if not len(other_labels):
        raise ValueError(
            "positional oracle without other units: the template would be a "
            "vector of zeros and the floor would come out mute. The row must be "
            f"declared {UNVERIFIABLE}, not set to zero")
    s = leave_out_template(other_labels, n, alignment)
    value = float(metric(s, _vector(y))) if y is not None else None
    return ScoreFloor(
        "positional_oracle", s, value, int(n),
        note=f"it leaves out one {unit}, alignment {alignment}",
        detail={"n_other_unit": int(len(other_labels)),
                "unit_left_outside": unit,
                "alignment": alignment},
    )


def best_univariate_floor(x, reference, y, metric: Callable = vus_pr,
                          column_names: Optional[Sequence[str]] = None,
                          min_samples: int = MIN_REFERENCE_SAMPLES,
                          windows=None,
                          aggregation_mode: str = "max",
                          ) -> ScoreFloor:
    """The best single-column detector, mandatory on the Broken Correlation.

    For every column the score is the normalised deviation from the reference's median and robust deviation, that is N-Sigma on a single column. Then the BEST column is taken. The choice looks at the labels, so this is an ORACLE on the univariate family, not a deployable detector: it is an upper bound, and it must be read and written as such. A multivariate model that does not beat it gains nothing from being multivariate.

    The reason it is mandatory: the ONE-line rule `io_write != 0` alone gets VUS-PR 0.8788, and without this column next to it a number of the class cannot be read.

    With `windows` the matrix is per ROW, that is per (window, node) pair, and every column is aggregated per window with the declared mode before measuring it. Without `windows` the matrix is already per window.
    """
    X = _matrix(x, "x")
    ref = fit_n_sigma(reference, min_samples=min_samples)
    yv = _vector(y)
    per_column: dict[str, float] = {}
    best_j, best_v, best_s = -1, -math.inf, None
    for j in ref.used_columns:
        s = np.abs(X[:, j] - ref.centres[j]) / ref.scales[j]
        s = np.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0)
        if windows is not None:
            s, _ = aggregate_per_window(s, windows, aggregation_mode)
        if len(s) != len(yv):
            raise ValueError(
                f"the column gives {len(s)} scores, y wants {len(yv)}: "
                "`windows` is needed if the matrix is per row")
        try:
            v = float(metric(s, yv))
        except Exception:  # noqa: BLE001
            # a column that makes the metric raise is not worth silence: it is skipped and counted, not turned into a
            # zero
            continue
        name = column_names[j] if column_names is not None else f"col_{int(j)}"
        per_column[name] = v
        if v > best_v:
            best_j, best_v, best_s = int(j), v, s
    if best_s is None:
        raise ValueError(
            "no column of the reference produced a score: the "
            f"row must be declared {UNVERIFIABLE}")
    best_name = (column_names[best_j] if column_names is not None
                 else f"col_{best_j}")
    ranked = sorted(per_column.items(), key=lambda kv: -kv[1])
    return ScoreFloor(
        "best_univariate", best_s, best_v, len(best_s),
        note=("ORACLE on the univariate family: the column is chosen "
              "by looking at the labels, so it is an upper bound"),
        detail={
            "winning_column": best_name,
            "n_tried_columns": len(per_column),
            "n_discarded_columns_from_reference": int(len(ref.discarded_columns)),
            "aggregation": (aggregation_mode if windows is not None
                             else "none, matrix already per window"),
            "first_five": ranked[:5],
        },
    )


def stillness_floor(x, nodes: Sequence[str], window: int = 6,
                    metric: Callable = vus_pr, y=None,
                    ) -> ScoreFloor:
    """The STILLNESS-only detector: it recognises the freezing of the value.

    Formula taken from the stillness oracle of the name-free trials: log of the ratio between the causal expanding deviation and the six-window moving deviation, summed over the columns, per node. High means the metric stopped. It is causal and uses no names, so it is legal, and it is a masked oracle: it does not recognise the fault, it recognises how the fault was manufactured.

    Why it must be reported where it bites: it is worth 0.6526 on the honest bench and 0.8256 on the confirmation one, and there it is the REAL floor of the name-free lane, not the null one.

    FIDELITY THAT CANNOT BE PROVEN, and it must be said. The two numbers above come from the `dataset_20260821d` bench with the old VUS-PR, and that scale is withdrawn. So the formula is the same, but the published number is not reproducible and the row carries this note.

    Rewriting instead of importing is a declared choice: the original lives in a folder ignored by `.gitignore` and imports the August bench whole, which is not the bench of this campaign.
    """
    X = _matrix(x, "x")
    g = np.asarray(nodes, dtype=object)
    if len(g) != X.shape[0]:
        raise ValueError(f"x has {X.shape[0]} rows, nodes has {len(g)}")
    scores = np.zeros(X.shape[0], dtype=float)

    def _sd(block: np.ndarray, min_observations: int) -> np.ndarray:
        """Per-column deviation, NaN where the data are not enough.

        Columns with fewer than two finite values are set to NaN by hand instead of letting `nanstd` warn: a warning inside a floor is noise that hides the real ones. The suppression is local to this call, so it switches nothing off elsewhere.
        """
        import warnings  # noqa: PLC0415
        observed = np.sum(np.isfinite(block), axis=0)
        out = observed < max(2, int(min_observations))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            sd = np.nanstd(block, axis=0, ddof=1)
        sd = np.asarray(sd, dtype=float)
        sd[out] = np.nan
        return sd

    for node in np.unique(g):
        idx = np.flatnonzero(g == node)
        v = X[idx, :]
        m = v.shape[0]
        expanding = np.full(v.shape, np.nan)
        moving = np.full(v.shape, np.nan)
        for t in range(m):
            if t + 1 >= 6:
                expanding[t, :] = _sd(v[: t + 1, :], 6)
            a = max(0, t - window + 1)
            if t - a + 1 >= 3:
                moving[t, :] = _sd(v[a: t + 1, :], 3)
        r = np.log((np.nan_to_num(expanding, nan=0.0) + 1e-9)
                   / (np.nan_to_num(moving, nan=0.0) + 1e-9))
        r = np.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0)
        scores[idx] = r.sum(axis=1)
    value = float(metric(scores, _vector(y))) if y is not None else None
    return ScoreFloor(
        "steadiness", scores, value, X.shape[0],
        note=("formula of the stillness oracle of the name-free trials; the numbers 0.8256 and 0.6526 "
              "are on the old meter and are NOT reproducible here"),
        detail={"n_nodes": int(len(np.unique(g))), "moving_window": int(window)},
    )


def node_presence_floor(present, metric: Callable = vus_pr, y=None,
                        ) -> ScoreFloor:
    """The node is there or it is not, and that is all: no column opened.

    On the probe arm it is worth ONE, because the three probes have zero rows in all nineteen baselines, so the mere appearance of their columns is a perfect oracle.

    Two mandatory warnings next to this row. The first: looking at the presence of a row as a sign of normality is FORBIDDEN to the models, because the collector emits one row for every live node and looking at presence is looking at the list of live nodes. Here it is legitimate precisely because it is a floor, that is it serves to say how much that shortcut is worth. The second: on `corr_link_stack_node` of 174, which is an unpaired twin without its probe, presence is NOT an oracle and it must be said.
    """
    p = np.asarray(present, dtype=float)
    value = float(metric(p, _vector(y))) if y is not None else None
    return ScoreFloor(
        "node_presence", p, value, len(p),
        note="presence of a new row, no column opened",
        detail={"n_windows_with_presence": int(np.sum(p > 0))},
    )


def io_write_rule_floor(x, io_write_index: int,
                        metric: Callable = vus_pr, y=None,
                        ) -> ScoreFloor:
    """The ONE-line rule: `io_write != 0`.

    On its own it gets VUS-PR 0.8788, because the channel lights up only in the injector's probes. It goes next to every number of the bench, to show that it is beaten.

    The channel stays FORBIDDEN as a model feature (V10 of the contract): here it enters only as a floor, that is to measure how much the shortcut is worth.
    """
    X = _matrix(x, "x")
    s = (np.nan_to_num(X[:, int(io_write_index)], nan=0.0) != 0.0).astype(float)
    value = float(metric(s, _vector(y))) if y is not None else None
    return ScoreFloor(
        "rule_io_write", s, value, X.shape[0],
        note="one column, one inequality; channel forbidden to the models (V10)",
        detail={"n_firing_windows": int(s.sum())},
    )


# --------------------------------------------------------------------------
# Family 2: the DECISION floor
# --------------------------------------------------------------------------
def _operational_criterion():
    """Imports `count_broken_correlation.l1_criterion` on demand, not at module import.

    `count_broken_correlation` pulls in the harness and the thresholds, that is about two seconds. A decision floor is computed once per evaluation set, not once per cell, so those two seconds are paid once.
    """
    from ros2_anomaly.pipeline import count_broken_correlation as CL2  # noqa: PLC0415
    return CL2.l1_criterion, float(CL2.TEMPLATE_THRESHOLD)


def aggregate_per_window(row_scores, windows, mode: str = "max",
                         threshold: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    """From a per-ROW score to a per-WINDOW score, with a declared mode.

    A row is a (window, node) pair, and a ranking metric wants one number per window. How it is aggregated is NOT a detail: the same detector can rank very differently with the maximum of `|z|` and with the count of cells above the band, and for a per-cell detector how one aggregates across cells can matter more than which detector it is. So the mode is declared next to the number.

    The default is `max`, which is the convention of the repository's N-Sigma score. `count_above` counts the cells beyond `threshold` and is not scale invariant across regimes (T31, T32 of the contract): it is reported as a declared variant, not as an equivalent alternative.
    """
    s = np.asarray(row_scores, dtype=float)
    w = np.asarray(windows)
    if len(s) != len(w):
        raise ValueError(f"score has {len(s)} rows, windows has {len(w)}")
    order = np.asarray(sorted(set(w.tolist())))
    out = np.zeros(len(order), dtype=float)
    for i, ww in enumerate(order):
        v = s[w == ww]
        v = v[np.isfinite(v)]
        if not len(v):
            out[i] = 0.0
        elif mode == "max":
            out[i] = float(v.max())
        elif mode == "median":
            out[i] = float(np.median(v))
        elif mode == "count_above":
            out[i] = float((v > float(threshold)).sum())
        else:
            raise ValueError(f"unknown aggregation mode: {mode}")
    return out, order


def blind_decider_floor(other_labels: Sequence[np.ndarray], y,
                        threshold: Optional[float] = None,
                        unit: str = "boot",
                        ) -> DecisionFloor:
    """The positional blind decider: it opens no metric matrix.

    It only knows at which point of the recording the fault fell in the OTHER units. It brings the other labels into recording fraction, averages them, and flags the window if more than half of the others were anomalous at that relative position. Then it is judged with the operational criterion, that is at least one alarm inside the segment AND precision at least twice the prevalence.

    It is the floor of the COUNT, not of the score: if a decider that does not read the data passes the criterion, the criterion is measuring where the fault falls and not whether the model sees it. Measured: 30 out of 30 on the old bench with 1.85 per cent false alarms, 4 out of 16 on the honest ground with 7.30 per cent.

    The operational count is NEVER cited without the number of the blind decider in the same sentence.

    With empty `other_labels` it raises ValueError, for the same reason as the oracle: the template would be all zeros, the blind decider would come out mute and zero false alarms are not reported as zero.
    """
    criterion, repo_threshold = _operational_criterion()
    s_template = float(threshold if threshold is not None else repo_threshold)
    yv = _vector(y).astype(int)
    if not len(other_labels):
        raise ValueError(
            "blind decider without other units: the template would be a vector "
            f"of zeros. The row must be declared {UNVERIFIABLE}")
    tmpl = leave_out_template(other_labels, len(yv), "fraction")
    dec = (tmpl >= s_template).astype(int)
    judgement = criterion(dec, yv, float("nan"))
    return DecisionFloor(
        "blind_decider", dec, dict(judgement), len(yv), int(len(other_labels)),
        note=(f"template >= {s_template}, it leaves out one {unit}, "
              f"operational criterion with lift {DECLARED_LIFT}"),
    )


def operational_judgement(decision, y) -> dict:
    """The repository's operational criterion on any decision.

    It serves to put the model and the blind decider in the same column: without the same arithmetic the two numbers are not comparable.
    """
    criterion, _ = _operational_criterion()
    return dict(criterion(np.asarray(decision, dtype=int),
                          _vector(y).astype(int), float("nan")))


# --------------------------------------------------------------------------
# Family 3: the ATTRIBUTION floors
# --------------------------------------------------------------------------
def exact_node(target: str) -> str:
    """The EXACT name of the target node, from the manifest field.

    In the manifest the target of a probe has no leading slash (`perception_logic`) and that of a real node has one (`/move_group`). Here it is normalised once only, and the comparison stays by EQUALITY. Substring matching is forbidden (V13 of the contract) and on these data it is a live trap: in a `/move_group` run there is also `/move_group_private_94349774679680`, measured.
    """
    b = str(target)
    return b if b.startswith("/") else "/" + b


def constant_node_floor(cases: Sequence[LocalizationCase],
                        node: str = DECLARED_CONSTANT_NODE,
                        k_values: Sequence[int] = DECLARED_K,
                        with_ranking: bool = False,
                        ) -> AttributionFloor:
    """THE FLOOR THAT WAS MISSING: an attributor that ALWAYS answers the same name.

    In the forty-four recordings of the real-node arm of the second pass the target is always `/move_group`, twenty-four out of twenty-four in simulation, sixteen out of sixteen on the TIAGo, four out of four on the TIAGo Pro, and in the anomaly register there is no key for the seed of the target. So on that arm this floor has accuracy 1.000, and no attribution number is published without its row next to it.

    The name is DECLARED, not searched for in the data: searching for it would be an oracle. For the upper bound of the constant family there is `constant_node_oracle_floor`, which labels it as such.

    A constant attributor names a node it did not evaluate, and the localisation module refuses a name outside the candidates, because for a real detector that is the symptom of two mixed sources. Here the declared node is ADDED to the window's candidates when it is missing, and how many times it happened is in the detail as `n_node_added_to_candidates`. It is not hidden and not thrown away: a window discarded silently is the defect that rule V39 forbids.

    TWO FORMS, AND BOTH ARE NEEDED. Without `with_ranking` the floor is a NAMER: it gives a name and that is all, so precision, recall, false attribution and conditional accuracy are defined and metrics 7, 8 and 9 stay undefined, because there is no ranking. With `with_ranking` it puts the declared node first and all the others tied below, so the accuracy at the first name is also defined and the floor is comparable with the attribution numbers the project cites in that form, such as "29 out of 57 at the first name". In that form the median normalised margin is 1.0 by construction and means nothing: it is the defect the localisation module calls (c), and it must be read together with the width of the ranking.

    The keyword names stay as they are: run_mechanisms passes them.
    """
    new, n_added = [], 0
    for c in cases:
        if not c.detected:
            new.append(c)
            continue
        cand = (list(c.candidates) if c.candidates is not None
                else (list(c.scores) if c.scores is not None else None))
        if cand is not None and node not in cand:
            cand = sorted(set(cand) | {node})
            n_added += 1
        scores = None
        if with_ranking:
            if cand is None:
                raise ValueError(
                    "with_ranking needs the candidates of the window: "
                    "without them, a ranking cannot be built and it is not "
                    "invented")
            scores = {n: (1.0 if n == node else 0.0) for n in cand}
        new.append(LocalizationCase(
            window=c.window, culprit=c.culprit, named=node,
            abstained=False, detected=True, scores=scores,
            candidates=cand, target=c.target))
    r = localization_metrics(new, k_values=k_values)
    note = ("name declared a priori; no ranking, so the metrics "
            "7, 8 and 9 stay undefined by construction")
    if with_ranking:
        note = ("name declared a priori put first, the others tied "
                "below: the first-name accuracy is defined, the normalised "
                "margin is 1.0 by construction and is not read")
    return AttributionFloor(
        "constant_node", node, False, r, note=note,
        detail={"n_node_added_to_candidates": n_added,
                "with_ranking": bool(with_ranking)})


def constant_node_oracle_floor(cases: Sequence[LocalizationCase],
                               run_per_case: Optional[Sequence[str]] = None,
                               k_values: Sequence[int] = DECLARED_K,
                               ) -> AttributionFloor:
    """The best constant name POSSIBLE, that is the bound of the family.

    It is chosen by looking at the labels, so it is a number found after seeing the data and it is labelled as such (M65 of the contract). It serves one thing only: saying how high an attributor that looks at nothing gets, on THIS evaluation set.

    With `run_per_case` it also reports the winner counted PER RUN, and the two do not coincide: measured on C2_robot, per window the creep probe wins, because the creep runs are long and carry many positive windows, and per run `/move_group` wins. It is the same reason why aggregating windows is forbidden as a ranking metric: that family favours the subpopulations with higher prevalence (V32 of the contract), and the density is worth an implicit weight factor of six (M60).
    """
    per_window: dict[str, int] = {}
    per_run: dict[str, set[str]] = {}
    for i, c in enumerate(cases):
        if not (c.detected and c.culprit):
            continue
        per_window[c.culprit] = per_window.get(c.culprit, 0) + 1
        if run_per_case is not None:
            per_run.setdefault(c.culprit, set()).add(str(run_per_case[i]))
    if not per_window:
        raise ValueError(
            "no case with a culprit among the detected ones: the constant "
            f"floor is {UNVERIFIABLE} on this set")
    node = max(sorted(per_window), key=lambda n: per_window[n])
    node_run = (max(sorted(per_run), key=lambda n: len(per_run[n]))
                if per_run else None)
    p = constant_node_floor(cases, node=node, k_values=k_values)
    note = ("name CHOSEN on the data: upper bound of the constant family, "
            f"{per_window[node]} windows out of {sum(per_window.values())}")
    if node_run is not None:
        note += (f"; counted per RUN {node_run} wins instead, "
                 f"{len(per_run[node_run])} runs out of "
                 f"{len(set(str(r) for r in run_per_case))}")
    return AttributionFloor(
        "oracle_constant_node", node, True, p.result, note=note,
        detail={
            "node_per_windows": node,
            "n_windows_of_winner": per_window[node],
            "node_per_run": node_run,
            "n_runs_of_winner": (len(per_run[node_run]) if node_run else None),
            **p.detail,
        })


def blind_prior_floor(cases: Sequence[LocalizationCase],
                      declared_probes: Sequence[str],
                      seed: int = RANDOM_SEED,
                      k_values: Sequence[int] = DECLARED_K,
                      ) -> AttributionFloor:
    """The blind prior: it ranks the nodes knowing ONLY which ones are probes of the injector.

    It looks at no telemetry. It gives score one to the nodes in the declared list of probes and zero to all the others. If there is no probe in the window it ABSTAINS, and the abstention is a declared rule, not a silence: the localisation module separates them, and conditional accuracy and abstention rate are read only in pairs.

    Why it is mandatory: the three probes have zero rows in all nineteen baselines, so on the probe arm presence alone is a perfect oracle, and an attributor that exploits that regularity takes everything without learning anything.

    The list of probes is DECLARED by name and not deduced by heuristics (M28 of the contract), and it is not read from the run being judged: it is the union of the probe targets of the perimeter, the same for all runs.

    Ties are broken with a draw at a declared seed, because breaking a tie by alphabetical order or by absolute value reintroduces identity through the back door (V22 and V24 of the contract).
    """
    probes = {str(s) if str(s).startswith("/") else "/" + str(s)
              for s in declared_probes}
    rng = np.random.default_rng(int(seed))
    new, n_abstentions, n_with_probe, n_multiple_probes = [], 0, 0, 0
    for c in cases:
        if not c.detected:
            new.append(c)
            continue
        cand = (list(c.candidates) if c.candidates is not None
                else (list(c.scores) if c.scores is not None else None))
        if cand is None:
            raise ValueError(
                "the blind prior needs the candidates of the window: "
                "without them, the observability of the culprit is unknown and it is not "
                "invented")
        present = [n for n in cand if n in probes]
        if not present:
            n_abstentions += 1
            new.append(LocalizationCase(
                window=c.window, culprit=c.culprit, named=None,
                abstained=True, detected=True, scores=None,
                candidates=cand, target=c.target))
            continue
        n_with_probe += 1
        if len(present) > 1:
            n_multiple_probes += 1
        chosen = present[int(rng.integers(len(present)))]
        new.append(LocalizationCase(
            window=c.window, culprit=c.culprit, named=chosen,
            abstained=False, detected=True, scores=None,
            candidates=cand, target=c.target))
    r = localization_metrics(new, k_values=k_values)
    return AttributionFloor(
        "blind_prior", None, False, r,
        note=(f"declared list of {len(probes)} probes, seed {int(seed)}; "
              f"abstained on {n_abstentions} cases, a single probe present on "
              f"{n_with_probe - n_multiple_probes}, more than one on "
              f"{n_multiple_probes}"))


# --------------------------------------------------------------------------
# The completeness of the table: a missing row is declared, not skipped
# --------------------------------------------------------------------------
def check_completeness(rows: Mapping[str, object],
                       with_attribution: bool = True,
                       where_they_bite: Sequence[str] = (),
                       ) -> None:
    """Raises ValueError if a mandatory row is missing. It does not warn: it stops.

    `all_floors()` of the repository returns four, and a table that puts four in believes it put them all in. Here a missing row is an error, because a number without its floor next to it is not published.

    A row that is there but is worth MISSING or NOT_VERIFIABLE passes: the not verifiable outcome is first class and is published as such. What does not pass is silence.
    """
    expected = list(MANDATORY_ROWS)
    if not with_attribution:
        expected = [n for n in expected if FAMILY[n] != "attribution"]
    expected += [n for n in where_they_bite]
    absent = [n for n in expected if n not in rows]
    if absent:
        raise ValueError(
            "the table cannot be published: the rows of the floors are missing "
            + ", ".join(absent)
            + ". A row that cannot be computed is written "
            + f"'{UNVERIFIABLE}' with the reason, it is not omitted")


def rows_summary(rows: Mapping[str, object]) -> list[dict]:
    """The floor rows in the declared order, ready for a table."""
    out = []
    for name in list(MANDATORY_ROWS) + list(ROWS_WHERE_THEY_BITE):
        if name not in rows:
            continue
        v = rows[name]
        if isinstance(v, str):
            out.append({"floor": name, "family": FAMILY.get(name, ""),
                        "state": v})
        else:
            out.append(v.riga())  # type: ignore[union-attr]
    return out


# --------------------------------------------------------------------------
# Reading the real data. Only the tests and whoever wants to redo them by hand need it.
# --------------------------------------------------------------------------
def _correct_segment(v: dict) -> tuple[int, int]:
    """The fault segment in absolute window_ids, with the correct formula.

    `i0 = first_window_id + floor(start/10)`, `i1 = first_window_id + ceil(end/10)`. It is imported from `build_campaign_bench.segment`, which is the bench builder of this campaign, because the repository's builder assumes `first_window_id = 0`: true in simulation, FALSE on the robot, where it is 1, 2 or 3 on all 57 runs of C2, and the labels would come out shifted by one to three ten-second steps.
    """
    from ros2_anomaly.data import build_campaign_bench as cbc  # noqa: PLC0415
    return cbc.segment(v)


def load_run(dataset: str | Path, run_id: str,
             columns: Optional[Sequence[str]] = None) -> dict:
    """Reads a run from the campaign dataset: labels, nodes, candidates.

    Returns the labels per WINDOW (not per row), the candidates per window, the exact culprit and the segment. The per-window labels are the shape the score and decision floors need; the candidates serve the attribution ones.
    """
    import pandas as pd  # noqa: PLC0415

    ds = Path(dataset)
    man = json.loads((ds / "manifest.json").read_text())["runs"]
    if run_id not in man:
        raise KeyError(f"run missing from the manifest: {run_id}")
    v = man[run_id]
    i0, i1 = _correct_segment(v)
    sess = ds / "sessions" / v["test_session"]
    csv = sorted(sess.glob("aggregated_*.csv"))
    if not csv:
        raise FileNotFoundError(f"no aggregated_*.csv in {sess}")
    usecols = ["window_id", "node_name"] + list(columns or [])
    df = pd.concat([pd.read_csv(c, usecols=usecols) for c in csv],
                   ignore_index=True)
    windows = np.asarray(sorted(df["window_id"].unique()), dtype=int)
    y = ((windows >= i0) & (windows <= i1)).astype(int)
    candidates = {int(w): sorted(set(g["node_name"].astype(str)))
                  for w, g in df.groupby("window_id")}
    return {
        "run_id": run_id,
        "windows": windows,
        "y": y,
        "segment": (int(i0), int(i1)),
        "culprit": exact_node(v["target_name"]),
        "target_manifest": v["target_name"],
        "route": v.get("route", ""),
        "machine": v.get("machine", ""),
        "candidates": candidates,
        "rows": df,
    }


def declared_metrics() -> tuple[str, ...]:
    """The thirteen metrics of the campaign bench, imported and not rewritten.

    They are `build_slow_drift_bench.METRICS`, in the order that `build_campaign_bench.py:127` checks at every build. Importing them serves one thing: if the repository changes the list, the floors change with it instead of silently measuring something else.
    """
    from ros2_anomaly.data import build_campaign_bench as cbc  # noqa: PLC0415
    return tuple(cbc.METRICS)


def load_reference(dataset: str | Path, run_id: str,
                   protocol: str = "P0",
                   columns: Optional[Sequence[str]] = None) -> dict:
    """The clean reference of a run, from the protocol's `meta.json`.

    It is neither chosen nor guessed: the dataset declares it, field `baseline_session` of that protocol's `meta.json`. Changing the protocol changes the reference, and a floor is measured on THE SAME protocol as the number it must floor.
    """
    import pandas as pd  # noqa: PLC0415

    ds = Path(dataset)
    meta_p = ds / protocol / run_id / "meta.json"
    if not meta_p.is_file():
        raise FileNotFoundError(f"protocol {protocol} missing for {run_id}")
    meta = json.loads(meta_p.read_text())
    base = ds / meta["baseline_session"]
    csv = sorted(base.glob("aggregated_*.csv"))
    if not csv:
        raise FileNotFoundError(f"no aggregated_*.csv in {base}")
    usecols = ["window_id", "node_name"] + list(columns or [])
    df = pd.concat([pd.read_csv(c, usecols=usecols) for c in csv],
                   ignore_index=True)
    return {"session": meta["baseline_session"], "rows": df,
            "protocol": protocol}


def oracle_restricted_cases(run: dict) -> list[LocalizationCase]:
    """The localisation cases in `oracle-restricted` mode.

    Only the windows inside the segment are judged, that is the detection is given to the system for free. It is one of the two mandatory modes, and reporting only this one is leakage: the jump between `oracle-restricted` and `deployment` is published (localisation section). The first is here because it is the one that isolates attribution from detection; the second is built by whoever holds the model's decisions, because it depends on them.
    """
    cases = []
    for w, yy in zip(run["windows"], run["y"]):
        cand = run["candidates"].get(int(w), [])
        cases.append(LocalizationCase(
            window=int(w),
            culprit=run["culprit"] if yy else None,
            named=None, abstained=False, detected=bool(yy),
            scores=None, candidates=cand,
            target=run["target_manifest"]))
    return cases


def declared_probes(dataset: str | Path) -> tuple[str, ...]:
    """The list of probe nodes of the perimeter, by name and not by heuristics.

    It is taken from the manifest: they are the targets of the runs with `route == 'dummy_node'`, that is the nodes the injector creates. The list is the same for all runs of the dataset, so it is not read from the block being judged (M28).
    """
    man = json.loads((Path(dataset) / "manifest.json").read_text())["runs"]
    names = {exact_node(v["target_name"]) for v in man.values()
             if v.get("route") == "dummy_node"}
    return tuple(sorted(names))


def fold_map(dataset: str | Path) -> dict[str, str]:
    """The run to boot map, read ONLY from folds.json.

    It imports `train_all.load_folds`, which is the only right source and raises an error if the file is missing: `folds.json` is boot to list of runs, and whoever reads it by hand with `fold.get(run_id)` always gets nothing. The fold is NOT derived from the block name, because the blocks share boots and block 21 contains three (M05 of the contract).
    """
    from ros2_anomaly.pipeline import train_all as train_all  # noqa: PLC0415
    return train_all.load_folds(Path(dataset))


def labels_per_boot(dataset: str | Path,
                             exclude_run: Sequence[str] = (),
                             ) -> dict[str, list[np.ndarray]]:
    """The per-window labels of every run, grouped by BOOT.

    The positional oracle and the blind decider need it: the unit left out is the boot, not the run, because two runs of the same boot are not two folds (D17 of the contract).

    The runs without positives do not enter: a baseline has no template, and putting it among the others would silently lower the template.

    The name and the keyword name stay: the worker refers to this function.
    """
    ds = Path(dataset)
    man = json.loads((ds / "manifest.json").read_text())["runs"]
    fold = fold_map(ds)
    per_boot: dict[str, list[np.ndarray]] = {}
    for rid in man:
        if rid in exclude_run:
            continue
        boot = str(fold.get(rid, "BOOT_UNKNOWN"))
        r = load_run(ds, rid)
        if r["y"].sum() == 0:
            continue
        per_boot.setdefault(boot, []).append(r["y"])
    return per_boot


# --------------------------------------------------------------------------
# The floors of ONE evaluation set, all together, only once
# --------------------------------------------------------------------------
def set_floors(*, dataset: str | Path, protocol: str,
               run: Sequence[str],
               metric_allowlist: Optional[Sequence[str]] = None,
               list: Optional[Sequence[str]] = None,
               admitted_boots: Optional[Sequence[str]] = None,
               ) -> dict:
    """All the floors of an evaluation set, in one pass.

    WHY ONE FUNCTION AND NOT ONE PER MODEL. "The floors are computed on THE SAME evaluation set, with THE SAME aggregation as the models, and ONCE PER SET, not once per model. The mistake of aggregating them differently made three of the project's numbers irreproducible" (P28). The scheduler calls it once per (dataset, protocol, metric set, role) and the row that comes out sits in the same table as the models, not in an appendix (P06, P30).

    THE AGGREGATION IS THAT OF THE MODELS, BOTH. Mean of folds as primary, because the declared unit is the boot, and median per recording as declared secondary, because the two flip the lead and both are published (P20, P21).

    WHAT IT DOES NOT DO. It does not invent a floor the material does not allow: where it is missing, the row says MISSING with the reason, because a number without its floor next to it is not published (P27) and a row that keeps quiet about a missing floor makes publishable a number that is not.

    The keyword names stay as they are: the worker passes them.
    """
    ds = Path(dataset)
    wanted = tuple(list) if list else None
    def needed(name: str) -> bool:
        return wanted is None or name in wanted

    asked = tuple(metric_allowlist) if metric_allowlist else declared_metrics()
    # THE COLUMNS ASKED FOR AND THE COLUMNS THAT ARE THERE ARE NOT THE SAME THING, and the difference is COUNTED instead
    # of killing the cell. Measured: the v1 set asks for 27 metrics and two of those, `io_read_kbs` and
    # `cb_cpu_share`, are not columns of these CSVs, because the first is constant on the two robots and the second is
    # in DROP_COLUMNS of build_dataset. With the bare list the floors cell would die with "Usecols do not match
    # columns". A row removed without a trace is the defect of this class (D54), so here they are intersected and
    # those left out are written.
    import pandas as pd  # noqa: PLC0415
    real_columns: set[str] = set()
    for sess in sorted((ds / "sessions").iterdir()):
        csv = sorted(sess.glob("aggregated_*.csv"))
        if csv:
            real_columns = set(pd.read_csv(csv[0], nrows=0).columns)
            break
    met = tuple(m for m in asked if m in real_columns) or declared_metrics()
    outside_csv = tuple(m for m in asked if m not in real_columns)
    fold = fold_map(ds)
    per_boot = labels_per_boot(ds)
    # THE SEALED BOOTS AND THE RESERVED DO NOT ENTER EVEN A FLOOR. The positional oracle and the blind decider read
    # the labels of the OTHER boots, and without this filter they would also read the six sealed and the three
    # reserved ones: on a sealed block no model run is done until development is frozen (D10), and a template built
    # on those too is a way of looking at the hold-out. Measured now: without the filter the denominator is 19 boots
    # on C2_robot, that is all of them, sealed included.
    if admitted_boots is not None:
        admitted = set(str(a) for a in admitted_boots)
        discarded = sorted(set(per_boot) - admitted)
        per_boot = {k: v for k, v in per_boot.items()
                    if k in admitted}
    else:
        discarded = []

    # per_run keeps the value of every floor on every run; then it is aggregated with the two declared statistics,
    # never with one only.
    per_run: dict[str, dict[str, float]] = {}
    notes: dict[str, str] = {}
    all_cases: list[LocalizationCase] = []
    cases_per_via: dict[str, list[LocalizationCase]] = {}
    run_per_case: list[str] = []
    man = json.loads((ds / "manifest.json").read_text())["runs"]

    for rid in run:
        if rid not in man:
            notes.setdefault("absent_runs", "")
            notes["absent_runs"] += f" {rid}"
            continue
        r = load_run(ds, rid, columns=met)
        y = r["y"]
        n = len(y)
        mine = str(fold.get(rid, "BOOT_UNKNOWN"))
        others = [yy for boot, items in per_boot.items() if boot != mine
                  for yy in items]

        if needed("null"):
            per_run.setdefault("null", {})[rid] = \
                null_score_floor(n, y=y).value
        if needed("clock"):
            per_run.setdefault("clock", {})[rid] = \
                stopwatch_score_floor(n, y=y).value
        if needed("random_400_seeds"):
            f = random_spread(y)
            per_run.setdefault("random_400_seeds", {})[rid] = f.median
            per_run.setdefault("random_400_min_seeds", {})[rid] = f.minimum
            per_run.setdefault("random_400_max_seeds", {})[rid] = f.maximum
            notes["random_400_seeds"] = (
                "DISTRIBUTION over 400 seeds, not a draw: minimum, median and "
                "maximum are reported, and the default seed of the repository "
                "falls at the percentile declared in the range")
        if others:
            if needed("positional_oracle"):
                per_run.setdefault("positional_oracle", {})[rid] = \
                    positional_oracle_floor(others, n, y=y,
                                            unit="boot").value
            if needed("blind_decider"):
                c = blind_decider_floor(others, y, unit="boot")
                per_run.setdefault("blind_decider_fpr", {})[rid] = \
                    c.judgement.get("fpr_run")
                per_run.setdefault("caught_blind_decider", {})[rid] = \
                    float(bool(c.judgement.get("operating_caught")))
                notes["blind_decider"] = (
                    "floor of the DECISION, not of the score: the operational "
                    "count is never cited without the number of the blind decider "
                    "in the same sentence (P36)")
        else:
            notes["positional_oracle"] = (
                f"{UNVERIFIABLE}: no other boot with positives, "
                "the template would be a vector of zeros")

        if needed("n_sigma_per_metric"):
            try:
                ref = load_reference(ds, rid, protocol, columns=met)
                Xte = r["rows"][list(met)].to_numpy(float)
                Xref = ref["rows"][list(met)].to_numpy(float)
                wte = r["rows"]["window_id"].to_numpy(int)
                ns = _repo_n_sigma(Xte, Xref)
                s_win, _ = aggregate_per_window(ns.score, wte, "max")
                per_run.setdefault("n_sigma_per_metric", {})[rid] = \
                    float(vus_pr(s_win, y))
                notes["n_sigma_per_metric"] = (
                    "mandatory: with the fault time known that trivial "
                    "floor ties or beats everything, 0.86 against "
                    "0.86 and 0.96 against 0.95 (P34). Aggregation across cells: "
                    "maximum, and the axis is declared because the same "
                    "detector is worth 0.8755 with the maximum and 0.1863 with the "
                    "count")
            except Exception as e:
                notes["n_sigma_per_metric"] = (
                    f"{MISSING}: {type(e).__name__}: {e}")

        cases = oracle_restricted_cases(r)
        all_cases += cases
        run_per_case += [rid] * len(cases)
        route = str(man[rid].get("route") or "not_declared")
        cases_per_via.setdefault(route, []).extend(cases)

    # --- the attribution floors, on the whole set ---------------
    # They are computed on the set and NOT per run, because attribution is judged on the windows inside the segment and
    # a single run does not have enough cases. The constant node is also reported SPLIT BY REAL TARGET: a number
    # aggregated over the two paths says nothing about either, because on the pre-existing target no model ever puts
    # the culprit first and all the rest comes from the other path (T54).
    attribution: dict[str, dict] = {}
    if all_cases and needed("constant_node"):
        attribution["constant_node"] = constant_node_floor(all_cases).riga()
        attribution["constant_node"]["mandatory_why"] = (
            f"the target is {DECLARED_CONSTANT_NODE} in 44 runs out of 44 of the "
            "real-node arm, so an attributor that always answers "
            f"{DECLARED_CONSTANT_NODE} has accuracy 1.000 on that branch. "
            "No attribution number is published without this row "
            "next to it (P32, P45)")
        for route, cases in sorted(cases_per_via.items()):
            if cases:
                attribution[f"constant_node__route_{route}"] = \
                    constant_node_floor(cases).riga()
        attribution["oracle_constant_node"] = constant_node_oracle_floor(
            all_cases, run_per_case=run_per_case).riga()
    if all_cases and needed("attribution_blind_prior"):
        try:
            probes = declared_probes(ds)
            attribution["blind_prior"] = \
                blind_prior_floor(all_cases, probes).riga()
        except Exception as e:
            notes["attribution_blind_prior"] = f"{MISSING}: {type(e).__name__}: {e}"

    # --- the aggregation, BOTH statistics --------------------------
    rows: dict[str, dict] = {}
    for name, values in sorted(per_run.items()):
        good = {k: v for k, v in values.items() if v is not None}
        if not good:
            rows[name] = {"state": MISSING,
                          "note": "no value that can be computed on this set"}
            continue
        per_fold: dict[str, list[float]] = {}
        for rid, v in good.items():
            per_fold.setdefault(str(fold.get(rid, "BOOT_UNKNOWN")),
                                []).append(float(v))
        means = [statistics.fmean(v) for _, v in sorted(per_fold.items())]
        rows[name] = {
            "family": "score" if "fpr" not in name and "caught" not in name
                        else "decision",
            "fold_mean": statistics.fmean(means),
            "median_per_recording": statistics.median(good.values()),
            "G": len(per_fold),
            "n_run": len(good),
            "note": notes.get(name, ""),
        }
    for name, row in attribution.items():
        rows[name] = {"family": "attribution", **row}
    for name in (wanted or ()):
        if name not in rows:
            rows[name] = {"state": MISSING,
                          "note": notes.get(name, "not computed on this "
                                                  "set and the reason was not "
                                                  "recorded")}
    rows["__denominators__"] = {
        "requested_runs": len(run), "read_runs": len(set(run_per_case)),
        "admitted_boots_with_positives": len(per_boot),
        "discarded_boots_from_template": discarded,
        "discarded_why": (
            "outside the perimeter of the split: sealed or reserved. "
            "On a sealed block no model runs until "
            "the development is frozen (D10), and a template built on those "
            "too is a way of looking at the hold-out") if discarded else "",
        "requested_metrics": len(asked),
        "used_metrics": len(met),
        "metrics_outside_csv": list(outside_csv),
        "why_outside": (
            "requested by the metric set but missing from the columns of the "
            "CSV files of this dataset: they are counted instead of killing the cell, "
            "because a row removed without a trace is the defect of this "
            "class (D54)") if outside_csv else "",
        "protocol": protocol,
        "aggregation": "fold_mean primary, median_per_recording "
                        "declared secondary (P20)",
    }
    return rows


# --------------------------------------------------------------------------
# The tests on the real data
# --------------------------------------------------------------------------
def main() -> int:
    """Tests on `datasets/C2_robot`, with the denominators printed next to them."""
    ds = DATASET_ROOT / "C2_robot"
    man = json.loads((ds / "manifest.json").read_text())["runs"]
    fold = fold_map(ds)
    print(f"=== DATASET {ds}")
    print(f"    runs in the manifest: {len(man)}")
    vias: dict[str, int] = {}
    targets: dict[str, int] = {}
    for v in man.values():
        vias[v.get("route", "?")] = vias.get(v.get("route", "?"), 0) + 1
        b = exact_node(v["target_name"])
        targets[b] = targets.get(b, 0) + 1
    print(f"    declared taxonomy: target created by the injector "
          f"{vias.get('dummy_node', 0)}, pre-existing target "
          f"{vias.get('stack_node', 0)}")
    print(f"    runs with target {DECLARED_CONSTANT_NODE}: "
          f"{targets.get(DECLARED_CONSTANT_NODE, 0)} out of {len(man)}")
    probes = declared_probes(ds)
    print(f"    declared probes: {len(probes)} -> {', '.join(probes)}")

    # one real-node run and one probe run, to see the two directions of the constant-node floor
    rid_real = next(k for k, v in man.items()
                    if exact_node(v["target_name"]) == DECLARED_CONSTANT_NODE)
    rid_probe = next(k for k, v in man.items() if v.get("route") == "dummy_node")

    print("\n=== 1. SCORE FLOORS, real-node run")
    r = load_run(ds, rid_real)
    print(f"    run {r['run_id']}")
    print(f"    windows {len(r['y'])}, positives {int(r['y'].sum())}, "
          f"prevalence {r['y'].mean():.4f}, segment {r['segment']}, "
          f"culprit {r['culprit']}")
    p_null = null_score_floor(len(r["y"]), y=r["y"])
    p_clock = stopwatch_score_floor(len(r["y"]), y=r["y"])
    print(f"    null        VUS-PR {p_null.value:.4f}")
    print(f"    stopwatch   VUS-PR {p_clock.value:.4f}")

    print("\n=== 2. RANDOM FLOOR AS A DISTRIBUTION, not as a draw")
    f400 = random_spread(r["y"], seeds=RANDOM_SEEDS)
    f8 = random_spread(r["y"], seeds=FROZEN_SEEDS, name="seed_otto_random")
    for f in (f400, f8):
        print(f"    {f.name:18s} n_seeds {f.n_seeds:4d}  min {f.minimum:.4f}  "
              f"median {f.median:.4f}  max {f.maximum:.4f}  "
              f"width {f.width:.4f}")
    print(f"    seed {RANDOM_SEED} of the repository module falls at the "
          f"{f400.declared_seed_percentile:.1f}th percentile of the 400")

    print("\n=== 3. POSITIONAL ORACLE AND BLIND DECIDER, boot left out")
    per_boot = labels_per_boot(ds, exclude_run=[rid_real])
    mine = str(fold.get(rid_real, "BOOT_UNKNOWN"))
    other_fold = [yy for boot, items in per_boot.items() if boot != mine
                  for yy in items]
    other_run = [yy for items in per_boot.values() for yy in items]
    print(f"    boots in the dataset {len(per_boot)}, mine is {mine}")
    print(f"    other runs with positives: same boot excluded "
          f"{len(other_fold)}, all {len(other_run)}")
    o_fold = positional_oracle_floor(other_fold, len(r["y"]), y=r["y"],
                                     unit="boot")
    o_run = positional_oracle_floor(other_run, len(r["y"]), y=r["y"],
                                    unit="run")
    print(f"    positional oracle, boot left out      VUS-PR {o_fold.value:.4f}")
    print(f"    positional oracle, run left out       VUS-PR {o_run.value:.4f}")
    blind = blind_decider_floor(other_fold, r["y"], unit="boot")
    g = blind.judgement
    print(f"    blind decider: operating_caught {g['operating_caught']}, "
          f"detected {g['detected']}, alarms {g['n_alarms']}, "
          f"false {g['n_false_alarms']} out of {g['n_windows_sane']} clean, "
          f"fpr {g['fpr_run']}, precision {g['alarm_precision']} against "
          f"threshold {g['precision_threshold']}")

    print("\n=== 4. THE CONSTANT-NODE FLOOR, the two directions")
    for rid, label in ((rid_real, "pre-existing target"),
                       (rid_probe, "target created by the injector")):
        rr = load_run(ds, rid)
        cases = oracle_restricted_cases(rr)
        pc = constant_node_floor(cases)
        rl = pc.result
        print(f"    {label:34s} run {rid[:46]}")
        print(f"      real culprit {rr['culprit']}, the floor always says "
              f"{DECLARED_CONSTANT_NODE}")
        print(f"      precision {rl.attribution_precision}, recall "
              f"{rl.attribution_recall}, false attribution "
              f"{rl.false_attribution_rate}, evaluable cases "
              f"{rl.n_evaluable} out of {rl.n_cases}")

    print("\n=== 5. CONSTANT NODE ON THE WHOLE SET, and on the two branches")
    all_cases: list[LocalizationCase] = []
    cases_pre: list[LocalizationCase] = []
    cases_probe: list[LocalizationCase] = []
    cases_mg: list[LocalizationCase] = []
    all_runs: list[str] = []
    n_absent, n_runs_taken = 0, 0
    for rid, v in man.items():
        rr = load_run(ds, rid)
        cs = oracle_restricted_cases(rr)
        all_cases += cs
        all_runs += [rid] * len(cs)
        (cases_pre if v.get("route") == "stack_node" else cases_probe).extend(cs)
        if rr["culprit"] == DECLARED_CONSTANT_NODE:
            cases_mg += cs
        inside = [c for c in cs if c.detected]
        if inside and not any(c.culprit in (c.candidates or []) for c in inside):
            n_absent += 1
        if rr["culprit"] == DECLARED_CONSTANT_NODE:
            n_runs_taken += 1
    for name, cs in (("all 57 runs", all_cases),
                     ("pre-existing target", cases_pre),
                     (f"only target {DECLARED_CONSTANT_NODE}", cases_mg),
                     ("target created by the injector", cases_probe)):
        pc = constant_node_floor(cs)
        rl = pc.result
        print(f"    {name:34s} precision {rl.attribution_precision:.4f}  "
              f"evaluable {rl.n_evaluable:5d}  culprit absent "
              f"{rl.n_culprit_absent}  node added to the candidates "
              f"{pc.detail['n_node_added_to_candidates']}")
    print(f"    THE TWO UNITS DO NOT GIVE THE SAME NUMBER: per WINDOW the "
          f"precision over all 57 is the one above, per RUN it is "
          f"{n_runs_taken}/{len(man)} = {n_runs_taken / len(man):.4f}")
    for name, cs in (("all 57 runs", all_cases),
                     (f"only target {DECLARED_CONSTANT_NODE}", cases_mg)):
        pk = constant_node_floor(cs, with_ranking=True)
        rk = pk.result
        print(f"    with ranking, {name:30s} accuracy at the first name "
              f"{rk.accuracy_at_k.get(1)}, at the first three "
              f"{rk.accuracy_at_k.get(3)}, k covers the list "
              f"{dict(rk.n_k_covers_list)}")
    orac = constant_node_oracle_floor(all_cases, run_per_case=all_runs)
    print(f"    best constant name POSSIBLE over all: {orac.node_used}, "
          f"precision {orac.result.attribution_precision:.4f} "
          f"(chosen on the data: {orac.chosen_on_data})")
    print(f"    {orac.note}")
    print(f"    runs in which the culprit is not among the candidates: {n_absent}")

    print("\n=== 6. THE BLIND PRIOR")
    pr = blind_prior_floor(cases_probe, probes)
    rl = pr.result
    print(f"    on the probe branch: precision {rl.attribution_precision}, "
          f"abstention {rl.abstention_rate}, conditional accuracy "
          f"{rl.conditional_accuracy}, evaluable {rl.n_evaluable}")
    print(f"    {pr.note}")
    pr2 = blind_prior_floor(cases_pre, probes)
    rl2 = pr2.result
    print(f"    on the pre-existing branch: precision {rl2.attribution_precision}, "
          f"abstention {rl2.abstention_rate}, conditional accuracy "
          f"{rl2.conditional_accuracy}, evaluable {rl2.n_evaluable}")

    print("\n=== 7. N-SIGMA, BEST UNIVARIATE, STILLNESS, PRESENCE, IO_WRITE")
    met = declared_metrics()
    print(f"    declared metrics: {len(met)} -> {', '.join(met)}")
    rr = load_run(ds, rid_real, columns=met)
    ref = load_reference(ds, rid_real, "P0", columns=met)
    Xte = rr["rows"][list(met)].to_numpy(float)
    Xref = ref["rows"][list(met)].to_numpy(float)
    wte = rr["rows"]["window_id"].to_numpy(int)
    print(f"    reference {ref['session']}: {Xref.shape[0]} rows, "
          f"test {Xte.shape[0]} rows over {len(rr['y'])} windows")

    ns_rows = _repo_n_sigma(Xte, Xref)
    for mode in ("max", "median", "count_above"):
        s_win, order = aggregate_per_window(ns_rows.score, wte, mode)
        v = float(vus_pr(s_win, rr["y"]))
        print(f"    n_sigma, aggregation {mode:16s} VUS-PR {v:.4f}")
    s_win, _ = aggregate_per_window(ns_rows.score, wte, "max")
    p_ns = ScoreFloor("n_sigma", s_win, float(vus_pr(s_win, rr["y"])),
                      len(s_win), note="aggregation maximum")
    ref_ns = ns_rows.reference
    print(f"    columns used by the reference {len(ref_ns.used_columns)} out of "
          f"{len(met)}, discarded {len(ref_ns.discarded_columns)}")

    p_uni = best_univariate_floor(Xte, Xref, rr["y"], column_names=met,
                                  windows=wte)
    print(f"    best univariate     VUS-PR {p_uni.value:.4f}  column "
          f"{p_uni.detail['winning_column']}  over "
          f"{p_uni.detail['n_tried_columns']} columns tried")
    print("      first five: "
          + ", ".join(f"{n} {v:.4f}" for n, v in p_uni.detail['first_five']))

    nodes = rr["rows"]["node_name"].astype(str).to_numpy()
    p_still_rows = stillness_floor(Xte, nodes)
    s_still, _ = aggregate_per_window(p_still_rows.score, wte, "max")
    p_still = ScoreFloor("steadiness", s_still,
                         float(vus_pr(s_still, rr["y"])), len(s_still),
                         note=p_still_rows.note,
                         detail=p_still_rows.detail)
    print(f"    stillness           VUS-PR {p_still.value:.4f}  over "
          f"{p_still_rows.detail['n_nodes']} nodes")

    seen_in_ref = set(ref["rows"]["node_name"].astype(str))
    new = np.asarray([0.0 if n in seen_in_ref else 1.0 for n in nodes])
    s_pres, _ = aggregate_per_window(new, wte, "max")
    p_pres = node_presence_floor(s_pres, y=rr["y"])
    print(f"    node presence       VUS-PR {p_pres.value:.4f}  windows with "
          f"a node never seen in the reference "
          f"{p_pres.detail['n_windows_with_presence']} out of {len(s_pres)}")

    j_io = list(met).index("io_write_kbs")
    s_io_rows = (np.nan_to_num(Xte[:, j_io], nan=0.0) != 0.0).astype(float)
    s_io, _ = aggregate_per_window(s_io_rows, wte, "max")
    p_io = io_write_rule_floor(s_io.reshape(-1, 1), 0, y=rr["y"])
    print(f"    io_write rule       VUS-PR {p_io.value:.4f}  windows lit "
          f"{p_io.detail['n_firing_windows']} out of {len(s_io)}")

    print("\n=== 8. THE BLIND PRIOR AND CONSTANT NODE ROW ON THIS RUN")
    run_cases = oracle_restricted_cases(load_run(ds, rid_real))
    p_node = constant_node_floor(run_cases)
    p_prior = blind_prior_floor(run_cases, probes)
    print(f"    constant node  precision "
          f"{p_node.result.attribution_precision}")
    print(f"    blind prior    precision "
          f"{p_prior.result.attribution_precision}, abstention "
          f"{p_prior.result.abstention_rate}")

    print("\n=== 9. THE COMPLETE TABLE, NINE ROWS PLUS THREE")
    rows = {"null": p_null, "clock": p_clock, "random": f400,
            "positional_oracle": o_fold, "blind_decider": blind,
            "n_sigma": p_ns, "constant_node": p_node,
            "blind_prior": p_prior, "best_univariate": p_uni,
            "steadiness": p_still, "node_presence": p_pres,
            "rule_io_write": p_io}
    check_completeness(rows, where_they_bite=ROWS_WHERE_THEY_BITE)
    print("    completeness: passed")
    for row in rows_summary(rows):
        v = row.get("value", row.get("median", row.get(
            "attribution_precision", row.get("operating_caught"))))
        text = f"{v:.4f}" if isinstance(v, float) else str(v)
        print(f"    {row['floor']:20s} {row['family']:12s} {text}")

    print("\n=== 10. THE TABLE FAILS IF A ROW IS MISSING")
    incomplete = {"null": p_null, "clock": p_clock, "random": f400,
                  "positional_oracle": o_fold, "blind_decider": blind}
    try:
        check_completeness(incomplete)
        print("    TEST ERROR: it did not refuse an incomplete table")
        return 1
    except ValueError as e:
        print(f"    refused, as it should be: {e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
