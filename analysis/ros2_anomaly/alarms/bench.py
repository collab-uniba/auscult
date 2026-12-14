"""The bench of the alarm methods: entries, bench files, the protocol of a method, its application one window at a
time, the judgement over the five folds and on the sham runs.

A bench file holds the scores of one configuration of a detector under one reference, for the development runs, in the
form the judge needs: one recording per (score file, run) with the judged rows, the window score and its version rebased
after a regime change, the scores of the nodes alive in the run, the rank of the culprit at each row and the truth of the
run (fault interval, clean and fault masks, the answer of the shared attributor of the saturations); and the views: for
every repetition and fold, the recordings judged in that fold and the training recordings of the other folds.

A method (``Method``) learns from the clean windows of the training recordings of a fold only (``fit``) and is then
applied to every judged recording one window at a time (``new_recording``, ``window``). It never sees the fault
intervals, the length of the prologue, the index of the window in the recording, the run name, the judged fold or the
future windows; when it uses node scores it receives the names of the nodes, which a monitor always knows. The judgement
counts as the meter of the launch does (``evaluation/episodes.py``).
"""
from __future__ import annotations

import copy
import json
import os
import pickle
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd

from ros2_anomaly.evaluation.episodes import (SATURATION_TYPES, JudgedRecording, judge_recording, per_machine,
                                              recording_rows, right_node_from_rank, summary)
from ros2_anomaly.evaluation.operating_points import EPISODE_ROWS, NOMINAL_RATES, POINT_LABELS, WINDOW_SECONDS, calibrate
from ros2_anomaly.evaluation.persistence import OnlineRule

MACHINES = ("tiago", "tiago_pro", "simulation")
FOLDS = 5
RULES = ("S", "K23", "K36", "CU")
REBASE_GUARD_WINDOWS = 6        # after a regime change at window c the score is rebased from window c + 36 on,
REBASE_WINDOWS = 30             # by the median of the windows c + 6 .. c + 35
MOVING_REFERENCES = {"moving24": 24, "moving48": 48}
NO_ATTRIBUTION = "not_attributed"


# ====================================================================== entries
@dataclass(frozen=True)
class Entry:
    """A set of scores of a detector judged for a fault class with a persistence rule under a reference."""
    name: str                    # "<model>@moving24.K36", "01@moving24", "random_step", ...
    fault_class: str             # step, broken_correlation, slow_drift
    configuration: str           # the configuration of the launch that wrote the scores
    rule: str                    # S, K23, K36, CU
    reference: str = "P0"        # P0 (the reference of the launch), moving24, moving48
    number: int = 0              # place in the shortlist (0: outside it, or a check)
    node: str = "launch"         # how the node is judged: launch, or blind_prior (checks only)
    check: bool = False
    note: str = ""

    @property
    def key(self) -> str:
        """The name of the bench file of the entry."""
        return re.sub(r"[^A-Za-z0-9_]+", "_", self.configuration) + "__" + self.reference


def model_entries(models: Sequence[dict], references: Sequence[str], data_folder: Path,
                  fault_class: str = "step") -> dict:
    """Five entries per model and reference with a bench file: the rule of the launch row (<model>@<reference>) and
    the four rules (<model>@<reference>.<rule>). models: dicts with name, configuration, rule and, optionally, note.
    Returns a registry {"entries": {name: Entry}, "sets": {...}, "state": [...]}."""
    data_folder = Path(data_folder)
    entries, sets, state = {}, {}, []
    for ref in references:
        for m in models:
            key = Entry(name="", fault_class=fault_class, configuration=m["configuration"], rule="S", reference=ref).key
            has = (data_folder / "scores" / f"{key}.pkl").exists()
            state.append(dict(name=m["name"], reference=ref, scores=has, shams=(data_folder / "shams" / f"{key}.pkl").exists()))
            if not has:
                continue
            note = m.get("note", "")
            name = f"{m['name']}@{ref}"
            entries[name] = Entry(name=name, fault_class=fault_class, configuration=m["configuration"], rule=m["rule"],
                                  reference=ref, note=note)
            sets.setdefault(ref, []).append(name)
            for rule in RULES:
                name = f"{m['name']}@{ref}.{rule}"
                entries[name] = Entry(name=name, fault_class=fault_class, configuration=m["configuration"], rule=rule,
                                      reference=ref, note=note)
                sets.setdefault(f"{ref}_rules", []).append(name)
    return dict(entries=entries, sets=sets, state=state)


def shortlist_entries(items: Sequence[tuple], moving: Sequence[int] = (1, 2, 3, 6, 9, 10),
                      references: Sequence[str] = ("moving24", "moving48")) -> dict:
    """The numbered entries of a shortlist: items are (number, fault class, configuration, rule). Every item is an
    entry «NN» under the reference of the launch and, when its number is in `moving`, «NN@<reference>» under the moving
    references."""
    entries, sets = {}, {"shortlist": []}
    for n, cls, conf, rule in items:
        name = f"{int(n):02d}"
        entries[name] = Entry(name=name, fault_class=cls, configuration=conf, rule=rule, number=int(n))
        sets["shortlist"].append(name)
        if int(n) in set(moving):
            for ref in references:
                name = f"{int(n):02d}@{ref}"
                entries[name] = Entry(name=name, fault_class=cls, configuration=conf, rule=rule, reference=ref, number=int(n))
                sets.setdefault(ref, []).append(name)
    return dict(entries=entries, sets=sets)


def check_entries(checks: Sequence[dict]) -> dict:
    """The check entries (random scores, positional rule, clocks), from the dicts of checks.json."""
    entries = {c["name"]: Entry(**c) for c in checks}
    return dict(entries=entries, sets={"checks": list(entries)})


def merge_registries(*registries: dict) -> dict:
    entries, sets = {}, {}
    for r in registries:
        entries.update(r.get("entries", {}))
        for k, v in r.get("sets", {}).items():
            sets.setdefault(k, []).extend(v)
    return dict(entries=entries, sets=sets)


def resolve(names: str, registry: dict) -> list[Entry]:
    """Entries and sets separated by commas."""
    out = []
    for x in str(names).split(","):
        x = x.strip()
        if x in registry["sets"]:
            out += [registry["entries"][n] for n in registry["sets"][x]]
        elif x in registry["entries"]:
            out.append(registry["entries"][x])
        else:
            raise KeyError(f"unknown entry or set {x!r}")
    return out


# ====================================================================== the truth of a run and the bench files
@dataclass(frozen=True)
class RunTruth:
    """What the judge needs to know about a development run, never shown to a method."""
    run: str
    machine: str
    fold: int
    fault_class: str | None
    run_type: str
    long_clean: bool
    n_pre_windows: int
    start_s: float
    end_s: float
    near_death_s: float
    arm: str | None = None                         # probe, stack_node, saturation, shadow, sham; None for long clean runs
    culprit_process: tuple = ()                    # node names of the culprit process
    saturation_right: dict | None = None           # window -> the shared attributor of the saturations names the culprit


def ranks(M, culprit) -> np.ndarray:
    """The rank of the culprit at each row: 1 plus the alive nodes outside the culprit with a score at least that of the
    best alive culprit node; NaN where no culprit node is alive (float32)."""
    alive = np.isfinite(M)
    if not culprit.any():
        return np.full(len(M), np.nan, np.float32)
    col = np.where(alive[:, culprit], M[:, culprit], -np.inf)
    best = col.max(axis=1)
    ok = np.isfinite(best)
    others = alive[:, ~culprit] & (M[:, ~culprit] >= best[:, None])
    r = 1.0 + others.sum(axis=1)
    return np.where(ok, r, np.nan).astype(np.float32)


def rebase(window, score, M, change):
    """The rebasing after a regime change at window `change`: from window change + 36 on, the median of the windows
    change + 6 .. change + 35 is subtracted from the score and, node by node, from the node scores (a node without a
    finite median there is left as it is). Returns (score, node scores or None, rebased)."""
    s, Mg, rebased = score.copy(), None, False
    if change is None:
        return s, Mg, rebased
    ref = (window >= change + REBASE_GUARD_WINDOWS) & (window < change + REBASE_GUARD_WINDOWS + REBASE_WINDOWS)
    after = window >= change + REBASE_GUARD_WINDOWS + REBASE_WINDOWS
    if ref.any() and after.any():
        med = np.nanmedian(score[ref])
        if np.isfinite(med):
            s[after] = s[after] - med
            rebased = True
        if M is not None:
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                medn = np.nanmedian(M[ref], axis=0)
            Mg = M.copy()
            Mg[after] = Mg[after] - np.where(np.isfinite(medn), medn, 0.0)
            rebased = True
    return s, Mg, rebased


def moving_first_row(reference_rows: int) -> Callable:
    """The first judged row under a moving reference: the reference rows are never judged."""
    return lambda info, role, n_pre: int(reference_rows)


def recordings_from_scores(scores: Sequence, info: dict, truth: dict, changes: dict, wanted: dict,
                           first_row: Callable, boots: dict) -> tuple[dict, int, dict]:
    """The recordings of the wanted runs of one score file.

    scores: the (run, role) groups of the file without the base rows, each with run, role, window_id, score and, when
    the detector ranks nodes, node_names and node_score (as moving_reference.read_scores writes them); info: the info of
    the file; truth: {run: RunTruth} of the development runs; changes: {run: window of the regime change}; wanted:
    {run: roles in order of preference}; first_row(info, role, n_pre_windows): the first judged row of the run; boots:
    {run: boot identifier}. Returns ({run: recording}, runs of the file outside the truth, meta)."""
    stride = int(info.get("stride", 1))
    rebasable = str(info.get("arm")) != "slow_drift"
    with_nodes = any(getattr(x, "node_score", None) is not None for x in scores)
    attribution = NO_ATTRIBUTION if not with_nodes else str(info.get("attribution", "node"))
    by_run = {}
    for x in scores:
        by_run.setdefault(x.run, {})[x.role] = x
    out, outside = {}, 0
    for run in sorted(by_run):
        tr = truth.get(run)
        if tr is None:
            outside += 1
            continue
        if run not in wanted:
            continue
        roles = [r for r in wanted[run] if r in by_run[run]]
        if not roles:
            continue
        role = roles[0]
        x = by_run[run][role]
        order = np.argsort(np.asarray(x.window_id), kind="stable")
        w_all = np.asarray(x.window_id).astype(int)[order]
        s_all = np.asarray(x.score, float)[order].copy()
        M_all = np.asarray(x.node_score)[order].astype(float) if with_nodes and x.node_score is not None else None
        c = changes.get(run)
        s_rebased, M_rebased, rebased = rebase(w_all, s_all, M_all, c) if rebasable else (s_all.copy(), None, False)
        keep = w_all >= first_row(info, role, int(tr.n_pre_windows))
        w = w_all[keep]
        if not len(w):
            continue
        t0, t1 = (w - stride + 1) * WINDOW_SECONDS, (w + 1) * WINDOW_SECONDS
        n = len(w)
        if tr.long_clean:
            clean, fault = np.ones(n, bool), np.zeros(n, bool)
            a = b = tq = np.nan
        else:
            a, b = float(tr.start_s), float(tr.end_s)
            cover = np.clip(np.minimum(t1, b) - np.maximum(t0, a), 0, None) / (t1 - t0)
            clean, fault = (cover == 0) & (t1 <= a), cover >= 0.5
            tq = float(tr.near_death_s)
        r = dict(run=run, role=role, machine=tr.machine, fold=int(tr.fold), boot=boots[run], fault_class=tr.fault_class,
                 run_type=tr.run_type, long_clean=bool(tr.long_clean), start_s=a, end_s=b, near_death_s=tq, stride=stride,
                 window=w.astype(np.int32), t0=t0, t1=t1, score_raw=s_all[keep], score_rebased=s_rebased[keep],
                 rebased=rebased, clean=clean, fault=fault, attribution=attribution, nodes=None, node_scores=None,
                 node_scores_rebased=None, culprit_columns=None, rank_raw=None, rank_rebased=None, saturation_right=None,
                 arm=None, change_window=c)
        if not tr.long_clean:
            r["arm"] = tr.arm
            if tr.saturation_right is not None:
                r["saturation_right"] = np.array([bool(tr.saturation_right.get(int(v), False)) for v in w], bool)
        if M_all is not None and M_all.shape[1] > 0:
            Mr = M_all[keep]
            alive = np.isfinite(Mr).any(axis=0)
            names = [x.node_names[j] for j in np.flatnonzero(alive)]
            Mr = Mr[:, alive]
            inside = (np.array([v in set(tr.culprit_process) for v in names], bool)
                      if (not tr.long_clean and tr.arm != "shadow") else np.zeros(len(names), bool))
            r.update(nodes=names, node_scores=Mr.astype(np.float32), culprit_columns=inside, rank_raw=ranks(Mr, inside))
            if M_rebased is not None:
                Mg = M_rebased[keep][:, alive]
                r.update(node_scores_rebased=Mg.astype(np.float32), rank_rebased=ranks(Mg, inside))
            else:
                r["rank_rebased"] = r["rank_raw"]
        out[run] = r
    meta = dict(attribution=attribution, arm=str(info.get("arm")), supervised=bool(info.get("supervised")),
                adapted_on_run=bool(info.get("adapted_on_run")), stride=stride, model=info.get("model"))
    return out, outside, meta


def build_bench_file(configuration: str, reference: str, score_file_of: Callable, read_file: Callable, truth: dict,
                     changes: dict, boots: dict, admitted: set | None = None, first_row: Callable | None = None) -> dict:
    """The bench file of an unsupervised configuration under a moving reference: one score file per machine
    (score_file_of(machine)), read by read_file(path) -> (groups, info); in the view of fold k the judged recordings are
    the runs of fold k and the training recordings those of the other folds, from the same file, one repetition.
    first_row(info, role, n_pre_windows): the first judged row (by default the end of the moving reference; under the
    first reference protocol the first row out of sample of the launch meter, test_road.p0_first_row)."""
    first_row = first_row or moving_first_row(MOVING_REFERENCES[reference])
    runs_mf = {}
    for run, tr in truth.items():
        if admitted is not None and run not in admitted:
            continue
        runs_mf.setdefault((tr.machine, int(tr.fold)), []).append(run)
    recordings, views, files, cache = {}, {}, {}, set()
    meta, outside, loaded = None, 0, {}

    def take(f, runs, roles):
        nonlocal meta, outside
        fid = files.setdefault(f, len(files))
        missing = [r for r in runs if (fid, r) not in recordings and (fid, r) not in cache]
        if missing:
            if f not in loaded:
                loaded.clear()
                loaded[f] = read_file(f)
            groups, info = loaded[f]
            got, out_, me = recordings_from_scores(groups, info, truth, changes, {r: roles for r in missing}, first_row, boots)
            outside += out_
            meta = meta or me
            if me["attribution"] != meta["attribution"]:
                raise ValueError(f"{configuration}: attribution differs between score files")
            for r in missing:
                if r in got:
                    recordings[(fid, r)] = got[r]
                else:
                    cache.add((fid, r))
        return [(fid, r) for r in runs if (fid, r) in recordings]

    machines = [m for m in MACHINES if score_file_of(m) is not None]
    for k in range(FOLDS):
        judged, training = [], []
        for m in machines:
            f = score_file_of(m)
            judged += take(f, runs_mf.get((m, k), []), ("judged",))
            for t in range(FOLDS):
                if t != k:
                    training += take(f, runs_mf.get((m, t), []), ("judged", "pool"))
        views[(0, k)] = dict(judged=judged, training=training)
    return dict(configuration=configuration, reference=reference, repetitions=[0], machines=machines, meta=meta,
                supervised=False, score_files={v: Path(k).name for k, v in files.items()}, recordings=recordings,
                views=views, regime_changes=dict(changes), closed_runs_in_files=outside,
                admitted_runs=len(admitted) if admitted is not None else len(truth))


RANDOM_CHECK_ROOT = 20261126
RANDOM_CHECK_SEEDS = (0, 1, 2, 3)
RANDOM_CHECK_FORMS = ("as_the_bench", "as_the_detectors")


def _check_recording(t: dict, s, M) -> dict:
    """A recording of a check from the rows of a recording t of a detector: the same truth and rows, other scores."""
    keep = ("run", "role", "machine", "fold", "boot", "fault_class", "run_type", "long_clean", "start_s", "end_s", "near_death_s",
            "stride", "window", "t0", "t1", "clean", "fault", "saturation_right", "arm", "change_window")
    r = {k: t[k] for k in keep}
    r.update(score_raw=s, score_rebased=s, rebased=False, attribution=NO_ATTRIBUTION, nodes=None, node_scores=None,
             node_scores_rebased=None, culprit_columns=None, rank_raw=None, rank_rebased=None)
    if M is not None:
        rg = ranks(M, t["culprit_columns"])
        r.update(attribution="node", nodes=t["nodes"], node_scores=M.astype(np.float32), culprit_columns=t["culprit_columns"],
                 rank_raw=rg, rank_rebased=rg)
    return r


def random_check_recordings(base: dict, seeds: Sequence[int] = RANDOM_CHECK_SEEDS, root: int = RANDOM_CHECK_ROOT,
                            seed_of: Callable | None = None, form: str = "as_the_bench") -> dict:
    """The random check: {(seed, run): recording} for every recording of `base` ({run: recording} of the detector whose
    alive nodes the check uses), with standard normal window and node scores on the same alive nodes, row by row, from a
    generator seeded with [root, seed, 0, seed_of(run)]; with the form as_the_detectors the window score is the largest
    node score, as for the detectors. By default seed_of gives, for the runs of the work, the seed of the public table
    of run seeds (configs/schema/run_seeds.tsv, ros2_anomaly.data.name_order.run_seeds), so that the draws are those of
    the work, and for a run that the table does not have the CRC-32 of its name."""
    import zlib
    if seed_of is None:
        from ros2_anomaly.data import name_order
        table = name_order.run_seeds()
        seed_of = lambda run: table[run] if run in table else zlib.crc32(run.encode())  # noqa: E731
    out = {}
    for seed in seeds:
        for run, t in base.items():
            rng = np.random.default_rng([root, seed, 0, seed_of(run)])
            n = len(t["window"])
            nn = t["node_scores"].shape[1] if t["node_scores"] is not None else 0
            s = rng.standard_normal(n)
            M = rng.standard_normal((n, nn)) if nn else None
            if M is not None:
                M = np.where(np.isfinite(t["node_scores"]), M, np.nan)
            d = _check_recording(t, s, M)
            if form == "as_the_detectors" and d["node_scores"] is not None:
                A = np.where(np.isfinite(d["node_scores"]), d["node_scores"], -np.inf)
                sv = A.max(1)
                sv = np.where(np.isfinite(sv), sv, np.nan)
                d["score_rebased"] = sv
                d["score_raw"] = sv
            out[(seed, run)] = d
    return out


def regime_changes(table: pd.DataFrame, runs: Iterable[str], column: str = "change_window") -> dict:
    """{run: window of the regime change} for the given runs, from a table of regime changes (regime_change.py)."""
    runs = set(runs)
    out = {}
    for run, c in zip(table["run"].astype(str), table[column]):
        if run in runs and c == c and c is not None and str(c) not in ("", "nan", "NaN"):
            out[run] = int(float(c))
    return out


def write_bench_file(doc: dict, path: Path) -> None:
    """Writes a bench file atomically, never over an existing file."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "xb") as h:
        pickle.dump(doc, h, protocol=4)
    os.replace(tmp, path)


def read_bench_file(path: Path) -> dict:
    with open(path, "rb") as h:
        return pickle.load(h)


# ====================================================================== the protocol of a method
@dataclass
class Context:
    """What a method knows when it learns."""
    entry: str
    fault_class: str
    rule: str                    # the persistence rule of the entry
    reference: str
    nominal_rates: np.ndarray = field(default_factory=lambda: NOMINAL_RATES.copy())
    machines: tuple = MACHINES
    window_seconds: float = WINDOW_SECONDS
    episode_rows: int = EPISODE_ROWS
    detector_with_labels: bool = False
    detector_attributes: bool = True


class CleanRecording:
    """A training recording as fit() sees it: only the clean judgeable windows, in order. machine, boot (opaque label),
    fold (to leave a fold out inside fit), long_clean, scores (one per window), node_scores (rows x nodes or None),
    node_names, reference_scores and reference_node_scores (the windows of the reference, where they are, or None)."""
    __slots__ = ("machine", "boot", "fold", "long_clean", "scores", "node_scores", "node_names", "reference_scores",
                 "reference_node_scores")

    def __init__(self, **k):
        for a in self.__slots__:
            setattr(self, a, k.get(a))


class Method:
    """An alarm method. A subclass writes fit(training, context) and new_recording(info).

    fit: `training` is the list of the CleanRecording of the training boots of the fold (the three machines).
    new_recording(info): starts a judged recording; info has the machine and, when the method uses node scores and the
        recording has them, the node names in the order of the node scores. It returns an object whose method
        window(score, nodes), called once per window in time order, returns four booleans: the state of the alarm at
        that window for the nominal rates 1/6, 1/3, 1 and 6 false episodes per clean hour. With uses_reference the bench
        first calls reference(score, nodes) for every window of the reference of the recording, where there are scores.
    uses_nodes: window() receives a copy of the vector of node scores (otherwise None). alarm_kind: "level" (the alarm
    is a state: a run of D clean rows in alarm costs ceil(D/12) episodes and a catch is the start of a run) or
    "trigger" (every true is a trigger and costs one episode, as the cumulative sum); it is read after fit()."""
    name = "unnamed"
    uses_nodes = False
    uses_reference = False
    alarm_kind = "level"

    def __init__(self, **parameters):
        self.parameters = dict(parameters)

    def fit(self, training, context):
        raise NotImplementedError

    def new_recording(self, info):
        raise NotImplementedError


class FixedThresholds(Method):
    """The fixed thresholds of the launch written as a method: for every machine and nominal rate, the lowest threshold
    that gives at most that rate of false equivalent episodes on the clean windows of the training boots of the machine,
    with the persistence rule of the entry (or the one given as `rule`)."""
    name = "fixed_thresholds"

    def fit(self, training, context):
        self.rule = self.parameters.get("rule") or context.rule
        self.alarm_kind = "trigger" if self.rule == "CU" else "level"
        self.thresholds = {}
        for m in context.machines:
            clean = [p.scores for p in training if p.machine == m and len(p.scores)]
            self.thresholds[m] = calibrate(clean, self.rule, context.nominal_rates)

    def new_recording(self, info):
        th, k = self.thresholds.get(info["machine"], (np.full(len(NOMINAL_RATES), np.nan), 0.0))
        return _RuleOnly(OnlineRule(self.rule, th, k))


class _RuleOnly:
    def __init__(self, rule):
        self.rule = rule

    def window(self, s, nodes):
        return self.rule.window(s)


class TransformThenFixed(Method):
    """A score transformed online, then fixed thresholds calibrated per machine on the transformed clean training
    windows, with the persistence rule of the entry. A subclass writes prepare(training, context) (optional) and
    transformer(machine), an object with window(score, nodes) -> number (and reference(score, nodes) with
    uses_reference)."""

    def prepare(self, training, context):
        pass

    def transformer(self, machine):
        raise NotImplementedError

    def _series(self, p):
        t = self.transformer(p.machine)
        if self.uses_reference and p.reference_scores is not None:
            for j, x in enumerate(p.reference_scores.tolist()):
                t.reference(x, p.reference_node_scores[j] if p.reference_node_scores is not None else None)
        f = t.window
        if p.node_scores is not None:
            return np.array([f(x, p.node_scores[i]) for i, x in enumerate(p.scores.tolist())], float)
        return np.array([f(x, None) for x in p.scores.tolist()], float)

    def fit(self, training, context):
        self.rule = context.rule
        self.alarm_kind = "trigger" if self.rule == "CU" else "level"
        self.prepare(training, context)
        self.thresholds = {}
        for m in context.machines:
            seq = [self._series(p) for p in training if p.machine == m and len(p.scores)]
            self.thresholds[m] = calibrate(seq, self.rule, context.nominal_rates)

    def new_recording(self, info):
        th, k = self.thresholds.get(info["machine"], (np.full(len(NOMINAL_RATES), np.nan), 0.0))
        return _TransformThenRule(self.transformer(info["machine"]), OnlineRule(self.rule, th, k))


class _TransformThenRule:
    def __init__(self, t, rule):
        self.t, self.rule = t, rule
        if hasattr(t, "reference"):
            self.reference = t.reference

    def window(self, s, nodes):
        return self.rule.window(self.t.window(s, nodes))


# ====================================================================== the data of an entry
class BenchRecording:
    """A recording with its truth (internal to the bench: never passed to a method)."""
    __slots__ = ("key", "run", "machine", "fold", "boot", "fault_class", "run_type", "long_clean", "scores",
                 "node_scores", "node_names", "clean", "fault", "windows", "n", "judged", "reference_scores",
                 "reference_node_scores")

    def clean_view(self, uses_nodes, uses_reference):
        """The recording as fit() sees it: the clean rows only."""
        p = self.clean
        o = CleanRecording(machine=self.machine, boot=self.boot, fold=self.fold, long_clean=self.long_clean,
                           scores=self.scores[p].copy(),
                           node_scores=self.node_scores[p].copy() if (uses_nodes and self.node_scores is not None) else None,
                           node_names=list(self.node_names) if (uses_nodes and self.node_names is not None) else None)
        if uses_reference and self.reference_scores is not None:
            o.reference_scores = self.reference_scores.copy()
            o.reference_node_scores = (self.reference_node_scores.copy()
                                       if (uses_nodes and self.reference_node_scores is not None) else None)
        return o


def make_recording(key, d: dict, entry: Entry, attribution: str, boots: dict, blind_prior: dict | None = None
                   ) -> BenchRecording:
    """A recording of the bench file for the entry: the Slow Drift reads the raw score and node scores, the other
    classes the rebased ones. The node is right at a row when the rank of the culprit is within the culprit rank limit
    (evaluation.culprit_rank; the rebased rank,
    the raw one for the Slow Drift); for the Slow Drift, where the detector does not rank nodes or the fault is outside
    the graph, when the shared attributor of the saturations names the culprit; for a check with node blind_prior, when
    the blind rule answers yes for the run."""
    slow_drift = entry.fault_class == "slow_drift"
    r = BenchRecording()
    r.key, r.run, r.machine, r.fold, r.boot = key, d["run"], d["machine"], int(d["fold"]), boots[d["boot"]]
    r.fault_class, r.run_type, r.long_clean = d["fault_class"], d["run_type"], bool(d["long_clean"])
    r.scores = np.asarray(d["score_raw"] if slow_drift else d["score_rebased"], float)
    r.node_scores = d["node_scores"] if (slow_drift or d.get("node_scores_rebased") is None) else d["node_scores_rebased"]
    r.node_names = d.get("nodes")
    r.clean, r.fault, r.n = d["clean"], d["fault"], len(r.scores)
    r.windows = np.asarray(d["window"])
    right = np.zeros(r.n, bool)
    if entry.node == "blind_prior":
        right[:] = bool((blind_prior or {}).get(r.run, False))
    elif slow_drift:
        if attribution == NO_ATTRIBUTION or d.get("arm") == "shadow":
            if d.get("saturation_right") is not None:
                right = np.asarray(d["saturation_right"], bool)
        elif d.get("rank_raw") is not None:
            right = right_node_from_rank(d["rank_raw"])
    else:
        rg = d.get("rank_rebased")
        if rg is not None and attribution != NO_ATTRIBUTION:
            right = right_node_from_rank(rg)
    r.judged = JudgedRecording.build(slow_drift=slow_drift, judged_class=entry.fault_class, run=r.run, machine=r.machine,
                                     fold=r.fold, boot=r.boot, fault_class=r.fault_class, run_type=r.run_type,
                                     long_clean=r.long_clean, start_s=d["start_s"], end_s=d["end_s"],
                                     near_death_s=d["near_death_s"], t0=d["t0"], t1=d["t1"], clean=r.clean,
                                     right_node=right, fault=r.fault)
    r.reference_scores = d.get("reference_scores")
    r.reference_node_scores = d.get("reference_node_scores")
    return r


class BenchData:
    """The bench file of an entry, with the views (repetition, fold) -> training and judged recordings."""

    def __init__(self, entry: Entry, data_folder: Path, with_reference: bool = False, doc: dict | None = None):
        self.entry = entry
        self.data_folder = Path(data_folder)
        self.doc = doc if doc is not None else read_bench_file(self.data_folder / "scores" / f"{entry.key}.pkl")
        self.reference = None
        f = self.data_folder / "reference" / f"{entry.key}.pkl"
        if with_reference and f.exists():
            with open(f, "rb") as h:
                self.reference = pickle.load(h)
        self.attribution = self.doc["meta"]["attribution"]
        self.supervised = bool(self.doc["supervised"])
        self.repetitions = list(self.doc["repetitions"])
        used = sorted({d["boot"] for d in self.doc["recordings"].values()})
        every = json.loads((self.data_folder / "boots.json").read_text())
        self._boots = {b: every[b] for b in used}
        self._blind = None
        if entry.node == "blind_prior":
            self._blind = json.loads((self.data_folder / "blind_prior.json").read_text())
        self._recordings = {}

    def recording(self, key) -> BenchRecording:
        if key not in self._recordings:
            r = make_recording(key, self.doc["recordings"][key], self.entry, self.attribution, self._boots, self._blind)
            if self.reference is not None and key in self.reference:
                r.reference_scores, r.reference_node_scores = self.reference[key]
            self._recordings[key] = r
        return self._recordings[key]

    def view(self, repetition: int, fold: int):
        w = self.doc["views"][(repetition, fold)]
        return [self.recording(i) for i in w["training"]], [self.recording(i) for i in w["judged"]]

    def context(self) -> Context:
        e = self.entry
        return Context(entry=e.name, fault_class=e.fault_class, rule=e.rule, reference=e.reference,
                       detector_with_labels=self.supervised, detector_attributes=self.attribution != NO_ATTRIBUTION)


# ====================================================================== applying and judging
def apply(method: Method, rec: BenchRecording) -> np.ndarray:
    """The fitted method on one recording, one window at a time: the alarms (points, rows). Every recording gets a
    copy of the fitted method, so what the method changes in itself while it watches a recording does not reach the
    next one."""
    m = copy.deepcopy(method)
    uses_nodes = bool(m.uses_nodes) and rec.node_scores is not None
    names = list(rec.node_names) if (uses_nodes and rec.node_names is not None) else None
    st = m.new_recording({"machine": rec.machine, "node_names": names})
    if m.uses_reference and rec.reference_scores is not None:
        if not hasattr(st, "reference"):
            raise AttributeError("uses_reference: the object returned by new_recording must have reference(score, nodes)")
        rs = rec.reference_scores.tolist()
        for j in range(len(rs)):
            st.reference(rs[j], rec.reference_node_scores[j].copy()
                         if (uses_nodes and rec.reference_node_scores is not None) else None)
    A = np.zeros((rec.n, len(POINT_LABELS)), bool)
    s = rec.scores.tolist()
    win = st.window
    if uses_nodes:
        M = rec.node_scores
        for i in range(rec.n):
            A[i] = win(s[i], M[i].copy())
    else:
        for i in range(rec.n):
            A[i] = win(s[i], None)
    return np.ascontiguousarray(A.T)


def fit_and_judge(method_class, parameters: dict, training, judged, context: Context, slow_drift: bool):
    m = method_class(**parameters)
    m.fit([r.clean_view(m.uses_nodes, m.uses_reference) for r in training], context)
    if m.alarm_kind not in ("level", "trigger"):
        raise ValueError(f"alarm_kind {m.alarm_kind!r}")
    trigger = m.alarm_kind == "trigger"
    return [judge_recording(r.judged, apply(m, r), trigger, slow_drift) for r in judged], m


@dataclass
class JudgementResult:
    method: str
    entry: Entry
    per_recording: pd.DataFrame
    per_machine: pd.DataFrame
    summary: dict


def judge(method_class, entry: Entry, data_folder: Path, parameters: dict | None = None,
          repetitions: Sequence[int] | None = None) -> JudgementResult:
    """A method on an entry: for every repetition and fold, fit on the training recordings of the fold, judgement of the
    judged ones."""
    data = BenchData(entry, data_folder, with_reference=bool(getattr(method_class, "uses_reference", False)))
    ctx = data.context()
    slow_drift = entry.fault_class == "slow_drift"
    rows, name = [], None
    for rep in (data.repetitions if repetitions is None else repetitions):
        for k in range(FOLDS):
            training, judged = data.view(rep, k)
            counts, m = fit_and_judge(method_class, parameters or {}, training, judged, ctx, slow_drift)
            name = name or m.name
            rows += recording_rows(entry.name, entry.fault_class, entry.reference, rep, k, [r.judged for r in judged], counts)
    R = pd.DataFrame(rows)
    M = per_machine(R)
    return JudgementResult(method=name or "method", entry=entry, per_recording=R, per_machine=M, summary=summary(R, M))


def judge_shams(method_class, entry: Entry, data_folder: Path, parameters: dict | None = None) -> pd.DataFrame:
    """The alarms of the method inside the sham intervals of the sham runs of development (shams/<key>.pkl, where it
    is). Every sham is judged in the launch fold of its boot: the method learns on the training recordings of that fold
    (no sham is in any training) and then sees the sham one window at a time. One row per sham, repetition and point."""
    f = Path(data_folder) / "shams" / f"{entry.key}.pkl"
    if not f.exists():
        return pd.DataFrame()
    shams = read_bench_file(f)
    data = BenchData(entry, data_folder, with_reference=bool(getattr(method_class, "uses_reference", False)))
    ctx = data.context()
    step = Entry(name=entry.name, fault_class="step", configuration=entry.configuration, rule=entry.rule,
                 reference=entry.reference, node="launch")
    rows = []
    for rep in data.repetitions:
        for k in range(FOLDS):
            mine = [x for x in shams["shams"] if x["fold"] == k and x["repetition"] == rep]
            if not mine:
                continue
            training, _ = data.view(rep, k)
            m = method_class(**(parameters or {}))
            m.fit([r.clean_view(m.uses_nodes, m.uses_reference) for r in training], ctx)
            trigger = m.alarm_kind == "trigger"
            for x in mine:
                r = make_recording(("sham", x["run"]), x, step, data.attribution, {x["boot"]: x["boot"]})
                r.judged.event = True
                o = judge_recording(r.judged, apply(m, r), trigger, False)
                for j, p in enumerate(POINT_LABELS):
                    rows.append(dict(entry=entry.name, repetition=rep, fold=k, machine=r.machine, sham=x["label"], point=p,
                                     alarm_inside=bool(o["caught"][j]), culprit_right=bool(o["right_node"][j]),
                                     prologue_episodes=float(o["episodes"][j]),
                                     prologue_hours=float(r.clean.sum() * WINDOW_SECONDS / 3600.0)))
    return pd.DataFrame(rows)
