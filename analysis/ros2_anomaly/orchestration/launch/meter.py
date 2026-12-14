#!/usr/bin/env python3
"""The meter of the final launch: the single meter E12 with the fold in place of the boot.

E12 (ros2_anomaly/bench/s_E12_single_meter.py, evaluate_one) judges every boot with the threshold calibrated on the clean data of all the others. Here the unit is the fold of the assignment written by fold_assignment.py: for every machine and every fold k, the threshold (and the k of the CU) is calibrated on the clean data of the boots of the training folds OF THE SAME MACHINE, and the runs of fold k are judged. The same for the inner loop of the nested selection: inside the outer fold e and, for every inner fold j != e, threshold on the three remaining folds and judgement on j; nothing of fold e ever enters.

The same as event_metrics.py, imported and never copied: segments (clean, fault, tail), rules S, K23, K36, CU (and G for the e-process), calibrate, false_alarms_per_hour, judge (catch and delay), sham_catch, the correction for chance. event_metrics.py is not touched (md5 EVENT_METRICS_MD5 below, checked by check_event_metrics()).

In addition to E12:
- operating points 1/6, 1/3, 1, 6 false alarms per hour, with the names of mlflow_tracking.point_name (p1over6, p1over3, p1, p6), imported and never copied. With 3-4 hours of clean data per fold the point 1/6 means no false alarm admitted, 1/3 at most one;
- lead time of the Slow Drift: for the runs with `t_near_death` in the manifest (seconds from the first window of the __test, like start_seconds; build_launch_dataset.py), lead time = t_near_death minus the end of the row of the first episode that starts after the fault start and before the near death; A(x) = runs with lead time >= x minutes, A(10) the fixed measure;
- VUS-PR per run (ros2_anomaly/evaluation/vus_pr.py), secondary measure without threshold;
- attribution in the «five_folds» mode: FiveFoldCell extends attribution.Cell and receives the thresholds already calibrated here, so that attributed catch, floors and saturation attributor use exactly the threshold of the meter; attribution.py is not touched.

CHOICE 1 (fake fault): the duration of the fake fault is the median of the fault durations of the CALIBRATION runs (same machine, training folds), not of the whole file as in E12: so no label of the judged fold enters the judgement.
CHOICE 2 (machine): threshold always per machine, also for the files trained in pool.
CHOICE 3 (runs outside the perimeter): the runs of boots that are not in the assignment (sealed, test of the split, reserved, pilot, excluded) are discarded before anything else and counted; never calibrated, never judged. As a safety belt, a run of a sealed block (attribution.SEALED_BLOCKS, sealed.json) that were in the assignment stops everything.
CHOICE 4 (file per fold): `info["training_folds"]` (fold indices, boots, or "machine:fold") says on which folds the file was trained; without it, the model is fitted on the run and a single file is valid for all the folds. A run is judged only by a file that has seen neither its fold nor the outer fold; among several valid files the one trained on more folds wins. Unsupervised models: threshold from the same file as the judgement (for the networks on the references the clean data of P0 with hold-out stays out of sample); in the inner loop, if a file that also excludes j is missing, the row carries the error and does not judge. Supervised models (`info["supervised"]`): the calibration clean data of fold t come from the file that excludes t, the outer fold and the judged one (cross calibration); if in the inner loop only the one that excludes t and e exists, the row carries calibration_sees_judged=True; if no file excludes t, calibration_in_sample=True and the selection discards it.
CHOICE 5 (lead time, chance): the blind alarmist at the rate lambda of the calibration takes A(x) with probability 1 - exp(-lambda * max(0, t_near_death - 60 x - a) / 3600): an alarm between the fault start and x minutes before the near death.
CHOICE 6 (VUS-PR): per run, on the whole judged segment, label = fault rows of event_metrics.segments; non-finite scores brought to the finite minimum of the run; NaN if the run has no fault rows or no finite scores.
CHOICE 7 (P0 baseline rows): as in E12, the `_baseline` segments enter neither calibration nor judgement.
FB (stuck false alarms): every judgement row carries the share of judged clean rows in alarm, the same definition as event_metrics.alarm_share (rows in alarm and clean / clean rows, long clean runs included), and separately on the long clean runs alone; non-finite threshold = no row in alarm. Descriptive columns, no gate.
FE (stuck false alarms): the false alarms are counted in EQUIVALENT EPISODES. For S, K23 and K36 every maximal sequence of D consecutive rows in alarm and inside the mask (clean or tail) is worth ceil(D / EPISODE_ROWS) episodes (12 rows = 120 s): an alarm stuck on 642 clean rows is worth 54 episodes, not one, and the per-hour gate of selection.py stops it. CU and G (with the reset) count every firing, as before. It applies wherever the launch meter counts false alarms: calibration of theta (calibrate_launch, the same search as event_metrics.calibrate with this count), lambda of the calibration, ep, ep_long_cleans, ep_tail and false alarms per hour of the judgement. event_metrics.py does not change: launch_episodes, false_alarms_per_hour_launch and calibrate_launch live here. With sequences of at most 12 rows the count is the one of event_metrics.onsets (E12 row by row).

Review rules, which prevail over choices 3 and 4:
D1 a run enters only if its BLOCK (from the name block<number>) is among the development blocks of its boot in the assignment; the blocks of the five forbidden lists (written in the assignment) always stay out; every discard has its reason and is counted.
D2 a file without training_folds is an error, unless the configuration declares the model fitted on the run (`adapted_on_run` in the list, or the argument of source_from_data/source_from_file).
D3 a file trained per fold carries `sha256_assignment` in the info, equal to the fingerprint of the assignment.
D4 supervised models: without nested trainings (judgement: file that excludes the judged and the outer fold; calibration of fold t: file that excludes t, the outer and the judged fold) the judgement row carries the error and the configuration is not admitted in that loop; the flags of the unsupervised models are discarded by the selection.
D5 missing protocol: error in the tables written by main.
D6 every judgement row carries calibration_hours and calibration_admitted_false_alarms = floor(point * hours + 1e-9), so that how many false alarms every loop admits is declared (1/3 under 3 hours: zero).
D7 a saturation without t_near_death stays in the judgement (A(x) false, without_near_death=True) and is counted.
D8 runs with `release` in the manifest: margin excluded after the label until release + 60 s, then the tail (tail_false_alarms); without release the tail of event_metrics.py (from b + 60 s). launch_tail().

After the dress rehearsal, in main:
A1 anchors: the assignment carries `perimeter_sha256` equal to the sha256 of the perimeter in use (perimeter.sha256(), the same file that perimeter.read anchors to the registry), and the launch registry carries `assignment_sha256` equal to the sha256 of the assignment (of the bytes of the file or its content_sha256). A missing field is an error, except with PERIMETER_TEST_MODE=1 (tests), where the absence is written in the inputs. check_anchors().
A2 the inputs record `attribution_mode` (five_folds with --attribution, otherwise none): it is the source of the tag attribution_mode that mlflow_metrics.py --mode launch writes in the runs of the cells.
A4 --dataset with a bare name (tiago, ...) is resolved from the launch registry: the folder of the entry with that name (the bare names are those of the active root, perimeter.launch_root), which must lie under the active root if the registry declares it and must pass perimeter.registry_dataset; an unregistered name is an error, never a folder of the screening datasets (event_metrics.dataset_dir). A path stays as it is.
Review rules:
R1 the comparison of the anchors is ONE only, perimeter.check_assignment; check_anchors calls it and in test mode (PERIMETER_TEST_MODE=1) always declares the test in the warnings, and skips the comparison only if a field is missing.
R2 the model of the list must be info["model"] of every npz of the entry (a null is not relabelled), and every row carries model_identity = sha256 of the fields of the model in the info (IDENTITY_KEYS, without dataset, seed and repetition): files of the same entry with different identities are an error.
R3 a full path too (--dataset or the dataset of the info of an npz) must pass perimeter.registry_dataset: a superseded root or a folder outside the registry is an error.
R4 test mode: column trial in the two tables and key trial in the inputs; the inputs also carry the sha256 of the two tables (outputs), which selection.py compares; the MLflow pass carries the measured attribution mode.
R5 in the launch the code fingerprint must be the frozen one, before any work.
A3 with MLFLOW_LAUNCH=1 the pass is logged in MLflow (mlflow_tracking.log_meter_pass): inputs, sha256 of the two tables and the signatures of the judged cells.

Long clean runs:
PL a run with `long_clean` in the manifest (build_launch_dataset.py, point 4) has no fault interval: meter_manifest gives it infinite start and end for event_metrics.segments (which is not touched) and mark_long_clean sets the segment to fault false everywhere, clean true after the reference, tail false, a = b = NaN. It enters calibrate_fold (threshold, k, lambda, hours) and the count of the false alarms and of the hours of the judgement (ep, hours, and separately ep_long_cleans, long_cleans_hours, n_long_cleans); never catch, delay, chance, lead time, VUS, sham (shams and stretches), duration of the sham, per-run rows, n_run, runs of the calibrations for the attribution.

Usage:
  python -m ros2_anomaly.orchestration.launch.meter --assignment launch_fold_registry.json --list listing.json --out folder
  listing.json: [{"configuration": "...", "repetition": 0, "model": "...", "cost_s": 12.3,
                 "role": "candidate|null|floor|check", "leak": false, "file": ["a.npz", ...]}]
  with --attribution the columns of attribution.py are added (it reads the CSVs of the development runs).
"""
import argparse
import copy
import hashlib
import json
import re
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ros2_anomaly.evaluation import event_metrics
from ros2_anomaly.evaluation import attribution as ATT
from ros2_anomaly.orchestration.launch import fold_assignment as FA
from ros2_anomaly.orchestration.launch.meter_tables import NA_VALUES, read_table  # noqa: F401  (the readers of the tables)
from ros2_anomaly.orchestration.launch.perimeter import machine_key, scheme_key, score_file_key
from ros2_anomaly.tracking.mlflow_tracking import POINT_NAMES, point_name  # the same point names as MLflow

# The reference md5 of ros2_anomaly/evaluation/event_metrics.py: the meter stops when the base meter is not this one.
EVENT_METRICS_MD5 = "d8076cb3eecf153e0ab934ec62102d56"

OPERATING_POINTS = (1 / 6, 1 / 3, 1.0, 6.0)
POINT_LABELS = {v: n for v, n in POINT_NAMES}       # p1over6, p1over3, p1, p6, from mlflow_tracking
LEAD_TIMES_MIN = (5, 10, 15)
MAIN_LEAD_TIME = 10
NULLS = {"random", "null", "zero"}         # the null models, also those of the selection

# the functions of the base meter, the same objects (the identity check is in tests/launch/test_meter.py)
alarms, onsets, calibrate, false_alarms_per_hour, judge, sham_catch = (
    event_metrics.alarms, event_metrics.onsets, event_metrics.calibrate, event_metrics.false_alarms_per_hour,
    event_metrics.judge, event_metrics.sham_catch)


def point_label(p):
    return point_name(p)


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check_event_metrics():
    m = md5(Path(event_metrics.__file__))
    if m != EVENT_METRICS_MD5:
        raise SystemExit(f"event_metrics.py has md5 {m}, expected {EVENT_METRICS_MD5}: the base meter has changed, "
                         "stopping")
    return m


# ---------------------------------------------------------------- assignment
class Index(dict):
    """{boot: (machine, fold)}, plus the blocks of every development boot (`blocks`), the blocks of the five
    forbidden lists of the perimeter (`forbidden`) and the fingerprint of the assignment (`sha`)."""
    blocks: dict
    forbidden: dict
    sha: str


def build_index(assignment):
    """(Index, K), after checking the fingerprint of the assignment. The forbidden lists of the perimeter are
    mandatory (decision D1 of the review): an assignment without them is refused."""
    FA.verify(assignment)
    if "forbidden" not in assignment:
        raise SystemExit("assignment without the forbidden lists of the perimeter: redo it with fold_assignment.py")
    idx = Index()
    idx.blocks, idx.sha = {}, assignment["content_sha256"]
    idx.forbidden = {int(b): c for c, v in assignment["forbidden"].items() for b in v["blocks"]}
    for m, d in assignment["machines"].items():
        for a, f in d["fold"].items():
            if a in idx:
                raise SystemExit(f"boot {a} in two machines of the assignment")
            idx[a] = (m, int(f))
            idx.blocks[a] = {int(b) for b in d["blocks"][a]}
    return idx, int(assignment["k"])


_BELT = None


def _blocked(run):
    global _BELT
    if _BELT is None:
        _BELT = FA.safety_belt_sealed()
    return ATT.block(run) in _BELT


def meter_manifest(man):
    """PL: the manifest as event_metrics.segments reads it; a long clean run gets infinite start and end (no fault)."""
    if not man or not any((v or {}).get("long_clean") for v in man.values()):
        return man
    return {k: (dict(v, start_seconds=np.inf, end_seconds=np.inf) if (v or {}).get("long_clean") else v)
            for k, v in man.items()}


def mark_long_clean(segs, man):
    """PL: the non-`_baseline` segments of the long clean runs get fault false, clean true, tail false, a = b = NaN."""
    out = []
    for r in segs:
        if r["base"] or not ((man or {}).get(r["run"]) or {}).get("long_clean"):
            out.append(r)
            continue
        n = len(r["s"])
        out.append(dict(r, long_clean=True, a=np.nan, b=np.nan, fault_class=None, type="none",
                        fault=np.zeros(n, bool), clean=np.ones(n, bool), tail=np.zeros(n, bool)))
    return out


def launch_segments(d, info, man):
    return mark_long_clean(event_metrics.segments(d, info, meter_manifest(man)), man)


def label_segments(segs, run_boot, idx, man=None, safety_belt=True):
    """Keeps the non-`_baseline` segments of the runs whose BLOCK is among the development blocks of their boot in the
    assignment (decision D1: a forbidden block that shares the boot with a development one stays out, real case
    153 and 154) and adds boot, machine, fold and t_near_death. Returns (segments, {discarded run: reason}); the
    reasons go into the inputs file of the meter."""
    kept, dropped = [], {}
    for r in segs:
        if r["base"]:
            continue
        boot = run_boot.get(r["run"])
        b = ATT.block(r["run"])
        if b is None:
            dropped[r["run"]] = "run name without block<number>"
            continue
        if b in getattr(idx, "forbidden", {}):
            dropped[r["run"]] = f"block {b} among «{idx.forbidden[b]}» of the perimeter"
            continue
        if boot is None or boot not in idx:
            dropped[r["run"]] = f"boot {boot} outside the assignment"
            continue
        if b not in idx.blocks[boot]:
            dropped[r["run"]] = f"block {b} is not among the development blocks of the boot {boot}"
            continue
        if safety_belt and _blocked(r["run"]):
            raise SystemExit(f"{r['run']}: sealed block inside the fold assignment, stopping")
        m, f = idx[boot]
        mr = (man or {}).get(r["run"], {}) if man is not None else r
        tq, rel = mr.get("t_near_death"), mr.get("release")
        kept.append(launch_tail(dict(r, boot=boot, machine=m, fold=f,
                                     t_near_death=float(tq) if tq is not None else np.nan,
                                     release=float(rel) if rel is not None else np.nan)))
    return kept, dropped


def launch_tail(r):
    """D8: for the runs with `release` (saturation: load held about 60 s after the near death b, then released)
    the margin excluded after the label goes up to release + 60 s, and the tail starts there; without release
    the rule of event_metrics.py stays (tail from b + 60 s). In the margin no alarm is false nor a catch (the catch
    stays within b + 30 s, event_metrics.judge)."""
    rel = r.get("release", np.nan)
    if rel is None or not np.isfinite(rel) or r.get("b") is None:
        return r
    end = max(float(rel), float(r["b"])) + event_metrics.MARGIN_AFTER
    return dict(r, tail=(~r["fault"]) & (r["t0"] >= end), tail_start_s=end)


# ---------------------------------------------------------------- the sources (score files)
@dataclass
class Source:
    name: str
    segs: list
    trained: frozenset | None = None         # {(machine, fold)}; None only if fitted on the run
    supervised: bool = False
    info: dict = field(default_factory=dict)
    fitted_on_run: bool = False              # declared by the configuration (decision D2)

    def excludes(self, m, folds):
        return self.trained is None or all((m, f) not in self.trained for f in folds)

    def n_trained(self):
        return 0 if self.trained is None else len(self.trained)

    def segs_of(self, m, folds):
        return [r for r in self.segs if r["machine"] == m and r["fold"] in folds]

    def defect(self):
        """Why the file cannot be used, or None (decision D2). The reason can end up in the error column of the
        judgement table (choose_sources)."""
        if self.trained is None and not self.fitted_on_run:
            return (f"{self.name}: no training_folds and the model is not declared adapted on the run "
                    "by the configuration")
        if self.trained is None and self.supervised:
            return f"{self.name}: supervised and declared adapted on the run, a contradiction"
        if self.trained is not None and self.fitted_on_run:
            return f"{self.name}: declared adapted on the run but with training_folds"
        return None


def trained_from_info(info, idx, machines):
    """Explicit fields: an integer is a fold index (of every machine), a string is the name of an assigned boot
    (even if it is made of digits only) or "machine:fold"."""
    fa = info.get("training_folds")
    if fa is None:
        return None
    out = set()
    for x in fa:
        s = str(x)
        if isinstance(x, int) and not isinstance(x, bool):
            out |= {(m, x) for m in machines}
        elif s in idx:
            out.add(idx[s])
        elif ":" in s and s.rsplit(":", 1)[1].isdigit() and s.rsplit(":", 1)[0] in machines:
            m, f = s.rsplit(":", 1)
            out.add((m, int(f)))
        else:
            raise SystemExit(f"training_folds: entry {s!r} is not a fold (integer), an assigned boot or "
                             "machine:fold (a boot outside the perimeter in the training?)")
    return frozenset(out)


def source_from_data(name, d, info, man, run_boot, idx, safety_belt=True, fitted_on_run=False):
    """A Source from the rows and the info of a file. A file trained per fold must carry in the info
    `sha256_assignment` equal to the fingerprint of the assignment (decision D3).
    Fitted on the run is declared ONLY by the list of the
    configurations (argument fitted_on_run). Before reading the rows: error if the info does not carry
    training_folds and the list does not declare it, if training_folds is empty (it would be an undeclared
    model fitted on the run), or if the info says adapted_on_run differently from the list."""
    fa = info.get("training_folds")
    if fa is None and not fitted_on_run:
        raise SystemExit(f"{name}: no training_folds and model not declared fitted on the run by the "
                         "configuration (decision D2: the absence of the fold fields is not a declaration)")
    if fa is not None and len(list(fa)) == 0:
        raise SystemExit(f"{name}: empty training_folds, an undeclared model fitted on the run (decision D2)")
    if "adapted_on_run" in info and bool(info["adapted_on_run"]) != bool(fitted_on_run):
        raise SystemExit(f"{name}: the info says adapted_on_run={info['adapted_on_run']!r}, the list "
                         f"{bool(fitted_on_run)!r}: the list decides, and they do not agree (decision D2)")
    segs = launch_segments(d, dict(info, file=name), man)
    segs, dropped = label_segments(segs, run_boot, idx, man, safety_belt)
    machines = sorted({m for m, _ in idx.values()}, key=machine_key)
    trained = trained_from_info(info, idx, machines)
    if trained is not None and info.get("sha256_assignment") != getattr(idx, "sha", None):
        raise SystemExit(f"{name}: file trained per fold with sha256_assignment "
                         f"{info.get('sha256_assignment')!r}, the assignment is {getattr(idx, 'sha', None)!r}")
    src = Source(name, segs, trained, bool(info.get("supervised")), info, bool(fitted_on_run))
    if src.defect():
        raise SystemExit(src.defect())
    return src, dropped


def source_from_file(f, idx, dataset=None, fitted_on_run=False, check=None):
    """`check` (main: check_dataset) applies to the dataset of the info when --dataset is not given (R3)."""
    d, info = event_metrics.read(Path(f))
    ds = dataset or info["dataset"]
    if check is not None and not dataset:
        check(ds)
    man = event_metrics.manifest(ds)
    return source_from_data(str(f), d, info, man, ATT.boots(ds), idx, fitted_on_run=fitted_on_run)


# ---------------------------------------------------------------- schemes of the judgement
def schemes(k, inner=True):
    """(scheme, outer fold, inner fold or -1, judged fold, calibration folds)."""
    out = [("outer", e, -1, e, tuple(f for f in range(k) if f != e)) for e in range(k)]
    if inner:
        out += [("inner", e, j, j, tuple(f for f in range(k) if f not in (e, j)))
                for e in range(k) for j in range(k) if j != e]
    return out


def _best(cand):
    return max(cand, key=lambda f: (f.n_trained(), f.name)) if cand else None


def choose_sources(sources, m, scheme):
    """(judged, calibration, file of the judgement, flags) or (None, error). Rule of CHOICE 4 after the review
    (decisions D2 and D4):
    - a file without training_folds that is not declared fitted on the run is an error;
    - unsupervised models: the file of the judgement excludes the judged fold and the outer fold; if it is missing
      it is an error written in the row (never the fallback on a file that has seen the judged fold);
    - supervised models: full crossing on the EXACT training_folds (_choose_supervised); if a file is missing
      it is an error written in the judgement row (not admitted in that loop, reported).
    The errors go into the error column of the judgement table."""
    _, e, _, G, T = scheme
    flags = dict(judged_in_training=False, calibration_in_sample=False, calibration_sees_judged=False)
    for f in sources:
        if f.defect():
            return None, f.defect()
    sup = any(f.supervised for f in sources)
    if sup:
        return _choose_supervised(sources, m, scheme)
    fg = _best([f for f in sources if f.excludes(m, {G, e})])
    if fg is None:
        # No fallback on the file that has seen the judged fold, not even flagged. A set of folds is missing
        # (a failure, or the cut of a test): error written in the row, which judges nothing
        return None, f"a file that excludes the judged fold {G} and the outer one {e} is missing"
    return (fg.segs_of(m, {G}), fg.segs_of(m, set(T)), fg, flags), None


def _exact(sources, m, all_folds, left_out):
    """The supervised file whose training_folds, on machine m, is EXACTLY all_folds minus left_out (full
    crossing, no other naming convention). Several files with the same set are the same training: the highest
    name wins, deterministically."""
    wanted = frozenset(all_folds) - frozenset(left_out)
    cand = [f for f in sources if f.trained is not None
            and frozenset(x for mm, x in f.trained if mm == m) == wanted]
    return max(cand, key=lambda f: f.name) if cand else None


def _choose_supervised(sources, m, scheme):
    """Full crossing: judgement from the file trained on all the folds minus {e, G}; calibration clean data of
    fold t from the file trained on all minus {t, e, G}. Outer only: 5 + 20; inner loop: 20 + 60. A missing
    file: error written in that judgement row, never flags nor calibration in sample."""
    _, e, _, G, T = scheme
    flags = dict(judged_in_training=False, calibration_in_sample=False, calibration_sees_judged=False)
    all_folds = set(T) | {e, G}
    fg = _exact(sources, m, all_folds, {e, G})
    if fg is None:
        return None, (f"nested training missing: no supervised file trained exactly on "
                      f"{sorted(all_folds - {e, G})} of {m}")
    cal = []
    for t in T:
        ft = _exact(sources, m, all_folds, {t, e, G})
        if ft is None:
            return None, (f"nested training for the calibration missing: no supervised file "
                          f"trained exactly on {sorted(all_folds - {t, e, G})} of {m}")
        cal += ft.segs_of(m, {t})
    return (fg.segs_of(m, {G}), cal, fg, flags), None


def supervised_trainings(k=5):
    """For a supervised model (per seed and repetition) the roles of the full crossing and the sets of training
    folds to produce. Roles: 5 outer (all minus e), 20 inner (all minus e, j; they also serve the calibration of
    the outer fold), 60 of inner calibration (all minus e, j, t): 85. Distinct sets: a role (e, j) and (j, e) ask
    for the same set, hence 5 + C(5,2) + C(5,3) = 25 trainings."""
    all_folds = set(range(k))
    roles = [dict(role="outer", e=e, j=None, t=None, training_folds=sorted(all_folds - {e})) for e in range(k)]
    roles += [dict(role="inner", e=e, j=j, t=None, training_folds=sorted(all_folds - {e, j}))
              for e in range(k) for j in range(k) if j != e]
    roles += [dict(role="internal_calibration", e=e, j=j, t=t, training_folds=sorted(all_folds - {e, j, t}))
              for e in range(k) for j in range(k) if j != e for t in range(k) if t not in (e, j)]
    unique = sorted({tuple(r["training_folds"]) for r in roles}, key=lambda x: (-len(x), x))
    return roles, [list(x) for x in unique]


def print_trainings(argv):
    """python -m ros2_anomaly.orchestration.launch.meter supervised_trainings --assignment fold.json"""
    ap = argparse.ArgumentParser(prog="python -m ros2_anomaly.orchestration.launch.meter supervised_trainings",
                                 description="The trainings of the full crossing of a supervised model.")
    ap.add_argument("--assignment", dest="assignment", required=True,
                    help="the fold assignment (launch_fold_registry.json)")
    a = ap.parse_args(argv)
    assignment = json.loads(Path(a.assignment).read_text())
    idx, k = build_index(assignment)
    roles, unique = supervised_trainings(k)
    print(json.dumps(dict(sha256_assignment=idx.sha, k=k, n_roles=len(roles), n_trainings=len(unique),
                          note=("every file carries in the info training_folds = the set (integers, the same for "
                                "all the machines), sha256_assignment and supervisionato=true"),
                          trainings=unique, roles=roles), indent=1))
    return 0


# ---------------------------------------------------------------- false alarms in equivalent episodes (FE)
EPISODE_ROWS = 12          # 12 rows of 10 s = 120 s per equivalent episode


def launch_episodes(r, rule, theta, k, which="clean", al=None):
    """FE: equivalent episodes in the mask `which` of segment r. CU and G: every firing (event_metrics.onsets);
    S and K: sum of ceil(D / EPISODE_ROWS) over the maximal sequences of rows in alarm inside the mask."""
    if al is None:
        al = event_metrics.alarms(r, rule, theta, k)
    m = np.asarray(r[which], bool)
    if rule in ("CU", "G"):
        return float(m[event_metrics.onsets(al, rule)].sum())
    x = np.diff(np.r_[0, (np.asarray(al, bool) & m).astype(np.int8), 0])
    d = np.flatnonzero(x == -1) - np.flatnonzero(x == 1)
    return float(np.ceil(d / EPISODE_ROWS).sum())


def false_alarms_per_hour_launch(segs, rule, theta, k, which="clean"):
    """event_metrics.false_alarms_per_hour with the equivalent episodes (FE)."""
    ep = hours = 0.0
    for r in segs:
        ep += launch_episodes(r, rule, theta, k, which)
        hours += r[which].sum() * r["row_duration_s"] / 3600.0
    return ep / hours if hours > 0 else np.nan


def calibrate_launch(segs, rule, k, point_value):
    """event_metrics.calibrate (same candidates, same search) with false_alarms_per_hour_launch in place of
    event_metrics.false_alarms_per_hour (FE)."""
    if rule == "G":
        for i in range(segs[0]["G"].shape[1]):
            if false_alarms_per_hour_launch(segs, rule, i, k) <= point_value:
                return float(i)
        return np.inf
    if rule == "CU":
        cand = np.unique(np.r_[0.0, np.geomspace(1e-3, 1e5, 600)])
    else:
        v = np.concatenate([r["s"][r["clean"]] for r in segs])
        cand = np.unique(v[np.isfinite(v)])
    if cand.size == 0:
        return np.nan
    lo, hi = 0, len(cand) - 1
    if false_alarms_per_hour_launch(segs, rule, cand[hi], k) > point_value:
        return np.inf
    while lo < hi:
        mid = (lo + hi) // 2
        if false_alarms_per_hour_launch(segs, rule, cand[mid], k) <= point_value:
            hi = mid
        else:
            lo = mid + 1
    return float(cand[lo])


# ---------------------------------------------------------------- calibration and judgement
def k_cu(segs):
    """The parameter of the CU as in E12: 0.9 quantile of log1p of the clean calibration scores."""
    if not segs:
        return 0.0
    v = np.concatenate([r["s"][r["clean"]] for r in segs])
    v = v[np.isfinite(v)]
    return float(np.quantile(np.log1p(np.maximum(v, 0)), event_metrics.QUANTILE_K_CU)) if v.size else 0.0


def calibrate_fold(cal_segs, rule, point_value):
    """Threshold, k of the CU, calibration false alarms per hour (lambda of the chance) and clean hours, from the
    calibration clean data alone; None if the calibration clean data are empty."""
    clean = [r for r in cal_segs if r["clean"].any()]
    if not clean:
        return None
    k = k_cu(clean)
    th = calibrate_launch(clean, rule, k, point_value)                # FE
    lam = false_alarms_per_hour_launch(clean, rule, th, k) if np.isfinite(th) else 0.0
    lam = lam if np.isfinite(lam) else 0.0
    hours = sum(r["clean"].sum() * r["row_duration_s"] for r in clean) / 3600.0
    real = [r for r in cal_segs if not r.get("long_clean")]          # PL: the duration of the sham from the real runs only
    duration = float(np.median([r["b"] - r["a"] for r in real])) if real else np.nan
    return dict(theta=float(th), k=k, lam=float(lam), ore=hours, duration=duration)


def lead_time(r, rule, theta, k):
    """Seconds between the end of the row of the first episode after the fault start and the near death; NaN if
    the run has no near death or if no episode falls before it."""
    tq = r.get("t_near_death", np.nan)
    if tq is None or not np.isfinite(tq) or not np.isfinite(theta):
        return np.nan
    st = event_metrics.onsets(event_metrics.alarms(r, rule, theta, k), rule)
    inside = [i for i in st if r["t1"][i] > r["a"] and r["t1"][i] <= tq]
    return float(tq - r["t1"][inside[0]]) if inside else np.nan


def lead_time_chance(r, lam, x_min):
    tq = r.get("t_near_death", np.nan)
    if tq is None or not np.isfinite(tq):
        return np.nan
    return float(1.0 - np.exp(-lam * max(0.0, tq - 60.0 * x_min - r["a"]) / 3600.0))


_VUS = None


def vus(r):
    """VUS-PR of the run (CHOICE 6), from ros2_anomaly.evaluation.vus_pr. It depends on no threshold, rule, point
    or fold: it is computed once and kept in the segment."""
    if "_vus" in r:
        return r["_vus"]
    r["_vus"] = _vus_compute(r)
    return r["_vus"]


def _vus_compute(r):
    global _VUS
    if _VUS is None:
        from ros2_anomaly.evaluation.vus_pr import vus_pr  # noqa: PLC0415  (loaded at the first use)
        _VUS = vus_pr
    y = r["fault"].astype(int)
    s = np.asarray(r["s"], float)
    fin = np.isfinite(s)
    if not fin.any() or y.sum() == 0 or y.all():
        return np.nan
    return float(_VUS(np.where(fin, s, s[fin].min()), y))


def judge_scheme(sources, m, scheme, rule, point_value, ids=None, with_vus=True, choice=None):
    """One judgement row and the per-run rows, for one machine, one scheme, one rule and one point.
    `choice` = ((judged, calibration, file, flags), error) given from outside, for the transfer lane
    (transfer.transfer_meter); without it, choose_sources as before."""
    name, e, j, G, T = scheme
    base = dict(ids or {}, machine=m, schema=name, outer_fold=e, inner_fold=j, judged_fold=G,
                calibration_folds=" ".join(map(str, T)), rule=rule, point_value=point_value,
                point=point_label(point_value))
    sel, err = choice if choice is not None else choose_sources(sources, m, scheme)
    if err:
        return dict(base, error=err), [], None
    judged, cal_segs, fg, flags = sel
    base.update(flags, judgement_file=fg.name,
                calibration_on_training=bool(fg.trained and any((m, t) in fg.trained for t in T)))
    if not judged:
        return dict(base, error=None, n_run=0, ep=0.0, ore=0.0, shams=0, stretches=0), [], None
    cal = calibrate_fold(cal_segs, rule, point_value)
    if cal is None:
        return dict(base, error="empty calibration clean data", n_run=len(judged)), [], None
    th, k, lam, duration = cal["theta"], cal["k"], cal["lam"], cal["duration"]
    threshold = th
    if rule == "G" and np.isfinite(th) and judged[0].get("grid_thresholds") is not None:
        threshold = float(judged[0]["grid_thresholds"][int(th)])
    ep = hours = ep_tail = hours_tail = ep_lc = hours_lc = 0.0
    shams = stretches = n_lc = 0
    cr = cr_al = lcr = lcr_al = 0              # FB: judged clean rows and clean rows in alarm (lc: long clean runs)
    rows = []
    for r in judged:
        if r.get("long_clean"):           # PL: only false alarms and hours, nothing else
            n_lc += 1
            if r["clean"].any():
                if np.isfinite(th):
                    al = event_metrics.alarms(r, rule, th, k)
                    ep_lc += launch_episodes(r, rule, th, k, al=al)          # FE
                    lcr_al += int((al & r["clean"]).sum())
                lcr += int(r["clean"].sum())
                hours_lc += r["clean"].sum() * r["row_duration_s"] / 3600.0
            continue
        p, x = event_metrics.judge(r, rule, th, k)
        c = 1.0 - np.exp(-lam * (r["b"] - r["a"] + event_metrics.CATCH_TOLERANCE) / 3600.0)
        if r["clean"].any():
            if np.isfinite(th):
                al = event_metrics.alarms(r, rule, th, k)
                ep += launch_episodes(r, rule, th, k, al=al)                 # FE
                cr_al += int((al & r["clean"]).sum())
                shams += int(round(event_metrics.sham_catch([r], rule, th, k, duration)))
            hours += r["clean"].sum() * r["row_duration_s"] / 3600.0
            cr += int(r["clean"].sum())
            stretches += 1
        if r["tail"].any():                 # false alarms in the tail after the fault (D8 for the saturations)
            if np.isfinite(th):
                ep_tail += launch_episodes(r, rule, th, k, "tail")           # FE
            hours_tail += r["tail"].sum() * r["row_duration_s"] / 3600.0
        lt = lead_time(r, rule, th, k)
        row = {kk: base[kk] for kk in base}
        row.update(run=r["run"], role=r["role"], boot=r["boot"], fold=r["fold"], fault_class=r["fault_class"],
                   type=r["type"], catch=bool(p), delay_s=x, chance=float(c), threshold=threshold,
                   t_near_death=r.get("t_near_death", np.nan), lead_s=lt,
                   without_near_death=bool(r["type"] in event_metrics.SATURATION
                                          and not np.isfinite(r.get("t_near_death", np.nan))))
        for xm in LEAD_TIMES_MIN:
            row[f"A{xm}"] = bool(np.isfinite(lt) and lt >= 60.0 * xm)
            row[f"chance_A{xm}"] = lead_time_chance(r, lam, xm)
        row["vus_pr"] = vus(r) if with_vus else np.nan
        rows.append(row)
    ep, hours = ep + ep_lc, hours + hours_lc
    cr, cr_al = cr + lcr, cr_al + lcr_al
    judgement = dict(base, error=None, threshold=threshold, theta=th, k_cu=k, calibration_lam=lam,
                     calibration_hours=cal["ore"], calibration_admitted_false_alarms=int(math.floor(point_value * cal["ore"] + 1e-9)),
                     sham_duration_s=duration, n_run=len(judged) - n_lc, n_long_cleans=n_lc,
                     ep_long_cleans=ep_lc, long_cleans_hours=hours_lc, ep=ep, ore=hours,
                     false_alarms=ep / hours if hours else np.nan, shams=shams, stretches=stretches,
                     sham_catch=shams / stretches if stretches else np.nan,
                     ep_tail=ep_tail, tail_hours=hours_tail, tail_false_alarms=ep_tail / hours_tail if hours_tail else np.nan,
                     clean_rows=cr, clean_rows_in_alarm=cr_al,
                     clean_alarm_share=cr_al / cr if cr else np.nan,
                     long_cleans_rows=lcr, rows_long_cleans_in_alarm=lcr_al,
                     long_cleans_alarm_share=lcr_al / lcr if lcr else np.nan)
    calibration = dict(theta=th, k=k, lam=lam, duration=duration,
                       run=[(r["run"], r["role"]) for r in judged if not r.get("long_clean")])
    return judgement, rows, calibration


def rules_of(sources):
    return ("G",) if any(r.get("G") is not None for f in sources for r in f.segs) else event_metrics.RULES


def evaluate(sources, k, ids=None, point_values=OPERATING_POINTS, rules=None, inner=True, with_vus=True, calibrations=None):
    """All the judgements of a configuration-repetition. `calibrations`, if it is a dict, collects the thresholds
    for the attribution: {(file, machine, scheme, e, j, rule, point): calibration}."""
    machines = sorted({r["machine"] for f in sources for r in f.segs}, key=machine_key)
    rules = rules or rules_of(sources)
    judgements, per_run = [], []
    for scheme in schemes(k, inner):
        for m in machines:
            for rule in rules:
                for point_value in point_values:
                    g, rr, cal = judge_scheme(sources, m, scheme, rule, point_value, ids, with_vus)
                    judgements.append(g)
                    per_run += rr
                    if calibrations is not None and cal is not None:
                        calibrations[(g["judgement_file"], m, scheme[0], scheme[1], scheme[2], rule, point_value)] = cal
    return judgements, per_run


# ---------------------------------------------------------------- attribution, five_folds mode
class FiveFoldCell(ATT.Cell):
    """attribution.Cell with the thresholds of the five-fold meter: `fixed` = {(rule, point): {"theta",
    "k", "lam", "duration", "run": [(run, role)]}} for ONE machine and ONE scheme (the duration of the fake is
    per machine). The rest (attributed catch, rank, floors, saturation) is Cell.evaluate."""

    def __init__(self, f, dataset=None, calibrations=None):
        with np.load(f, allow_pickle=False) as z:   # review, defect 3: Cell does not stop by itself here
            if "thinned" in z.files:
                raise SystemExit(f"STOP: {f} is thinned: the attribution wants the whole matrix "
                                 "(python -m ros2_anomaly.orchestration.launch.regenerate_cell)")
        orig = event_metrics.segments          # PL: Cell calls event_metrics.segments; for the length of the init
        event_metrics.segments = lambda d, info, man: mark_long_clean(orig(d, info, meter_manifest(man)), man)
        try:
            super().__init__(f, dataset, mode="five_folds")
        finally:
            event_metrics.segments = orig
        self.fixed = dict(calibrations or {})

    def evaluate(self, run, rule="S", point_value=1.0, **kw):
        """The blind prior next to the constant node, with the list of the probes of the launch."""
        return super().evaluate(run, rule, point_value, blind_prior=getattr(self, "probes", None), **kw)

    def per_scheme(self, calibrations):
        c = copy.copy(self)
        c.fixed, c._calibrations = dict(calibrations), {}
        return c

    def calibrations(self, rule, point_value):
        key = (rule, point_value)
        if key in self._calibrations:
            return self._calibrations[key]
        t = self.fixed[key]
        by_run = {(r["run"], r["role"]): r for r in self.segs if not r["base"]}
        judged, shams = {}, {}
        for rr in t["run"]:
            r = by_run[tuple(rr)]
            judged[r["run"]] = (r, t["theta"], t["k"], t["lam"])
            if r["clean"].any():
                shams.setdefault(r["run"], []).append((r, t["theta"], t["k"]))
        self._calibrations[key] = (judged, shams, t["duration"])
        return self._calibrations[key]


def declared_probes(dataset, assigned):
    """The probe nodes declared, by name, by the manifest: the targets of the
    runs with route == 'dummy_node' among the development runs of the launch (boot in the fold registry, block not
    sealed), the same for all the runs, never read from the judged run."""
    man = ATT._manifest(dataset)["runs"]
    boot = ATT.boots(dataset)
    return tuple(sorted({(str(v["target_name"]) if str(v["target_name"]).startswith("/") else "/" + str(v["target_name"]))
                         for r, v in man.items() if v.get("route") == "dummy_node" and boot.get(r) in assigned
                         and not ATT.is_sealed(r)}))


def attribute(calibrations, dataset=None, probes=None):
    """Rows of attribution.Cell.evaluate for every judgement collected by evaluate(..., calibrations={}). `probes`:
    the list of the blind prior (declared_probes); None, no column of the prior."""
    groups = {}
    for (f, m, sc, e, j, rule, point_value), t in calibrations.items():
        groups.setdefault((f, m, sc, e, j), {})[(rule, point_value)] = t
    cells, out = {}, []
    for (f, m, sc, e, j), tt in sorted(groups.items(), key=lambda kv: (score_file_key(kv[0][0]), machine_key(kv[0][1]),
                                                                     scheme_key(kv[0][2]), kv[0][3], kv[0][4])):
        if f not in cells:
            cells[f] = FiveFoldCell(f, dataset)
            cells[f].probes = probes
        c = cells[f].per_scheme(tt)
        for (rule, point_value), t in tt.items():
            for run, _ in t["run"]:
                v = c.evaluate(run, rule, point_value)
                out.append(dict(v, judgement_file=f, machine=m, schema=sc, outer_fold=e, inner_fold=j))
    return out


ATTRIBUTION_COLUMNS = ("attribution", "arm", "att_proc_K1", "att_proc_K5", "att_name_K5",
                       "chance_att_proc_K5", "chance_att_name_K5", "rank_proc", "pav_constant_proc",
                       "pav_cpu_proc_K5", "pav_clean_proc_K5", "pav_chance_proc_K5", "sat_correct",
                       "response_sat", "sham_att_proc_K5",
                       "pav_blind_prior_proc", "pav_blind_prior_name", "pav_blind_prior_abstained")


def merge_attribution(per_run, attr):
    if not attr:
        return per_run
    a = pd.DataFrame(attr)
    keep = ["judgement_file", "machine", "schema", "outer_fold", "inner_fold", "run", "rule", "point_value"]
    a = a[[c for c in keep + list(ATTRIBUTION_COLUMNS) if c in a.columns]]
    return per_run.merge(a, on=keep, how="left", validate="one_to_one")


# ---------------------------------------------------------------- anchors (A1)
def check_anchors(assignment, assignment_file, *, perimeter_sha=None, registry=..., test_mode=None):
    """A1/R1: the comparison is perimeter.check_assignment (perimeter_sha256 of the assignment = perimeter in use =
    perimeter of the registry; content_sha256 = assignment_sha256 of the registry), no second definition. In
    test mode (PERIMETER_TEST_MODE=1) a missing field does not stop: it is written in the warnings and the comparison
    is skipped; a disagreement always stops. In test mode the warnings always say that it is a test.
    `perimeter_sha` replaces perimeter.sha256 during the comparison (only for the tests); registry=None means
    absent. The warnings go into the inputs file of the meter."""
    import contextlib                                           # noqa: PLC0415
    from unittest import mock                                   # noqa: PLC0415
    from ros2_anomaly.orchestration.launch import perimeter as P  # noqa: PLC0415
    test_mode = P.in_test_mode() if test_mode is None else bool(test_mode)
    reg = P.read_registry() if registry is ... else registry
    out = dict(test_mode=test_mode, warnings=[], assignment_sha256_file=sha256(assignment_file),
               content_sha256_assignment=assignment.get("content_sha256"),
               assignment_perimeter_sha256=assignment.get("perimeter_sha256"),
               registry_sha256_assignment=(reg or {}).get("assignment_sha256"))
    if test_mode:
        out["warnings"].append("TEST MODE: PERIMETER_TEST_MODE=1, the outputs carry test_mode=1 and select_launch accepts them "
                             "only with --test-mode")
    missing = ([] if assignment.get("perimeter_sha256") else ["the assignment does not carry perimeter_sha256"])
    missing += (["launch registry missing"] if reg is None else
                [] if reg.get("assignment_sha256") else ["the launch registry does not carry assignment_sha256"])
    if missing and test_mode:
        out["warnings"] += [f"TEST MODE: {m}, comparison of the anchors skipped" for m in missing]
        out["comparison"] = "skipped in test_mode"
        return out
    ctx = (mock.patch.object(P, "sha256", lambda *_a, **_k: perimeter_sha) if perimeter_sha is not None
           else contextlib.nullcontext())
    with ctx:
        if reg is None:
            raise SystemExit(f"launch registry missing ({P.registry_file()}): the assignment is not anchored")
        out.update(P.check_assignment(assignment, reg))
    out["comparison"] = "perimeter.check_assignment"
    return out


def check_dataset(folder, registry=...):
    """R3: a dataset folder (path) is admitted only if perimeter.registry_dataset says True."""
    from ros2_anomaly.orchestration.launch import perimeter as P  # noqa: PLC0415
    reg = P.read_registry() if registry is ... else registry
    ok, why = P.registry_dataset(folder, reg)
    if ok is not True:
        raise SystemExit(f"dataset {folder}: not admitted ({why or 'not in the launch registry'})")
    return str(folder)


IDENTITY_KEYS = ("model", "hyperparameters", "parameters", "scalar", "family", "arm", "supervised",
                 "adapted_on_run", "set", "column_set_sha256", "protocol", "holdout",
                 "attribution", "scheduler", "script", "md5_script")


def model_identity(info):
    """R2: sha256 of the fields that define the model and its parameters (not dataset, seed, fold)."""
    d = {k: info.get(k) for k in IDENTITY_KEYS if info.get(k) is not None}
    if "hyperparameters" in d:      # B1 writes the seed inside the hyperparameters, but the seed is not identity of the model
        d["hyperparameters"] = re.sub(r"'random_state': (\[[^\]]*\]|-?\d+)(, )?", "", str(d["hyperparameters"]))
    if "scalar" in d:            # And also in the phrase of the scalar («media dei logit di riga sui semi [0, 1]», the scalar of the gradient-boosted trees)
        d["scalar"] = re.sub(r"semi \[[^\]]*\]", "seeds", str(d["scalar"]))
    return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()


def resolve_dataset(ds, registry=...):
    """A4: None stays None (the dataset of the info of every file applies); a path stays as it is; a bare name
    becomes the folder registered in the launch registry, or an error."""
    if ds is None:
        return ds
    from ros2_anomaly.orchestration.launch import perimeter as P  # noqa: PLC0415
    reg = P.read_registry() if registry is ... else registry
    if "/" in str(ds) or Path(str(ds)).is_absolute():
        return check_dataset(ds, reg)                       # R3
    if reg is None:
        raise SystemExit(f"--dataset {ds}: launch registry missing ({P.registry_file()}), a bare name cannot be "
                         "resolved; give the full path")
    entries = reg.get("dataset") or {}
    if ds not in entries:
        raise SystemExit(f"--dataset {ds}: name not registered in the launch registry {P.registry_file()} "
                         f"(registered: {sorted(k for k in entries if '/' not in k)}); a bare name never goes to the "
                         "screening datasets")
    folder = P.location(entries[ds]["folder"])
    active = ((reg.get("launch_root") or {}).get("active"))
    if active and folder.resolve() != (P.location(active) / ds).resolve():
        raise SystemExit(f"--dataset {ds}: the registry entry points to {folder}, outside the active root {active}")
    ok, why = P.registry_dataset(folder, reg)
    if ok is not True:
        raise SystemExit(f"--dataset {ds} -> {folder}: not admitted ({why or 'not in the registry'})")
    return str(folder)


def log_to_mlflow(out, inputs, signatures, n_judgements, n_rows):
    """A3: the pass as an MLflow run, only with MLFLOW_LAUNCH=1; an MLflow error does not stop the meter."""
    from ros2_anomaly.tracking import mlflow_tracking as MT     # noqa: PLC0415
    if not MT.enabled():
        return None
    meter_pass = dict(inputs, folder=str(Path(out).resolve()),
                      input_sha256=sha256(Path(out) / "input_launch_meter.json"))
    mode = inputs.get("attribution_mode")
    return MT.log_meter_pass(f"launch_meter:{Path(out).resolve().name}", meter_pass, cells=sorted(signatures),
                             metrics=dict(n_judgements=n_judgements, n_rows_per_run=n_rows,
                                          n_runs_outside_perimeter=len(inputs["run_outside_perimeter"])),
                             attribution_mode=None if mode in (None, "none") else mode)


# ---------------------------------------------------------------- command line
def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] == "supervised_trainings":
        return print_trainings(argv[1:])
    ap = argparse.ArgumentParser(description="The meter of the final launch: one judgement per machine, scheme, "
                                             "rule and point, and the per-run rows.")
    ap.add_argument("--assignment", dest="assignment", required=True,
                    help="the fold assignment (launch_fold_registry.json)")
    ap.add_argument("--list", dest="listing", required=True,
                    help="listing.json: the configurations with their score files")
    ap.add_argument("--out", required=True, help="output folder of the two tables and of the inputs file")
    ap.add_argument("--dataset", help="a bare name resolved from the launch registry (A4) or a path (R3); "
                                      "without it, the dataset of the info of every file")
    ap.add_argument("--attribution", dest="attribution", action="store_true",
                    help="add the columns of attribution.py, mode five_folds (reads the CSVs of the development runs)")
    ap.add_argument("--only-outer", dest="outer_only", action="store_true",
                    help="only the outer scheme, no inner loop")
    a = ap.parse_args(argv)
    check_event_metrics()
    from ros2_anomaly.tracking import mlflow_tracking as MT     # noqa: PLC0415
    MT.require_fingerprint()                                    # R5: before any work
    a.dataset = resolve_dataset(a.dataset)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f_run, f_judge = out / "launch_meter_per_run.csv", out / "launch_meter_per_judgement.csv"
    f_inputs = out / "input_launch_meter.json"
    if f_run.exists() or f_judge.exists() or f_inputs.exists():
        raise SystemExit(f"{out}: meter tables already written, they are not rewritten")
    assignment = json.loads(Path(a.assignment).read_text())
    idx, k = build_index(assignment)
    anchors = check_anchors(assignment, a.assignment)
    for x in anchors["warnings"]:
        print("WARNING", x, file=sys.stderr)
    listing = json.loads(Path(a.listing).read_text())
    judgements, per_run, discarded, score_files, signatures = [], [], {}, {}, set()
    for entry in listing:
        sources = []
        for f in entry["file"]:
            src, dropped = source_from_file(f, idx, a.dataset, bool(entry.get("adapted_on_run", False)),
                                            check=check_dataset)
            if "model" in entry and str(src.info.get("model")) != str(entry["model"]):
                raise SystemExit(f"{entry['configuration']}: the list says model {entry['model']!r}, the npz {f} "
                                 f"says {src.info.get('model')!r} (R2: a model is not relabelled)")
            rc_expected = entry.get("expected_catalogue_role", entry.get("role"))
            if src.info.get("catalogue_role") is not None and rc_expected is not None \
                    and str(src.info["catalogue_role"]) != str(rc_expected):
                raise SystemExit(f"{entry['configuration']}: the info of the npz {f} says catalogue_role "
                                 f"{src.info['catalogue_role']!r}, the plan (roles by name) {rc_expected!r}: they "
                                 "do not agree")
            sources.append(src)
            discarded.update(dropped)
            score_files[str(f)] = sha256(f)
            from ros2_anomaly.tracking import mlflow_tracking as MT  # noqa: PLC0415
            signatures.update(MT.npz_signatures(src.info))
        model = entry.get("model", sources[0].info.get("model"))
        for f in entry["file"]:           # On a thinned file: never silent zeros
            with np.load(f, allow_pickle=False) as z:
                if "thinned" in z.files:
                    raise SystemExit(f"STOP: {f} is thinned (first 5 nodes): the meter wants the whole matrix. "
                                     "regenerate_cell rebuilds it from dataset, code and weights "
                                     "(python -m ros2_anomaly.orchestration.launch.regenerate_cell)")
        idents = {model_identity(src.info) for src in sources}
        if len(idents) != 1:
            raise SystemExit(f"{entry['configuration']}: the files of the entry have different model identities (R2)")
        protocol = entry.get("protocol", sources[0].info.get("protocol"))
        if not protocol or str(protocol).lower() == "nan":
            raise SystemExit(f"{entry['configuration']}: missing protocol (decision D5)")
        if str(protocol) == "-":   # The Slow Drift on P0 carries «-» (no protocol
            protocol = "P0"        # folder): with «-» selection.prepare silently dropped it from the P0 view
        ids = dict(configuration=entry["configuration"], repetition=int(entry.get("repetition", 0)),
                   model=model, protocol=str(protocol),
                   dataset=Path(str(a.dataset or sources[0].info.get("dataset"))).name,
                   cost_s=entry.get("cost_s", np.nan),
                   selection_role=entry.get("role", "null" if model in NULLS else "candidate"),
                   leak=bool(entry.get("leak", False)), model_identity=idents.pop(),
                   test_mode=int(bool(anchors["test_mode"])))
        cals = {} if a.attribution else None
        g, r = evaluate(sources, k, ids, inner=not a.outer_only, calibrations=cals)
        judgements += g
        pr = pd.DataFrame(r)
        if a.attribution and len(pr):
            pr = merge_attribution(pr, attribute(cals, a.dataset, declared_probes(
                a.dataset or sources[0].info.get("dataset"), set(idx))))
        per_run.append(pr)
    tab_run = pd.concat(per_run, ignore_index=True)
    no_near_death = (int(tab_run.loc[tab_run.without_near_death.astype(bool), "run"].nunique())
                     if "without_near_death" in tab_run else 0)
    for f, df in ((f_run, tab_run), (f_judge, pd.DataFrame(judgements))):
        if not FA.write_exclusive(f, df.to_csv(index=False)):
            raise SystemExit(f"{f}: already written, it is not rewritten")
    inputs = dict(
        test_mode=bool(anchors["test_mode"]),
        outputs={"launch_meter_per_run.csv": sha256(f_run), "launch_meter_per_judgement.csv": sha256(f_judge)},
        assignment={"file": a.assignment, "sha256": sha256(a.assignment),
                      "content_sha256": assignment["content_sha256"]},
        anchors=anchors,
        attribution_mode="five_folds" if a.attribution else "none",
        only_outer=bool(a.outer_only),
        list={"file": a.listing, "sha256": sha256(a.listing)}, scores=score_files,
        # the keys keep the file names of the frozen launch; the fingerprints are those of the English modules
        code={"launch_meter.py": sha256(__file__), "meter.py_md5": md5(event_metrics.__file__),
                "attribution.py": sha256(ATT.__file__)},
        run_outside_perimeter=dict(sorted(discarded.items())), saturations_without_near_death=no_near_death)
    FA.write_exclusive(f_inputs, json.dumps(inputs, indent=1, sort_keys=True))
    log_to_mlflow(out, json.loads(json.dumps(inputs, default=str)), signatures, len(judgements), len(tab_run))
    print(f"{len(judgements)} judgements, {len(tab_run)} per-run rows, {len(discarded)} runs outside the perimeter "
          f"discarded, {no_near_death} saturations without near death (they count as missed), in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
