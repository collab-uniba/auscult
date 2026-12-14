"""The shared measurement bench of the new models.

The same for every model tried outside the screening, so that the numbers compare: datasets C1_sim and C2_robot, only the training boots (role "pool") and the validation boots ("judged"), never test, sealed or reserved. Metric set v1. P0 held out: reference is the first 60% of __pre without the first window, clean is the rest of __pre, then fault and tail; the last window of __test is dropped.

    from ros2_anomaly.bench import measurement_bench as B
    data = B.load("C2_robot")            # {run: Run}
    r = data[name]; r.z (windows, series) already z-scored on the reference, clipped at +-50; r.x the raw values
    r.columns, r.node (node of every column), r.metric, r.n_ref, r.n_pre, r.idx (rows to score),
    r.a, r.b (seconds of the fault), r.type, r.fault_class, r.target_name, r.role
    B.write("my_model", "C2_robot", {run: scores aligned to r.idx}, scalar="...")
    B.measure(["my_model"])              # the meter on every file of the model, table at 1 and 6 per hour

Per-window labels are only for supervised models and ONLY on the pool runs (`B.labels(r)`): asking for them on a judged run raises an error.

Attribution: `write` also accepts `nodes={run: (M, names)}`, M (len(r.idx), len(names)) the node score that the model computes before reducing it to the window, and writes into the file `nodes` (strings, never object) and `node_score` (float32, rows aligned to run and window_id, NaN where the node is missing), plus `attribution` and `as_attribution` in the info. The window score stays the one passed by the caller, bit for bit. Without `nodes` and without `attribution` the file is the same as before. The output folder is changed with BENCH_OUTPUT (relative to the bench folder config.BENCH_DIR, or absolute); the meter tables then go to <BENCH_OUTPUT>_meter. A file with the attribution never overwrites an npz already present in new_models_npz or pretrained_npz (the sources of E12 and E13).

The cache lives in bench_paths (BENCH_ROOT), with a key that carries the root and the md5 of the manifest of the dataset (for the historical C1_sim and C2_robot it stays the bare name, the historical cache); the metric set is chosen with BENCH_SET (v1 by default, v1_launch for the launch: without io_write_kbs and without d30_*); under a metric set other than v1 the info of the file carries the metric set and the metrics read, and a column forbidden at the launch stops `load` and `write`.

The launch datasets. A dataset belongs to the launch if the launch registry (LAUNCH_REGISTRY, or config.LAUNCH_REGISTRY_FILE) names it; then, and only then:
  - the folder is DATASETS_DIR/<ds> (BENCH_DATASETS) and must be the one of the registry, with the manifest of the registered md5 (perimeter.registry_dataset); the metric set must be a launch one (BENCH_SET=v1_launch);
  - the runs are those of the fold assignment (BENCH_ASSIGNMENT, by default launch_fold_registry.json in config.RUNS_DIR, read and verified with meter.build_index): a run enters only if its block is among the development blocks of its boot, as in the launch meter (decision D1); every Run carries `fold` and `machine`;
  - the role comes from the set of training folds (`--fold 0,1,2,3`, repeatable, or `external`, `nested`; BENCH_FOLD): pool = runs of the training folds, judged = the others; without --fold the model is fitted on the run and all the runs are judged;
  - `write` writes <model>__<ds>[__fa<folds>]__<metric set>.npz with, in the info, training_folds (only if trained), sha256_assignment, adapted_on_run, supervised, seed, repetition, judged_fold and the fingerprints, and appends a row to <output>/bench_outcomes.jsonl; `cell(...)` does the same for the failed cells (with the MLflow run FAILED if MLFLOW_LAUNCH=1). A supervised model writes only the judged runs: the calibration comes from the nested files (meter.supervised_trainings, 25 per seed and repeat).
For C1_sim and C2_robot (TRAINING and VALIDATION below) none of this: the files stay the same to the byte.
"""
import hashlib
import io
import json
import math
import os
import pickle
import re
import resource
import sys
import time
import traceback
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ros2_anomaly.bench import bench_paths as PB
from ros2_anomaly.bench import i_input_variants as I
from ros2_anomaly.compat import load_pickle
from ros2_anomaly.config import BENCH_DIR, LAUNCH_REGISTRY_FILE, RUNS_DIR
from ros2_anomaly.detectors.broken_correlation.normalize import RobustNormalizer

DATASETS_DIR = I.DATASETS_DIR
FORBIDDEN = I.FORBIDDEN
TRAINING = {"C1_sim": {122, 124, 125, 127, 152, 153, 154, 159},
            "C2_robot": {143, 144, 145, 146, 156, 157, 161, 170}}
VALIDATION = {"C1_sim": {120, 126, 160}, "C2_robot": {147, 151, 167}}
REF_SHARE = 0.6
CLIP = 50.0
CACHE = PB.ROOT / PB.MEASUREMENT_BENCH
METRIC_SET = I.active_metric_set()          # BENCH_SET, v1 by default
families = I.families
OUTPUT_DIR = BENCH_DIR / os.environ.get("BENCH_OUTPUT", "new_models_npz")
TABLES_DIR = (OUTPUT_DIR.parent / f"{OUTPUT_DIR.name}_meter") if os.environ.get("BENCH_OUTPUT") else BENCH_DIR / "meter_new_models"
# the sources of E12 and E13: a file with the attribution never overwrites anything there
PROTECTED = (BENCH_DIR / "new_models_npz", BENCH_DIR / "pretrained_npz")
NOT_ATTRIBUTED = "not_attributed"


# Pickled into the cache files: the class name and its field names are part of the on-disk format.
@dataclass
class Run:
    name: str
    role: str
    z: np.ndarray
    x: np.ndarray
    columns: list
    n_ref: int
    n_pre: int
    idx: np.ndarray
    a: float
    b: float
    type: str
    fault_class: str
    target_name: str
    boot: str
    node: list = field(default_factory=list)
    metric: list = field(default_factory=list)
    fold: int = -1                       # launch: the fold of the boot in the assignment (-1 outside the launch)
    machine: str = ""                   # launch: the machine of the assignment
    release: float = float("nan")      # launch: time of the release of the saturation, from the manifest
    w0: int = 0                          # Rows of the baseline at the head of z on P1; window_id = idx - w0


# ---------------------------------------------------------------- launch (C3)
ASSIGNMENT_FILE = RUNS_DIR / "launch_fold_registry.json"      # the name used by fold_assignment and by the launch meter
OUTCOMES = "bench_outcomes.jsonl"
HISTORICAL_DATASETS = ("C1_sim", "C2_robot")


def _split_list(text):
    return tuple(x.strip() for x in str(text or "").split(",") if x.strip())


def _integer(v, name):
    try:
        return int(v)
    except (TypeError, ValueError):
        raise SystemExit(f"STOP: {name}={v!r} is not an integer") from None


# the datasets of the scripts (one line per script instead of the hard-wired tuples): BENCH_DATASET or --dataset
DATASET = _split_list(os.environ.get("BENCH_DATASET")) or HISTORICAL_DATASETS
# requested sets of training folds (BENCH_FOLD, separated by ";", or repeated --fold): "0,1,2,3", esterni,
# anelli, annidati
REQUESTED_FOLDS = [x.strip() for x in os.environ.get("BENCH_FOLD", "").split(";") if x.strip()]
SEED = _integer(os.environ["BENCH_SEED"], "BENCH_SEED") if os.environ.get("BENCH_SEED") else None
REPEAT = _integer(os.environ["BENCH_REPETITION"], "BENCH_REPETITION") if os.environ.get("BENCH_REPETITION") \
    else None
_FOLD_WORDS = ("external", "rings", "nested")


def _concrete(spec):
    """"0,1,2,3" -> (0, 1, 2, 3); the words (esterni, anelli, annidati) -> None."""
    s = str(spec).strip()
    if s in _FOLD_WORDS:
        return None
    try:
        v = tuple(sorted({int(x) for x in s.split(",") if x.strip()}))
    except ValueError:
        raise SystemExit(f"STOP: --fold {s!r}: expected a list of folds such as 0,1,2,3, or {_FOLD_WORDS}") from None
    if not v:
        raise SystemExit(f"STOP: --fold {s!r} is empty")
    return v


def _initial_folds():
    return _concrete(REQUESTED_FOLDS[0]) if len(REQUESTED_FOLDS) == 1 else None


FOLD = _initial_folds()           # the active set (sorted tuple) or None: model fitted on the run


def options(argv):
    """The launch options from the command line: --dataset simulation,tiago; --fold 0,1,2,3 (repeatable, or esterni,
    anelli, annidati); --seed N; --repetition N; also in the form --x=v. Sets them here and in the environment
    (BENCH_DATASET, BENCH_FOLD, BENCH_SEED, BENCH_REPETITION), so that the child processes see them, and returns
    argv without them. Without these options argv comes back unchanged and nothing changes."""
    global DATASET, FOLD, SEED, REPEAT
    argv, rest, folds, val, i = list(argv), [], [], {}, 0
    while i < len(argv):
        name, equal, v = argv[i].partition("=")
        if name in ("--dataset", "--fold", "--seed", "--repetition", "--protocol"):
            if not equal:
                if i + 1 >= len(argv):
                    raise SystemExit(f"STOP: {name} without a value")
                i += 1
                v = argv[i]
            if name == "--fold":
                folds.append(v)
            else:
                val[name] = v
        else:
            rest.append(argv[i])
        i += 1
    if "--dataset" in val:
        DATASET = _split_list(val["--dataset"])
        os.environ["BENCH_DATASET"] = ",".join(DATASET)
    if folds:
        REQUESTED_FOLDS[:] = [x.strip() for x in folds]
        os.environ["BENCH_FOLD"] = ";".join(REQUESTED_FOLDS)
        FOLD = _initial_folds()
    if "--seed" in val:
        SEED = _integer(val["--seed"], "--seed")
        os.environ["BENCH_SEED"] = str(SEED)
    if "--repetition" in val:
        REPEAT = _integer(val["--repetition"], "--repetition")
        os.environ["BENCH_REPETITION"] = str(REPEAT)
    if "--protocol" in val:            # P0 by default, P1 only in the launch
        before = os.environ.get("BENCH_PROTOCOL")
        if before and before != val["--protocol"]:
            raise SystemExit(f"STOP: --protocol {val['--protocol']} and BENCH_PROTOCOL={before} do not agree")
        os.environ["BENCH_PROTOCOL"] = val["--protocol"]
        PB.protocol()
    return rest


def launch(ds):
    """True if the dataset is in the launch registry (by name). A historical name (TRAINING) also in the registry is
    ambiguous and stops; a name neither historical nor in the registry stops with its reason, not with a KeyError."""
    listed = ds in ((I.launch_registry() or {}).get("dataset") or {})
    if listed and ds in TRAINING:
        raise SystemExit(f"STOP: {ds} is both historical (TRAINING) and in the launch registry")
    if not listed and ds not in TRAINING:
        raise SystemExit(f"STOP: {ds} is neither among the historical datasets {sorted(TRAINING)} nor in the launch "
                         f"registry {os.environ.get('LAUNCH_REGISTRY') or LAUNCH_REGISTRY_FILE}")
    return listed


def is_launch(datasets):
    """True if the datasets belong to the launch; mixing historical and launch datasets stops."""
    v = {launch(ds) for ds in datasets}
    if len(v) > 1:
        raise SystemExit(f"STOP: {list(datasets)} mixes historical and launch datasets")
    return v == {True}


def is_launch_data(data):
    """True if the runs come from a launch dataset (they have the fold of the assignment)."""
    return any(getattr(r, "fold", -1) >= 0 for r in data.values())


_ASSIGNMENT = {}


def assignment():
    """(file, document, Index of the launch meter, k) of the fold assignment, verified (fingerprint and forbidden
    lists) with the same reading as meter.build_index, and anchored: its perimeter_sha256 must be
    the sha256 of the perimeter in use and of the registry, and its content_sha256 the assignment_sha256 of the
    registry (perimeter.check_assignment; STOP otherwise). Kept in memory per (path, mtime, size) of the
    assignment, of the perimeter and of the registry."""
    from ros2_anomaly.orchestration.launch import perimeter as P  # noqa: PLC0415
    f = Path(os.environ.get("BENCH_ASSIGNMENT") or ASSIGNMENT_FILE)
    if not f.is_file():
        raise SystemExit(f"STOP: fold assignment {f} missing (BENCH_ASSIGNMENT): in the launch the bench does not "
                         f"open a dataset without it")
    st = f.stat()
    k = (str(f.resolve()), st.st_mtime_ns, st.st_size, P._file_key(P.perimeter_file()),
         P._file_key(P.registry_file()))
    if k not in _ASSIGNMENT:
        from ros2_anomaly.orchestration.launch import meter as LM  # noqa: PLC0415
        text = f.read_bytes()
        doc = json.loads(text)
        idx, kf = LM.build_index(doc)
        try:
            P.check_assignment(doc)
        except SystemExit as e:
            raise SystemExit(f"STOP: fold assignment {f} not anchored: {e}") from None
        _ASSIGNMENT.clear()
        _ASSIGNMENT[k] = (f, doc, idx, kf, hashlib.sha256(text).hexdigest())
    return _ASSIGNMENT[k][:4]


def check_folds(t, k):
    if t is None:
        return None
    t = tuple(sorted(set(t)))
    if not t or any(f < 0 or f >= k for f in t) or len(t) >= k:
        raise SystemExit(f"STOP: training folds {t}: indices in 0..{k - 1} and at least one judged fold are needed")
    return t


def fold_sets():
    """The requested sets of training folds (--fold), resolved on the assignment: `external` (outer) = the k sets of
    k-1 folds; `rings` (rings) = the outer ones plus the C(k,2) sets of k-2 folds (15 with k=5): what a trained NOT
    supervised model needs so that meter.choose_sources also judges the inner ring without the flag
    judged_in_training; `nested` (nested) = the 25 of meter.supervised_trainings, for the supervised
    models. [None] if none was requested (model fitted on the run)."""
    if not REQUESTED_FOLDS:
        return [None]
    _, _, _, k = assignment()
    out = []
    for s in REQUESTED_FOLDS:
        if s in ("external", "rings"):
            out += [tuple(f for f in range(k) if f != e) for e in range(k)]
            if s == "rings":
                out += [tuple(f for f in range(k) if f not in (e, j)) for e in range(k) for j in range(e + 1, k)]
        elif s == "nested":
            from ros2_anomaly.orchestration.launch import meter as LM  # noqa: PLC0415
            out += [tuple(x) for x in LM.supervised_trainings(k)[1]]
        else:
            out.append(_concrete(s))
    seen = []
    for t in out:
        t = check_folds(t, k)
        if t not in seen:
            seen.append(t)
    return seen


def set_folds(t):
    """Activates a set of training folds (None: fitted on the run) and reassigns the roles of the runs already
    loaded."""
    global FOLD
    FOLD = None if t is None else tuple(sorted(set(t)))
    for out in _IN_MEMORY.values():
        _roles(out)


def single_fold():
    """For the scripts that train one set of folds per process (the networks): exactly one --fold."""
    t = fold_sets()
    if len(t) != 1 or t[0] is None:
        raise SystemExit(f"STOP: this script trains one set of folds per process: --fold 0,1,2,3 "
                         f"(requested: {REQUESTED_FOLDS or 'none'})")
    set_folds(t[0])
    return t[0]


def fold_label():
    return "run" if FOLD is None else "fa" + "-".join(map(str, FOLD))


def inner_folds(data):
    """Launch (A3 C3 point 3): the inner folds of a trained model are the training folds of the registry.
    {boot of the pool: position of its fold among the training folds}."""
    if FOLD is None:
        raise SystemExit("STOP: inner folds without training folds (--fold)")
    pos = {f: i for i, f in enumerate(FOLD)}
    return {r.boot: pos[r.fold] for r in data.values() if r.role == "calibration_pool"}


def _roles(out):
    for r in out.values():
        r.role = "calibration_pool" if FOLD is not None and r.fold in FOLD else "judged"
    return out


def launch_runs(ds):
    """The development runs of the launch dataset, without reading a CSV: ({run: (boot, machine, fold)},
    {dropped run: reason}). Same rule as meter.label_segments (decision D1): a block in the forbidden lists is out, a
    boot outside the assignment is out, a block that is not among the development blocks of its boot is out; the
    sham runs are out. As a safety belt a sealed block that is kept stops everything, and so does a machine of the
    manifest different from the one of the assignment."""
    from ros2_anomaly.orchestration.launch import fold_assignment as FA  # noqa: PLC0415
    from ros2_anomaly.orchestration.launch import perimeter as P  # noqa: PLC0415
    folder = DATASETS_DIR / ds
    reg = (I.launch_registry() or {}).get("dataset") or {}
    # a launch dataset rebuilt from the deposit is admitted wherever it is (perimeter.deposit_dataset)
    rebuilt = P.deposit_dataset(folder, ds)
    if not (rebuilt and rebuilt[0]):
        if ds not in reg or P.location(reg[ds]["folder"]).resolve() != folder.resolve():
            raise SystemExit(f"STOP: {ds}: the folder of the registry ({reg.get(ds, {}).get('folder')}) is not {folder} "
                             f"(BENCH_DATASETS)" + (f"; {rebuilt[1]}" if rebuilt else ""))
        ok, reason = P.registry_dataset(folder, {"dataset": reg})
        if ok is not True:
            raise SystemExit(f"STOP: {ds}: {reason or 'not in the launch registry'}")
    proto = PB.protocol()
    _, _, idx, _ = assignment()
    folds = json.loads((folder / "folds.json").read_text())
    man = json.loads((folder / "manifest.json").read_text())["runs"]
    belt = FA.safety_belt_sealed()
    kept, dropped = {}, {}
    for boot, runs in folds.items():
        for r in runs:
            m = re.search(r"block(\d+)", r)
            b = int(m.group(1)) if m else None
            if b is None:
                dropped[r] = "run name without block<number>"
            elif man.get(r, {}).get("sham"):
                dropped[r] = "sham"
            elif proto != "P0" and not (folder / proto / r / "meta.json").is_file():
                # The long clean runs are P0 only (dataset builder): no P1 leg
                dropped[r] = f"no {proto} leg (folder {proto}/{r} missing)"
            elif b in idx.forbidden:
                dropped[r] = f"block {b} among «{idx.forbidden[b]}» of the perimeter"
            elif boot not in idx:
                dropped[r] = f"boot {boot} outside the assignment"
            elif b not in idx.blocks[boot]:
                dropped[r] = f"block {b} is not among the development blocks of the boot {boot}"
            else:
                machine, f = idx[boot]
                if b in belt:
                    raise SystemExit(f"STOP: {r}: sealed block inside the fold assignment")
                if man.get(r, {}).get("machine") not in (None, "", machine):
                    raise SystemExit(f"STOP: {r}: machine {man[r]['machine']} in the manifest, {machine} in the assignment")
                kept[r] = (boot, machine, int(f))
    return dict(sorted(kept.items())), dropped


_IN_MEMORY = {}
_LAUNCH_TOUCHED = False


def write_cache(f, data: bytes):
    """The cache is shared among cells running in parallel: never a half-written file (a half-written file
    gives an EOFError to the cell that reads it)."""
    t = f.with_name(f"{f.name}.{os.getpid()}.tmp")
    t.write_bytes(data)
    os.replace(t, f)


def cell_references(ds):
    """({run: baseline} that change on P1 in the active set of folds, fingerprint or '')."""
    if PB.protocol() != "P1":
        return {}, ""
    from ros2_anomaly.orchestration.launch import p1_reference as P1R  # noqa: PLC0415
    changed, missing = P1R.mapping(DATASETS_DIR / ds, assignment()[0], FOLD)
    if missing:
        raise SystemExit(f"STOP: P1 reference of the cell: {len(missing)} runs without an admitted baseline, folds "
                         f"{FOLD}: {missing[:3]}")
    return changed, P1R.fingerprint(changed)


def _load_launch(ds, metric_set):
    """load() for a launch dataset: runs of the assignment, cache with the fingerprint of the assignment, roles from
    the active set of folds (the same Run objects in memory, so that set_folds applies to all of them)."""
    global _LAUNCH_TOUCHED
    _LAUNCH_TOUCHED = True
    if metric_set not in I.LAUNCH_METRIC_SETS:
        raise SystemExit(f"STOP: launch dataset {ds} with the metric set {metric_set}; use BENCH_SET=v1_launch")
    _, _, idx, k = assignment()
    check_folds(FOLD, k)
    kept, _ = launch_runs(ds)
    man = json.loads((DATASETS_DIR / ds / "manifest.json").read_text())["runs"]
    # On P1 the reference depends on the cell. With no change, the key and the cache do not change
    cell_ref, _fp = cell_references(ds)
    I.CELL_REFERENCE = {k: v for k, v in I.CELL_REFERENCE.items() if k[0] != ds} | {(ds, r): b for r, b in cell_ref.items()}
    f = CACHE / f"{key(ds, metric_set)}_{metric_set}__launch_{idx.sha[:12]}{'__ref' + _fp if _fp else ''}.pkl"
    if f in _IN_MEMORY:
        return _roles(_IN_MEMORY[f])
    if f.exists():
        out = load_pickle(io.BytesIO(f.read_bytes()))
        for r in out.values():
            I.check_columns(metric_set, r.columns, f"{ds} {r.name}")
        if set(out) != set(kept):
            raise SystemExit(f"STOP: cache {f} with runs different from those of the assignment")
    else:
        out = {}
        for r, (boot, machine, fo) in kept.items():
            P_, T, a, b = I.matrices(ds, r, I.ALL_METRIC_SETS[metric_set])
            I.check_columns(metric_set, list(P_.columns), f"{ds} {r}")
            n_ref = I.n_reference(len(P_))          # P0: ceil(0.6 len(__pre)) as before; P1: the whole baseline
            norm = RobustNormalizer().fit(P_.iloc[1:n_ref])
            z = np.nan_to_num(np.asarray(norm.transform(T), float).clip(-CLIP, CLIP), nan=0.0).astype(np.float32)
            cols = list(P_.columns)
            # P1: the baseline sits at the head of z (w0 rows), fault and __pre of the __test
            # shifted by w0
            w0 = 0 if PB.protocol() == "P0" else len(P_)
            n_pre = len(P_) if w0 == 0 else w0 + int(man[r]["n_pre_windows"])
            extra = {} if w0 == 0 else dict(w0=w0)
            out[r] = Run(name=r, role="judged", z=z, x=np.asarray(T.to_numpy(), np.float32), columns=cols,
                         n_ref=n_ref, n_pre=n_pre, idx=np.arange(n_ref, len(T) - 1),
                         a=_start_end(man[r])[0] + 10.0 * w0, b=_start_end(man[r])[1] + 10.0 * w0, **extra,
                         type=man[r]["anomaly_type"], fault_class=_fault_class(man[r]["anomaly_type"]),
                         target_name=str(man[r].get("target_name") or ""), boot=boot,
                         node=[c.split("::")[0] for c in cols], metric=[c.split("::", 1)[1] for c in cols],
                         fold=fo, machine=machine)
        CACHE.mkdir(parents=True, exist_ok=True)
        write_cache(f, pickle.dumps(out))
    for r in out.values():
        boot, machine, fo = kept[r.name]
        r.boot, r.machine, r.fold = boot, machine, fo
        rel = man[r.name].get("release")              # also for the caches written without the release field
        r.release = float(rel) + 10.0 * r.w0 if rel is not None else float("nan")
    _IN_MEMORY[f] = out
    return _roles(out)


def _start_end(mr):
    """(a, b) of the fault from the manifest; a long clean run has a = b = infinity, so
    that labels() gives it all 0 (only in the pool, that is in the training folds)."""
    if mr.get("long_clean"):
        return float("inf"), float("inf")
    return float(mr["start_seconds"]), float(mr["end_seconds"])


def block_of(r):
    return int(re.search(r"block(\d+)", r).group(1))


def _fault_class(fault_type):
    from ros2_anomaly.evaluation import event_metrics as meter
    return meter.fault_class(fault_type)


def key(ds, metric_set=None):
    """Key of the cache of the dataset: root, manifest, P0 meta, metric set and its column list
    (bench_paths.dataset_key); the bare name for the historical C1_sim and C2_robot under v1."""
    metric_set = metric_set or METRIC_SET
    return PB.dataset_key(DATASETS_DIR, ds, metric_set, I.ALL_METRIC_SETS[metric_set])


def output_file(folder, name, metric_set=None):
    """The output file: under v1 `name` as it is; under another metric set the name carries the metric set
    (<stem>__<metric set>.npz), nothing is ever written into new_models_npz or pretrained_npz (the sources
    of E12 and E13) and a file that is already there is never overwritten."""
    metric_set = metric_set or METRIC_SET
    f = Path(folder) / name
    if metric_set == PB.HISTORICAL_METRIC_SET:
        return f
    f = f.with_name(f"{f.stem}__{metric_set}{f.suffix}")
    if f.parent.resolve() in [q.resolve() for q in PROTECTED]:
        raise SystemExit(f"STOP: {f}: under {metric_set} nothing is written into the sources of E12/E13; use "
                         f"BENCH_OUTPUT (or PRETRAINED_OUTPUT)")
    if f.exists():
        raise SystemExit(f"STOP: {f} already exists; under {metric_set} a file is never overwritten")
    return f


def p0_cache_dir(name, datasets):
    """The folder of the P0 weights for this set of folds: on P1 the networks are not trained."""
    before = os.environ.get("BENCH_PROTOCOL")
    os.environ["BENCH_PROTOCOL"] = "P0"
    try:
        return cache_dir(name, datasets)
    finally:
        if before is None:
            os.environ.pop("BENCH_PROTOCOL", None)
        else:
            os.environ["BENCH_PROTOCOL"] = before


def cache_dir(name, datasets):
    """The working folder of a step (networks, I, J, K, L) for these datasets and the active metric set. In the
    launch the name also carries the set of training folds and the fingerprint of the assignment: the weights of
    one set of folds never serve another one."""
    c = PB.folder(name, DATASETS_DIR, datasets, METRIC_SET, I.ALL_METRIC_SETS[METRIC_SET])
    if is_launch(datasets):
        if FOLD is None and REQUESTED_FOLDS:
            raise SystemExit(f"STOP: folder of {name} with several sets of folds requested ({REQUESTED_FOLDS}): "
                             f"set_folds or a single --fold")
        _, _, idx, _ = assignment()
        c = c.with_name(f"{c.name}__{fold_label()}_{idx.sha[:8]}")
    return c


def load(ds, metric_set=None):
    metric_set = metric_set or METRIC_SET
    I.check_metric_set(ds, metric_set)
    if launch(ds):
        return _load_launch(ds, metric_set)
    if PB.protocol() != "P0":
        raise SystemExit(f"STOP: historical {ds} with the protocol {PB.protocol()}: P1 only on the launch datasets")
    f = CACHE / f"{key(ds, metric_set)}_{metric_set}.pkl"
    if f.exists():
        out = load_pickle(io.BytesIO(f.read_bytes()))
        for r in out.values():
            I.check_columns(metric_set, r.columns, f"{ds} {r.name}")
        return out
    folds = json.loads((DATASETS_DIR / ds / "folds.json").read_text())
    man = json.loads((DATASETS_DIR / ds / "manifest.json").read_text())["runs"]
    boot_of = {r: boot for boot, rs in folds.items() for r in rs}
    out = {}
    for r in sorted(boot_of):
        bl = block_of(r)
        if bl not in TRAINING[ds] | VALIDATION[ds] or man[r].get("sham"):
            continue
        if bl in FORBIDDEN:
            raise SystemExit(f"STOP: forbidden run {r}")
        P, T, a, b = I.matrices(ds, r, I.ALL_METRIC_SETS[metric_set])
        I.check_columns(metric_set, list(P.columns), f"{ds} {r}")
        n_ref = int(math.ceil(REF_SHARE * len(P)))
        norm = RobustNormalizer().fit(P.iloc[1:n_ref])
        z = np.nan_to_num(np.asarray(norm.transform(T), float).clip(-CLIP, CLIP), nan=0.0).astype(np.float32)
        cols = list(P.columns)
        out[r] = Run(name=r, role="calibration_pool" if bl in TRAINING[ds] else "judged", z=z,
                     x=np.asarray(T.to_numpy(), np.float32), columns=cols, n_ref=n_ref, n_pre=len(P),
                     idx=np.arange(n_ref, len(T) - 1), a=float(man[r]["start_seconds"]),
                     b=float(man[r]["end_seconds"]), type=man[r]["anomaly_type"],
                     fault_class=_fault_class(man[r]["anomaly_type"]), target_name=str(man[r].get("target_name") or ""),
                     boot=boot_of[r], node=[c.split("::")[0] for c in cols],
                     metric=[c.split("::", 1)[1] for c in cols])
    CACHE.mkdir(parents=True, exist_ok=True)
    write_cache(f, pickle.dumps(out))
    return out


def labels(r: Run):
    """Per window of __test: 1 fault (coverage >= 0.5), 0 clean, -1 grey. Pool only.
    A run with `release` in the manifest
    (saturation: load held after the near death b, then released) is clean again only from release + 60 s; without a
    release the earlier rule (from b + 60 s)."""
    if r.role != "calibration_pool":
        raise SystemExit(f"labels asked for a judged run: {r.name}")
    t0 = np.arange(len(r.z)) * 10.0
    cov = np.clip(np.minimum(t0 + 10, r.b) - np.maximum(t0, r.a), 0, None) / 10.0
    y = np.full(len(r.z), -1, int)
    y[cov >= 0.5] = 1
    rel = float(getattr(r, "release", float("nan")))
    resume = rel + 60 if np.isfinite(rel) else r.b + 60
    y[(cov == 0) & ((t0 + 10 <= r.a) | (t0 >= resume))] = 0
    return y


# ---------------------------------------------------------------- per-node attribution
def _without_nan(M):
    return np.where(np.isnan(M), -np.inf, M)


def nodes_from_series(node_of_col, S):
    """S (rows, series), node_of_col the node of every column -> (M (rows, nodes) maximum over the series of the node,
    sorted names). NaN in the series are ignored; NaN if the node has no finite series in the row."""
    S = np.asarray(S, float)
    node_of_col = np.asarray(node_of_col)
    names = sorted(set(node_of_col.tolist()))
    M = np.full((len(S), len(names)), np.nan)
    for k, n in enumerate(names):
        v = _without_nan(S[:, node_of_col == n]).max(axis=1)
        M[:, k] = np.where(v == -np.inf, np.nan, v)
    return M, names


def sum_per_node(node_of_col, C):
    """C (rows, series) contributions -> (M (rows, nodes) sum of the contributions of the series of the node, names)."""
    C = np.asarray(C, float)
    node_of_col = np.asarray(node_of_col)
    names = sorted(set(node_of_col.tolist()))
    M = np.stack([C[:, node_of_col == n].sum(axis=1) for n in names], axis=1)
    return M, names


# checks: the window score must come from the declared node matrix. Each one takes
# (M (rows, nodes) float64 with NaN, s (rows,)) and returns (rows checked, rows that do not match).
# The `description` texts are written into the npz info (check_attribution): they stay as they are.
def check_max(f=None, empty=None):
    """window = f(maximum over the nodes), exact to the bit; rows without nodes are worth `empty` (if given)."""
    def c(M, s):
        mx = _without_nan(M).max(axis=1) if M.shape[1] else np.full(len(s), -np.inf)
        full = np.isfinite(mx) & np.isfinite(s)
        v = mx[full] if f is None else f(mx[full])
        bad = int((v != s[full]).sum())
        n = int(full.sum())
        if empty is not None:
            without = ~np.isfinite(mx)
            bad += int((s[without] != empty).sum())
            n += int(without.sum())
        return n, bad
    c.description = "window = " + ("max" if f is None else "monotone transform of the maximum") + \
        " over the nodes, exact to the bit"
    return c


def check_top5(f=None, rtol=1e-9):
    """window = f(mean of the 5 highest nodes), up to rounding (order of the sum; rtol 1e-5 for the networks, which
    take the mean in float32)."""
    def c(M, s):
        X = -np.sort(-_without_nan(M), axis=1)[:, :min(5, M.shape[1])]
        v = X.mean(axis=1)
        v = v if f is None else f(v)
        full = np.isfinite(v) & np.isfinite(s)
        return int(full.sum()), int((~np.isclose(v[full], s[full], rtol=rtol, atol=1e-12)).sum())
    c.description = "window = mean of the 5 highest nodes" + ("" if f is None else ", transformed") + \
        f", up to {rtol:g} relative"
    return c


def check_sum(constant=0.0):
    """window = sum of the node scores + constant (additive contributions), up to 1e-9 relative."""
    def c(M, s):
        v = np.nansum(M, axis=1) + constant
        return len(s), int((~np.isclose(v, s, rtol=1e-9, atol=1e-9)).sum())
    c.description = "window = sum of the contributions of the nodes plus a constant of the run, up to 1e-9 relative"
    return c


def check_share():
    """window = share of the columns with score > 0 (M3), exact."""
    def c(M, s):
        v = (np.nan_to_num(M, nan=-1.0) > 0).sum(axis=1) / M.shape[1]
        return len(s), int((v != s).sum())
    c.description = "window = share of the nodes with a positive score, exact"
    return c


def check_below(f=None, rtol=1e-9):
    """ensembles: the mean over the seeds of the maxima is never below the maximum over the nodes of the mean."""
    def c(M, s):
        mx = _without_nan(M).max(axis=1)
        v = mx if f is None else f(mx)
        full = np.isfinite(v) & np.isfinite(s)
        return int(full.sum()), int((v[full] > s[full] + rtol * np.abs(s[full]) + 1e-12).sum())
    c.description = "ensemble: maximum over the nodes of the mean of the seeds <= window score (inequality)"
    return c


# Network A and Network B: L or S (nodes, T) float32 per run, window = odds of the maximum (or of the mean of the
# top 5) over the nodes
def odds32(v):
    """The odds of the networks (np.exp(np.clip(v, -30, 30))) computed in float32 as in the networks."""
    return np.exp(np.clip(np.asarray(v, np.float32), -30, 30))


def network_nodes(L, idx, names):
    """(M (len(idx), nodes), names) from the node matrix of a network (nodes, T); -inf becomes NaN in write."""
    return np.asarray(L, float)[:, idx].T, [str(x) for x in names]


def network_attr(nodes, var, how):
    """Arguments of write for a network variant: "max"/"without_io" exact to the bit, "top5" up to 1e-5."""
    ctl = check_top5(f=odds32, rtol=1e-5) if var == "top5" else check_max(f=odds32)
    return dict(nodes=nodes, attribution="node", how=how, check=ctl)


def node_log_odds(L, idx):
    """For the geometric ensembles of the seeds: log(max(odds32(L), 1e-12)) as (len(idx), nodes), float64; NaN
    where L is not finite (a node without columns, for example without io_write)."""
    X = np.asarray(L)[:, idx].T
    out = np.log(np.maximum(odds32(X).astype(float), 1e-12))
    out[~np.isfinite(X)] = np.nan
    return out


def node_matrix(nodes, order, lengths):
    """From {run: (M, names)} to the matrix of the file: (rows, names of all the runs), float32, NaN where missing."""
    all_names = sorted(set().union(*[set(nodes[r][1]) for r in order])) if order else []
    col = {n: k for k, n in enumerate(all_names)}
    P = np.full((sum(lengths), len(all_names)), np.nan, np.float32)
    a = 0
    for r, n in zip(order, lengths):
        M, names = nodes[r]
        M = np.asarray(M, float)
        P[a:a + n, [col[x] for x in names]] = np.where(np.isfinite(M), M, np.nan)
        a += n
    return np.array(all_names, dtype=str) if all_names else np.array([], dtype="<U1"), P


def write(model, ds, scores, scalar, nodes=None, attribution=None, how=None, check=None,
          seed=None, repeat=None, supervised=False, **extra_info):
    """scores: {run: array aligned to r.idx}. Format of the meter contract.

    Attribution (optional): nodes {run: (M, names)}, M (len(r.idx), len(names)) node score, names as in r.node;
    attribution "node" | "process" | "not_attributes"; how: the line that says how the node score is obtained;
    check: a check_* function (or {run: function}) that verifies, run by run and before writing, that the window
    score comes from the matrix.

    seed, repeat, supervised: only for the launch datasets (write_launch); on the historical datasets they do not
    enter the info (seed 0), so that those files stay the same to the byte."""
    if launch(ds):
        return write_launch(model, ds, scores, scalar, nodes=nodes, attribution=attribution, how=how,
                            check=check, seed=seed, repeat=repeat, supervised=supervised,
                            **extra_info)
    f = output_file(OUTPUT_DIR, f"{model}__{ds}.npz")      # first of all: a refusal computes nothing
    data = load(ds)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    R, U, W, S = [], [], [], []
    for r, s in scores.items():
        d = data[r]
        s = np.asarray(s, float)
        if s.shape != d.idx.shape:
            raise SystemExit(f"{model} {r}: {s.shape} scores for {d.idx.shape} rows")
        R += [r] * len(s)
        U += [d.role] * len(s)
        W += list(d.idx)
        S += list(s)
    missing = sorted(set(data) - set(scores))
    if missing:
        raise SystemExit(f"{model} {ds}: {len(missing)} runs missing, for example {missing[0]}")
    info = dict(signature=f"{model}_{ds}", arm="new_models", model=model, protocol="P0",
                holdout=True, seed=0, dataset=str(DATASETS_DIR / ds), scalar=scalar, **extra_info)
    info.update(metric_set_info(ds, data.values()))
    extra = {}
    if nodes is not None or attribution is not None:
        extra, info_attr = _attribution(model, scores, nodes, attribution, how, check)
        info.update(info_attr)
    _do_not_overwrite(f, extra)
    with open(f, "wb") as h:
        np.savez_compressed(h, run=np.array(R), role=np.array(U), window_id=np.array(W), score=np.array(S, float),
                 info=json.dumps(info), **extra)
    log_to_mlflow(model, ds, f, info)


def metric_set_info(ds, runs, metric_set=None):
    """Extra keys of the info under a metric set other than v1 (under v1 nothing: the files do not change):
    the metric set, the metrics read (from the columns of the runs), the key and the md5 of the manifest of the
    dataset."""
    metric_set = metric_set or METRIC_SET
    if metric_set == PB.HISTORICAL_METRIC_SET:
        return {}
    metrics = sorted({c.split("::", 1)[1] for r in runs for c in (r.columns if hasattr(r, "columns") else r)})
    I.check_columns(metric_set, metrics, f"info of {ds}")
    _, man, p0 = PB._fingerprint(str(DATASETS_DIR), ds)
    out = dict(set=metric_set, read_metrics=metrics, cache_key=key(ds, metric_set), manifest_md5=man,
               p0_meta_md5=p0, column_set_sha256=PB.column_fingerprint(I.ALL_METRIC_SETS[metric_set]))
    if PB.protocol() != "P0":          # The md5 of the meta files of the protocol read
        out["protocol_meta_md5"] = PB._fingerprint(str(DATASETS_DIR), ds, PB.protocol())[2]
    return out


def protocol_info():
    """Protocol and held-out flag of the info of a bench file. P0 held out; P1 not held
    out (event_metrics.in_sample_windows: nothing of the __test is in sample)."""
    p = PB.protocol()
    return dict(protocol=p, holdout=(p == "P0"))


def windows(d):
    """window_id of the __test of the rows d.idx of a Run (on P1 z carries the baseline at its head, w0 rows)."""
    return d.idx - int(getattr(d, "w0", 0))


def log_to_mlflow(model, ds, f, info, error=None, blocks=None):
    """The MLflow run of the file just written, which is only read. Off without
    MLFLOW_LAUNCH=1 (the module is not even imported); an MLflow error goes to stderr and the script goes on. Also
    used by r_pretrained and s_D_common, which write on their own.
    `error` (text and traceback of a failed cell) closes the run FAILED; `blocks`
    of the launch."""
    if os.environ.get("MLFLOW_LAUNCH") != "1":
        return None
    try:
        from ros2_anomaly.tracking import mlflow_tracking as TM
        if blocks is None:
            blocks = {"training": TRAINING.get(ds, ()), "validation": VALIDATION.get(ds, ())}
        return TM.from_bench(model=model, dataset=ds, file_npz=f, info=info, root_dataset=DATASETS_DIR,
                             blocks=blocks, error=error)
    except Exception as e:  # noqa: BLE001
        print(f"MLFLOW: {model} {ds} not logged ({type(e).__name__}: {e}); going on", file=sys.stderr)
        return None


# ---------------------------------------------------------------- writing in the launch, outcomes, failed cells
_CELLS = []                            # stack of the open cells (cell)
_MARK = {"t": time.time(), "cpu": None}   # outside a cell the duration counts from the last write


def _cpu():
    t = os.times()
    return t.user + t.system + t.children_user + t.children_system


_MARK["cpu"] = _cpu()


def _md5(p):
    try:
        return hashlib.md5(Path(p).read_bytes()).hexdigest()
    except OSError:
        return ""


_FINGERPRINTS = {}


def fingerprints(ds):
    """The fingerprints of a launch cell: code (md5 of this file, of the script, of the input modules, and the code
    fingerprint of mlflow_tracking over the orchestrator, the bench and the name-free lane), dataset (manifest and
    folds), registry.
    The keys are those of the launch (measure_bench_md5, md5_i_variants_input, bench_path_md5, ...); the
    values are the md5 of the English modules of this package (this file, the module run with -m,
    i_input_variants and bench_paths), so the reference values belong to the English code, not to the frozen
    files of the launch."""
    if ds not in _FINGERPRINTS:
        from ros2_anomaly.tracking import mlflow_tracking as TM  # noqa: PLC0415
        script = sys.argv[0] if sys.argv and sys.argv[0] else ""
        h = hashlib.md5()
        for n in ("manifest.json", "folds.json"):
            h.update((DATASETS_DIR / ds / n).read_bytes())
        cf = TM.code_fingerprint()
        reg = TM.registry_fingerprint()
        _FINGERPRINTS[ds] = dict(measure_bench_md5=_md5(__file__), md5_script=_md5(script) if script else "",
                                 script=Path(script).name if script else "interactive",
                                 md5_i_input_variants=_md5(I.__file__), bench_paths_md5=_md5(PB.__file__),
                                 code_md5=cf["code_fingerprint"], as_code_md5=cf["as_code_fingerprint"],
                                 md5_dataset=h.hexdigest(), md5_dataset_basis="md5 of manifest.json and folds.json",
                                 launch_registry_sha256=reg["launch_registry"],
                                 launch_registry_file=reg["launch_registry_file"])
    return dict(_FINGERPRINTS[ds])


def _launch_info(model, ds, seed, repeat, supervised):
    """The launch fields shared by the written file and by the row of a failed cell."""
    assign_file, _, idx, k = assignment()
    trained = FOLD is not None
    seed = seed if seed is not None else (SEED if SEED is not None else 0)
    repeat = repeat if repeat is not None else (REPEAT if REPEAT is not None else 0)
    stem = f"{model}__{ds}" + (f"__{fold_label()}" if trained else "")
    if PB.protocol() != "P0":           # The protocol in the file name (P0 as before)
        stem += f"__{PB.protocol()}"
    out = dict(signature=stem, seed=seed, repetition=repeat, supervised=bool(supervised),
               adapted_on_run=not trained, sha256_assignment=idx.sha, assignment_file=str(assign_file),
               assignment_sha256_file=_ASSIGNMENT[next(iter(_ASSIGNMENT))][4], k_fold=k,
               judged_folds=[f for f in range(k) if not trained or f not in FOLD], **fingerprints(ds))
    if trained:
        out["training_folds"] = list(FOLD)
    return stem, out


def write_launch(model, ds, scores, scalar, nodes=None, attribution=None, how=None, check=None,
                 seed=None, repeat=None, supervised=False, **extra_info):
    """write() for a launch dataset. Without --fold the model is fitted on the run: one file with all the runs
    (judged). With --fold the file carries training_folds; a non-supervised model writes all the runs (the pool
    out of sample through the inner folds, needed by the calibration of the launch meter), a supervised one ONLY the
    judged runs (the calibration of the launch meter comes from the nested files). Then the row in
    bench_outcomes.jsonl and the MLflow run."""
    if supervised and FOLD is None:
        raise SystemExit(f"STOP: {model} supervised without training folds (--fold)")
    stem, fields = _launch_info(model, ds, seed, repeat, supervised)
    f = output_file(OUTPUT_DIR, f"{stem}.npz")              # first of all: a refusal computes nothing
    data = load(ds)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    # the runs with the calibration_pool role are the clean runs of the training folds: the models learn from them here, and out of sample the meter calibrates its threshold on the same runs
    training_pool = {r for r, d in data.items() if d.role == "calibration_pool"}
    expected = set(data) - training_pool if supervised else set(data)
    foreign = sorted(set(scores) - expected)
    if foreign:
        why = "pool runs of a supervised model (it writes only the judged runs)" if set(foreign) <= training_pool \
            else "runs outside the assignment"
        raise SystemExit(f"STOP {model} {ds}: {len(foreign)} {why}, for example {foreign[0]}")
    missing = sorted(expected - set(scores))
    if missing:
        raise SystemExit(f"{model} {ds}: {len(missing)} runs missing, for example {missing[0]}")
    R, U, W, S = [], [], [], []
    for r, s in scores.items():
        d = data[r]
        s = np.asarray(s, float)
        if s.shape != d.idx.shape:
            raise SystemExit(f"{model} {r}: {s.shape} scores for {d.idx.shape} rows")
        R += [r] * len(s)
        U += [d.role] * len(s)
        W += list(windows(d))
        S += list(s)
    info = dict(signature=fields.pop("signature"), arm="new_models", model=model, **protocol_info(),
                seed=fields.pop("seed"), repetition=fields.pop("repetition"), dataset=str(DATASETS_DIR / ds),
                scalar=scalar, **extra_info)
    info.update(fields)
    info.update(judged_runs=sorted(r for r in scores if r not in training_pool),
                calibration_pool_runs=sorted(r for r in scores if r in training_pool),
                fold_of_boot={d.boot: f"{d.machine}:{d.fold}" for d in data.values()})
    info.update(metric_set_info(ds, data.values()))
    extra = {}
    if nodes is not None or attribution is not None:
        extra, info_attr = _attribution(model, scores, nodes, attribution, how, check)
        info.update(info_attr)
    with open(f, "xb") as h:                            # "x": never over a file that is already there
        np.savez_compressed(h, run=np.array(R), role=np.array(U), window_id=np.array(W),
                            score=np.array(S, float), info=json.dumps(info), **extra)
    # the keys of the cell record ("ds", "t0", "cpu0", "written") are also read by s_D_common
    cell_rec = _CELLS[-1] if _CELLS and _CELLS[-1]["ds"] == ds else None
    if cell_rec is not None:
        cell_rec["written"].add(model)
    outcome_row(model, ds, f, info, "ok", cell_rec)
    log_to_mlflow(model, ds, f, info, blocks=_launch_blocks(data, scores))
    return f


def _launch_blocks(data, runs):
    out = {}
    for r in runs:
        out.setdefault("calibration_pool" if data[r].role == "calibration_pool" else "judged", set()).add(block_of(r))
    return out


def outcome_row(model, ds, f, info, outcome, cell_rec=None, error=None):
    """One row in <output>/bench_outcomes.jsonl, the same fields as the row of the worker (signature, outcome, duration_s,
    cpu_s, rss_peak_mb, score_file) plus folds, seed, repeat and fingerprints. Duration and CPU of the open cell
    (cell) or, outside a cell, since the last write of this process; the memory peak is that of the process."""
    t0, c0 = (cell_rec["t0"], cell_rec["cpu0"]) if cell_rec else (_MARK["t"], _MARK["cpu"])
    now, cpu = time.time(), _cpu()
    f = Path(f)
    row = dict(when=time.strftime("%Y-%m-%dT%H:%M:%S"), signature=info.get("signature"), model=model, dataset=ds,
               outcome=outcome, duration_s=round(now - t0, 3), cpu_s=round(cpu - c0, 3),
               rss_peak_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
               as_duration="cell" if cell_rec else "since the last write of the process",
               score_file=str(f) if f.is_file() else None,
               sha256_file=hashlib.sha256(f.read_bytes()).hexdigest() if f.is_file() else None,
               argv=" ".join(sys.argv[1:]), set=METRIC_SET, error=error,
               **{k: info.get(k) for k in ("training_folds", "judged_folds", "seed", "repetition",
                                           "supervised", "adapted_on_run", "sha256_assignment",
                                           "assignment_file", "measure_bench_md5", "md5_script", "script",
                                           "code_md5", "md5_dataset", "launch_registry_sha256")})
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_DIR / OUTCOMES, "a") as h:                # one row per write: rows of different processes do not mix
        h.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    _MARK.update(t=now, cpu=cpu)
    return row


@contextmanager
def cell(models, ds, seed=None, repeat=None, supervised=False, keep_going=True):
    """Wrapper of a bench cell (one or more models computed together on a dataset). On the historical datasets it
    does nothing. In the launch it measures duration and CPU; if the body raises, for every model not written yet
    it appends the row «failed» (or «interrotta») with the error to bench_outcomes.jsonl and closes the MLflow run
    FAILED. An ordinary exception with keep_going=True does not stop the script (the next cell starts); SystemExit
    (the STOPs of the bench) and KeyboardInterrupt always stop."""
    if not launch(ds):
        yield None
        return
    models = [models] if isinstance(models, str) else list(models)
    cell_rec = dict(ds=ds, t0=time.time(), cpu0=_cpu(), written=set())
    _CELLS.append(cell_rec)
    try:
        yield cell_rec
    except BaseException as e:  # noqa: BLE001
        text = f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=8)}"
        outcome = "interrupted" if isinstance(e, KeyboardInterrupt) else "failed"
        for m in models:
            if m in cell_rec["written"]:
                continue
            try:
                stem, info = _launch_info(m, ds, seed, repeat, supervised)
                info.update(model=m, **protocol_info(), dataset=str(DATASETS_DIR / ds), set=METRIC_SET)
                f = OUTPUT_DIR / f"{stem}__{METRIC_SET}.npz"
            except BaseException as e2:  # noqa: BLE001
                info, f = dict(signature=f"{m}__{ds}", error_info=f"{type(e2).__name__}: {e2}"), OUTPUT_DIR / f"{m}__{ds}.npz"
            outcome_row(m, ds, f, info, outcome, cell_rec, error=text)
            log_to_mlflow(m, ds, f, info, error=text, blocks={})
        print(f"CELL {outcome.upper()}: {', '.join(models)} {ds}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        if not keep_going or not isinstance(e, Exception):
            raise
    finally:
        _CELLS.remove(cell_rec)


def _do_not_overwrite(f, extra):
    if extra and f.exists() and f.parent.resolve() in [p.resolve() for p in PROTECTED]:
        raise SystemExit(f"STOP: {f} exists and is a source of E12/E13; write the attribution elsewhere "
                         f"(BENCH_OUTPUT)")


def _attribution(model, scores, nodes, attribution, how, check):
    """Extra keys of the file and of the info. The window score does not go through here."""
    attribution = attribution or "node"
    if attribution not in ("node", "process", NOT_ATTRIBUTED):
        raise SystemExit(f"{model}: unknown attribution {attribution!r}")
    order = list(scores)
    lengths = [len(np.asarray(scores[r])) for r in order]
    info = dict(attribution=attribution, as_attribution=how or "")
    if attribution == NOT_ATTRIBUTED:
        if nodes is not None:
            raise SystemExit(f"{model}: not_attributed with a node matrix")
        return dict(nodes=np.array([], dtype="<U1"),
                    node_score=np.zeros((sum(lengths), 0), np.float32)), info
    if nodes is None or set(nodes) != set(order):
        raise SystemExit(f"{model}: node matrices missing for {sorted(set(order) - set(nodes or {}))[:1]}")
    tot, bad, desc = 0, 0, set()
    for r in order:
        M, names = nodes[r]
        M = np.asarray(M, float)
        s = np.asarray(scores[r], float)
        if M.shape != (len(s), len(names)) or len(set(names)) != len(names):
            raise SystemExit(f"{model} {r}: nodes {M.shape} for {len(s)} rows and {len(names)} names")
        c = check.get(r) if isinstance(check, dict) else check
        if c is not None:
            n, m = c(np.where(np.isfinite(M), M, np.nan), s)
            tot, bad = tot + n, bad + m
            desc.add(c.description)
            if m:
                raise SystemExit(f"STOP {model} {r}: {m} rows out of {n} where the window score does not come "
                                 f"from the nodes ({c.description})")
    info["attribution_checks"] = (f"{'; '.join(sorted(desc))}: {tot} rows checked, 0 different"
                                      if desc else "no numeric check (declared)")
    v, P = node_matrix(nodes, order, lengths)
    return dict(nodes=v, node_score=P), info


def measure(models=None, point_value=1.0):
    if _LAUNCH_TOUCHED:
        print("measure: in the launch the meter is ros2_anomaly.orchestration.launch.meter (folds, not boots): "
              "nothing here")
        return None
    from ros2_anomaly.evaluation import event_metrics as meter
    files = sorted(OUTPUT_DIR.glob("*.npz"))
    if models:
        files = [f for f in files if f.name.split("__")[0] in models]
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    cells = []
    cache = {}
    for f in files:
        c, _ = meter.evaluate_cell(f, cache)
        cells += c
    d = pd.DataFrame(cells)
    d.to_csv(TABLES_DIR / ("meter_" + ("_".join(models) if models else "all")[:120] + ".csv"), index=False)
    cols = ["dataset", "model", "rule", "point_value", "catches", "Step_catches", "catches_Broken Correlation",
            "catches_Slow Drift", "median_delay_s", "false_alarms_val", "catch_sham_val", "calibration_pool_in_sample"]
    v = d[d.point_value == point_value][[c for c in cols if c in d]]
    pd.set_option("display.width", 250)
    print(v.round(2).to_string(index=False))
    return d
