#!/usr/bin/env python3
"""Builds the Slow Drift bench (the Dataset3 representations of the slow drift detectors) from a launch dataset.

The Dataset3 class of the Slow Drift detectors and the METRICS list of build_slow_drift_bench are reused, imported and
not copied: the order of the metrics is positional (column 4 is pub_count, whose standard deviation one detector
reads), so the import is followed by a strict check against the expected list, and a change stops the build.

COMPOSITION, DECLARED BEFORE ANY RESULT
Grouping unit: the BOOT. The boot of a run comes from folds.json, the boot of a baseline from the provenance_pre.json
of its 00_baseline (the folder the dataset builder read), with the same functions as build_dataset.py. The boots are
split into two sides that never touch: the CLEAN side gives training and calibration, the EVALUATED side gives the runs
with ground truth and their own baselines as negative controls. The clean side: (a) the boots without usable runs
(orphans) always; (b) then only boots with no run of the Slow Drift class, until it holds a third of the boots; (c)
among these, each time the oldest whose removal leaves in evaluation at least max(1, total // 2) runs of every
(machine, run type) pair, a constraint on the injection catalogue only; (d) if none meets it, the one that violates it
least, and on a tie the oldest. Inside the clean side CALIBRATION is the most recent boot of every (machine, family)
group and TRAINING all the others. Training reads the baselines and the __pre sessions of its runs, calibration the
baselines, evaluation the __test sessions of the evaluated runs with culprit and segment, plus their baselines.

Fault segment in the absolute frame of the window_ids (the first window of a test session is first_window_id, not
always zero):

    i0 = first_window_id + floor(start_seconds / 10)
    i1 = first_window_id + ceil(end_seconds / 10)

THE MODE WITH A SPLIT FILE (--split)
With --split nothing is chosen here: the split is read from the file, the same for all arms, and the boots come from
protocol.load_boots, which leaves out the sealed and reserved boots; the build stops if they do not coincide with
the training, validation and test sets of the split. Adaptation reads the __pre of the runs of the training boots,
calibration the baselines of the training boots (orphans included), evaluation the __test of the runs of the
validation boots plus their baselines as negative controls; no session of the test boots is read. The metrics are the
thirteen minus io_write_kbs, which in simulation is different from zero only on the target and inside the fault. Median and MAD of
every session are estimated on its first SCALE_REF_WINDOWS windows and applied to the whole session. The composition
and the pickle carry the lists, the boot of every session, the windows of the scale and the node counters (key
"trace").

THE METER MODE (--meter v2, with --split)
Two changes. Edges: the minimum and maximum window_id of every baseline and __test session are removed, and only the
minimum of the __pre, before the matrix, the scale and the windows (Dataset3 edges). Sink: a fourth set, the __test
of the fault runs (shams out) of the training boots, with culprit and segment as in the judgement, on which the downstream
meter calibrates the threshold. Every representation carries the key "meter" with the role of every run and baseline
and its boot.

Usage:
    python -m ros2_anomaly.data.build_campaign_bench --dataset <launch dataset> --split <split file> \
        --meter v2 --out <bench.pkl>
    add --plan-only to print the composition without building.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
import time
from collections import Counter, defaultdict
from pathlib import Path

from ros2_anomaly.data import build_dataset as bd                                    # noqa: E402
from ros2_anomaly.data.build_slow_drift_bench import METRICS, csvs                # noqa: E402
from ros2_anomaly.detectors.slow_drift.bench import Dataset3                # noqa: E402

# The expected order, written out here in full. If the repository changes it
# the build stops: changing the order silently changes the winner.
EXPECTED_METRICS = [
    "cb_count", "cb_mean_us", "cb_p95_us", "cb_std_us", "pub_count",
    "cpu_pct_mean", "cpu_pct_max", "rss_mb_mean", "vms_mb_mean",
    "num_threads_mean", "vol_ctx_per_s", "invol_ctx_per_s", "io_write_kbs",
]

# io_write_kbs leaves the bench: on the validation runs in simulation it is different from zero in 6 runs out of
# 9 on a single node, the dummy node or the injected node, and always inside the fault. METRICS stays the
# repository list with all thirteen, because floors.py and conditions.py read
# it like that and the io_write rule is measured precisely on that column; the
# screening bench uses BENCH_METRICS. io_write_kbs is the last of the
# thirteen, so removing it does not move pub_count from column 4, which
# DevPublications reads: main checks it before building. The d30_* (V09) were
# never in the bench, because only these columns are read.
FORBIDDEN = ("io_write_kbs",)
BENCH_METRICS = [m for m in METRICS if m not in FORBIDDEN]

# SCREENING of 21 October. Median and MAD of every session are estimated on its
# first SCALE_REF_WINDOWS windows, five minutes, and hold for the whole
# session. They are clean in every session the bench reads: in the training
# and validation runs the fault starts at window 41 or later, counted from zero
# inside the session (minimum 41 on C2, 43 on C1, read from the manifests on 21
# October), and the build stops if in a judged run it falls inside.
SCALE_REF_WINDOWS = 30

CLEAN_SHARE = 1.0 / 3.0      # share of boots on the clean side
MIN_PER_PART = 2             # minimum boots in training and in calibration
SLOW_DRIFT_CLASS = "cpu_creep"
# the saturation of the machine is Slow Drift, as in event_metrics.fault_class
SATURATION = {"saturate_cpu", "saturate_mem", "saturate_cpu_shadow", "saturate_mem_shadow"}
SLOW_DRIFT_TYPES = {SLOW_DRIFT_CLASS} | SATURATION


# --------------------------------------------------------------------- boots
def provenance_baseline(block: str, origin: str | None = None) -> Path | None:
    """The provenance_pre.json of the 00_baseline of the block: the folder the builder read, written in the
    manifest (sessions[<block>__baseline]["origin"]). None if the manifest does not name it or the file is missing."""
    if origin:
        p = Path(origin) / "provenance_pre.json"
        if p.is_file():
            return p
    return None


def boot_map(ds: Path) -> tuple[dict, dict, dict]:
    """(fold per run, fold per baseline, time per fold).

    The runs carry the fold name of folds.json, which stays the source. The
    baselines are grouped together with the runs with the same function as
    build_dataset.py and then take the name of the group they fall in. A group
    without any run is an orphan and is named after its time.
    """
    man = json.load(open(ds / "manifest.json"))
    run_fold = dict(man["fold_of_run"])
    run_times = dict(man["boot_instants"])

    bases = sorted(k for k in man["sessions"] if k.endswith("__baseline"))
    times = dict(run_times)
    for name in bases:
        block = name[: -len("__baseline")]
        prov = provenance_baseline(block, man["sessions"][name].get("origin"))
        if prov is None:
            raise SystemExit(f"provenance missing for the baseline {name}")
        t = bd.boot_instant(prov)
        if t is None:
            raise SystemExit(f"boot time not resolved for {name}")
        times["BASE::" + name] = t

    local = bd.group_boots(times)
    # final name of the group: the folds.json one if the group has runs
    group_name: dict[str, str] = {}
    for key, g in local.items():
        if not key.startswith("BASE::") and key in run_fold:
            group_name[g] = run_fold[key]
    for key, g in local.items():
        group_name.setdefault(g, g)

    base_fold = {k[len("BASE::"):]: group_name[g]
                 for k, g in local.items() if k.startswith("BASE::")}
    fold_time: dict[str, float] = {}
    for key, g in local.items():
        f = group_name[g]
        fold_time[f] = min(fold_time.get(f, 1e18), times[key])
    return run_fold, base_fold, fold_time


# ---------------------------------------------------------------------- plan
NEW_TYPES = {"callback_correlation", "corr_publish_ratio", "corr_cpu_per_message",
             "corr_thread_leak", "corr_broken_link"}


def family(anomaly_type: str) -> str:
    """The three families of evaluate_slow_drift.py, copied here identical."""
    if anomaly_type in SLOW_DRIFT_TYPES:
        return "creep"
    return "correlation" if anomaly_type in NEW_TYPES else "abrupt"


def fold_label(run: dict, keys: list[str]) -> tuple[str, str]:
    """(machine, prevalent family) of a boot: the group of the round."""
    if not keys:
        return ("orphan", "orphan")     # boot without usable runs
    mac = sorted({run[k].get("machine") or "?" for k in keys})
    fam = [family(run[k]["anomaly_type"]) for k in keys]
    prev = max(sorted(set(fam)), key=fam.count)
    return (",".join(mac), prev)


def plan(ds: Path) -> dict:
    """The composition of the bench, without reading a single CSV."""
    man = json.load(open(ds / "manifest.json"))
    run = man["runs"]
    run_fold, base_fold, boot_time = boot_map(ds)

    runs_per_fold: dict[str, list[str]] = defaultdict(list)
    for k in sorted(run):
        runs_per_fold[run_fold[k]].append(k)
    bases_per_fold: dict[str, list[str]] = defaultdict(list)
    for b, f in sorted(base_fold.items()):
        bases_per_fold[f].append(b)

    folds = sorted(boot_time, key=lambda f: (boot_time[f], f))
    orphans = [f for f in folds if not runs_per_fold[f]]
    n_clean = max(len(orphans), math.ceil(len(folds) * CLEAN_SHARE))

    clean = list(orphans)
    without_drift = [f for f in folds if f not in clean and not any(
        run[k]["anomaly_type"] in SLOW_DRIFT_TYPES for k in runs_per_fold[f])]
    # constraint on the coverage of the types, see rules c and d
    count = {f: Counter((run[k].get("machine") or "?",
                         run[k]["anomaly_type"]) for k in runs_per_fold[f])
             for f in folds}
    total: Counter = Counter()
    for f in folds:
        total += count[f]
    minimum = {t: max(1, n // 2) for t, n in total.items()}
    remaining = Counter(total)
    for f in clean:
        remaining -= count[f]

    def shortfall(f: str) -> int:
        # how many runs would be missing from the minimum if f left the evaluation
        return sum(max(0, minimum[t] - (remaining[t] - c))
                   for t, c in count[f].items())

    while len(clean) < n_clean and len(clean) < len(folds):
        free = [f for f in without_drift if f not in clean]
        if not free:
            free = [f for f in folds if f not in clean]
        chosen = min(free, key=lambda f: (shortfall(f), boot_time[f], f))
        clean.append(chosen)
        remaining -= count[chosen]

    clean = sorted(clean, key=lambda f: (boot_time[f], f))
    # calibration: the most recent of every (machine, family) group
    per_group: dict[tuple, list[str]] = defaultdict(list)
    for f in clean:
        per_group[fold_label(run, runs_per_fold[f])].append(f)
    cal = {g[-1] for g in per_group.values()}
    if len(clean) - len(cal) < MIN_PER_PART or len(cal) < MIN_PER_PART:
        raise SystemExit(f"clean side too small: {len(clean)} boots, "
                         f"{len(cal)} in calibration")
    training_folds = [f for f in clean if f not in cal]
    calibration_folds = [f for f in clean if f in cal]
    evaluation_folds = [f for f in folds if f not in clean]

    training_sessions: list[tuple[str, str]] = []   # (session, reason)
    for f in training_folds:
        for b in bases_per_fold[f]:
            training_sessions.append((b, "baseline"))
        for k in runs_per_fold[f]:
            if (ds / "sessions" / f"{k}__pre").is_dir():
                training_sessions.append((f"{k}__pre", "pre onset"))
    calibration_sessions = [b for f in calibration_folds for b in bases_per_fold[f]]
    evaluated_runs = [k for f in evaluation_folds for k in runs_per_fold[f]]
    evaluated_bases = [b for f in evaluation_folds for b in bases_per_fold[f]]

    return dict(
        dataset=str(ds),
        criterion=dict(
            unit="boot (fold), from folds.json for the runs and from the provenance_pre.json of the 00_baseline for the "
                  "baselines",
            clean_share=CLEAN_SHARE,
            calibration="the most recent boot of every group (machine, prevalent family)",
            class_kept_in_evaluation=(
                SLOW_DRIFT_CLASS
                if not any(r["anomaly_type"] in SATURATION for r in run.values())
                else sorted(SLOW_DRIFT_TYPES)),
            segment="i0 = first_window_id + floor(start_seconds/10), "
                     "i1 = first_window_id + ceil(end_seconds/10)",
        ),
        n_boots=len(folds),
        orphan_boots=orphans,
        training_folds=training_folds,
        calibration_folds=calibration_folds,
        evaluation_folds=evaluation_folds,
        training_sessions=[s for s, _ in training_sessions],
        training_reasons=dict(training_sessions),
        calibration_sessions=calibration_sessions,
        evaluated_runs=evaluated_runs,
        evaluated_baselines=evaluated_bases,
        instants=boot_time,
    )


def plan_from_split(ds: Path, split_file: Path,
                    meter: str | None = None) -> dict:
    """SCREENING of 21 October: the composition from the single split, without CSV.

    plan() above chooses the clean side by itself over all the boots, and the
    split that comes out is not the one of the cells: on C1 it put validation
    boot 120 and test boot 123 into training, and judged 7 sealed runs out of
    31. Here nothing is chosen. The split
    is read from the file, the same for all arms; the boots come from
    protocol.load_boots with its default, which leaves out sealed and
    reserved runs and writes the reason in Bench.escluse.

    Of the test boots, as of the sealed and reserved ones, no session is
    read: only the manifest and the provenance of the baselines, which the
    protocol module reads anyway to know which boot every baseline belongs to.
    Every session is checked twice before entering, by boot and by the block
    number in its name, and a disagreement stops the build: a session removed
    silently changes the judged set without the trace saying so.
    """
    # inside the function: protocol imports this module when it is loaded
    from ros2_anomaly.orchestration import protocol  # noqa: PLC0415

    split_file = Path(split_file)
    raw = split_file.read_bytes()
    entry = (json.loads(raw).get("dataset") or {}).get(ds.name)
    if entry is None:
        raise SystemExit(f"{split_file}: no split for {ds.name}")
    sets = {k: list(entry.get(k) or ())
            for k in ("training", "validation", "test")}
    for k, v in sets.items():
        if not v or len(set(v)) != len(v):
            raise SystemExit(f"{ds.name}: the set {k} of the split is "
                             f"empty or repeats a boot: {v}")
    train, val, test = (set(sets[k])
                        for k in ("training", "validation", "test"))
    if (train & val) or (train & test) or (val & test):
        raise SystemExit(f"{ds.name}: sets of the split are not disjoint: "
                         f"{sorted((train & val) | (train & test) | (val & test))}")

    bench = protocol.load_boots(ds)
    names = {a.nome for a in bench.accensioni}
    if names != train | val | test:
        raise SystemExit(
            f"{ds.name}: the boots of the dataset do not coincide with the "
            f"split. Only in the dataset: {sorted(names - (train | val | test))}; "
            f"only in the split: {sorted((train | val | test) - names)}")

    forbidden = set(protocol.BLOCCHI_SIGILLATI) | set(protocol.BLOCCHI_RISERVATI)
    test_blocks = {n for a in bench.accensioni if a.nome in test
                   for n in a.blocchi}

    def admit(session: str) -> None:
        numbers = set(protocol.blocks_in_name(session))
        if not numbers:
            # without a block number the per-block check would be blind
            raise SystemExit(f"{session}: no block number in the name")
        if numbers & forbidden:
            raise SystemExit(f"{session}: sealed or reserved block "
                             f"{sorted(numbers & forbidden)}")
        if numbers & test_blocks:
            raise SystemExit(f"{session}: block of a test boot "
                             f"{sorted(numbers & test_blocks)}")
        if not (ds / "sessions" / session).is_dir():
            raise SystemExit(f"{session}: in the manifest but not in sessions/")

    run_man = json.loads((ds / "manifest.json").read_text())["runs"]
    adaptation: list[str] = []
    calibration: list[str] = []
    evaluated_runs: list[str] = []
    evaluated_bases: list[str] = []
    # key of the sample in eval (the run, or the name of the baseline) -> the
    # session of sessions/ it comes from
    judged: dict[str, str] = {}
    boot_of: dict[str, str] = {}
    for a in bench.accensioni:              # in time order
        if a.nome in train:
            for k in a.run:
                s = f"{k}__pre"
                admit(s)
                adaptation.append(s)
                boot_of[s] = a.nome
            for b in a.baseline:
                admit(b)
                calibration.append(b)
                boot_of[b] = a.nome
        elif a.nome in val:
            for k in a.run:
                s = run_man[k]["test_session"]
                # build() reads <run>__test: the manifest must say the same
                if s != f"{k}__test":
                    raise SystemExit(f"{k}: test_session {s} is not {k}__test")
                admit(s)
                evaluated_runs.append(k)
                judged[k] = s
                boot_of[k] = boot_of[s] = a.nome
            for b in a.baseline:
                admit(b)
                evaluated_bases.append(b)
                judged[b] = b
                boot_of[b] = a.nome

    # meter mode: the calibration pool is the __test of the fault runs (shams out) of the
    # training boots, checked like the judged ones. The test boots do not
    # enter: the loop only looks at `train`.
    calibration_pool_runs: list[str] = []
    calibration_pool_sessions: dict[str, str] = {}
    if meter is not None:
        for a in bench.accensioni:
            if a.nome not in train:
                continue
            for k in a.run:
                if run_man[k].get("sham"):
                    continue
                s = run_man[k]["test_session"]
                if s != f"{k}__test":
                    raise SystemExit(f"{k}: test_session {s} is not {k}__test")
                admit(s)
                calibration_pool_runs.append(k)
                calibration_pool_sessions[k] = s
                boot_of[k] = boot_of[s] = a.nome
        if not calibration_pool_runs:
            raise SystemExit(f"{ds.name}: empty calibration pool, no fault run that is not a sham "
                             "in the training boots")

    from_pre = {boot_of[s] for s in adaptation}
    from_base = {boot_of[s] for s in calibration}
    meter_extra: dict = {}
    if meter is not None:
        meter_extra = dict(
            meter=meter,
            edges=dict(baseline_test_calibration_pool="min_and_max", pre="min_only"),
            calibration_pool_runs=calibration_pool_runs, calibration_pool_sessions=calibration_pool_sessions)
    return dict(
        dataset=str(ds),
        mode="screening",
        criterion=dict(
            unit="boot, from protocol.load_boots with its default (sealed and reserved out)",
            split="read from the file of the single split",
            adaptation="the __pre of the runs of the training boots",
            calibration="the baselines of the training boots, orphans included",
            evaluation="the __test of the runs of the validation boots, plus their baselines as negative controls",
            test="no session read",
            segment="i0 = first_window_id + floor(start_seconds/10), "
                     "i1 = first_window_id + ceil(end_seconds/10)",
            scale=f"median and MAD per metric on the first {SCALE_REF_WINDOWS} windows of every session, applied to the "
                  "whole session",
        ),
        split=dict(file=str(split_file),
                       sha256=hashlib.sha256(raw).hexdigest(), **sets),
        n_boots=len(bench.accensioni),
        excluded_boots=[dict(boot=n, set=e, blocks=list(b))
                            for n, e, b in bench.escluse],
        orphan_boots=[a.nome for a in bench.accensioni if a.orfana],
        training_folds=[a.nome for a in bench.accensioni if a.nome in from_pre],
        calibration_folds=[a.nome for a in bench.accensioni if a.nome in from_base],
        evaluation_folds=[a.nome for a in bench.accensioni if a.nome in val],
        test_folds_not_read=[a.nome for a in bench.accensioni if a.nome in test],
        training_sessions=adaptation,
        training_reasons={s: "pre onset" for s in adaptation},
        calibration_sessions=calibration,
        evaluated_runs=evaluated_runs,
        evaluated_baselines=evaluated_bases,
        judged_sessions=judged,
        boot_of=boot_of,
        metrics=list(BENCH_METRICS),
        removed_metrics=list(FORBIDDEN),
        scale_reference_windows=SCALE_REF_WINDOWS,
        instants={a.nome: a.istante for a in bench.accensioni},
        **meter_extra,
    )


def plan_trace(p: dict) -> dict:
    """SCREENING of 21 October: the part of the plan that also goes into the pkl.

    The worker reads the pkl and not the composition: to be able to say which
    sessions it used to adapt and to calibrate and which runs and baselines it
    judged, with the exact names of sessions/ and with their boot, the lists
    must travel with the bench.
    """
    keys = ("mode", "dataset", "split", "training_sessions",
            "calibration_sessions", "evaluated_runs", "evaluated_baselines",
            "judged_sessions", "boot_of", "metrics",
            "removed_metrics", "scale_reference_windows")
    # with the meter, the calibration pool and the edges travel with the bench too
    keys += tuple(k for k in ("meter", "edges", "calibration_pool_runs", "calibration_pool_sessions")
                  if k in p)
    return {k: p[k] for k in keys}


# --------------------------------------------------------------------- build
def segment(v: dict) -> tuple[int, int]:
    fw = int(v["first_window_id"])
    return (fw + math.floor(v["start_seconds"] / 10),
            fw + math.ceil(v["end_seconds"] / 10))


def build(ds: Path, out_pkl: Path, p: dict, *,
          metrics: list[str] | None = None,
          scale_ref: int | None = None,
          trace: dict | None = None,
          meter: str | None = None) -> dict:
    """The tensors of the bench, in the two representations, saved in out_pkl.

    SCREENING of 21 October, three new arguments, off by default: without
    them, the bench comes out like the one of 17 October. `metrics` replaces
    METRICS (the screening passes BENCH_METRICS, the same for the three sets),
    `scale_ref` reaches Dataset3.prepare, and `trace` turns on the screening
    mode: the trace goes into the pkl with the scale windows and the node
    counters, and a listed session that cannot be read stops the build instead
    of ending up among the failed cells, because the trace must say exactly
    what is in the bench.

    23 October: `meter` (off by default) removes the edges of every session and
    adds the calibration pool set and the "metro" key, see the module docstring. Without
    it, the calls to prepare are the ones of before.
    """
    if meter is not None and trace is None:
        raise SystemExit("--meter is valid only with --split")
    # 23 October: edges argument per session type; empty without meter, so
    # prepare receives exactly the arguments of before
    b_sess = {} if meter is None else {"edges": "min_and_max"}
    b_pre = {} if meter is None else {"edges": "min_only"}
    man = json.load(open(ds / "manifest.json"))["runs"]
    S = ds / "sessions"
    d3 = Dataset3(METRICS if metrics is None else list(metrics))
    out: dict = {}
    failed: list[str] = []
    stats: dict = {}
    # SCREENING of 21 October: per representation and per session, the windows
    # on which the scale was estimated and the nodes seen and entered. It stays
    # empty without a trace, and then prepare receives the same arguments as
    # before.
    diag: dict[str, dict[str, dict]] = {}

    def _dg(rep: str, name: str) -> dict | None:
        if trace is None:
            return None
        return diag.setdefault(rep, {}).setdefault(name, {})

    def _entered(dg: dict | None, new: list) -> None:
        if dg is not None:
            dg["nodes_entered"] = len({c.node for c in new})
            dg["samples"] = len(new)

    for rep in ("raw", "peer_relative"):
        t_rep = time.time()
        tr = []
        for name in p["training_sessions"]:
            c = csvs(S / name)
            if not c:
                failed.append(f"{rep}/train/{name}: no aggregated*.csv")
                continue
            dg = _dg(rep, name)
            try:
                new = d3.prepare(c, f"train:{name}", representation=rep,
                                 scale_ref=scale_ref, diagnostics=dg, **b_pre)
                _entered(dg, new)
                tr += new
            except Exception as e:                                # noqa: BLE001
                failed.append(f"{rep}/train/{name}: {e}")
        cal = []
        for name in p["calibration_sessions"]:
            c = csvs(S / name)
            if not c:
                failed.append(f"{rep}/cal/{name}: no aggregated*.csv")
                continue
            dg = _dg(rep, name)
            try:
                new = d3.prepare(c, f"cal:{name}", representation=rep,
                                 scale_ref=scale_ref, diagnostics=dg, **b_sess)
                _entered(dg, new)
                cal += new
            except Exception as e:                                # noqa: BLE001
                failed.append(f"{rep}/cal/{name}: {e}")
        ev = []
        # Evening of 4 November (P1 of the Slow Drift): with
        # p["judged_scale"] = {run: session} the judged __test is scaled on
        # the given session (the baseline of the P1 meta) instead of on its own
        # first scale_ref windows; training and calibration as before. Without
        # the key, nothing changes.
        judged_scale = p.get("judged_scale") or {}
        for k in p["evaluated_runs"]:
            v = man[k]
            c = csvs(S / f"{k}__test")
            if not c:
                failed.append(f"{rep}/eval/{k}: __test session missing")
                continue
            # 4 November (long clean recordings in the launch): the long clean recording has no fault segment,
            # it enters all clean, like a baseline (culprit and interval at the defaults of prepare)
            clean = bool(v.get("long_clean")) and v.get("start_seconds") is None
            i0, i1 = (None, None) if clean else segment(v)
            dg = _dg(rep, f"{k}__test")
            try:
                if k in judged_scale:
                    cb = csvs(S / judged_scale[k])
                    if not cb:
                        # written into the failed cells of the composition, as the launch wrote it
                        raise ValueError(f"scale reference {judged_scale[k]} without aggregated*.csv")
                    new = d3.prepare(c, k, culprit=(None if clean else v.get("target")),
                                     interval=(None if clean else (i0, i1)), representation=rep,
                                     diagnostics=dg, external_scale=d3.scale_of(cb, representation=rep,
                                                                              **b_sess), **b_sess)
                    if dg is not None:
                        dg["scale_from"] = judged_scale[k]
                else:
                    new = d3.prepare(c, k, culprit=(None if clean else v.get("target")),
                                     interval=(None if clean else (i0, i1)), representation=rep,
                                     scale_ref=scale_ref, diagnostics=dg, **b_sess)
                _entered(dg, new)
                ev += new
            except Exception as e:                                # noqa: BLE001
                failed.append(f"{rep}/eval/{k}: {e}")
            if dg is not None and dg.get("scale_windows") and not clean:
                # SCREENING of 21 October: the fault inside the reference of the
                # scale would carry the normalisation onto the judged data
                dg["segment"] = [i0, i1]
                if i0 <= dg["scale_windows"][1]:
                    raise SystemExit(
                        f"{k}: the fault starts at window {i0}, inside "
                        f"the scale windows {dg['scale_windows']}")
        for name in p["evaluated_baselines"]:
            c = csvs(S / name)
            if not c:
                failed.append(f"{rep}/eval/{name}: no aggregated*.csv")
                continue
            dg = _dg(rep, name)
            try:
                new = d3.prepare(c, name, representation=rep,
                                 scale_ref=scale_ref, diagnostics=dg, **b_sess)
                _entered(dg, new)
                ev += new
            except Exception as e:                                # noqa: BLE001
                failed.append(f"{rep}/eval/{name}: {e}")

        # meter mode: the calibration pool, the __test of the fault runs (shams out) of
        # the training boots, prepared like the judged ones
        po = []
        for k in (p.get("calibration_pool_runs") or []) if meter is not None else []:
            v = man[k]
            c = csvs(S / f"{k}__test")
            if not c:
                failed.append(f"{rep}/calibration_pool/{k}: __test session missing")
                continue
            # 4 November (long clean recordings in the launch): the long clean recording has no fault segment,
            # it enters all clean, like a baseline (culprit and interval at the defaults of prepare)
            clean = bool(v.get("long_clean")) and v.get("start_seconds") is None
            i0, i1 = (None, None) if clean else segment(v)
            dg = _dg(rep, f"{k}__test")
            try:
                new = d3.prepare(c, k, culprit=(None if clean else v.get("target")),
                                 interval=(None if clean else (i0, i1)), representation=rep,
                                 scale_ref=scale_ref, diagnostics=dg, **b_sess)
                _entered(dg, new)
                po += new
            except Exception as e:                                # noqa: BLE001
                failed.append(f"{rep}/calibration_pool/{k}: {e}")
            if dg is not None and dg.get("scale_windows") and not clean:
                dg["segment"] = [i0, i1]
                if i0 <= dg["scale_windows"][1]:
                    raise SystemExit(
                        f"{k} (calibration pool): the fault starts at window {i0}, "
                        f"inside the scale windows {dg['scale_windows']}")

        out[rep] = dict(train=tr, cal=cal, eval=ev)
        if meter is not None:
            out[rep]["calibration_pool"] = po
            out[rep]["meter"] = _bench_meter(ds, p, man, meter, d3)
        stats[rep] = dict(
            training_samples=len(tr), calibration_samples=len(cal),
            evaluation_samples=len(ev), positives=int(sum(c.y for c in ev)),
            training_nodes=len({c.node for c in tr}),
            evaluation_nodes=len({c.node for c in ev}),
            evaluated_runs_with_positives=len({c.run for c in ev if c.y}),
            seconds=round(time.time() - t_rep, 1),
        )
        if meter is not None:
            # the counters of the calibration pool, only with the meter
            stats[rep].update(
                calibration_pool_samples=len(po), calibration_pool_positives=int(sum(c.y for c in po)),
                calibration_pool_runs=len({c.run for c in po}),
                calibration_pool_nodes=len({c.node for c in po}))
        s = stats[rep]
        print(f"  {rep:8s} training {s['training_samples']:7d} | "
              f"calibration {s['calibration_samples']:6d} | "
              f"evaluation {s['evaluation_samples']:7d} | "
              f"positives {s['positives']:6d} | "
              f"nodes tr {s['training_nodes']:4d} ev {s['evaluation_nodes']:4d} | "
              f"{s['seconds']:.1f} s")

        if meter is not None:
            print(f"  {rep:8s} calibration pool {stats[rep]['calibration_pool_samples']:7d} "
                  f"samples on {stats[rep]['calibration_pool_runs']} runs, positives "
                  f"{stats[rep]['calibration_pool_positives']}")

    if trace is not None:
        # SCREENING of 21 October: the trace next to the two representations
        out["trace"] = _complete_trace(trace, p, diag, failed)
        stats["counters"] = out["trace"]["counters"]
        stats["metrics_without_reference"] = \
            out["trace"]["metrics_without_reference"]

    out_pkl.parent.mkdir(parents=True, exist_ok=True)
    with open(out_pkl, "wb") as fh:
        pickle.dump(out, fh)
    stats["failed_cells"] = failed
    return stats


def _bench_meter(ds: Path, p: dict, man: dict, meter: str, d3) -> dict:
    """23 October: the role of every sample key, for evaluate_slow_drift.evaluate.

    evaluate receives bench[rep] and not the trace: to be able to reject a run
    that is neither in the calibration pool nor judged (contract, point 2) the role and the boot
    must sit next to the samples.
    """
    # the calibration baselines too (the cal set, samples with the "cal:" prefix) have a role, "calibration_pool_baseline":
    # the meter scores them
    # as out-of-sample clean data, with the ECDF leaving them out
    role = {**{b: "negative" for b in p["evaluated_baselines"]},
            **{b: "calibration_pool_baseline" for b in p["calibration_sessions"]},
            **{k: "judged" for k in p["evaluated_runs"]},
            **{k: "calibration_pool" for k in p.get("calibration_pool_runs") or []}}
    if len(role) != (len(p["evaluated_baselines"]) + len(p["evaluated_runs"])
                     + len(p["calibration_sessions"])
                     + len(p.get("calibration_pool_runs") or [])):
        raise SystemExit("a run is in two roles of the meter")
    div = p["split"]
    return dict(
        version=meter, dataset=ds.name, stride=int(d3.stride), w=int(d3.w),
        role_of=role,
        boot_of={k: p["boot_of"][k] for k in role},
        training_folds=list(div["training"]),
        judged_folds=list(div["validation"]),
        fold_test=list(div["test"]),
        first_window_id={k: int(man[k]["first_window_id"]) for k in role
                         if k in man},
        n_pre_windows={k: man[k].get("n_pre_windows") for k in role if k in man},
        edges=p.get("edges"))


def _complete_trace(trace: dict, p: dict, diag: dict, failed: list) -> dict:
    """SCREENING of 21 October: the trace of the pkl, with what every session saw.

    It stops if a listed session was not read, or if the two representations
    saw different windows: in both cases the trace would say one thing and the
    bench would contain another.

    The counters are the ones the Slow Drift checks of conditions.py ask for
    (nodes_entered and nodes_seen) counted per (session, node) pair, per set: a
    node enters only with at least MIN_NODE_WINDOWS windows of life, and on a
    short session many do not enter.
    """
    from ros2_anomaly.detectors.slow_drift.bench import MIN_NODE_WINDOWS  # noqa: PLC0415

    if failed:
        raise SystemExit("sessions of the trace not read, bench not written: "
                         + "; ".join(failed))
    g, q = diag.get("raw", {}), diag.get("peer_relative", {})
    different = sorted(n for n in set(g) | set(q)
                       if (g.get(n) or {}).get("scale_windows")
                       != (q.get(n) or {}).get("scale_windows"))
    if different:
        raise SystemExit(f"scale windows differ between raw and peer_relative: {different}")
    set_of = {**{s: "adaptation" for s in p["training_sessions"]},
              **{s: "calibration" for s in p["calibration_sessions"]},
              **{s: "judgement" for s in p["judged_sessions"].values()},
              # the __test of the calibration pool, only with the meter
              **{s: "calibration_pool" for s in (p.get("calibration_pool_sessions") or {}).values()}}
    if set(set_of) != set(q):
        raise SystemExit("sessions of the trace and sessions read do not coincide: "
                         f"{sorted(set(set_of) ^ set(q))}")
    counters: dict[str, dict] = {}
    for name, dg in q.items():
        c = counters.setdefault(set_of[name], dict(
            sessions=0, sessions_without_samples=0, nodes_seen=0,
            nodes_entered=0, min_windows_per_node=MIN_NODE_WINDOWS))
        c["sessions"] += 1
        c["sessions_without_samples"] += int(dg["samples"] == 0)
        c["nodes_seen"] += dg["nodes_seen"]
        c["nodes_entered"] += dg["nodes_entered"]
    out = dict(trace)
    out["scale_windows"] = {n: dg["scale_windows"] for n, dg in q.items()}
    out["segments"] = {n: dg["segment"] for n, dg in q.items()
                       if "segment" in dg}
    out["metrics_without_reference"] = {
        n: dg["metrics_without_reference"] for n, dg in q.items()
        if dg["metrics_without_reference"]}
    out["counters"] = counters
    if p.get("meter"):
        # 23 October: the original w0 and the removed window_ids of every session
        out["removed_edges"] = {n: dict(w0_original=dg.get("w0_original"),
                                      w1_original=dg.get("w1_original"),
                                      window_id_removed=dg.get("window_id_removed"))
                              for n, dg in q.items()}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--plan-only", dest="plan_only", action="store_true")
    # with --split the bench is composed from the single split, without io_write_kbs and with the scale on the
    # first SCALE_REF_WINDOWS windows (see the docstring)
    ap.add_argument("--split", dest="split_file", default=None,
                    help="file of the single split")
    # the meter mode, off by default (see the docstring)
    ap.add_argument("--meter", dest="meter", default=None, choices=["v2"],
                    help="removes the edges and adds the calibration pool set; only with "
                         "--split, and --out must end in __meter_<v>.pkl")
    a = ap.parse_args()
    if a.meter is not None:
        if not a.split_file:
            raise SystemExit("--meter is valid only with --split")
        if not a.out.endswith(f"__meter_{a.meter}.pkl"):
            raise SystemExit(f"--out {a.out}: with the meter the bench is called "
                             f"bench_<dataset>__meter_{a.meter}.pkl")
    if list(METRICS) != EXPECTED_METRICS:
        raise SystemExit("repository METRICS differ from the expected order: "
                         f"{list(METRICS)}")
    ds = Path(a.dataset)
    out = Path(a.out)
    t0 = time.time()
    kwargs: dict = {}
    if a.split_file:
        # strict check on the reduced list too, and on the column that
        # DevPublications reads: pub_count must stay metric 4
        from ros2_anomaly.detectors.slow_drift.models import DevPublications  # noqa: PLC0415
        if BENCH_METRICS != [m for m in EXPECTED_METRICS if m not in FORBIDDEN] \
                or BENCH_METRICS.index("pub_count") != DevPublications.PUB_COUNT_INDEX:
            raise SystemExit(f"BENCH_METRICS out of the expected order: {BENCH_METRICS}")
        p = plan_from_split(ds, Path(a.split_file), meter=a.meter)
        kwargs = dict(metrics=BENCH_METRICS, scale_ref=SCALE_REF_WINDOWS,
                      trace=plan_trace(p))
        if a.meter is not None:
            kwargs["meter"] = a.meter
    else:
        p = plan(ds)
    print(f"== {ds.name}")
    print(f"   boots {p['n_boots']}  "
          f"training {len(p['training_folds'])}  "
          f"calibration {len(p['calibration_folds'])}  "
          f"evaluation {len(p['evaluation_folds'])}  "
          f"orphans {len(p['orphan_boots'])}")
    print(f"   training sessions {len(p['training_sessions'])}  "
          f"calibration sessions {len(p['calibration_sessions'])}  "
          f"evaluated runs {len(p['evaluated_runs'])}  "
          f"control baselines {len(p['evaluated_baselines'])}")
    if p.get("meter"):
        print(f"   meter {p['meter']}: runs in the calibration pool {len(p['calibration_pool_runs'])}")
    if a.plan_only:
        print(json.dumps(p, indent=1, default=str))
        return 0
    st = build(ds, out, p, **kwargs)
    size = out.stat().st_size
    st["file"] = str(out)
    st["byte"] = size
    st["total_seconds"] = round(time.time() - t0, 1)
    comp = out.with_name(out.stem + "_composition.json")
    comp.write_text(json.dumps({"plan": p, "statistics": st}, indent=1,
                               default=str))
    print(f"  saved {out}  {size/1e6:.1f} MB  in {st['total_seconds']:.1f} s")
    print(f"  composition in {comp}")
    if st["failed_cells"]:
        print(f"  ! failed cells: {len(st['failed_cells'])}")
        for r in st["failed_cells"]:
            print(f"    {r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
