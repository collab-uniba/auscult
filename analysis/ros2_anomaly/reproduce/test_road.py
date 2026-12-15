"""The test road built from the published data: the recordings of the sealed boots and of the division test in the
format of the bench files, for the frozen shortlists judged by reproduce/test_boots.py.

The road is made of the runs on which no model was fitted and no threshold calibrated: the runs of the boots that the boot perimeter puts among the
sealed ones (group S) or in the test of the division (group D), inside the per-machine launch datasets built from the
deposit. To try the code without them a development fold plays the road (`trial_runs`): its boots are split in turn
between the two groups, so the road has the same shape, and every recording must then be the one of the development
bench data, field by field.

For every run of the road the builder writes what the judge needs and never shows to a method:

  truth      from the manifest of the dataset: the class of the fault type (the launch meter), the fault interval,
             the near death of a saturation, the length of the prologue, the long clean runs; the culprit set of the
             shared attributor (evaluation.attribution.culprits) and, for a saturation, the answer of the shared
             attributor of the saturations at every window (with the fallback cores of the machine);
  changes    the regime changes of the __test session with the two rules of alarms/regime_change.py: the reference of
             the Step method (24 windows), which rebases the scores and tells the gate a declared change, and the
             reference of the launch (ceil(0.6 n_pre_windows)), which goes with the first reference protocol;
  recordings bench.recordings_from_scores on the score file of each configuration and machine (the moving reference
             of 24 windows, moving_reference.py with the road runs added), the reference rows never judged;
  the check  the random check on the alive nodes of the configuration of the random check, in its two forms;
  P0         with score files of an entry on the first reference protocol (the entry of the Slow Drift, time to
             exhaustion; the simple detector of the Slow Drift), its recordings with the first rows in sample of the
             launch meter (event_metrics.in_sample_windows), the regime changes of the launch rule, and without node
             scores (as in the development bench data of the Slow Drift: the node of a saturation comes from the
             attributor of the saturations);
  detectors  with the deposit and the two detectors of the Broken Correlation (frozen on all the development boots by
             the correlation stage), their scores on the sessions of the road, on the rows of the road file of a lane of
             the class.

Outputs (a new folder): scores/<entry key>.pkl (one per configuration, the random check as random__moving24__<form>.pkl,
an entry on the first protocol as <key>__P0.pkl), runs.json ({run: [boot, machine, group]}, what test_boots reads),
truth.json (with the target nodes and the first window of every run, as reproduce/which_node.read_truth reads them),
changes.csv and outcome.json (counts, runs left out with their reason, the configurations and the score files with their
sha256).

    python -m ros2_anomaly.reproduce.test_road runs --datasets ROOT (--perimeter FILE | --trial-fold K) --out runs.json
    python -m ros2_anomaly.reproduce.test_road build --datasets ROOT --runs runs.json --scores OUTCOME_DIR [...]
        [--p0 CONFIGURATION=FILE[,FILE...]] [--deposit DEPOSIT --topic-graph DIR --learned-pairs DIR] [--trial-fold K]
        [--development BENCH_DATA] --out ROAD
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ros2_anomaly.alarms import bench as B
from ros2_anomaly.alarms import regime_change as RC

MACHINES = B.MACHINES
GROUP_OF_ROLE = {"sealed": "S", "division_test": "D"}
TRIAL_GROUPS = ("S", "D")                       # a development fold as the road: its boots in turn on S and D
CLASS_OF = {"Step": "step", "Broken Correlation": "broken_correlation", "Slow Drift": "slow_drift"}
# The arm of a culprit set as the bench files name it: the shared attributor calls a target that is not a node of the
# stack a dummy node, the bench files a probe.
ARM_OF_CULPRITS = {"dummy_node": "probe"}
# The configurations of the shortlists whose moving-reference model writes its scores under another name (the names of
# the bench script).
SCORE_NAME_OF = {"peer_median_difference_narrow": "J1a_narrow", "peer_median_shrunk_regression_narrow": "J1b_narrow"}
CHECK_CONFIGURATION = "ridge_cost_on_work_top5"   # the random check uses the alive nodes of this configuration
SIMPLE_CONFIGURATION = "mahalanobis_node_plain"   # the simple detector of the comparison rows (simple_rows.py)
STEP_REFERENCE = "moving24"
CHANGE_COLUMNS = {"moving24": "change_window_moving24", "launch": "change_window_launch"}
# The two detectors of the Broken Correlation score the road from the sessions; their bench files take the rows, the
# truth and the regime changes of the road file of an entry of the lane of the Broken Correlation (the same rows as the
# development bench files of the two detectors).
DETECTORS = {"topic_graph_relations": "topic_graph", "learned_column_pairs": "learned_pairs"}
DETECTOR_TEMPLATE = "mahalanobis_node_ledoit_wolf#1363511968"


# ====================================================================== the runs of the road
def _folds_and_manifest(folder: Path):
    folder = Path(folder)
    return json.loads((folder / "folds.json").read_text()), json.loads((folder / "manifest.json").read_text())["runs"]


def _block(run: str):
    m = re.search(r"block(\d+)", run)
    return int(m.group(1)) if m else None


def held_out_runs(folder: Path, machine: str, perimeter: dict) -> tuple[dict, dict]:
    """({run: (boot, machine, group)}, {run: reason}) of the sealed boots (S) and of the division test (D) of one
    per-machine dataset: the runs of folds.json of those boots whose block the perimeter lists, without the shams. Only
    names are read (folds.json, the perimeter, the sham and machine fields of the manifest)."""
    from ros2_anomaly.reproduce.launch_shortlist import held_out_boots
    folds, man = _folds_and_manifest(folder)
    kept, out = {}, {}
    groups = held_out_boots(perimeter).get(machine, {})
    for g in ("S", "D"):
        for boot, blocks in sorted(groups.get(g, {}).items()):
            for run in sorted(folds.get(boot, ())):
                b = _block(run)
                if b not in blocks:
                    out[run] = f"block {b} not among the {g} blocks of the boot {boot}"
                    continue
                mr = man.get(run) or {}
                if mr.get("sham"):
                    out[run] = "sham"
                    continue
                if mr.get("machine") not in (None, "", machine):
                    raise SystemExit(f"{run}: machine {mr.get('machine')} in the manifest, {machine} in the perimeter")
                kept[run] = (boot, machine, g)
    return kept, out


def development_runs(folder: Path, machine: str, assignment: dict) -> dict:
    """{run: (boot, machine, fold)} of the development runs of one per-machine dataset, with the rule of the launch
    (protocol.launch_development, without the registry): a block among the forbidden lists, a boot outside the
    assignment, a block that is not a development block of its boot and the shams stay out."""
    folds, man = _folds_and_manifest(folder)
    forbidden = {int(b) for v in assignment["forbidden"].values() for b in v["blocks"]}
    d = assignment["machines"].get(machine, {})
    out = {}
    for boot, runs in folds.items():
        if boot not in d.get("fold", {}):
            continue
        blocks = {int(b) for b in d["blocks"][boot]}
        for run in runs:
            b = _block(run)
            if b is None or b in forbidden or b not in blocks or (man.get(run) or {}).get("sham"):
                continue
            out[run] = (boot, machine, int(d["fold"][boot]))
    return dict(sorted(out.items()))


def trial_runs(folder: Path, machine: str, assignment: dict, fold: int) -> dict:
    """A development fold as the road: {run: (boot, machine, group)}, the boots of the fold in name order alternately
    on S and D."""
    dev = development_runs(folder, machine, assignment)
    boots = sorted({b for b, _m, f in dev.values() if f == fold})
    group = {b: TRIAL_GROUPS[i % 2] for i, b in enumerate(boots)}
    return {r: (b, m, group[b]) for r, (b, m, f) in dev.items() if f == fold}


# ====================================================================== the truth of a run
def run_truth(run: str, folder: Path, machine: str, fold: int) -> B.RunTruth:
    """The truth of one run of the road from the manifest of its dataset and the shared attributor."""
    return truth_and_targets(run, folder, machine, fold)[0]


def truth_and_targets(run: str, folder: Path, machine: str, fold: int) -> tuple[B.RunTruth, dict]:
    """(the truth of the run, {injected_nodes, first_window_id}: the target nodes of the injection and the first window
    of the __test, which the reading of the node at the catch needs, reproduce/which_node.py)."""
    from ros2_anomaly.evaluation import attribution as ATT
    from ros2_anomaly.evaluation import event_metrics as EM
    folder = Path(folder).resolve()
    mr = json.loads((folder / "manifest.json").read_text())["runs"][run]
    if mr.get("sham"):
        raise ValueError(f"{run}: a sham on the road")
    if mr.get("machine") not in (None, "", machine):
        raise SystemExit(f"{run}: machine {mr.get('machine')} in the manifest, {machine} on the road")
    run_type = mr["anomaly_type"]
    long_clean = bool(mr.get("long_clean")) or "long_clean" in run
    n_pre = int(mr["n_pre_windows"])
    if long_clean:
        return (B.RunTruth(run=run, machine=machine, fold=fold, fault_class=None, run_type=run_type, long_clean=True,
                           n_pre_windows=n_pre, start_s=math.nan, end_s=math.nan, near_death_s=math.nan),
                dict(injected_nodes=[], first_window_id=int(mr.get("first_window_id", 0))))
    near = mr.get("t_near_death")
    culprits = ATT.culprits(run, folder)
    if culprits is None:
        raise ValueError(f"{run}: no culprit set (a sham)")
    if culprits == ATT.OUT_OF_GRAPH:
        arm, process, first, names = "shadow", (), int(mr.get("first_window_id", 0)), []
    else:
        arm = ARM_OF_CULPRITS.get(culprits["arm"], culprits["arm"])
        process, first = tuple(sorted(culprits["process"])), int(culprits["first_window_id"])
        names = sorted(culprits["names"])
    right = None
    if run_type in EM.SATURATION:
        d = ATT.run_csv(run, folder)
        n_cores = ATT.FALLBACK_CORES[machine]
        last = int(d["window_id"].max()) - first
        right = {}
        for w in range(0, last + 1):
            o = ATT.saturation_attributor(d, w + first, n_cores, ATT.KAPPA, culprits)
            c = o.get("sat_correct")
            right[w] = bool(c) if c is not None and c == c else False
    return (B.RunTruth(run=run, machine=machine, fold=fold, fault_class=CLASS_OF[EM.fault_class(run_type)],
                       run_type=run_type, long_clean=False, n_pre_windows=n_pre, start_s=float(mr["start_seconds"]),
                       end_s=float(mr["end_seconds"]), near_death_s=float(near) if near is not None else math.nan,
                       arm=arm, culprit_process=process, saturation_right=right),
            dict(injected_nodes=names, first_window_id=first))


# ====================================================================== the regime changes
def change_rows(folder: Path, runs) -> pd.DataFrame:
    """The regime changes of the given runs of one dataset with the two rules: the reference of the Step method and the
    reference of the launch (regime_change.change_row on the counts of the __test session)."""
    folder = Path(folder)
    man = json.loads((folder / "manifest.json").read_text())["runs"]
    rows = []
    for run in sorted(runs):
        entry = man[run]
        counts = RC.read_counts(folder / "sessions" / (entry.get("test_session") or f"{run}__test"))
        a = RC.change_row(counts, run, entry, RC.REFERENCE_WINDOWS)
        b = RC.change_row(counts, run, entry, RC.launch_reference_windows(int(entry["n_pre_windows"])))
        row = dict(run=run, change_window_moving24=a["change_window"], node_moving24=a["node"],
                   count_moving24=a["count"], where_moving24=a["where"], change_window_launch=b["change_window"], node_launch=b["node"],
                   count_launch=b["count"], ratio_launch=b["ratio"], where_launch=b["where"])
        rows.append(row)
    return pd.DataFrame(rows)


# ====================================================================== the recordings
def score_groups(path: Path) -> tuple[list, dict]:
    """The (run, role) groups of a score file without the rows of the baseline of the block, each with its rows in
    window order, and the info of the file."""
    from ros2_anomaly.alarms import moving_reference as MR
    K = MR.SCORE_FILE_KEYS
    with np.load(path, allow_pickle=False) as z:
        info = json.loads(str(z[K["info"]]))
        run = z[K["run"]].astype(str)
        role = z[K["role"]].astype(str)
        wid = z[K["window_id"]].astype(np.int64)
        s = z[K["score"]].astype(float)
        names = [str(n) for n in z[K["nodes"]]] if K["nodes"] in z.files else None
        M = z[K["node_score"]] if K["node_score"] in z.files else None
    out = []
    keep = ~np.char.endswith(role, MR.BASE_ROLE_SUFFIX)
    for r in sorted(set(run[keep])):
        for ro in sorted(set(role[keep & (run == r)])):
            sel = np.flatnonzero((run == r) & (role == ro))
            sel = sel[np.argsort(wid[sel], kind="stable")]
            out.append(MR.RunScores(run=r, role=ro, window_id=wid[sel], score=s[sel],
                                    node_names=tuple(names) if names is not None else None,
                                    node_score=M[sel] if M is not None else None))
    return out, info


def road_recordings(files: dict, truth: dict, changes: dict, runs: dict, first_row) -> tuple[dict, dict, list]:
    """{run: recording} of the road from the score files of one configuration ({machine: file}), the boot of each run
    from runs.json; (recordings, meta, the runs without rows)."""
    recordings, meta = {}, None
    for machine in MACHINES:
        if machine not in files:
            continue
        groups, info = score_groups(files[machine])
        wanted = {r: ("judged",) for r, v in runs.items() if v[1] == machine and r in truth}
        got, _outside, me = B.recordings_from_scores(groups, info, truth, changes, wanted, first_row,
                                                     {r: runs[r][0] for r in wanted})
        if meta is not None and me["attribution"] != meta["attribution"]:
            raise ValueError("attribution differs between the score files of one configuration")
        meta = meta or me
        recordings.update(got)
    missing = sorted(r for r in truth if r not in recordings and runs[r][1] in files)
    return recordings, meta, missing


def road_document(configuration: str, reference: str, recordings: dict, meta: dict, runs: dict, changes: dict) -> dict:
    keys = list(recordings)
    machines = [m for m in MACHINES if any(runs[r][1] == m for r in keys)]
    return dict(configuration=configuration, reference=reference, machines=machines,
                meta=meta, recordings=recordings, groups={r: runs[r][2] for r in keys},
                regime_changes={r: c for r, c in changes.items() if r in recordings})


def p0_first_row(info: dict, role: str, n_pre: int) -> int:
    from ros2_anomaly.evaluation.event_metrics import in_sample_windows
    return int(in_sample_windows(info, role, n_pre))


# ====================================================================== the two detectors of the Broken Correlation
def _session(datasets: Path, run: str, machine: str) -> Path:
    man = json.loads((Path(datasets) / machine / "manifest.json").read_text())["runs"][run]
    return Path(datasets) / machine / "sessions" / (man.get("test_session") or f"{run}__test")


def graph_file(deposit: Path, machine: str, run: str) -> Path:
    """The graph snapshot of a run in the deposit: graphs/<machine>/<block>/<run folder>/graph.json; for a long clean
    run the baseline of its block."""
    block, tail = run.split("__", 1)
    return Path(deposit) / "graphs" / machine / block / ("00_baseline" if tail == "long_clean" else tail) / "graph.json"


def topic_graph_scores(runs: dict, truth: dict, datasets: Path, relations: dict, scales: dict, deposit: Path) -> dict:
    """{run: (windows, nodes, window score, node scores)} of the road with the topic-graph relations and scales given
    (those frozen on all the development boots; on a trial fold those that did not see it), the graph of each run from
    the deposit."""
    from types import SimpleNamespace
    from ros2_anomaly.reproduce import correlation as RCO
    recordings = {}
    for run, (_boot, machine, _g) in sorted(runs.items()):
        t = truth[run]
        row = SimpleNamespace(run=run, machine=machine, fold=t.fold, role="development", long_clean=t.long_clean,
                              fault_start_s=t.start_s)
        folder = _session(datasets, run, machine)
        graph = RCO.read_graph(graph_file(deposit, machine, run))
        recordings[run] = RCO.topic_graph_recording(row, RCO.read_session(folder), graph)
    return RCO.topic_graph_road_scores(recordings, relations, scales)


def learned_pairs_scores(runs: dict, datasets: Path, frozen: dict) -> dict:
    """{run: (windows, nodes, window score, node scores)} of the road with the learned pairs of each machine; the cube of
    a run of the road has no training masks (they serve only to learn)."""
    from ros2_anomaly.reproduce import correlation as RCO
    cubes = {run: RCO.learned_pairs_cube(RCO.read_session(_session(datasets, run, m)), None)
             for run, (_b, m, _g) in sorted(runs.items())}
    return RCO.learned_pairs_road_scores(cubes, {r: v[1] for r, v in runs.items()}, frozen)


def detector_culprits(truth: dict) -> dict:
    """{run: culprit nodes} of the two detectors: the culprit process, none for a shadow saturation or a long clean run."""
    return {r: (set() if t.long_clean or t.arm == "shadow" else set(t.culprit_process)) for r, t in truth.items()}


def detector_files(out: Path, runs: dict, truth: dict, datasets: Path, topic_graph=None, learned_pairs=None,
                   deposit: Path | None = None) -> dict:
    """The road files of the two detectors, next to the road file of DETECTOR_TEMPLATE. topic_graph: (relations,
    scales); learned_pairs: {machine: frozen learned pairs}."""
    from ros2_anomaly.reproduce import correlation as RCO
    key = B.Entry(name="", fault_class="broken_correlation", configuration=DETECTOR_TEMPLATE, rule="S", reference=STEP_REFERENCE).key
    template = B.read_bench_file(Path(out) / "scores" / f"{key}.pkl")
    culprits = detector_culprits(truth)
    done = {}
    for conf, arm in DETECTORS.items():
        if arm == "topic_graph" and topic_graph is not None:
            if deposit is None:
                raise ValueError("the topic-graph detector needs the deposit (the graph of every run)")
            sc = topic_graph_scores({r: runs[r] for r in template["recordings"]}, truth, datasets, *topic_graph, deposit)
        elif arm == "learned_pairs" and learned_pairs is not None:
            sc = learned_pairs_scores({r: runs[r] for r in template["recordings"]}, datasets, learned_pairs)
        else:
            continue
        doc = RCO.road_bench_file(template, sc, culprits, conf, arm)
        e = B.Entry(name="", fault_class="broken_correlation", configuration=conf, rule="S", reference=STEP_REFERENCE)
        B.write_bench_file(doc, Path(out) / "scores" / f"{e.key}.pkl")
        done[conf] = len(doc["recordings"])
    return done


def read_detectors(topic_graph: Path | None, learned_pairs: Path | None, fold_set=None):
    """The frozen detectors from the folders written by the correlation stage: <topic_graph>/frozen/topic_graph_relations.pkl
    and topic_graph_scales.pkl, <learned_pairs>/frozen/learned_pairs_<machine>.pkl; with fold_set, the relations and
    scales of that fold set (<topic_graph>/topic_graph/relations.pkl and scales.pkl), for a trial fold."""
    import pickle
    tg = lp = None
    if topic_graph is not None:
        d = Path(topic_graph)
        if fold_set is None:
            tg = tuple(pickle.loads((d / "frozen" / f"topic_graph_{x}.pkl").read_bytes()) for x in ("relations", "scales"))
        else:
            tg = tuple(pickle.loads((d / "topic_graph" / f"{x}.pkl").read_bytes())[tuple(fold_set)] for x in ("relations", "scales"))
    if learned_pairs is not None:
        lp = {m: pickle.loads((Path(learned_pairs) / "frozen" / f"learned_pairs_{m}.pkl").read_bytes()) for m in MACHINES}
    return tg, lp


# ====================================================================== the score files
def score_files_of(outcome_folders) -> dict:
    """{configuration: {machine: score file}} from the outcome.json of the moving-reference runs."""
    out = {}
    for folder in outcome_folders:
        for f in sorted(Path(folder).glob("**/outcome.json")):
            doc = json.loads(f.read_text())
            ds = Path(str(doc.get("dataset", ""))).name
            if ds not in MACHINES:
                continue
            for m in (doc.get("models") or {}).values():
                if Path(m["file"]).is_file():
                    have = out.setdefault(m["configuration"], {})
                    if ds in have and Path(have[ds]) != Path(m["file"]):
                        raise ValueError(f"{m['configuration']} on {ds}: two score files")
                    have[ds] = Path(m["file"])
    return out


def shortlist_configurations(configs: Path) -> list[tuple[str, str]]:
    """(class, configuration) of the entries on the moving reference of the Step and of the Broken Correlation."""
    import yaml
    step = yaml.safe_load((Path(configs) / "step_shortlist.yaml").read_text())["entries"]
    corr = yaml.safe_load((Path(configs) / "correlation_shortlist.yaml").read_text())["entries"]
    out = [("step", x["configuration"]) for x in step] + [("step", SIMPLE_CONFIGURATION)]
    out += [("broken_correlation", x["configuration"]) for x in corr if x.get("source") == "moving_lane"]
    return out


def _sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ====================================================================== the whole road
def build(datasets: Path, runs: dict, outcome_folders, out: Path, configs: Path, trial_fold: int | None = None,
          p0_files: dict | None = None, development: Path | None = None, topic_graph=None, learned_pairs=None,
          deposit: Path | None = None) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    (out / "scores").mkdir()
    datasets = Path(datasets)
    fold = -1 if trial_fold is None else int(trial_fold)
    left_out, truth, targets = {}, {}, {}
    for run, (boot, machine, group) in sorted(runs.items()):
        truth[run], targets[run] = truth_and_targets(run, datasets / machine, machine, fold)
    # the regime changes, both rules
    tables = [change_rows(datasets / m, [r for r, v in runs.items() if v[1] == m]) for m in MACHINES
              if any(v[1] == m for v in runs.values())]
    C = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=["run", *CHANGE_COLUMNS.values()])
    C.to_csv(out / "changes.csv", index=False)
    changes = B.regime_changes(C, C["run"], CHANGE_COLUMNS["moving24"])
    launch_changes = B.regime_changes(C, C["run"], CHANGE_COLUMNS["launch"])
    check = check_changes(datasets, changes, development) if development is not None else None
    files = score_files_of(outcome_folders)
    written = {}
    base = None
    for cls, conf in shortlist_configurations(configs):
        f = files.get(SCORE_NAME_OF.get(conf, conf))
        if not f:
            raise FileNotFoundError(f"{conf}: no score file among the outcome folders")
        machines = sorted({v[1] for v in runs.values()})
        if any(m not in f for m in machines):
            raise FileNotFoundError(f"{conf}: no score file for {[m for m in machines if m not in f]}")
        key = B.Entry(name="", fault_class=cls, configuration=conf, rule="S", reference=STEP_REFERENCE).key
        if key in written:
            continue
        rec, meta, missing = road_recordings(f, truth, changes, runs, B.moving_first_row(B.MOVING_REFERENCES[STEP_REFERENCE]))
        for r in missing:
            left_out.setdefault(r, f"no judged rows in {conf}")
        doc = road_document(conf, STEP_REFERENCE, rec, meta, runs, changes)
        B.write_bench_file(doc, out / "scores" / f"{key}.pkl")
        written[key] = dict(configuration=conf, recordings=len(rec), missing=len(missing),
                            files={m: dict(file=str(p), sha256=_sha256(p)) for m, p in sorted(f.items())})
        if conf == CHECK_CONFIGURATION:
            base = rec
    if base is None:
        raise ValueError(f"the random check needs the configuration {CHECK_CONFIGURATION}")
    for form in B.RANDOM_CHECK_FORMS:
        rec = B.random_check_recordings(base, form=form)
        B.write_bench_file(dict(configuration="random", reference=STEP_REFERENCE, meta=dict(attribution="node"), recordings=rec,
                                groups={r: runs[r][2] for r in base}, regime_changes={r: c for r, c in changes.items() if r in base}),
                           out / "scores" / f"random__{STEP_REFERENCE}__{form}.pkl")
    detectors = detector_files(out, runs, truth, datasets, topic_graph, learned_pairs, deposit) if (topic_graph or learned_pairs) else {}
    p0 = {conf: p0_road(conf, f, truth, launch_changes, runs, out) for conf, f in sorted((p0_files or {}).items())}
    (out / "runs.json").write_text(json.dumps({r: list(v) for r, v in sorted(runs.items())}, indent=1) + "\n")
    (out / "truth.json").write_text(json.dumps({r: _truth_doc(t, targets[r]) for r, t in sorted(truth.items())}, indent=1) + "\n")
    outcome = dict(mode="trial_fold_%d" % trial_fold if trial_fold is not None else "held_out", runs=len(runs),
                   groups={g: sum(1 for v in runs.values() if v[2] == g) for g in ("S", "D")},
                   per_machine={m: sum(1 for v in runs.values() if v[1] == m) for m in MACHINES},
                   changes=dict(moving24=len(changes), launch=len(launch_changes)), changes_check=check,
                   files=written, detectors=detectors, first_protocol=p0, left_out=left_out)
    (out / "outcome.json").write_text(json.dumps(outcome, indent=1, default=str) + "\n")
    return outcome


def p0_road(configuration: str, files, truth: dict, launch_changes: dict, runs: dict, out: Path) -> dict:
    """The road file of an entry on the first reference protocol (the entry of the Slow Drift, the simple detector of
    the Slow Drift: see the module docstring), from one score file on the three machines or one per machine; the node
    scores are dropped, as in the development bench data of the Slow Drift."""
    files = [Path(f) for f in ([files] if isinstance(files, (str, Path)) else files)]
    got, roles, meta = {}, set(), None
    for f in files:
        groups, info = score_groups(f)
        roles |= {(g.run, g.role) for g in groups}
        wanted = {r: ("judged",) for r in truth if r not in got}
        g, _outside, me = B.recordings_from_scores(groups, info, truth, launch_changes, wanted, p0_first_row,
                                                   {r: runs[r][0] for r in wanted})
        if meta is not None and me["attribution"] != meta["attribution"]:
            raise ValueError("attribution differs between the score files of the entry")
        meta = meta or me
        got.update(g)
    for d in got.values():
        d.update(nodes=None, node_scores=None, node_scores_rebased=None, culprit_columns=None, rank_raw=None, rank_rebased=None)
    missing, unexpected = {}, []
    for r in sorted(set(truth) - set(got)):
        if any(x == r for x, _ in roles):
            unexpected.append(r)
        else:
            missing[r] = "no rows in the file of the entry"
    if unexpected:
        raise ValueError(f"{configuration}: {len(unexpected)} runs of the road with rows in the file but none judged")
    key = B.Entry(name="", fault_class="slow_drift", configuration=configuration, rule="S", reference="P0").key
    doc = road_document(configuration, "P0", got, meta, runs, {r: c for r, c in launch_changes.items() if r in got})
    B.write_bench_file(doc, out / "scores" / f"{key}.pkl")
    return dict(files={str(f): _sha256(f) for f in files}, recordings=len(got), missing=missing)


def _truth_doc(t: B.RunTruth, targets: dict) -> dict:
    """One run of truth.json: the fields of the truth, the target nodes and the first window (the shape read by
    reproduce/which_node.read_truth)."""
    d = dict(t.__dict__, **targets)
    d["culprit_process"] = list(d["culprit_process"])
    if d["saturation_right"] is not None:
        d["saturation_right"] = {str(k): v for k, v in d["saturation_right"].items()}
    return {k: (None if isinstance(v, float) and v != v else v) for k, v in d.items()}


def check_changes(datasets: Path, changes_road: dict, development: Path) -> dict:
    """The rule of the Step method on every development run of the bench data must give the change the bench files
    carry (the rule that marks the road is the one of the development numbers)."""
    from collections import defaultdict
    dev_changes, dev_runs = {}, defaultdict(set)
    for f in sorted((Path(development) / "scores").glob(f"*__{STEP_REFERENCE}.pkl")):
        doc = B.read_bench_file(f)
        for d in doc["recordings"].values():
            dev_runs[d["machine"]].add(d["run"])
        for r, c in (doc.get("regime_changes") or {}).items():
            if dev_changes.setdefault(r, c) != c:
                raise ValueError(f"{r}: two regime changes in the development bench data")
    different, compared = [], 0
    for m, rs in sorted(dev_runs.items()):
        T = change_rows(Path(datasets) / m, rs)
        mine = B.regime_changes(T, T["run"], CHANGE_COLUMNS["moving24"])
        for r in sorted(rs):
            compared += 1
            if mine.get(r) != dev_changes.get(r):
                different.append(r)
    return dict(ok=not different and compared > 0, compared=compared, different=different)


# ====================================================================== the command line
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ros2_anomaly.reproduce.test_road", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("runs", help="the runs of the road: runs.json")
    r.add_argument("--datasets", required=True, type=Path, help="the folder of the per-machine launch datasets")
    g = r.add_mutually_exclusive_group(required=True)
    g.add_argument("--perimeter", type=Path, help="the boot perimeter: the sealed boots and the division test")
    g.add_argument("--trial-fold", type=int, choices=range(5), help="a development fold as the road")
    r.add_argument("--assignment", type=Path, default=Path(__file__).resolve().parents[2] / "configs" / "launch" / "fold_assignment.json")
    r.add_argument("--out", required=True, type=Path)
    b = sub.add_parser("build", help="the bench files of the road")
    b.add_argument("--datasets", required=True, type=Path)
    b.add_argument("--runs", required=True, type=Path)
    b.add_argument("--scores", required=True, nargs="+", type=Path, help="folders of moving-reference runs (**/outcome.json)")
    b.add_argument("--p0", action="append", default=[], metavar="CONFIGURATION=FILE[,FILE...]",
                   help="the score files of an entry on the first reference protocol (one on the three machines, or one per "
                        "machine): time_to_exhaustion, the entry of the Slow Drift, and mahalanobis_node_plain, its simple row")
    b.add_argument("--trial-fold", type=int, choices=range(5))
    b.add_argument("--development", type=Path, help="the development bench data: the regime changes are checked on them")
    b.add_argument("--deposit", type=Path, help="the published deposit (graphs/ of every run, for the topic-graph detector)")
    b.add_argument("--topic-graph", type=Path, help="the output folder of the topic-graph stage of correlation.py (frozen/)")
    b.add_argument("--learned-pairs", type=Path, help="the output folder of the learned-pairs stage of correlation.py (frozen/)")
    b.add_argument("--configs", type=Path, default=Path(__file__).resolve().parents[2] / "configs" / "alarms")
    b.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    if a.command == "runs":
        out, left = {}, {}
        for m in MACHINES:
            folder = a.datasets / m
            if not folder.is_dir():
                continue
            if a.perimeter:
                kept, o = held_out_runs(folder, m, json.loads(a.perimeter.read_text()))
                left.update(o)
            else:
                kept = trial_runs(folder, m, json.loads(a.assignment.read_text()), a.trial_fold)
            out.update(kept)
        if a.out.exists():
            raise FileExistsError(a.out)
        a.out.write_text(json.dumps({k: list(v) for k, v in sorted(out.items())}, indent=1) + "\n")
        print(json.dumps(dict(runs=len(out), groups={x: sum(1 for v in out.values() if v[2] == x) for x in ("S", "D")},
                              left_out=len(left))))
        return 0
    runs = {k: tuple(v) for k, v in json.loads(a.runs.read_text()).items()}
    tg, lp = read_detectors(a.topic_graph, a.learned_pairs, None if a.trial_fold is None else (a.trial_fold,))
    p0 = {}
    for x in a.p0:
        conf, _, files = x.partition("=")
        p0[conf] = [Path(f) for f in files.split(",") if f]
    o = build(a.datasets, runs, a.scores, a.out, a.configs, a.trial_fold, p0, a.development, tg, lp, a.deposit)
    print(json.dumps({k: v for k, v in o.items() if k != "files"}, indent=1, default=str))
    ok = o["changes_check"] is None or o["changes_check"]["ok"]
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
