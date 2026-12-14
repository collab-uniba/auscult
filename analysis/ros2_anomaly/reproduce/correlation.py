"""Broken Correlation stage of the reproduction: the two detectors of the class that learn from the clean windows of the training boots (topic-graph relations and learned column pairs), trained and scored fold by fold on the development boots, trained once more on all of them for the frozen choices.

Out of sample, as in the judgement of the development boots: the recordings of the judged fold k are scored by the detector trained without fold k; the recordings of a training fold t, on which the thresholds of fold k are calibrated, by the detector trained without t and k. So every development recording of fold f gets the scores of the fold sets (f,) and (f, t) for every t other than f, and a sham run of fold f gets those of (f,). The frozen detector is trained on all the development boots.

Inputs. A launch dataset per machine (`--datasets tiago=DIR,tiago_pro=DIR,simulation=DIR`) with the cleaned session `sessions/<run>__test/aggregated_000.csv` and the graph snapshot `graph.json` of every recording, the datasets of the sham runs (`--shams`, same layout), and the table of the recordings (`--recordings`, CSV: run, machine, fold, role development or sham, long_clean, fault_start_s). Outputs in `--out`, a new folder.

The learned column pairs also need the rows judged by the bench (`--bench-rows`): the bench file of the reference entry, whose judged windows and clean flags give the training windows of every development recording, and the sham file of the bench for the sham runs.

Usage: python -m ros2_anomaly.reproduce.correlation topic-graph --datasets ... --shams ... --recordings FILE --out DIR [--processes 4]
       python -m ros2_anomaly.reproduce.correlation learned-pairs --datasets ... --shams ... --recordings FILE --bench-rows FILE --sham-rows FILE --out DIR

The shortlist of the class (`shortlist`): the pool of the launch without the units of the models adapted on the recording, which enter again under the moving reference with the fixed thresholds (judge_class_units), and the two detectors as candidates; the rule of the launch shortlist, the nested numbers with and without the judged fold, the checks with rotated recordings and shams, the comparison with the launch shortlist of the class, the complete table of the models of the class and the shortlist file that the test road reads.

The units of the models adapted on the recording, judged on the faults of the class (`units`): python -m
ros2_anomaly.reproduce.correlation units --data BENCH --entries mahalanobis_node_plain@K36 --out DIR.

Usage: python -m ros2_anomaly.reproduce.correlation shortlist --launch-tensors FILE --launch-units FILE --launch-all-units FILE --models FILE --launch-shortlist FILE --judgements DIR --new-models DIR --launch-judgements DIR --data DIR --detector-thresholds MODEL=FILE,... --other-classes FILE --launch-format FILE --out DIR
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from itertools import permutations

from ros2_anomaly.detectors.broken_correlation import learned_pairs as LP
from ros2_anomaly.detectors.broken_correlation import topic_graph as TG

N_FOLDS = 5
MAX_PROCESSES = 4
RECORDING_COLUMNS = ("run", "machine", "fold", "role", "long_clean", "fault_start_s")


def fold_sets(n_folds: int = N_FOLDS) -> list[tuple[int, ...]]:
    """The fold sets left out of training: every fold alone, then every pair."""
    return [(k,) for k in range(n_folds)] + [(k, t) for k in range(n_folds) for t in range(k + 1, n_folds)]


def fold_sets_of(fold: int, development: bool, n_folds: int = N_FOLDS) -> list[tuple[int, ...]]:
    """The fold sets whose detector scores a recording of `fold`: (fold,) first, then (fold, t) for a development one."""
    out = [(fold,)]
    if development:
        out += [tuple(sorted({fold, t})) for t in range(n_folds) if t != fold]
    return out


# ---------------------------------------------------------------- inputs
def read_recordings(path) -> pd.DataFrame:
    """The table of the recordings, sorted by run; stops on a missing column or an unknown role or machine."""
    t = pd.read_csv(path)
    missing = [c for c in RECORDING_COLUMNS if c not in t.columns]
    if missing:
        raise SystemExit(f"recordings table without {missing}")
    if not set(t.role) <= {"development", "sham"}:
        raise SystemExit(f"unknown role in the recordings table: {sorted(set(t.role) - {'development', 'sham'})}")
    if not set(t.machine) <= set(TG.MACHINES):
        raise SystemExit(f"unknown machine in the recordings table: {sorted(set(t.machine) - set(TG.MACHINES))}")
    return t.sort_values("run", kind="stable").reset_index(drop=True)


def read_session(folder) -> pd.DataFrame:
    """The rows of a cleaned session: every aggregated_*.csv of the folder, in name order."""
    files = sorted(Path(folder).glob("aggregated_*.csv"))
    if not files:
        raise SystemExit(f"session without aggregated_*.csv: {folder}")
    return pd.concat([pd.read_csv(f, low_memory=False) for f in files], ignore_index=True)


def read_graph(path) -> dict:
    with open(path) as fh:
        return json.load(fh)


def dataset_folders(text: str) -> dict:
    """'tiago=DIR,tiago_pro=DIR,...' to {machine: Path}."""
    out = {}
    for part in [p for p in (text or "").split(",") if p]:
        machine, folder = part.split("=", 1)
        if machine not in TG.MACHINES:
            raise SystemExit(f"unknown machine {machine!r}")
        out[machine] = Path(folder)
    return out


def session_folder(datasets: dict, shams: dict, row) -> Path:
    root = (shams if row.role == "sham" else datasets)[row.machine]
    return root / "sessions" / f"{row.run}__test"


def topic_graph_recording(row, rows: pd.DataFrame, graph: dict) -> TG.Recording:
    """A recording of the topic-graph detector from its row of the recordings table, its session rows and its graph."""
    windows, nodes, values = TG.session_arrays(rows)
    sham = row.role == "sham"
    training = TG.training_windows(windows, None if sham else bool(row.long_clean),
                                   None if sham else float(row.fault_start_s))
    return TG.Recording(row.run, row.machine, windows, nodes, values, TG.graph_topics(graph), None if sham else int(row.fold),
                        training)


# ---------------------------------------------------------------- the topic-graph relations, fold by fold
_STATE: dict = {}


def _train_fold_set(excluded):
    relations = TG.fit_relations(_STATE["table"], excluded)
    scales = TG.moving_scales(_STATE["development"], _STATE["edges"], relations, excluded)
    return excluded, relations, scales


def _score_recording(run):
    r = _STATE["recordings"][run]
    development = r.fold is not None
    fold = r.fold if development else _STATE["sham_folds"][run]
    out = {}
    for excluded in fold_sets_of(fold, development):
        relations, scales = _STATE["models"][excluded]
        out[excluded] = TG.score(r, _STATE["edges"][run], relations, scales)
    return run, out


def topic_graph_stage(recordings: dict, sham_folds: dict, processes: int = MAX_PROCESSES):
    """Train the 15 out-of-sample detectors and the frozen one, and score every recording.

    `recordings`: {run: TG.Recording} (development ones carry their fold, sham ones fold None); `sham_folds`: {run: fold of
    its boot} for the sham runs. Returns (models, frozen, scores): models {fold set: (relations, scales)}, frozen
    (relations, scales) trained on all the development boots, scores {"nodes": {run: [...]}, "windows": {run: W},
    "node_score": {(fold set, run): M}, "window_score": {(fold set, run): s}}."""
    processes = max(1, min(int(processes), MAX_PROCESSES))
    runs = sorted(recordings)
    development = [recordings[r] for r in runs if recordings[r].fold is not None]
    edges = {r: recordings[r].edges(True) for r in runs}
    table = TG.sample_table(TG.training_samples(development, edges))
    _STATE.clear()
    _STATE.update(table=table, development=development, edges=edges, recordings=recordings, sham_folds=sham_folds)
    models = {}
    with Pool(processes) as pool:
        for excluded, relations, scales in pool.imap_unordered(_train_fold_set, fold_sets(), chunksize=1):
            models[excluded] = (relations, scales)
    frozen_relations = TG.fit_relations(table, ())
    frozen = (frozen_relations, TG.moving_scales(development, edges, frozen_relations, ()))
    _STATE["models"] = models
    scores = dict(nodes={r: recordings[r].nodes for r in runs}, windows={r: recordings[r].windows for r in runs},
                  node_score={}, window_score={})
    with Pool(processes) as pool:
        for run, out in pool.imap_unordered(_score_recording, runs, chunksize=1):
            for excluded, (M, s) in out.items():
                scores["node_score"][(excluded, run)] = M
                scores["window_score"][(excluded, run)] = s
    _STATE.clear()
    return models, frozen, scores


def topic_graph_variant_names(text: str) -> list[str]:
    """'all' or comma-separated names of TG.VARIANTS to the list of variants, in the order of TG.VARIANTS."""
    names = list(TG.VARIANTS) if text == "all" else [x for x in text.split(",") if x]
    unknown = [x for x in names if x not in TG.VARIANTS]
    if unknown:
        raise SystemExit(f"unknown topic-graph variants {unknown}")
    return [x for x in TG.VARIANTS if x in names]


def _train_variant_fold_set(job):
    completed, excluded, moving = job
    relations = TG.fit_relations(_STATE["tables"][completed], excluded)
    scales = TG.moving_scales(_STATE["development"], _STATE["edges"][completed], relations, excluded) if moving else None
    return completed, excluded, relations, scales


def _score_variants(run):
    r = _STATE["recordings"][run]
    development = r.fold is not None
    fold = r.fold if development else _STATE["sham_folds"][run]
    out = {}
    for name in _STATE["variants"]:
        v = TG.VARIANTS[name]
        edges = _STATE["edges"][v.completed][run]
        for excluded in fold_sets_of(fold, development):
            relations, scales = _STATE["models"][(v.completed, excluded)]
            out[(name, excluded)] = TG.variant_score(r, edges, relations, scales, v)
    return run, out


def topic_graph_variants_stage(recordings: dict, sham_folds: dict, variants, processes: int = MAX_PROCESSES) -> dict:
    """Train the 15 out-of-sample detectors of every variant and score every recording, as topic_graph_stage does for
    the adopted one; the variants that share the completed or the plain edges share the fitted relations. Returns
    {variant: scores} with the scores in the layout of topic_graph_stage; no frozen detector."""
    processes = max(1, min(int(processes), MAX_PROCESSES))
    variants = list(variants)
    runs = sorted(recordings)
    development = [recordings[r] for r in runs if recordings[r].fold is not None]
    kinds = sorted({TG.VARIANTS[v].completed for v in variants})
    moving = {c: any(TG.VARIANTS[v].reference == "moving" and TG.VARIANTS[v].completed == c for v in variants) for c in kinds}
    edges = {c: {r: recordings[r].edges(c) for r in runs} for c in kinds}
    tables = {c: TG.sample_table(TG.training_samples(development, edges[c])) for c in kinds}
    _STATE.clear()
    _STATE.update(tables=tables, development=development, edges=edges, recordings=recordings, sham_folds=sham_folds,
                  variants=variants)
    models = {}
    jobs = [(c, excluded, moving[c]) for c in kinds for excluded in fold_sets()]
    with Pool(processes) as pool:
        for c, excluded, relations, scales in pool.imap_unordered(_train_variant_fold_set, jobs, chunksize=1):
            models[(c, excluded)] = (relations, scales)
    _STATE["models"] = models
    scores = {v: dict(nodes={r: recordings[r].nodes for r in runs}, windows={r: recordings[r].windows for r in runs},
                      node_score={}, window_score={}) for v in variants}
    with Pool(processes) as pool:
        for run, out in pool.imap_unordered(_score_variants, runs, chunksize=1):
            for (name, excluded), (M, s) in out.items():
                scores[name]["node_score"][(excluded, run)] = M
                scores[name]["window_score"][(excluded, run)] = s
    _STATE.clear()
    return scores


def load_topic_graph_recordings(table: pd.DataFrame, datasets: dict, shams: dict, graph_file=None):
    """{run: TG.Recording} and {run: fold} of the sham runs, from the datasets. `graph_file(row)` gives the graph snapshot
    of a recording (default: graph.json of its session)."""
    recordings, sham_folds = {}, {}
    for row in table.itertuples(index=False):
        folder = session_folder(datasets, shams, row)
        graph = read_graph(graph_file(row) if graph_file else folder / "graph.json")
        recordings[row.run] = topic_graph_recording(row, read_session(folder), graph)
        if row.role == "sham":
            sham_folds[row.run] = int(row.fold)
    return recordings, sham_folds


# ---------------------------------------------------------------- the learned column pairs, fold by fold
def learned_pairs_jobs() -> list[tuple[str, tuple[int, ...]]]:
    """(machine, fold set): the fold alone scores the judged recordings of that fold and its sham runs; the ordered pair
    (t, k) scores the recordings of fold t with the detector that saw neither t nor k."""
    sets = [(k,) for k in range(N_FOLDS)] + [(t, k) for t, k in permutations(range(N_FOLDS), 2)]
    return [(m, E) for m in TG.MACHINES for E in sets]


def learned_pairs_cube(rows: pd.DataFrame, bench_row: dict | None, sham: bool = False) -> dict:
    """The cube of a recording, with the training windows from its bench row (window, clean, fault, long_clean)."""
    frame = LP.session_frame(rows)
    if bench_row is None:
        return LP.cube(frame)
    return LP.cube(frame, bench_row["window"], bench_row["clean"], bench_row["fault"], bool(bench_row.get("long_clean")),
                   cut_at_first_unclean=not sham)


def _pairs_job(job):
    machine, E = job
    cubes, fold_of, machine_of = _STATE["cubes"], _STATE["fold_of"], _STATE["machine_of"]
    training = [r for r in _STATE["development"] if fold_of[r] not in E]
    to_score = [r for r in _STATE["development"] if machine_of[r] == machine and fold_of[r] == E[0]]
    shams = [r for r in _STATE["shams"] if machine_of[r] == machine and len(E) == 1 and fold_of[r] == E[0]]
    useful = {s for r in to_score + shams for s in cubes[r]["stable"].tolist()}
    model = LP.LearnedPairs(machine).fit(training, machine_of, cubes, nodes_to_score=useful)
    out = {}
    for r in to_score + shams:
        s, M = model.score(cubes[r])
        out[r] = (np.asarray(s, np.float64), np.asarray(M, np.float32))
    return machine, E, out


def _pairs_frozen(machine):
    model = LP.LearnedPairs(machine).fit(_STATE["development"], _STATE["machine_of"], _STATE["cubes"], nodes_to_score=None)
    return machine, frozen_pairs(model)


def frozen_pairs(model: LP.LearnedPairs) -> dict:
    """The learned pairs of one machine as plain data: machine, columns, nodes learned together and the parts."""
    return dict(machine=model.machine, columns=list(model.columns), learned_together=sorted(model.learned_together),
                parts=[dict(P) for P in model.parts])


def learned_pairs_stage(cubes: dict, table: pd.DataFrame, processes: int = MAX_PROCESSES):
    """The 75 out-of-sample jobs and the frozen detector of each machine.

    `cubes`: {run: cube} of every recording of `table`. Returns (scores, frozen): scores {"windows": {run: w},
    "nodes": {run: names}, "window_score": {(fold set, run): s}, "node_score": {(fold set, run): M}} with the fold set as
    the job names it ((k,) or the ordered pair (t, k)); frozen {machine: frozen_pairs(...)} trained on all the
    development boots."""
    processes = max(1, min(int(processes), MAX_PROCESSES))
    dev = table[table.role == "development"]
    _STATE.clear()
    _STATE.update(cubes=cubes, development=list(dev.run), shams=list(table[table.role == "sham"].run),
                  fold_of={r.run: int(r.fold) for r in table.itertuples(index=False)},
                  machine_of={r.run: r.machine for r in table.itertuples(index=False)})
    scores = dict(windows={r: cubes[r]["windows"] for r in table.run}, nodes={r: [str(x) for x in cubes[r]["names"]] for r in table.run},
                  window_score={}, node_score={})
    jobs = sorted(learned_pairs_jobs(), key=lambda j: (j[0] == "simulation", len(j[1])))
    with Pool(processes) as pool:
        for machine, E, out in pool.imap_unordered(_pairs_job, jobs, chunksize=1):
            for r, (s, M) in out.items():
                scores["window_score"][(E, r)] = s
                scores["node_score"][(E, r)] = M
        frozen = dict(pool.map(_pairs_frozen, TG.MACHINES, chunksize=1))
    _STATE.clear()
    return scores, frozen


def learned_pairs_variant_names(text: str) -> list[str]:
    """'all' or comma-separated names of LP.VARIANTS to the list of variants, in the order of LP.VARIANTS."""
    names = list(LP.VARIANTS) if text == "all" else [x for x in text.split(",") if x]
    unknown = [x for x in names if x not in LP.VARIANTS]
    if unknown:
        raise SystemExit(f"unknown learned-pairs variants {unknown}")
    return [x for x in LP.VARIANTS if x in names]


def _pairs_variants_job(job):
    machine, E = job
    cubes, fold_of, machine_of = _STATE["cubes"], _STATE["fold_of"], _STATE["machine_of"]
    variants = _STATE["variants"]
    training = [r for r in _STATE["development"] if fold_of[r] not in E]
    to_score = [r for r in _STATE["development"] if machine_of[r] == machine and fold_of[r] == E[0]]
    shams = [r for r in _STATE["shams"] if machine_of[r] == machine and len(E) == 1 and fold_of[r] == E[0]]
    useful = {s for r in to_score + shams for s in cubes[r]["stable"].tolist()}
    evidences = sorted({LP.VARIANTS[v].evidence for v in variants})
    model = LP.LearnedPairs(machine, evidences=evidences).fit(training, machine_of, cubes, nodes_to_score=useful)
    out = {}
    for r in to_score + shams:
        for name, (s, M) in model.variant_scores(cubes[r], variants).items():
            out[(name, r)] = (np.asarray(s, np.float64), np.asarray(M, np.float32))
    return machine, E, out


def learned_pairs_variants_stage(cubes: dict, table: pd.DataFrame, variants, processes: int = MAX_PROCESSES) -> dict:
    """The 75 out-of-sample jobs of learned_pairs_stage for several variants at once (one fit per job learns what the
    variants need). Returns {variant: scores} with the scores in the layout of learned_pairs_stage; no frozen detector."""
    processes = max(1, min(int(processes), MAX_PROCESSES))
    variants = list(variants)
    dev = table[table.role == "development"]
    _STATE.clear()
    _STATE.update(cubes=cubes, development=list(dev.run), shams=list(table[table.role == "sham"].run),
                  fold_of={r.run: int(r.fold) for r in table.itertuples(index=False)},
                  machine_of={r.run: r.machine for r in table.itertuples(index=False)}, variants=variants)
    scores = {v: dict(windows={r: cubes[r]["windows"] for r in table.run},
                      nodes={r: [str(x) for x in cubes[r]["names"]] for r in table.run}, window_score={}, node_score={})
              for v in variants}
    jobs = sorted(learned_pairs_jobs(), key=lambda j: (j[0] == "simulation", len(j[1])))
    with Pool(processes) as pool:
        for machine, E, out in pool.imap_unordered(_pairs_variants_job, jobs, chunksize=1):
            for (name, r), (s, M) in out.items():
                scores[name]["window_score"][(E, r)] = s
                scores[name]["node_score"][(E, r)] = M
    _STATE.clear()
    return scores


def write_learned_pairs(out: Path, scores, frozen):
    (out / "learned_pairs").mkdir(parents=True)
    (out / "frozen").mkdir(parents=True, exist_ok=True)
    _dump(scores, out / "learned_pairs" / "scores.pkl")
    for m, doc in frozen.items():
        _dump(doc, out / "frozen" / f"learned_pairs_{m}.pkl")


# ---------------------------------------------------------------- bench files and frozen thresholds
# The bench files follow the layout of ros2_anomaly/alarms/bench.py: the judged rows, the truth and the regime changes of
# every recording come from the bench file of the reference entry (`template`), the scores from the detector.
REBASE_GUARD_WINDOWS, REBASE_WINDOWS = 6, 30


def culprit_ranks(M: np.ndarray, culprit: np.ndarray) -> np.ndarray:
    """Row by row: 1 + live nodes outside the culprit with a score >= the best live culprit node; NaN without one.
    The same as ros2_anomaly.alarms.bench.ranks, which replaces it when the two packages are merged."""
    alive = np.isfinite(M)
    if not culprit.any():
        return np.full(len(M), np.nan, np.float32)
    col = np.where(alive[:, culprit], M[:, culprit], -np.inf)
    best = col.max(axis=1)
    ok = np.isfinite(best)
    others = alive[:, ~culprit] & (M[:, ~culprit] >= best[:, None])
    return np.where(ok, 1.0 + others.sum(axis=1), np.nan).astype(np.float32)


def rebase_after_change(windows: np.ndarray, score: np.ndarray, M: np.ndarray, change):
    """After a regime change at window c, from window c + 36 the median of windows c + 6 to c + 35 is taken off the
    score and, node by node, off the node scores. The same as ros2_anomaly.alarms.bench.rebase, which replaces it when
    the two packages are merged."""
    s2, M2, rebased = score.copy(), M.copy(), False
    if change is None:
        return s2, M2, rebased
    ref = (windows >= change + REBASE_GUARD_WINDOWS) & (windows < change + REBASE_GUARD_WINDOWS + REBASE_WINDOWS)
    after = windows >= change + REBASE_GUARD_WINDOWS + REBASE_WINDOWS
    if ref.any() and after.any():
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            med = np.nanmedian(score[ref])
            if np.isfinite(med):
                s2[after] = s2[after] - med
                rebased = True
            medn = np.nanmedian(M[ref], axis=0)
        M2[after] = M2[after] - np.where(np.isfinite(medn), medn, 0.0)[None, :]
        rebased = True
    return s2, M2, rebased


def bench_record(template: dict, windows, nodes, score, node_score, change, culprits: set) -> dict:
    """The bench record of a recording: the rows, the truth and the masks of the template record, the detector scores
    on those rows (window score raw and rebased, node scores of the nodes alive in them, culprit ranks)."""
    s = np.asarray(score)
    M = np.asarray(node_score).astype(float)
    s2, M2, rebased = rebase_after_change(np.asarray(windows), s, M, change)
    pos = {int(w): i for i, w in enumerate(windows)}
    w = np.asarray(template["window"], int)
    missing = [x for x in w if int(x) not in pos]
    if missing:
        raise ValueError(f"judged windows without a score: {missing[:5]}")
    ii = np.array([pos[int(x)] for x in w], int)
    Mr, Mg = M[ii], M2[ii]
    alive = np.isfinite(Mr).any(axis=0)
    names = [nodes[j] for j in np.flatnonzero(alive)]
    Mr, Mg = Mr[:, alive], Mg[:, alive]
    inside = np.array([x in culprits for x in names], bool)
    r = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in template.items()}
    r.update(score_raw=s[ii].astype(float), score_rebased=s2[ii].astype(float), rebased=rebased, attribution="node",
             nodes=names, node_scores=Mr.astype(np.float32), node_scores_rebased=Mg.astype(np.float32),
             culprit_columns=inside, rank_raw=culprit_ranks(Mr, inside), rank_rebased=culprit_ranks(Mg, inside))
    return r


def template_culprits(record: dict) -> set:
    nodes, col = record.get("nodes"), record.get("culprit_columns")
    return {n for n, c in zip(nodes, col) if c} if nodes is not None and col is not None else set()


def topic_graph_fold_set(judged_fold: int, fold: int) -> tuple[int, ...]:
    """The topic-graph detector that scores a recording of `fold` in the view of `judged_fold`."""
    return (judged_fold,) if fold == judged_fold else tuple(sorted({judged_fold, fold}))


def learned_pairs_fold_set(judged_fold: int, fold: int) -> tuple[int, ...]:
    """The learned-pairs job that scores a recording of `fold` in the view of `judged_fold`."""
    return (judged_fold,) if fold == judged_fold else (fold, judged_fold)


def bench_file(template: dict, scores: dict, culprits: dict, configuration: str, fold_set_of, arm: str) -> dict:
    """The bench file of a detector on the rows of `template` (the bench file of the reference entry): for the judged
    fold k the recordings of fold k, for training those of the other folds, each with the detector fold_set_of(k, fold);
    one repetition. `culprits`: {run: culprit process nodes} (absent: those of the template)."""
    per_run = {}
    for (_, run), x in template["recordings"].items():
        per_run.setdefault(run, x)
    changes = template.get("regime_changes", {})
    recordings, views = {}, {}
    for k in range(N_FOLDS):
        judged, training = [], []
        for run, t in sorted(per_run.items()):
            f = int(t["fold"])
            key = (fold_set_of(k, f), run)
            if key not in recordings:
                recordings[key] = bench_record(t, scores["windows"][run], scores["nodes"][run], scores["window_score"][key],
                                               scores["node_score"][key], changes.get(run),
                                               culprits.get(run, template_culprits(t)))
            (judged if f == k else training).append(key)
        views[(0, k)] = dict(judged=judged, training=training)
    return dict(configuration=configuration, reference=template["reference"], repetitions=[0], machines=list(template["machines"]),
                meta=dict(attribution="node", arm=arm, supervised=False, adapted=False, stride=1, model=configuration),
                supervised=False, score_files={}, recordings=recordings, views=views, regime_changes=dict(changes),
                closed_runs_in_files=0, admitted_runs=len(per_run))


def topic_graph_bench_file(template: dict, scores: dict, culprits: dict, configuration: str) -> dict:
    return bench_file(template, scores, culprits, configuration, topic_graph_fold_set, "topic_graph")


def learned_pairs_bench_file(template: dict, scores: dict, culprits: dict, configuration: str) -> dict:
    return bench_file(template, scores, culprits, configuration, learned_pairs_fold_set, "learned_pairs")


def sham_file(sham_template: dict, scores: dict, culprits: dict, configuration: str) -> dict:
    """The sham runs on their bench rows, each with the detector of the fold of its boot, never rebased."""
    shams = []
    for x in sham_template["shams"]:
        key = ((int(x["fold"]),), x["run"])
        shams.append(bench_record(x, scores["windows"][x["run"]], scores["nodes"][x["run"]], scores["window_score"][key],
                                  scores["node_score"][key], None, culprits.get(x["run"], template_culprits(x))))
    return dict(configuration=configuration, shams=shams)


topic_graph_sham_file = sham_file


def frozen_thresholds(bench_file: dict, rule: str, order: str = "views") -> dict:
    """Thresholds per machine at the four nominal rates on all the development recordings, each scored by the detector
    that did not see its fold (the judged recordings of every view), calibrated as in the launch on their clean rebased
    rows. `order`: "views" (fold by fold, as the topic-graph relations were frozen) or "runs" (by run name, as the
    learned column pairs were frozen)."""
    from ros2_anomaly.evaluation import operating_points as OP
    per_machine = {m: [] for m in TG.MACHINES}
    judged = [key for k in range(N_FOLDS) for key in bench_file["views"][(0, k)]["judged"]]
    if order == "runs":
        judged = sorted(judged, key=lambda key: key[1])
    for key in judged:
        r = bench_file["recordings"][key]
        per_machine[r["machine"]].append(np.asarray(r["score_rebased"], float)[np.asarray(r["clean"], bool)])
    out = {}
    for m, seq in per_machine.items():
        th, _ = OP.calibrate(seq, rule)
        out[m] = dict(rule=rule, nominal_rates=[float(x) for x in OP.NOMINAL_RATES], thresholds=[float(x) for x in th],
                      recordings=len(seq), clean_hours=sum(len(x) for x in seq) * 10 / 3600)
    return out


# ---------------------------------------------------------------- measures at k of the entries of the class
# The chain of the measures at k of the launch tables, on the bench files of the entries judged with the moving reference:
# a negative for every stretch of ceil(12 / stride) clean windows before the fault (the maximum of the decision score),
# a positive for every recording with a fault of the class (the maximum over the ceil(12 / stride) windows from the first
# one at least half inside the fault), true when the recording is caught with the right node at the most severe point
# that catches it; per fold and machine the mean over repetitions, per fold the mean over machines, then mean and
# standard deviation (n - 1) over the valid folds; on the union of the folds the mean over machines.
K_TRANSFORMS = ("S", "K23", "K36")
K_STRETCH_ROWS = 12
K_MEASURES = ("AUF1", "AUP", "AUR")


def raw_auf1(score, positive, true_positive) -> float:
    """AUF1@k not corrected for chance (mean of 2 E[TP(k)] / (k + P)), to choose the decision score of the rules CU."""
    o = np.argsort(-score, kind="stable")
    s, positive, true_positive = score[o], positive[o].astype(float), true_positive[o].astype(float)
    n, P = len(s), float(positive.sum())
    if P <= 0 or n == 0:
        return np.nan
    gid = np.cumsum(np.r_[True, s[1:] != s[:-1]]) - 1
    gs = np.bincount(gid).astype(float)
    gt = np.bincount(gid, weights=true_positive)
    cs = np.cumsum(gs)
    start = cs - gs
    before = np.cumsum(gt) - gt
    k = np.arange(1, n + 1, dtype=float)
    etp = before[gid] + gt[gid] * (k - start[gid]) / gs[gid]
    return float(np.mean(2 * etp / (k + P)))


def caught_with_the_right_node(judgement: pd.DataFrame, points) -> dict:
    """{repetition: runs caught with the right node at the most severe point that catches them}."""
    g = judgement[judgement.event.astype(bool)]
    out = {}
    for x in g.itertuples():
        for p in points:
            if bool(getattr(x, f"caught_{p}")):
                if bool(getattr(x, f"right_node_{p}")):
                    out.setdefault(int(x.repetition), set()).add(str(x.run))
                break
    return out


def k_objects(bench: dict, fault_class: str = "broken_correlation") -> list[dict]:
    """The negatives and the positive of every judged recording of a bench file, for every decision score."""
    from ros2_anomaly.evaluation import persistence as PE
    out = []
    for (rep, k), view in sorted(bench["views"].items()):
        for key in view["judged"]:
            d = bench["recordings"][key]
            stride = int(d["stride"])
            nr = int(np.ceil(K_STRETCH_ROWS / stride))
            w = np.asarray(d["window"], int)
            o = np.argsort(w, kind="stable")
            w, sc = w[o], np.asarray(d["score_rebased"], float)[o]
            t0, t1 = (w - stride + 1) * TG.WINDOW_SECONDS, (w + 1) * TG.WINDOW_SECONDS
            if not (np.allclose(t0, np.asarray(d["t0"], float)[o]) and np.allclose(t1, np.asarray(d["t1"], float)[o])):
                raise ValueError(f"rows of {d['run']} without their times")
            long_clean = bool(d["long_clean"])
            if long_clean:
                clean = np.ones(len(w), bool)
                cover = np.zeros(len(w))
            else:
                a, b = float(d["start_s"]), float(d["end_s"])
                cover = np.clip(np.minimum(t1, b) - np.maximum(t0, a), 0, None) / (t1 - t0)
                clean = (cover == 0) & (t1 <= a)
            T = PE.decision_scores(sc)
            ip = np.flatnonzero(clean)
            nb = len(ip) // nr
            neg = {tr: (T[tr][ip[:nb * nr]].reshape(nb, nr).max(1) if nb else np.zeros(0)) for tr in K_TRANSFORMS}
            pos = None
            if not long_clean and str(d["fault_class"]) == fault_class:
                gu = np.flatnonzero(cover >= 0.5)
                pp = (w >= w[gu[0]]) & (w <= w[gu[0]] + (nr - 1) * stride) if len(gu) else np.zeros(len(w), bool)
                pos = {tr: (float(T[tr][pp].max()) if pp.any() else -np.inf) for tr in K_TRANSFORMS}
            out.append(dict(repetition=int(rep), run=str(d["run"]), fold=int(k), machine=str(d["machine"]), neg=neg, pos=pos))
    return out


def k_measures(objects: list[dict], right: dict, transform: str) -> dict:
    """The measures at k of one decision score: on the union of the folds and fold by fold."""
    from ros2_anomaly.evaluation import measures_at_k as MK

    def one_list(sel):
        sc, ep, tp = [], [], []
        for o in sel:
            n_ = o["neg"][transform]
            sc.append(np.r_[n_])
            ep.append(np.zeros(len(n_), int))
            tp.append(np.zeros(len(n_), int))
            if o["pos"] is not None:
                sc.append(np.r_[o["pos"][transform]])
                ep.append(np.r_[1])
                tp.append(np.r_[int(o["run"] in right.get(o["repetition"], ()))])
        sc = np.concatenate(sc) if sc else np.zeros(0)
        sc = np.where(sc == -np.inf, -1e300, np.where(sc == np.inf, 1e300, sc))
        return sc, (np.concatenate(ep) if ep else np.zeros(0, int)), (np.concatenate(tp) if tp else np.zeros(0, int))
    machines = sorted({o["machine"] for o in objects}, key=TG.MACHINES.index)
    reps = sorted({o["repetition"] for o in objects})
    r = {}
    per_machine, per_machine_raw = [], []
    for m in machines:
        vn, vg = [], []
        for rp in reps:
            sc, ep, tp = one_list([o for o in objects if o["machine"] == m and o["repetition"] == rp])
            if len(sc):
                vn.append(MK.corrected_for_chance(sc, ep, tp, scale="percent"))
                vg.append(raw_auf1(sc, ep, tp))
        if vn:
            per_machine.append({n_: float(np.mean([d[n_] for d in vn])) for n_ in K_MEASURES})
            per_machine_raw.append(float(np.mean(vg)))
    for n_ in K_MEASURES:
        r[f"{n_}_node"] = float(np.mean([d[n_] for d in per_machine])) if per_machine else np.nan
    r["AUF1_raw_union"] = float(np.nanmean(per_machine_raw)) if per_machine_raw else np.nan
    val = {}
    for kf in sorted({o["fold"] for o in objects}):
        for m in machines:
            vs = []
            for rp in reps:
                sc, ep, tp = one_list([o for o in objects if o["fold"] == kf and o["machine"] == m and o["repetition"] == rp])
                if len(sc):
                    vs.append(MK.corrected_for_chance(sc, ep, tp, scale="percent"))
            if vs:
                val[(kf, m)] = {n_: (float(np.nanmean([d[n_] for d in vs])) if any(d[n_] == d[n_] for d in vs) else np.nan)
                                for n_ in K_MEASURES}
    for n_ in K_MEASURES:
        per_k = []
        for kf in sorted({a_ for a_, _ in val}):
            v_ = [val[(a_, m)][n_] for (a_, m) in val if a_ == kf and val[(a_, m)][n_] == val[(a_, m)][n_]]
            if v_:
                per_k.append(float(np.mean(v_)))
        r[f"{n_}_fold_mean"] = float(np.mean(per_k)) if per_k else np.nan
        r[f"{n_}_fold_std"] = float(np.std(per_k, ddof=1)) if len(per_k) > 1 else np.nan
        r[f"{n_}_fold_valid"] = len(per_k)
    return r


def entry_k_measures(bench: dict, judgement: pd.DataFrame, rule: str, points, transform: str | None = None) -> dict:
    """The measures at k of one entry: with the decision score of its rule (S, K23, K36) or, for the rule CU, the one
    with the best raw AUF1 on the union of the folds."""
    right = caught_with_the_right_node(judgement, points)
    objects = k_objects(bench)
    keys_bench = {(o["repetition"], o["run"]) for o in objects}
    keys_judged = {(int(a), str(b)) for a, b in zip(judgement.repetition, judgement.run)}
    if keys_bench != keys_judged:
        raise ValueError("the bench file and the judgement have different recordings")
    tried = {}
    if transform is None and rule in K_TRANSFORMS:
        transform = rule
    elif transform is None:
        tried = {x: k_measures(objects, right, x)["AUF1_raw_union"] for x in K_TRANSFORMS}
        transform = max(K_TRANSFORMS, key=lambda x: (tried[x] if tried[x] == tried[x] else -np.inf, -K_TRANSFORMS.index(x)))
    r = k_measures(objects, right, transform)
    r.update(rule=rule, transform=transform, repetitions=len({o["repetition"] for o in objects}), recordings=len(objects),
             positives=sum(o["pos"] is not None for o in objects), right=sum(len(v) for v in right.values()),
             **{f"AUF1_raw_union_{x}": v for x, v in tried.items()})
    return r


# ---------------------------------------------------------------- the test road (ros2_anomaly/reproduce/test_boots.py)
# The frozen shortlist of the class (configs/alarms/correlation_shortlist.yaml) on the recordings of a test road: every
# entry with a detector of this stage or a lane with the moving reference is calibrated with the fixed thresholds on all
# the development boots (or, on a development fold that plays the road, on the other four) and judges the road one window
# at a time; the trees of the launch keep the judgement of the launch shortlist. The caller passes the road in the bench
# format; road_bench_file gives the bench file of the road of the two detectors of this stage.
SHORTLIST_FILE = "correlation_shortlist.yaml"
SOURCES = ("detector", "moving_lane", "launch")
ROAD_READING = "fixed"


def topic_graph_road_scores(recordings: dict, relations: dict, scales: dict) -> dict:
    """{run: (windows, nodes, window score, node scores)} of the road with a topic-graph detector (the frozen one)."""
    out = {}
    for run, r in recordings.items():
        M, s = TG.score(r, r.edges(True), relations, scales)
        out[run] = (r.windows, r.nodes, s, M)
    return out


def learned_pairs_road_scores(cubes: dict, machine_of: dict, frozen: dict) -> dict:
    """{run: (windows, nodes, window score, node scores)} of the road with the frozen learned pairs of each machine."""
    models = {m: LP.LearnedPairs.from_frozen(doc) for m, doc in frozen.items()}
    out = {}
    for run, c in cubes.items():
        s, M = models[machine_of[run]].score(c)
        out[run] = (c["windows"], [str(x) for x in c["names"]], np.asarray(s, np.float64), np.asarray(M, np.float32))
    return out


def road_bench_file(template: dict, road_scores: dict, culprits: dict, configuration: str, arm: str) -> dict:
    """The bench file of the road of a detector: the records of the road file of the reference entry (`template`, with
    recordings, groups and regime changes) with the detector scores of every run."""
    changes = template.get("regime_changes") or {}
    recordings = {}
    for key, t in template["recordings"].items():
        w, nodes, sc, M = road_scores[t["run"]]
        recordings[key] = bench_record(t, w, nodes, sc, M, changes.get(t["run"]), culprits.get(t["run"], template_culprits(t)))
    return dict(configuration=configuration, reference=template["reference"], machines=list(template["machines"]),
                meta=dict(attribution="node", arm=arm, supervised=False, adapted=False, stride=1, model=configuration),
                supervised=False, recordings=recordings, groups=dict(template.get("groups") or {}), regime_changes=dict(changes))


def correlation_frozen(config_folder, thresholds_file=None) -> dict:
    """The frozen shortlist of the class and, when given, the frozen thresholds per entry and machine."""
    import yaml
    shortlist = yaml.safe_load((Path(config_folder) / SHORTLIST_FILE).read_text())
    thresholds = yaml.safe_load(Path(thresholds_file).read_text()) if thresholds_file else None
    return dict(shortlist=shortlist, thresholds=thresholds)


CALIBRATION_ORDERS = ("views", "runs", "keys")


def development_calibration(dev, order: str) -> list:
    """The development recordings of the calibration on all the development boots: the judged recording of every view
    (each scored by the detector that did not see its fold), view after view ("views", as the topic-graph relations were
    frozen), by run name ("runs", as the learned column pairs) or by key as text ("keys", as the lanes)."""
    if order not in CALIBRATION_ORDERS:
        raise ValueError(order)
    rep = dev.repetitions[0]
    judged = [r for k in range(N_FOLDS) for r in dev.view(rep, k)[1]]
    if order == "runs":
        judged = sorted(judged, key=lambda r: r.run)
    elif order == "keys":
        judged = sorted(judged, key=lambda r: str(r.key))
    return judged


def judge_correlation_entry(entry, road, calibration_order: str = "keys") -> dict:
    """One entry on the road with the fixed thresholds: calibration, then every recording one window at a time."""
    from ros2_anomaly.alarms.bench import BenchData, FixedThresholds, apply, make_recording, read_bench_file
    from ros2_anomaly.evaluation.episodes import judge_recording, recording_rows
    dev = BenchData(entry, road.development_folder)
    ctx = dev.context()
    road_doc = read_bench_file(road.data_folder / "scores" / f"{entry.key}.pkl")
    groups = road_doc.get("groups") or {}
    rep = dev.repetitions[0]
    training = (development_calibration(dev, calibration_order) if road.calibration_fold is None
                else dev.view(rep, road.calibration_fold)[0])
    m = FixedThresholds()
    m.fit([r.clean_view(bool(m.uses_nodes), bool(m.uses_reference)) for r in training], ctx)
    thresholds = {mac: [float(v) for v in np.asarray(m.thresholds[mac][0], float)] for mac in ctx.machines}
    keys = sorted(road_doc["recordings"], key=str)
    regs = [make_recording(("road", road_doc["recordings"][k]["run"]), road_doc["recordings"][k], entry, dev.attribution,
                           {road_doc["recordings"][k]["boot"]: road_doc["recordings"][k]["boot"]}) for k in keys]
    trigger = m.alarm_kind == "trigger"
    judged = [judge_recording(r.judged, apply(m, r), trigger, False) for r in regs]
    fold_label = -1 if road.calibration_fold is None else road.calibration_fold
    rows = recording_rows(entry.name, entry.fault_class, entry.reference, rep, fold_label, [r.judged for r in regs], judged)
    for y in rows:
        y.update(method="fixed_thresholds", reading=ROAD_READING, form="", group=groups.get(y["run"]))
    return dict(entry=entry.name, recordings=pd.DataFrame(rows), thresholds=thresholds)


def shortlist_entry(x: dict):
    from ros2_anomaly.alarms.bench import Entry
    return Entry(name=f"{x['configuration']}@{x['reference']}", fault_class="broken_correlation", configuration=x["configuration"],
                 rule=x["rule"], reference=x["reference"], number=int(x["number"]))


def judge_broken_correlation(road, frozen: dict) -> dict:
    """The Broken Correlation on the road: every entry of the frozen shortlist judged here (the two detectors and the
    lanes with the moving reference); on all the development boots the thresholds must be the frozen ones when they are
    given, or the judgement stops. Writes per_recording.csv.gz, per_machine.csv, counts.csv, areas.csv, thresholds.json
    and summary.json in road.out."""
    from ros2_anomaly.reproduce import test_boots as TB
    entries = [x for x in frozen["shortlist"]["entries"] if x["source"] != "launch"]
    results = [judge_correlation_entry(shortlist_entry(x), road, x.get("calibration_order", "keys")) for x in entries]
    check = None
    if road.calibration_fold is None and frozen.get("thresholds"):
        different, compared = [], 0
        for x, r in zip(entries, results):
            for mac, th in (frozen["thresholds"].get(r["entry"]) or {}).items():
                compared += 1
                if not np.array_equal(np.asarray(th, float), np.asarray(r["thresholds"][mac], float)):
                    different.append(f"{r['entry']} {mac}")
        check = dict(ok=not different and compared > 0, compared=compared, different=different)
        if not check["ok"]:
            raise RuntimeError(f"the thresholds on all the development boots are not the frozen ones: {different[:5]}")
    R = pd.concat([r["recordings"] for r in results], ignore_index=True)
    M = TB.per_machine_all(R)
    out = Path(road.out)
    out.mkdir(parents=True, exist_ok=False)
    R.to_csv(out / "per_recording.csv.gz", index=False)
    M.to_csv(out / "per_machine.csv", index=False)
    TB.summarise(out)
    summary = dict(mode="all_development" if road.calibration_fold is None else f"development_fold_{road.calibration_fold}",
                   runs=len(road.runs), entries=[r["entry"] for r in results], thresholds_check=check,
                   launch_entries_not_judged_here=[x["configuration"] for x in frozen["shortlist"]["entries"] if x["source"] == "launch"])
    (out / "thresholds.json").write_text(json.dumps({r["entry"]: r["thresholds"] for r in results}, indent=1) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def register_with_test_boots() -> bool:
    """Registers judge_broken_correlation with the test road under the name broken_correlation, when the module is
    there."""
    import importlib.util
    if importlib.util.find_spec("ros2_anomaly.reproduce.test_boots") is None:
        return False
    from ros2_anomaly.reproduce import test_boots as TB
    TB.register(TB.BROKEN_CORRELATION, judge_broken_correlation)
    return True


def _dump(obj, path: Path):
    with open(path, "xb") as fh:
        pickle.dump(obj, fh, protocol=4)


def write_topic_graph(out: Path, models, frozen, scores):
    """topic_graph/relations.pkl and scales.pkl ({fold set: ...}), topic_graph/scores.pkl, frozen/topic_graph_relations.pkl
    and frozen/topic_graph_scales.pkl."""
    (out / "topic_graph").mkdir(parents=True)
    (out / "frozen").mkdir(parents=True, exist_ok=True)
    _dump({k: v[0] for k, v in sorted(models.items())}, out / "topic_graph" / "relations.pkl")
    _dump({k: v[1] for k, v in sorted(models.items())}, out / "topic_graph" / "scales.pkl")
    _dump(scores, out / "topic_graph" / "scores.pkl")
    _dump(frozen[0], out / "frozen" / "topic_graph_relations.pkl")
    _dump(frozen[1], out / "frozen" / "topic_graph_scales.pkl")


def write_variants(folder: Path, scores: dict):
    """<folder>/<variant>.pkl: the scores of every variant, in the layout of the scores of the adopted detector."""
    folder.mkdir(parents=True)
    for name, s in scores.items():
        _dump(s, folder / f"{name}.pkl")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m ros2_anomaly.reproduce.correlation")
    sub = ap.add_subparsers(dest="command", required=True)
    tg = sub.add_parser("topic-graph", help="train and score the topic-graph relations")
    lp = sub.add_parser("learned-pairs", help="train and score the learned column pairs")
    lp.add_argument("--bench-rows", required=True, help="bench file of the reference entry (judged rows of every run)")
    lp.add_argument("--sham-rows", required=True, help="sham file of the bench (judged rows of every sham run)")
    for p in (tg, lp):
        p.add_argument("--datasets", required=True)
        p.add_argument("--shams", default="")
        p.add_argument("--recordings", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--processes", type=int, default=MAX_PROCESSES)
    for p, arm in ((tg, "topic_graph"), (lp, "learned_pairs")):
        p.add_argument("--variants", default="", help="'all' or names of the variants to score instead of the adopted "
                       f"detector (written to {arm}_variants/<variant>.pkl, no frozen detector)")
    add_shortlist_parser(sub)
    u = sub.add_parser("units", help="judge models adapted on the recording on the faults of the class, with the fixed "
                                     "thresholds (judge_class_units): one folder per entry")
    u.add_argument("--data", required=True, help="the bench data folder (scores/<configuration>__moving24.pkl, boots.json)")
    u.add_argument("--entries", required=True,
                   help="MODEL@RULE or MODEL:CONFIGURATION@RULE, comma separated (e.g. mahalanobis_node_plain@K36)")
    u.add_argument("--out", required=True, help="the judgements folder (a new folder)")
    u.add_argument("--processes", type=int, default=MAX_PROCESSES)
    a = ap.parse_args(argv)
    if a.command == "shortlist":
        print(json.dumps(shortlist_stage(a), indent=1))
        return 0
    if a.command == "units":
        entries = []
        for x in a.entries.split(","):
            unit, _, rule = x.strip().rpartition("@")
            model, _, configuration = unit.partition(":")
            entries.append(class_entry(model, configuration or model, rule))
        print("\n".join(judge_class_units(entries, Path(a.data), Path(a.out), a.processes)))
        return 0
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} already exists")
    table = read_recordings(a.recordings)
    if a.command == "topic-graph":
        recordings, sham_folds = load_topic_graph_recordings(table, dataset_folders(a.datasets), dataset_folders(a.shams))
        if a.variants:
            scores = topic_graph_variants_stage(recordings, sham_folds, topic_graph_variant_names(a.variants), a.processes)
            out.mkdir(parents=True)
            write_variants(out / "topic_graph_variants", scores)
            return 0
        models, frozen, scores = topic_graph_stage(recordings, sham_folds, a.processes)
        out.mkdir(parents=True)
        write_topic_graph(out, models, frozen, scores)
    else:
        with open(a.bench_rows, "rb") as fh:
            bench = pickle.load(fh)
        with open(a.sham_rows, "rb") as fh:
            sham_rows = {x["run"]: x for x in pickle.load(fh)["shams"]}
        rows_of = {}
        for (_, run), x in bench["recordings"].items():
            rows_of.setdefault(run, x)
        datasets, shams = dataset_folders(a.datasets), dataset_folders(a.shams)
        cubes = {}
        for row in table.itertuples(index=False):
            sham = row.role == "sham"
            cubes[row.run] = learned_pairs_cube(read_session(session_folder(datasets, shams, row)),
                                                (sham_rows if sham else rows_of)[row.run], sham)
        if a.variants:
            scores = learned_pairs_variants_stage(cubes, table, learned_pairs_variant_names(a.variants), a.processes)
            out.mkdir(parents=True)
            write_variants(out / "learned_pairs_variants", scores)
            return 0
        scores, frozen = learned_pairs_stage(cubes, table, a.processes)
        out.mkdir(parents=True)
        write_learned_pairs(out, scores, frozen)
    return 0


# ====================================================================== the units of the shortlist of the class
# The models adapted on the recording enter the shortlist of the class with their scores under the moving reference,
# judged with the fixed thresholds on the faults of the Broken Correlation (the same bench files as for the Step, other
# judged class); the two detectors of the class enter with their own judgements. The shortlist itself is built on the
# pool of the Step (step.build_pool, with the role candidate for the two detectors) and on the nested rule of the
# evaluation core.
CLASS = "broken_correlation"
CLASS_SUFFIX = "." + CLASS


def class_entry(model: str, configuration: str, rule: str, reference: str = "moving24"):
    """The entry of the bench that judges a configuration on the faults of the Broken Correlation."""
    from ros2_anomaly.alarms.bench import Entry
    return Entry(name=f"{model}@{reference}.{rule}{CLASS_SUFFIX}", fault_class=CLASS, configuration=configuration, rule=rule,
                 reference=reference)


def _judge_class_unit(job):
    from ros2_anomaly.alarms.bench import FixedThresholds, judge, judge_shams
    from ros2_anomaly.reproduce.step import to_file_columns
    entry, data_folder, out = job
    res = judge(FixedThresholds, entry, Path(data_folder))
    R = res.per_recording.copy()
    R.insert(0, "procedure", "fixed_thresholds")
    folder = Path(out) / entry.name
    folder.mkdir(parents=True, exist_ok=False)
    to_file_columns(R).to_csv(folder / "per_recording.csv.gz", index=False)
    judge_shams(FixedThresholds, entry, Path(data_folder)).to_csv(folder / "shams.csv", index=False)
    summary = dict(res.summary, configuration=entry.configuration, rule=entry.rule, reference=entry.reference,
                   fault_class=entry.fault_class, repetitions=int(R.repetition.nunique()))
    (folder / "summary.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")
    return entry.name


def judge_class_units(entries, data_folder, out, processes: int = MAX_PROCESSES) -> list:
    """The units of the models adapted on the recording, judged with the fixed thresholds on the faults of the class:
    one folder per entry (in a new folder out) with the table per recording, the shams and the summary."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    jobs = [(e, str(data_folder), str(out)) for e in entries]
    with Pool(max(1, min(processes, MAX_PROCESSES, len(jobs)))) as pool:
        return sorted(pool.imap_unordered(_judge_class_unit, jobs, chunksize=1))


# ====================================================================== the shortlist of the class
# The pool of the shortlist is the pool of the launch of the class without the units of the models adapted on the
# recording; those enter again with their units under the moving reference, judged with the fixed thresholds on the faults
# of the class (judge_class_units), and the two detectors of this stage enter as candidates. The rule is the rule of the
# launch shortlist (evaluation/nested.py, through step.build_pool): every model in its best unit by the harmonic mean of
# its areas over the machines, the five best models that read node names and the best one that does not. Around the list:
# the nested numbers in two ways (as for the launch shortlist, and with nothing of the judged fold), the checks with
# rotated recordings and the shams, the comparison with the launch shortlist of the class, the complete table of the
# models of the class, an independent check of the list, and the shortlist file that the test road reads.
PROTOCOL_LAUNCH = "launch"
PROTOCOL_MOVING = "moving24, fixed_thresholds"
PROTOCOL_NEW = "moving24, fixed_thresholds, new model"
DETECTORS = (("topic_graph_relations", "K36"), ("learned_column_pairs", "S"))
WITHOUT_NAMES_PLACE = "without names"
N_WITH, N_WITHOUT = 5, 1
FIRST_NUMBER = 7                        # the entries of the class in the shortlist file: 7 to 11 with names, 12 without
LAUNCH_ENTRY_NUMBERS = (7, 8, 11, 12)   # the trained entries of the launch shortlist of the class, judged again in the folds
ROTATION_ROOT, ROTATION_SEEDS = 4242, tuple(range(6))
ROTATED_FIELDS = ("score_raw", "score_rebased", "node_scores", "node_scores_rebased", "rank_raw", "rank_rebased")
# two adapted models just outside the list, checked with rotated recordings as the entries of the list
CHECKED_TOO = (("mahalanobis_node_ledoit_wolf", "K36"), ("ridge_cost_on_work_max", "K36"))
CHECK_ENTRIES = ("clock_c_broken_correlation", "clock_b_broken_correlation@moving24", "positional_broken_correlation",
                 "random_broken_correlation@moving24")
COMPARISON_DRAWS, COMPARISON_SEED = 2000, 20261127
ONE_OF_FOUR = {"dense_autoencoder", "usad", "loda"}     # models judged with one repetition of the four of the launch
CSV_6, CSV_4, CSV_2 = "%.6f", "%.4f", "%.2f"


def _model_of(pool, u) -> str:
    return pool.model_names[pool.model_codes[u]]


def _protocol_of(pool, u) -> str:
    return str(pool.units["protocol"][u])


def read_judgement_folder(folder) -> tuple[dict, pd.DataFrame]:
    """(summary, table per recording with the column names of the evaluation core) of a folder of judge_class_units."""
    from ros2_anomaly.evaluation.episodes import read_recording_table
    from ros2_anomaly.reproduce.step import from_file_columns
    folder = Path(folder)
    return (json.loads((folder / "summary.json").read_text()),
            from_file_columns(read_recording_table(folder / "per_recording.csv.gz")))


def class_judgements(folder, order) -> list[dict]:
    """The units of the adapted models under the moving reference, one per folder of judge_class_units, in the order of
    the launch names of their configuration and rule (order(configuration, rule)): the order in which the pool takes
    them."""
    out = []
    for d in Path(folder).iterdir():
        if d.is_dir() and (d / "summary.json").exists():
            s, R = read_judgement_folder(d)
            out.append(dict(model=d.name.split("@")[0], configuration=s["configuration"], rule=s["rule"], entry=d.name,
                            table=R, folder=d))
    return sorted(out, key=lambda x: order(x["configuration"], x["rule"]))


def detector_judgements(folder) -> dict:
    """{model: (table per recording, shams)} of the two detectors of this stage (<folder>/<model>/per_recording.csv.gz
    and shams.csv), the entry <model>@moving24 only."""
    from ros2_anomaly.evaluation.episodes import read_recording_table
    from ros2_anomaly.reproduce.step import from_file_columns
    out = {}
    for m, _ in DETECTORS:
        R = from_file_columns(read_recording_table(Path(folder) / m / "per_recording.csv.gz"))
        F = pd.read_csv(Path(folder) / m / "shams.csv", dtype={"entry": str})
        out[m] = (R[R.entry == f"{m}@moving24"].reset_index(drop=True), F[F.entry == f"{m}@moving24"].reset_index(drop=True))
    return out


def new_class_units(units: list[dict], detectors: dict) -> tuple[list[dict], pd.DataFrame]:
    """The new units of the pool (model, configuration, rule, protocol, the tensors P, G, E, O, and the key of their
    judgements in the folds) and their table: areas per machine and harmonic, and at the point of one false alarm per
    hour the faults, the faults caught with the right node and the false alarms per hour of every machine."""
    from ros2_anomaly.evaluation.area import MACHINES, harmonic_rows
    from ros2_anomaly.evaluation.episodes import per_machine
    from ros2_anomaly.reproduce.step import tensors, unit_areas
    items = [(u["model"], u["configuration"], u["rule"], PROTOCOL_MOVING, u["entry"], u["table"], u["entry"]) for u in units]
    items += [(m, m, rule, PROTOCOL_NEW, f"{m}@moving24", detectors[m][0], m) for m, rule in DETECTORS]
    new, rows = [], []
    for model, conf, rule, protocol, entry, R, strict in items:
        P, G, E, O = tensors(R)
        a = unit_areas(P, G, E, O)
        M = per_machine(R).set_index("machine")
        new.append(dict(model=model, configuration=conf, rule=rule, protocol=protocol, P=P, G=G, E=E, O=O, strict=strict))
        row = dict(model=model, configuration=conf, rule=rule, protocol=protocol, repetitions=int(R.repetition.nunique()),
                   entry=entry, area=float(harmonic_rows(a[None, :])[0]))
        row.update({f"area_{m}": float(a[i]) for i, m in enumerate(MACHINES)})
        row.update({f"faults_{m}": float(M.loc[m, "faults"]) for m in MACHINES})
        row.update({f"caught_right_node_p1_{m}": float(M.loc[m, "caught_right_node_p1"]) for m in MACHINES})
        row.update({f"false_alarms_per_hour_p1_{m}": float(M.loc[m, "false_alarms_per_hour_p1"]) for m in MACHINES})
        rows.append(row)
    return new, pd.DataFrame(rows)


def class_pool(base, new: list[dict], adapted: set, sort_key=None):
    """The pool of the shortlist: the launch units of the models that are not adapted on the recording, then the new
    units; the two detectors, which the launch does not have, are candidates."""
    from ros2_anomaly.reproduce.step import build_pool
    return build_pool(base, new, adapted, sort_key=sort_key, default_role="candidate")


def class_shortlist(pool) -> dict:
    from ros2_anomaly.evaluation.nested import nested_shortlist_area
    return nested_shortlist_area(pool, "harmonic")


def shortlist_rows(pool, res) -> pd.DataFrame:
    """The five entries with names and the one without, with the nested area of the model chosen inside the model."""
    rows = []
    for j, u in enumerate(res["sel"]):
        m = _model_of(pool, u)
        pm = res["per_model"][m]
        rows.append(dict(place=j + 1 if j < N_WITH else WITHOUT_NAMES_PLACE, model=m, configuration=pool.units["configuration"][u],
                         rule=pool.units["rule"][u], protocol=_protocol_of(pool, u), area=float(res["v"][u]),
                         area_tiago=float(res["A"][u, 0]), area_tiago_pro=float(res["A"][u, 1]), area_simulation=float(res["A"][u, 2]),
                         nested_area_fixed_model=pm["nested"], units_in_folds=pm["units_in_folds"], in_list_in_folds=pm["in_list_in_folds"]))
    return pd.DataFrame(rows)


def unit_label(pool, u) -> str:
    """configuration|rule, and the protocol in brackets for a unit that is not of the launch."""
    p = _protocol_of(pool, u)
    return pool.unit_name(u) + ("" if p == PROTOCOL_LAUNCH else f" ({p})")


def rankings(pool, res, n: int = 20) -> pd.DataFrame:
    """The first n models with names and without, every one in its best unit."""
    rows = []
    for kind, idx in (("with names", res["with_names"]), ("without names", res["without_names"])):
        for k, u in enumerate(idx[:n], 1):
            rows.append(dict(kind=kind, place=k, model=_model_of(pool, u), unit=unit_label(pool, u), area=float(res["v"][u]),
                             area_tiago=float(res["A"][u, 0]), area_tiago_pro=float(res["A"][u, 1]), area_simulation=float(res["A"][u, 2])))
    return pd.DataFrame(rows)


def nested_loose(pool, res) -> dict:
    """The nested numbers as for the launch shortlist: the inner choice sees the judgements of the four other folds."""
    sel, places = res["sel"], res["places"]
    five = [res["per_model"][_model_of(pool, u)] for u in sel[:N_WITH]]
    sn = res["per_model"][_model_of(pool, sel[N_WITH])]
    return dict(mean_of_five_reported=float(np.mean(res["v"][sel[:N_WITH]])),
                mean_of_five_nested_fixed_models=float(np.mean([x["nested"] for x in five])),
                mean_of_five_nested_choice_of_five=float(np.mean([q["nested"] for q in places[:N_WITH]])),
                without_names_reported=float(sn["reported"]), without_names_nested_fixed_model=float(sn["nested"]),
                without_names_nested_choice=float(places[N_WITH]["nested"]), folds_with_the_same_five=res["same_five_in_folds"],
                places=[dict(place=q["place"], reported=q["reported"], nested=q["nested"], models_in_folds=q["models_in_folds"])
                        for q in places])


def nested_per_model_rows(pool, res) -> pd.DataFrame:
    """Every model of the pool in its best unit, reported and nested (the unit chosen inside the model on the other four
    folds)."""
    rows = []
    for m, x in res["per_model"].items():
        rows.append(dict(model=m, role=x["role"], configuration=x["configuration"], rule=x["rule"], protocol=_protocol_of(pool, x["index"]),
                         reported=x["reported"], nested=x["nested"], distinct_units=x["distinct_units"], units_in_folds=x["units_in_folds"],
                         nested_tiago=x["nested_tiago"], nested_tiago_pro=x["nested_tiago_pro"], nested_simulation=x["nested_simulation"],
                         reported_tiago=x["reported_tiago"], reported_tiago_pro=x["reported_tiago_pro"],
                         reported_simulation=x["reported_simulation"], in_list_in_folds=x["in_list_in_folds"]))
    return pd.DataFrame(rows)


def check_launch_shortlist(base, expected: dict) -> str:
    """The rule on the launch pool alone must give the launch shortlist of the class and its three nested numbers
    (expected: units, the list configuration|rule, and mean_of_five_reported, mean_of_five_nested_choice_of_five,
    mean_of_five_nested_fixed_models)."""
    res = class_shortlist(base)
    units = [base.unit_name(u) for u in res["sel"]]
    num = nested_loose(base, res)
    got = (num["mean_of_five_reported"], num["mean_of_five_nested_choice_of_five"], num["mean_of_five_nested_fixed_models"])
    want = (expected["mean_of_five_reported"], expected["mean_of_five_nested_choice_of_five"], expected["mean_of_five_nested_fixed_models"])
    ok = units == list(expected["units"]) and all(abs(a - b) < 1e-6 for a, b in zip(got, want))
    return (f"[{'PASSED' if ok else 'NOT PASSED'}] the rule gives back the launch shortlist of the class {units == list(expected['units'])}; "
            f"nested numbers {[round(x, 4) for x in got]} (launch: {', '.join(f'{x:.4f}' for x in want)}); without names "
            f"{num['without_names_reported']:.4f} / {num['without_names_nested_fixed_model']:.4f}")


# ---------------------------------------------------------------- the nested choice with nothing of the judged fold
def strict_jobs(units: list[dict], launch_entries: dict) -> list[tuple]:
    """(entry, unit, file stem) of every unit judged again inside the folds: the adapted models under the moving
    reference with the four rules, the two detectors, the trained entries of the launch shortlist of the class with the
    four rules (launch_entries: {number: configuration}, numbers LAUNCH_ENTRY_NUMBERS)."""
    from ros2_anomaly.alarms.bench import RULES, Entry
    jobs = [(class_entry(u["model"], u["configuration"], u["rule"]), u["entry"], u["entry"]) for u in units]
    jobs += [(Entry(name=f"{m}@moving24", fault_class=CLASS, configuration=m, rule=rule, reference="moving24"), m, m)
             for m, rule in DETECTORS]
    for n in LAUNCH_ENTRY_NUMBERS:
        conf = launch_entries[n]
        for rule in RULES:
            jobs.append((Entry(name=f"{n:02d}.{rule}", fault_class=CLASS, configuration=conf, rule=rule, reference="P0", number=n),
                         f"{conf}|{rule}", f"{conf}__{rule}"))
    return jobs


def strict_inner_table(entry, data_folder, unit: str, doc: dict | None = None) -> pd.DataFrame:
    """The inner judgements of one unit with nothing of the judged fold k: the training recordings of fold k (each
    scored by a detector that saw neither k nor its own fold) are split by their fold t; on every t the fixed thresholds
    are calibrated on the folds other than k and t and judge t. Rows of the table per recording with the column k."""
    from ros2_anomaly.alarms.bench import FOLDS, BenchData, FixedThresholds, fit_and_judge
    from ros2_anomaly.evaluation.episodes import recording_rows
    data = BenchData(entry, data_folder, doc=doc)
    ctx = data.context()
    rows = []
    for rep in data.repetitions:
        for k in range(FOLDS):
            training, _ = data.view(rep, k)
            for t in sorted({r.fold for r in training}):
                fit_on = [r for r in training if r.fold != t]
                judged = [r for r in training if r.fold == t]
                counts, _ = fit_and_judge(FixedThresholds, {}, fit_on, judged, ctx, False)
                for row in recording_rows(entry.name, entry.fault_class, entry.reference, rep, t, [r.judged for r in judged], counts):
                    row["k"] = k
                    rows.append(row)
    R = pd.DataFrame(rows)
    R["unit"] = unit
    return R


def _strict_job(job):
    from ros2_anomaly.reproduce.step import to_file_columns
    entry, unit, stem, data_folder, out = job
    f = Path(out) / f"{stem}.csv.gz"
    to_file_columns(strict_inner_table(entry, data_folder, unit)).to_csv(f, index=False)
    return stem


def strict_judgements(jobs, data_folder, out, processes: int = MAX_PROCESSES) -> list:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    work = [(e, u, s, str(data_folder), str(out)) for e, u, s in jobs]
    with Pool(max(1, min(processes, MAX_PROCESSES, len(work)))) as p:
        return sorted(p.imap_unordered(_strict_job, work, chunksize=1))


def read_strict(folder, stem: str):
    from ros2_anomaly.evaluation.episodes import read_recording_table
    from ros2_anomaly.reproduce.step import from_file_columns
    f = Path(folder) / f"{stem}.csv.gz"
    return from_file_columns(read_recording_table(f)) if f.exists() else None


def nested_strict(pool, new: list[dict], strict_folder) -> tuple[dict, pd.DataFrame]:
    """The nested choice of the shortlist with nothing of the judged fold: for every judged fold k the value of a unit
    comes from its inner judgements without k (strict_folder), where it has them, and otherwise from the launch tensors
    without fold k; the shortlist is chosen on those values with the rule of the launch shortlist, and the chosen unit
    is judged on fold k with its judgement out of sample. Returns the document and the table per model of the list."""
    from ros2_anomaly.evaluation.area import MACHINES, N_FOLDS
    from ros2_anomaly.evaluation.nested import nested_value
    from ros2_anomaly.reproduce.step import tensors, unit_areas
    U = len(pool.units)
    n0 = int((~pool.new).sum())
    key = {n0 + i: x["strict"] for i, x in enumerate(new)}
    for u in np.flatnonzero(~pool.new):
        key[u] = pool.units["configuration"][u] + "__" + pool.units["rule"][u]
    A = pool.areas()
    v = pool.value(A, "harmonic")
    con, sen = pool.select(v, A)
    sel = list(con[:N_WITH]) + list(sen[:N_WITHOUT])
    inner, strict = [], np.zeros(U, bool)
    for k in range(N_FOLDS):
        W = np.ones((len(MACHINES), N_FOLDS))
        W[:, k] = 0
        inner.append(pool.areas(W, W).copy())
    for u in range(U):
        R = read_strict(strict_folder, key[u])
        if R is None:
            continue
        strict[u] = True
        for k in range(N_FOLDS):
            inner[k][u] = unit_areas(*tensors(R[R.k == k]))
    choices = [pool.select(pool.value(inner[k], "harmonic"), inner[k]) for k in range(N_FOLDS)]
    vt_k = [pool.value(inner[k], "harmonic", candidates_only=False, same="per_model") for k in range(N_FOLDS)]

    def name(u):
        conf, rule = pool.units["configuration"][u], pool.units["rule"][u]
        return f"{conf} {rule}" if _protocol_of(pool, u) == PROTOCOL_LAUNCH else f"{_model_of(pool, u)} {rule} (moving)"
    places = []
    for j in range(N_WITH + N_WITHOUT):
        us = [s[0][j] for s in choices] if j < N_WITH else [s[1][0] for s in choices]
        a = pool.left_out(us)
        places.append(dict(place=j + 1 if j < N_WITH else WITHOUT_NAMES_PLACE, reported=float(v[sel[j]]),
                           nested=nested_value(pool, a, us, "harmonic", per_place=True), chosen_in_folds=[name(u) for u in us],
                           strict=[bool(strict[u]) for u in us]))
    vt = pool.value(A, "harmonic", candidates_only=False, same="per_model")
    per_model = []
    for u0 in sel:
        mc = pool.model_codes[u0]
        us = [pool.best_of_model(vt_k[k], inner[k], mc) for k in range(N_FOLDS)]
        a = pool.left_out(us)
        per_model.append(dict(model=pool.model_names[mc], unit=name(u0), reported=float(vt[u0]), nested=nested_value(pool, a, us, "harmonic"),
                              nested_tiago=float(a[0]), nested_tiago_pro=float(a[1]), nested_simulation=float(a[2]),
                              units_in_folds=";".join(name(u) for u in us), strict=bool(all(strict[u] for u in us)),
                              in_list_in_folds=int(sum((mc in set(pool.model_codes[s[0][:N_WITH]])) or (mc == pool.model_codes[s[1][0]])
                                                       for s in choices))))
    not_strict = sorted({name(u) for s in choices for u in list(s[0][:N_WITH]) + list(s[1][:N_WITHOUT]) if not strict[u]})
    PM = pd.DataFrame(per_model)
    doc = dict(mean_of_five_reported=float(np.mean(v[sel[:N_WITH]])), mean_of_five_nested_fixed_models=float(PM.nested.iloc[:N_WITH].mean()),
               mean_of_five_nested_choice_of_five=float(np.mean([p["nested"] for p in places[:N_WITH]])),
               without_names_reported=float(v[sel[N_WITH]]), without_names_nested_fixed_model=float(PM.nested.iloc[N_WITH]),
               without_names_nested_choice=float(places[N_WITH]["nested"]),
               folds_with_the_same_five=int(sum(set(pool.model_codes[s[0][:N_WITH]]) == set(pool.model_codes[sel[:N_WITH]]) for s in choices)),
               units_with_strict_inner_judgements=int(strict.sum()), units_in_the_pool=int(U),
               inner_choices_on_units_without_strict_judgements=not_strict,
               shortlists_in_folds=[[name(u) for u in list(s[0][:N_WITH]) + list(s[1][:N_WITHOUT])] for s in choices], places=places)
    return doc, PM


# ---------------------------------------------------------------- the checks next to the entries of the list
def rotated_bench_file(doc: dict, seed: int, seed_of) -> dict:
    """Every recording rotated in a circle by a random step (window score, node scores and ranks of the culprit), with
    the truth fixed (clean rows, fault, times); the step is drawn with [ROTATION_ROOT, seed, seed_of(run)]."""
    out = dict(doc)
    recordings = {}
    for key, d in doc["recordings"].items():
        d = dict(d)
        n = len(d["score_rebased"]) if d.get("score_rebased") is not None else len(d["score_raw"])
        rng = np.random.default_rng([ROTATION_ROOT, seed, seed_of(str(d["run"]))])
        step = int(rng.integers(1, n)) if n > 1 else 0
        for c in ROTATED_FIELDS:
            if d.get(c) is not None:
                d[c] = np.roll(np.asarray(d[c]), step, axis=0)
        recordings[key] = d
    out["recordings"] = recordings
    return out


def run_seed_of():
    """The seed of a run in the draws keyed on the run: the frozen seed of the public table of run seeds, and the crc32
    of the public name for a run the table does not have."""
    import zlib
    from ros2_anomaly.data import name_order
    table = name_order.run_seeds()
    return lambda run: table[run] if run in table else zlib.crc32(run.encode())


def judge_document(entry, data_folder, doc: dict) -> dict:
    """The summary of the fixed thresholds on a bench document (every repetition and fold, as alarms/bench.judge)."""
    from ros2_anomaly.alarms.bench import FOLDS, BenchData, FixedThresholds, fit_and_judge
    from ros2_anomaly.evaluation.episodes import per_machine, recording_rows, summary
    data = BenchData(entry, data_folder, doc=doc)
    ctx = data.context()
    rows = []
    for rep in data.repetitions:
        for k in range(FOLDS):
            training, judged = data.view(rep, k)
            counts, _ = fit_and_judge(FixedThresholds, {}, training, judged, ctx, False)
            rows += recording_rows(entry.name, entry.fault_class, entry.reference, rep, k, [r.judged for r in judged], counts)
    R = pd.DataFrame(rows)
    return summary(R, per_machine(R))


def _rotation_job(job):
    from ros2_anomaly.alarms.bench import read_bench_file
    model, entry, data_folder, seed = job
    doc = rotated_bench_file(read_bench_file(Path(data_folder) / "scores" / f"{entry.key}.pkl"), seed, run_seed_of())
    s = judge_document(entry, data_folder, doc)
    return dict(model=model, seed=seed, area=s["area"], area_without_node=s["area_without_node"])


def shams_at_points(F: pd.DataFrame) -> tuple[int, str]:
    """(shams, how many of them have an alarm inside at each of the four points, a/b/c/d)."""
    from ros2_anomaly.evaluation.operating_points import POINT_LABELS
    x = F.groupby("point").apply(lambda q: q.groupby("sham").alarm_inside.mean().gt(0).sum(), include_groups=False).reindex(list(POINT_LABELS))
    return int(F.sham.nunique()), "/".join(str(int(z)) for z in x.values)


def checks_table(entries: list[tuple], data_folder, shams: dict, check_summary: pd.DataFrame | None,
                 processes: int = MAX_PROCESSES) -> tuple[pd.DataFrame, pd.DataFrame]:
    """entries: (model, rule, bench entry) of the list and of CHECKED_TOO; shams: {model: sham table of its judgement};
    check_summary: entry, rule, area, area_without_node of the check entries of the bench (CHECK_ENTRIES), or None.
    Returns the table of the checks and the areas of the rotated recordings per seed."""
    jobs = [(m, e, str(data_folder), s) for m, _, e in entries for s in ROTATION_SEEDS]
    with Pool(max(1, min(processes, MAX_PROCESSES, len(jobs)))) as p:
        R = pd.DataFrame(p.map(_rotation_job, jobs, chunksize=1))
    rows = []
    for m, rule, _ in entries:
        g = R[R.model == m]
        n, points = shams_at_points(shams[m])
        rows.append(dict(model=m, rule=rule, rotated_area_mean=100 * g.area.mean(), rotated_area_max=100 * g.area.max(),
                         rotated_area_without_node_mean=100 * g.area_without_node.mean(),
                         rotated_area_without_node_max=100 * g.area_without_node.max(), shams=n, shams_with_an_alarm_at_the_four_points=points))
    T = pd.DataFrame(rows)
    if check_summary is not None:
        for name in CHECK_ENTRIES:
            q = check_summary[check_summary.entry == name].iloc[0]
            T = pd.concat([T, pd.DataFrame([dict(model=f"check {name}", rule=q["rule"], rotated_area_mean=100 * q["area"],
                                                 rotated_area_without_node_mean=100 * q["area_without_node"])])], ignore_index=True)
    return T, R


# ---------------------------------------------------------------- the list against the launch shortlist of the class
def compare_with_the_launch(launch: list[tuple], new: list[tuple], draws: int = COMPARISON_DRAWS, seed: int = COMPARISON_SEED):
    """launch, new: (place, label, table per recording) of the six entries of the two lists. Per machine the counts at
    the point of one false alarm per hour and the area, with 95% intervals by resampling the boots inside every machine
    (the same draws for every entry); then the two lists, mean of the five with names and the one without, per machine
    and harmonic. Returns (entries, lists)."""
    from ros2_anomaly.evaluation.area import MACHINES, harmonic_mean
    from ros2_anomaly.evaluation.episodes import per_machine
    from ros2_anomaly.evaluation.intervals import boot_sums, weighted_area
    rng = np.random.default_rng(seed)
    ref = launch[0][2]
    boots = {m: sorted(ref[ref.machine == m].boot.unique()) for m in MACHINES}
    W = {m: rng.multinomial(len(boots[m]), np.full(len(boots[m]), 1 / len(boots[m])), size=draws).astype(float) for m in MACHINES}
    rows, boot = [], {}
    for which, items in (("launch", launch), ("new", new)):
        for place, label, R in items:
            S = boot_sums(R)
            M = per_machine(R).set_index("machine")
            row = dict(shortlist=which, place=place, entry=label, repetitions=int(R.repetition.nunique()))
            b = np.zeros((draws, len(MACHINES)))
            for i, m in enumerate(MACHINES):
                if S[m][0] != boots[m]:
                    raise ValueError(f"{label} {m}: the boots differ from those of the first entry")
                row[f"faults_{m}"] = M.loc[m, "faults"]
                row[f"caught_right_node_p1_{m}"] = M.loc[m, "caught_right_node_p1"]
                row[f"false_alarms_per_hour_p1_{m}"] = M.loc[m, "false_alarms_per_hour_p1"]
                row[f"area_{m}"] = M.loc[m, "area"]
                b[:, i] = [weighted_area(S[m], w) for w in W[m]]
            row["area"] = harmonic_mean([row[f"area_{m}"] for m in MACHINES])
            row["area_low"], row["area_high"] = np.nanpercentile([harmonic_mean(x) for x in b], [2.5, 97.5])
            boot[(which, place)] = b
            rows.append(row)
    T = pd.DataFrame(rows)
    five = ["1", "2", "3", "4", "5"]

    def stat(which, places):
        x = np.stack([boot[(which, p)] for p in places])
        return x.mean(0), np.array([[harmonic_mean(x[v, n]) for n in range(draws)] for v in range(x.shape[0])]).mean(0)
    L = []
    for places, label in ((five, "mean of the five with names"), ([WITHOUT_NAMES_PLACE], "without names")):
        a3, h3 = stat("launch", places)
        a4, h4 = stat("new", places)
        t3 = T[(T.shortlist == "launch") & T.place.isin(places)]
        t4 = T[(T.shortlist == "new") & T.place.isin(places)]
        for i, m in enumerate(list(MACHINES) + ["harmonic"]):
            if m == "harmonic":
                o3, o4, d = float(t3.area.mean()), float(t4.area.mean()), h4 - h3
            else:
                o3, o4, d = float(t3[f"area_{m}"].mean()), float(t4[f"area_{m}"].mean()), a4[:, i] - a3[:, i]
            per = m != "harmonic"
            L.append(dict(group=label, machine=m, caught_right_node_p1_launch=float(t3[f"caught_right_node_p1_{m}"].sum()) if per else np.nan,
                          caught_right_node_p1_new=float(t4[f"caught_right_node_p1_{m}"].sum()) if per else np.nan,
                          faults_per_entry=float(t3[f"faults_{m}"].iloc[0]) if per else np.nan,
                          false_alarms_per_hour_p1_launch=float(t3[f"false_alarms_per_hour_p1_{m}"].mean()) if per else np.nan,
                          false_alarms_per_hour_p1_new=float(t4[f"false_alarms_per_hour_p1_{m}"].mean()) if per else np.nan,
                          area_launch=o3, area_new=o4, difference=o4 - o3, low=float(np.nanpercentile(d, 2.5)), high=float(np.nanpercentile(d, 97.5))))
    return T, pd.DataFrame(L)


# ---------------------------------------------------------------- the complete table of the models of the class
DETECTOR_NOTES = {"topic_graph_relations": "new model of the class; defensible number of the choice among its variants: 36.8 or 50.3 (checker)",
                  "learned_column_pairs": "new model of the class; defensible number of the choice among its variants: 24.2 or 56.2 (checker)"}
NOT_JUDGED_AGAIN = "not judged again with the moving reference: "
OUTSIDE = "; outside the shortlist, launch numbers"
REASON_NOTES = (("name-free", "name-free lane: the representation too would have to be refitted per block"),
                ("pool", "the detector takes a parameter from the pool of each fold"),
                ("not feasible", "not feasible: the score depends on the length of the recording"))
PROCEDURE_LAUNCH, PROCEDURE_OUT, PROCEDURE_MOVING = "launch_numbers", "launch_numbers_out_of_the_race", PROTOCOL_MOVING
NO_SHAM = "no sham"


def short_reason(reason: str) -> str:
    for word, note in REASON_NOTES:
        if word in reason:
            return note
    return reason[:80]


def sham_points(F: pd.DataFrame | None) -> str:
    if F is None:
        return ""
    if not len(F.columns):
        return NO_SHAM
    return shams_at_points(F)[1] if len(F) else ""


def complete_table(pool, res, models: pd.DataFrame, new_units: pd.DataFrame, launch_list: list[dict], reasons: dict,
                   shams_of) -> pd.DataFrame:
    """Every model of the class (the models table, then the two detectors) in its best unit of the pool: place among
    the candidates, place in the list and in the launch shortlist, role, adapted, judged again with the moving
    reference, unit and procedure, areas, the counts at the point of one false alarm per hour, the shams at the four
    points and a note. models: model, role, fitted_on, launch_unit, launch_area, caught_right_node_p1_<m>, faults_<m>,
    false_alarms_per_hour_p1_<m>; launch_list: the launch shortlist of the class (model, configuration, rule, number);
    reasons: {model: why it is not judged again}; shams_of(model, unit index) -> sham table or None."""
    from ros2_anomaly.evaluation.area import MACHINES
    A, vt = res["A"], res["vt"]
    place = {_model_of(pool, u): str(i + 1) for i, u in enumerate(res["with_names"])}
    place.update({_model_of(pool, u): f"without_names {i + 1}" for i, u in enumerate(res["without_names"])})
    in_list = {_model_of(pool, u): (str(i + 1) if i < N_WITH else WITHOUT_NAMES_PLACE) for i, u in enumerate(res["sel"])}
    in_launch = {x["model"]: (str(i + 1) if i < N_WITH else WITHOUT_NAMES_PLACE) for i, x in enumerate(launch_list)}
    tab = models.set_index("model")
    names = list(pool.model_names)
    rows = []
    for m in list(tab.index) + [d for d, _ in DETECTORS]:
        mc = names.index(m) if m in names else None
        u0 = pool.best_of_model(vt, A, mc) if mc is not None else None
        t = tab.loc[m] if m in tab.index else None
        new = m in DETECTOR_NOTES
        adapted = (t is not None and t["fitted_on"] == "run") or new
        again = u0 is not None and _protocol_of(pool, u0) != PROTOCOL_LAUNCH
        role = "candidate" if new else str(t["role"])
        note = [DETECTOR_NOTES[m]] if new else []
        if m in ONE_OF_FOUR:
            note.append("one repetition of four")
        if t is not None and t["fitted_on"] == "run" and not again:
            note.append(NOT_JUDGED_AGAIN + short_reason(str(reasons.get(m, ""))) + OUTSIDE)
        if u0 is None and t is not None:
            area = float(t["launch_area"]) / 100 if t["launch_area"] > 1 else float(t["launch_area"])
            a3, unit, procedure = None, str(t["launch_unit"]), PROCEDURE_OUT
        else:
            area, a3 = float(vt[u0]), A[u0]
            unit = pool.units["configuration"][u0] + ", " + pool.units["rule"][u0]
            procedure = PROCEDURE_LAUNCH if _protocol_of(pool, u0) == PROTOCOL_LAUNCH else PROCEDURE_MOVING
        q = new_units[new_units.model == m]
        if len(q) and again:
            r_ = q[q.rule == pool.units["rule"][u0]].iloc[0]
            caught = "; ".join(f"{r_[f'caught_right_node_p1_{x}']:g} of {r_[f'faults_{x}']:g}" for x in MACHINES)
            false = "; ".join(f"{r_[f'false_alarms_per_hour_p1_{x}']:.2f}" for x in MACHINES)
        elif t is not None:
            caught = "; ".join(f"{t[f'caught_right_node_p1_{x}']:g} of {t[f'faults_{x}']:g}" for x in MACHINES)
            false = "; ".join(f"{t[f'false_alarms_per_hour_p1_{x}']:.2f}" for x in MACHINES)
        else:
            caught = false = ""
        shams = sham_points(shams_of(m, u0, again, new))
        rows.append(dict(model=m, place=place.get(m, ""), in_shortlist=in_list.get(m, ""), in_launch_shortlist=in_launch.get(m, ""), role=role,
                         adapted_on_run=adapted, judged_again=again, unit=unit, procedure=procedure, area=area,
                         area_tiago=None if a3 is None else a3[0], area_tiago_pro=None if a3 is None else a3[1],
                         area_simulation=None if a3 is None else a3[2], launch_area=None if t is None else t["launch_area"],
                         caught_right_node_p1=caught, false_alarms_per_hour_p1=false, shams=shams, note="; ".join(note)))
    T = pd.DataFrame(rows)
    return T.loc[T.area.fillna(-1).sort_values(ascending=False).index]


def independent_check(units: list[dict], detectors: dict, models: pd.DataFrame, shortlist: pd.DataFrame) -> str:
    """The list again without the rule of the pool: every adapted model in its best rule (area, then the arithmetic mean
    of the machines, then the order S, K23, K36, CU) from its tables per recording, the trained ones and those not judged
    again with their launch area; the candidates only. It must give the same entries as the shortlist."""
    from ros2_anomaly.evaluation.area import harmonic_mean
    from ros2_anomaly.evaluation.episodes import per_machine
    from ros2_anomaly.reproduce.step import WITHOUT_NAMES_PREFIX
    rows = []
    for x in units:
        M = per_machine(x["table"])
        rows.append(dict(model=x["model"], rule=x["rule"], value=harmonic_mean(list(M.area)), mean=float(M.area.mean())))
    for m, rule in DETECTORS:
        M = per_machine(detectors[m][0])
        rows.append(dict(model=m, rule=rule, value=harmonic_mean(list(M.area)), mean=float(M.area.mean())))
    N = pd.DataFrame(rows)
    N["o"] = N.rule.map({"S": 0, "K23": 1, "K36": 2, "CU": 3})
    best = N.sort_values(["model", "value", "mean", "o"], ascending=[True, False, False, True]).groupby("model").head(1).set_index("model")
    cand = models[models.role == "candidate"][["model", "fitted_on", "launch_area"]]
    cand = pd.concat([cand, pd.DataFrame([dict(model=m, fitted_on="run") for m, _ in DETECTORS])], ignore_index=True)
    again = set(best.index)
    cand["value"] = [best.loc[m, "value"] if m in again else (a / 100 if f != "run" else np.nan)
                     for m, f, a in zip(cand.model, cand.fitted_on, cand.launch_area)]
    cand["rule"] = [best.loc[m, "rule"] if m in again else PROTOCOL_LAUNCH for m in cand.model]
    cand = cand.dropna(subset=["value"]).sort_values("value", ascending=False)
    sn = cand.model.str.startswith(WITHOUT_NAMES_PREFIX)
    mine = [f"{m}|{r}|{100 * v:.1f}" for m, r, v in zip(cand[~sn].model.head(N_WITH), cand[~sn].rule.head(N_WITH), cand[~sn].value.head(N_WITH))]
    mine += [f"{m}|{r}|{100 * v:.1f}" for m, r, v in zip(cand[sn].model.head(N_WITHOUT), cand[sn].rule.head(N_WITHOUT), cand[sn].value.head(N_WITHOUT))]
    theirs = [f"{m}|{PROTOCOL_LAUNCH if p == PROTOCOL_LAUNCH else r}|{100 * a:.1f}" for m, r, p, a in
              zip(shortlist.model, shortlist.rule, shortlist.protocol, shortlist.area)]
    ok = mine == theirs
    return (f"[{'PASSED' if ok else 'NOT PASSED'}] independent check of the list: equal {ok}; first left out "
            f"{cand[~sn].model.iloc[N_WITH]} {100 * cand[~sn].value.iloc[N_WITH]:.1f}; second without names "
            f"{cand[sn].model.iloc[N_WITHOUT]} {100 * cand[sn].value.iloc[N_WITHOUT]:.1f}")


def read_shams(path) -> pd.DataFrame | None:
    """A sham table, None if there is no file, a table without columns if the file is empty."""
    path = Path(path)
    if not path.exists():
        return None
    try:
        return pd.read_csv(path, dtype={"entry": str})
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


# ---------------------------------------------------------------- the shortlist file of the class
SHORTLIST_SCHEMA = "extended_entries/2"
DATASETS = ("tiago", "tiago_pro", "simulation")
SOURCE_DETECTOR, SOURCE_LANE, SOURCE_LAUNCH = "detector", "moving_lane", "launch"


def _sha256(path) -> str:
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def thresholds_on_all_development(entry, data_folder, order: str = "keys") -> dict:
    """{machine: thresholds at the four nominal rates} of the fixed thresholds calibrated on the judged recording of
    every view of the development boots (development_calibration)."""
    from ros2_anomaly.alarms.bench import BenchData, FixedThresholds
    dev = BenchData(entry, data_folder)
    ctx = dev.context()
    m = FixedThresholds()
    m.fit([r.clean_view(False, False) for r in development_calibration(dev, order)], ctx)
    return {mac: [float(x) for x in np.asarray(m.thresholds[mac][0], float)] for mac in ctx.machines}


def shortlist_document(out: Path, models: pd.DataFrame, data_folder, detector_thresholds: dict, other_classes, launch_format,
                       written: str) -> dict:
    """The shortlist file of the class, from the outputs of the stage in out (shortlist.csv, nested_per_model.csv,
    nested_strict_per_model.csv, checks.csv): every entry numbered from FIRST_NUMBER with its procedure, its areas on
    the development boots and the two nested ones, its checks and its thresholds on all the development boots (the fixed
    thresholds on the judged recording of every view; for the two detectors the frozen thresholds of the detector, which
    the same calibration must give back). detector_thresholds: {model: file of the frozen thresholds (frozen_thresholds)};
    other_classes: the shortlist file of the other classes (its sha256 is recorded); launch_format: the shortlist in the
    format of the launch shortlist."""
    from ros2_anomaly.alarms.bench import Entry
    out = Path(out)
    L = pd.read_csv(out / "shortlist.csv")
    loose = pd.read_csv(out / "nested_per_model.csv").set_index("model")
    strict = pd.read_csv(out / "nested_strict_per_model.csv").set_index("model")
    ctl = pd.read_csv(out / "checks.csv").set_index("model")
    tab = models.set_index("model")
    checks, entries = [], []
    rules = dict(DETECTORS)
    for n, x in zip(range(FIRST_NUMBER, FIRST_NUMBER + N_WITH + N_WITHOUT), L.itertuples()):
        m = x.model
        new = m in rules
        launch = x.protocol == PROTOCOL_LAUNCH
        if new:
            entry = Entry(name=f"{m}@moving24", fault_class=CLASS, configuration=m, rule=rules[m], reference="moving24")
            mine = thresholds_on_all_development(entry, data_folder)
            f = Path(detector_thresholds[m])
            frozen = {mac: v["thresholds"] for mac, v in json.loads(f.read_text()).items()}
            same = all(np.allclose(mine[mac], frozen[mac], rtol=0, atol=1e-9) for mac in DATASETS)
            checks.append(f"[{'PASSED' if same else 'NOT PASSED'}] {m}: the fixed thresholds on the 119 recordings scored out of sample "
                          f"give back the frozen thresholds of the detector ({f.name}): {same}")
            thresholds = dict(procedure=f"fixed thresholds, rule {rules[m]}, rows of the moving reference of 24 windows, on the 119 "
                                        "development recordings scored out of sample",
                              per_machine={mac: frozen[mac] for mac in DATASETS}, frozen_file=str(f), sha256_frozen_file=_sha256(f))
            closed = ("from the frozen detector (ros2_anomaly/detectors/broken_correlation/topic_graph.py, relations and moving scales "
                      "frozen on all the development boots), applied to the closed runs: it needs the columns of every session and the "
                      "graph.json of every closed session") if m == "topic_graph_relations" else \
                     ("from the frozen detector (ros2_anomaly/detectors/broken_correlation/learned_pairs.py, the bench of the pairs frozen on "
                      "all the development boots), applied to the closed runs: it needs the cube of every closed session")
        elif launch:
            thresholds = dict(procedure="launch numbers (first reference): the entry of the launch shortlist, already judged on the "
                                        "test boots of the launch shortlist", per_machine=None)
            closed = "those of the launch, already used for the launch shortlist on the test boots: no new score"
        else:
            entry = class_entry(m, x.configuration, x.rule)
            thresholds = dict(procedure=f"fixed thresholds, rule {x.rule}, rows of the moving reference of 24 windows, on all the 119 "
                                        "development recordings",
                              per_machine=thresholds_on_all_development(entry, data_folder))
            closed = ("from the lane of the model with the moving reference of 24 windows, applied to the closed runs as for the adapted "
                      "entries of the Step")
        t = tab.loc[m] if m in tab.index else None
        fitted_run = bool(t is not None and t["fitted_on"] == "run")
        entries.append(dict(number=n, fault_class=CLASS, class_specialist=(n == FIRST_NUMBER), model=m,
                            without_names=bool(str(m).startswith("name_free_")), configuration=x.configuration, rule=x.rule,
                            training=("all_three" if str(x.configuration).endswith("@all_three") else "single_machine"),
                            source=(SOURCE_LANE if fitted_run else SOURCE_DETECTOR if new else SOURCE_LAUNCH),
                            adapted_on_run=fitted_run, supervised=bool(t is not None and t["fitted_on"] == "labels"),
                            repetitions=(1 if m in ONE_OF_FOUR or new or fitted_run else 4),
                            repetitions_note=("one repetition of four (the launch had four)" if m in ONE_OF_FOUR else None),
                            reference=("P0" if launch else "moving24"), place=str(x.place),
                            procedure=("launch numbers" if launch else "fixed thresholds with the moving reference of 24 windows"),
                            datasets=list(DATASETS), machines=list(DATASETS),
                            development_area=dict(per_machine={"tiago": x.area_tiago, "tiago_pro": x.area_tiago_pro,
                                                               "simulation": x.area_simulation},
                                                  harmonic_mean=x.area, nested_as_the_launch_shortlist=float(loose.loc[m, "nested"]),
                                                  nested_with_nothing_of_the_judged_fold=float(strict.loc[m, "nested"]),
                                                  source=str(out / "shortlist.csv")),
                            checks=dict(rotated_area_mean=float(ctl.loc[m, "rotated_area_mean"]), rotated_area_max=float(ctl.loc[m, "rotated_area_max"]),
                                        shams_with_an_alarm_at_the_four_points=str(ctl.loc[m, "shams_with_an_alarm_at_the_four_points"])),
                            thresholds_on_all_the_development=thresholds, scores_on_the_closed_runs=closed))
    return dict(schema=SHORTLIST_SCHEMA,
                what=("Shortlist of the Broken Correlation on the development boots: the rule of the launch shortlist (five candidates that read "
                      "node names and the best one that does not, every model in its best unit, harmonic mean over the machines); trained "
                      "models with the launch numbers; models adapted on the recording with the moving reference of 24 windows and the fixed "
                      "thresholds; the topic-graph relations (K36) and the learned column pairs (S) as new candidates."),
                declaration="declared in the method log before the numbers were computed",
                shortlist=dict(file=str(out / "shortlist.csv"), sha256=_sha256(out / "shortlist.csv"), launch_format=str(launch_format),
                               sha256_launch_format=_sha256(launch_format)),
                entries_of_the_other_classes=dict(file=str(other_classes), sha256=_sha256(other_classes)),
                checks=checks, written=written, entries=entries)


# ---------------------------------------------------------------- the stage
def shortlist_stage(a) -> dict:
    """Writes in a.out every output of the shortlist of the class (python -m ros2_anomaly.reproduce.correlation shortlist)."""
    import time
    from ros2_anomaly.alarms.bench import Entry
    from ros2_anomaly.evaluation.episodes import read_recording_table
    from ros2_anomaly.reproduce import step
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    order = step.launch_order_key()
    base = launch_pool_of_the_class(Path(a.launch_tensors), Path(a.launch_units), Path(a.launch_all_units), sort_key=order)
    models = pd.read_csv(a.models)
    launch = json.loads(Path(a.launch_shortlist).read_text())
    launch_entries = {int(x["number"]): x["configuration"] for x in launch["entries"]}
    units = class_judgements(a.judgements, order)
    detectors = detector_judgements(a.new_models)
    new, NU = new_class_units(units, detectors)
    NU.to_csv(out / "new_units.csv", index=False, float_format=CSV_6)
    adapted = set(models.loc[models.fitted_on == "run", "model"])
    pool = class_pool(base, new, adapted, sort_key=order)
    res = class_shortlist(pool)
    shortlist_rows(pool, res).to_csv(out / "shortlist.csv", index=False, float_format=CSV_6)
    rankings(pool, res).to_csv(out / "rankings_first_20.csv", index=False, float_format=CSV_6)
    (out / "nested_loose.json").write_text(json.dumps(nested_loose(pool, res), indent=1))
    nested_per_model_rows(pool, res).to_csv(out / "nested_per_model.csv", index=False, float_format=CSV_6)
    lines = [check_launch_shortlist(base, launch["nested"] | {"units": [f"{x['configuration']}|{x['rule']}" for x in launch["entries"]]})]
    # the nested choice with nothing of the judged fold
    strict_judgements(strict_jobs(units, launch_entries), a.data, out / "strict", a.processes)
    doc, PM = nested_strict(pool, new, out / "strict")
    PM.to_csv(out / "nested_strict_per_model.csv", index=False, float_format=CSV_6)
    (out / "nested_strict.json").write_text(json.dumps(doc, indent=1))
    # the checks next to the entries
    L = pd.read_csv(out / "shortlist.csv")
    launch_by_unit = {(x["configuration"], x["rule"]): int(x["number"]) for x in launch["entries"]}
    LJ = Path(a.launch_judgements)
    launch_shams = read_shams(LJ / "shams.csv")
    judged_folder = {x["entry"]: x["folder"] for x in units}

    def bench_entry(m, conf, rule, protocol):
        if m in dict(DETECTORS):
            return Entry(name=f"{m}@moving24", fault_class=CLASS, configuration=m, rule=rule, reference="moving24")
        if protocol == PROTOCOL_LAUNCH:
            return Entry(name=f"{launch_by_unit[(conf, rule)]:02d}", fault_class=CLASS, configuration=conf, rule=rule, reference="P0")
        return class_entry(m, conf, rule)

    def shams_of_entry(m, conf, rule, protocol):
        if m in dict(DETECTORS):
            return detectors[m][1]
        if protocol == PROTOCOL_LAUNCH:
            n = f"{launch_by_unit[(conf, rule)]:02d}"
            return launch_shams[launch_shams.entry == n]
        return read_shams(judged_folder[class_entry(m, conf, rule).name] / "shams.csv")
    listed = [(x.model, x.rule, bench_entry(x.model, x.configuration, x.rule, x.protocol)) for x in L.itertuples()]
    shams = {x.model: shams_of_entry(x.model, x.configuration, x.rule, x.protocol) for x in L.itertuples()}
    conf_of = {x["model"]: x["configuration"] for x in units}
    for m, rule in CHECKED_TOO:
        listed.append((m, rule, class_entry(m, conf_of[m], rule)))
        shams[m] = shams_of_entry(m, conf_of[m], rule, PROTOCOL_MOVING)
    summary = pd.read_csv(a.check_summary) if a.check_summary else None
    T, R = checks_table(listed, a.data, shams, summary, a.processes)
    T.to_csv(out / "checks.csv", index=False, float_format=CSV_2)
    R.to_csv(out / "rotated_per_seed.csv", index=False, float_format=CSV_6)
    # the list against the launch shortlist of the class
    LR = read_launch_tables(LJ)
    old = [(str(i + 1) if i < N_WITH else WITHOUT_NAMES_PLACE, f"{x['configuration']} {x['rule']} (launch)",
            LR[LR.entry == f"{int(x['number']):02d}"]) for i, x in enumerate(launch["entries"])]
    newer = []
    for x in L.itertuples():
        if x.model in dict(DETECTORS):
            R_ = detectors[x.model][0]
        elif x.protocol == PROTOCOL_LAUNCH:
            R_ = LR[LR.entry == f"{launch_by_unit[(x.configuration, x.rule)]:02d}"]
        else:
            R_ = read_judgement_folder(judged_folder[class_entry(x.model, x.configuration, x.rule).name])[1]
        newer.append((str(x.place), f"{x.model} {x.rule} ({'launch' if x.protocol == PROTOCOL_LAUNCH else 'moving'})", R_))
    CE, CL = compare_with_the_launch(old, newer)
    CE.to_csv(out / "comparison_entries.csv", index=False, float_format=CSV_4)
    CL.to_csv(out / "comparison_lists.csv", index=False, float_format=CSV_4)
    # the complete table and the independent check
    reasons = json.loads(Path(a.reasons).read_text()) if a.reasons else {}

    def shams_of(m, u0, again, new_model):
        if new_model:
            return detectors[m][1]
        if again:
            f = Path(a.judgements) / class_entry(m, pool.units["configuration"][u0], pool.units["rule"][u0]).name / "shams.csv"
            return read_shams(f)
        if u0 is not None:
            n = launch_by_unit.get((pool.units["configuration"][u0], pool.units["rule"][u0]))
            if n in LAUNCH_ENTRY_NUMBERS:
                return launch_shams[launch_shams.entry == f"{n:02d}"]
        return None
    launch_list = [dict(model=x["model"]) for x in launch["entries"]]
    complete_table(pool, res, models, NU, launch_list, reasons, shams_of).to_csv(out / "complete_table.csv", index=False, float_format=CSV_4)
    lines.append(independent_check(units, detectors, models, L))
    (out / "checks.txt").write_text("\n".join(lines) + "\n")
    # the shortlist file
    thresholds = dict(x.split("=", 1) for x in a.detector_thresholds.split(","))
    doc = shortlist_document(out, models, a.data, thresholds, a.other_classes, a.launch_format, time.strftime("%Y-%m-%dT%H:%M:%S"))
    f = out / "shortlist.json"
    f.write_text(json.dumps(doc, indent=1, ensure_ascii=False, default=float) + "\n")
    (out / "shortlist.json.sha256").write_text(f"{_sha256(f)}  {f}\n")
    return dict(lines=lines, shortlist=[(e["number"], e["model"], e["rule"]) for e in doc["entries"]])


def launch_pool_of_the_class(tensors: Path, units: Path, all_units: Path, sort_key=None):
    """The pool of the launch units of the class, as step.launch_pool, with the table of the units read as text: the role
    of the null models is null, which a default reading would turn into a missing value."""
    from ros2_anomaly.evaluation.area import JudgementTensors
    from ros2_anomaly.evaluation.nested import UnitPool
    return UnitPool.from_tables(JudgementTensors.load(tensors), pd.read_csv(units, dtype=str, keep_default_na=False),
                                pd.read_csv(all_units), sort_key=sort_key)


def read_launch_tables(folder) -> pd.DataFrame:
    """The table per recording of the entries of the launch shortlist judged with the fixed thresholds."""
    from ros2_anomaly.evaluation.episodes import read_recording_table
    from ros2_anomaly.reproduce.step import from_file_columns
    return from_file_columns(read_recording_table(Path(folder) / "per_recording.csv.gz"))


def add_shortlist_parser(sub):
    s = sub.add_parser("shortlist", help="the shortlist of the class, its nested numbers, checks, complete table and file")
    s.add_argument("--launch-tensors", required=True, help="the judgement tensors of the launch units of the class (.npz)")
    s.add_argument("--launch-units", required=True, help="the launch units of the class in the order of the tensors (CSV)")
    s.add_argument("--launch-all-units", required=True, help="every launch unit of the class with its areas (CSV)")
    s.add_argument("--models", required=True, help="the models of the class (CSV: model, role, fitted_on, launch_unit, launch_area, counts)")
    s.add_argument("--launch-shortlist", required=True, help="the launch shortlist of the class (JSON: entries, nested)")
    s.add_argument("--judgements", required=True, help="the folder written by judge_class_units")
    s.add_argument("--new-models", required=True, help="the judgements of the two detectors (<model>/per_recording.csv.gz, shams.csv)")
    s.add_argument("--launch-judgements", required=True, help="the launch shortlist entries judged with the fixed thresholds")
    s.add_argument("--data", required=True, help="the bench data folder (scores/, shams/, boots.json)")
    s.add_argument("--check-summary", default="", help="the areas of the check entries of the bench (CSV)")
    s.add_argument("--reasons", default="", help="JSON {model: why it is not judged again with the moving reference}")
    s.add_argument("--detector-thresholds", required=True, help="topic_graph_relations=FILE,learned_column_pairs=FILE")
    s.add_argument("--other-classes", required=True, help="the shortlist file of the other classes")
    s.add_argument("--launch-format", required=True, help="the shortlist in the format of the launch shortlist")
    s.add_argument("--out", required=True)
    s.add_argument("--processes", type=int, default=MAX_PROCESSES)
    return s


register_with_test_boots()

if __name__ == "__main__":
    sys.exit(main())
