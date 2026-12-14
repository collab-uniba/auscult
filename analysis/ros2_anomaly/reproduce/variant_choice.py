"""The choice among the variants of a detector made inside the folds, with nothing of the judged fold: the nested area
of the two models of the Broken Correlation fitted on the development boots.

Each of the two models was written with variants (twelve of the topic-graph relations, nine of the learned column
pairs). For a judged fold k and every variant, the training recordings of fold k (each scored by a model that saw
neither k nor its own fold t) are judged fold by fold: the recordings of t with the fixed thresholds calibrated on the
folds other than k and t. A criterion is computed on these inner judgements of the four folds together, and the variant
with the best value wins fold k (on a tie the first of the list); its judgement of fold k, with the thresholds of all
the training recordings, is the one that counts. The areas of the chosen judgements over the five folds give the
nested area of the choice. Three criteria:

    area             the harmonic mean over the machines of the area of the inner judgements (it uses the faults of
                     the training folds; a value that is not finite counts as zero)
    arithmetic_mean  the arithmetic mean over the machines of the same areas
    clean_rate       how close the realised rate of false episodes is to the nominal one at the four points, without
                     labels: minus the mean over machines and points of |log(max(episodes, 0.5) / clean hours / nominal)|

Next to the choice, the expected area with the ties drawn at random (every combination of the tied variants of the
five folds, or 400 of them drawn with a fixed seed when there are more) and every variant alone.

Usage: python -m ros2_anomaly.reproduce.variant_choice --data DATA --model topic_graph_relations --out FOLDER
writes FOLDER/<model>.csv (one row per criterion and per variant alone) and FOLDER/<model>_choices.csv (the variant
chosen in every fold, with the value of the criterion for every variant). DATA is a bench data folder (scores/,
boots.json) with the bench files <configuration>__moving24.pkl of the variants.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from ros2_anomaly.evaluation.area import MACHINES, harmonic_mean, log_area
from ros2_anomaly.evaluation.operating_points import NOMINAL_RATES, POINT_LABELS

REFERENCE = "moving24"
FAULT_CLASS = "broken_correlation"
CRITERIA = ("area", "arithmetic_mean", "clean_rate")
TIE_TOLERANCE = 1e-9
TIE_DRAWS, TIE_SEED = 400, 1
FLOOR_EPISODES = 0.5
MAX_PROCESSES = 4
ALONE = "alone "
# the variants of each model, in the order that breaks the ties: (configuration, persistence rule)
VARIANTS = {
    "topic_graph_relations": (
        ("topic_graph_population", "K36"), ("topic_graph_population_median6", "K36"), ("topic_graph_moving_level", "K36"),
        ("topic_graph_links_only", "K36"), ("topic_graph_inside_nodes_only", "K36"), ("topic_graph_population_completed", "K36"),
        ("topic_graph_moving", "K36"), ("topic_graph_relations", "K36"), ("topic_graph_moving_median6", "K36"),
        ("topic_graph_population_start_screen", "K36"), ("topic_graph_links_only_moving", "K36"),
        ("topic_graph_links_only_moving_completed", "K36")),
    "learned_column_pairs": (
        ("learned_column_pairs_population", "S"), ("learned_column_pairs_population_no_memory", "K36"),
        ("learned_column_pairs_population_long_memory", "S"), ("learned_column_pairs_start_centre", "S"),
        ("learned_column_pairs_peer_prediction", "S"), ("column_univariate_population", "S"),
        ("column_univariate_start_centre", "S"), ("learned_column_pairs", "S"), ("column_univariate_recent_centre", "S")),
}


def variant_entry(configuration: str, rule: str):
    from ros2_anomaly.alarms.bench import Entry
    return Entry(name=f"{configuration}@{REFERENCE}", fault_class=FAULT_CLASS, configuration=configuration, rule=rule,
                 reference=REFERENCE)


def machine_numbers(R: pd.DataFrame) -> dict:
    """The area of every machine with faults (catches with the right node against false episodes per clean hour, the
    recordings of the table together), the catches with the right node and the false alarms per hour at the point of
    one per hour, and the harmonic mean of the areas; areas in points."""
    out, areas = {}, []
    for m in MACHINES:
        g = R[R.machine.astype(str) == m]
        if not len(g):
            continue
        reps = sorted(g.repetition.unique())
        X = np.zeros((len(reps), len(POINT_LABELS)))
        Y = np.full((len(reps), len(POINT_LABELS)), np.nan)
        for i, rep in enumerate(reps):
            q = g[g.repetition == rep]
            e = q[q.event.astype(bool)]
            for j, p in enumerate(POINT_LABELS):
                X[i, j] = q[f"episodes_{p}"].sum() / q.clean_hours.sum()
                if len(e):
                    Y[i, j] = e[f"right_node_{p}"].astype(bool).mean()
        if np.isnan(Y).all():
            continue
        a = float(log_area(X.mean(0), np.nanmean(Y, 0)))
        e = g[g.event.astype(bool)]
        out[f"area_{m}"] = 100 * a
        out[f"right_node_p1_{m}"] = float(e["right_node_p1"].astype(bool).sum() / len(reps))
        out[f"false_alarms_per_hour_p1_{m}"] = float(X.mean(0)[POINT_LABELS.index("p1")])
        areas.append(a)
    out["area"] = 100 * harmonic_mean(areas)
    return out


def clean_rate(R: pd.DataFrame) -> float:
    """Minus the mean distance, on a log scale, of the realised rate of false episodes from the nominal one."""
    err = []
    for m in MACHINES:
        g = R[R.machine.astype(str) == m]
        if not len(g):
            continue
        hours = g.clean_hours.sum()
        for j, p in enumerate(POINT_LABELS):
            x = max(g[f"episodes_{p}"].sum(), FLOOR_EPISODES) / hours
            err.append(abs(np.log(x / NOMINAL_RATES[j])))
    return -float(np.mean(err))


def judge_variant(entry, data_folder, doc: dict | None = None, repetition: int = 0) -> dict:
    """For every judged fold k: the three criteria on the inner judgements without k, and the rows of the judgement of k."""
    from ros2_anomaly.alarms.bench import FOLDS, BenchData, FixedThresholds, fit_and_judge
    from ros2_anomaly.evaluation.episodes import recording_rows
    data = BenchData(entry, Path(data_folder), doc=doc)
    ctx = data.context()
    out = {}
    for k in range(FOLDS):
        training, judged = data.view(repetition, k)
        inner = []
        for t in sorted({r.fold for r in training}):
            on_t = [r for r in training if r.fold == t]
            counts, _ = fit_and_judge(FixedThresholds, {}, [r for r in training if r.fold != t], on_t, ctx, False)
            inner += recording_rows(entry.name, entry.fault_class, entry.reference, 0, t, [r.judged for r in on_t], counts)
        Ri = pd.DataFrame(inner)
        numbers = machine_numbers(Ri)
        a = numbers["area"]
        by_machine = [v for c, v in numbers.items() if c.startswith("area_")]
        counts, _ = fit_and_judge(FixedThresholds, {}, training, judged, ctx, False)
        rows = recording_rows(entry.name, entry.fault_class, entry.reference, 0, k, [r.judged for r in judged], counts)
        out[k] = dict(area=a if np.isfinite(a) else 0.0, arithmetic_mean=float(np.mean(by_machine)) if by_machine else 0.0,
                      clean_rate=clean_rate(Ri), rows=rows)
    return out


def _job(job):
    configuration, rule, data_folder = job
    return configuration, rule, judge_variant(variant_entry(configuration, rule), data_folder)


def choose(variants, results: dict, folds: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The choice in every fold for each criterion, its nested numbers, and every variant alone. `results` maps
    (configuration, rule) to the output of judge_variant."""
    table, choices = [], []
    for criterion in CRITERIA:
        rows, ties = [], []
        for k in range(folds):
            value = np.array([results[v][k][criterion] for v in variants])
            best = int(np.argmax(value))
            tied = [i for i in range(len(variants)) if abs(value[i] - value[best]) < TIE_TOLERANCE]
            ties.append(tied)
            choices.append(dict(criterion=criterion, fold=k, choice=f"{variants[best][0]}:{variants[best][1]}", ties=len(tied),
                                values=json.dumps({f"{c}:{r}": round(float(x), 3) for (c, r), x in zip(variants, value)})))
            rows += results[variants[best]][k]["rows"]
        numbers = machine_numbers(pd.DataFrame(rows))
        combos = list(itertools.product(*ties))
        if len(combos) > TIE_DRAWS:
            rng = np.random.default_rng(TIE_SEED)
            combos = [combos[i] for i in rng.choice(len(combos), TIE_DRAWS, replace=False)]
        at_random = [machine_numbers(pd.DataFrame([r for k in range(folds) for r in results[variants[c[k]]][k]["rows"]]))["area"]
                     for c in combos]
        table.append(dict(criterion=criterion, tie_combinations=len(combos), area_ties_at_random=round(float(np.mean(at_random)), 2),
                          **{c: round(v, 2) for c, v in numbers.items()}))
    for v in variants:
        numbers = machine_numbers(pd.DataFrame([r for k in range(folds) for r in results[v][k]["rows"]]))
        table.append(dict(criterion=f"{ALONE}{v[0]}:{v[1]}", **{c: round(x, 2) for c, x in numbers.items()}))
    return pd.DataFrame(table), pd.DataFrame(choices)


def variant_choice(model: str, data_folder, processes: int = MAX_PROCESSES) -> tuple[pd.DataFrame, pd.DataFrame]:
    variants = list(VARIANTS[model])
    jobs = [(c, r, str(data_folder)) for c, r in variants]
    with Pool(max(1, min(processes, MAX_PROCESSES, len(jobs)))) as p:
        results = {(c, r): o for c, r, o in p.imap_unordered(_job, jobs, chunksize=1)}
    return choose(variants, results)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ros2_anomaly.reproduce.variant_choice")
    ap.add_argument("--data", required=True, help="the bench data folder (scores/<configuration>__moving24.pkl, boots.json)")
    ap.add_argument("--model", required=True, choices=sorted(VARIANTS))
    ap.add_argument("--out", required=True, help="the folder of the outputs (created if missing)")
    ap.add_argument("--processes", type=int, default=MAX_PROCESSES)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in (out / f"{a.model}.csv", out / f"{a.model}_choices.csv"):
        if f.exists():
            raise SystemExit(f"{f} already exists")
    table, choices = variant_choice(a.model, Path(a.data), a.processes)
    table.to_csv(out / f"{a.model}.csv", index=False)
    choices.to_csv(out / f"{a.model}_choices.csv", index=False)
    print(table[["criterion", "area"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
