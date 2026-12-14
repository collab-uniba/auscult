"""AUF1@k, AUP@k and AUR@k corrected for chance for the broken correlation entries judged with the moving reference of 24
windows and the fixed thresholds: the detectors fitted on the run that the moving reference judged again, and the two new
models fitted on the boots; and the same measures for the step detectors fitted on the run that the moving reference
judged again, each with the unit and the procedure of the step stage (step_measures, option --step).

The measures are those of the launch (evaluation.measures_at_k.corrected_for_chance with the order of the per-list
tables), on the same objects: a negative for every stretch of ceil(12 / stride) clean windows before the fault, the largest
decision score of the stretch; a positive for every recording with a fault of the class, the largest decision score over
the ceil(12 / stride) windows from the first one that lies at least half in the fault, true when the recording is caught
with the right node at the strictest operating point that catches it. The means are those of the launch: per fold and
machine the mean over the repetitions, per fold the mean over the machines, then mean and deviation (divisor n - 1) over
the valid folds; on the union of the folds, per machine the mean over the repetitions, then the mean over the machines.
The machines are always taken in the order of evaluation.area.MACHINES.

Three things come from the stages of the alarms instead of the judge of the launch: the scores, from the bench files
(bench/scores/<key>.pkl, the rebased score of every window from the first one after the reference); the catches with the
right node, from the per-recording judgements of the bench; and, for the rules CU and G, the decision score, the best of
S, K23 and K36 for the raw AUF1 on the union of the folds.

Check (the module stops when it fails): on the bench files with the scores of the launch (first reference protocol) and
the judgements of the bench on that protocol, for the launch units of the detectors fitted on the run whose
configuration the bench has, the measures are those of the launch (mean and deviation over the folds and the measures on
the union of the folds), within 1e-6.
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ros2_anomaly.evaluation.area import MACHINES
from ros2_anomaly.evaluation.episodes import read_recording_table
from ros2_anomaly.evaluation.measures_at_k import corrected_for_chance
from ros2_anomaly.evaluation.persistence import decision_scores
from ros2_anomaly.reports import paper_names
from ros2_anomaly.reports.common import sha256_of

POINTS = ("p1over6", "p1over3", "p1", "p6")
TRANSFORMS = ("S", "K23", "K36")
WINDOW_SECONDS, STRETCH_ROWS = 10.0, 12
MEASURES = ("auf1", "aup", "aur")
NEW_MODELS = {"topic_graph_relations": dict(rule="K36"), "learned_column_pairs": dict(rule="S")}
NO_MEASURE = "no positive or no valid fold"


def bench_key(configuration: str, reference: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", configuration) + "__" + reference


def raw_auf1(score, positive, true_positive) -> float:
    """The raw AUF1@k (a share, not corrected), to choose the decision score of the rules CU and G."""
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


def true_catches(judgements: pd.DataFrame) -> dict:
    """repetition -> runs caught with the right node at the strictest point that catches them."""
    g = judgements[judgements.event.astype(bool)]
    out = {}
    for x in g.itertuples():
        for p in POINTS:
            if bool(getattr(x, f"caught_{p}")):
                if bool(getattr(x, f"right_node_{p}")):
                    out.setdefault(int(x.repetition), set()).add(str(x.run))
                break
    return out


def objects(doc: dict, fault_class: str = "broken_correlation") -> list:
    """For every judged recording of every (repetition, fold) of a bench file: fold, machine, the negatives and the
    positive of every decision score."""
    out = []
    for (rep, fold), view in sorted(doc["views"].items()):
        for key in view["judged"]:
            d = doc["recordings"][key]
            assert int(d["fold"]) == int(fold) and d["role"] == "judged", key
            stride = int(d["stride"])
            nr = int(np.ceil(STRETCH_ROWS / stride))
            w = np.asarray(d["window"], int)
            o = np.argsort(w, kind="stable")
            w, s = w[o], np.asarray(d["score_rebased"], float)[o]
            t0, t1 = (w - stride + 1) * WINDOW_SECONDS, (w + 1) * WINDOW_SECONDS
            assert np.allclose(t0, np.asarray(d["t0"], float)[o]) and np.allclose(t1, np.asarray(d["t1"], float)[o]), key
            if d["long_clean"]:
                clean_before = np.ones(len(w), bool)
                share = np.zeros(len(w))
            else:
                a, b = float(d["start_s"]), float(d["end_s"])
                share = np.clip(np.minimum(t1, b) - np.maximum(t0, a), 0, None) / (t1 - t0)
                clean_before = (share == 0) & (t1 <= a)
            T = decision_scores(s)
            ip = np.flatnonzero(clean_before)
            nb = len(ip) // nr
            neg = {tr: (T[tr][ip[:nb * nr]].reshape(nb, nr).max(1) if nb else np.zeros(0)) for tr in TRANSFORMS}
            pos = None
            if not d["long_clean"] and d["fault_class"] == fault_class:
                inside = np.flatnonzero(share >= 0.5)
                rows = (w >= w[inside[0]]) & (w <= w[inside[0]] + (nr - 1) * stride) if len(inside) else np.zeros(len(w), bool)
                pos = {tr: (float(T[tr][rows].max()) if rows.any() else -np.inf) for tr in TRANSFORMS}
            out.append(dict(rep=int(rep), run=str(d["run"]), fold=int(fold), machine=str(d["machine"]), neg=neg, pos=pos))
    return out


def count(objs: list, true: dict, transform: str) -> dict:
    """The measures of one decision score: on the union of the folds and per fold."""
    def listing(selected):
        sc, ep, tp = [], [], []
        for o in selected:
            n_ = o["neg"][transform]
            sc.append(np.r_[n_]); ep.append(np.zeros(len(n_), int)); tp.append(np.zeros(len(n_), int))
            if o["pos"] is not None:
                sc.append(np.r_[o["pos"][transform]]); ep.append(np.r_[1]); tp.append(np.r_[int(o["run"] in true.get(o["rep"], ()))])
        sc = np.concatenate(sc) if sc else np.zeros(0)
        sc = np.where(sc == -np.inf, -1e300, np.where(sc == np.inf, 1e300, sc))
        return sc, (np.concatenate(ep) if ep else np.zeros(0, int)), (np.concatenate(tp) if tp else np.zeros(0, int))
    present = {o["machine"] for o in objs}
    machines = [m for m in MACHINES if m in present]
    reps = sorted({o["rep"] for o in objs})
    r = {}
    per_machine, raw = [], []
    for m in machines:
        vn, vg = [], []
        for rp in reps:
            sc, ep, tp = listing([o for o in objs if o["machine"] == m and o["rep"] == rp])
            if len(sc):
                vn.append(corrected_for_chance(sc, ep, tp)); vg.append(raw_auf1(sc, ep, tp))
        if vn:
            per_machine.append({q: float(np.mean([d[q] for d in vn])) for q in ("AUF1", "AUP", "AUR")}); raw.append(float(np.mean(vg)))
    for q in ("AUF1", "AUP", "AUR"):
        r[f"{q.lower()}_at_k_node"] = float(np.mean([d[q] for d in per_machine])) if per_machine else np.nan
    r["auf1_at_k_raw_union"] = float(np.nanmean(raw)) if raw else np.nan
    values = {}
    for k in sorted({o["fold"] for o in objs}):
        for m in machines:
            vs = []
            for rp in reps:
                sc, ep, tp = listing([o for o in objs if o["fold"] == k and o["machine"] == m and o["rep"] == rp])
                if len(sc):
                    vs.append(corrected_for_chance(sc, ep, tp))
            if vs:
                values[(k, m)] = {q: (float(np.nanmean([d[q] for d in vs])) if any(d[q] == d[q] for d in vs) else np.nan) for q in ("AUF1", "AUP", "AUR")}
    for q in ("AUF1", "AUP", "AUR"):
        per_k = []
        for k in sorted({a for a, _ in values}):
            v = [values[(a, m)][q] for (a, m) in values if a == k and values[(a, m)][q] == values[(a, m)][q]]
            if v:
                per_k.append(float(np.mean(v)))
        r[f"{q.lower()}_at_k_fold_mean"] = float(np.mean(per_k)) if per_k else np.nan
        r[f"{q.lower()}_at_k_fold_std"] = float(np.std(per_k, ddof=1)) if len(per_k) > 1 else np.nan
        r[f"{q.lower()}_at_k_fold_valid"] = len(per_k)
    return r


def unit(name: str, bench_file: Path, judgements: pd.DataFrame, rule: str, transform: str | None, extra: dict,
         fault_class: str = "broken_correlation") -> dict:
    """The measures of one entry; the recordings of the bench file and of the judgement are the same."""
    assert len(judgements) and set(judgements.fault_class) == {fault_class}, name
    true = true_catches(judgements)
    with open(bench_file, "rb") as h:
        objs = objects(pickle.load(h), fault_class)
    keys_file = {(o["rep"], o["run"]) for o in objs}
    keys_judged = {(int(a), str(b)) for a, b in zip(judgements.repetition, judgements.run)}
    assert keys_file == keys_judged, (name, len(keys_file), len(keys_judged))
    trials = {}
    if transform is None:
        if rule in TRANSFORMS:
            transform = rule
        else:
            trials = {x: count(objs, true, x)["auf1_at_k_raw_union"] for x in TRANSFORMS}
            transform = max(TRANSFORMS, key=lambda x: (trials[x] if trials[x] == trials[x] else -np.inf, -TRANSFORMS.index(x)))
    r = count(objs, true, transform)
    r.update(entry=name, rule=rule, transform=transform, repetitions=len({o["rep"] for o in objs}), recordings=len(objs),
             positives=sum(o["pos"] is not None for o in objs), true_positives=sum(len(v) for v in true.values()),
             **{f"auf1_at_k_raw_union_{x}": v for x, v in trials.items()}, **extra)
    return r


def _checked(root: Path, folder: str, name: str) -> Path:
    fingerprints = json.loads((root / folder / "run_index.json").read_text())["fingerprints"]
    assert fingerprints[name] == sha256_of(root / folder / name), (folder, name)
    return root / folder / name


def measures(stage_outputs: Path, model_order: list | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """(the measures of the entries with the moving reference, the measures of the check on the first protocol, the check).
    model_order: the order of the detectors in the check, as the launch sorted them (by default the order of the
    per-model table)."""
    root = Path(stage_outputs)
    pm = pd.read_csv(_checked(root, "judge/harmonic", "per_model_broken_correlation.csv"), keep_default_na=False, na_values=[""]).set_index("model")
    launch = pd.read_csv(_checked(root, "judge/harmonic", "measures_at_k.csv"))
    launch = launch[launch.fault_class == "broken_correlation"].set_index(["configuration", "rule"])
    adapted = [m for m in pm.index if paper_names.fitted_on(m) == "run"]
    assert len(adapted) == 68, len(adapted)
    if model_order is not None:
        rank = {m: i for i, m in enumerate(model_order)}
        adapted = sorted(adapted, key=lambda m: rank[m])
    bench = json.loads((root / "bench/run_index.json").read_text())["fingerprints"]
    jobs_check, left_out = [], []
    for m in adapted:
        x = pm.loc[m]
        name = bench_key(str(x.configuration), "P0") + ".pkl"
        if f"scores/{name}" not in bench:                 # the launch unit has another configuration: the bench has no scores
            left_out.append(f"{m} ({x.configuration})")
            continue
        entry = f"{m}@P0.{x.rule}.broken_correlation"
        summary = json.loads(_checked(root, "alarms/correlation_first_reference", f"judgements/{entry}/summary.json").read_text())
        assert summary["configuration"] == x.configuration and summary["rule"] == x.rule
        R = read_recording_table(_checked(root, "alarms/correlation_first_reference", f"judgements/{entry}/per_recording.csv.gz"))
        jobs_check.append((m, _checked(root, "bench", f"scores/{name}"), R, str(x.rule), str(x.transform_at_k),
                           dict(configuration=str(x.configuration), reference="P0")))
    nested = pd.read_csv(_checked(root, "alarms/correlation", "nested_per_model.csv"))
    moving = nested[nested.protocol.astype(str).str.startswith("moving24")]
    jobs = []
    for x in moving.itertuples():
        if x.model in NEW_MODELS:
            assert (x.model, NEW_MODELS[x.model]["rule"]) == (x.configuration, x.rule), x.model
            R = read_recording_table(_checked(root, "alarms/correlation", f"new_models/{x.model}/per_recording.csv.gz"))
            R = R[R.entry == f"{x.model}@moving24"]
        else:
            entry = f"{x.model}@moving24.{x.rule}.broken_correlation"
            summary = json.loads(_checked(root, "alarms/correlation", f"judgements/{entry}/summary.json").read_text())
            assert summary["configuration"] == x.configuration and summary["rule"] == x.rule and summary["reference"] == "moving24", x.model
            R = read_recording_table(_checked(root, "alarms/correlation", f"judgements/{entry}/per_recording.csv.gz"))
        jobs.append((x.model, _checked(root, "bench", f"scores/{bench_key(str(x.configuration), 'moving24')}.pkl"), R, str(x.rule), None,
                     dict(configuration=str(x.configuration), reference="moving24")))
    assert len(jobs) == 54, len(jobs)
    RP = pd.DataFrame([unit(*j) for j in jobs_check])
    RM = pd.DataFrame([unit(*j) for j in jobs])
    worst, cells = {}, 0
    for r in RP.itertuples():
        k = launch.loc[(r.configuration, r.rule)]
        for q in MEASURES:
            for a, b in ((f"{q}_at_k_fold_mean", f"{q}_at_k_fold_mean_rebased"), (f"{q}_at_k_fold_std", f"{q}_at_k_fold_std_rebased"), (f"{q}_at_k_node", f"{q}_at_k_node_rebased")):
                v1, v2 = float(getattr(r, a)), float(k[b])
                if v1 != v1 and v2 != v2:
                    continue
                worst[a] = max(worst.get(a, 0.0), abs(v1 - v2))
                cells += 1
    check = dict(launch_units=len(RP), left_out_because_the_bench_has_not_the_configuration_of_the_launch=left_out, cells=cells,
                 largest_difference={k: float(v) for k, v in worst.items()}, passed=all(v < 1e-6 for v in worst.values()))
    assert check["passed"], check
    columns = ["entry", "configuration", "rule", "reference", "transform", "repetitions", "recordings", "positives", "true_positives"] + \
              [f"{q}_at_k_{s}" for q in MEASURES for s in ("fold_mean", "fold_std", "fold_valid", "node")] + \
              [c for c in RM.columns if c.startswith("auf1_at_k_raw_union_")]
    RM = RM[columns].rename(columns={"entry": "model_id"})
    RM["na_reason"] = ["" if all(getattr(r, f"{q}_at_k_fold_mean") == getattr(r, f"{q}_at_k_fold_mean") for q in MEASURES) else NO_MEASURE for r in RM.itertuples()]
    return RM, RP, check


STEP_COLUMNS = ["auf1_at_k_node", "aup_at_k_node", "aur_at_k_node", "auf1_at_k_raw_union"] + \
               [f"{q}_at_k_fold_{s}" for q in MEASURES for s in ("mean", "std", "valid")] + \
               ["entry", "rule", "transform", "repetitions", "configuration", "procedure"]
GATED = "gate_and_scale"            # the procedure of the method; every other procedure of the stage is a form of the fixed thresholds


def _step_job(job):
    return unit(*job, fault_class="step")


def step_measures(stage_outputs: Path, processes: int = 4) -> pd.DataFrame:
    """The measures at k of the step detectors fitted on the run that the moving reference judged again, each with the
    unit and the procedure of the step stage: the score ranked is the window score under the moving reference (before
    the gate, for the method), the condition of the node comes from the judgement of the procedure of the unit (the
    method in the reading only_if_wrong, the fixed thresholds in the reading not_counted)."""
    from multiprocessing import Pool
    root = Path(stage_outputs)
    table = pd.read_csv(_checked(root, "alarms/step", "complete_table.csv"))
    index = pd.read_csv(_checked(root, "alarms/step", "judgements/index.csv"))
    bench = json.loads((root / "bench/run_index.json").read_text())["fingerprints"]
    jobs = []
    for t in table[table.protocol == "moving24"].itertuples():
        gated = str(t.procedure) == GATED
        procedure, reading, judged = ("gated", "only_if_wrong", GATED) if gated else ("fixed", "not_counted", "fixed_thresholds")
        rule = str(t.rule)
        g = index[(index.model == t.model) & (index.rule == rule) & (index.procedure == judged)]
        assert len(g) == 1, (t.model, rule, judged)
        f = index[(index.model == t.model) & (index.rule == rule) & (index.procedure == "fixed_thresholds")]
        configuration = str(f.configuration.iloc[0])
        R = read_recording_table(_checked(root, "alarms/step", f"judgements/{g.folder.iloc[0]}/{reading}.csv.gz"))
        name = f"scores/{bench_key(configuration, 'moving24')}.pkl"
        assert name in bench, (t.model, name)
        jobs.append((str(t.model), _checked(root, "bench", name), R, rule, None, dict(configuration=configuration, procedure=procedure)))
    with Pool(max(1, min(processes, len(jobs)))) as p:
        rows = p.map(_step_job, jobs, chunksize=1)
    return pd.DataFrame(rows)[STEP_COLUMNS]


def build(stage_outputs: Path, out: Path, model_order: list | None = None) -> dict:
    RM, RP, check = measures(stage_outputs, model_order)
    out = Path(out)
    (out / "data").mkdir(parents=True, exist_ok=True)
    RM.to_csv(out / "data/measures_at_k_correlation_moving.csv", index=False, float_format="%.6f")
    RP.to_csv(out / "data/measures_at_k_correlation_first_reference.csv", index=False, float_format="%.6f")
    check["output_sha256"] = sha256_of(out / "data/measures_at_k_correlation_moving.csv")
    (out / "data/measures_at_k_correlation_checks.json").write_text(json.dumps(check, indent=1) + "\n")
    return dict(rows=len(RM), macros=0)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ros2_anomaly.reports.measures_moving", description="measures at k of the broken correlation with the moving reference")
    ap.add_argument("--stage-outputs", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--model-order", type=Path, help="one model per line: the order of the detectors in the check on the first protocol")
    ap.add_argument("--step", action="store_true", help="the measures of the step detectors judged again instead (data/measures_at_k_step_moving.csv)")
    a = ap.parse_args(argv)
    if a.step:
        (a.out / "data").mkdir(parents=True, exist_ok=True)
        S = step_measures(a.stage_outputs)
        S.to_csv(a.out / "data/measures_at_k_step_moving.csv", index=False, float_format="%.6f")
        print(f"measures at k of the step with the moving reference: {len(S)} entries")
        return 0
    order = a.model_order.read_text().split() if a.model_order else None
    account = build(a.stage_outputs, a.out, order)
    print(f"measures at k with the moving reference: {account['rows']} entries")
    return 0


if __name__ == "__main__":
    sys.exit(main())
