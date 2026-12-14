"""The checks on the tables of the meter before the selection, the family A filter, then the selection.

The step runs once the downstream steps are done (downstream_steps.py), on the tables of the meter of every dataset of
one protocol. It reads the tables, the plan, the outcomes of the executor, the listings of the downstream steps and the
score files, and never writes next to them: into a new folder it writes checked copies of the tables and a report of
what it took out and why, then runs the family A filter (selection_filters.py) on the copies and the selection
(selection.py) on the filtered copies. It fixes nothing: fixing the selection is a separate decision.

The checks:
  C1 whole repetitions: a configuration races only if it has every repetition the plan foresees on every dataset where it
     appears. The foreseen repetitions come from the plan of the executor (bench cells) and from the plan.jsonl of the
     wave (lanes of the orchestrator), never from the rows present.
  C2 coverage: for every view (configuration, repetition, machine, schema, fold) the judged runs against the expected
     ones, the union of the runs judged by every configuration of the same dataset on that machine and fold. The
     tables are not enough to count a missing run as no alarm (the attributed catch wants the node matrix, the false
     alarms and the threshold want the scores): a configuration with even one missing run, not missing for all, leaves
     the race. Long clean runs, which only enter false alarms and hours, are counted with n_long_cleans of the
     per-judgement table against the largest value over the configurations.
  C3 cost: cost_s is emptied in every row, so that the tie-break of the choice moves to the worst delay and to the
     distance. The homogeneous cost is reported apart: duration of the cells of the executor, training included,
     split evenly among the entries (configuration, repetition, dataset) that use it.
  C4 M16 with alpha > 0: its judgement rows take calibration_in_sample=True, like a supervised model in the same
     condition, and the selection does not admit them.
  C5 R6banco stays in the tables, but its per-run rows of the Slow Drift leave the copy: it cannot be the specialist of
     the Slow Drift (the selection reads «per-run rows missing»).
  C6 scores: (a) Step with runs all NaN (run_nan of the arm info, runs_all_nan of the meter in outcome.json) out;
     (b) NaN or infinite scores in the rows the meter reads, counted per file and configuration: out, except for the
     files of rule G, whose alarms come from the grid and whose score only enters the VUS (counted, not removed).
  C7 bench cells closed with rc 0: rows not "ok" in bench_outcomes.jsonl, and "ok" rows against the expected ones per
     cell (family A: its variants; B1: 25; C, R6banco, p37_c, p37_svdd: 6): every configuration of such a cell is out.
  C8 floors from the literature race as the code makes them race; the report only says if one of them wins.
  C9 then the family A filter, run as it is (a process of its own), and the selection on its copies.

A configuration leaves the race this way: every judgement row of it takes the reason in error, which the selection
puts among the reasons of non admission. Only candidates are touched: nulls, floors and controls are reported and
nothing else, because removing them would lower the bar or the floor. The per-run rows stay whole, except the Slow
Drift of R6banco (C5). A check that finds nothing says so; a missing input stops the step.

Usage (after the downstream steps):
  python -m ros2_anomaly.orchestration.launch.selection_checks --plan <plans/plan_<sha>.json> --assignment <fold
      assignment> --per-run <csv...> --per-judgement <csv...> --meter-inputs <input_launch_meter.json...> --out <new
      folder> [--protocol P1] [--processes N] [--test-mode] [--datasets <root of the launch datasets>]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from ros2_anomaly.evaluation import event_metrics as M
from ros2_anomaly.orchestration.launch import fold_assignment as FA
from ros2_anomaly.orchestration.launch import meter as LM
from ros2_anomaly.orchestration.launch import selection as S

WRITTEN_BY = "ros2_anomaly/orchestration/launch/selection_checks.py"
LITERATURE_FLOORS = ("peaks_over_threshold_interval_rule", "adaptive_window", "pca_whole_window", "pca_flattened_segment",
                     "robust_zscore_machine_margin", "time_to_exhaustion")
R6_PREFIXES = ("R6banco",)                     # bench/s_C_r6.py: R6banco_<max|top5>[_s<n>|_ins]
M16_MODELS = ("name_free_masked_autoencoder_two_phase",)    # alpha 0.25, 0.5, 0.75 in the catalogue
# "ok" rows expected in bench_outcomes.jsonl per cell: family A the variants of s_A_launch.py, B1 the 25 nested sets,
# C and R6banco 2 seeds for 2 variants plus the 2 "_ins" (s_C_common.py), P37 of C as C
EXPECTED_ROWS = {"a1": 4, "a3": 6, "a4": 4, "a2": 6, "a5": 2, "a6": 5, "a7z": 4, "b1": 25, "c": 6, "p37_c": 6,
                 "p37_svdd": 6}
VIEW_KEYS = ["configuration", "repetition", "machine", "schema", "outer_fold", "inner_fold"]
RUN_COLUMNS = VIEW_KEYS + ["fold", "run", "fault_class", "point_value", "protocol", "dataset"]
csv.field_size_limit(2**31 - 1)

_MANIFESTS, _OUTSIDE, _SCORES = {}, {}, {}   # per dataset, before the processes are forked: never copied per file


def sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_json(p):
    return json.loads(Path(p).read_text())


def empty(x) -> bool:
    return x is None or (isinstance(x, float) and np.isnan(x)) or str(x).strip() in ("", "nan", "None")


# ---------------------------------------------------------------- inputs
def pair(per_run, per_judgement, inputs):
    """One pass of the meter per input: its two tables (by sha256 among the outputs), the dataset, the listing."""
    sha = {f: sha256(f) for f in list(per_run) + list(per_judgement)}
    out = []
    for f in inputs:
        d = read_json(f)
        outs = set((d.get("outputs") or {}).values())
        pr = [t for t in per_run if sha[t] in outs]
        pj = [t for t in per_judgement if sha[t] in outs]
        if len(pr) != 1 or len(pj) != 1:
            raise SystemExit(f"{f}: one per-run and one per-judgement table are needed among its outputs, found {pr} "
                             f"and {pj}")
        li = d.get("list") or {}
        if not li.get("file") or not Path(li["file"]).is_file():
            raise SystemExit(f"{f}: the downstream listing {li.get('file')} is missing: C1, C3, C4, C6 and C7 want it")
        if sha256(li["file"]) != li.get("sha256"):
            raise SystemExit(f"{li['file']}: sha256 differs from the one written in the meter inputs")
        out.append(dict(inputs=str(f), doc=d, per_run=str(pr[0]), per_judgement=str(pj[0]), listing=li["file"],
                        entries=read_json(li["file"])))
    used = {x for p in out for x in (p["per_run"], p["per_judgement"])}
    if set(map(str, list(per_run) + list(per_judgement))) - used:
        raise SystemExit(f"tables without a meter input: {sorted(set(map(str, per_run + per_judgement)) - used)}")
    return out


def read_pass(p, protocol, point_value):
    """The whole per-judgement table; from the per-run table, in chunks, only the keys of the views at the point of the
    selection."""
    pj = LM.read_table(p["per_judgement"], low_memory=False)
    dss = sorted(set(pj.dataset.astype(str)))
    if len(dss) != 1:
        raise SystemExit(f"{p['per_judgement']}: more than one dataset in a pass of the meter: {dss}")
    pro = sorted(set(pj.protocol.astype(str)))
    if pro != [protocol]:
        raise SystemExit(f"{p['per_judgement']}: protocol {pro}, asked {protocol}")
    p["dataset"] = dss[0]
    p["pj"] = pj
    views, expected, class_of = defaultdict(set), defaultdict(set), {}
    head = pd.read_csv(p["per_run"], nrows=0).columns
    missing = [c for c in RUN_COLUMNS if c not in head]
    if missing:
        raise SystemExit(f"{p['per_run']}: the columns {missing} are missing")
    for ch in LM.read_table(p["per_run"], usecols=RUN_COLUMNS, chunksize=500_000, low_memory=False):
        if set(ch.dataset.astype(str)) - {p["dataset"]}:
            raise SystemExit(f"{p['per_run']}: rows of another dataset")
        if set(ch.protocol.astype(str)) - {protocol}:
            raise SystemExit(f"{p['per_run']}: rows of another protocol")
        ch = ch[np.isclose(ch.point_value.astype(float), point_value)]
        ch = ch.drop_duplicates(VIEW_KEYS + ["run"])
        for k, g in ch.groupby(VIEW_KEYS, sort=False)["run"]:
            views[(str(k[0]), int(k[1]), str(k[2]), str(k[3]), int(k[4]), int(k[5]))] |= set(g.astype(str))
        for (m, f), g in ch.groupby(["machine", "fold"], sort=False)["run"]:
            expected[(str(m), int(f))] |= set(g.astype(str))
        class_of.update(zip(ch.run.astype(str), ch.fault_class.astype(str)))
    p["views"], p["expected"], p["class_of"] = views, expected, class_of
    return p


# ---------------------------------------------------------------- plan, executor, origin of the files
class Plan:
    def __init__(self, f, output=None):
        self.f = Path(f)
        self.doc = read_json(f)
        self.sha = self.doc["sha256"]
        self.U = Path(output or self.doc["output"])
        self.cells = {c["id"]: c for c in self.doc["cells"]}
        # folder of a bench cell (plan.cell_dir) -> id; wave -> cell of the scheduler
        self.by_folder = {c["id"].replace("|", "__"): c["id"] for c in self.cells.values() if c.get("output_npz")}
        # repetitions of the plan per (family, dataset, protocol, phase) of the cells that write scores
        self.repetitions = defaultdict(set)
        for c in self.cells.values():
            if c.get("output_npz"):
                self.repetitions[cell_key(c)].add(int(c.get("repetition") or 0))
        self.by_wave = {}
        for c in self.cells.values():
            if c.get("phase") == "scheduler":
                m = re.search(r"--wave (\S+)", " ".join(map(str, c.get("command") or [])))
                if m:
                    self.by_wave[m.group(1)] = c["id"]
        fo = self.U / "state" / "launch_outcomes.jsonl"
        if not fo.is_file():
            raise SystemExit(f"{fo}: outcomes of the executor missing (C1, C3, C7 want them)")
        self.outcomes = defaultdict(list)
        for row in fo.read_text().splitlines():
            if row.strip():
                r = json.loads(row)
                if r.get("plan_sha256") == self.sha:
                    self.outcomes[r["id"]].append(r)
        self._waves = {}

    def last(self, i):
        e = self.outcomes.get(i) or []
        return e[-1] if e else None

    def duration(self, i):
        """(seconds, how). Cell of the scheduler: sum of the attempts, because resume skips the subcells already done;
        the others: the last FINISHED attempt, because a new attempt redoes the cell from the start. No FINISHED: the
        last attempt, said."""
        e = self.outcomes.get(i) or []
        if not e:
            return np.nan, "no outcome"
        if self.cells[i].get("phase") == "scheduler":
            return float(sum(float(r.get("duration_s") or 0) for r in e)), f"sum of {len(e)} attempts"
        fin = [r for r in e if r.get("outcome") == "FINISHED"]
        r = fin[-1] if fin else e[-1]
        return float(r.get("duration_s") or 0), ("last FINISHED" if fin else f"last attempt {r.get('outcome')}")

    def closure(self, ids):
        """The given cells and all their dependencies, without downstream and gate cells."""
        seen, stack = set(), list(ids)
        while stack:
            i = stack.pop()
            if i in seen or i not in self.cells or self.cells[i]["family"] in ("downstream", "gate"):
                continue
            seen.add(i)
            stack += list(self.cells[i].get("depends") or [])
        return seen

    def wave(self, folder: Path):
        """plan.jsonl of the wave: signature -> row, and key of the configuration -> foreseen repetitions."""
        k = str(folder)
        if k not in self._waves:
            rows = [json.loads(x) for x in (folder / "plan.jsonl").read_text().splitlines() if x.strip()]
            by_sig = {r["signature"]: r for r in rows}
            rep = defaultdict(set)
            for r in rows:
                rep[wave_key(r)].add(int(r.get("repetition") or 0))
            self._waves[k] = (by_sig, rep)
        return self._waves[k]


def cell_key(c):
    return (c["family"], c["dataset"], c.get("protocol", "P0"), c["phase"])


def wave_key(r):
    """The configuration of a row of the plan of the wave: model, hyperparameters and representation, as
    worker.launch_configuration, without folds and repetition."""
    return (str(r.get("model")), json.dumps(r.get("hyperparameters") or {}, sort_keys=True, default=str),
            str(r.get("representation")))


def origin(f, plan: Plan):
    """("wave", folder of the wave, name, signature) for a file of the orchestrator
    (<orchestrator_waves>/<wave>/outcomes/launch/<signature>/<file>); ("cell", id) for a file of the bench
    (<output>/npz/<family>/<dataset>/<id with __>/<file>)."""
    p = Path(f)
    parts = p.parts
    if "orchestrator_waves" in parts:
        i = len(parts) - 1 - parts[::-1].index("orchestrator_waves")
        if parts[-3] != "launch" or parts[-4] != "outcomes":
            raise SystemExit(f"{f}: file of the orchestrator outside outcomes/launch/<signature>/")
        return ("wave", Path(*parts[:i + 2]), parts[i + 1], parts[-2])
    for q in p.parents:
        if q.name in plan.by_folder:
            return ("cell", plan.by_folder[q.name])
    raise SystemExit(f"{f}: neither the wave nor the bench cell that wrote it is recognised")


# ---------------------------------------------------------------- C1 whole repetitions
def check_repetitions(passes, plan: Plan, report, out_of_race):
    rows, unfinished = [], set()
    for p in passes:
        ds = p["dataset"]
        present = p["pj"].groupby(p["pj"].configuration.astype(str)).repetition.apply(
            lambda s: sorted(set(int(x) for x in s))).to_dict()
        in_listing, expected, sources = defaultdict(set), defaultdict(set), defaultdict(set)
        for v in p["entries"]:
            conf = str(v["configuration"])
            in_listing[conf].add(int(v.get("repetition") or 0))
            for f in v["file"]:
                o = origin(f, plan)
                if o[0] == "wave":
                    by_sig, rep = plan.wave(o[1])
                    if o[3] not in by_sig:
                        raise SystemExit(f"{f}: signature {o[3]} missing from the plan.jsonl of the wave {o[2]}")
                    expected[conf] |= rep[wave_key(by_sig[o[3]])]
                    sources[conf].add(f"wave {o[2]}")
                else:
                    c = plan.cells[o[1]]
                    expected[conf] |= plan.repetitions[cell_key(c)]
                    sources[conf].add(f"cells {c['family']}/{c['phase']}")
        for conf in sorted(set(present) | set(in_listing)):
            pres, exp = set(present.get(conf, [])), expected.get(conf, set())
            missing, extra = sorted(exp - pres), sorted(pres - exp)
            rows.append(dict(dataset=ds, configuration=conf, foreseen=sorted(exp), present=sorted(pres),
                             in_listing=sorted(in_listing.get(conf, [])), missing=missing, extra=extra,
                             source_of_foreseen="; ".join(sorted(sources.get(conf, [])))))
            if missing:
                out_of_race[conf].append(("C1", f"repetitions missing on {ds}: {missing} (foreseen {sorted(exp)})"))
            if extra or not exp:
                report["warnings"].append(f"C1 {ds} {conf}: repetitions present {sorted(pres)} outside the plan "
                                          f"{sorted(exp)}")
        for i, c in plan.cells.items():
            if c["dataset"] == ds and c.get("protocol", "P0") == p["protocol"] and c.get("output_npz"):
                u = plan.last(i)
                if not u or u.get("outcome") != "FINISHED":
                    unfinished.add(f"{i}: {u.get('outcome') if u else 'no outcome'}")
    report["C1"] = dict(rule="admitted only with every repetition foreseen by the plan on every dataset where it appears",
                        configurations_with_missing_repetitions=sorted({r["configuration"] for r in rows if r["missing"]}),
                        unfinished_cells_of_the_plan=sorted(unfinished))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- C2 coverage
def check_coverage(passes, point_value, report, out_of_race):
    view_rows, class_rows, across = [], [], {}
    for p in passes:
        ds, pj = p["dataset"], p["pj"]
        g = pj[np.isclose(pj.point_value.astype(float), point_value)].copy()
        g["_err"] = ~g.error.apply(empty) if "error" in g else False
        state = g.groupby(VIEW_KEYS, sort=False)["_err"].all()           # true if every rule has the error
        # long clean runs are not in the per-run table (meter.py): they are counted from the per-judgement table
        g["_lc"] = pd.to_numeric(g.get("n_long_cleans"), errors="coerce").fillna(0) if "n_long_cleans" in g else 0
        g["_G"] = np.where(g.schema.astype(str) == "outer", g.outer_fold, g.inner_fold).astype(int)
        lc_view = g[~g["_err"]].groupby(VIEW_KEYS, sort=False)["_lc"].max()
        lc_expected = g[~g["_err"]].groupby(["machine", "_G"])["_lc"].max().to_dict()
        classes = defaultdict(lambda: dict(expected=set(), judged=set(), views=0, incomplete=0, in_error=0))
        for k, all_in_error in state.items():
            conf, rep, mac, schema, fe, fi = (str(k[0]), int(k[1]), str(k[2]), str(k[3]), int(k[4]), int(k[5]))
            G = fe if schema == "outer" else fi
            exp = p["expected"].get((mac, G), set())
            if all_in_error:
                for r in exp:
                    classes[(conf, rep, mac, p["class_of"].get(r, "?"))]["in_error"] += 1
                continue
            jud = p["views"].get((conf, rep, mac, schema, fe, fi), set())
            miss = sorted(exp - jud)
            lc_e, lc_j = int(lc_expected.get((mac, G), 0)), int(lc_view.get(k, 0))
            if lc_j < lc_e:
                miss.append(f"long_cleans:{lc_j}_of_{lc_e}")
            per_cl = defaultdict(list)
            for r in exp:
                per_cl[p["class_of"].get(r, "?")].append(r)
            for cl, rr in per_cl.items():
                c = classes[(conf, rep, mac, cl)]
                c["views"] += 1
                c["incomplete"] += any(r in miss for r in rr) or lc_j < lc_e
                if schema == "outer":
                    c["expected"] |= set(rr)
                    c["judged"] |= set(r for r in rr if r in jud)
            if miss:
                view_rows.append(dict(dataset=ds, configuration=conf, repetition=rep, machine=mac, schema=schema,
                                      outer_fold=fe, inner_fold=fi, judged_fold=G, expected=len(exp),
                                      judged=len(exp) - len(set(miss) & exp), long_cleans_expected=lc_e,
                                      long_cleans_judged=lc_j, missing=" ".join(miss)))
        for (conf, rep, mac, cl), c in sorted(classes.items()):
            class_rows.append(dict(dataset=ds, configuration=conf, repetition=rep, machine=mac, fault_class=cl,
                                   outer_runs_expected=len(c["expected"]), outer_runs_judged=len(c["judged"]),
                                   coverage=(len(c["judged"]) / len(c["expected"]) if c["expected"] else np.nan),
                                   outer_missing=" ".join(sorted(c["expected"] - c["judged"])),
                                   views=c["views"], incomplete_views=c["incomplete"],
                                   views_in_error_in_the_meter=c["in_error"]))
        for (mac, f), rr in p["expected"].items():
            across.setdefault(mac, {}).setdefault(ds, set()).update(rr)
    vis = pd.DataFrame(view_rows)
    if len(vis):
        for (ds, conf), gg in vis.groupby(["dataset", "configuration"]):
            ex = gg.iloc[0]
            out_of_race[str(conf)].append(("C2", f"incomplete coverage on {ds}: {len(gg)} views with missing runs, for "
                                                 f"example {ex.missing.split()[0]} (fold {ex.judged_fold}, {ex.schema})"))
    different = {}
    for mac, per_ds in across.items():
        every = set().union(*per_ds.values())
        d = {ds: sorted(every - rr) for ds, rr in per_ds.items() if every - rr}
        if d:
            different[mac] = d
    report["C2"] = dict(rule="expected runs = union of the runs judged by every configuration of the same dataset, "
                             "machine and fold; a run missing for all does not count, a run missing only for some "
                             "takes the configuration out. Long clean runs, which only enter false alarms and hours, "
                             "are counted with n_long_cleans of the per-judgement table against the largest value "
                             "over the configurations",
                        why_not_recomputed=("counting a missing run as no alarm would want the attributed catch (it "
                                            "depends on the node matrix of the model), the false alarms and the "
                                            "threshold on the clean part of that run: the tables do not have them"),
                        configurations_with_missing_runs=sorted(set(vis.configuration)) if len(vis) else [],
                        runs_different_across_datasets_of_the_same_machine=different)
    return vis, pd.DataFrame(class_rows)


# ---------------------------------------------------------------- C3 homogeneous cost
def homogeneous_cost(passes, plan: Plan, report):
    entries, closures = [], {}
    for p in passes:
        for v in p["entries"]:
            makers, workers = set(), None
            for f in v["file"]:
                o = origin(f, plan)
                if o[0] == "wave":
                    if o[2] not in plan.by_wave:
                        raise SystemExit(f"{f}: the wave {o[2]} has no scheduler cell in the plan")
                    i = plan.by_wave[o[2]]
                    makers.add(i)
                    m = re.search(r"--cpu (\d+)", " ".join(map(str, plan.cells[i].get("command") or [])))
                    workers = int(m.group(1)) if m else None
                else:
                    makers.add(o[1])
            key = (p["dataset"], str(v["configuration"]), int(v.get("repetition") or 0))
            closures[key] = plan.closure(makers)
            entries.append(dict(dataset=key[0], configuration=key[1], repetition=key[2], model=v.get("model"),
                                cost_s_listing=v.get("cost_s"), maker_cells=len(makers), scheduler_workers=workers))
    uses = defaultdict(set)
    for k, ch in closures.items():
        for i in ch:
            uses[i].add(k)
    durations = {i: plan.duration(i) for i in uses}
    for v in entries:
        ch = closures[(v["dataset"], v["configuration"], v["repetition"])]
        v["cells_with_dependencies"] = len(ch)
        v["homogeneous_cost_s"] = float(sum(durations[i][0] / len(uses[i]) for i in ch))
        v["notes"] = "; ".join(sorted({f"{i}: {durations[i][1]}" for i in ch if durations[i][1] not in
                                       ("last FINISHED",) and not durations[i][1].startswith("sum of 1 ")}))[:500]
        v["families"] = " ".join(sorted({plan.cells[i]["family"] for i in ch}))
    te = pd.DataFrame(entries)
    tc = (te.groupby("configuration").agg(model=("model", "first"), entries=("repetition", "size"),
                                          homogeneous_cost_s=("homogeneous_cost_s", "max"),
                                          total_cost_s=("homogeneous_cost_s", "sum"),
                                          cost_s_listing=("cost_s_listing", "max"),
                                          families=("families", "first")).reset_index() if len(te) else te)
    report["C3"] = dict(rule="cost_s emptied in every row: the tie-break of the choice moves to the worst delay, to the "
                             "distance and to the name",
                        homogeneous_cost=("duration of the cells from the executor (state/launch_outcomes.jsonl), "
                                          "dependencies included, split evenly among the entries that use the cell; "
                                          "cell of the scheduler: sum of the attempts; homogeneous_cost_s = largest "
                                          "over the entries; total_cost_s = sum over the entries"),
                        cells_used=len(durations), cells_without_outcome=sorted(i for i, d in durations.items()
                                                                                if d[1] == "no outcome"))
    return te, tc


# ---------------------------------------------------------------- C4 and C6 from the score files
def examine_file(arg):
    """One score file: info (run_nan, calibration pool in sample, supervised) and non finite scores in the rows the
    meter reads only: segments of event_metrics.segments that are not _base, runs inside the perimeter of the meter."""
    f, ds, conf, rep = arg
    man, outside = _MANIFESTS[ds], _OUTSIDE[ds]
    b = Path(f).read_bytes()
    sha_file, sha_meter = hashlib.sha256(b).hexdigest(), _SCORES[ds].get(f)
    d, info = M.read(io.BytesIO(b))
    info["file"] = str(f)
    del b
    ai = info.get("arm_info") or {}
    out = dict(file=f, dataset=ds, configuration=conf, repetition=rep, model=info.get("model"),
               grid="G" in d, supervised=bool(info.get("supervised")),
               calibration_pool_in_sample=ai.get("calibration_pool_in_sample", info.get("calibration_pool_in_sample")),
               run_nan_info=dict(ai.get("run_nan") or {}), runs_all_nan_outcome={}, errors=[])
    if sha_file != sha_meter:
        out["errors"].append(f"{f}: sha256 {sha_file[:12]}, the meter read {str(sha_meter)[:12]}")
    if "orchestrator_waves" in Path(f).parts:
        for e in sorted(Path(f).parent.glob("s*/outcome.json")):      # worker: one folder per seed (s<seed>)
            try:
                # "meter" is a dictionary only in the Step bench (run_step.py, with runs_all_nan); in the cells of the
                # orchestrator it is the version of the meter, a text ("v2"): nothing comes from those files
                m = read_json(e).get("meter")
                out["runs_all_nan_outcome"].update((m.get("runs_all_nan") if isinstance(m, dict) else None) or {})
            except Exception as x:                                   # noqa: BLE001  (stops later, in run)
                out["errors"].append(f"{e}: {type(x).__name__}: {x}")
    rows = nf = 0
    per_run, whole = {}, []
    for r in M.segments(d, info, LM.meter_manifest(man)):
        if r["base"] or r["run"] in outside:
            continue
        s = np.asarray(r["s"], float)
        k = int((~np.isfinite(s)).sum())
        rows += len(s)
        nf += k
        if k:
            per_run[f"{r['run']}|{r['role']}"] = k
            if k == len(s):
                whole.append(f"{r['run']}|{r['role']}")
    out.update(rows_read_by_the_meter=rows, non_finite=nf, runs_with_non_finite=per_run, runs_all_non_finite=whole)
    return out


def examine_scores(passes, root, processes, report):
    jobs = []
    for p in passes:
        f_man = Path(root) / p["dataset"] / "manifest.json"
        if not f_man.is_file():
            raise SystemExit(f"{f_man}: manifest missing (--datasets): C6 wants the rows the meter reads")
        _MANIFESTS[p["dataset"]] = read_json(f_man)["runs"]
        _OUTSIDE[p["dataset"]] = set((p["doc"].get("run_outside_perimeter") or {}).keys())
        _SCORES[p["dataset"]] = dict(p["doc"].get("scores") or {})
        for v in p["entries"]:
            for f in v["file"]:
                jobs.append((str(f), p["dataset"], str(v["configuration"]), int(v.get("repetition") or 0)))
    if processes > 1:
        from concurrent.futures import ProcessPoolExecutor                  # noqa: PLC0415
        from multiprocessing import get_context                             # noqa: PLC0415
        with ProcessPoolExecutor(processes, mp_context=get_context("fork")) as ex:
            results = list(ex.map(examine_file, jobs, chunksize=8))
    else:
        results = [examine_file(x) for x in jobs]
    report["files_examined"] = len(results)
    broken = [e for e in results if e["errors"]]
    if broken:                     # never a read error in a column and the race going on
        raise SystemExit(f"C4/C6: {len(broken)} score files with read or sha256 errors, nothing written; for example "
                         f"{broken[0]['errors'][0]}")
    return results


def check_scores(results, report, out_of_race, in_sample):
    rows, grid_only = [], set()
    per_conf = defaultdict(list)
    for e in results:
        per_conf[e["configuration"]].append(e)
        rows.append(dict(dataset=e["dataset"], configuration=e["configuration"], repetition=e["repetition"],
                         file=e["file"], model=e["model"], grid=e["grid"],
                         rows_read_by_the_meter=e["rows_read_by_the_meter"], non_finite=e["non_finite"],
                         runs_with_non_finite=len(e["runs_with_non_finite"]),
                         runs_all_non_finite=" ".join(e["runs_all_non_finite"]),
                         run_nan=" ".join(sorted(set(e["run_nan_info"]) | set(e["runs_all_nan_outcome"]))),
                         calibration_pool_in_sample=e["calibration_pool_in_sample"], supervised=e["supervised"],
                         errors=" | ".join(e["errors"])))
    c4, c6a, c6b, vus_only = {}, {}, {}, {}
    for conf, ee in sorted(per_conf.items()):
        # C6a: Step runs all NaN, from the info of the file or from outcome.json (run_step.py)
        nan = {k: v for e in ee for k, v in {**e["run_nan_info"], **e["runs_all_nan_outcome"]}.items()}
        real = sorted(k for k in nan if not k.rsplit("|", 1)[-1].endswith("_base"))
        if nan:
            c6a[conf] = dict(runs=sorted(nan), counted=real)
        if real:
            out_of_race[conf].append(("C6a", f"runs all NaN in the file (run_nan): {real[:3]}{' ...' if len(real) > 3 else ''}"))
        # C6b: non finite scores in the rows read by the meter (never in alarm)
        nf = [e for e in ee if e["non_finite"]]
        if nf:
            with_s = [e for e in nf if not e["grid"]]
            info = dict(files=len(nf), non_finite_rows=int(sum(e["non_finite"] for e in nf)),
                        rows_read=int(sum(e["rows_read_by_the_meter"] for e in ee)))
            if with_s:
                c6b[conf] = info
                out_of_race[conf].append(("C6b", f"{info['non_finite_rows']} NaN or infinite scores in {len(with_s)} "
                                                  f"files (for example {Path(with_s[0]['file']).name})"))
            else:
                vus_only[conf] = info
                grid_only.add(conf)
        # C4: M16 with alpha > 0, calibration pool in sample and not supervised (run_mechanisms.py)
        models = {str(e["model"]) for e in ee}
        if models & set(M16_MODELS):
            said = [e["calibration_pool_in_sample"] for e in ee]
            if any(x is True for x in said) or all(x is None for x in said):
                c4[conf] = dict(files=len(ee), calibration_pool_in_sample=sorted({str(x) for x in said}))
                in_sample.add(conf)
            else:
                report["warnings"].append(f"C4 {conf}: M16 with calibration_pool_in_sample false in every file "
                                          "(alpha 0?): not marked")
        elif any(e["calibration_pool_in_sample"] is True and not e["supervised"] for e in ee):
            report["warnings"].append(f"C4 {conf}: not M16 but it declares the calibration pool in sample without being "
                                      "supervised: to look at (not marked)")
    report["C4"] = dict(rule="M16 with alpha > 0: judgement rows with calibration_in_sample=True, like a supervised model "
                             "in the same condition; the selection discards it with its FLAGS", marked=c4)
    report["C6"] = dict(rule_a="Step with runs all NaN (arm_info.run_nan or runs_all_nan of the meter): out of the race; "
                               "the *_base keys are reported only",
                        rule_b="NaN or infinite scores in the rows the meter reads (event_metrics.segments, no _base, no "
                               "run outside the perimeter): the configuration leaves; with the files of rule G they are "
                               "counted and not removed, the alarms come from the grid and the score only enters the VUS",
                        run_nan=c6a, non_finite=c6b, non_finite_vus_only=vus_only)
    if not c4:
        report["warnings"].append("C4: no configuration of M16 marked (M16 absent from the tables?)")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- C7 bench cells
def check_bench_cells(passes, plan: Plan, protocol, pools, configurations, report, out_of_race):
    entries_per_cell = defaultdict(set)
    for p in passes:
        for v in p["entries"]:
            for f in v["file"]:
                o = origin(f, plan)
                if o[0] == "cell":
                    entries_per_cell[o[1]].add(str(v["configuration"]))
    rows = []
    dss = {p["dataset"] for p in passes}
    for i, c in sorted(plan.cells.items()):
        if (c["dataset"] not in dss or c.get("protocol", "P0") != protocol or not c.get("output_npz")
                or c.get("phase") == "scheduler"):
            continue
        u = plan.last(i)
        if not u or u.get("outcome") != "FINISHED":
            continue                                   # C1 reports the unfinished ones
        f = plan.U / "npz" / c["family"] / c["dataset"] / i.replace("|", "__") / "bench_outcomes.jsonl"
        if not f.is_file():
            rows.append(dict(cell=i, family=c["family"], ok=0, not_ok=0, expected=EXPECTED_ROWS.get(c["family"]),
                             defective=True, reason="bench_outcomes.jsonl missing", configurations=""))
            continue
        rr = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
        ok = [r for r in rr if r.get("outcome") == "ok"]
        not_ok = [r for r in rr if r.get("outcome") != "ok"]
        exp = EXPECTED_ROWS.get(c["family"])
        reasons = ([f"{len(not_ok)} rows {sorted({str(r.get('outcome')) for r in not_ok})}"] if not_ok else []) + \
                  ([f"{len(ok)} ok rows out of {exp} expected"] if exp is not None and len(ok) != exp else [])
        confs = set(entries_per_cell.get(i, set()))
        sfx = f"@{c['dataset']}" if c["dataset"] in pools else ""
        for r in rr:                                    # the names of the rows, also of the single seeds, towards "_ins"
            name = str(r.get("model"))
            base = re.sub(r"_(s\d+|ins)$", "", name)
            confs |= {x for x in (name + sfx, base + "_ins" + sfx) if x in configurations}
        rows.append(dict(cell=i, family=c["family"], ok=len(ok), not_ok=len(not_ok), expected=exp,
                         defective=bool(reasons), reason="; ".join(reasons), configurations=" ".join(sorted(confs))))
        if reasons:
            for conf in confs:
                out_of_race[conf].append(("C7", f"cell {i} closed with rc 0 but incomplete: {'; '.join(reasons)}"))
            if not confs:
                report["warnings"].append(f"C7 {i}: incomplete cell without configurations in the tables: {reasons}")
    t = pd.DataFrame(rows)
    report["C7"] = dict(rule="bench cell FINISHED (rc 0) with rows not \"ok\" in bench_outcomes.jsonl, or with \"ok\" rows "
                             "other than the expected ones: all its configurations leave",
                        expected_rows=EXPECTED_ROWS, cells_checked=len(t),
                        incomplete_cells=(t[t.defective].cell.tolist() if len(t) else []))
    return t


# ---------------------------------------------------------------- writing the copies
def write_copy(source_csv, dest, change):
    """Copy row by row with the csv module: the fields not touched stay equal byte for byte. `change(row, index)`
    returns the row (a list) or None to drop it. Returns (rows read, written)."""
    read = written = 0
    with open(source_csv, newline="") as fi, open(dest, "w", newline="") as fo:
        r = csv.reader(fi)
        w = csv.writer(fo, lineterminator="\n")
        head = next(r)
        idx = {c: i for i, c in enumerate(head)}
        added = [c for c in change.columns if c not in idx]
        for c in added:
            idx[c] = len(head)
            head.append(c)
        w.writerow(head)
        for row in r:
            read += 1
            row += [""] * len(added)
            new = change(row, idx)
            if new is not None:
                w.writerow(new)
                written += 1
    return read, written


class Change:
    def __init__(self, columns, fn):
        self.columns, self.fn = columns, fn

    def __call__(self, row, idx):
        return self.fn(row, idx)


def write_checked(passes, folder, error_reasons, in_sample, r6, report):
    outputs, counts = {}, {}
    for p in passes:
        ds = p["dataset"]
        f_run = folder / f"per_run_checked__{ds}.csv"
        f_jud = folder / f"per_judgement_checked__{ds}.csv"

        def judgement(row, idx):
            conf = row[idx["configuration"]]
            row[idx["cost_s"]] = ""                                             # C3
            if conf in error_reasons:
                e = row[idx["error"]]
                row[idx["error"]] = error_reasons[conf] if empty(e) else f"{e}; {error_reasons[conf]}"
            if conf in in_sample:
                row[idx["calibration_in_sample"]] = "True"                      # C4
            return row

        def per_run(row, idx):
            if row[idx["configuration"]] in r6 and row[idx["fault_class"]] == "Slow Drift":
                return None                                                     # C5 (read - written)
            row[idx["cost_s"]] = ""                                             # C3
            return row

        lj = write_copy(p["per_judgement"], f_jud, Change(["cost_s", "error", "calibration_in_sample"], judgement))
        lr = write_copy(p["per_run"], f_run, Change(["cost_s"], per_run))
        outputs[f_run.name], outputs[f_jud.name] = sha256(f_run), sha256(f_jud)
        counts[ds] = dict(per_judgement_rows=lj[0], per_run_read=lr[0], per_run_written=lr[1],
                          per_run_removed_slow_drift_r6=lr[0] - lr[1])
    report["copies"] = counts
    return outputs


# ---------------------------------------------------------------- C8 after the selection
def check_floors(sel_file):
    doc = read_json(sel_file)
    win = []
    for route, d in ((S.MAIN_ROUTE, doc), (S.ROBOT_ROUTE, doc.get(S.ROBOT_ROUTE))):
        if not d:
            continue
        for cl, s in (d.get("whole_data") or {}).items():
            if s.get("model") in LITERATURE_FLOORS:
                win.append(dict(route=route, fault_class=cl, where="whole data", configuration=s.get("choice"),
                                model=s.get("model")))
        for a in d.get("nested") or []:
            for cl, s in (a.get("fault_classes") or {}).items():
                if s.get("model") in LITERATURE_FLOORS:
                    win.append(dict(route=route, fault_class=cl, where=f"outer fold {a.get('outer_fold')}",
                                    configuration=s.get("choice"), model=s.get("model")))
    return dict(rule="the floors from the literature race as the code makes them race; if one wins, the paper says so",
                floors=list(LITERATURE_FLOORS), selection=str(sel_file), selection_sha256=sha256(sel_file), win=win)


# ---------------------------------------------------------------- the step
def run(a):
    t0 = time.time()
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} exists and is not empty: a new folder is needed")
    assignment = read_json(a.assignment)
    FA.verify(assignment)
    S.check_inputs(a.per_run, a.per_judgement, a.meter_inputs, assignment, a.test_mode)    # W3, as the selection
    plan = Plan(a.plan, a.output)
    point_value = float(S.POINT_VALUE)
    pools = set((assignment.get("pool_composition") or {}).keys())
    passes = pair(a.per_run, a.per_judgement, a.meter_inputs)
    for p in passes:
        p["protocol"] = a.protocol
        read_pass(p, a.protocol, point_value)
        print(f"read the pass {p['dataset']}: {len(p['pj'])} judgement rows, {len(p['views'])} views", flush=True)
    if len({p["dataset"] for p in passes}) != len(passes):
        raise SystemExit("the same dataset in two passes of the meter")
    attr = pd.concat([p["pj"].drop_duplicates("configuration") for p in passes]).drop_duplicates(
        "configuration").set_index("configuration")
    role = {str(c): ("null" if str(r.model) in S.NULLS else str(r.selection_role)) for c, r in attr.iterrows()}
    configurations = set(role)
    datasets = a.datasets or str(launch_datasets_root())
    report = dict(written_by=WRITTEN_BY, code_sha256=sha256(__file__), protocol=a.protocol, point_value=point_value,
                  inputs={"plan": {a.plan: sha256(a.plan)}, "assignment": {a.assignment: sha256(a.assignment)},
                          "passes": [{k: p[k] for k in ("dataset", "inputs", "per_run", "per_judgement", "listing")}
                                     for p in passes]},
                  warnings=[])
    out_of_race, in_sample = defaultdict(list), set()
    folder = out / "checked"
    folder.mkdir(parents=True, exist_ok=False)

    t_rep = check_repetitions(passes, plan, report, out_of_race)                     # C1
    t_vis, t_cov = check_coverage(passes, point_value, report, out_of_race)          # C2
    t_ce, t_cc = homogeneous_cost(passes, plan, report)                              # C3
    r6 = {c for c in configurations if c.startswith(R6_PREFIXES) or str(attr.loc[c, "model"]).startswith(R6_PREFIXES)}
    report["C5"] = dict(rule="R6banco stays in the tables; its per-run rows of the Slow Drift leave the copy, so that it "
                             "cannot be its specialist", configurations=sorted(r6))
    if not r6:
        report["warnings"].append("C5: no R6banco configuration in the tables")
    t_cel = check_bench_cells(passes, plan, a.protocol, pools, configurations, report, out_of_race)   # C7
    results = examine_scores(passes, datasets, a.processes, report)                  # C4, C6
    t_nf = check_scores(results, report, out_of_race, in_sample)
    for p in passes:
        p.pop("pj"), p.pop("views")                                  # the memory goes to the copies

    # who leaves: only the candidates; the others are reported
    error_reasons, untouched = {}, {}
    for conf, mm in sorted(out_of_race.items()):
        text = "; ".join(f"selection_checks {c}: {m}" for c, m in mm)
        if role.get(conf) == "candidate":
            error_reasons[conf] = text
        else:
            untouched[conf] = dict(role=role.get(conf), reasons=[f"{c}: {m}" for c, m in mm])
    for conf in sorted(in_sample):
        if role.get(conf) != "candidate":
            untouched.setdefault(conf, dict(role=role.get(conf), reasons=[]))["reasons"].append("C4: not a candidate")
    in_sample = {c for c in in_sample if role.get(c) == "candidate"}
    report["out_of_the_race"] = {c: [f"{x}: {m}" for x, m in out_of_race[c]] for c in sorted(error_reasons)}
    report["calibration_in_sample"] = sorted(in_sample)
    report["reported_untouched"] = untouched
    if untouched:
        report["warnings"].append(f"{len(untouched)} configurations that are not candidates (nulls, floors, controls) have "
                                  "a defect: reported, not touched, to look at before fixing")
    per_check = defaultdict(set)
    for c, mm in out_of_race.items():
        for x, _ in mm:
            if role.get(c) == "candidate":
                per_check[x].add(c)
    report["counts"] = {x: len(v) for x, v in sorted(per_check.items())}
    report["counts"].update(C4=len(in_sample), C5=len(r6), out_of_the_race=len(error_reasons),
                            candidates_in_all=sum(r == "candidate" for r in role.values()))

    for name, t in (("repetitions.csv", t_rep), ("coverage_incomplete_views.csv", t_vis), ("coverage.csv", t_cov),
                    ("cost_entries.csv", t_ce), ("cost_configurations.csv", t_cc), ("scores_per_file.csv", t_nf),
                    ("bench_cells.csv", t_cel)):
        t.to_csv(folder / name, index=False)
    outputs = write_checked(passes, folder, error_reasons, in_sample, r6, report)
    report["outputs"] = outputs
    report["report_tables"] = {n: sha256(folder / n) for n in sorted(os.listdir(folder)) if n.endswith(".csv")
                               and n not in outputs}
    f_rep = folder / "checks_report.json"
    f_rep.write_text(json.dumps(report, indent=1, ensure_ascii=False, default=str), encoding="utf-8")

    # the derived input of the meter: the same form as the filter's, so that its W3 accepts the copies
    docs = [p["doc"] for p in passes]
    modes = {d.get("attribution_mode") for d in docs}
    if len(modes) != 1:
        raise SystemExit(f"passes of the meter with different attribution modes: {sorted(map(str, modes))}")
    test_mode = any(bool(d.get("test_mode") or (d.get("anchors") or {}).get("test_mode")) for d in docs)
    derived = dict(derived=True, written_by=WRITTEN_BY, code_sha256=sha256(__file__), test_mode=test_mode,
                   anchors=dict(test_mode=test_mode), assignment=docs[0].get("assignment"), outputs=outputs,
                   attribution_mode=modes.pop(), checks_report_sha256=sha256(f_rep),
                   checks="C1-C7 on these copies, then the family A filter and the selection",
                   source_tables={x: sha256(x) for p in passes for x in (p["per_run"], p["per_judgement"])},
                   source_inputs=[{"file": p["inputs"], "sha256": sha256(p["inputs"]),
                                   "outputs": p["doc"].get("outputs"), "list": p["doc"].get("list"),
                                   "attribution_mode": p["doc"].get("attribution_mode"),
                                   "anchors": p["doc"].get("anchors"), "code": p["doc"].get("code")} for p in passes])
    f_in = folder / "input_launch_meter_checked.json"
    f_in.write_text(json.dumps(derived, indent=1, sort_keys=True, ensure_ascii=False, default=str), encoding="utf-8")
    del passes, results

    # C9: the family A filter as it is, then the selection, in processes of their own (memory)
    filt = out / "family_a"
    copies = sorted(folder / n for n in outputs)
    cmd = [sys.executable, "-I", "-B", "-m", "ros2_anomaly.orchestration.launch.selection_filters", "--without-family-a",
           "--per-run"] + [str(x) for x in copies if x.name.startswith("per_run_")] + \
          ["--per-judgement"] + [str(x) for x in copies if x.name.startswith("per_judgement_")] + \
          ["--meter-inputs", str(f_in), "--out", str(filt)]
    print("family A filter:", " ".join(cmd), flush=True)
    if subprocess.call(cmd) != 0:
        raise SystemExit(f"the family A filter exited with an error: checked copies and report stay in {folder}")
    sel = out / "selection" / ("checked_selection.json" if a.protocol == "P0"
                               else f"checked_selection_{a.protocol}_alongside.json")
    sel.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-I", "-B", "-W", "ignore::FutureWarning", "-m", "ros2_anomaly.orchestration.launch.selection",
           "--per-run", str(filt / "per_run_filtered.csv"), "--per-judgement", str(filt / "per_judgement_filtered.csv"),
           "--meter-inputs", str(filt / "input_launch_meter_filtered.json"), "--assignment", str(a.assignment),
           "--out", str(sel), "--protocol", a.protocol] + (["--test-mode"] if a.test_mode else [])
    print("selection:", " ".join(cmd), flush=True)
    if subprocess.call(cmd) != 0:
        raise SystemExit("the selection on the filtered copies exited with an error")
    floors = check_floors(sel)                                                      # C8
    (sel.parent / "literature_floors.json").write_text(json.dumps(floors, indent=1, ensure_ascii=False))

    lines = [f"selection_checks.py, protocol {a.protocol}, {time.time() - t0:.0f} s",
             f"candidates {report['counts']['candidates_in_all']}, out of the race {len(error_reasons)}, "
             f"calibration in sample (C4) {len(in_sample)}, R6banco without Slow Drift (C5) {len(r6)}"]
    lines += [f"  {x}: {n} configurations" for x, n in sorted(report["counts"].items()) if x.startswith("C")]
    lines += [f"  not candidates with a defect, reported: {len(untouched)}"]
    lines += [f"  WARNING {x}" for x in report["warnings"]]
    lines += [f"a floor from the literature wins: {v['model']} ({v['fault_class']}, route {v['route']}, {v['where']})"
              for v in floors["win"]] or ["no floor from the literature wins"]
    lines += [f"selection: {sel}", f"report: {f_rep}", "the selection is not fixed here"]
    (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


def launch_datasets_root() -> Path:
    from ros2_anomaly.orchestration.launch import perimeter as P    # noqa: PLC0415
    return Path(P.launch_root(P.read_registry()))


def main(argv=None):
    ap = argparse.ArgumentParser(description="checks on the tables of the meter, the family A filter and the selection")
    ap.add_argument("--plan", required=True, help="the plan of the executor (plans/plan_<sha>.json)")
    ap.add_argument("--output", help="the folder of the launch, if it is not the one written in the plan")
    ap.add_argument("--assignment", required=True)
    ap.add_argument("--per-run", nargs="+", required=True)
    ap.add_argument("--per-judgement", nargs="+", required=True)
    ap.add_argument("--meter-inputs", nargs="+", required=True)
    ap.add_argument("--datasets", default=None, help="root of the launch datasets (default: from the registry)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--protocol", default="P0", choices=("P0", "P1"))
    ap.add_argument("--processes", type=int, default=1, help="processes to read the score files (C4, C6)")
    ap.add_argument("--test-mode", action="store_true", help="accept meter inputs written in test mode (W3)")
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
