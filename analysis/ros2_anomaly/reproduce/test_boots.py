"""The frozen choices applied to the sealed boots and to the division test: the test road.

The test road is a set of recordings on which no model was fitted and no threshold calibrated: the runs of the sealed boots and of the division test
(group S and D), or, to try the code, one fold of the development boots (group S). Every fault class that has frozen
choices enters with a judge registered here (register): the Step (below), the Slow Drift, the Broken Correlation and
the shortlist of the launch add theirs. Nothing here decides which runs are on the road: the caller passes them, already
in the bench format (alarms/bench.py), with their truth and their regime changes.

The Step. Every entry of the frozen shortlist (configs/alarms/step_shortlist.yaml) is calibrated on all the development
boots (or, on a development fold, on the other four folds) with the fixed thresholds and with the alarm method of the
Step (configs/alarms/step_method.yaml); on all the development boots the thresholds must be those of the frozen
shortlist, and the centres and scales those of its fingerprint, or the judgement stops. Then every recording of the
road is judged one window at a time with both procedures, in the three readings of the warning, with the regime changes
declared in the recording; the random check is judged the same way. The summary gives, per entry, procedure, reading,
group and machine, the faults caught with the right node with the exact Clopper-Pearson interval, the false alarms per
clean hour with the exact Garwood interval, the time in alarm, the median delay, the area of the work per machine and
their harmonic mean, and the warnings of the gate one by one.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd

from ros2_anomaly.alarms.bench import (BenchData, Entry, FixedThresholds, apply, make_recording, read_bench_file)
from ros2_anomaly.alarms.gate_and_scale import (READINGS, GateAndScale, apply_with_details, reading_states, suspensions)
from ros2_anomaly.evaluation.area import MACHINES, harmonic_mean
from ros2_anomaly.evaluation.episodes import judge_recording, per_machine, recording_rows
from ros2_anomaly.evaluation.intervals import clopper_pearson, garwood
from ros2_anomaly.evaluation.operating_points import POINT_LABELS
from ros2_anomaly.reproduce.step import FILE_COLUMNS as JUDGEMENT_FILE_COLUMNS
from ros2_anomaly.reproduce.step import all_development, scales_document, scales_sha256

STEP, SLOW_DRIFT, BROKEN_CORRELATION, LAUNCH_SHORTLIST = "step", "slow_drift", "broken_correlation", "launch_shortlist"
GROUPS = ("S", "D")
SETS = (("S+D", None), ("S", "S"), ("D", "D"))
JUDGES: dict[str, Callable] = {}
INTERVAL_ARITHMETIC = "from_level"      # the arithmetic of the published summary of the test boots (evaluation/intervals.py)
# The public names of the columns of the files of the road that differ from the names used inside: the procedure and
# the shape of the random check in every file, the false episodes in the table per recording, in the counts the faults
# caught with the right node and the faults caught whatever node.
MACHINE_COLUMNS = {"method": "procedure", "form": "shape"}
FILE_COLUMNS = {**MACHINE_COLUMNS, **JUDGEMENT_FILE_COLUMNS}
COUNT_COLUMNS = {**MACHINE_COLUMNS, "right_node": "caught_right_node", "caught": "caught_without_node"}


@dataclass(frozen=True)
class TestRoad:
    """The recordings of the road and where things are. runs: {run: (boot, machine, group)}; data_folder: the bench
    files of the road (scores/<entry key>.pkl, with the keys recordings, groups and regime_changes); development_folder:
    the development bench data; calibration_fold: None to calibrate on all the development boots, or the development
    fold that plays the road (calibration on the other four)."""
    runs: dict
    data_folder: Path
    development_folder: Path
    out: Path
    calibration_fold: int | None = None


def register(name: str, judge: Callable) -> None:
    JUDGES[name] = judge


def run(names: Sequence[str], road: TestRoad, frozen: dict) -> dict:
    """The judges of the named classes on the road; frozen: {class: its frozen choices}."""
    unknown = [n for n in names if n not in JUDGES]
    if unknown:
        raise KeyError(f"no judge registered for {unknown}")
    return {n: JUDGES[n](road, frozen[n]) for n in names}


# ====================================================================== the Step
def step_frozen(config_folder: Path) -> dict:
    """The frozen choices of the Step: the method and its judgement, and the shortlist."""
    import yaml
    config_folder = Path(config_folder)
    return dict(method=yaml.safe_load((config_folder / "step_method.yaml").read_text()),
                shortlist=yaml.safe_load((config_folder / "step_shortlist.yaml").read_text()))


def _calibration(data: BenchData, fold, repetition):
    if fold is None:
        return all_development(data)
    return data.view(repetition, fold)[0]


def _method_parameters(method_cfg: dict, without_names: bool | None) -> dict:
    p = {"K": method_cfg["gate"]["K"], "without_names": False}
    if without_names:
        p.update(method_cfg["parameters_without_names"])
    if without_names is not None:
        p["without_names"] = bool(without_names)
    return p


def _same(a, b) -> bool:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and bool(np.all((a == b) | (np.isinf(a) & np.isinf(b) & (np.sign(a) == np.sign(b)))))


def _where(r, i, judged_class) -> str:
    if r.clean[i]:
        return "clean"
    if r.fault[i]:
        return "fault_of_the_class" if (r.fault_class == judged_class and not r.long_clean) else "fault_of_another_class"
    if not r.long_clean and r.judged.t0[i] < r.judged.start_s:
        return "edge_of_the_fault_start"
    return "after_the_fault"


def _development_doc(entry: Entry, road: TestRoad, form: str):
    """The development bench file of an entry; for the random check in the form as_the_detectors, its window score
    becomes the largest node score, in memory, as on the road."""
    if not (entry.check and form == "as_the_detectors"):
        return None
    doc = dict(read_bench_file(road.development_folder / "scores" / f"{entry.key}.pkl"))
    recordings = {}
    for k, d in doc["recordings"].items():
        d = dict(d)
        A = np.where(np.isfinite(d["node_scores"]), d["node_scores"], -np.inf)
        sv = A.max(1)
        sv = np.where(np.isfinite(sv), sv, np.nan)
        d["score_rebased"] = sv
        d["score_raw"] = sv
        recordings[k] = d
    doc["recordings"] = recordings
    return doc


def road_keys(recordings: dict, repetition=None) -> tuple[list, str]:
    """The keys of the recordings of the road in the order of judgement, and that order: the order of the run names of
    the launch (ros2_anomaly.data.name_order) when every run is in its table, so that the sums of the summary are taken
    in the order of the published ones, otherwise the order of the names. The keys of a check are (seed, run) and only
    those of the repetition are kept."""
    from ros2_anomaly.data import name_order
    keys = [k for k in recordings if repetition is None or k[0] == repetition]
    runs = {k: recordings[k]["run"] for k in keys}
    try:
        rank = name_order.sort_key("runs")
        by = {k: rank(runs[k]) for k in keys}
        order = "launch"
    except name_order.UnknownOrderName:
        by, order = runs, "name"
    return sorted(keys, key=lambda k: by[k]), order


def judge_entry_on_road(entry: Entry, x: dict | None, road: TestRoad, frozen: dict, form: str = "") -> dict:
    """One entry of the shortlist (x) or one check (x None) on the road, with both procedures."""
    cfg = frozen["method"]
    tol = int(cfg["warning"]["tolerance_windows"])
    dev = BenchData(entry, road.development_folder, doc=_development_doc(entry, road, form))
    ctx = dev.context()
    road_doc = read_bench_file(road.data_folder / "scores" / f"{entry.key}{form and '__' + form}.pkl")
    groups, changes = road_doc["groups"], road_doc.get("regime_changes") or {}
    reps = list(dev.repetitions) if entry.check else [dev.repetitions[0]]
    rows, warn_rows, thresholds = [], [], {}
    control = dict(recordings=0, differing_from_apply=0)
    fold_label = -1 if road.calibration_fold is None else road.calibration_fold
    for rep in reps:
        train = _calibration(dev, road.calibration_fold, rep)
        keys, order_of_the_runs = road_keys(road_doc["recordings"], rep if entry.check else None)
        regs = [make_recording(("road", road_doc["recordings"][k]["run"]), road_doc["recordings"][k], entry, dev.attribution,
                               {road_doc["recordings"][k]["boot"]: road_doc["recordings"][k]["boot"]}) for k in keys]
        procedures = [("fixed_thresholds", FixedThresholds, {})]
        if x is not None or entry.name in cfg["checks"]:
            procedures.append(("gate_and_scale", GateAndScale, _method_parameters(cfg, None if x is None else x["without_names"])))
        for name, cls, par in procedures:
            m = cls(**par)
            m.fit([r.clean_view(bool(m.uses_nodes), bool(m.uses_reference)) for r in train], ctx)
            trigger = m.alarm_kind == "trigger"
            thresholds[f"{name}|{rep}"] = {mac: [float(v) for v in np.asarray(m.thresholds[mac][0], float)] for mac in ctx.machines}
            if name == "gate_and_scale" and getattr(m, "with_scale", False) and road.calibration_fold is None:
                thresholds[f"{name}|{rep}|scales_sha256"] = scales_sha256(scales_document(m))
            counts = {q: [] for q in READINGS}
            for r in regs:
                d = apply_with_details(m, r)
                control["recordings"] += 1
                if not np.array_equal(apply(m, r), np.ascontiguousarray(d["A"].T)):
                    control["differing_from_apply"] += 1
                if d["mute"]:
                    raise RuntimeError(f"{entry.name}: a recording reached the method without the node names")
                w = np.asarray(r.windows).astype(int)
                cw = changes.get(r.run)
                susp = suspensions(d["SU"], d["OP"], w, cw, tol)
                X = reading_states(d["A"], d["AV"], r.clean, susp)
                for q in READINGS:
                    counts[q].append(judge_recording(r.judged, np.ascontiguousarray(X[q].T), trigger, False))
                for j, (i, jumping, alive) in enumerate(d["warnings"]):
                    rows_j = np.flatnonzero(d["suspension"] == j)
                    dist = None if cw is None else int(w[i]) - int(cw)
                    warn_rows.append(dict(entry=entry.name, shape=form, procedure=name, repetition=rep, machine=r.machine,
                                          gate_k=int(m.gate_arguments[0]), jumping_at_least_k=int(jumping) >= int(m.gate_arguments[0]),
                                          group=groups.get(r.run), run=r.run, window=int(w[i]), row=int(i),
                                          position=_where(r, i, entry.fault_class), fault_class_of_run=r.fault_class,
                                          fault_type_of_run=r.run_type, long_clean=bool(r.long_clean), jumping_nodes=int(jumping),
                                          alive_nodes=int(alive), declared_change=cw, window_distance=dist,
                                          coincides=bool(dist is not None and abs(dist) <= tol), tolerance=tol,
                                          held_rows=int(len(rows_j)), held_clean_rows=int(r.clean[rows_j].sum()),
                                          warning_clean_rows_p1=int((d["AV"][rows_j, 2] & r.clean[rows_j]).sum())))
            for q in READINGS:
                rr = recording_rows(entry.name, entry.fault_class, entry.reference, rep, fold_label, [r.judged for r in regs], counts[q])
                for y in rr:
                    y.update(method=name, reading=q, form=form, group=groups.get(y["run"]))
                rows += rr
    return dict(entry=entry.name, form=form, order_of_the_runs=order_of_the_runs, recordings=_table(rows), warnings=pd.DataFrame(warn_rows),
                thresholds=thresholds, control=control)


def _table(rows: list) -> pd.DataFrame:
    """The rows per recording with the columns in a fixed order: those of a recording with a fault (every point with
    its episodes, alarm rows, catch, right node and delay), then the others in order of appearance."""
    order = list(max(rows, key=len)) if rows else []
    for r in rows:
        order += [c for c in r if c not in order]
    return pd.DataFrame(rows, columns=order)


def check_thresholds(frozen_entries: list, thresholds: dict) -> dict:
    """The thresholds learned on all the development boots against those of the frozen shortlist."""
    different, compared = [], 0
    for e in frozen_entries:
        name = f"{e['number']:02d}@moving24"
        for proc in ("gate_and_scale", "fixed_thresholds"):
            mine = (thresholds.get(name) or {}).get(f"{proc}|0")
            if mine is None:
                different.append(f"{name} {proc}: not calibrated")
                continue
            for mac, th in e["thresholds"][proc].items():
                compared += 1
                if not _same(mine[mac], th):
                    different.append(f"{name} {proc} {mac}")
        if e.get("with_scale"):
            if (thresholds.get(name) or {}).get("gate_and_scale|0|scales_sha256") != e["scales_sha256"]:
                different.append(f"{name}: centres and scales differ from the frozen fingerprint")
    return dict(ok=not different and compared > 0, compared=compared, different=different)


def per_machine_all(R: pd.DataFrame) -> pd.DataFrame:
    """The per-machine table per entry, form, procedure, reading and set of groups (S+D, S, D)."""
    out = []
    for (entry, form, method, reading), g in R.groupby(["entry", "form", "method", "reading"], sort=True):
        for name, grp in SETS:
            q = g if grp is None else g[g.group == grp]
            if not len(q):
                continue
            M = per_machine(q.drop(columns=["method", "reading", "form", "group"]))
            if not len(M):
                continue
            for c, v in (("set", name), ("reading", reading), ("method", method), ("form", form), ("entry", entry)):
                M.insert(0, c, v)
            out.append(M)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def _cp(k, n):
    return (np.nan, np.nan) if n <= 0 else clopper_pearson(k, n, arithmetic=INTERVAL_ARITHMETIC)


def _gw(e, hours):
    if hours <= 0 or e != e or abs(e - round(e)) > 1e-9:
        return (np.nan, np.nan)
    return garwood(int(round(e)), hours, arithmetic=INTERVAL_ARITHMETIC)


def counts(R: pd.DataFrame) -> pd.DataFrame:
    """Per entry, form, procedure, reading, set and machine, at every point: recordings, faults, caught with the right
    node (Clopper-Pearson 95%), caught, false episodes and clean hours (Garwood 95%), time in alarm, median delay. The
    intervals are given only with one repetition (the random check has four seeds: means, no intervals), with the
    arithmetic of the published summary, and are not given without faults, without clean hours or with a count of
    episodes that is not whole."""
    out = []
    keys = ["entry", "form", "method", "reading"]
    for k, g in R.groupby(keys, sort=True):
        for name, grp in SETS:
            q0 = g if grp is None else g[g.group == grp]
            order = [m for m in MACHINES if m in set(q0.machine)]
            for mac in order:
                q = q0[q0.machine == mac]
                nrep = q.repetition.nunique()
                ev = q[q.event]
                for p in POINT_LABELS:
                    n = len(ev) / nrep
                    kk = float(ev[f"right_node_{p}"].astype(bool).sum()) / nrep
                    kc = float(ev[f"caught_{p}"].astype(bool).sum()) / nrep
                    e = float(q[f"episodes_{p}"].sum()) / nrep
                    hours = float(q.clean_hours.sum()) / nrep
                    delay = ev.loc[ev[f"caught_{p}"].astype(bool), f"delay_{p}"]
                    cp = _cp(int(kk), int(n)) if nrep == 1 else (np.nan, np.nan)
                    gw = _gw(e, hours) if nrep == 1 else (np.nan, np.nan)
                    out.append(dict(zip(keys, k), set=name, machine=mac, point=p, repetitions=nrep, recordings=len(q) / nrep,
                                    faults=n, right_node=kk, cp_low=cp[0], cp_high=cp[1], caught=kc, false_episodes=e,
                                    clean_hours=hours, false_alarms_per_hour=(e / hours if hours > 0 else np.nan),
                                    garwood_low=gw[0], garwood_high=gw[1],
                                    alarm_time_share_clean=float(q[f"alarm_rows_{p}"].sum() / max(q.clean_rows.sum(), 1)),
                                    median_delay_s=float(delay.median()) if len(delay) else np.nan))
    return pd.DataFrame(out)


def areas(M: pd.DataFrame) -> pd.DataFrame:
    """The area of the work per machine and the harmonic mean over the machines with faults, per entry, form,
    procedure, reading and set."""
    out = []
    for k, g in M.groupby(["entry", "form", "method", "reading", "set"], sort=True, dropna=False):
        row = dict(zip(["entry", "form", "method", "reading", "set"], k))
        for m in g.itertuples():
            row[f"area_{m.machine}"] = float(m.area)
            row[f"area_without_node_{m.machine}"] = float(m.area_without_node)
            row[f"faults_{m.machine}"] = float(m.faults)
        row["machines_with_area"] = ",".join(m for m in MACHINES if m in set(g.machine.astype(str)))
        row["area_harmonic"] = harmonic_mean(g.area)
        row["area_without_node_harmonic"] = harmonic_mean(g.area_without_node)
        out.append(row)
    return pd.DataFrame(out)


def read_judgement(folder: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The per-recording and per-machine tables of a judgement of the road, read back as the summary reads them."""
    folder = Path(folder)
    inside = {v: k for k, v in FILE_COLUMNS.items()}
    R = pd.read_csv(folder / "per_recording.csv.gz", dtype={"entry": str, "machine": str, "shape": str},
                    keep_default_na=False, na_values=[""], float_precision="round_trip").rename(columns=inside)
    R["form"] = R["form"].fillna("")
    R["group"] = R["group"].astype(str)
    for c in [c for c in R.columns if c.startswith(("caught_", "right_node_"))] + ["event", "long_clean"]:
        R[c] = R[c].astype(str).str.lower().isin(("true", "1", "1.0"))
    M = pd.read_csv(folder / "per_machine.csv", dtype={"entry": str, "machine": str, "shape": str}, keep_default_na=False,
                    na_values=[""]).rename(columns={v: k for k, v in MACHINE_COLUMNS.items()})
    M["form"] = M["form"].fillna("")
    return R, M


def summarise(folder: Path) -> None:
    """counts.csv and areas.csv of a judgement of the road, from its tables as written (the summary is a separate step:
    it reads the tables back, so its numbers are those of the files)."""
    R, M = read_judgement(folder)
    counts(R).rename(columns=COUNT_COLUMNS).to_csv(Path(folder) / "counts.csv", index=False)
    areas(M).rename(columns=MACHINE_COLUMNS).to_csv(Path(folder) / "areas.csv", index=False)


def judge_step(road: TestRoad, frozen: dict) -> dict:
    """The Step on the road: every entry of the frozen shortlist and the random check, both procedures, three
    readings; the thresholds on all the development boots checked against the frozen ones before anything is kept."""
    entries = frozen["shortlist"]["entries"]
    results = []
    for x in entries:
        entry = Entry(name=f"{x['number']:02d}@moving24", fault_class="step", configuration=x["configuration"], rule=x["rule"],
                      reference="moving24", number=int(x["number"]))
        results.append(judge_entry_on_road(entry, x, road, frozen))
    thresholds = {r["entry"]: r["thresholds"] for r in results}
    check = check_thresholds(entries, thresholds) if road.calibration_fold is None else None
    if check is not None and not check["ok"]:
        raise RuntimeError(f"the thresholds on all the development boots are not the frozen ones: {check['different'][:5]}")
    for name in frozen["method"]["checks"]:
        cfg = frozen["method"]["random_check"]
        entry = Entry(name=name, fault_class="step", configuration="random", rule="K36", reference="moving24", check=True)
        for form in cfg["forms"]:
            if (road.data_folder / "scores" / f"{entry.key}__{form}.pkl").exists():
                results.append(judge_entry_on_road(entry, None, road, frozen, form=form))
    R = pd.concat([r["recordings"] for r in results], ignore_index=True)
    W = pd.concat([r["warnings"] for r in results if len(r["warnings"])], ignore_index=True) if any(len(r["warnings"]) for r in results) else pd.DataFrame()
    M = per_machine_all(R)
    out = Path(road.out)
    out.mkdir(parents=True, exist_ok=False)
    R.rename(columns=FILE_COLUMNS).to_csv(out / "per_recording.csv.gz", index=False)
    W.to_csv(out / "warnings.csv", index=False)
    M.rename(columns=MACHINE_COLUMNS).to_csv(out / "per_machine.csv", index=False)
    summarise(out)
    control = {f"{r['entry']}|{r['form']}": r["control"] for r in results}
    summary = dict(mode="all_development" if road.calibration_fold is None else f"development_fold_{road.calibration_fold}",
                   runs=len(road.runs), groups={g: sum(1 for v in road.runs.values() if v[2] == g) for g in GROUPS},
                   thresholds_check=check, recordings_applied=sum(c["recordings"] for c in control.values()),
                   applications_differing=sum(c["differing_from_apply"] for c in control.values()),
                   warnings=int(len(W)), warnings_with_fewer_than_k_jumping=int((~W["jumping_at_least_k"].astype(bool)).sum()) if len(W) else 0,
                   order_of_the_runs=sorted({r["order_of_the_runs"] for r in results}))
    (out / "thresholds.json").write_text(json.dumps({f"{r['entry']}|{r['form']}": r["thresholds"] for r in results}, indent=1) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


register(STEP, judge_step)


def main(argv=None):
    ap = argparse.ArgumentParser(description="the frozen choices on the test road")
    ap.add_argument("--classes", default=STEP)
    ap.add_argument("--road", required=True, help="the bench folder of the road (scores/)")
    ap.add_argument("--runs", required=True, help="JSON {run: [boot, machine, group]}")
    ap.add_argument("--development", required=True, help="the development bench data folder")
    ap.add_argument("--configs", default=str(Path(__file__).resolve().parents[2] / "configs" / "alarms"))
    ap.add_argument("--fold", type=int, default=None, help="a development fold as the road, calibration on the others")
    ap.add_argument("--correlation-thresholds", default=None,
                    help="the frozen thresholds of the entries of the Broken Correlation (YAML), when they are given")
    ap.add_argument("--out", required=True, help="a new folder: every class writes in its own subfolder")
    a = ap.parse_args(argv)
    from ros2_anomaly.reproduce import correlation, drift      # their judges register themselves with this module
    # run as a program this module is __main__, while the judges register with ros2_anomaly.reproduce.test_boots:
    # the two registries are made one
    from ros2_anomaly.reproduce import test_boots as registry
    correlation.register_with_test_boots()
    for name, judge in registry.JUDGES.items():
        JUDGES.setdefault(name, judge)
    configs = Path(a.configs)
    frozen = {STEP: step_frozen(configs), BROKEN_CORRELATION: correlation.correlation_frozen(configs, a.correlation_thresholds),
              SLOW_DRIFT: drift.drift_frozen(configs)}
    runs = {k: tuple(v) for k, v in json.loads(Path(a.runs).read_text()).items()}
    out = {}
    for name in a.classes.split(","):
        road = TestRoad(runs=runs, data_folder=Path(a.road), development_folder=Path(a.development), out=Path(a.out) / name,
                        calibration_fold=a.fold)
        out.update(run([name], road, frozen))
    print(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
