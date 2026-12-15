"""The Step under the moving reference: judgements, the rule of the missed faults, the shortlist and the method against
the fixed thresholds.

Judgements. Every adapted model of the Step that the bench redoes with the moving reference of 24 windows is judged
with each of the four persistence rules (entries <model>@moving24.<rule>) in two ways: with the fixed thresholds of the
launch and with the alarm method of the Step (``alarms/gate_and_scale.py``), the latter in the three readings of the
warning of a regime change. Every judgement also judges the 14 sham runs of development, where they are.

The rule of the missed faults. A unit (a model with a persistence rule) is judged with the method when, on the
development boots, the method misses no fault of the Step that the fixed thresholds on the same moving reference and
with the same rule catch with the right node at the operating point of one false alarm per hour (main reading of the
warning); otherwise the unit keeps the fixed thresholds. Then every model takes its best unit and the shortlist rule
of the work gives the five best models that read node names and the best one that does not.

Usage: python -m ros2_anomaly.reproduce.step judge | shortlist | against-fixed | frozen-shortlist (--help for the inputs).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from ros2_anomaly.alarms.bench import FOLDS, BenchData, FixedThresholds, Entry, model_entries, resolve
from ros2_anomaly.alarms.gate_and_scale import (READINGS, GateAndScale, apply_with_warning, reading_states,
                                                suspensions)
from ros2_anomaly.evaluation.episodes import (FILE_COLUMNS, equivalent_episodes, from_file_columns, judge_recording,  # noqa: F401
                                              recording_rows, to_file_columns)
from ros2_anomaly.evaluation.operating_points import POINT_LABELS, WINDOW_SECONDS

# The per-recording files are written with the public names of the false episodes (evaluation/episodes.py).

PROCEDURES = {"fixed_thresholds": FixedThresholds, "gate_and_scale": GateAndScale}
WITHOUT_NAMES_PREFIX = "name_free_"
CSV_FLOAT = "%.17g"


def without_names(model: str) -> bool:
    """A detector that does not read node names: the name-free family of the launch."""
    return str(model).startswith(WITHOUT_NAMES_PREFIX)


def _runs_of_alarm(b):
    b = np.asarray(b, bool)
    return int((b & ~np.r_[False, b[:-1]]).sum())


# ====================================================================== judging one entry
def judge_entry(job: dict) -> dict:
    """One entry with one procedure and its parameters: the three readings per recording, the suspensions of the gate,
    one row per recording with the counts of the gate, the thresholds, the shams.

    job: entry (Entry), data_folder, procedure ("fixed_thresholds" or "gate_and_scale"), parameters, shams (bool),
    without_runs (runs left out of training and judgement), name (the name of the entry in the tables, optional)."""
    t0 = time.time()
    v: Entry = job["entry"]
    name = job.get("name") or v.name
    procedure = job["procedure"]
    method_class = PROCEDURES[procedure]
    parameters = dict(job.get("parameters") or {})
    left_out = set(job.get("without_runs") or [])
    data = BenchData(v, Path(job["data_folder"]))
    ctx = data.context()
    slow_drift = v.fault_class == "slow_drift"
    changes = {str(k): int(c) for k, c in (data.doc.get("regime_changes") or {}).items()}
    shams = None
    if job.get("shams"):
        f = Path(job["data_folder"]) / "shams" / f"{v.key}.pkl"
        if f.exists():
            from ros2_anomaly.alarms.bench import read_bench_file
            shams = read_bench_file(f)
    tables = {q: [] for q in READINGS}
    SU_rows, REC_rows, TH_rows, SH_rows = [], [], [], []
    on = with_scale = None
    for rep in data.repetitions:
        for k in range(FOLDS):
            training, judged = data.view(rep, k)
            if left_out:
                training = [r for r in training if r.run not in left_out]
                judged = [r for r in judged if r.run not in left_out]
            m = method_class(**parameters)
            m.fit([r.clean_view(bool(m.uses_nodes), bool(m.uses_reference)) for r in training], ctx)
            on, with_scale = getattr(m, "on", None), getattr(m, "with_scale", None)
            trigger = m.alarm_kind == "trigger"
            for mac, (th, kk) in m.thresholds.items():
                for j, pt in enumerate(POINT_LABELS):
                    TH_rows.append(dict(entry=name, repetition=rep, fold=k, machine=mac, point=pt,
                                        threshold=float(np.asarray(th, float)[j]), k=float(kk)))
            counts = {q: [] for q in READINGS}
            for r in judged:
                A, AV, SU, OP, mute = apply_with_warning(m, r)
                p = r.clean
                w = np.asarray(r.windows).astype(int)
                susp = suspensions(SU, OP, w, changes.get(str(r.run)))
                X = reading_states(A, AV, p, susp)
                for q in READINGS:
                    counts[q].append(judge_recording(r.judged, np.ascontiguousarray(X[q].T), trigger, slow_drift))
                jr = r.judged
                row = dict(entry=name, repetition=rep, fold=k, machine=r.machine, run=str(r.run), long_clean=bool(r.long_clean),
                           event=bool(jr.event), rows=int(r.n), clean_rows=int(p.sum()), mute=bool(mute),
                           openings=int(OP.sum()), openings_clean=int((OP & p).sum()), suspended=int(SU.sum()),
                           suspended_clean=int((SU & p).sum()), suspended_zone=int((SU & jr.zone).sum()),
                           fault_starts_suspended=bool(len(jr.zone_idx) and SU[jr.zone_idx[0]]),
                           declared_change=changes.get(str(r.run)))
                for j, pt in enumerate(POINT_LABELS):
                    row[f"alarm_rows_{pt}"] = int(A[:, j].sum())
                    row[f"warning_rows_clean_{pt}"] = int((AV[:, j] & p).sum())
                    row[f"warning_runs_clean_{pt}"] = _runs_of_alarm(AV[:, j] & p)
                REC_rows.append(row)
                for i0, j1, right, dist in susp:
                    where = ("clean" if p[i0] else ("zone" if jr.zone[i0] else ("fault" if r.fault[i0] else "other")))
                    s = dict(entry=name, repetition=rep, fold=k, machine=r.machine, run=str(r.run), long_clean=bool(r.long_clean),
                             run_type=r.run_type, row=int(i0), window=int(w[i0]), end_window=int(w[j1]), length=int(j1 - i0 + 1),
                             where=where, suspended_clean=int(p[i0:j1 + 1].sum()), declared_change=changes.get(str(r.run)),
                             distance=dist, right=bool(right))
                    for j, pt in enumerate(POINT_LABELS):
                        av = AV[i0:j1 + 1, j] & p[i0:j1 + 1]
                        s[f"warning_clean_{pt}"] = bool(av.any())
                        s[f"warning_rows_clean_{pt}"] = int(av.sum())
                        s[f"warning_episodes_{pt}"] = float(equivalent_episodes(
                            np.where(np.arange(r.n) >= i0, AV[:, j] & p, False) & (np.arange(r.n) <= j1))[0])
                    SU_rows.append(s)
            for q in READINGS:
                rr = recording_rows(v.name, v.fault_class, v.reference, rep, k, [r.judged for r in judged], counts[q])
                for x in rr:
                    x["entry"] = name
                tables[q] += rr
            if shams is not None:
                for x in [x for x in shams["shams"] if x["fold"] == k and x["repetition"] == rep]:
                    SH_rows += _judge_sham(m, x, v, data, trigger, name, rep, k)
    out = {q: pd.DataFrame(tables[q]) for q in READINGS}
    for q in READINGS:
        out[q].insert(0, "procedure", procedure)
    return dict(entry=name, bench_entry=v.name, fault_class=v.fault_class, method=procedure, parameters=parameters,
                on=on, with_scale=with_scale, tables=out, suspensions=pd.DataFrame(SU_rows), recordings=pd.DataFrame(REC_rows),
                thresholds=pd.DataFrame(TH_rows), shams=pd.DataFrame(SH_rows), seconds=round(time.time() - t0, 1))


def _judge_sham(m, x, v, data, trigger, name, rep, k):
    from ros2_anomaly.alarms.bench import make_recording
    step = Entry(name=v.name, fault_class="step", configuration=v.configuration, rule=v.rule, reference=v.reference,
                 node="launch")
    r = make_recording(("sham", x["run"]), x, step, data.attribution, {x["boot"]: x["boot"]})
    r.judged.event = True
    A, AV, SU, OP, _mute = apply_with_warning(m, r)
    X = reading_states(A, AV, r.clean, suspensions(SU, OP, np.asarray(x["window"]).astype(int), None))
    rows = []
    for q in READINGS:
        o = judge_recording(r.judged, np.ascontiguousarray(X[q].T), trigger, False)
        for j, pt in enumerate(POINT_LABELS):
            rows.append(dict(reading=q, entry=name, repetition=rep, fold=k, machine=r.machine, sham=x["label"], point=pt,
                             alarm_inside=bool(o["caught"][j]), culprit_right=bool(o["right_node"][j]),
                             prologue_episodes=float(o["episodes"][j]),
                             prologue_hours=float(r.clean.sum() * WINDOW_SECONDS / 3600.0),
                             openings=int(OP.sum()), suspended_in_zone=int((SU & r.judged.zone).sum()),
                             warning_in_zone=bool((AV[:, j] & r.judged.zone).any())))
    return rows


def write_judgement(result: dict, folder: Path, job: dict | None = None) -> None:
    """The judgement of one entry in a new folder: the three readings (per recording), suspensions, recordings,
    thresholds and shams as CSV files, and the job."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    for q in READINGS:
        to_file_columns(result["tables"][q]).to_csv(folder / f"{q}.csv.gz", index=False, float_format=CSV_FLOAT)
    for key, file in (("suspensions", "suspensions"), ("recordings", "recordings"), ("thresholds", "thresholds"),
                      ("shams", "shams")):
        result[key].to_csv(folder / f"{file}.csv", index=False, float_format=CSV_FLOAT)
    done = dict(entry=result["entry"], procedure=result["method"], parameters=result["parameters"], on=result["on"],
                with_scale=result["with_scale"], seconds=result["seconds"])
    if job:
        done.update({k: v for k, v in job.items() if k in ("model", "rule", "configuration", "reference", "scores_sha256",
                                                            "shams_sha256")})
    (folder / "done.json").write_text(json.dumps(done, indent=1) + "\n")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def judge_models(data_folder: Path, out: Path, registry: dict, entries: str = "moving24_rules", processes: int = 4,
                 shams: bool = True) -> pd.DataFrame:
    """Every entry of the set with the fixed thresholds and with the method (without_names from the model name),
    one folder per entry and procedure under `out`, and the index of the folders."""
    data_folder, out = Path(data_folder), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for v in resolve(entries, registry):
        model = v.name.split("@")[0]
        f = data_folder / "scores" / f"{v.key}.pkl"
        fs = data_folder / "shams" / f"{v.key}.pkl"
        for procedure, par in (("fixed_thresholds", {}), ("gate_and_scale", {"without_names": without_names(model)})):
            jobs.append(dict(entry=v, data_folder=str(data_folder), procedure=procedure, parameters=par, shams=shams,
                             _folder=str(out / f"{v.name}__{procedure}"),
                             _extra=dict(model=model, rule=v.rule, configuration=v.configuration, reference=v.reference,
                                         scores_sha256=_sha256(f), shams_sha256=_sha256(fs) if fs.exists() else "")))
    rows = []
    with Pool(max(1, min(processes, len(jobs)))) as pool:
        for folder, extra, res in pool.imap_unordered(_one, jobs, chunksize=1):
            rows.append(dict(extra, entry=res["entry"], procedure=res["method"], on=res["on"], with_scale=res["with_scale"],
                             folder=Path(folder).name, seconds=res["seconds"]))
    index = pd.DataFrame(rows).sort_values(["entry", "procedure"]).reset_index(drop=True)
    index.to_csv(out / "index.csv", index=False)
    return index


def _one(job):
    folder = job.pop("_folder")
    extra = job.pop("_extra")
    res = judge_entry(job)
    write_judgement(res, Path(folder), extra)
    return folder, extra, dict(entry=res["entry"], method=res["method"], on=res["on"], with_scale=res["with_scale"],
                               seconds=res["seconds"])


# ====================================================================== the units under the moving reference
MACHINE_ORDER = ("tiago", "tiago_pro", "simulation")
LAUNCH_PROTOCOL = "launch"


def tensors(R: pd.DataFrame):
    """The tensors of one unit from its per-recording table: P (machine, fold, point) catches with the right node, G
    (machine, fold) faults, E false episodes and O clean hours, averaged over the repetitions."""
    nrep = int(R.repetition.nunique())
    P, G, E, O = np.zeros((3, 5, 4)), np.zeros((3, 5)), np.zeros((3, 5, 4)), np.zeros((3, 5, 4))
    for (m, f), g in R.groupby(["machine", "fold"]):
        i, k = MACHINE_ORDER.index(str(m)), int(f)
        ev = g[g.event.astype(bool)]
        G[i, k] = len(ev) / nrep
        hours = float(g.clean_hours.sum()) / nrep
        for j, p in enumerate(POINT_LABELS):
            P[i, k, j] = float(ev[f"right_node_{p}"].astype(float).sum()) / nrep
            E[i, k, j] = float(g[f"episodes_{p}"].sum()) / nrep
            O[i, k, j] = hours
    return P, G, E, O


def unit_areas(P, G, E, O) -> np.ndarray:
    """The area of every machine on the union of the folds, from the tensors of one unit."""
    from ros2_anomaly.evaluation.area import log_area
    with np.errstate(all="ignore"):
        y = P.sum(1) / G.sum(1)[:, None]
        x = E.sum(1) / O.sum(1)
    a = np.asarray(log_area(x, y), float)
    a[G.sum(1) <= 0] = np.nan
    return a


def numbers(R: pd.DataFrame) -> dict:
    """Tensors, areas per machine, harmonic mean and the counts at the points of one and of one sixth per hour."""
    from ros2_anomaly.evaluation.area import harmonic_rows
    P, G, E, O = tensors(R)
    a = unit_areas(P, G, E, O)
    d = dict(P=P, G=G, E=E, O=O, areas=a, harmonic=float(harmonic_rows(a[None, :])[0]))
    for i, m in enumerate(MACHINE_ORDER):
        d[f"caught_right_node_p1_{m}"] = float(P[i, :, 2].sum())
        d[f"faults_{m}"] = float(G[i].sum())
        with np.errstate(all="ignore"):
            d[f"false_alarms_per_hour_p1_{m}"] = float(E[i, :, 2].sum() / O[i, :, 2].sum())
            d[f"false_alarms_per_hour_p1over6_{m}"] = float(E[i, :, 0].sum() / O[i, :, 0].sum())
        d[f"caught_right_node_p1over6_{m}"] = float(P[i, :, 0].sum())
    return d


def missed_and_gained(fixed: pd.DataFrame, gated: pd.DataFrame, point: str):
    """(missed per fold [5], gained): faults of the Step caught with the right node at the point by the fixed thresholds
    and not by the method, fold by fold, and the other way round in all; averaged over the repetitions."""
    keys = ["repetition", "fold", "machine", "run"]
    nrep = max(1, int(fixed.repetition.nunique()))
    a = fixed[fixed.event.astype(bool)].set_index(keys).sort_index()
    b = gated[gated.event.astype(bool)].set_index(keys).sort_index()
    x, y = a[f"right_node_{point}"].astype(bool), b[f"right_node_{point}"].astype(bool)
    missed = x & ~y
    per_fold = np.zeros(5)
    for k, n_ in missed.groupby(level="fold").sum().items():
        per_fold[int(k)] = float(n_) / nrep
    return per_fold, float((~x & y).sum()) / nrep


def shams_ringing(F: pd.DataFrame, reading: str):
    """(number of shams, how many ring at each of the four points) in the reading."""
    if not len(F):
        return 0, [np.nan] * 4
    f = F[F.reading == reading] if "reading" in F.columns else F
    n = f.sham.nunique()
    return int(n), [int(f[f.point == p].groupby("sham").alarm_inside.max().sum()) for p in POINT_LABELS]


def load_judgements(folder: Path) -> dict:
    """{(model, rule): {procedure: judgement}} from the folders written by judge_models (the last one per entry)."""
    from ros2_anomaly.evaluation.episodes import read_recording_table
    folder = Path(folder)
    index = pd.read_csv(folder / "index.csv")
    out = {}
    for r in index.itertuples():
        d = folder / r.folder
        x = dict(folder=r.folder, configuration=r.configuration, on=r.on, with_scale=r.with_scale)
        x["tables"] = {q: from_file_columns(read_recording_table(d / f"{q}.csv.gz"))
                       for q in (READINGS if r.procedure == "gate_and_scale" else ("not_counted",))}
        for key, name in (("shams", "shams"), ("suspensions", "suspensions"), ("recordings", "recordings")):
            f = d / f"{name}.csv"
            x[key] = (pd.read_csv(f, dtype={"entry": str, "machine": str}, float_precision="round_trip")
                      if f.exists() and f.stat().st_size > 5 else pd.DataFrame())
        out.setdefault((r.model, r.rule), {})[r.procedure] = x
    return out


def new_units(J: dict, launch_rule: dict) -> tuple[pd.DataFrame, dict, dict]:
    """One row per adapted model and rule with both procedures judged: the areas of the fixed thresholds and of the
    method in the three readings, the counts, the faults missed and gained by the method, the procedure of the rule of
    the missed faults, the shams that ring, the warnings. Returns (table, numbers per (model, rule, key), missed per fold)."""
    from ros2_anomaly.alarms.bench import RULES
    ready = sorted({m for (m, r) in J if all(((m, x) in J and "gate_and_scale" in J[(m, x)] and "fixed_thresholds" in J[(m, x)])
                                             for x in RULES)})
    rows, NUM, MISSED = [], {}, {}
    for m in ready:
        for rule in RULES:
            g = J[(m, rule)]
            gate, fixed = g["gate_and_scale"], g["fixed_thresholds"]
            row = dict(model=m, rule=rule, launch_rule=(rule == launch_rule[m]), configuration=gate["configuration"],
                       method_on=bool(gate["on"]), with_scale=bool(gate["with_scale"]))
            row["how_it_applies"] = "gate_and_scale" if row["with_scale"] else ("gate_only" if row["method_on"] else "as_fixed")
            for key, R in (("fixed_thresholds", fixed["tables"]["not_counted"]),) + tuple((q, gate["tables"][q]) for q in READINGS):
                n = numbers(R)
                NUM[(m, rule, key)] = n
                row[f"area_{key}"] = n["harmonic"]
                for i, mac in enumerate(MACHINE_ORDER):
                    row[f"area_{key}_{mac}"] = float(n["areas"][i])
                for k in ("caught_right_node_p1", "false_alarms_per_hour_p1", "caught_right_node_p1over6", "false_alarms_per_hour_p1over6"):
                    for mac in MACHINE_ORDER:
                        row[f"{k}_{key}_{mac}"] = n[f"{k}_{mac}"]
            for mac in MACHINE_ORDER:
                row[f"faults_{mac}"] = NUM[(m, rule, "fixed_thresholds")][f"faults_{mac}"]
                row[f"clean_hours_{mac}"] = float(NUM[(m, rule, "fixed_thresholds")]["O"][MACHINE_ORDER.index(mac), :, 0].sum())
            pf, gained = missed_and_gained(fixed["tables"]["not_counted"], gate["tables"]["only_if_wrong"], "p1")
            MISSED[(m, rule)] = pf
            row["missed_p1"], row["gained_p1"] = float(pf.sum()), gained
            for k in range(5):
                row[f"missed_p1_fold{k}"] = float(pf[k])
            pn, _ = missed_and_gained(fixed["tables"]["not_counted"], gate["tables"]["not_counted"], "p1")
            row["missed_p1_not_counted"] = float(pn.sum())
            p6, g6 = missed_and_gained(fixed["tables"]["not_counted"], gate["tables"]["only_if_wrong"], "p1over6")
            row["missed_p1over6"], row["gained_p1over6"] = float(p6.sum()), g6
            row["procedure"] = "gate_and_scale" if pf.sum() <= 0 else "fixed_thresholds"
            key = "only_if_wrong" if pf.sum() <= 0 else "fixed_thresholds"
            row["area_field_of_use"] = row[f"area_{key}"]
            for mac in MACHINE_ORDER:
                row[f"area_field_of_use_{mac}"] = row[f"area_{key}_{mac}"]
            nf, so = shams_ringing(fixed["shams"], "not_counted")
            row["shams"] = nf
            row["shams_fixed_thresholds"] = "/".join(str(x) for x in so)
            for q in READINGS:
                _, sv = shams_ringing(gate["shams"], q)
                row[f"shams_{q}"] = "/".join(str(x) for x in sv)
            sp = gate["suspensions"]
            clean = sp[sp["where"] == "clean"] if len(sp) else sp
            row["warnings"], row["warnings_clean"] = int(len(sp)), int(len(clean))
            row["warnings_clean_right"] = int(clean["right"].sum()) if len(clean) else 0
            for mac in MACHINE_ORDER:
                cm = clean[clean.machine == mac] if len(clean) else clean
                row[f"warnings_clean_{mac}"] = int(len(cm))
                row[f"warnings_clean_right_{mac}"] = int(cm["right"].sum()) if len(cm) else 0
            rg = gate["recordings"]
            nrep = max(1, int(fixed["tables"]["not_counted"].repetition.nunique()))
            ev = rg[rg.event.astype(bool)] if len(rg) else rg
            row["step_faults_with_suspension_in_zone"] = float((ev.suspended_zone > 0).sum()) / nrep if len(ev) else 0.0
            row["step_faults_starting_suspended"] = float(ev.fault_starts_suspended.astype(bool).sum()) / nrep if len(ev) else 0.0
            row["clean_share_suspended"] = float(rg.suspended_clean.sum() / rg.clean_rows.sum()) if len(rg) else 0.0
            rows.append(row)
    return pd.DataFrame(rows), NUM, MISSED


def new_unit_tensors(U: pd.DataFrame, NUM: dict, J: dict) -> list[dict]:
    """The two versions of every new unit (method in the main reading, fixed thresholds), in the order of the pool."""
    from ros2_anomaly.alarms.bench import RULES
    out = []
    for m in sorted(set(U.model)):
        for rule in RULES:
            for key in ("only_if_wrong", "fixed_thresholds"):
                n = NUM[(m, rule, key)]
                out.append(dict(model=m, configuration=J[(m, rule)]["gate_and_scale"]["configuration"], rule=rule,
                                protocol=f"moving24, {key}", P=n["P"], G=n["G"], E=n["E"], O=n["O"]))
    return out


def build_pool(base, new: list[dict], adapted_models: set, sort_key=None, default_role: str | None = None):
    """The pool of the shortlist: the units of the launch of the models that are not adapted on the recording, then the
    new units of the adapted models (both versions of each). sort_key breaks the ties by name (evaluation/nested.py).

    A new unit takes the role its model has in the launch. A model that the launch does not have (the two detectors
    built for the Broken Correlation) takes default_role: "candidate" for that class, because they were built to
    compete for its list, and the frozen list of the class was chosen with them as candidates; without default_role
    such a model stops the pool, so that no model enters with a role nobody gave it."""
    from ros2_anomaly.evaluation.nested import UnitPool
    keep = ~base.units["model"].isin(adapted_models).to_numpy()
    if int(base.units.groupby("model")["role"].nunique().max()) != 1:
        raise ValueError("a model with two roles")
    role = base.units.groupby("model")["role"].first()
    old = base.units.loc[keep, ["configuration", "rule", "model", "role"]].assign(protocol=LAUNCH_PROTOCOL)
    unknown = sorted({x["model"] for x in new} - set(role.index))
    if unknown and default_role is None:
        raise KeyError(f"models without a role in the launch: {unknown}")
    nn = pd.DataFrame([dict(configuration=x["configuration"], rule=x["rule"], model=x["model"],
                            role=role[x["model"]] if x["model"] in role.index else default_role, protocol=x["protocol"])
                       for x in new])
    units = pd.concat([old, nn], ignore_index=True)

    def join(a, key, shape):
        return np.concatenate([a[keep], np.stack([np.asarray(x[key], float).reshape(shape) for x in new])])
    P = join(base.P, "P", (3, 5, 4))
    G = join(base.G, "G", (3, 5))
    E = join(base.E, "E", (3, 5, 4))
    O = join(base.O, "O", (3, 5, 4))
    n = len(new)
    candidate = (units["role"] == "candidate").to_numpy()
    without = units["model"].astype(str).str.startswith(WITHOUT_NAMES_PREFIX).to_numpy()
    two = units["configuration"].astype(str).str.endswith("@two_robots").to_numpy()
    same_m = np.r_[base.same_per_model[keep], np.zeros(n, bool)]
    same_u = np.r_[base.same_per_unit[keep], np.zeros(n, bool)]
    pool = UnitPool(units, P, G, E, O, candidate, without, two, same_m, same_u, sort_key=sort_key)
    pool.new = np.r_[np.zeros(int(keep.sum()), bool), np.ones(n, bool)]
    return pool


def admission(pool, missed: dict):
    """The rule of the missed faults on the pool: the units of the launch are always admitted; of the two versions of a
    new unit, the method version is admitted when the method misses no fault, the fixed version otherwise; in fold k the
    rule counts the missed faults of the other four folds. Returns (admitted, admitted_per_fold)."""
    U = len(pool.units)
    adm = np.ones(U, bool)
    adm_fold = np.ones((5, U), bool)
    for u in np.flatnonzero(pool.new):
        key = (pool.units["model"][u], pool.units["rule"][u])
        pf = np.asarray(missed[key], float)
        method = str(pool.units["protocol"][u]).endswith("only_if_wrong")
        tot = float(pf.sum())
        adm[u] = (tot <= 0) if method else (tot > 0)
        for k in range(5):
            others = tot - float(pf[k])
            adm_fold[k, u] = (others <= 0) if method else (others > 0)
    return adm, adm_fold


def unit_label(pool, u) -> str:
    p = str(pool.units["protocol"][u])
    tail = "" if p == LAUNCH_PROTOCOL else (" (gate_and_scale)" if p.endswith("only_if_wrong") else " (fixed_thresholds)")
    return pool.units["configuration"][u] + "|" + pool.units["rule"][u] + tail


def shortlist(base, J: dict, launch_rule: dict, adapted_models: set, sort_key=None) -> dict:
    """The shortlist of the Step: the new units, the pool, the rule of the missed faults and the nested numbers.
    sort_key: the order that breaks the ties between units with the same value and the same mean area (by default the
    alphabetical order of configuration and rule; launch_order_key gives the order of the launch, which the shortlist
    command uses)."""
    from ros2_anomaly.evaluation.nested import nested_shortlist_area
    U, NUM, MISSED = new_units(J, launch_rule)
    pool = build_pool(base, new_unit_tensors(U, NUM, J), adapted_models, sort_key=sort_key)
    adm, adm_fold = admission(pool, MISSED)
    res = nested_shortlist_area(pool, "harmonic", admitted=adm, admitted_per_fold=adm_fold,
                                unit_name=lambda u: unit_label(pool, u))
    return dict(units=U, numbers=NUM, missed=MISSED, pool=pool, admitted=adm, admitted_per_fold=adm_fold, result=res)


def shortlist_rows(pool, res) -> pd.DataFrame:
    """The rows of the shortlist (five with names, then the one without), with the nested numbers per model."""
    rows = []
    for j, u in enumerate(res["sel"]):
        mod = pool.model_names[pool.model_codes[u]]
        pm = res["per_model"][mod]
        rows.append(dict(place=(j + 1 if j < 5 else "without names"), model=mod, configuration=pool.units["configuration"][u],
                         rule=pool.units["rule"][u], protocol=pool.units["protocol"][u], area=float(res["v"][u]),
                         area_tiago=float(res["A"][u, 0]), area_tiago_pro=float(res["A"][u, 1]), area_simulation=float(res["A"][u, 2]),
                         nested=pm["nested"], distinct_units_in_folds=pm["distinct_units"], units_in_folds=pm["units_in_folds"],
                         in_list_in_folds=pm["in_list_in_folds"]))
    return pd.DataFrame(rows)


def nested_summary(pool, res) -> dict:
    """The three nested numbers of the shortlist and the first ones left out."""
    p = res["places"]
    sel, con, sen = res["sel"], res["with_names"], res["without_names"]
    name = lambda u: pool.model_names[pool.model_codes[u]]  # noqa: E731
    return dict(mean_of_five_reported=float(np.mean([q["reported"] for q in p[:5]])),
                mean_of_five_nested_fixed_models=float(np.mean([res["per_model"][name(u)]["nested"] for u in sel[:5]])),
                mean_of_five_nested_choice_of_five=float(np.mean([q["nested"] for q in p[:5]])),
                without_names_reported=p[5]["reported"], without_names_nested_fixed_model=res["per_model"][name(sel[5])]["nested"],
                without_names_nested_choice=p[5]["nested"], folds_with_the_same_five=res["same_five_in_folds"],
                first_left_out_with_names=name(con[5]), unit_first_left_out=unit_label(pool, con[5]),
                area_first_left_out=float(res["v"][con[5]]), distance_from_the_fifth=float(res["v"][con[4]] - res["v"][con[5]]),
                second_without_names=name(sen[1]), area_second_without_names=float(res["v"][sen[1]]))


def places_rows(res) -> pd.DataFrame:
    return pd.DataFrame([dict(place=q["place"], reported=q["reported"], nested=q["nested"],
                              models_in_folds=";".join(q["models_in_folds"]), units_in_folds=";".join(q["units_in_folds"]))
                         for q in res["places"]])


MACHINE_LABELS = {"tiago": "tiago", "tiago_pro": "tiago_pro", "simulation": "simulation"}
PROTOCOL_LAUNCH = "launch"
PROTOCOL_NOT_REDONE = "not_judged_again"
PROTOCOL_MOVING = "moving24"


def complete_table(models: pd.DataFrame, sl: dict, inventory: dict) -> pd.DataFrame:
    """The complete table of the models of the Step: the launch numbers of every model, and for the adapted models
    redone with the moving reference the unit and the procedure of the shortlist, the areas of the two procedures and
    of the three readings, the faults missed by the method, the shams, the warnings.

    models: one row per model (columns model, paper_name, paper_config, role, without_names, fitted_on, launch_unit,
    launch_area and launch_area_<machine>, caught_right_node_p1_<machine>, false_alarms_per_hour_p1_<machine>,
    faults_<machine>); sl: the result of shortlist(); inventory: {model: why it is not redone}."""
    from ros2_anomaly.alarms.bench import RULES
    pool, r, U = sl["pool"], sl["result"], sl["units"]
    launch_rule = dict(zip(models.model, models.launch_unit.str.split("|").str[1]))
    ready = set(U.model)
    best = list(r["with_names"]) + list(r["without_names"])
    best.sort(key=lambda u: (-r["v"][u], -np.nan_to_num(np.nanmean(r["A"][u]), nan=-1), pool.name_rank[u]))
    candidate_place = {pool.model_names[pool.model_codes[u]]: k + 1 for k, u in enumerate(best)}
    in_list = {pool.model_names[pool.model_codes[u]]: (j + 1 if j < 5 else "without names") for j, u in enumerate(r["sel"])}
    rows = []
    for x in models.itertuples():
        m = x.model
        row = dict(model=m, paper_name=x.paper_name, paper_config=x.paper_config, role=x.role, without_names=bool(x.without_names),
                   fitted_on=x.fitted_on, launch_unit=x.launch_unit, launch_area=x.launch_area,
                   launch_area_tiago=x.launch_area_tiago, launch_area_tiago_pro=x.launch_area_tiago_pro,
                   launch_area_simulation=x.launch_area_simulation)
        pm = r["per_model"].get(m)
        if x.fitted_on != "run":
            row["protocol"] = PROTOCOL_LAUNCH
            row["procedure"] = "launch_numbers"
            if pm is not None:
                row.update(unit=pm["configuration"] + "|" + pm["rule"], area=100 * pm["reported"],
                           area_tiago=100 * pm["reported_tiago"], area_tiago_pro=100 * pm["reported_tiago_pro"],
                           area_simulation=100 * pm["reported_simulation"], nested_area=100 * pm["nested"])
            for mac in MACHINE_ORDER:
                row[f"caught_right_node_p1_{mac}"] = getattr(x, f"caught_right_node_p1_{mac}")
                row[f"false_alarms_per_hour_p1_{mac}"] = getattr(x, f"false_alarms_per_hour_p1_{mac}")
                row[f"faults_{mac}"] = getattr(x, f"faults_{mac}")
        elif m not in ready:
            row["protocol"] = PROTOCOL_NOT_REDONE
            row["procedure"] = "outside_the_shortlist_launch_numbers"
            row["reason"] = inventory.get(m, "")
            for mac in MACHINE_ORDER:
                row[f"caught_right_node_p1_{mac}"] = getattr(x, f"caught_right_node_p1_{mac}")
                row[f"false_alarms_per_hour_p1_{mac}"] = getattr(x, f"false_alarms_per_hour_p1_{mac}")
                row[f"faults_{mac}"] = getattr(x, f"faults_{mac}")
        else:
            rule = pm["rule"]
            with_method = str(pool.units["protocol"][pm["index"]]).endswith("only_if_wrong")
            u = U[(U.model == m) & (U.rule == rule)].iloc[0]
            ul = U[(U.model == m) & (U.rule == launch_rule[m])].iloc[0]
            um = U[U.model == m]
            io = um.area_fixed_thresholds.idxmax()
            fixed_best, rule_fixed = float(um.loc[io, "area_fixed_thresholds"]), um.loc[io, "rule"]
            im = um.area_only_if_wrong.idxmax()
            method_best, rule_method = float(um.loc[im, "area_only_if_wrong"]), um.loc[im, "rule"]

            def better(a_, b_):
                return "with_the_method" if a_ > b_ + 5e-4 else ("without_the_method" if b_ > a_ + 5e-4 else "tie")
            proc = "gate_and_scale" if with_method else "fixed_thresholds"
            if u.how_it_applies == "as_fixed":
                proc = "fixed_thresholds_the_method_does_not_apply"
            key = "only_if_wrong" if with_method else "fixed_thresholds"
            row.update(protocol=PROTOCOL_MOVING, procedure=proc, how_it_applies=u.how_it_applies if with_method else "",
                       unit=pm["configuration"] + "|" + rule, rule=rule, launch_rule=launch_rule[m],
                       area=100 * pm["reported"], area_tiago=100 * pm["reported_tiago"], area_tiago_pro=100 * pm["reported_tiago_pro"],
                       area_simulation=100 * pm["reported_simulation"], nested_area=100 * pm["nested"],
                       distinct_units_in_folds=pm["distinct_units"], units_in_folds=pm["units_in_folds"],
                       missed_p1_per_rule="; ".join(f"{q} {um[um.rule == q].missed_p1.iloc[0]:g}" for q in RULES),
                       missed_p1_at_the_rule=float(u.missed_p1), gained_p1_at_the_rule=float(u.gained_p1),
                       missed_p1_not_counted_at_the_rule=float(u.missed_p1_not_counted),
                       area_method_only_if_wrong=100 * u.area_only_if_wrong, area_method_not_counted=100 * u.area_not_counted,
                       area_method_always_counted=100 * u.area_always_counted, area_fixed_thresholds=100 * u.area_fixed_thresholds,
                       area_fixed_thresholds_best_rule=100 * fixed_best, best_rule_fixed_thresholds=rule_fixed,
                       area_method_best_rule=100 * method_best, best_rule_method=rule_method,
                       missed_p1_method_at_its_best_rule=float(um.loc[im, "missed_p1"]),
                       better_with_or_without_the_method=better(method_best, fixed_best),
                       method_minus_fixed_thresholds=100 * (method_best - fixed_best),
                       area_method_launch_rule=100 * ul.area_only_if_wrong, area_fixed_thresholds_launch_rule=100 * ul.area_fixed_thresholds,
                       missed_p1_launch_rule=float(ul.missed_p1), shams=u.shams,
                       shams_fixed_thresholds_at_four_points=u.shams_fixed_thresholds,
                       shams_method_at_four_points=u.shams_only_if_wrong,
                       shams_at_four_points=(u.shams_only_if_wrong if with_method else u.shams_fixed_thresholds))
            if with_method:
                row.update(warnings_clean=u.warnings_clean, warnings_clean_right=u.warnings_clean_right,
                           warnings_clean_per_machine="/".join(str(int(u[f"warnings_clean_{mac}"])) for mac in MACHINE_ORDER),
                           warnings_right_per_machine="/".join(str(int(u[f"warnings_clean_right_{mac}"])) for mac in MACHINE_ORDER),
                           step_faults_with_suspension_in_zone=u.step_faults_with_suspension_in_zone,
                           clean_share_suspended=u.clean_share_suspended)
            for mac in MACHINE_ORDER:
                row[f"caught_right_node_p1_{mac}"] = u[f"caught_right_node_p1_{key}_{mac}"]
                row[f"false_alarms_per_hour_p1_{mac}"] = u[f"false_alarms_per_hour_p1_{key}_{mac}"]
                row[f"faults_{mac}"] = u[f"faults_{mac}"]
        row["candidate_place"] = candidate_place.get(m, np.nan) if x.role == "candidate" else np.nan
        row["shortlist_place"] = in_list.get(m, "")
        rows.append(row)
    T = pd.DataFrame(rows)
    T["_o"] = T.area.fillna(-1)
    T = T.sort_values(["_o", "launch_area"], ascending=[False, False]).drop(columns="_o").reset_index(drop=True)
    return T


# ====================================================================== the method against the fixed thresholds
SCENARIO_ALL = "all recordings"
SCENARIO_WITHOUT = "without the three with regime changes"
SET_ALL = "all the adapted entries of the shortlist"
SET_METHOD = "the entries with the method"
SHORTLIST_LABEL = "field_of_use"


def shortlist_entries_with_procedure(L: pd.DataFrame) -> list[tuple[str, bool]]:
    """[(entry, judged with the method)] of the shortlist entries under the moving reference."""
    return [(f"{x.model}@moving24.{x.rule}", str(x.protocol).endswith("only_if_wrong")) for x in L.itertuples()
            if str(x.protocol).startswith("moving24")]


def against_fixed(L: pd.DataFrame, every: dict, without_three: dict) -> pd.DataFrame:
    """How much the method is worth on the shortlist against the fixed thresholds on the same moving reference and with
    the same rule, with the paired comparison over the entries (boots resampled inside every machine), in the three
    readings of the warning, in two scenarios: all the recordings, and without the three recordings with regime changes
    (left out of training and judgement). For an entry that keeps the fixed thresholds the difference is zero by
    construction. every, without_three: {(entry, procedure): {reading: per-recording table}}."""
    from ros2_anomaly.evaluation.intervals import paired_comparison_over_entries
    vp = shortlist_entries_with_procedure(L)
    rows = []

    def compare(scenario, D, label, pairs):
        names = [n for n, _ in pairs]
        base = pd.concat([D[(n, "fixed_thresholds")]["not_counted"] for n in names], ignore_index=True)
        for q in READINGS:
            new = pd.concat([(D[(n, "gate_and_scale")][q] if with_method else D[(n, "fixed_thresholds")]["not_counted"])
                             for n, with_method in pairs], ignore_index=True)
            PV, ME, _CO = paired_comparison_over_entries(base, new, names)
            r = dict(scenario=scenario, shortlist=label[0], set=label[1], reading=q, entries=len(names), entry="set")
            for mac in ("harmonic",) + MACHINE_ORDER:
                z = ME[(ME.quantity == "area") & (ME.machine == mac)].iloc[0]
                r[f"difference_{mac}"], r[f"low_{mac}"], r[f"high_{mac}"] = 100 * z.difference, 100 * z.diff_2_5, 100 * z.diff_97_5
            rows.append(r)
            if label[1] == SET_ALL:
                for n, with_method in pairs:
                    z = PV[(PV.entry == n) & (PV.quantity == "area")].set_index("machine")
                    rows.append(dict(scenario=scenario, shortlist=label[0], set="", reading=q, entries=1, entry=n,
                                     procedure="gate_and_scale" if with_method else "fixed_thresholds",
                                     fixed=100 * z.loc["harmonic", "base"], value=100 * z.loc["harmonic", "new"],
                                     difference_harmonic=100 * z.loc["harmonic", "difference"],
                                     **{f"difference_{mac}": 100 * z.loc[mac, "difference"] for mac in MACHINE_ORDER}))

    for scenario, D in ((SCENARIO_ALL, every), (SCENARIO_WITHOUT, without_three)):
        compare(scenario, D, (SHORTLIST_LABEL, SET_ALL), vp)
        only = [v for v in vp if v[1]]
        if 0 < len(only) < len(vp):
            compare(scenario, D, (SHORTLIST_LABEL, SET_METHOD), only)
    return pd.DataFrame(rows)


def judge_without(entries: list[Entry], data_folder: Path, runs: Sequence[str], processes: int = 4) -> dict:
    """The entries judged again with both procedures, leaving the given runs out of training and judgement:
    {(entry, procedure): {reading: per-recording table}}."""
    jobs = []
    for v in entries:
        model = v.name.split("@")[0]
        jobs.append(dict(entry=v, data_folder=str(data_folder), procedure="fixed_thresholds", parameters={}, without_runs=list(runs)))
        jobs.append(dict(entry=v, data_folder=str(data_folder), procedure="gate_and_scale",
                         parameters={"without_names": without_names(model)}, without_runs=list(runs)))
    with Pool(max(1, min(processes, len(jobs)))) as pool:
        res = pool.map(judge_entry, jobs, chunksize=1)
    return {(r["entry"], r["method"]): r["tables"] for r in res}


# ====================================================================== the frozen shortlist
def all_development(data: BenchData) -> list:
    """Every development recording of the bench file once (the union of the views of the first repetition), in the
    order of their keys as text."""
    every = {}
    for k in range(FOLDS):
        tr, ju = data.view(data.repetitions[0], k)
        for r in tr + ju:
            every[r.key] = r
    return [every[i] for i in sorted(every, key=str)]


def scales_document(method: GateAndScale) -> dict:
    """{machine: {form: [centre, scale, clean scores]}} of a method fitted with the scale."""
    return {m: {f: [method.scales[m].centre[f], method.scales[m].scale[f], method.scales[m].n[f]]
                for f in sorted(method.scales[m].centre)} for m in method.machines}


def scales_sha256(doc: dict) -> str:
    return hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()


def fit_on_all_development(entry: Entry, data_folder: Path, without_names_: bool) -> dict:
    """What the two procedures learn on all the development boots of an entry: the thresholds per machine at the four
    nominal rates and, for the method with the scale, centre and scale per node form."""
    data = BenchData(entry, data_folder)
    ctx = data.context()
    regs = all_development(data)
    m = GateAndScale(without_names=without_names_)
    m.fit([r.clean_view(True, False) for r in regs], ctx)
    f = FixedThresholds()
    f.fit([r.clean_view(False, False) for r in regs], ctx)
    out = dict(recordings=len(regs), with_scale=bool(m.with_scale),
               method_thresholds={mac: [float(x) for x in m.thresholds[mac][0]] for mac in ctx.machines},
               fixed_thresholds={mac: [float(x) for x in f.thresholds[mac][0]] for mac in ctx.machines})
    if m.with_scale:
        sc = scales_document(m)
        out.update(top5=bool(m.top5), scales=sc, scales_sha256=scales_sha256(sc),
                   typical={mac: dict(forms_with_own_scale=len(m.scales[mac].centre), typical_centre=m.scales[mac].typical_centre,
                                      typical_scale=m.scales[mac].typical_scale, floor=m.scales[mac].scale_floor)
                            for mac in ctx.machines})
    return out


def frozen_shortlist(L: pd.DataFrame, U: pd.DataFrame, data_folder: Path) -> dict:
    """The shortlist of the Step with what the sealed boots need: for every entry (the five with names in order, then
    the one without) the procedure, the rule, the development areas, and the thresholds of the two procedures fitted on
    all the development boots, with the fingerprint of the centres and scales of the method."""
    entries = []
    rows = [r for r in L.itertuples() if str(r.place) != "without names"]
    rows = sorted(rows, key=lambda r: int(r.place)) + [r for r in L.itertuples() if str(r.place) == "without names"]
    for n, x in enumerate(rows, 1):
        model = x.model
        entry = Entry(name=f"{model}@moving24.{x.rule}", fault_class="step", configuration=x.configuration, rule=x.rule,
                      reference="moving24")
        procedure = "gate_and_scale" if str(x.protocol).endswith("only_if_wrong") else "fixed_thresholds"
        u = U[(U.model == model) & (U.rule == x.rule)].iloc[0]
        fit = fit_on_all_development(entry, data_folder, without_names(model))
        d = dict(number=n, model=model, configuration=x.configuration, rule=x.rule, without_names=without_names(model),
                 adapted_on_run=True, reference="moving24", place=str(x.place), procedure=procedure,
                 missed_p1=float(u.missed_p1),
                 development=dict(area=float(x.area), area_tiago=float(x.area_tiago), area_tiago_pro=float(x.area_tiago_pro),
                                  area_simulation=float(x.area_simulation), nested=float(x.nested)),
                 thresholds=dict(gate_and_scale=fit["method_thresholds"], fixed_thresholds=fit["fixed_thresholds"]),
                 recordings=fit["recordings"], with_scale=fit["with_scale"])
        if fit["with_scale"]:
            d["scales_sha256"] = fit["scales_sha256"]
            d["top5"] = fit["top5"]
        entries.append(dict(entry=d, scales=fit.get("scales")))
    return dict(nominal_rates=[1 / 6, 1 / 3, 1.0, 6.0], entries=entries)


SHORTLIST_HEADER = """# The shortlist of the Step, as frozen before the held-out judgement that the paper reports: five detectors that read node names and
# the best one that does not, each with its persistence rule and its procedure (the alarm method of the Step where it
# misses no fault caught by the fixed thresholds, the fixed thresholds otherwise), the areas on the development boots,
# and what the two procedures learn on all the development boots: the thresholds per machine at the four nominal rates
# and, for the method with the scale, the fingerprint of the centres and scales per node form.
# Written by python -m ros2_anomaly.reproduce.step frozen-shortlist; reproduce/test_boots.py applies it.
"""


def write_frozen_shortlist(doc: dict, path: Path) -> None:
    import yaml
    body = dict(nominal_rates=doc["nominal_rates"], method="configs/alarms/step_method.yaml",
                entries=[e["entry"] for e in doc["entries"]])
    Path(path).write_text(SHORTLIST_HEADER + yaml.safe_dump(body, sort_keys=False, default_flow_style=None, width=120))


def read_frozen_shortlist(path: Path) -> dict:
    import yaml
    return yaml.safe_load(Path(path).read_text())


def entries_registry(models: list[dict], data_folder: Path) -> dict:
    """The entries of the adapted models of the Step under the moving reference of 24 windows."""
    return model_entries(models, ("moving24",), data_folder, fault_class="step")


def launch_order_key():
    """The order of the launch for the ties broken by name: (configuration, rule) ranked as the launch code sorted the
    names it wrote (ros2_anomaly.data.name_order); a configuration or rule outside its table stops."""
    from ros2_anomaly.data import name_order
    configuration, rule = name_order.sort_key("configurations"), name_order.sort_key("rules")
    n_rules = len(name_order.ranks("rules"))
    return lambda c, r: configuration(c) * n_rules + rule(r)


def launch_pool(tensors: Path, units: Path, all_units: Path, sort_key=None):
    """The pool of the units of the launch of the Step, from the judgement tensors and the two unit tables."""
    from ros2_anomaly.evaluation.area import JudgementTensors
    from ros2_anomaly.evaluation.nested import UnitPool
    return UnitPool.from_tables(JudgementTensors.load(tensors), pd.read_csv(units), pd.read_csv(all_units), sort_key=sort_key)


def main(argv=None):
    ap = argparse.ArgumentParser(description="The Step under the moving reference")
    sub = ap.add_subparsers(dest="command", required=True)
    j = sub.add_parser("judge", help="judge every adapted model with the fixed thresholds and with the method")
    j.add_argument("--data", required=True, help="the bench data folder (scores/, shams/, boots.json)")
    j.add_argument("--models", required=True, help="JSON list of the models: name, configuration, rule")
    j.add_argument("--out", required=True)
    j.add_argument("--entries", default="moving24_rules")
    j.add_argument("--processes", type=int, default=4)
    s_ = sub.add_parser("shortlist", help="the shortlist, its nested numbers and the complete table")
    s_.add_argument("--judgements", required=True, help="the folder written by judge")
    s_.add_argument("--tensors", required=True, help="the judgement tensors of the units of the launch (.npz)")
    s_.add_argument("--units", required=True, help="the units of the launch in the order of the tensors (CSV)")
    s_.add_argument("--all-units", required=True, help="every unit of the launch with its areas (CSV)")
    s_.add_argument("--models", required=True, help="the launch rows of the models of the Step (CSV, see complete_table)")
    s_.add_argument("--reasons", required=True, help="JSON {model: why it is not redone with the moving reference}")
    s_.add_argument("--ties-by-public-name", action="store_true",
                    help="break the ties by the public names instead of the order of the launch (for models outside it)")
    s_.add_argument("--out", required=True)
    a_ = sub.add_parser("against-fixed", help="the method against the fixed thresholds on the shortlist")
    a_.add_argument("--judgements", required=True)
    a_.add_argument("--shortlist", required=True, help="shortlist.csv written by shortlist")
    a_.add_argument("--data", required=True)
    a_.add_argument("--models", required=True)
    a_.add_argument("--without", required=True, help="the runs with regime changes left out in the second scenario, comma separated")
    a_.add_argument("--out", required=True)
    a_.add_argument("--processes", type=int, default=4)
    f_ = sub.add_parser("frozen-shortlist", help="the frozen shortlist with the thresholds on all the development boots")
    f_.add_argument("--shortlist", required=True)
    f_.add_argument("--new-units", required=True, help="new_units.csv written by shortlist")
    f_.add_argument("--data", required=True)
    f_.add_argument("--out", required=True, help="the YAML file to write")
    a = ap.parse_args(argv)
    if a.command == "judge":
        models = json.loads(Path(a.models).read_text())
        registry = entries_registry(models, Path(a.data))
        index = judge_models(Path(a.data), Path(a.out), registry, a.entries, min(a.processes, 4))
        print(f"{len(index)} judgements in {a.out}")
    elif a.command == "shortlist":
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=False)
        models = pd.read_csv(a.models)
        order = None if a.ties_by_public_name else launch_order_key()
        base = launch_pool(Path(a.tensors), Path(a.units), Path(a.all_units), sort_key=order)
        adapted = set(models[models.fitted_on == "run"].model)
        launch_rule = dict(zip(models.model, models.launch_unit.str.split("|").str[1]))
        sl = shortlist(base, load_judgements(Path(a.judgements)), launch_rule, adapted, sort_key=order)
        shortlist_rows(sl["pool"], sl["result"]).to_csv(out / "shortlist.csv", index=False, float_format=CSV_FLOAT)
        pd.DataFrame([nested_summary(sl["pool"], sl["result"])]).to_csv(out / "nested_summary.csv", index=False, float_format=CSV_FLOAT)
        places_rows(sl["result"]).to_csv(out / "nested_places.csv", index=False, float_format=CSV_FLOAT)
        complete_table(models, sl, json.loads(Path(a.reasons).read_text())).to_csv(out / "complete_table.csv", index=False,
                                                                                   float_format=CSV_FLOAT)
        sl["units"].to_csv(out / "new_units.csv", index=False, float_format=CSV_FLOAT)
        print(f"shortlist in {out}")
    elif a.command == "against-fixed":
        from ros2_anomaly.evaluation.episodes import read_recording_table
        L = pd.read_csv(a.shortlist)
        registry = entries_registry(json.loads(Path(a.models).read_text()), Path(a.data))
        vp = shortlist_entries_with_procedure(L)
        every = {}
        for n, _ in vp:
            for proc in PROCEDURES:
                f = Path(a.judgements) / f"{n}__{proc}"
                every[(n, proc)] = {q: from_file_columns(read_recording_table(f / f"{q}.csv.gz")) for q in READINGS}
        without = judge_without([registry["entries"][n] for n, _ in vp], Path(a.data), a.without.split(","), min(a.processes, 4))
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=False)
        against_fixed(L, every, without).to_csv(out / "against_fixed.csv", index=False, float_format=CSV_FLOAT)
    elif a.command == "frozen-shortlist":
        doc = frozen_shortlist(pd.read_csv(a.shortlist), pd.read_csv(a.new_units), Path(a.data))
        write_frozen_shortlist(doc, Path(a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
