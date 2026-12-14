#!/usr/bin/env python3
"""The selection of the final launch, from the judgements of meter.py.

The rule, per class, on P0, at 1/3 false alarm per hour:
- measure of a configuration on a machine: catches beyond chance with the MINIMUM over the repetitions; for Step and Broken Correlation the attributed catch at K = 5 per process beyond chance; for the Slow Drift A(10) on the saturation runs;
- bar of the nulls: the best of the admitted null models, same machine, class, point, protocol and same folds; distance = measure minus bar; the distance is compared, not the raw catches;
- measure of the configuration = the WORST distance over the machines where the class exists; it counts only if it is at least one run;
- admitted: false alarms within twice the point and sham catch at most 0.2 in EVERY repetition and machine;
- Broken Correlation: the specialist must beat the univariate floor (z per series) by at least one run on the same machine; if nobody beats it the class has no specialist and the ranking splits into above and below the floor;
- within one run the one that costs less computing time wins, then the one with the smaller delay;
- nested selection: for every outer fold e the choice is redone with the same rule on the judgements of the inner loop only (inner folds j != e, threshold on the three remaining ones), then it is judged on fold e; the outer result and the stability of the choice across the folds are reported.

CHOICE 1 (configuration): the chosen unit is (configuration, persistence rule), fixed on all the machines; the name of the configuration comes from the list of the meter. The cells in pool must have a name of their own. The same (configuration, repetition, machine) from two datasets is an error.
CHOICE 2 (within one run): tie if the worst distance is LESS than one run from the best.
CHOICE 3 (delay): median of the delays of the caught runs of the class, over the repetitions together; worst (maximum) over the machines. Cost: `cost_s` of the list, missing = infinite.
CHOICE 4 (bar): maximum over the admitted nulls and their repetitions, not less than zero. Floor of the Broken Correlation: the best admitted configuration of the floor model (default zscore), measure with the minimum over the repetitions.
CHOICE 5 (attributed Slow Drift): a saturation run counts if A(10) and the attribution is right: for the shadow, and for the models that do not attribute, the answer of the saturation attributor (right_sat); otherwise att_proc_K5. Chance: chance_A10 times the probability of being attributed by chance (chance_att_proc_K5 / caso), 1 when the saturation attributor decides (prudent).
CHOICE 6 (completeness): a configuration that lacks a judgement of the view on a machine, or with an error, or with calibration_in_sample, or marked `leak`, is not admitted on that machine.
CHOICE 7 (missing attribution): with --measure attribuita a row without attribution columns counts zero attributed catches.
CHOICE 8 (outer result): for every fold e the choice of the inner loop is measured on fold e alone, with its bar on fold e; the sums over the five folds per machine are reported too.

Review rules, which prevail over the choices above:
D4 not admitted also a configuration with judged_in_training or calibration_sees_judged (besides calibration_in_sample and errors); for every view the configurations not admitted are reported with the reason.
D5 missing protocol (column absent or empty) = error, never a silent pass.
D6 for every inner loop and machine the hours of calibration clean data and the admitted false alarms (integers) are reported.
D8 the false alarms in the tail after the fault (for the saturations from release + 60 s, meter.launch_tail) are reported (false_alarms_tail_max); the admission stays on the false alarms of the clean data.
D7 a saturation without t_near_death counts as a missed catch of the Slow Drift (in the denominator), and the number is reported.
After the dress rehearsal:
V1 the selection works per set of covered machines, in two routes. Main route: the configurations that cover all the machines of the assignment (the per-machine datasets of the same configuration, or the pool of three); secondary route «only_robot»: the pool of the TIAGo and the TIAGo Pro (a single dataset whose composition is the set of the robot machines). A configuration that lacks a machine of its route is not admitted, and the reason is ALWAYS written, also when there are others. Nulls and floor are read from all the configurations of the view (per machine), the same for the two routes. Machines and composition of the pools come from --assignment; without it, from the rows, and the document says so. The keys at the top of the document belong to the main route; the only_robot route is under `only_robot` with the same keys.
V2 a missing null is an explained error: it says which nulls are expected (EXPECTED_NULLS, where they come from) and on which machine they are missing. A model with role null that is not among the expected nulls is an error, unless it is declared with --substitute-nulls (written in the document): in the dress rehearsal theil_sen_strong_pairs acted as null and zscore_largest_column as floor because the cells of zero, null, random and zscore were missing.
V3 with MLFLOW_LAUNCH=1 the written document is logged as a run of the experiment of the proposed selection; the experiment of the fixed selection belongs only to the logging of the selection fixed by perimeter.fix_selection (mlflow_tracking.log_selection).

Further review rules (they prevail over V1):
W1 main route: a configuration is admitted only if its rows come either all from the pool of the assignment that covers all the machines (all_three), or from per-machine datasets (not pool, each on a single machine, one per machine: simulation, tiago, tiago_pro); route only_robot: only the pool of the robot machines (two_robots). Every other combination (a pool stitched to a per-machine dataset, two pools, ...) is refused with the reason. Within a configuration, model and model_identity (written by the meter from the info of the npz) must be unique: otherwise error.
W2 --assignment is mandatory, and machines and pools come only from it; select() without machines and composition is an error.
W3 --meter-inputs is mandatory: every table must have its sha256 among the outputs of an input, every input the given assignment; inputs in test mode are accepted only with --trial, and the document carries trial.
W4 per-run rows missing for a class on a machine (with judgements present) = «mancante»: not admitted, never 0.
W5 in the launch the code fingerprint must be the frozen one, before any work.

Minor: cost = maximum over machines and repetitions; None does not agree with None in the stability; a floor not admitted on a machine is reported and its best value is used even if not admitted (stricter), never zero; exclusive and atomic writing, .sha256 recreated if missing; points with the names of mlflow_tracking.point_name.

Usage:
  python -m ros2_anomaly.orchestration.launch.selection --per-run a.csv [b.csv ...] --per-judgement a.csv [b.csv ...] \\
      --meter-inputs a.json [b.json ...] --assignment launch_fold_registry.json --out fixed_selection.json
"""
import argparse
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ros2_anomaly.orchestration.launch.meter import NULLS, read_table
from ros2_anomaly.evaluation import event_metrics
from ros2_anomaly.orchestration.launch import fold_assignment as FA  # exclusive writing and .sha256
from ros2_anomaly.orchestration.launch.perimeter import (calibration_source_key, configuration_key,
                                                         configuration_rule_key, dataset_key, launch_order_groups,
                                                         machine_key, rule_key)
from ros2_anomaly.tracking.mlflow_tracking import point_name  # the same point names as MLflow

# In the launch meter the model carries the name of the catalogue, not the execution one
NULLS = set(NULLS) | {"name_free_null", "name_free_random", "segment_null"}

CLASSES = ("Step", "Broken Correlation", "Slow Drift")
POINT_VALUE = 1 / 3
PROTOCOL = "P0"
BC_FLOOR = "zscore"
LEAD_TIME = 10
SCHEMA = "fixed_selection/1"
EPS = 1e-9
FLAGS = ("calibration_in_sample", "calibration_sees_judged", "judged_in_training")
MAIN_ROUTE, ROBOT_ROUTE = "main", "only_robot"
# V2: the nulls that the selection expects (meter.NULLS) and where they come from (model catalogue)
EXPECTED_NULLS = {
    "zero": "ZeroModel, constant score (ros2_anomaly/detectors/broken_correlation/models/zero.py; configs/models.yaml, "
            "id zero), ada_broken_correlation cells of the worker",
    "null": "name_free_null of the name-free lane (ros2_anomaly/detectors/name_free/run_name_free.py) and segment_null of the "
             "Slow Drift (ros2_anomaly/detectors/slow_drift/models.py; configs/models.yaml, id segment_null), cells of "
             "the worker",
    "random": "name_free_random, standard normal per row with the seed of the cell (run_name_free.py; configs/models.yaml, "
               "id name_free_random): it is the effective bar of E12 and E13",
}
FLOOR_SOURCE = {"zscore": "z per series, cells of run_step.py (ros2_anomaly/detectors/step/baselines/"
                               "zscore.py; configs/models.yaml, id zscore)"}


def explain_nulls(substitutes=()):
    s = "; ".join(f"{k}: {v}" for k, v in EXPECTED_NULLS.items())
    s = (f"expected nulls {sorted(NULLS)} ({s}). Their cells must be run on the datasets of the launch and put in the "
         "list of the meter with role null")
    if substitutes:
        s += f"; substitutes declared with --substitute-nulls: {sorted(substitutes)}"
    else:
        s += "; a substitute is admitted only if declared with --substitute-nulls, and it stays written in the document"
    return s


def check_nulls(pg, substitutes=()):
    """V2: every model with role null is an expected null or a declared substitute."""
    if "selection_role" not in pg:
        return
    mod = pg.loc[pg.selection_role.astype(str) == "null", "model"].astype(str)
    strangers = sorted(set(mod) - set(NULLS) - set(substitutes))
    if strangers:
        raise SystemExit(f"models with role null that are not nulls: {strangers}. " + explain_nulls(substitutes))


# ---------------------------------------------------------------- reading and views
def read(files):
    return pd.concat([read_table(f, low_memory=False) for f in files], ignore_index=True)


def prepare(per_run, per_judgement, point_value=POINT_VALUE, protocol=PROTOCOL):
    pr, pg = per_run.copy(), per_judgement.copy()
    for name, d in (("per_run", pr), ("per_judgement", pg)):
        if "protocol" not in d:
            raise SystemExit(f"{name}: the protocol column is missing (decision D5)")
        empty = d.protocol.isna() | d.protocol.astype(str).str.strip().isin(("", "nan", "None"))
        if empty.any():
            raise SystemExit(f"{name}: {int(empty.sum())} rows without protocol, for example "
                             f"{sorted(set(d.loc[empty, 'configuration'].astype(str)))[:3]} (decision D5)")
        if protocol is not None:
            d.drop(d.index[d.protocol.notna() & (d.protocol.astype(str) != protocol)], inplace=True)
        d.drop(d.index[~np.isclose(d.point_value.astype(float), point_value)], inplace=True)
        d["conf"] = d.configuration.astype(str) + "|" + d.rule.astype(str)
    keys = ["conf", "repetition", "machine", "schema", "outer_fold", "inner_fold"]
    doubles = pg.groupby(keys).size()
    if (doubles > 1).any():
        raise SystemExit(f"double judgements for {doubles[doubles > 1].index[:3].tolist()}: the same configuration "
                         "from two datasets (CHOICE 1)")
    return pr, pg


def selection_routes(pg, machines, composition):
    """W1: (routes, per_conf). `machines` and `composition` ({pool: [machines]}) come from the assignment. The
    refusals and the rules of the routes go into the document."""
    if not machines or composition is None:
        raise SystemExit("the routes of the selection want the machines and the pools of the assignment "
                         "(--assignment, W2)")
    if "dataset" not in pg:
        raise SystemExit("the judgements have no dataset column: the routes cannot be decided (W1)")
    every = sorted(map(str, machines), key=machine_key)
    robot = [m for m in every if not m.startswith("simulation")]
    comp = {str(d): sorted(map(str, v), key=machine_key) for d, v in composition.items()}
    pool_three = {d for d, v in comp.items() if v == every}
    pool_robot = {d for d, v in comp.items() if len(robot) > 1 and v == robot}
    # the machines of every NON pool dataset over all the rows: a per-machine dataset has only one
    machines_of_ds = {str(d): sorted(set(g.machine.astype(str)), key=machine_key)
                      for d, g in pg.groupby(pg.dataset.astype(str))}
    per_conf = {}
    for conf, g in launch_order_groups(pg.groupby("conf"), [configuration_rule_key]):
        covered = sorted(set(g.machine.astype(str)), key=machine_key)
        dss = sorted(set(g.dataset.astype(str)), key=dataset_key)
        refusal, route = None, MAIN_ROUTE
        outside = sorted(set(covered) - set(every), key=machine_key)
        if outside:
            refusal = f"machines outside the assignment {outside}"
        elif len(dss) == 1 and dss[0] in pool_robot:
            route = ROBOT_ROUTE
        elif len(dss) == 1 and dss[0] in pool_three:
            pass
        elif all(d not in comp for d in dss):
            single = {d: machines_of_ds[d] for d in dss}
            plural = [d for d, m in single.items() if len(m) != 1]
            doubled = [m for m in every if sum(single[d] == [m] for d in dss) > 1]
            if plural:
                refusal = f"non-pool dataset on more machines {plural}"
            elif doubled:
                refusal = f"more datasets for the same machine {doubled}"
        else:
            refusal = (f"combination of datasets not admitted {dss}: the main route wants the pool "
                       f"{sorted(pool_three, key=dataset_key)} or the per-machine datasets, the only_robot route the pool "
                       f"{sorted(pool_robot, key=dataset_key)}")
        expected = robot if route == ROBOT_ROUTE else every
        per_conf[conf] = dict(route=route, covered_machines=covered, dataset=dss, refusal=refusal,
                              missing=[m for m in expected if m not in covered])
    routes = {MAIN_ROUTE: dict(machines=every, rule=f"the pool {sorted(pool_three, key=dataset_key)} or the per-machine datasets "
                                                      "of the same configuration (same model and parameters)"),
              ROBOT_ROUTE: dict(machines=robot, rule=f"the pool {sorted(pool_robot, key=dataset_key)} alone")}
    for name, v in routes.items():
        v["configurations"] = sorted((c for c, x in per_conf.items() if x["route"] == name), key=configuration_rule_key)
    return routes, per_conf


def check_identity(pg):
    """W1: within a configuration (with its rule) a single model and a single model_identity."""
    for col in ("model", "model_identity"):
        if col not in pg:
            continue
        n = pg.groupby("conf")[col].nunique(dropna=False)
        if (n > 1).any():
            raise SystemExit(f"configurations with more than one value of {col} across machines or datasets: "
                             f"{sorted(n[n > 1].index, key=configuration_rule_key)[:4]} (same name, different models or parameters)")


def view(d, scheme, outer=None):
    m = d.schema == scheme
    if outer is not None:
        m &= d.outer_fold.astype(int) == int(outer)
    return d[m]


# ---------------------------------------------------------------- the per-run measure
def _b(s):
    return s.fillna(False).astype(str).str.lower().isin(("true", "1", "1.0"))


def run_value(pr, measure):
    """Column `v` (contribution to the measure beyond chance) and `counted` (the run enters the measure)."""
    pr = pr.copy()
    sd = pr.fault_class == "Slow Drift"
    tq = (pd.to_numeric(pr["t_near_death"], errors="coerce") if "t_near_death" in pr
          else pd.Series(np.nan, index=pr.index))
    # D7: a saturation without near death stays in the denominator, A(10) false (missed catch)
    sat = pr.type.isin(event_metrics.SATURATION)
    pr["counted"] = ~sd | sat
    pr["without_qm"] = sat & tq.isna()
    chance = pd.to_numeric(pr.chance, errors="coerce").fillna(0.0)
    a = _b(pr[f"A{LEAD_TIME}"]) if f"A{LEAD_TIME}" in pr else pd.Series(False, index=pr.index)
    ca = (pd.to_numeric(pr[f"chance_A{LEAD_TIME}"], errors="coerce").fillna(0.0) if f"chance_A{LEAD_TIME}" in pr
          else pd.Series(0.0, index=pr.index))
    if measure == "catch":
        v = np.where(sd, a.astype(float) - ca, _b(pr.catch).astype(float) - chance)
    else:
        att = _b(pr["att_proc_K5"]) if "att_proc_K5" in pr else pd.Series(False, index=pr.index)
        catt = (pd.to_numeric(pr["chance_att_proc_K5"], errors="coerce").fillna(0.0) if "chance_att_proc_K5" in pr
                else pd.Series(0.0, index=pr.index))
        sat_decides = ((pr.get("attribution", pd.Series("", index=pr.index)).astype(str) == "not_attributed")
                       | (pr.get("arm", pd.Series("", index=pr.index)).astype(str) == "shadow"))
        sat_right = _b(pr["sat_correct"]) if "sat_correct" in pr else pd.Series(False, index=pr.index)
        ok_sd = a & np.where(sat_decides, sat_right, att)
        p_att = np.where(sat_decides, 1.0, np.where(chance > 0, catt / chance.where(chance > 0, 1.0), 0.0))
        v = np.where(sd, ok_sd.astype(float) - ca * p_att, att.astype(float) - catt)
    pr["v"] = v
    return pr


# ---------------------------------------------------------------- table of a view
def table(pr, pg, point_value, measure):
    """Per (conf, machine, class): measure with the minimum over the repetitions, admission, delay, runs; plus the
    properties of the configuration. The reasons go into the document."""
    pr = run_value(pr, measure)
    expected = pg.groupby("machine").apply(lambda g: set(zip(g.schema, g.outer_fold, g.inner_fold)),
                                            include_groups=False).to_dict()
    rows = []
    for (conf, rep, m), g in launch_order_groups(pg.groupby(["conf", "repetition", "machine"]),
                                                 [configuration_rule_key, None, machine_key]):
        err = g.error.notna() & (g.error.astype(str) != "") if "error" in g else pd.Series(False, index=g.index)
        flags = [b for b in FLAGS if b in g and _b(g[b]).any()]
        hours = g.ore.fillna(0).sum()
        false_alarms = g.ep.fillna(0).sum() / hours if hours else np.nan
        stretches = g.stretches.fillna(0).sum()
        hours_tail = g.tail_hours.fillna(0).sum() if "tail_hours" in g else 0.0
        false_tail = g.ep_tail.fillna(0).sum() / hours_tail if hours_tail else np.nan     # D8, reported
        sham = g.shams.fillna(0).sum() / stretches if stretches else np.nan
        complete = set(zip(g.schema, g.outer_fold, g.inner_fold)) == expected[m]
        leak = bool(_b(g["leak"]).any()) if "leak" in g else False
        reasons = ([] if complete else ["giudizi mancanti"]) + flags + (
            ["leak: the anti-leak gate of the dataset and protocol gave LEAK (leak_gate)"] if leak else [])
        reasons += sorted(set(g.loc[err, "error"].astype(str)))
        if not false_alarms <= 2 * point_value + EPS:
            reasons.append(f"false alarms {false_alarms:.3g} beyond twice the point")
        if not sham <= 0.2 + EPS:
            reasons.append(f"sham catch {sham:.3g} above 0.2")
        rows.append(dict(conf=conf, repetition=rep, machine=m, admitted=not reasons, false_alarms=false_alarms,
                         tail_false_alarms=false_tail, sham_catch=sham, complete=complete, leak=leak,
                         reasons="; ".join(reasons)))
    adm = pd.DataFrame(rows)
    run_class = pr.groupby(["machine", "fault_class"]).apply(lambda g: g[g.counted].run.nunique(),
                                                         include_groups=False).to_dict()
    per = pr[pr.counted].groupby(["conf", "repetition", "machine", "fault_class"]).agg(
        value=("v", "sum"), catches=("catch", lambda s: int(_b(s).sum())), run=("run", "size")).reset_index()
    out = []
    for (conf, m), ga in launch_order_groups(adm.groupby(["conf", "machine"]), [configuration_rule_key, machine_key]):
        for cl in CLASSES:
            n_cl = run_class.get((m, cl), 0)
            if not n_cl:
                continue
            gv = per[(per.conf == conf) & (per.machine == m) & (per.fault_class == cl)]
            reps = set(ga.repetition)
            # W4: a repetition without per-run rows of this class is «mancante», never 0
            vals = {r: (float(gv[gv.repetition == r].value.sum()) if (gv.repetition == r).any() else -np.inf)
                    for r in reps}
            missing = sorted(r for r, v in vals.items() if not np.isfinite(v))
            mot = sorted({x for x in ga.reasons if x}) + ([f"per-run rows missing for {cl} (repetitions {missing})"]
                                                        if missing else [])
            delays = pr[(pr.conf == conf) & (pr.machine == m) & (pr.fault_class == cl) & pr.counted & _b(pr.catch)]
            out.append(dict(conf=conf, machine=m, fault_class=cl, class_run=n_cl, n_repetitions=len(reps),
                            value_min=min(vals.values()), value_max=max(vals.values()),
                            median_value=float(np.median(list(vals.values()))) if not missing else -np.inf,
                            admitted=bool(ga.admitted.all()) and not missing, false_alarms_max=float(ga.false_alarms.max()),
                            false_alarms_tail_max=float(ga.tail_false_alarms.max()), missing=bool(missing),
                            reasons="; ".join(mot),
                            saturations_without_qm=int(pr[(pr.conf == conf) & (pr.machine == m) & (pr.fault_class == cl)
                                                        & pr.without_qm].run.nunique()),
                            catch_sham_max=float(ga.sham_catch.max()),
                            median_delay_s=(float(np.median(pd.to_numeric(delays.delay_s)))
                                               if len(delays) else np.nan)))
    t = pd.DataFrame(out)
    attr = pg.drop_duplicates("conf").set_index("conf")
    if len(t) and "cost_s" in pg:
        cost = pd.to_numeric(pg.cost_s, errors="coerce").groupby(pg.conf).max()      # maximum over machines and repetitions
    if len(t):
        t["model"] = t.conf.map(attr.model) if "model" in attr else ""
        t["selection_role"] = (t.conf.map(attr.selection_role) if "selection_role" in attr
                                else np.where(t.model.isin(NULLS), "null", "candidate"))
        t.loc[t.model.isin(NULLS), "selection_role"] = "null"
        t["cost_s"] = t.conf.map(cost) if "cost_s" in pg else np.nan
    return t


def bars(t):
    """{(machine, class): bar} from the admitted nulls (CHOICE 4)."""
    nul = t[(t.selection_role == "null") & t.admitted]
    out = {}
    for (m, cl), g in t.groupby(["machine", "fault_class"]):
        gn = nul[(nul.machine == m) & (nul.fault_class == cl)]
        out[(m, cl)] = max(0.0, float(gn.value_max.max())) if len(gn) else 0.0
    return out


def _missing_floor(bc_floor, where):
    source = FLOOR_SOURCE.get(bc_floor, "floor declared with --floor-bc")
    return (f"Broken Correlation: the univariate floor {bc_floor} is missing {where}. Expected {BC_FLOOR} "
            f"({FLOOR_SOURCE[BC_FLOOR]}); in use {bc_floor} ({source}). Its cells go in the list of the meter, "
            "or another floor is declared with --floor-bc (it stays written in the document)")


def choose(t, fault_class, bc_floor=BC_FLOOR, how_many=10, route=None, per_conf=None, substitutes=()):
    """The rule for one class on the table of a view. Dict with choice, outcome, ranking.
    `route` ({"name", "machines"}) and `per_conf` (selection_routes) restrict the candidates to the route and fix
    the required machines (V1); without them, the machines are those where the class has rows. The
    outcomes and the reasons go into the document."""
    tc = t[t.fault_class == fault_class]
    route_name = (route or {}).get("name")
    if tc.empty:
        return dict(fault_class=fault_class, route=route_name, choice=None, outcome="class missing in the view", ranking=[])
    bar = bars(t)
    with_class = set(tc.machine)
    if route is not None:
        machines = [m for m in route["machines"] if m in with_class]
        no_data = [m for m in route["machines"] if m not in set(t.machine)]
    else:
        machines, no_data = sorted(with_class, key=machine_key), []
    for m in machines:
        if not ((tc.machine == m) & (tc.selection_role == "null")).any():
            raise SystemExit(f"{fault_class}: no null model on {m} in the view, the bar cannot be computed. "
                             + explain_nulls(substitutes))
    floor = None
    if fault_class == "Broken Correlation":
        tp = tc[tc.model == bc_floor]
        if tp.empty:
            raise SystemExit(_missing_floor(bc_floor, "in the view"))
        floor, floor_not_admitted = {}, []
        for m in machines:
            gm = tp[tp.machine == m]
            if gm.empty:
                raise SystemExit(_missing_floor(bc_floor, f"on {m}"))
            am = gm[gm.admitted]
            if am.empty:                  # not admitted: it is declared and its best value is used (stricter)
                floor_not_admitted.append(m)
                am = gm
            floor[m] = float(am.value_min.max())
    cand = []
    tcc = tc[tc.selection_role == "candidate"]
    if route is not None:
        tcc = tcc[tcc.conf.isin([c for c, x in (per_conf or {}).items() if x["route"] == route_name])]
    for conf, g in launch_order_groups(tcc.groupby("conf"), [configuration_rule_key]):
        g = g.set_index("machine")
        # V1: the reason of the missing machine is always written, next to the others
        missing = []
        if route is not None:
            pc = (per_conf or {}).get(conf, {})
            if pc.get("refusal"):
                missing.append(f"via {route_name}: {pc['refusal']}")
            missing += [f"route {route_name}: the configuration does not cover {m} (it covers {', '.join(pc.get('covered_machines', []))})"
                        for m in pc.get("missing", [])]
            missing += [f"route {route_name}: {m} without judgements in the view" for m in no_data]
        already_said = set((per_conf or {}).get(conf, {}).get("missing", []))
        missing += [f"missing on {m} for {fault_class}" for m in machines if m not in g.index and m not in already_said]
        present = not missing
        dist = {m: (float(g.loc[m, "value_min"]) - bar[(m, fault_class)]) if m in g.index else -np.inf
                for m in machines}
        worst = min(dist.values()) if dist else -np.inf
        admitted = present and bool(g.admitted.all())
        reasons = "; ".join([x for x in g.reasons if x] + missing)
        above_floor = (None if floor is None else
                       present and all(float(g.loc[m, "value_min"]) >= floor[m] + 1 - EPS for m in machines))
        delay = float(g.median_delay_s.max()) if g.median_delay_s.notna().any() else np.inf
        cost = float(g.cost_s.max()) if np.isfinite(g.cost_s.max()) else np.inf
        cand.append(dict(conf=conf, model=str(g.model.iloc[0]), worst_distance=worst,
                         distances={m: round(v, 6) for m, v in dist.items()},
                         values_min={m: float(g.loc[m, "value_min"]) for m in g.index},
                         admitted=admitted, exceeds_bar=bool(admitted and worst >= 1 - EPS),
                         exceeds_floor=above_floor, cost_s=cost, worst_delay_s=delay, reasons=reasons))
    valid = [c for c in cand if c["exceeds_bar"] and c["exceeds_floor"] is not False]
    ranked = sorted(cand, key=lambda c: (-c["admitted"], -c["worst_distance"], configuration_rule_key(c["conf"])))
    base = dict(fault_class=fault_class, route=route_name, machines=machines,
                bars={m: bar[(m, fault_class)] for m in machines},
                floor=floor, floor_not_admitted_on=(floor_not_admitted if floor is not None else None),
                ranking=ranked[:how_many], n_candidates=len(cand), n_valid=len(valid),
                not_admitted={c["conf"]: c["reasons"] for c in cand if not c["admitted"]},
                saturations_without_near_death=int(tc.saturations_without_qm.max()) if len(tc) else 0)
    if not valid:
        if not cand:
            outcome = "no candidate configuration in the route"
        elif not any(c["admitted"] for c in cand):
            outcome = "no admitted configuration (reasons in not_admitted)"
        elif floor is not None and any(c["exceeds_bar"] for c in cand):
            outcome = "none beats the univariate floor"
        else:
            outcome = "none beats the bar of the nulls"
        return dict(base, choice=None, outcome=outcome)
    d_best = max(c["worst_distance"] for c in valid)
    ties = [c for c in valid if d_best - c["worst_distance"] < 1 - EPS]
    ties.sort(key=lambda c: (c["cost_s"], c["worst_delay_s"], -c["worst_distance"], configuration_rule_key(c["conf"])))
    return dict(base, choice=ties[0]["conf"], model=ties[0]["model"], outcome="choice",
                worst_distance=ties[0]["worst_distance"], tied_within_one_run=[c["conf"] for c in ties])


def calibration(pg):
    """D6: per machine and inner fold, hours of calibration clean data and admitted false alarms (minimum and
    maximum over the configurations)."""
    out = {}
    if "calibration_hours" not in pg:
        return out
    for (m, j), g in launch_order_groups(pg.groupby(["machine", "inner_fold"]), [machine_key, None]):
        fa = (pd.to_numeric(g.calibration_admitted_false_alarms, errors="coerce") if "calibration_admitted_false_alarms" in g
              else pd.Series(np.nan, index=g.index))
        hours = pd.to_numeric(g.calibration_hours, errors="coerce")
        out.setdefault(str(m), {})[str(int(j))] = dict(ore_min=float(hours.min()), ore_max=float(hours.max()),
                                                       admitted_false_alarms_min=fa.min(), admitted_false_alarms_max=fa.max())
    return out


# ---------------------------------------------------------------- the complete selection
def _stability(nested, whole, k):
    stability = {}
    for cl in CLASSES:
        choices = [a["fault_classes"][cl]["choice"] for a in nested]
        cnt = Counter(choices)
        most, n = cnt.most_common(1)[0]
        if most is None:                     # no choice is not a stable choice
            others = [(c, v) for c, v in cnt.most_common() if c is not None]
            most, n = others[0] if others else (None, 0)
        sums = {}
        for a in nested:
            for m, x in a["fault_classes"][cl]["on_outer_fold"].items():
                s = sums.setdefault(m, dict(value=0.0, bar=0.0, class_run=0))
                s["value"] += x["value_min"]
                s["bar"] += x["bar"]
                s["class_run"] += x["class_run"]
        models = [a["fault_classes"][cl]["model"] for a in nested]
        mc = [(c, v) for c, v in Counter(models).most_common() if c is not None]
        model_most, model_n = mc[0] if mc else (None, 0)
        stability[cl] = dict(choices_per_fold=choices, most_frequent=most, count=n, out_of=k,
                             equal_to_whole_data=sum(x is not None and x == whole[cl]["choice"] for x in choices),
                             models_per_fold=models, most_frequent_model=model_most, most_frequent_model_count=model_n,
                             model_equal_to_whole_data=sum(x is not None and x == whole[cl].get("model")
                                                               for x in models),
                             outer_result_per_machine=sums)
    return stability


def select(per_run, per_judgement, point_value=POINT_VALUE, protocol=PROTOCOL, measure="attributed",
           bc_floor=BC_FLOOR, machines=None, composition=None, substitute_nulls=()):
    """The selection in the two routes (V1). At the top the main route (whole_data, annidata, stabilita, as
    before); under `only_robot` the secondary route, if it has robot machines and configurations."""
    pr, pg = prepare(per_run, per_judgement, point_value, protocol)
    if pg.empty:
        raise SystemExit("no judgement at the requested point and protocol")
    check_nulls(pg, substitute_nulls)
    check_identity(pg)
    k = int(pg.outer_fold.max()) + 1
    routes, per_conf = selection_routes(pg, machines, composition)
    active = [n for n in (MAIN_ROUTE, ROBOT_ROUTE) if routes[n]["machines"] and routes[n]["configurations"]]
    if MAIN_ROUTE not in active:
        active.insert(0, MAIN_ROUTE)
    route_of = {n: dict(routes[n], name=n) for n in active}

    def choose_in(t, cl, n):
        return choose(t, cl, bc_floor, route=route_of[n], per_conf=per_conf, substitutes=substitute_nulls)

    t_whole = table(view(pr, "outer"), view(pg, "outer"), point_value, measure)
    whole = {n: {cl: choose_in(t_whole, cl, n) for cl in CLASSES} for n in active}
    nested = {n: [] for n in active}
    for e in range(k):
        pgi, pri = view(pg, "inner", e), view(pr, "inner", e)
        if pgi.empty:
            raise SystemExit(f"outer fold {e}: no judgement of the inner loop")
        ti = table(pri, pgi, point_value, measure)
        te = table(view(pr, "outer", e), view(pg, "outer", e), point_value, measure)
        bar_e = bars(te)
        cal = calibration(pgi)
        for n in active:
            per_cl = {}
            for cl in CLASSES:
                s = choose_in(ti, cl, n)
                outside = {}
                if s["choice"] is not None:
                    g = te[(te.conf == s["choice"]) & (te.fault_class == cl)]
                    for _, r in g.iterrows():
                        outside[r.machine] = dict(value_min=r.value_min, bar=bar_e[(r.machine, cl)],
                                                   distance=r.value_min - bar_e[(r.machine, cl)],
                                                   class_run=int(r.class_run), admitted=bool(r.admitted))
                per_cl[cl] = dict(choice=s["choice"], model=s.get("model"), outcome=s["outcome"],
                                  internal_distance=s.get("worst_distance"),
                                  not_admitted=s.get("not_admitted", {}), on_outer_fold=outside)
            nested[n].append(dict(outer_fold=e, fault_classes=per_cl, internal_calibration=cal))
    per_route = {n: dict(whole_data=whole[n], nested=nested[n], stability=_stability(nested[n], whole[n], k))
                 for n in active}
    descr = {n: dict(machines=v["machines"], rule=v["rule"], configurations=v["configurations"],
                     active=n in active) for n, v in routes.items()}
    out = dict(point_value=point_value, point=point_name(point_value), protocol=protocol, measure=measure,
               floor_bc=bc_floor, substitute_nulls=sorted(substitute_nulls, key=configuration_key), k=k,
               vie=descr, vie_da="assignment",
               configurations_per_via={c: x for c, x in sorted(per_conf.items(),
                                                               key=lambda kv: configuration_rule_key(kv[0]))},
               **per_route[MAIN_ROUTE])
    if ROBOT_ROUTE in per_route:
        out[ROBOT_ROUTE] = per_route[ROBOT_ROUTE]
    return out


# ---------------------------------------------------------------- transfer lane
TRANSFER_MEASURE = "catch"     # the transfer cells carry no node matrices into the meter: catch over chance


def trace_transfer(per_run_machine, per_run_transfer, point_value=POINT_VALUE, protocol=PROTOCOL,
                   measure=TRANSFER_MEASURE):
    """The transfer lane, SEPARATE: it does not enter select() and does not compete with the in-machine
    specialists. Per (model, source, target, arm, calibration_from, rule, class): the per-run measure (run_value)
    averaged per repetition, the minimum over the repetitions for the arm and for the specialist A2 (same model in
    machine, outer scheme, same rule, on the target), the drop A2 minus arm, and the PAIRED difference per boot
    (mean over the repetitions of each, then median of the differences and count better/worse/tie, no p-value).
    Then the reversals: pairs of models whose order on the target is inverted between specialists and arm. The
    error and the description of the lane go into the transfer file."""
    def keep_rows(d):
        d = d[np.isclose(pd.to_numeric(d.point_value, errors="coerce"), point_value)]
        if protocol is not None and "protocol" in d:
            d = d[d.protocol.astype(str) == protocol]
        d = run_value(d, measure)
        return d[d.counted]
    t = keep_rows(per_run_transfer.copy())
    s = keep_rows(per_run_machine[per_run_machine.schema == "outer"].copy())
    rows = []
    for (mod, src, tgt, arm, cal_from, rule, cl), g in launch_order_groups(
            t.groupby(["model", "source", "target", "arm", "calibration_from", "rule", "fault_class"]),
            [configuration_key, machine_key, machine_key, None, calibration_source_key, rule_key, None]):
        conf_spec, mac = str(g.specialist.iloc[0]), str(g.machine.iloc[0])
        # the SAME configuration as the arm (model#fingerprint for the networks of the
        # orchestrator, the model name for the bench), not every oat configuration of the model, nor the pool
        sp = s[(s.configuration.astype(str) == conf_spec) & (s.rule == rule)
               & (s.machine == mac)
               & (s.fault_class == cl)]
        # Arm and specialist are compared on their common repetitions ONLY; the repetitions of one that the
        # other lacks are written in the row (error if there is no common one)
        reps = sorted(set(g.repetition) & set(sp.repetition)) if not sp.empty else []
        arm_only = sorted(set(g.repetition) - set(reps))
        spec_only = sorted(set(sp.repetition) - set(reps)) if not sp.empty else []
        v_arm = min(g[g.repetition == r].v.mean() for r in reps) if reps else np.nan
        v_spec = min(sp[sp.repetition == r].v.mean() for r in reps) if reps else np.nan
        a_arm = g[g.repetition.isin(reps)].groupby("boot").v.mean() if reps else pd.Series(dtype=float)
        a_spec = sp[sp.repetition.isin(reps)].groupby("boot").v.mean() if reps else pd.Series(dtype=float)
        common = sorted(set(a_arm.index) & set(a_spec.index))
        dd = np.array([a_spec[x] - a_arm[x] for x in common])
        rows.append(dict(model=mod, source=src, target=tgt, arm=arm, calibration_from=cal_from, rule=rule,
                         fault_class=cl, machine=mac, specialist=conf_spec, repetitions=" ".join(map(str, reps)),
                         arm_only_repetitions=" ".join(map(str, arm_only)),
                         specialist_only_repetitions=" ".join(map(str, spec_only)),
                         value_min=float(v_arm), value_min_specialist=float(v_spec),
                         drop=float(v_spec - v_arm) if np.isfinite(v_spec) and np.isfinite(v_arm) else np.nan,
                         paired_boots=len(common),
                         gap_median=float(np.median(dd)) if len(dd) else np.nan,
                         better_arm=int((dd < -EPS).sum()), worse_arm=int((dd > EPS).sum()),
                         tied=int((np.abs(dd) <= EPS).sum()),
                         error=None if reps else "specialist missing or without common repetitions"))
    tab = pd.DataFrame(rows)
    reversals = []
    if not tab.empty:
        for key, g in launch_order_groups(
                tab.groupby(["source", "target", "arm", "calibration_from", "rule", "fault_class"]),
                [machine_key, machine_key, None, calibration_source_key, rule_key, None]):
            g = g[g.value_min_specialist.notna() & g.value_min.notna()]
            vals = list(g[["model", "value_min", "value_min_specialist"]].itertuples(index=False))
            for i in range(len(vals)):
                for j in range(i + 1, len(vals)):
                    a, b = vals[i], vals[j]
                    d_spec, d_arm = a.value_min_specialist - b.value_min_specialist, a.value_min - b.value_min
                    if abs(d_spec) > EPS and abs(d_arm) > EPS and np.sign(d_spec) != np.sign(d_arm):
                        reversals.append(dict(zip(("source", "target", "arm", "calibration_from", "rule",
                                                   "fault_class"), key), first_in_machine=a.model if d_spec > 0
                                              else b.model, first_in_arm=a.model if d_arm > 0
                                              else b.model))
    return dict(schema="transfer/1", lane="separate: it does not compete with the specialists per machine",
                point_value=point_value, protocol=protocol, measure=measure, rows=tab.to_dict("records"),
                flips=reversals, n_flips=len(reversals))


# ---------------------------------------------------------------- fingerprint and writing
def _clean(x):
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else float(x)
    return x


def fingerprint(doc):
    d = {k: v for k, v in doc.items() if k not in ("created", "content_sha256")}
    return hashlib.sha256(json.dumps(d, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def document(result, inputs):
    # the keys of `code` keep the file names of the frozen launch; the fingerprints are those of the English
    # modules (this file and meter.py next to it)
    doc = _clean(dict(schema=SCHEMA, rule="launch document, How one chooses; choices 1-8 at the head of the code",
                      inputs=inputs,
                      code={"select_launch.py": sha256(__file__),
                              "launch_meter.py": sha256(Path(__file__).resolve().with_name("meter.py"))},
                      **result))
    doc["created"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    doc["content_sha256"] = fingerprint(doc)
    return doc


def write(doc, out):
    return FA.write_document(doc, out, "the fixed selection")


def check_inputs(per_run, per_judgement, inputs, assignment, test_mode):
    """W3: every table is among the outputs of an input of the meter, every input carries this assignment;
    inputs in test mode only with --trial. Returns {input file: document}."""
    docs = {f: json.loads(Path(f).read_text()) for f in inputs}
    outputs = {}
    for f, d in docs.items():
        sc = (d.get("assignment") or {}).get("content_sha256")
        if sc != assignment.get("content_sha256"):
            raise SystemExit(f"{f}: meter run with the assignment {sc}, the selection uses "
                             f"{assignment.get('content_sha256')}")
        if "outputs" not in d:
            raise SystemExit(f"{f}: meter inputs without outputs (a meter of an older version): redo the meter")
        in_test = bool(d.get("test_mode") or (d.get("anchors") or {}).get("test_mode"))
        if in_test and not test_mode:
            raise SystemExit(f"{f}: meter run in test mode (PERIMETER_TEST_MODE=1); the selection accepts it only with "
                             "--test-mode")
        for sha in d["outputs"].values():
            outputs[sha] = f
    for t in list(per_run) + list(per_judgement):
        if sha256(t) not in outputs:
            raise SystemExit(f"{t}: sha256 {sha256(t)} among the outputs of no given meter input (W3)")
    return docs


def main(argv=None):
    ap = argparse.ArgumentParser(description="The selection of the final launch, from the tables of the meter.")
    ap.add_argument("--per-run", nargs="+", required=True, help="launch_meter_per_run.csv of the meter passes")
    ap.add_argument("--per-judgement", dest="per_judgement", nargs="+", required=True,
                    help="launch_meter_per_judgement.csv of the meter passes")
    ap.add_argument("--meter-inputs", dest="meter_inputs", nargs="+", required=True,
                    help="input_launch_meter.json (W3)")
    ap.add_argument("--assignment", dest="assignment", required=True,
                    help="launch_fold_registry.json: machines and composition of the pools for the routes (W2)")
    ap.add_argument("--out", required=True, help="the selection document (fixed_selection.json)")
    ap.add_argument("--measure", dest="measure", default="attributed", choices=("attributed", "catch"),
                    help="attributed catch (default) or plain catch")
    ap.add_argument("--floor-bc", dest="bc_floor", default=BC_FLOOR,
                    help="the univariate floor model of the Broken Correlation")
    ap.add_argument("--substitute-nulls", dest="substitute_nulls", nargs="*", default=[],
                    help="models admitted as nulls besides zero, null, random (V2; written in the document)")
    ap.add_argument("--test-mode", dest="test_mode", action="store_true",
                    help="accept the meter outputs produced in test mode (W3)")
    ap.add_argument("--transfer-per-run", dest="transfer_per_run", nargs="*", default=[],
                    help="transfer_per_run.csv of the separate transfer lane")
    ap.add_argument("--only-transfer", dest="transfer_only", action="store_true",
                    help="only the comparison of the transfer lane with the specialists, no selection "
                         "(the downstream step trace_transfer, independent of the selection)")
    ap.add_argument("--protocol", dest="protocol", default=PROTOCOL, choices=("P0", "P1"),
                    help="P0 chooses the specialist; P1 is the table alongside, reported and never "
                         "used to choose (no --transfer-per-run)")
    a = ap.parse_args(argv)
    if a.protocol != PROTOCOL and (a.transfer_per_run or a.transfer_only):
        raise SystemExit("--protocol P1: the transfer lane stays on P0")
    if a.transfer_only and not a.transfer_per_run:
        raise SystemExit("--only-transfer wants --transfer-per-run")
    from ros2_anomaly.tracking import mlflow_tracking as MT     # noqa: PLC0415
    MT.require_fingerprint()                                    # W5
    assignment = json.loads(Path(a.assignment).read_text())
    FA.verify(assignment)
    docs = check_inputs(a.per_run, a.per_judgement, a.meter_inputs, assignment, a.test_mode)
    pr, pg = read(a.per_run), read(a.per_judgement)
    if "model_identity" not in pg:
        raise SystemExit("per_judgement without model_identity: a meter of an older version, redo the meter (W1)")
    if a.transfer_only:              # The selection does not wait for the lane, and does not write it here
        tr = trace_transfer(pr, read(a.transfer_per_run))
        tr["inputs"] = {f: sha256(f) for f in a.transfer_per_run + a.per_run}
        ft = Path(a.out).with_name(Path(a.out).stem + "_transfer.json")
        ft.write_text(json.dumps(_clean(tr), indent=1, default=str))
        print(f"transfer lane: {len(tr['rows'])} rows, {tr['n_flips']} reversals, in {ft}")
        return 0
    res = select(pr, pg, measure=a.measure, bc_floor=a.bc_floor, protocol=a.protocol,
                 machines=sorted(assignment["machines"], key=machine_key), composition=assignment.get("pool_composition") or {},
                 substitute_nulls=tuple(a.substitute_nulls))
    res["test_mode"] = bool(a.test_mode)
    if a.protocol != PROTOCOL:            # written before the numbers
        res["uso"] = ("alongside: the table on P1 is reported next to the one on P0 and never chooses the specialist "
                      "(amendment point 43(2)); selection_fixed reads only the selection on P0")
    inputs = {"per_run": {f: sha256(f) for f in a.per_run},
              "per_judgement": {f: sha256(f) for f in a.per_judgement},
              "meter_inputs": docs,
              "assignment": {"file": a.assignment, "sha256": sha256(a.assignment),
                               "content_sha256": assignment.get("content_sha256")}}
    doc = document(res, inputs)
    write(doc, a.out)
    if a.transfer_per_run:          # Separate lane, a file of its own, outside the fingerprint
        tr = trace_transfer(pr, read(a.transfer_per_run))
        tr["inputs"] = {f: sha256(f) for f in a.transfer_per_run}
        ft = Path(a.out).with_name(Path(a.out).stem + "_transfer.json")
        ft.write_text(json.dumps(_clean(tr), indent=1, default=str))
        print(f"transfer lane: {len(tr['rows'])} rows, {tr['n_flips']} reversals, in {ft}")
    for route in (MAIN_ROUTE, ROBOT_ROUTE):
        d = doc if route == MAIN_ROUTE else doc.get(ROBOT_ROUTE)
        if d is None:
            print(f"route {route}: not active ({doc['vie'][route]['machines']}, "
                  f"{len(doc['vie'][route]['configurations'])} configurations)")
            continue
        for cl in CLASSES:
            s = d["whole_data"][cl]
            print(f"route {route}, {cl}: {s['outcome']}, {s.get('choice')}; stability {d['stability'][cl]['count']}/"
                  f"{d['stability'][cl]['out_of']}")
    print(("TEST MODE (--test-mode) " if a.test_mode else "") + "content_sha256", doc["content_sha256"])
    if MT.enabled():                                            # V3
        # Experiment of the proposed selection; the experiment of the fixed selection belongs only to
        # fix_selection
        MT._run_of_file(what="proposed_selection" if a.protocol == PROTOCOL else f"selection_{a.protocol}_alongside",
                        file=a.out, artifact_name="selection",
                        extra_tags={"stage": "launch_selection", "protocol": a.protocol})
    return 0


if __name__ == "__main__":
    sys.exit(main())
