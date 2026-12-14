"""The Slow Drift stage: the betting next to the fixed thresholds on every model of the class, the shortlist and the lead.

Every model of the full table of the class whose unit thresholds the window score (all but the units with rule G) is
judged in its unit three ways on the bench data of the development boots: with the fixed thresholds of the launch and
the rule of the unit, with the betting at the theoretical threshold, and with the betting at calibrated thresholds
(alarms/betting.py; four seeds counted as repetitions). The admission rule gives a unit the betting only when it loses
no saturation that the fixed thresholds catch with the right node at one false alarm per hour (in every seed of the
same repetition) and, for the theoretical threshold, when its realised false alarms stay within the nominal rate at the
four points on every judged machine; inside the folds both conditions are counted on the four training folds. The
shortlist of the class keeps the rule of the launch; the adopted procedures (configs/alarms/drift_betting.yaml) give
the areas of the shortlist, its nested numbers and the full table of the class, next to the lead of the warnings before
the near death of the saturations (evaluation/saturation_lead.py).

The judgements of a model are written to judgements/<procedure>/<model>/ and every later step reads them back from
there, as tables; the stage never looks at a sealed boot. The same code judges the adopted entry on a test road
(judge_test_road), the sealed boots and the division test, with the betting calibrated on all development.

Where the order of rows, float sums or ties depend on names, the caller passes the rank of the names (machines follow
area.MACHINES): run_rank for the runs, model_rank for the models, configuration_rank for the configurations; the stage
takes the order of the launch for runs and configurations from ros2_anomaly.data.name_order.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd

from ros2_anomaly.alarms.bench import FOLDS, BenchData, Entry, Method, apply
from ros2_anomaly.alarms.betting import (DEFAULT_PHASES, JUDGEMENT_SEEDS, Betting, apply_calibration, calibrate_machine,
                                         load_calibration, save_calibration)
from ros2_anomaly.evaluation.area import MACHINES, harmonic_mean, log_area
from ros2_anomaly.evaluation.episodes import (from_file_columns, judge_recording, per_machine, recording_rows, summary,
                                              to_file_columns)
from ros2_anomaly.evaluation.nested import UnitPool, nested_shortlist_area
from ros2_anomaly.evaluation.operating_points import NOMINAL_RATES, POINT_LABELS, WINDOW_SECONDS, calibrate
from ros2_anomaly.evaluation.persistence import OnlineRule
from ros2_anomaly.evaluation.saturation_lead import (equal_false_alarm_reading, extended_row, lead_by_procedure, lead_rows,
                                                     rate_at_thresholds)
from ros2_anomaly.evaluation.shortlist import WITHOUT_NAMES_PREFIXES

FAULT_CLASS = "slow_drift"
FIXED = "fixed_thresholds"
BETTING = "betting"
BETTING_CALIBRATED = "betting_calibrated"
PROCEDURES = (FIXED, BETTING, BETTING_CALIBRATED)
THRESHOLD_KIND = {BETTING: "theoretical", BETTING_CALIBRATED: "calibrated"}
RATE_CONDITION = {BETTING: True, BETTING_CALIBRATED: False}
LAUNCH = "launch"
NOT_JUDGED_RULE = "G"
NOT_JUDGED = "not judged again, rule G (threshold on a capital per node, not on the window score)"
JUDGED = "judged again"
RATE_TOLERANCE = 1e-12
POINT = "p1"
ROAD_HEAD = ("repetition", "fold", "machine", "run", "long_clean", "event", "run_type", "rows", "clean_rows", "start_s", "end_s",
             "t_near_death", "trigger")
PHASES = {"time_to_exhaustion": 18, "gradient_boosted_trees": 1, "robust_zscore_machine_margin": 1, "theil_sen_slope_cpu": 30,
          "voting_ensemble": 1, "name_free_masked_autoencoder_shared": 5}


def read_table(path) -> pd.DataFrame:
    """An intermediate table of the stage, read back with the default parser of pandas, as every step reads it."""
    return pd.read_csv(path)


def read_judgement_table(path) -> pd.DataFrame:
    """A per-recording file of a judgement, with the names of the evaluation core for the false episodes."""
    return from_file_columns(read_table(path))


def _by_name(rank: Callable | None):
    return rank or (lambda x: x)


def positions(values: Sequence, rank: Callable | None = None) -> np.ndarray:
    """The position of every value in the order of the names given by rank (by name without it); equal values have
    equal positions. Any comparable key works: a name, a number, a tuple."""
    key = _by_name(rank)
    order = {v: i for i, v in enumerate(sorted(set(values), key=key))}
    return np.array([order[v] for v in values], dtype=np.int64)


# ====================================================================== the fixed thresholds, with their calibration rate
class _RuleState:
    def __init__(self, rule):
        self.rule = rule

    def window(self, s, nodes=None):
        return self.rule.window(s)


class FixedThresholdsWithRate(Method):
    """The fixed thresholds of the launch (the rule of the unit, or `rule`), with the false episodes per hour of the
    calibration at each chosen threshold, the lambda of the chance of the lead."""
    name = "fixed_thresholds"

    def fit(self, training, context) -> None:
        self.rule = self.parameters.get("rule") or context.rule
        self.alarm_kind = "trigger" if self.rule == "CU" else "level"
        self.thresholds, self.diagnosis = {}, {}
        for m in context.machines:
            clean = [p.scores for p in training if p.machine == m and len(p.scores)]
            if not clean:
                self.thresholds[m] = (np.full(len(NOMINAL_RATES), np.nan), 0.0)
                continue
            th, k = calibrate(clean, self.rule, context.nominal_rates)
            rates = rate_at_thresholds(clean, self.rule, th, k)
            self.thresholds[m] = (th, k)
            self.diagnosis[m] = dict(machine=m, thresholds=[float(x) for x in th], calibration_rate=rates, k=float(k),
                                     calibration_hours=sum(len(x) for x in clean) * WINDOW_SECONDS / 3600.0)

    def new_recording(self, info) -> _RuleState:
        th, k = self.thresholds.get(info["machine"], (np.full(len(NOMINAL_RATES), np.nan), 0.0))
        return _RuleState(OnlineRule(self.rule, th, k))


def make_method(procedure: str, phases: int = DEFAULT_PHASES, seed: int | None = None, rule: str | None = None) -> Method:
    if procedure == FIXED:
        return FixedThresholdsWithRate(**({} if rule is None else dict(rule=rule)))
    return Betting(threshold_kind=THRESHOLD_KIND[procedure], phases=phases, seed=0 if seed is None else seed)


def procedure_parameters(procedure: str, phases: int) -> dict:
    return {} if procedure == FIXED else dict(threshold_kind=THRESHOLD_KIND[procedure], phases=int(phases))


def procedure_seeds(procedure: str) -> tuple:
    return (None,) if procedure == FIXED else JUDGEMENT_SEEDS


# ====================================================================== the models of the class
def models_of_the_class(launch_table: pd.DataFrame, phases: dict | None = None, model_rank: Callable | None = None
                        ) -> pd.DataFrame:
    """The models of the full table of the class judged again: every unit that thresholds the window score, with its
    configuration, rule and phases L, by decreasing harmonic area of the launch (ties by model)."""
    ph = PHASES if phases is None else phases
    T = launch_table.copy()
    T["configuration"] = T.chosen_unit.str.split("|").str[0]
    T["rule"] = T.chosen_unit.str.split("|").str[1]
    T = T[T.rule != NOT_JUDGED_RULE].copy()
    T["phases"] = [ph.get(m, DEFAULT_PHASES) for m in T.model_id]
    T["_rank"] = positions(T.model_id.tolist(), model_rank)
    return T.sort_values(["area_harmonic", "_rank"], ascending=[False, True]).drop(columns="_rank")


def entry_of(model: str, configuration: str, rule: str) -> Entry:
    return Entry(name=str(model), fault_class=FAULT_CLASS, configuration=str(configuration), rule=str(rule), reference="P0")


# ====================================================================== judging a model
@dataclass
class ModelJudgement:
    per_recording: pd.DataFrame
    per_machine: pd.DataFrame
    summary: dict
    extended: pd.DataFrame
    diagnosis: pd.DataFrame
    done: dict


def fitted_methods(data: BenchData, procedure: str, phases: int = DEFAULT_PHASES, method_factory: Callable = None,
                   training_data: BenchData | None = None):
    """For every seed, repetition and fold of a bench, the method of the procedure (method_factory(procedure, phases,
    seed), make_method by default) fitted on the clean windows of the training recordings of the fold: yields (repetition
    as written, fold, method, judged recordings). The seeds count as repetitions (100 x repetition + seed).
    training_data, when given, gives the training recordings of every fold (the same folds)."""
    make = method_factory or make_method
    ctx = data.context()
    for seed in procedure_seeds(procedure):
        for rep in data.repetitions:
            rr = rep if seed is None else 100 * rep + seed
            for k in range(FOLDS):
                training, judged = data.view(rep, k)
                if training_data is not None:
                    training = training_data.view(rep, k)[0]
                m = make(procedure, phases, seed)
                m.fit([r.clean_view(m.uses_nodes, m.uses_reference) for r in training], ctx)
                yield rr, k, m, judged


def judge_model(entry: Entry, data_folder: Path, procedure: str, phases: int = DEFAULT_PHASES,
                run_rank: Callable | None = None, data: BenchData | None = None,
                method_factory: Callable | None = None) -> ModelJudgement:
    """One model in its unit with one procedure: for every seed, repetition and fold the method learns on the clean
    windows of the training recordings of the fold and judges the recordings of the fold one window at a time; the
    seeds count as repetitions (100 x repetition + seed)."""
    data = data or BenchData(entry, data_folder, with_reference=False)
    rows, extended, diagnosis, name = [], [], [], None
    seeds = procedure_seeds(procedure)
    for rr, k, m, judged in fitted_methods(data, procedure, phases, method_factory):
        trigger = m.alarm_kind == "trigger"
        name = m.name
        for d in m.diagnosis.values():
            diagnosis.append(dict(entry=entry.name, repetition=rr, fold=k,
                                  **{kk: (json.dumps(x) if isinstance(x, (list, tuple)) else x) for kk, x in d.items()}))
        counts = []
        for r in judged:
            o = judge_recording(r.judged, apply(m, r), trigger, True)
            counts.append(o)
            extended.append(extended_row(entry.name, rr, k, r.judged, o, trigger,
                                         m.diagnosis.get(r.machine, {}).get("calibration_rate")))
        rows += recording_rows(entry.name, entry.fault_class, entry.reference, rr, k, [r.judged for r in judged], counts)
    R = pd.DataFrame(rows)
    R = (R.assign(_rank=positions(R.run.tolist(), run_rank)).sort_values(["repetition", "fold", "_rank"], kind="stable")
         .drop(columns="_rank").reset_index(drop=True))
    R.insert(0, "procedure", procedure)
    g = R.drop(columns="procedure")
    M = per_machine(g)
    S = dict(procedure=procedure, configuration=entry.configuration, rule=entry.rule, phases=int(phases), **summary(g, M))
    M.insert(0, "entry", entry.name)
    done = dict(model=entry.name, procedure=procedure, parameters=procedure_parameters(procedure, phases), seeds=list(seeds),
                configuration=entry.configuration, rule=entry.rule, area=float(S["area"]))
    return ModelJudgement(per_recording=R, per_machine=M, summary=S, extended=pd.DataFrame(extended),
                          diagnosis=pd.DataFrame(diagnosis), done=done)


def write_judgement(j: ModelJudgement, folder: Path) -> None:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    to_file_columns(j.per_recording).to_csv(folder / "per_recording.csv.gz", index=False)
    j.per_machine.to_csv(folder / "per_machine.csv", index=False)
    pd.DataFrame([j.summary]).to_csv(folder / "summary.csv", index=False)
    j.extended.to_csv(folder / "extended.csv.gz", index=False)
    if len(j.diagnosis):
        j.diagnosis.to_csv(folder / "diagnosis.csv", index=False)
    (folder / "done.json").write_text(json.dumps(j.done, indent=1))


def judge_models(models: pd.DataFrame, data_folder: Path, procedure: str, out: Path, run_rank: Callable | None = None) -> list:
    """Every model of models_of_the_class with one procedure, in out/<procedure>/<model>/; a model already judged is
    not judged again."""
    done = []
    for r in models.itertuples():
        folder = Path(out) / procedure / r.model_id
        if (folder / "done.json").exists():
            continue
        write_judgement(judge_model(entry_of(r.model_id, r.configuration, r.rule), data_folder, procedure, int(r.phases),
                                    run_rank), folder)
        done.append(r.model_id)
    return done


# ====================================================================== the units of the class with the betting
def unit_tensors(table: pd.DataFrame):
    """From the per-recording table of one unit to its tensors, averaged over the repetitions: P (machines, folds,
    points) catches with the right node, G (machines, folds) saturations, E false episodes, O clean hours."""
    n_rep = int(table.repetition.nunique())
    n_m, n_p = len(MACHINES), len(POINT_LABELS)
    P, G, E, O = np.zeros((n_m, FOLDS, n_p)), np.zeros((n_m, FOLDS)), np.zeros((n_m, FOLDS, n_p)), np.zeros((n_m, FOLDS, n_p))
    for (m, f), g in table.groupby(["machine", "fold"]):
        i, k = MACHINES.index(str(m)), int(f)
        ev = g[g.event.astype(bool)]
        G[i, k] = len(ev) / n_rep
        hours = float(g.clean_hours.sum()) / n_rep
        for j, p in enumerate(POINT_LABELS):
            P[i, k, j] = float(ev[f"right_node_{p}"].astype(float).sum()) / n_rep
            E[i, k, j] = float(g[f"episodes_{p}"].sum()) / n_rep
            O[i, k, j] = hours
    return P, G, E, O


def tensor_areas(P, G, E, O) -> np.ndarray:
    """The area of every machine from the tensors of a unit, on the union of the folds."""
    with np.errstate(all="ignore"):
        y = P.sum(1) / G.sum(1)[:, None]
        x = E.sum(1) / O.sum(1)
    a = log_area(x, y)
    a[G.sum(1) <= 0] = np.nan
    return a


def realised_rates(E, O) -> np.ndarray:
    with np.errstate(all="ignore"):
        return E.sum(1) / O.sum(1)


def rates_within_nominal(E, O, machines: Sequence[int], left_out_fold: int | None = None) -> bool:
    """The realised false alarms at most the nominal rate at the four points on every judged machine (without the
    left-out fold when given)."""
    W = np.ones(FOLDS)
    if left_out_fold is not None:
        W[left_out_fold] = 0
    e = np.einsum("mfp,f->mp", E, W)
    o = np.einsum("mfp,f->mp", O, W)
    with np.errstate(all="ignore"):
        x = e / o
    x = x[list(machines)]
    return bool(np.all(np.nan_to_num(x, nan=0.0) <= NOMINAL_RATES[None, :] + RATE_TOLERANCE))


def lost_per_fold(fixed: pd.DataFrame, betting: pd.DataFrame) -> np.ndarray:
    """Per fold: the saturations caught with the right node at one false alarm per hour by the fixed thresholds that the
    betting does not catch with the right node in every seed of the same repetition."""
    b = betting.assign(_rep=betting.repetition // 100)
    caught = b[b.event.astype(bool)].groupby(["_rep", "run"])[f"right_node_{POINT}"].apply(lambda s: bool(s.astype(bool).all()))
    out = np.zeros(FOLDS)
    ev = fixed[fixed.event.astype(bool) & fixed[f"right_node_{POINT}"].astype(bool)]
    for r in ev.itertuples():
        if not caught.get((r.repetition, r.run), False):
            out[int(r.fold)] += 1
    return out


def drift_pool(base: UnitPool, new_units: Sequence[dict], configuration_rank: Callable | None = None) -> UnitPool:
    """The units of the class where the chosen unit of every model judged again is replaced by its new versions (one per
    procedure, in new_units: model, configuration, rule, protocol, P, G, E, O); every other unit keeps its numbers.
    The «same detector under the two labels» stays the one of the launch, per model."""
    remove = {(x["configuration"], x["rule"]) for x in new_units}
    keep = ~np.array([(a, b) in remove for a, b in zip(base.units.configuration, base.units.rule)])
    assert int((~keep).sum()) == len(remove), "chosen units not found among the units of the launch"
    role = base.units.groupby("model").role.first()
    old = base.units.loc[keep, ["configuration", "rule", "model", "role"]].assign(protocol=LAUNCH)
    nn = pd.DataFrame([dict(configuration=x["configuration"], rule=x["rule"], model=x["model"], role=role[x["model"]],
                            protocol=x["protocol"]) for x in new_units])
    units = pd.concat([old, nn], ignore_index=True)

    def stack(old_t, key, shape):
        return np.concatenate([old_t[keep], np.stack([np.asarray(x[key], float).reshape(shape) for x in new_units])])
    shape_p = (len(MACHINES), FOLDS, len(POINT_LABELS))
    P = stack(base.P, "P", shape_p)
    G = stack(base.G, "G", (len(MACHINES), FOLDS))
    E = stack(base.E, "E", shape_p)
    O = stack(base.O, "O", shape_p)
    conf = units.configuration.astype(str)
    spm = pd.Series(base.same_per_model, index=base.units.model.values).groupby(level=0).first()
    same_model = np.r_[base.same_per_model[keep], spm.reindex(nn.model).fillna(False).values.astype(bool)]
    same_unit = np.r_[base.same_per_unit[keep], np.zeros(len(nn), bool)]
    pool = UnitPool(units, P, G, E, O, (units.role == "candidate").values,
                    units.model.str.startswith(WITHOUT_NAMES_PREFIXES).values, conf.str.endswith("@two_robots").values,
                    same_model, same_unit)
    pool.name_rank = np.empty(len(units))
    pool.name_rank[np.lexsort((units.protocol.values.astype(str), units.rule.values.astype(str),
                               positions(conf.tolist(), configuration_rank)))] = np.arange(len(units))
    pool.new = np.r_[np.zeros(int(keep.sum()), bool), np.ones(len(nn), bool)]
    return pool


def unit_name(pool: UnitPool, u: int) -> str:
    p = str(pool.units.protocol[u])
    return pool.units.configuration[u] + "|" + pool.units.rule[u] + ("" if p == LAUNCH else f" ({p})")


def admission(pool: UnitPool, info: dict, rate_condition: bool = True):
    """The admission rule: for every pair of new versions of a unit one is admitted, (units,) and per fold (folds,
    units). info: {(model, configuration, rule): dict(lost_per_fold, E, O, machines)} of the betting versions."""
    U = len(pool.units)
    admitted = np.ones(U, bool)
    admitted_per_fold = np.ones((FOLDS, U), bool)
    for u in np.flatnonzero(pool.new):
        d = info[(pool.units.model[u], pool.units.configuration[u], pool.units.rule[u])]
        betting = str(pool.units.protocol[u]) != FIXED
        lost = np.asarray(d["lost_per_fold"], float)
        ok = (lost.sum() <= 0) and (not rate_condition or rates_within_nominal(d["E"], d["O"], d["machines"]))
        admitted[u] = ok if betting else not ok
        for k in range(FOLDS):
            ok_k = (lost.sum() - lost[k] <= 0) and (not rate_condition or rates_within_nominal(d["E"], d["O"], d["machines"], k))
            admitted_per_fold[k, u] = ok_k if betting else not ok_k
    return admitted, admitted_per_fold


def shortlist_numbers(X: dict, pool: UnitPool) -> dict:
    p = X["places"]
    sel = X["sel"]
    return dict(mean_of_five_reported=float(np.mean([q["reported"] for q in p[:5]])),
                place_by_place=float(np.mean([q["nested"] for q in p[:5]])),
                five_fixed=float(np.mean([X["per_model"][pool.model_names[pool.model_codes[u]]]["nested"] for u in sel[:5]])),
                without_names_reported=float(p[5]["reported"]), without_names_nested_choice=float(p[5]["nested"]))


def _launch_index(base: UnitPool) -> dict:
    return {(a, b): i for i, (a, b) in enumerate(zip(base.units.configuration, base.units.rule))}


def _with_protocol(X: dict, pool: UnitPool) -> dict:
    """The rows per model with the procedure (protocol) and the name of the unit chosen inside the model."""
    for m, row in list(X["per_model"].items()):
        u = row["index"]
        head = {k: row[k] for k in ("model", "role", "configuration", "rule")}
        X["per_model"][m] = dict(head, protocol=str(pool.units.protocol[u]), unit=unit_name(pool, u),
                                 **{k: v for k, v in row.items() if k not in head})
    return X


def new_units(models: pd.DataFrame, base: UnitPool, judgements: Path, procedure: str, reference_shortlist: Sequence[dict],
              configuration_rank: Callable | None = None) -> dict:
    """The units of every model judged again with the procedure next to the fixed thresholds, the admission rule, the
    shortlist and its nested numbers. Checks: the tensors of the fixed thresholds judged again against those of the
    launch, and with only the fixed thresholds admitted the reference shortlist and its nested numbers again."""
    condition = RATE_CONDITION[procedure]
    where = _launch_index(base)
    new, info, rows, missing = [], {}, [], []
    max_tensor_difference = 0.0
    for r in models.itertuples():
        f0 = Path(judgements) / FIXED / r.model_id / "per_recording.csv.gz"
        f1 = Path(judgements) / procedure / r.model_id / "per_recording.csv.gz"
        if not (f0.exists() and f1.exists()):
            missing.append(r.model_id)
            continue
        R0, R1 = read_judgement_table(f0), read_judgement_table(f1)
        t0, t1 = unit_tensors(R0), unit_tensors(R1)
        u0 = where[(r.configuration, r.rule)]
        launch = (base.P[u0], base.G[u0], base.E[u0], base.O[u0])
        for a, b in zip(t0, launch):
            max_tensor_difference = max(max_tensor_difference, float(np.nanmax(np.abs(np.asarray(a) - np.asarray(b)))))
        machines = [0, 1] if str(r.configuration).endswith("@two_robots") else [0, 1, 2]
        lost = lost_per_fold(R0, R1)
        info[(r.model_id, r.configuration, r.rule)] = dict(lost_per_fold=lost, E=t1[2], O=t1[3], machines=machines)
        # the fixed version takes the tensors of the launch themselves, so that ties at the last digit between equivalent
        # labels break as in the launch
        for p, t in ((FIXED, launch), (procedure, t1)):
            new.append(dict(model=r.model_id, configuration=r.configuration, rule=r.rule, protocol=p,
                            P=t[0], G=t[1], E=t[2], O=t[3]))
        a0, a1 = tensor_areas(*t0), tensor_areas(*t1)
        x1 = realised_rates(t1[2], t1[3])
        within = rates_within_nominal(t1[2], t1[3], machines)
        admitted = (lost.sum() <= 0) and (within or not condition)
        d = dict(model=r.model_id, configuration=r.configuration, rule=r.rule, phases=int(r.phases), role=r.role,
                 without_names=bool(r.without_names), machines=len(machines), launch_area=r.area_harmonic,
                 area_fixed_thresholds=100 * harmonic_mean(a0[machines]), area_procedure=100 * harmonic_mean(a1[machines]),
                 lost=float(lost.sum()), lost_per_fold=";".join(f"{x:g}" for x in lost), rates_within_nominal=within,
                 admitted=admitted)
        d["area_admitted"] = d["area_procedure"] if admitted else d["area_fixed_thresholds"]
        for i, m in enumerate(MACHINES):
            d[f"fixed_thresholds_{m}"] = 100 * a0[i]
            d[f"procedure_{m}"] = 100 * a1[i]
            for j, p in enumerate(POINT_LABELS):
                d[f"false_alarms_per_hour_{p}_{m}"] = float(x1[i, j])
        rows.append(d)
    units = pd.DataFrame(rows)
    pool = drift_pool(base, new, configuration_rank)
    name = lambda u: unit_name(pool, u)  # noqa: E731
    fixed_only = np.array([not pool.new[u] or str(pool.units.protocol[u]) == FIXED for u in range(len(pool.units))])
    X0 = nested_shortlist_area(pool, "harmonic", fixed_only, np.tile(fixed_only, (FOLDS, 1)), unit_name=name)
    list0 = [(pool.units.model[u], pool.units.configuration[u], pool.units.rule[u], round(float(X0["v"][u]), 6))
             for u in X0["sel"]]
    ref = [(w["model"], w["configuration"], w["rule"], w["area_harmonic"]) for w in reference_shortlist]
    numbers0 = shortlist_numbers(X0, pool)
    adm, adm_fold = admission(pool, info, rate_condition=condition)
    X = _with_protocol(nested_shortlist_area(pool, "harmonic", adm, adm_fold, unit_name=name), pool)
    shortlist = []
    for j, u in enumerate(X["sel"]):
        m = pool.units.model[u]
        shortlist.append(dict(place=j + 1 if j < 5 else "without names", model=m, unit=unit_name(pool, u),
                              configuration=pool.units.configuration[u], rule=pool.units.rule[u],
                              procedure=str(pool.units.protocol[u]),
                              area=float(X["v"][u]), area_tiago=float(X["A"][u, 0]), area_tiago_pro=float(X["A"][u, 1]),
                              area_simulation=float(X["A"][u, 2]), nested_area_fixed_model=X["per_model"][m]["nested"],
                              in_list_in_folds=X["per_model"][m]["in_list_in_folds"]))
    with_names = list(X["with_names"])
    first_left_out = dict(model=pool.units.model[with_names[5]], unit=unit_name(pool, with_names[5]),
                          area=float(X["v"][with_names[5]]))
    without = list(X["without_names"])
    second_without = (dict(model=pool.units.model[without[1]], unit=unit_name(pool, without[1]), area=float(X["v"][without[1]]))
                      if len(without) > 1 else None)
    doc = dict(procedure=procedure, rate_condition=condition, models_judged=int(len(units)), missing=missing,
               admitted_for=int(units.admitted.sum()), shortlist=shortlist, first_left_out_with_names=first_left_out,
               second_without_names=second_without, nested_numbers=shortlist_numbers(X, pool), places=X["places"],
               same_five_in_folds=X["same_five_in_folds"])
    checks = dict(max_tensor_difference_fixed_thresholds=max_tensor_difference,
                  reference_shortlist_again=[x[:3] for x in list0] == [x[:3] for x in ref],
                  reference_shortlist_max_area_difference=(max(abs(a[3] - b[3]) for a, b in zip(list0, ref))
                                                           if len(list0) == len(ref) else None),
                  reference_shortlist_nested_numbers=numbers0)
    return dict(units=units, shortlist=doc, nested_all_models=pd.DataFrame(list(X["per_model"].values())), checks=checks,
                pool=pool, result=X)


def write_new_units(result: dict, folder: Path) -> None:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    result["units"].to_csv(folder / "new_units.csv", index=False)
    (folder / "shortlist.json").write_text(json.dumps(result["shortlist"], indent=1, ensure_ascii=False, default=float))
    result["nested_all_models"].to_csv(folder / "nested_all_models.csv", index=False)
    (folder / "checks.json").write_text(json.dumps(result["checks"], indent=1, default=float))


# ====================================================================== the lead
def lead_tables(models: pd.DataFrame, judgements: Path, procedures: Sequence[str] = PROCEDURES,
                model_rank: Callable | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The lead per model, procedure, machine and point, from the extended tables of the judgements, and the reading at
    equal false alarms against the fixed thresholds at one false alarm per hour."""
    rows = []
    for r in models.itertuples():
        for proc in procedures:
            f = Path(judgements) / proc / r.model_id / "extended.csv.gz"
            if f.exists():
                rows += lead_rows(read_table(f), r.model_id, proc)
    lead = pd.DataFrame(rows)
    equal = equal_false_alarm_reading(lead, FIXED, [p for p in procedures if p != FIXED], model_rank)
    return lead, equal


# ====================================================================== the full table of the class
def full_table(launch_table: pd.DataFrame, units_betting: pd.DataFrame, units_calibrated: pd.DataFrame, lead: pd.DataFrame,
               equal: pd.DataFrame) -> pd.DataFrame:
    """One row per model of the full table of the class: the numbers of the launch and, for the models judged again, the
    fixed thresholds judged again, the betting at the theoretical and at calibrated thresholds, the saturations they
    lose, the admission, the procedure assigned by the rule with its area, and the saturations warned 10 minutes ahead at
    one false alarm per hour and at equal false alarms."""
    PT = units_betting.set_index("model")
    PC = units_calibrated.set_index("model")
    w10 = lead[lead.point == POINT].groupby(["model", "procedure"]).warned_10min.sum().unstack()
    eq = equal.groupby("model")[[f"warned_10min_{FIXED}_p1", f"{BETTING}_warned_10min"]].sum()
    rows = []
    for r in launch_table.itertuples():
        m = r.model_id
        rule = r.chosen_unit.split("|")[1]
        d = dict(model=m, role=r.role, without_names=bool(r.without_names), launch_unit=r.chosen_unit,
                 launch_area=r.area_harmonic, launch_area_tiago=r.area_tiago, launch_area_tiago_pro=r.area_tiago_pro,
                 launch_area_simulation=r.area_simulation)
        if rule == NOT_JUDGED_RULE or m not in PT.index:
            d.update(status=NOT_JUDGED, procedure=LAUNCH)
            rows.append(d)
            continue
        u, p = PT.loc[m], PC.loc[m]
        d.update(status=JUDGED, phases=int(u.phases), area_fixed_thresholds=u.area_fixed_thresholds,
                 area_betting=u.area_procedure, area_betting_calibrated=p.area_procedure, betting_tiago=u.procedure_tiago,
                 betting_tiago_pro=u.procedure_tiago_pro, betting_simulation=u.procedure_simulation, lost_betting=u.lost,
                 lost_betting_calibrated=p.lost,
                 betting_rates_within_nominal=bool(u.rates_within_nominal), procedure=BETTING if u.admitted else FIXED,
                 area_with_the_procedure=u.area_admitted, betting_calibrated_admitted=bool(p.admitted),
                 warned_10min_p1_fixed_thresholds=w10.loc[m, FIXED] if m in w10.index else np.nan,
                 warned_10min_p1_betting=w10.loc[m, BETTING] if m in w10.index else np.nan,
                 warned_10min_p1_betting_calibrated=w10.loc[m, BETTING_CALIBRATED] if m in w10.index else np.nan,
                 warned_10min_equal_false_alarms_fixed_thresholds=(eq.loc[m, f"warned_10min_{FIXED}_p1"] if m in eq.index
                                                                   else np.nan),
                 warned_10min_equal_false_alarms_betting=eq.loc[m, f"{BETTING}_warned_10min"] if m in eq.index else np.nan)
        rows.append(d)
    return pd.DataFrame(rows)


# ====================================================================== the adopted shortlist
def adopted_shortlist(models: pd.DataFrame, base: UnitPool, judgements: Path, adopted: dict,
                      configuration_rank: Callable | None = None) -> dict:
    """The shortlist of the class with the adopted procedures, admitted in every fold: for an adopted model the version
    with its procedure, for every other model judged again the fixed thresholds. The areas of the shortlist and its
    nested numbers."""
    where = _launch_index(base)
    new = []
    for r in models.itertuples():
        proc = adopted.get(r.model_id, BETTING)
        R1 = read_judgement_table(Path(judgements) / proc / r.model_id / "per_recording.csv.gz")
        t1 = unit_tensors(R1)
        u0 = where[(r.configuration, r.rule)]
        launch = (base.P[u0], base.G[u0], base.E[u0], base.O[u0])
        for p, t in ((FIXED, launch), (proc, t1)):
            new.append(dict(model=r.model_id, configuration=r.configuration, rule=r.rule, protocol=p,
                            P=t[0], G=t[1], E=t[2], O=t[3]))
    pool = drift_pool(base, new, configuration_rank)
    admitted = np.ones(len(pool.units), bool)
    for u in np.flatnonzero(pool.new):
        own = str(pool.units.protocol[u]) != FIXED
        admitted[u] = own if pool.units.model[u] in adopted else not own
    X = nested_shortlist_area(pool, "harmonic", admitted, np.tile(admitted, (FOLDS, 1)), unit_name=lambda u: unit_name(pool, u))
    rows = []
    for j, u in enumerate(X["sel"]):
        m = pool.units.model[u]
        pm = X["per_model"][m]
        rows.append(dict(place=j + 1 if j < 5 else "without names", model=m, unit=unit_name(pool, u),
                         configuration=pool.units.configuration[u], rule=pool.units.rule[u],
                         procedure=BETTING if str(pool.units.protocol[u]) == BETTING else FIXED,
                         area=float(X["v"][u]), area_tiago=float(X["A"][u, 0]), area_tiago_pro=float(X["A"][u, 1]),
                         area_simulation=float(X["A"][u, 2]), nested_area_fixed_model=pm["nested"],
                         nested_tiago=pm["nested_tiago"], nested_tiago_pro=pm["nested_tiago_pro"],
                         nested_simulation=pm["nested_simulation"]))
    A = pd.DataFrame(rows)
    five = A.iloc[:5]
    numbers = dict(mean_of_five_reported=float(np.mean([q["reported"] for q in X["places"][:5]])),
                   five_fixed=float(np.mean([X["per_model"][pool.units.model[u]]["nested"] for u in X["sel"][:5]])),
                   place_by_place=float(np.mean([q["nested"] for q in X["places"][:5]])),
                   without_names_reported=float(X["places"][5]["reported"]),
                   without_names_nested_choice=float(X["places"][5]["nested"]),
                   mean_of_five_per_machine={m: float(five[f"area_{m}"].mean()) for m in MACHINES},
                   same_five_in_folds=int(X["same_five_in_folds"]))
    with_names = list(X["with_names"])
    doc = dict(adopted=dict(adopted), shortlist=rows, nested_numbers=numbers, places=X["places"],
               first_left_out_with_names=dict(model=pool.units.model[with_names[5]], unit=unit_name(pool, with_names[5]),
                                              area=float(X["v"][with_names[5]])))
    return dict(areas=A, shortlist=doc, pool=pool, result=X)


def write_adopted(result: dict, folder: Path) -> None:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    result["areas"].to_csv(folder / "areas.csv", index=False)
    (folder / "shortlist.json").write_text(json.dumps(result["shortlist"], indent=1, ensure_ascii=False, default=float))


# ====================================================================== the calibration on all development
def all_development_recordings(data: BenchData, run_rank: Callable | None = None) -> list:
    """Every recording of the bench file of an entry, in the order of the runs."""
    recs = [data.recording(i) for i in data.doc["recordings"]]
    p = positions([r.run for r in recs], run_rank)
    return [recs[i] for i in sorted(range(len(recs)), key=lambda i: p[i])]


def calibrate_on_all_development(data: BenchData, phases: int = DEFAULT_PHASES, run_rank: Callable | None = None) -> dict:
    """The betting at the theoretical threshold calibrated on the clean windows of every development recording of the
    entry, per machine, in the order of the runs (the calibration of the sealed boots)."""
    recs = [r.clean_view(False, False) for r in all_development_recordings(data, run_rank)]
    out = {}
    for m in MACHINES:
        x = [(p.boot, p.scores) for p in recs if p.machine == m and len(p.scores)]
        out[m] = calibrate_machine(x, m, phases, "theoretical")
    return out


def write_calibration(calibrations: dict, path: Path, extra: dict | None = None) -> None:
    save_calibration(calibrations, path, extra)
    again, _ = load_calibration(path)
    for m, c in calibrations.items():
        d = again[m]
        assert np.array_equal(d.clean_scores, c.clean_scores) and np.array_equal(d.thresholds, c.thresholds)
        assert (d.states is None) == (c.states is None) and (c.states is None or np.array_equal(d.states, c.states))


# ====================================================================== the whole stage
def run_stage(data_folder: Path, launch_table: pd.DataFrame, base: UnitPool, reference_shortlist: Sequence[dict], out: Path,
              adopted: dict | None = None, phases: dict | None = None, run_rank: Callable | None = None,
              model_rank: Callable | None = None, configuration_rank: Callable | None = None) -> dict:
    """The Slow Drift stage on the development boots, in the order of its steps: the judgements of every model with the
    three procedures, the new units with the admission rule for the two bettings, the lead, the full table of the class,
    the shortlist with the adopted procedures. Without ranks, runs and configurations follow the order of the launch
    (configs/schema/order_runs.tsv and order_configurations.tsv) and models their names. Writes out/judgements and
    out/tables; returns the paths of the tables."""
    run_rank = run_rank or launch_order("runs")
    configuration_rank = configuration_rank or launch_order("configurations")
    out = Path(out)
    models = models_of_the_class(launch_table, phases, model_rank)
    judgements, tables = out / "judgements", out / "tables"
    for proc in PROCEDURES:
        judge_models(models, data_folder, proc, judgements, run_rank)
    for proc in (BETTING, BETTING_CALIBRATED):
        write_new_units(new_units(models, base, judgements, proc, reference_shortlist, configuration_rank), tables / proc)
    lead, equal = lead_tables(models, judgements, PROCEDURES, model_rank)
    lead.to_csv(tables / "lead_per_model.csv", index=False)
    equal.to_csv(tables / "lead_equal_false_alarms.csv", index=False)
    full = full_table(launch_table, read_table(tables / BETTING / "new_units.csv"),
                      read_table(tables / BETTING_CALIBRATED / "new_units.csv"), read_table(tables / "lead_per_model.csv"),
                      read_table(tables / "lead_equal_false_alarms.csv"))
    full.to_csv(tables / "full_table.csv", index=False)
    write_adopted(adopted_shortlist(models, base, judgements, adopted or {"time_to_exhaustion": BETTING}, configuration_rank),
                  tables / "adopted")
    return dict(full_table=tables / "full_table.csv", adopted_areas=tables / "adopted" / "areas.csv",
                lead=tables / "lead_per_model.csv", judgements=judgements)


# ====================================================================== the test road (sealed boots, division test)
def judge_road(entry: Entry, recs: Sequence, groups: dict, calibrations: dict, seeds: Sequence[int],
               fixed: FixedThresholdsWithRate, fixed_rates: dict, fold: int = -1):
    """The adopted entry on the recordings of a road: the betting from the given calibrations for every seed
    (repetition = seed) and the fixed thresholds next to it (repetition 0). Returns the per-recording and the extended
    tables of the two procedures, with the group of every run."""
    rows, extended = [], []
    for proc in (BETTING, FIXED):
        for s in (list(seeds) if proc == BETTING else [None]):
            rr = int(s) if s is not None else 0
            counts = []
            for r in recs:
                if proc == BETTING:
                    A = np.ascontiguousarray(apply_calibration(r.scores, calibrations[r.machine], int(s)).T)
                    trigger = True
                    lam = np.asarray(calibrations[r.machine].calibration_rate, float)
                else:
                    A = apply(fixed, r)
                    trigger = fixed.alarm_kind == "trigger"
                    lam = np.asarray(fixed_rates.get(r.machine, [np.nan] * len(POINT_LABELS)), float)
                o = judge_recording(r.judged, A, trigger, True)
                counts.append(o)
                e = extended_row(entry.name, rr, fold, r.judged, o, trigger, lam)
                head = {k: e[k] for k in ROAD_HEAD}
                extended.append(dict(procedure=proc, **head, group=groups.get(r.run),
                                     **{k: v for k, v in e.items() if k not in head and k != "entry"}))
            for q in recording_rows(entry.name, entry.fault_class, entry.reference, rr, fold, [r.judged for r in recs], counts):
                q.update(procedure=proc, group=groups.get(q["run"]))
                rows.append(q)
    return pd.DataFrame(rows), pd.DataFrame(extended)


def fixed_on(training: Sequence, context) -> tuple[FixedThresholdsWithRate, dict]:
    """The fixed thresholds fitted on the clean windows of the given recordings, and their calibration rates."""
    f = FixedThresholdsWithRate()
    f.fit([r.clean_view(False, False) for r in training], context)
    return f, {m: d["calibration_rate"] for m, d in f.diagnosis.items()}


def road_outputs(R: pd.DataFrame, E: pd.DataFrame) -> dict:
    M = pd.concat([per_machine(R[R.procedure == p].drop(columns=["procedure", "group"])).assign(procedure=p)
                   for p in (BETTING, FIXED)], ignore_index=True)
    return dict(per_recording=R, extended=E, per_machine=M, lead=lead_by_procedure(E, (BETTING, FIXED)))


def launch_order(list_name: str) -> Callable | None:
    """The sort key of the order of the launch for one list of names (runs, configurations: ros2_anomaly.data.name_order),
    or None when its public table is not there."""
    from ros2_anomaly.data import name_order
    return name_order.sort_key(list_name) if name_order.table_file(list_name).exists() else None


def drift_frozen(config_folder: Path) -> dict:
    """The frozen choices of the Slow Drift (configs/alarms/drift_betting.yaml)."""
    import yaml
    return yaml.safe_load((Path(config_folder) / "drift_betting.yaml").read_text())


def same_calibration(a: dict, b: dict) -> list:
    """The machines and arrays where two calibrations differ (clean scores, thresholds, calibration rate, states)."""
    out = []
    for m in sorted(set(a) | set(b)):
        if m not in a or m not in b:
            out.append(f"{m}: missing")
            continue
        x, y = a[m], b[m]
        for name in ("clean_scores", "thresholds", "calibration_rate"):
            u, v = getattr(x, name), getattr(y, name)
            if (u is None) != (v is None) or (u is not None and not np.array_equal(np.asarray(u, float), np.asarray(v, float))):
                out.append(f"{m}: {name}")
        if (x.states is None) != (y.states is None) or (x.states is not None and not np.array_equal(x.states, y.states)):
            out.append(f"{m}: states")
    return out


def judge_slow_drift(road, frozen: dict) -> dict:
    """The adopted entry of the Slow Drift on the test road (reproduce/test_boots.py, name slow_drift): the betting, with
    the four seeds, and the fixed thresholds next to it. On all development (road.calibration_fold None) the betting is
    calibrated on the clean windows of every development recording in the order of the runs (frozen["calibration_file"],
    when given, must hold the same arrays, or the judgement stops) and the fixed thresholds on the same windows; on a
    development fold both learn on the training recordings of that fold, in the order of the bench. Writes
    <road.out>/slow_drift/: per_recording.csv.gz, extended.csv.gz, per_machine.csv, lead.csv, calibration.json,
    summary.json."""
    from ros2_anomaly.alarms.bench import make_recording, read_bench_file
    sb = frozen["sealed_boots"]
    x = next(e for e in frozen["shortlist"] if int(e["number"]) == int(sb["entry"]))
    entry = Entry(name=f"{x['model']}@P0", fault_class=FAULT_CLASS, configuration=x["configuration"], rule=x["rule"],
                  reference="P0", number=int(x["number"]))
    phases = int(frozen["betting"]["phases"].get(x["model"], frozen["betting"]["default_phases"]))
    seeds = [int(s) for s in sb["seeds"]]
    dev = BenchData(entry, road.development_folder)
    ctx = dev.context()
    run_rank = frozen.get("run_rank") or launch_order("runs")
    check = None
    if road.calibration_fold is None:
        every = {}
        for k in range(FOLDS):
            tr, ju = dev.view(dev.repetitions[0], k)
            for r in tr + ju:
                every[r.key] = r
        fixed, rates = fixed_on([every[i] for i in sorted(every, key=str)], ctx)
        calibrations = calibrate_on_all_development(dev, phases, run_rank)
        if frozen.get("calibration_file"):
            given, _ = load_calibration(frozen["calibration_file"])
            check = same_calibration(calibrations, given)
            if check:
                raise RuntimeError(f"the calibration on all development is not the frozen one: {check}")
    else:
        training = dev.view(dev.repetitions[0], road.calibration_fold)[0]
        fixed, rates = fixed_on(training, ctx)
        clean = [r.clean_view(False, False) for r in training]
        calibrations = {m: calibrate_machine([(p.boot, p.scores) for p in clean if p.machine == m and len(p.scores)], m, phases,
                                             "theoretical") for m in ctx.machines}
    road_doc = read_bench_file(Path(road.data_folder) / "scores" / f"{entry.key}.pkl")
    keys = sorted(road_doc["recordings"], key=lambda k: run_rank(road_doc["recordings"][k]["run"]))
    recs = [make_recording(("road", road_doc["recordings"][k]["run"]), road_doc["recordings"][k], entry, dev.attribution,
                           {road_doc["recordings"][k]["boot"]: road_doc["recordings"][k]["boot"]}) for k in keys]
    fold = -1 if road.calibration_fold is None else int(road.calibration_fold)
    R, E = judge_road(entry, recs, road_doc.get("groups") or {}, calibrations, seeds, fixed, rates, fold)
    o = road_outputs(R, E)
    out = Path(road.out) / FAULT_CLASS
    out.mkdir(parents=True, exist_ok=False)
    to_file_columns(o["per_recording"]).to_csv(out / "per_recording.csv.gz", index=False)
    o["extended"].to_csv(out / "extended.csv.gz", index=False)
    o["per_machine"].to_csv(out / "per_machine.csv", index=False)
    o["lead"].to_csv(out / "lead.csv", index=False)
    cal = dict(fixed_thresholds={m: [float(v) for v in fixed.thresholds[m][0]] for m in ctx.machines},
               fixed_thresholds_rate=rates,
               betting={m: dict(thresholds=[float(v) for v in c.thresholds],
                                calibration_rate=None if c.calibration_rate is None else [float(v) for v in c.calibration_rate],
                                states=None if c.states is None else int(len(c.states)),
                                reference_windows=int(len(c.clean_scores)))
                        for m, c in calibrations.items()},
               check_against_the_frozen_file=check)
    (out / "calibration.json").write_text(json.dumps(cal, indent=1) + "\n")
    summary = dict(mode="all_development" if road.calibration_fold is None else f"development_fold_{road.calibration_fold}",
                   entry=entry.name, procedure=BETTING, side_procedure=FIXED, seeds=seeds, phases=phases, recordings=len(recs),
                   groups={g: sum(1 for v in (road_doc.get("groups") or {}).values() if v == g) for g in ("S", "D")})
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def _register() -> None:
    from ros2_anomaly.reproduce import test_boots
    test_boots.register(test_boots.SLOW_DRIFT, judge_slow_drift)


_register()


# ====================================================================== the command line
def main(argv=None) -> int:
    """python -m ros2_anomaly.reproduce.drift judge --data BENCH --model NAME [--configuration C] --rule R
    --procedure P [--phases L] --out FOLDER: one model in its unit with one procedure on the development bench data of the
    first reference protocol (judge_model), written to FOLDER/<procedure>/<model>/ as the stage writes it."""
    import argparse  # noqa: PLC0415
    ap = argparse.ArgumentParser(prog="python -m ros2_anomaly.reproduce.drift", description="the Slow Drift stage")
    sub = ap.add_subparsers(dest="command", required=True)
    j = sub.add_parser("judge", help="one model in its unit with one procedure (judgements/<procedure>/<model>/)")
    j.add_argument("--data", required=True, type=Path, help="the bench data folder (scores/<configuration>__P0.pkl, boots.json)")
    j.add_argument("--model", required=True)
    j.add_argument("--configuration", help="the configuration of the unit (default: the model)")
    j.add_argument("--rule", required=True, help="the persistence rule of the unit: S, K23, K36 or CU")
    j.add_argument("--procedure", default=FIXED, choices=PROCEDURES)
    j.add_argument("--phases", type=int, help=f"the phases L of the betting (default: {PHASES} or {DEFAULT_PHASES})")
    j.add_argument("--out", required=True, type=Path, help="the judgements folder")
    a = ap.parse_args(argv)
    phases = a.phases or PHASES.get(a.model, DEFAULT_PHASES)
    entry = entry_of(a.model, a.configuration or a.model, a.rule)
    j_ = judge_model(entry, a.data, a.procedure, phases, run_rank=launch_order("runs"))
    write_judgement(j_, a.out / a.procedure / a.model)
    print(json.dumps(dict(model=a.model, procedure=a.procedure, rule=a.rule, phases=phases, area=j_.done["area"])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
