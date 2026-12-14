"""The betting for every candidate of the Slow Drift: betting as one more alarm rule, the shortlist and its measures.

Every model of the class with a window score (every unit but the units with rule G) is judged in the setting chosen with
the criterion of the paper (configuration and persistence rule of its best unit) twice on the bench data of the
development boots: with the fixed thresholds of the launch and the rule of the unit, and with the betting at the
theoretical threshold of the time to exhaustion (alarms/betting.py, L = DEFAULT_PHASES for every model, four seeds counted
as repetitions). Where the chosen setting has no bench file (a supervised model without the judgements of the inner
folds) the betting goes on the setting chosen by the launch, and the model keeps the fixed rules in the shortlist.

The pool of the class (reproduce/drift.drift_pool) replaces the chosen unit of every model judged again by its two
versions, the fixed thresholds (the tensors of the launch themselves) and the betting; every unit is admitted in every
fold, so the shortlist rule (evaluation/nested.nested_shortlist_area) chooses inside each model, by area, between the
fixed rules and the betting, and the nested numbers choose again, rule included, on the four training folds.

The measures at k of a unit with the betting rank the log of the mean capital of the 6 L capitals, computed without the
restart after an alarm (infinite thresholds, also on the stream of the clean training windows that gives the starting
states), four seeds as repetitions; the objects are those of the measures of the Slow Drift (the last windows of a
saturation up to 600 s before its near death, and every whole stretch of STRETCH_ROWS clean rows), the value of an
object is the highest statistic over its windows, and a saturation counts as true when the judgement of the same unit
catches it with the right node at the most severe point where it is caught, seed by seed.

Where the order of rows, float sums or ties depend on names, the caller passes the rank of the names, as in
reproduce/drift.py.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd

from ros2_anomaly.alarms.bench import FOLDS, BenchData, Entry
from ros2_anomaly.alarms.betting import DEFAULT_PHASES, JUDGEMENT_SEEDS, BettingRecording, calibrate_machine
from ros2_anomaly.evaluation.area import MACHINES
from ros2_anomaly.evaluation.episodes import LEAD_S, SATURATION_TYPES
from ros2_anomaly.evaluation.measures_at_k import STRETCH_ROWS, list_measures
from ros2_anomaly.evaluation.nested import nested_shortlist_area
from ros2_anomaly.evaluation.operating_points import NOMINAL_RATES, POINT_LABELS
from ros2_anomaly.evaluation.persistence import decision_scores
from ros2_anomaly.reproduce.drift import (BETTING, FIXED, NOT_JUDGED_RULE, drift_pool, entry_of, positions,
                                          read_judgement_table, unit_name, unit_tensors)

RULE_NAMES = {"S": "1 of 1", "K23": "2 of 3", "K36": "3 of 6", "CU": "CUSUM", "G": "launch betting"}
BETTING_RULE = "betting"
CHOSEN = "chosen"
LAUNCH_SETTING = "launch setting"
POINT_INDEX = POINT_LABELS.index("p1")
MEASURES = ("auf1", "aup", "aur")


def bench_key(configuration: str) -> str:
    return entry_of("", configuration, "S").key


# ====================================================================== the models judged with the betting
def betting_models(settings: pd.DataFrame, launch_units: dict, data_folder: Path, phases: int = DEFAULT_PHASES,
                   model_rank: Callable | None = None) -> pd.DataFrame:
    """The models of the class with a window score, in their chosen setting. settings: one row per model with model_id,
    role, without_names, configuration, rule and area (the mean area of the unit, that orders the models); launch_units:
    {model: "configuration|rule"}, the setting chosen by the launch, taken where the chosen setting has no bench file.
    Rows by decreasing area, ties by model."""
    T = settings[settings.rule.astype(str) != NOT_JUDGED_RULE].copy()
    T["configuration"], T["rule"] = T.configuration.astype(str), T.rule.astype(str)
    T["setting"] = CHOSEN
    for i, r in T.iterrows():
        if not (Path(data_folder) / "scores" / f"{bench_key(r.configuration)}.pkl").exists():
            T.loc[i, "configuration"], T.loc[i, "rule"] = launch_units[r.model_id].split("|")
            T.loc[i, "setting"] = LAUNCH_SETTING
    T["phases"] = int(phases)
    T["_rank"] = positions(T.model_id.tolist(), model_rank)
    return T.sort_values(["area", "_rank"], ascending=[False, True]).drop(columns="_rank")


# ====================================================================== betting among the rules
def rule_of(pool, u: int) -> str:
    return BETTING_RULE if str(pool.units.protocol[u]) == BETTING else RULE_NAMES[str(pool.units.rule[u])]


def caught_at_one(pool, u: int, machines: Sequence[int]) -> tuple[float, float, float]:
    """Saturations caught with the right node, saturations and false alarms per hour at one false alarm per hour, summed
    over the folds and the judged machines."""
    P = float(np.nansum(pool.P[u][machines][:, :, POINT_INDEX]))
    G = float(np.nansum(pool.G[u][machines]))
    E = float(np.nansum(pool.E[u][machines][:, :, POINT_INDEX]))
    O = float(np.nansum(pool.O[u][machines][:, :, POINT_INDEX]))
    return P, G, E / O if O > 0 else np.nan


def shortlist_numbers(X: dict, pool) -> dict:
    p, sel = X["places"], X["sel"]
    return dict(mean_of_five_reported=float(np.mean([q["reported"] for q in p[:5]])),
                place_by_place=float(np.mean([q["nested"] for q in p[:5]])),
                five_fixed=float(np.mean([X["per_model"][pool.units.model[u]]["nested"] for u in sel[:5]])),
                without_names_reported=float(p[5]["reported"]), without_names_nested_choice=float(p[5]["nested"]))


def _rules_in_folds(units_in_folds: str) -> str:
    out = set()
    for x in units_in_folds.split(";"):
        out.add(x.split(" (")[-1].rstrip(")") if "(" in x else RULE_NAMES[x.split("|")[-1]])
    return ";".join(sorted(out))


def betting_among_rules(models: pd.DataFrame, base, judgements: Path, configuration_rank: Callable | None = None,
                        model_rank: Callable | None = None, previous_shortlist: Sequence[dict] | None = None) -> dict:
    """The shortlist of the class with the betting as one more rule. models: betting_models; base: the pool of the units
    of the launch (UnitPool, with the tensors of the paper criterion); judgements: the folder with the judgements
    <procedure>/<model>/ of the fixed thresholds and of the betting. previous_shortlist: the shortlist to compare with
    (dicts with model, unit and rule), optional. Returns the table of all models, the shortlist, the numbers and the
    checks."""
    where = {(a, b): i for i, (a, b) in enumerate(zip(base.units.configuration, base.units.rule))}
    new, max_tensor_difference = [], 0.0
    for r in models.itertuples():
        R0 = read_judgement_table(Path(judgements) / FIXED / r.model_id / "per_recording.csv.gz")
        R1 = read_judgement_table(Path(judgements) / BETTING / r.model_id / "per_recording.csv.gz")
        t0, t1 = unit_tensors(R0), unit_tensors(R1)
        u0 = where[(r.configuration, r.rule)]
        launch = (base.P[u0], base.G[u0], base.E[u0], base.O[u0])
        for a, b in zip(t0, launch):
            max_tensor_difference = max(max_tensor_difference, float(np.nanmax(np.abs(np.asarray(a) - np.asarray(b)))))
        for p, t in ((FIXED, launch), (BETTING, t1)):
            new.append(dict(model=r.model_id, configuration=r.configuration, rule=r.rule, protocol=p, P=t[0], G=t[1], E=t[2], O=t[3]))
    pool = drift_pool(base, new, configuration_rank)
    U = len(pool.units)
    name = lambda u: unit_name(pool, u)  # noqa: E731
    betting = np.array([str(pool.units.protocol[u]) == BETTING for u in range(U)])
    X0 = nested_shortlist_area(pool, "harmonic", ~betting, np.tile(~betting, (FOLDS, 1)), unit_name=name)
    # the betting stands only on the chosen setting: where that setting has no scores the model keeps the fixed rules
    off_setting = set(models.model_id[models.setting != CHOSEN])
    admitted = np.array([not (betting[u] and pool.units.model[u] in off_setting) for u in range(U)])
    X = nested_shortlist_area(pool, "harmonic", admitted, np.tile(admitted, (FOLDS, 1)), unit_name=name)
    A = X["A"]
    v_all = pool.value(A, "harmonic", candidates_only=False)
    betting_unit = {pool.units.model[u]: u for u in np.flatnonzero(betting & admitted)}
    rows = []
    for model in sorted(set(pool.model_names), key=model_rank or (lambda x: x)):
        d0, d1 = X0["per_model"].get(model), X["per_model"].get(model)
        if d1 is None:
            continue
        u1 = d1["index"]
        machines = [0, 1] if pool.two_robots[u1] else [0, 1, 2]
        us = betting_unit.get(model)
        caught, faults, false_rate = caught_at_one(pool, u1, machines)
        d = dict(model=model, role=d1["role"], without_names=bool(pool.without_names[u1]), best_unit=name(u1),
                 best_rule=rule_of(pool, u1), area=d1["reported"],
                 **{f"area_{m}": d1[f"reported_{m}"] for m in MACHINES},
                 nested=d1["nested"], rules_in_folds=_rules_in_folds(d1["units_in_folds"]),
                 caught_p1=caught, faults=faults, false_alarms_per_hour_p1=false_rate,
                 area_fixed=d0["reported"] if d0 else np.nan, unit_fixed=name(d0["index"]) if d0 else "",
                 rule_fixed=rule_of(pool, d0["index"]) if d0 else "", nested_fixed=d0["nested"] if d0 else np.nan,
                 area_betting=float(v_all[us]) if us is not None else np.nan, unit_betting=name(us) if us is not None else "",
                 **{f"betting_{m}": float(A[us, i]) if us is not None else np.nan for i, m in enumerate(MACHINES)})
        # in a tie (the same area, zero most of the times) the row is written with the fixed rule
        d["tie"] = bool(d["best_rule"] == BETTING_RULE and d0 is not None and d["area_betting"] <= d["area_fixed"] + 1e-12)
        if d["tie"]:
            d.update(best_unit=name(d0["index"]), best_rule=d["rule_fixed"], area=d0["reported"],
                     **{f"area_{m}": d0[f"reported_{m}"] for m in MACHINES})
        d["area_other_rule"] = d["area_fixed"] if d["best_rule"] == BETTING_RULE else d["area_betting"]
        d["other_rule"] = d["rule_fixed"] if d["best_rule"] == BETTING_RULE else (BETTING_RULE if us is not None else "n.c.")
        rows.append(d)
    M = pd.DataFrame(rows)
    M = (M.assign(_rank=positions(M.model.tolist(), model_rank)).sort_values(["area", "_rank"], ascending=[False, True])
         .drop(columns="_rank"))
    shortlist = []
    for j, u in enumerate(X["sel"]):
        m = pool.units.model[u]
        machines = [0, 1] if pool.two_robots[u] else [0, 1, 2]
        caught, faults, false_rate = caught_at_one(pool, u, machines)
        pm = X["per_model"][m]
        shortlist.append(dict(place=j + 1 if j < 5 else "without names", model=m, unit=name(u), rule=rule_of(pool, u),
                              area=float(X["v"][u]), **{f"area_{mm}": float(A[u, i]) for i, mm in enumerate(MACHINES)},
                              nested_fixed_model=pm["nested"], **{f"nested_{mm}": pm[f"nested_{mm}"] for mm in MACHINES},
                              in_list_in_folds=pm["in_list_in_folds"], caught_p1=caught, faults=faults,
                              false_alarms_per_hour_p1=false_rate, nested_place=X["places"][j]["nested"]))
    L = pd.DataFrame(shortlist)
    cand = M[M.role == "candidate"]
    rows_cmp = M[M.role.isin(["check", "floor"])]
    best_row = float(rows_cmp.area_fixed.max())
    numbers = dict(nested_numbers=shortlist_numbers(X, pool), nested_numbers_fixed_rules_only=shortlist_numbers(X0, pool),
                   places=X["places"], same_five_in_folds=X["same_five_in_folds"],
                   candidates=int(len(cand)), candidates_best_with_betting=int((cand.best_rule == BETTING_RULE).sum()),
                   candidates_betting_ties_fixed_rule=int(cand.tie.sum()),
                   models_betting_not_computed_setting_without_scores=sorted(off_setting, key=model_rank or (lambda x: x)),
                   candidates_area_zero=int((cand.area.round(6) <= 0).sum()),
                   candidates_area_zero_fixed_rules=int((cand.area_fixed.round(6) <= 0).sum()),
                   candidates_above_ten=int((cand.area > 0.10).sum()),
                   candidates_above_ten_fixed_rules=int((cand.area_fixed > 0.10).sum()),
                   best_comparison_row_fixed_rules=best_row,
                   candidates_above_best_row=int((cand.area > best_row).sum()),
                   candidates_above_best_row_fixed_rules=int((cand.area_fixed > best_row).sum()),
                   best_comparison_row_with_betting=float(rows_cmp.area.max()),
                   models_with_betting=int((M.unit_betting.fillna("") != "").sum()),
                   models_without_betting=int((M.unit_betting.fillna("") == "").sum()))
    if previous_shortlist is not None:
        before = {w["model"] for w in previous_shortlist}
        entries_before = {(w["model"], BETTING_RULE if w["procedure"] == BETTING else w["rule"]) for w in previous_shortlist}
        entries_now = {(b["model"], BETTING_RULE if b["rule"] == BETTING_RULE else b["unit"].split("|")[-1].split(" ")[0])
                       for b in shortlist}
        numbers.update(models_new_in_shortlist=sorted({b["model"] for b in shortlist} - before),
                       models_out=sorted(before - {b["model"] for b in shortlist}),
                       entries_that_change=len(entries_now - entries_before))
    checks = dict(max_tensor_difference_fixed_thresholds=max_tensor_difference,
                  fixed_rules_only_shortlist=[pool.units.model[u] for u in X0["sel"]])
    return dict(all_models=M, shortlist=L, numbers=numbers, checks=checks, pool=pool, result=X, fixed_only=X0)


# ====================================================================== measures at k of the units with the betting
def right_at_most_severe(table: pd.DataFrame) -> dict:
    """{repetition: set(run)}: the saturations caught with the right node at the most severe point where they are caught."""
    out = {}
    ev = table[table.event.astype(bool)]
    for x in ev.itertuples():
        ok = False
        for p in POINT_LABELS:
            c = getattr(x, f"caught_{p}")
            if isinstance(c, str):
                c = c == "True"
            if c is True or (c == c and bool(c)):
                g = getattr(x, f"right_node_{p}")
                ok = (g == "True") if isinstance(g, str) else bool(g)
                break
        if ok:
            out.setdefault(int(x.repetition), set()).add(str(x.run))
    return out


def objects_of_recording(d: dict, statistic: np.ndarray) -> list:
    """[(is_fault, value)] of one recording of a bench file: the saturation (the last windows, up to STRETCH_ROWS
    window ids, between the fault start and LEAD_S before the near death) and every whole stretch of clean rows."""
    w, step = np.asarray(d["window"]), int(d["stride"])
    t1 = np.asarray(d["t1"], float)
    L = STRETCH_ROWS if step == 1 else step * int(np.ceil(STRETCH_ROWS / step))
    n_rows = L // step
    out = []
    if not d["long_clean"] and d["run_type"] in SATURATION_TYPES:
        ok = (t1 > d["start_s"]) & (t1 <= d["near_death_s"] - LEAD_S)
        if ok.any():
            wm = int(w[ok].max())
            lo, hi = max(int(w[ok].min()), wm - (L - step)), wm
        else:
            lo, hi = 1, 0
        m = (w >= lo) & (w <= hi)
        out.append((1, float(statistic[m].max()) if m.any() else -np.inf))
    wp = w[np.asarray(d["clean"], bool)]
    for i in range(len(wp) // n_rows):
        lo, hi = int(wp[i * n_rows]), int(wp[i * n_rows + n_rows - 1])
        m = (w >= lo) & (w <= hi)
        out.append((0, float(statistic[m].max()) if m.any() else np.nan))
    return out


def betting_statistic(calibration, seed: int, scores) -> np.ndarray:
    """The log of the mean capital, window by window, without the restart (the calibration has infinite thresholds)."""
    rec = BettingRecording(calibration, seed)
    x = np.zeros(len(scores))
    for i, s in enumerate(np.asarray(scores, float).tolist()):
        rec.window(s)
        x[i] = np.log(rec.engine.statistic()[0]) if rec.engine is not None else 0.0
    return x


def no_restart_calibrations(training, machines: Sequence[str], phases: int) -> dict:
    """The betting of every machine with infinite thresholds: the stationary start without the restart after an alarm."""
    zero = np.zeros(len(NOMINAL_RATES))
    out = {}
    with np.errstate(divide="ignore"):
        for m in machines:
            recs = [(p.boot, p.scores) for p in training if p.machine == m and len(p.scores)]
            out[m] = calibrate_machine(recs, m, phases, "theoretical", zero)
    return out


def unit_objects(entry: Entry, data_folder: Path, judgement: pd.DataFrame, betting: bool, phases: int = DEFAULT_PHASES,
                 seeds: Sequence[int] = JUDGEMENT_SEEDS) -> pd.DataFrame:
    """The objects of one unit on every repetition, fold and seed: repetition (100 x repetition + seed with the betting),
    machine, fold, is_fault, true, value. With betting the statistic is betting_statistic, otherwise the decision
    statistic of the persistence rule of the unit on the scores."""
    data = BenchData(entry, data_folder, with_reference=False)
    ctx = data.context()
    right = right_at_most_severe(judgement)
    rows = []
    for rep in data.repetitions:
        for k in range(FOLDS):
            training, judged = data.view(rep, k)
            if betting:
                cal = no_restart_calibrations([r.clean_view(False, False) for r in training], ctx.machines, phases)
            for seed in (seeds if betting else (None,)):
                rr = rep if seed is None else 100 * rep + seed
                for r in judged:
                    d = data.doc["recordings"][r.key]
                    if betting:
                        st = betting_statistic(cal[r.machine], seed, r.scores)
                    else:
                        st = decision_scores(r.scores)[entry.rule]
                    for e, val in objects_of_recording(d, st):
                        rows.append((rr, r.machine, k, e, int(e == 1 and r.run in right.get(rr, ())), val))
    og = pd.DataFrame(rows, columns=["repetition", "machine", "fold", "is_fault", "true", "value"])
    og["value"] = og.value.replace(-np.inf, -1e300).replace(np.inf, 1e300)
    return og


def unit_measures(og: pd.DataFrame, machine_rank: Callable | None = None) -> dict:
    """Per machine the mean over the repetitions and the mean over the machines; per fold the mean over the valid
    machines of the fold, then the mean and the standard deviation (n - 1) over the valid folds."""
    machines = sorted(og.machine.unique(), key=machine_rank or (lambda m: MACHINES.index(m)))
    per_machine = {m: [] for m in machines}
    per_fold = {}
    for (rp, m), g in og.groupby(["repetition", "machine"]):
        pos, neg = g[g.is_fault == 1], g[(g.is_fault == 0) & g.value.notna()]
        x = list_measures(pos.value.to_numpy(float), pos.true.to_numpy(float), neg.value.to_numpy(float), "row_means")
        if x is not None:
            per_machine[m].append(x)
        for f in range(FOLDS):
            pf, nf = pos[pos.fold == f], neg[neg.fold == f]
            x = list_measures(pf.value.to_numpy(float), pf.true.to_numpy(float), nf.value.to_numpy(float), "row_means")
            if x is not None:
                per_fold.setdefault((f, m), []).append(x)
    keys = {"auf1": "auf1_at_k_corrected", "aup": "aup_at_k_corrected", "aur": "aur_at_k_corrected", "P": "P", "N": "N"}
    out = dict(machines=len(machines), objects=len(og), positives=int((og.is_fault == 1).sum()))
    if not all(per_machine[m] for m in machines):
        return out
    for c in MEASURES + ("P", "N"):
        out[c] = float(np.mean([np.mean([v[keys[c]] for v in per_machine[m]]) for m in machines]))
    folds = []
    for f in range(FOLDS):
        vm = [{c: np.mean([v[keys[c]] for v in per_fold[(f, m)]]) for c in MEASURES} for m in machines if per_fold.get((f, m))]
        if vm:
            folds.append({c: np.mean([v[c] for v in vm]) for c in MEASURES})
    out["valid_folds"] = len(folds)
    for c in MEASURES:
        out[f"{c}_fold_mean"] = float(np.mean([v[c] for v in folds])) if folds else np.nan
        out[f"{c}_fold_sd"] = float(np.std([v[c] for v in folds], ddof=1)) if len(folds) > 1 else np.nan
    return out


def betting_measures_at_k(models: pd.DataFrame, data_folder: Path, judgements: Path, betting: bool = True) -> pd.DataFrame:
    """The measures at k of every model in its unit, with the betting (judgements of the betting as truth of the node)
    or with the fixed rule of the unit (judgements of the fixed thresholds)."""
    rows = []
    for r in models.itertuples():
        proc = BETTING if betting else FIXED
        j = read_judgement_table(Path(judgements) / proc / r.model_id / "per_recording.csv.gz")
        og = unit_objects(entry_of(r.model_id, r.configuration, r.rule), data_folder, j, betting, int(r.phases))
        rows.append(dict(model=r.model_id, configuration=r.configuration, rule=r.rule, **unit_measures(og)))
    return pd.DataFrame(rows)


# ====================================================================== the rows of the development table and the numbers
def _r0(x) -> str:
    return "--" if x != x else f"{100 * x:.0f}"


def _mean_sd(m, d) -> str:
    if m != m:
        return "n.c."
    if m < 0:
        return "0$^{\\ast}$"
    return f"{m:.0f} $\\pm$ {d:.0f}" if d == d else f"{m:.0f}"


def _tps(a, b, c) -> str:
    return " / ".join("--" if v != v else f"{100 * v:.0f}" for v in (a, b, c))


def entry_measures(model: str, rule: str, betting_measures: pd.DataFrame, fixed_measures: pd.DataFrame) -> list:
    """(AUF1, AUP, AUR) of a shortlist entry, mean and s.d. over the folds in percent: from the betting measures for an
    entry with the betting, from the measures of the unit for an entry with a fixed rule."""
    if rule == BETTING_RULE:
        x = betting_measures.set_index("model").loc[model]
        return [(100 * x[f"{c}_fold_mean"], 100 * x[f"{c}_fold_sd"]) for c in MEASURES]
    x = fixed_measures.set_index("model").loc[model]
    return [(x[f"{c}_fold_mean"], x[f"{c}_fold_sd"]) for c in MEASURES]


def development_rows(shortlist: pd.DataFrame, names: pd.DataFrame, betting_measures: pd.DataFrame,
                     fixed_measures: pd.DataFrame) -> list:
    """The Slow Drift block of the development table, one LaTeX row per entry of the shortlist. names: one row per model
    with model, paper_name, config, fitted_on and without_names; fixed_measures: the measures at k of the units of the
    fixed rules, in percent, with model and <measure>_fold_mean, <measure>_fold_sd."""
    N = names.set_index("model")
    out = []
    for j, x in enumerate(shortlist.itertuples()):
        n = N.loc[x.model]
        model = str(n.paper_name) + ("\\,\\mdnamefree" if bool(n.without_names) else "")
        config = ("--" if n.config != n.config else str(n.config)).replace("_", "\\_").replace("%", "\\%")
        km = entry_measures(x.model, x.rule, betting_measures, fixed_measures)
        first = "\\cldrift" if j == 0 else ""
        out.append(f"{first} & {model} & {config} & \\fit{n.fitted_on} & {x.caught_p1:g}/{x.faults:g} & {x.false_alarms_per_hour_p1:.2f} & "
                   f"{_r0(x.area)} & {_tps(x.area_tiago, x.area_tiago_pro, x.area_simulation)} & {_mean_sd(*km[0])} & {_mean_sd(*km[1])} & "
                   f"{_mean_sd(*km[2])} \\\\")
    return out


PLACE_WORDS = {1: "One", 2: "Two", 6: "Three", 3: "Four", 4: "Five", 5: "Six"}


def shortlist_numbers_for_the_paper(shortlist: pd.DataFrame, numbers: dict) -> dict:
    """The numbers of the paper on the shortlist with the betting among the rules: the harmonic area of every place
    (the entry without names is place Three) and the counts over the candidates."""
    out = {}
    for x in shortlist.itertuples():
        p = 6 if x.place == "without names" else int(x.place)
        out[f"Drift{PLACE_WORDS[p]}"] = _r0(x.area)
    out.update(NumDriftZero=str(numbers["candidates_area_zero"]), NumDriftAboveRows=str(numbers["candidates_above_best_row"]),
               NumDriftBetBest=str(numbers["candidates_best_with_betting"]), NumDriftCand=str(numbers["candidates"]))
    return out


# ====================================================================== the bounds of the betting
BOOTSTRAP_DRAWS = 10000
BOOTSTRAP_SEED = 20261128
# the integers that the bootstrap of the realised rates takes for every group of machines and every point: frozen
# constants, so that the published intervals come out again whatever the names
GROUP_SEEDS = {("tiago",): 157, ("tiago_pro",): 337, ("simulation",): 329, tuple(MACHINES): 823}
POINT_SEEDS = {"p1over6": 447, "p1over3": 444, "p1": 161, "p6": 166}
ALL = "all"
DEVICE_LIMITS = {"tiago": (85.0, 2048.0), "tiago_pro": (85.0, 4096.0), "simulation": (55.0, 4096.0)}  # injector limit: CPU %, free MB
SATURATION_METRICS = ("global_cpu_pct", "global_ram_avail_mb")


def h0_bound(rate: float, phases: int) -> float:
    """The expected rate of false alarms per hour under H0* (p-values super-uniform given the past), from a stationary
    start or on a long recording: 360 / (L (c - 1)) with the threshold c = 360 / (r L)."""
    c = 360.0 / (rate * phases)
    return 360.0 / (phases * (c - 1.0)) if c > 1 else np.inf


def _order(values, rank: Callable | None) -> list:
    return sorted(set(values), key=rank or (lambda x: x))


def per_boot(table: pd.DataFrame, point: str, boot_rank: Callable | None = None, run_rank: Callable | None = None) -> pd.DataFrame:
    """Per (machine, boot): false episodes (mean over the repetitions, summed over the recordings) and clean hours (once
    per recording), machines in the order of area.MACHINES, boots and runs in the order of boot_rank and run_rank."""
    n = table.groupby("run").repetition.nunique()
    if n.nunique() != 1:
        raise ValueError("recordings with different numbers of repetitions")
    g = table.groupby(["machine", "boot", "run"], sort=False)
    d = pd.DataFrame(dict(episodes=g[f"episodes_{point}"].mean(), hours=g.clean_hours.first())).reset_index()
    boots, runs = _order(d.boot, boot_rank), _order(d.run, run_rank)
    d["_k"] = [(MACHINES.index(m), boots.index(b), runs.index(r)) for m, b, r in zip(d.machine, d.boot, d.run)]
    d = d.sort_values("_k").drop(columns=["_k", "run"])
    return d.groupby(["machine", "boot"], sort=False).sum()


def rate_with_interval(table: pd.DataFrame, point: str, machines: Sequence[str] = tuple(MACHINES), draws: int = BOOTSTRAP_DRAWS,
                       seed: int = BOOTSTRAP_SEED, boot_rank: Callable | None = None, run_rank: Callable | None = None) -> dict:
    """The realised rate (false episodes over clean hours) on the given machines, with the bootstrap interval by boot
    (boots drawn with replacement inside every machine), percentiles 2.5 and 97.5, and the range over the repetitions."""
    g = per_boot(table, point, boot_rank, run_rank)
    g = g[g.index.get_level_values(0).isin(machines)]
    ep_tot, hours_tot = float(g.episodes.sum()), float(g.hours.sum())
    rng = np.random.default_rng([seed, GROUP_SEEDS[tuple(machines)], POINT_SEEDS[point]])
    num, den = np.zeros(draws), np.zeros(draws)
    for m in machines:
        if m not in g.index.get_level_values(0):
            continue
        q = g.loc[m]
        e, o = q.episodes.to_numpy(float), q.hours.to_numpy(float)
        idx = rng.integers(0, len(e), size=(draws, len(e)))
        num += e[idx].sum(1)
        den += o[idx].sum(1)
    lo, hi = np.percentile(num / den, [2.5, 97.5])
    per_rep = [q[f"episodes_{point}"].sum() / q.clean_hours.sum() for _, q in table[table.machine.isin(machines)].groupby("repetition")]
    return dict(episodes=ep_tot, hours=hours_tot, rate=ep_tot / hours_tot if hours_tot else np.nan, low=float(lo), high=float(hi),
                boots=int(len(g)), recordings=int(table[table.machine.isin(machines)].run.nunique()),
                rate_repetition_min=float(min(per_rep)), rate_repetition_max=float(max(per_rep)))


def rate_table(table: pd.DataFrame, procedure: str, phases: int | None, boot_rank: Callable | None = None,
               run_rank: Callable | None = None) -> pd.DataFrame:
    """The realised rates of a judgement on every machine and on all, at the four points, against the nominal rate and
    the bound under H0*."""
    rows = []
    for label, machines in [(m, (m,)) for m in MACHINES] + [(ALL, tuple(MACHINES))]:
        for p, r in zip(POINT_LABELS, NOMINAL_RATES):
            d = rate_with_interval(table, p, machines, boot_rank=boot_rank, run_rank=run_rank)
            rows.append(dict(procedure=procedure, machine=label, point=p, nominal=r, bound_h0=h0_bound(r, phases) if phases else np.nan,
                             **d, ratio_to_nominal=d["rate"] / r, high_to_nominal=d["high"] / r,
                             hours_between_false=(d["hours"] / d["episodes"]) if d["episodes"] > 0 else np.inf))
    return pd.DataFrame(rows)


def theoretical_bound_table(calibrations: dict) -> pd.DataFrame:
    """For every machine of the calibration on all development and every point: the threshold c = 360 / (r L), the bound
    under H0*, the shortest mean time between two false alarms L (c - 1) windows, the mean capital A0 of the saved
    starting states and the start term A0 / (c - 1), the false alarms expected in excess per recording."""
    rows = []
    for m in MACHINES:
        c_m = calibrations[m]
        L = int(c_m.phases)
        A0 = c_m.states.mean(axis=(2, 3))
        for j, (p, r) in enumerate(zip(POINT_LABELS, NOMINAL_RATES)):
            c = float(c_m.thresholds[j])
            a = A0[:, j]
            rows.append(dict(machine=m, point=p, nominal=r, phases=L, threshold=c, bound_h0_per_hour=h0_bound(r, L),
                             min_arl_windows=L * (c - 1.0), min_arl_minutes=L * (c - 1.0) * 10 / 60, states=len(a),
                             A0_mean=float(a.mean()), A0_median=float(np.median(a)), A0_max=float(a.max()),
                             start_term_mean=float(a.mean() / (c - 1.0)), start_term_max=float(a.max() / (c - 1.0)),
                             calibration_rate=float(c_m.calibration_rate[j])))
    return pd.DataFrame(rows)


def starting_states(entry: Entry, data_folder: Path, phases: int = DEFAULT_PHASES, repetition: int = 0,
                    seeds: Sequence[int] = JUDGEMENT_SEEDS) -> pd.DataFrame:
    """The mean capital A0 of the starting state that the judgement of the betting at the theoretical threshold takes for
    every recording of every fold of one repetition and every seed (the same calibration, the same choice of the state)."""
    import struct
    import zlib
    from ros2_anomaly.alarms.betting import Betting
    data = BenchData(entry, data_folder, with_reference=False)
    ctx = data.context()
    rows = []
    for k in range(FOLDS):
        training, judged = data.view(repetition, k)
        m = Betting("theoretical", phases)
        m.fit([r.clean_view(m.uses_nodes, m.uses_reference) for r in training], ctx)
        for r in judged:
            st = m.calibrations[r.machine].states if r.machine in m.calibrations else None
            finite = r.scores[np.isfinite(r.scores)]
            for seed in seeds:
                if st is None or not len(finite):
                    a0 = np.full(len(POINT_LABELS), np.nan)
                else:
                    a0 = st[zlib.crc32(struct.pack("<dq", float(finite[0]), seed)) % len(st)].mean(axis=(1, 2))
                row = dict(fold=k, machine=r.machine, boot=r.boot, run=r.run, seed=seed,
                           clean_hours=float(r.clean.sum() * 10.0 / 3600.0))
                for i, p in enumerate(POINT_LABELS):
                    row[f"A0_{p}"] = float(a0[i])
                rows.append(row)
    return pd.DataFrame(rows)


def start_term_table(states: pd.DataFrame, bounds: pd.DataFrame, rates: pd.DataFrame, phases: int = DEFAULT_PHASES,
                     run_rank: Callable | None = None) -> pd.DataFrame:
    """The start term of the bound from the starting states actually used: the false alarms expected in excess (mean over
    the seeds of the sum of A0 / (c - 1)), per clean hour, next to the bound of a long recording and the realised rate.
    rates: rate_table of the judgement of the betting."""
    out = []
    R = rates.set_index(["machine", "point"])
    for m in list(MACHINES) + [ALL]:
        q = states if m == ALL else states[states.machine == m]
        first = q.groupby("run", sort=False).clean_hours.first()
        hours = float(first.loc[_order(first.index, run_rank)].sum())
        n_rec = int(q.run.nunique())
        for p, r in zip(POINT_LABELS, NOMINAL_RATES):
            c = 360.0 / (r * phases)
            extra = float(q.groupby("seed")[f"A0_{p}"].sum().mean() / (c - 1.0))
            b = bounds[bounds.point == p]
            if m != ALL:
                approx = float(b[b.machine == m].start_term_mean.iloc[0]) * n_rec
            else:
                approx = sum(float(b[b.machine == mm].start_term_mean.iloc[0]) * states[states.machine == mm].run.nunique()
                             for mm in MACHINES)
            long = h0_bound(r, phases)
            out.append(dict(machine=m, point=p, nominal=r, recordings=n_rec, hours=hours, bound_long_per_hour=long,
                            excess_false_expected=extra, start_term_per_hour=extra / hours, bound_with_start_per_hour=long + extra / hours,
                            start_term_per_hour_approximate=approx / hours, realised_per_hour=float(R.loc[(m, p), "rate"]),
                            A0_mean=float(q[f"A0_{p}"].mean()), A0_max=float(q[f"A0_{p}"].max())))
    return pd.DataFrame(out)


# ====================================================================== the ramps of the saturations
def theil_sen(y) -> float:
    y = np.asarray(y, float)
    i, j = np.triu_indices(len(y), 1)
    return float(np.median((y[j] - y[i]) / (j - i)))


def ramp_table(doc: dict, series: Callable, extended_betting: pd.DataFrame, extended_fixed: pd.DataFrame,
               run_rank: Callable | None = None) -> dict:
    """The saturations of the development boots and the injector: for every saturation of the bench file of the time to
    exhaustion, the machine series of the injected resource (series(run, machine) -> (cpu, mem) by window), the rise
    (duration, slope, shape), the increment per window against the spread of the reference, and the alarms of the
    betting and of the fixed thresholds at one false alarm per hour (lead, delay, lead over duration, caught, caught with
    the right process) seed by seed, with the time to the injector limit and to the full exhaustion predicted at the
    alarm. Returns the tables ramps, alarms, summary and bands."""
    from scipy.stats import spearmanr
    from ros2_anomaly.bench.s_S4_machine import L_TS, m2
    recs = [r for r in doc["recordings"].values() if r["run_type"] in SATURATION_TYPES and not r["long_clean"]]
    key = lambda x: (MACHINES.index(x["machine"]), _order([r["run"] for r in recs], run_rank).index(x["run"]))  # noqa: E731
    rows, checks, kept = [], [], {}
    for r in sorted(recs, key=key):
        run, m = r["run"], r["machine"]
        cpu, mem = series(run, m)
        n_w = len(cpu)
        mine = m2(cpu, mem, np.asarray(r["window"]))
        theirs = np.asarray(r["score_raw"], float)
        ok = np.isfinite(theirs)
        rel = np.abs(mine[ok] - theirs[ok]) / np.maximum(1e-12, np.abs(theirs[ok]))
        checks.append(dict(run=run, windows=int(ok.sum()), max_relative_difference=float(np.max(rel)) if ok.any() else np.nan,
                           bit_equal=bool(np.array_equal(mine[ok], theirs[ok]))))
        resource = "cpu" if "_cpu" in r["run_type"] else "mem"
        x = cpu if resource == "cpu" else mem
        t1w = 10.0 * np.arange(n_w) + 10.0
        a, tq, b = float(r["start_s"]), float(r["near_death_s"]), float(r["end_s"])
        rise = (t1w > a) & (t1w <= tq)
        prologue = (t1w <= a) & (np.arange(n_w) > 0)
        xs = x[rise]
        n = len(xs)
        ts = theil_sen(xs)
        A = np.c_[np.ones(n), np.arange(n, dtype=float)]
        coef, *_ = np.linalg.lstsq(A, xs, rcond=None)
        res = xs - A @ coef
        r2 = 1.0 - float(res @ res) / float(((xs - xs.mean()) ** 2).sum())
        h = n // 2
        ts1, ts2 = theil_sen(xs[:h]), theil_sen(xs[h:])
        xp = x[prologue]
        spread_level = 1.4826 * float(np.median(np.abs(xp - np.median(xp))))
        dx = np.diff(xp)
        spread_diff = 1.4826 * float(np.median(np.abs(dx - np.median(dx))))
        inc = abs(ts)
        i_r = np.flatnonzero(rise)
        rows.append(dict(run=run, machine=m, boot=r["boot"], run_type=r["run_type"], resource=resource,
                         form="shadow" if r["run_type"].endswith("_shadow") else "visible", start_s=a, t_near_death=tq, end_s=b,
                         rise_s=tq - a, rise_windows=n, start_level=float(np.median(x[max(0, i_r[0] - 3):i_r[0]])),
                         end_level=float(np.median(x[max(0, i_r[-1] - 2):i_r[-1] + 1])), slope_per_window=ts,
                         slope_per_second=ts / 10.0, slope_per_minute=6 * ts, r2_line=r2,
                         slope_second_over_first_half=ts2 / ts1 if ts1 != 0 else np.nan, spread_level=spread_level,
                         spread_differences=spread_diff, increment_over_spread_level=inc / spread_level if spread_level > 0 else np.inf,
                         increment_over_spread_differences=inc / spread_diff if spread_diff > 0 else np.inf,
                         slow_by_definition=bool(inc <= spread_level), prologue_windows=int(prologue.sum())))
        kept[run] = (cpu, mem, resource)
    R = pd.DataFrame(rows)
    E = pd.concat([extended_betting[extended_betting.run_type.isin(SATURATION_TYPES)].assign(procedure=BETTING),
                   extended_fixed[extended_fixed.run_type.isin(SATURATION_TYPES)].assign(procedure=FIXED)])
    alarms = []
    for e in E.itertuples():
        rr = R[R.run == e.run].iloc[0]
        D = rr.rise_s
        lead = e.lead_p1
        row = dict(procedure=e.procedure, repetition=e.repetition, run=e.run, machine=e.machine, resource=rr.resource, form=rr.form,
                   rise_s=D, lead_s=lead, delay_s=D - lead if np.isfinite(lead) else np.nan,
                   lead_over_rise=lead / D if np.isfinite(lead) else np.nan, caught=bool(e.caught_p1),
                   caught_right_process=bool(e.right_node_p1))
        if np.isfinite(lead):
            cpu, mem, res = kept[e.run]
            t = int(round((e.t_near_death - lead) / 10.0)) - 1
            lo = max(1, t - L_TS + 1)
            pc, pm = theil_sen(cpu[lo:t + 1]), theil_sen(mem[lo:t + 1])
            Lc, Lm = DEVICE_LIMITS[e.machine]
            if res == "cpu":
                to_limit = (Lc - cpu[t]) / pc * 10.0 if pc > 0 else np.inf
                to_full = (100.0 - cpu[t]) / pc * 10.0 if pc > 0 else np.inf
            else:
                to_limit = (mem[t] - Lm) / -pm * 10.0 if pm < 0 else np.inf
                to_full = mem[t] / -pm * 10.0 if pm < 0 else np.inf
            row.update(predicted_to_limit_s=to_limit, predicted_to_exhaustion_s=to_full,
                       predicted_to_limit_over_lead=to_limit / lead if lead > 0 else np.nan,
                       predicted_to_exhaustion_over_lead=to_full / lead if lead > 0 else np.nan)
        alarms.append(row)
    A = pd.DataFrame(alarms)
    agg = A.groupby(["procedure", "run"]).agg(mean_lead_s=("lead_s", "mean"), mean_delay_s=("delay_s", "mean"),
                                              mean_lead_over_rise=("lead_over_rise", "mean"), caught=("caught", "mean"),
                                              caught_right_process=("caught_right_process", "mean"),
                                              seeds_with_alarm=("lead_s", lambda v: int(np.isfinite(v).sum())),
                                              predicted_to_limit_over_lead=("predicted_to_limit_over_lead", "median"),
                                              predicted_to_exhaustion_over_lead=("predicted_to_exhaustion_over_lead", "median"))
    agg = agg.reset_index()
    for proc in (BETTING, FIXED):
        q = agg[agg.procedure == proc].set_index("run")
        for c in q.columns:
            if c != "procedure":
                R[f"{proc}_{c}"] = R.run.map(q[c])
    summary = []
    groups = [((m, res), q) for (m, res), q in R.groupby(["machine", "resource"], sort=False)]
    groups = sorted(groups, key=lambda g: (MACHINES.index(g[0][0]), g[0][1])) + [((ALL, ALL), R)]
    for (m, res), q in groups:
        row = dict(machine=m, resource=res, saturations=len(q))
        for c in ("rise_s", "slope_per_second", "slope_per_minute", "r2_line", "slope_second_over_first_half",
                  "increment_over_spread_level", "increment_over_spread_differences", "start_level", "end_level"):
            row[c + "_median"] = float(q[c].median())
            row[c + "_min"] = float(q[c].min())
            row[c + "_max"] = float(q[c].max())
        row["slow_by_definition"] = int(q.slow_by_definition.sum())
        for proc in (BETTING, FIXED):
            for c in ("mean_lead_s", "mean_delay_s", "mean_lead_over_rise"):
                row[f"{proc}_{c}_median"] = float(q[f"{proc}_{c}"].median())
            row[f"{proc}_caught"] = float(q[f"{proc}_caught"].sum())
            row[f"{proc}_caught_right_process"] = float(q[f"{proc}_caught_right_process"].sum())
            ok = q[f"{proc}_mean_lead_s"].notna()
            if ok.sum() >= 3:
                x, y = q.rise_s[ok].to_numpy(float), q[f"{proc}_mean_lead_s"][ok].to_numpy(float)
                row[f"{proc}_spearman_lead_rise"] = float(spearmanr(x, y).correlation)
                Am = np.c_[np.ones(len(x)), x]
                cf, *_ = np.linalg.lstsq(Am, y, rcond=None)
                rs = y - Am @ cf
                row[f"{proc}_r2_lead_on_rise"] = 1.0 - float(rs @ rs) / float(((y - y.mean()) ** 2).sum())
                row[f"{proc}_slope_lead_on_rise"] = float(cf[1])
                row[f"{proc}_variance_lead_min2"] = float(np.var(y / 60.0))
                row[f"{proc}_variance_rise_min2"] = float(np.var(x / 60.0))
                row[f"{proc}_variance_delay_min2"] = float(np.var((x - y) / 60.0))
        summary.append(row)
    S = pd.DataFrame(summary)
    bands = pd.cut(R.increment_over_spread_level, [0, 1, 3, 10, np.inf], labels=["<=1", "1-3", "3-10", ">10"], include_lowest=True)
    F = R.assign(band=bands).groupby("band", observed=False).agg(
        saturations=("run", "size"), caught_betting=(f"{BETTING}_caught", "sum"),
        caught_right_betting=(f"{BETTING}_caught_right_process", "sum"),
        median_delay_betting_s=(f"{BETTING}_mean_delay_s", "median"), caught_fixed=(f"{FIXED}_caught", "sum"),
        caught_right_fixed=(f"{FIXED}_caught_right_process", "sum")).reset_index()
    return dict(ramps=R, alarms=A, summary=S, bands=F, checks=pd.DataFrame(checks))


def bound_numbers(bounds: pd.DataFrame, rates: pd.DataFrame, ramps: dict, start: pd.DataFrame) -> dict:
    """The numbers of the paper on the bounds of the betting of the time to exhaustion."""
    def f(x, d=2):
        return f"{x:.{d}f}"
    point_words = {"p1over6": "Sixth", "p1over3": "Third", "p1": "One", "p6": "Six"}
    out = {}
    b = bounds[bounds.machine == "tiago"].set_index("point")
    out["BoundOne"] = f(b.loc["p1", "bound_h0_per_hour"])
    for proc, tag in ((BETTING, "Bet"), ("one_phase", "OnePhase")):
        q = rates[(rates.procedure == proc) & (rates.machine == ALL)].set_index("point")
        if not len(q):
            continue
        for p in POINT_LABELS:
            out[f"{tag}RateAll{point_words[p]}"] = f(q.loc[p, "rate"])
        out[f"{tag}Hours"] = f(q.loc["p1", "hours"], 1)
    S = ramps["summary"].set_index(["machine", "resource"])
    for m, word in (("tiago_pro", "Pro"), ("simulation", "Sim")):
        out[f"LeadRtwoMem{word}"] = f(S.loc[(m, "mem"), f"{BETTING}_r2_lead_on_rise"])
    out["LeadAll"] = f(S.loc[(ALL, ALL), f"{BETTING}_mean_lead_s_median"] / 60, 1)
    R = ramps["ramps"]
    mem, cpu = R[R.resource == "mem"], R[R.resource == "cpu"]
    out["NMem"] = str(len(mem))
    out["NCpuOthers"], out["NCpuTiago"] = str(len(cpu[cpu.machine != "tiago"])), str(len(cpu[cpu.machine == "tiago"]))
    out["WarnedCpuTiago"] = f(cpu[cpu.machine == "tiago"][f"{BETTING}_caught"].sum(), 2).rstrip("0").rstrip(".")
    out["StartTermOne"] = f(start.set_index(["machine", "point"]).loc[(ALL, "p1"), "start_term_per_hour"])
    return out


# ====================================================================== the held-out side
def held_out_betting(entry: Entry, development_folder: Path, road_doc: dict, groups: dict | None = None,
                     phases: int = DEFAULT_PHASES, seeds: Sequence[int] = JUDGEMENT_SEEDS, run_rank: Callable | None = None,
                     calibration_fold: int | None = None) -> dict:
    """One entry of the Slow Drift with the betting on a road of held-out recordings (a bench document in the format of
    the development bench files, recordings keyed by run): the betting at the theoretical threshold calibrated per machine
    on the clean windows of every development recording in the order of the runs, and the fixed thresholds of the rule of
    the entry fitted on the same recordings, next to it; with calibration_fold, both learn instead on the training
    recordings of that development fold (the check of the road on development data). Returns the per-recording and the
    extended tables of the two procedures (repetition = seed for the betting) and, for the measures at k, the statistic
    of the betting without the restart for every seed and run: {(seed, run): log of the mean capital per window}."""
    from ros2_anomaly.alarms.bench import make_recording
    from ros2_anomaly.reproduce.drift import calibrate_on_all_development, fixed_on, judge_road
    dev = BenchData(entry, development_folder)
    ctx = dev.context()
    rank = run_rank or (lambda x: x)
    if calibration_fold is None:
        every = {}
        for k in range(FOLDS):
            tr, ju = dev.view(dev.repetitions[0], k)
            for r in tr + ju:
                every[r.run] = r
        training = [every[r] for r in sorted(every, key=rank)]
        calibrations = calibrate_on_all_development(dev, phases, run_rank)
    else:
        training = dev.view(dev.repetitions[0], calibration_fold)[0]
        clean = [r.clean_view(False, False) for r in training]
        calibrations = {m: calibrate_machine([(p.boot, p.scores) for p in clean if p.machine == m and len(p.scores)], m, phases,
                                             "theoretical") for m in ctx.machines}
    fixed, rates = fixed_on(training, ctx)
    no_restart = no_restart_calibrations([r.clean_view(False, False) for r in training] if calibration_fold is not None else
                                         [r.clean_view(False, False) for r in sorted(training, key=lambda r: rank(r.run))],
                                         ctx.machines, phases)
    keys = sorted(road_doc["recordings"], key=lambda k: rank(road_doc["recordings"][k]["run"]))
    recs = [make_recording(("road", road_doc["recordings"][k]["run"]), road_doc["recordings"][k], entry, dev.attribution,
                           {road_doc["recordings"][k]["boot"]: road_doc["recordings"][k]["boot"]}) for k in keys]
    fold = -1 if calibration_fold is None else int(calibration_fold)
    R, E = judge_road(entry, recs, groups or {}, calibrations, seeds, fixed, rates, fold)
    statistic = {(int(s), r.run): betting_statistic(no_restart[r.machine], int(s), r.scores) for r in recs for s in seeds}
    return dict(per_recording=R, extended=E, statistic=statistic, calibrations=calibrations, fixed_rates=rates)


def road_from_development_fold(data: BenchData, fold: int, repetition: int | None = None) -> dict:
    """The judged recordings of one development fold as a road document (the check of the held-out code on development
    data: calibrated on the training recordings of the same fold, the road must give the development judgement)."""
    rep = data.repetitions[0] if repetition is None else repetition
    judged = data.view(rep, fold)[1]
    return dict(recordings={r.run: data.doc["recordings"][r.key] for r in judged})
