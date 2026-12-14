"""Nested choices: a variant chosen inside the training folds, and the nested area of the shortlist rule.

The variant of a threshold method is chosen for every judged fold by leaving out in turn each training fold, fitting
on the others and judging it: with the clean criterion (no labels) the variant whose realised false-episode rate on the
clean rows stays closest to the nominal one wins, with the area criterion (labels of the training folds) the best area.

The nested area of the shortlist rule: for every fold k left out, the unit of every model and the shortlist are chosen
on the other four folds with the same rule and tie-breaks, the chosen unit is judged on fold k, and the five folds left
out are summed into an area per machine on their union, then the rule over the machines. A pool of units holds what
the choice needs: the judgement counts of every unit, their roles, the «same detector» flags and the names, with the
order of the names given by an explicit sort key.
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
import pandas as pd

from ros2_anomaly.evaluation.area import (MACHINES, N_FOLDS, JudgementTensors, harmonic_mean, harmonic_rows, left_out_union_area,
                                          log_area)
from ros2_anomaly.evaluation.episodes import per_machine
from ros2_anomaly.evaluation.operating_points import NOMINAL_RATES, POINT_LABELS
from ros2_anomaly.evaluation.shortlist import SHORTLIST_WITH_NAMES, SHORTLIST_WITHOUT_NAMES, WITHOUT_NAMES_PREFIXES, base_configuration


# ------------------------------------------------------------------ the variant of a method, chosen inside the training folds
def criterion_area(table: pd.DataFrame) -> float:
    """With the labels of the training folds: the harmonic mean of the areas of the machines (reported apart)."""
    M = per_machine(table) if table.event.any() else pd.DataFrame()
    return harmonic_mean(M.area) if len(M) else 0.0


def criterion_clean(table: pd.DataFrame) -> float:
    """Without labels: minus the mean distance on a log scale between the realised and the nominal rate of false
    episodes on the clean rows of the inner folds, over the machines and the four points (zero episodes count as half
    an episode)."""
    err = []
    for m, g in table.groupby("machine"):
        nrep = g.repetition.nunique()
        hours = g.clean_hours.sum() / nrep
        for p, nom in zip(POINT_LABELS, NOMINAL_RATES):
            x = max(g[f"episodes_{p}"].sum() / nrep, 0.5) / hours
            err.append(abs(np.log(x / nom)))
    return -float(np.mean(err))


CRITERIA = {"clean": criterion_clean, "area": criterion_area}


def nested_choice(variants: Sequence[dict], train: Sequence, fold_of: Callable, fit_and_judge: Callable, criterion: str = "clean"):
    """The variant for one judged fold: for every variant, every training fold t is judged by fit_and_judge(variant,
    fit_on, judged, t) (the per-recording rows of the recordings of fold t, fitted on the others); the variant with the
    best criterion wins (the first one on a tie). Returns (index of the chosen variant, values)."""
    values = []
    for par in variants:
        rows = []
        for t in sorted({fold_of(r) for r in train}):
            fit_on = [r for r in train if fold_of(r) != t]
            judged = [r for r in train if fold_of(r) == t]
            rows += fit_and_judge(par, fit_on, judged, t)
        values.append(CRITERIA[criterion](pd.DataFrame(rows)))
    return int(np.argmax(values)), values


# ------------------------------------------------------------------ the pool of units of a fault class
def aggregate(values, rule: str) -> float:
    """The areas of a vector of machines (no NaN) under the rule: «worst» the minimum, «harmonic» the harmonic mean."""
    v = np.asarray(values, float)
    return float(v.min()) if rule == "worst" else harmonic_mean(v)


class UnitPool:
    """The units of one fault class with their judgement counts.

    units: one row per unit with model, configuration, rule and role; P, E, O (units, machines, folds, points) and G
    (units, machines, folds) as JudgementTensors.counts(); candidate, without_names, two_robots: one boolean per unit;
    same_per_model and same_per_unit: the «same detector» flags of the two definitions (per model, or per unit for the
    units that are not candidates); sort_key: maps (configuration, rule) to the rank that breaks the ties by name (by
    default the alphabetical order of configuration, then rule)."""

    def __init__(self, units: pd.DataFrame, P, G, E, O, candidate, without_names, two_robots, same_per_model, same_per_unit=None,
                 sort_key: Callable | None = None):
        self.units = units.reset_index(drop=True)
        self.P, self.G, self.E, self.O = P, G, E, O
        self.candidate = np.asarray(candidate, bool)
        self.without_names = np.asarray(without_names, bool)
        self.two_robots = np.asarray(two_robots, bool)
        self.same_per_model = np.asarray(same_per_model, bool)
        self.same_per_unit = self.same_per_model if same_per_unit is None else np.asarray(same_per_unit, bool)
        self.model_codes, self.model_names = pd.factorize(self.units["model"])
        conf, rule = self.units["configuration"].astype(str).to_numpy(), self.units["rule"].astype(str).to_numpy()
        self.name_rank = np.empty(len(self.units))
        if sort_key is None:
            self.name_rank[np.lexsort((rule, conf))] = np.arange(len(self.units))
        else:
            self.name_rank[:] = [sort_key(c, r) for c, r in zip(conf, rule)]

    @classmethod
    def from_tables(cls, tensors: JudgementTensors, units: pd.DataFrame, all_units: pd.DataFrame, sort_key: Callable | None = None) -> "UnitPool":
        """The pool of the judgement tensors: `units` gives configuration, rule, model and role of every unit in the
        order of the tensors; `all_units` is the unit table of the class (model, without_names, configuration, rule,
        training, the three areas), from which come the roles and the two definitions of «same detector»."""
        P, G, E, O = tensors.counts()
        cols = ["model", "role", "without_names", "configuration", "rule", "training", "area_tiago", "area_tiago_pro", "area_simulation", "area_mean"]
        tu = all_units[cols]
        un = units.merge(tu, on=["configuration", "rule"], how="left", validate="1:1", suffixes=("", "_table"))
        assert (un["model"] == un["model_table"]).all()
        cand = (un["role"] == "candidate").to_numpy()
        conf = un["configuration"].astype(str)
        two = conf.str.endswith("@two_robots").to_numpy()
        sn = un["without_names"].astype(bool).to_numpy() if "without_names" in un else un["model"].str.startswith(WITHOUT_NAMES_PREFIXES).to_numpy()
        pool = cls(un, P, G, E, O, cand, sn, two, np.zeros(len(un), bool), sort_key=sort_key)
        A0 = pool.areas()
        base = base_configuration(conf).to_numpy()
        reg = un["rule"].astype(str).to_numpy()
        where = {(a, b): i for i, (a, b) in enumerate(zip(conf, reg))}
        per_unit = np.zeros(len(un), bool)
        for i in np.where(two)[0]:
            j = where.get((base[i], reg[i]))
            per_unit[i] = j is not None and bool(np.all(np.abs(A0[i, :2] - A0[j, :2]) < 1e-9))
        w = tu.assign(base=base_configuration(tu["configuration"]))
        w = w[w["training"].isin(["single_machine", "two_robots"])].pivot_table(index=["model", "base", "rule"], columns="training",
                                                                              values=["area_tiago", "area_tiago_pro"], aggfunc="first")
        ok = w.notna().all(axis=1)
        same = (((w[("area_tiago", "two_robots")] - w[("area_tiago", "single_machine")]).abs() < 1e-9)
                & ((w[("area_tiago_pro", "two_robots")] - w[("area_tiago_pro", "single_machine")]).abs() < 1e-9) & ok)
        per_model = same.groupby(level="model").all()
        pool.same_per_model = un["model"].map(per_model).fillna(False).astype(bool).to_numpy()
        pool.same_per_unit = np.where(cand, pool.same_per_model, per_unit)      # candidates per model, the others per unit
        pool.same_only_per_unit = per_unit
        return pool

    def areas(self, Wh=None, We=None, P=None, G=None) -> np.ndarray:
        """(units, machines): area of every machine on the union of the folds weighted by Wh (catches) and We (false
        episodes), machines x folds, all ones by default."""
        if P is None:
            Wh = np.ones((len(MACHINES), N_FOLDS)) if Wh is None else Wh
            P = np.einsum("umfp,mf->ump", self.P, Wh)
            G = np.einsum("umf,mf->um", self.G, Wh)
        We = np.ones((len(MACHINES), N_FOLDS)) if We is None else We
        E = np.einsum("umfp,mf->ump", self.E, We)
        O = np.einsum("umfp,mf->ump", self.O, We)
        with np.errstate(all="ignore"):
            y = P / G[..., None]
            x = E / O
        A = log_area(x, y)
        A[(G <= 0)] = np.nan
        return A

    def value(self, A, rule: str = "harmonic", candidates_only: bool = True, same: str = "per_model") -> np.ndarray:
        """The value of every unit: the units of the two robots on the two robots (NaN for the same detector), the
        others on the three machines (NaN if one is missing); rule «worst» (minimum) or «harmonic»."""
        st = self.same_per_model if same == "per_model" else self.same_per_unit
        if rule == "worst":
            rob = np.min(A[:, :2], 1)
            with np.errstate(all="ignore"):
                three = np.where(np.isnan(A).any(1), np.nan, A.min(1))
        else:
            rob = harmonic_rows(A[:, :2])
            three = harmonic_rows(A)
        v = np.where(self.two_robots, np.where(st, np.nan, rob), three)
        if candidates_only:
            v = np.where(self.candidate, v, np.nan)
        return v

    def select(self, v, A):
        """The best unit of every model by value, ties to the larger arithmetic mean of the areas and then to the sort key;
        returns (units with names, units without names), each in order of value."""
        mean = np.nanmean(A, 1)
        idx = np.where(np.isfinite(v))[0]
        o = np.lexsort((self.name_rank[idx], -np.nan_to_num(mean[idx], nan=-1), -v[idx]))
        idx = idx[o]
        _, first = np.unique(self.model_codes[idx], return_index=True)
        best = idx[np.sort(first)]
        return best[~self.without_names[best]], best[self.without_names[best]]

    def best_of_model(self, v, A, model_code: int):
        idx = np.where(np.isfinite(v) & (self.model_codes == model_code))[0]
        if not len(idx):
            return None
        mean = np.nanmean(A, 1)
        o = np.lexsort((self.name_rank[idx], -np.nan_to_num(mean[idx], nan=-1), -v[idx]))
        return int(idx[o[0]])

    def left_out(self, unit_per_fold) -> np.ndarray:
        """Area per machine on the union of the folds left out: in fold k the unit unit_per_fold[k] counts."""
        return left_out_union_area(self.P, self.G, self.E, self.O, unit_per_fold)

    def unit_name(self, u: int) -> str:
        return f"{self.units['configuration'][u]}|{self.units['rule'][u]}"


def nested_value(pool: UnitPool, a, units_per_fold, rule: str, per_place: bool = False) -> float:
    """The rule over the machines for the area on the union of the folds left out: all units of the two robots -> the
    two robots; all on three machines -> the three (NaN if one is missing); mixed -> the machines with an area (per
    place: the three, NaN if one is missing)."""
    rob = [bool(pool.two_robots[u]) for u in units_per_fold]
    if all(rob):
        return aggregate(a[:2], rule)
    if not any(rob) or per_place:
        return float("nan") if np.isnan(a).any() else aggregate(a, rule)
    return aggregate(a[np.isfinite(a)], rule)


def nested_shortlist_area(pool: UnitPool, rule: str = "harmonic", admitted=None, admitted_per_fold=None,
                          n_with: int = SHORTLIST_WITH_NAMES, n_without: int = SHORTLIST_WITHOUT_NAMES, unit_name: Callable | None = None) -> dict:
    """The nested area of the shortlist rule. admitted (units,) and admitted_per_fold (folds, units) are true by default;
    before every choice the value of a unit that is not admitted becomes NaN. Returns the shortlist chosen on all the
    folds (sel, with_names, without_names, A, v, vt), the nested area per place of the list and per model (every model,
    candidate or not, in its unit chosen inside the model on the other four folds), and in how many folds the five
    with names are the same models."""
    U = len(pool.units)
    admitted = np.ones(U, bool) if admitted is None else np.asarray(admitted, bool)
    admitted_per_fold = np.ones((N_FOLDS, U), bool) if admitted_per_fold is None else np.asarray(admitted_per_fold, bool)
    name = unit_name or pool.unit_name
    same = "per_model" if rule == "harmonic" else "per_unit"
    A = pool.areas()
    v = np.where(admitted, pool.value(A, rule), np.nan)
    with_n, without_n = pool.select(v, A)
    sel = list(with_n[:n_with]) + list(without_n[:n_without])
    choices, Ak = [], []
    for k in range(N_FOLDS):
        W = np.ones((len(MACHINES), N_FOLDS))
        W[:, k] = 0
        a = pool.areas(W, W)
        choices.append(pool.select(np.where(admitted_per_fold[k], pool.value(a, rule), np.nan), a))
        Ak.append((np.where(admitted_per_fold[k], pool.value(a, rule, candidates_only=False, same=same), np.nan), a))
    places = []
    for j in range(n_with + n_without):
        us = [s[0][j] for s in choices] if j < n_with else [s[1][j - n_with] for s in choices]
        a = pool.left_out(us)
        places.append(dict(place=j + 1 if j < n_with else "without names", reported=float(v[sel[j]]),
                           nested=nested_value(pool, a, us, rule, per_place=True),
                           models_in_folds=[pool.model_names[pool.model_codes[u]] for u in us], units_in_folds=[name(u) for u in us]))
    vt = np.where(admitted, pool.value(A, rule, candidates_only=False, same=same), np.nan)
    per_model = {}
    for mc, model in enumerate(pool.model_names):
        u0 = pool.best_of_model(vt, A, mc)
        if u0 is None:
            continue
        us = [pool.best_of_model(vk, ak, mc) for vk, ak in Ak]
        if None in us:
            continue
        a = pool.left_out(us)
        row = dict(model=model, role=pool.units["role"][u0], configuration=pool.units["configuration"][u0], rule=pool.units["rule"][u0],
                   index=int(u0), reported=float(vt[u0]), nested=nested_value(pool, a, us, rule), distinct_units=len(set(us)),
                   units_in_folds=";".join(name(u) for u in us))
        for i, m in enumerate(MACHINES):
            row[f"nested_{m}"] = float(a[i])
        for i, m in enumerate(MACHINES):
            row[f"reported_{m}"] = float(A[u0, i])
        row["in_list_in_folds"] = int(sum((mc in set(pool.model_codes[s[0][:n_with]])) or (mc == pool.model_codes[s[1][0]]) for s in choices))
        per_model[model] = row
    five = [pool.model_codes[u] for u in sel[:n_with]]
    same_five = sum(set(pool.model_codes[s[0][:n_with]]) == set(five) for s in choices)
    return dict(sel=sel, with_names=with_n, without_names=without_n, A=A, v=v, vt=vt, places=places, per_model=per_model,
                same_five_in_folds=int(same_five))
