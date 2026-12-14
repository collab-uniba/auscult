"""The tables of every measure for every unit of a fault class, and the per-model table with the worst-machine rule.

The units table joins, for every unit (configuration and rule), the areas, catches and false alarms of the verified
units (verified_units.py) with the measures at k (measures_at_k.all_units): raw, calibrated and corrected for chance,
over the union of the folds, fold by fold and per machine. The per-model table keeps one unit per model: the one with
the largest area on its worst judged machine, where a model fitted on the recording does not count under the training
of the two robots (there it is the same detector); ties go to the larger mean of the three areas, then to configuration
and rule in the order of the launch. Candidates come first in that order, then the other roles.

Rows follow the order of the names of the launch: roles in ROLE_ORDER, and models, configurations and rules by the sort
keys given (alphabetical when none is given).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from ros2_anomaly.evaluation.area import MACHINES
from ros2_anomaly.evaluation.launch_extracts import read_csv
from ros2_anomaly.evaluation.operating_points import POINT_LABELS
from ros2_anomaly.evaluation.shortlist import base_configuration, training_of, without_names

ROLE_ORDER = ("candidate", "control", "null", "floor")      # the order of the names the launch wrote for the four roles
AREAS = [f"area_{m}" for m in MACHINES]
MEASURES = ("auf1", "aup", "aur")
# measures at k over the union of the folds: name in the measures table -> name in the units table
_K = {"auf1_at_k": "auf1_at_k", "aup_at_k": "aup_at_k", "aur_at_k": "aur_at_k", "skill": "skill",
      "auf1_fold_mean": "auf1_at_k_fold_mean", "auf1_fold_std1": "auf1_at_k_fold_std",
      "aup_fold_mean": "aup_at_k_fold_mean", "aup_fold_std1": "aup_at_k_fold_std",
      "aur_fold_mean": "aur_at_k_fold_mean", "aur_fold_std1": "aur_at_k_fold_std",
      "skill_fold_mean": "skill_fold_mean", "skill_fold_std1": "skill_fold_std",
      "auf1_fold_n": "k_fold_valid", "transform": "transform_at_k", "best_of_three": "best_of_three"}
_K_MACHINE = {"auf1": "auf1_at_k", "aup": "aup_at_k", "aur": "aur_at_k", "skill": "skill", "P": "k_positives", "N": "k_negatives"}
# calibrated and corrected measures: prefix in the measures table -> name in the units table
_CAL = {"auf1_calibrated": "auf1_at_k_calibrated", "aup_calibrated": "aup_at_k_calibrated", "aur_calibrated": "aur_at_k_calibrated",
        "auf1_corrected": "auf1_at_k_corrected", "aup_corrected": "aup_at_k_corrected", "aur_corrected": "aur_at_k_corrected"}
_UNION = {"auf1_calibrated": "auf1_at_k_calibrated", "aup_calibrated": "aup_at_k_calibrated", "aur_calibrated": "aur_at_k_calibrated",
          "auf1_corrected": "auf1_at_k_corrected", "aup_corrected": "aup_at_k_corrected", "aur_corrected": "aur_at_k_corrected"}
UNITS_EXPECTED = {"step": 3786, "broken_correlation": 3786, "slow_drift": 3762}   # candidate units of the launch per class


def _role_rank(role: pd.Series) -> pd.Series:
    return role.map({r: i for i, r in enumerate(ROLE_ORDER)})


def _sort(d: pd.DataFrame, by: list, ascending, keys: dict) -> pd.DataFrame:
    """sort_values with the order of the launch for the name columns that have a key."""
    def key(s):
        f = keys.get(s.name)
        return s.map(f) if f is not None else s
    return d.sort_values(by, ascending=ascending, key=key)


def _order_keys(model_key, configuration_key, rule_key) -> dict:
    keys = {"role": {r: i for i, r in enumerate(ROLE_ORDER)}.__getitem__}
    for name, k in (("model", model_key), ("configuration", configuration_key), ("rule", rule_key)):
        if k is not None:
            keys[name] = k
    return keys


def units_table(units: pd.DataFrame, measures: pd.DataFrame, fault_class: str, model_key: Callable | None = None,
                configuration_key: Callable | None = None, rule_key: Callable | None = None) -> pd.DataFrame:
    """Every unit of a class with every measure.

    units: the verified units of the class (verified_units.unit_tables); measures: the measures at k of every unit of
    the launch (measures_at_k.all_units, column fault_class), raw, calibrated and corrected."""
    u = units.copy()
    u["training"] = training_of(u.configuration)
    u["without_names"] = without_names(u.drop(columns=[c for c in ("without_names",) if c in u]))
    judged = np.where(u.training == "two_robots", 2, 3)
    u["judged_machines"] = judged
    assert (u.n_machines == judged).all(), fault_class
    u["area_worst_machine"] = u[AREAS].min(axis=1)            # over the judged machines
    u["area_mean"] = u[AREAS].mean(axis=1)                     # over the judged machines
    b = measures[measures.fault_class == fault_class].drop(columns=["fault_class"])
    k = b.rename(columns=_K)
    k = k.rename(columns={f"{q}_{m}": f"{n}_{m}" for m in MACHINES for q, n in _K_MACHINE.items()})
    kcol = list(_K.values())
    kmac = [f"{_K_MACHINE[q]}_{m}" for m in MACHINES for q in _K_MACHINE]
    assert len(k) == len(u), (fault_class, len(k), len(u))
    t = u.merge(k[["configuration", "rule"] + kcol + kmac], on=["configuration", "rule"], validate="1:1")
    cc = b.copy()
    ccol, cmac = [], []
    for q, nq in _CAL.items():
        for x, nx in ((_UNION[q], nq), (f"{q}_fold_mean", f"{nq}_fold_mean"), (f"{q}_fold_std1", f"{nq}_fold_std")):
            cc[nx] = cc[x]
            ccol.append(nx)
        for m in MACHINES:
            for x, nx in ((f"{q}_{m}", f"{nq}_{m}"), (f"{q}_fold_mean_{m}", f"{nq}_fold_mean_{m}"),
                          (f"{q}_fold_std1_{m}", f"{nq}_fold_std_{m}")):
                cc[nx] = cc[x]
                cmac.append(nx)
    t = t.merge(cc[["configuration", "rule", "transform"] + ccol + cmac], on=["configuration", "rule"], validate="1:1")
    assert (t["transform"] == t["transform_at_k"]).all()
    t = t.drop(columns="transform")
    assert (t.auf1_at_k_corrected - t.skill).abs().max() < 1e-9 and (t.auf1_at_k_corrected_fold_std - t.skill_fold_std).abs().max() < 1e-9
    t["faults_k"] = t[[f"k_positives_{m}" for m in MACHINES]].sum(axis=1)     # faults in the lists of the judged machines
    ccol.append("faults_k")
    t = t.rename(columns={f"attributed_catches_{p}_{m}": f"caught_right_node_{p}_{m}" for p in POINT_LABELS for m in MACHINES})
    t = t.rename(columns={f"median_delay_p1over3_{m}": f"median_delay_s_p1over3_{m}" for m in MACHINES})
    t = t.rename(columns={"area_fold_std1": "area_fold_std", "area_fold_n_folds": "area_fold_valid"})
    columns = (["model", "role", "without_names", "configuration", "rule", "training", "judged_machines"] + AREAS
               + ["area_worst_machine", "area_mean", "area_fold_mean", "area_fold_std", "area_fold_valid"]
               + [f"faults_{m}" for m in MACHINES]
               + [f"{q}_{p}_{m}" for p in POINT_LABELS for m in MACHINES for q in ("caught_right_node", "false_alarms_per_hour")]
               + kcol + [f"{n}_{m}" for m in MACHINES for n in _K_MACHINE.values()]
               + ccol + cmac + [f"vus_pr_{m}" for m in MACHINES] + [f"median_delay_s_p1over3_{m}" for m in MACHINES])
    keys = _order_keys(model_key, configuration_key, rule_key)
    t = _sort(t[columns], ["role", "model", "configuration", "rule"], True, keys).reset_index(drop=True)
    assert t.columns.is_unique, [c for c in t.columns if list(t.columns).count(c) > 1]
    return t


def per_model_worst_machine(t: pd.DataFrame, model_key: Callable | None = None, configuration_key: Callable | None = None,
                            rule_key: Callable | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One row per model, in its unit with the largest area on the worst judged machine (place: rank of the candidates),
    and per model whether every unit under the two robots has the areas of the same unit without training (all) or at
    least one has (any)."""
    keys = _order_keys(model_key, configuration_key, rule_key)
    t = t.copy()
    t["_training"] = training_of(t.configuration)
    t["_base"] = base_configuration(t.configuration)
    wv = t.pivot_table(index=["model", "_base", "rule"], columns="_training", values=["area_tiago", "area_tiago_pro"], aggfunc="first")
    same = ((wv[("area_tiago", "two_robots")] - wv[("area_tiago", "single_machine")]).abs() < 1e-9) & \
           ((wv[("area_tiago_pro", "two_robots")] - wv[("area_tiago_pro", "single_machine")]).abs() < 1e-9)
    per_model = same.groupby(level="model").agg(["all", "any"])
    t["adapted_on_run"] = t.model.map(per_model["all"]).fillna(False).astype(bool)
    t["_value"] = np.where(t["_training"] == "two_robots", np.where(t.adapted_on_run, np.nan, t.area_worst_machine),
                           t.area_worst_machine)
    t["_mean3"] = t[AREAS].mean(axis=1)
    s = t.dropna(subset=["_value"])
    s = _sort(s, ["_value", "_mean3", "configuration", "rule"], [False, False, True, True], keys)
    m = s.groupby("model", sort=False).head(1).copy()
    mc = m[m.role == "candidate"].reset_index(drop=True)
    mc["place"] = np.arange(1, len(mc) + 1)
    ma = _sort(m[m.role != "candidate"], ["role", "model"], True, keys)
    ma["place"] = np.nan
    pm = pd.concat([mc, ma], ignore_index=True)
    columns = [c for c in t.columns if not c.startswith("_") and c != "adapted_on_run"]
    return pm[["place"] + columns + ["adapted_on_run"]], per_model


def notes(t: pd.DataFrame, pm: pd.DataFrame, per_model: pd.DataFrame, fault_class: str, verified: pd.DataFrame,
          first_study: pd.DataFrame | None = None) -> dict:
    """The checks of a class: the areas against the verified units and, when given, against the units of the first
    implementation of the area (first_study), the counts of units, roles and models."""
    w = t.merge(verified[["configuration", "rule"] + AREAS], on=["configuration", "rule"], suffixes=("", "_v"))
    dmax = max(float(np.nanmax((w[x] - w[x + "_v"]).abs())) for x in AREAS)
    assert len(w) == len(t) and dmax < 1e-6
    for x in AREAS:
        assert (w[x].isna() == w[x + "_v"].isna()).all()
    cand = t[t.role == "candidate"]
    counts = cand.training.value_counts().to_dict()
    assert len(cand) == UNITS_EXPECTED[fault_class] and set(counts.values()) == {UNITS_EXPECTED[fault_class] // 3}, (fault_class, counts)
    out = dict(all_units=len(t), candidate_units=len(cand), per_training=counts, roles=t.role.value_counts().to_dict(),
               models=int(pm.shape[0]), candidate_models=int((pm.role == "candidate").sum()),
               max_area_difference_from_verified=dmax)
    if first_study is not None:
        w2 = t.merge(first_study[["configuration", "rule"] + AREAS], on=["configuration", "rule"], suffixes=("", "_p"))
        out["max_area_difference_from_first_study"] = max(float(np.nanmax((w2[x] - w2[x + "_p"]).abs())) for x in AREAS)
        out["units_with_first_study"] = len(w2)
    out["columns_with_missing_values"] = {x: int(t[x].isna().sum()) for x in t.columns if t[x].isna().any()}
    mc = pm[pm.role == "candidate"]
    out["candidates_adapted_on_run"] = int(per_model.loc[per_model.index.isin(mc.model), "all"].sum())
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="the tables of every measure for every unit, and the per-model table")
    ap.add_argument("--verified-units", required=True, help="folder of verified_units_<class>.csv.gz")
    ap.add_argument("--measures", required=True, help="the measures at k of every unit (CSV, measures_at_k.all_units)")
    ap.add_argument("--first-study", default=None, help="folder of units_<class>.csv.gz of the first implementation of the area")
    ap.add_argument("--out", required=True)
    ap.add_argument("--launch-order", action="store_true",
                    help="order models, configurations and rules as the launch did (configs/schema/order_*.tsv)")
    a = ap.parse_args(argv)
    keys = {}
    if a.launch_order:
        from ros2_anomaly.data import name_order
        keys = dict(model_key=name_order.sort_key("models"), configuration_key=name_order.sort_key("configurations"),
                    rule_key=name_order.sort_key("rules"))
    measures = read_csv(a.measures)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    all_notes = {}
    for fc in ("step", "broken_correlation", "slow_drift"):
        verified = read_csv(Path(a.verified_units) / f"verified_units_{fc}.csv.gz")
        t = units_table(verified, measures, fc, **keys)
        t.to_csv(out / f"units_{fc}.csv.gz", index=False)
        pm, per_model = per_model_worst_machine(t, **keys)
        pm.to_csv(out / f"per_model_{fc}.csv", index=False)
        first = read_csv(Path(a.first_study) / f"units_{fc}.csv.gz") if a.first_study else None
        all_notes[fc] = notes(t, pm, per_model, fc, verified, first)
    (out / "notes.json").write_text(json.dumps(all_notes, indent=1, default=str) + "\n")


if __name__ == "__main__":
    main()
