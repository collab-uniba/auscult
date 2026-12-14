"""The tables of the nested area of the shortlist rule, for the two rules over the machines.

For every fault class the nested area (nested.nested_shortlist_area) is taken with the harmonic mean of the areas of the
machines, the rule of the shortlist, and with the worst machine. Three tables come out:

nested.csv: every model, candidate or not, in its unit chosen inside the model on the other four folds, for the two
rules: the reported value, the nested value, how many distinct units the five folds chose, in how many folds the model
was in the shortlist.

nested_per_class.csv: for every class and rule, the mean of the five entries with names as reported and nested (with the
five chosen in every fold, or with the five models of the shortlist fixed), the same for the entry without names, the
folds that chose the same five models, and the nested value and the models of every place.

nested_entries.csv: for the shortlist of every class (the harmonic rule) and for three comparison rows (the best floor,
the best control other than the positional control, the positional control, in the order of the per-model table), the
harmonic area, the nested harmonic area, the nested area of every machine, the units chosen in the folds, and the unit,
area and nested area of the same model with the worst-machine rule.

Ties are broken in the order of the names of the launch: the pool takes the ranks of configurations and rules from the
order tables of configs/schema.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from ros2_anomaly.evaluation.area import MACHINES, JudgementTensors
from ros2_anomaly.evaluation.launch_extracts import read_csv
from ros2_anomaly.evaluation.nested import UnitPool, nested_shortlist_area
from ros2_anomaly.evaluation.shortlist import SHORTLIST_WITH_NAMES, per_model_table

FAULT_CLASSES = ("step", "broken_correlation", "slow_drift")
MACHINE_RULES = ("worst", "harmonic")             # the order of the rows of the tables
POSITIONAL_CONTROL = "positional_oracle"
FLOAT_FORMAT = "%.6f"


def entry_label(j: int) -> str:
    return f"shortlist, place {j + 1}" if j < SHORTLIST_WITH_NAMES else "shortlist, without names"


def frozen_order_key() -> Callable:
    """The tie-break of the pool: configuration, then rule, in the order of the launch names."""
    from ros2_anomaly.data import name_order
    conf, rule = name_order.ranks("configurations"), name_order.ranks("rules")
    return lambda c, r: conf[c] * (len(rule) + 1) + rule[r]


def class_tables(pool: UnitPool, per_model: pd.DataFrame, fault_class: str, shortlist: list | None = None,
                 stored_areas=None) -> tuple[list, list, list]:
    """The rows of the three tables for one fault class. per_model: the per-model table of the class (per_model_table),
    whose order gives the comparison rows; shortlist: the (configuration, rule) of the six entries, checked against the
    choice of the harmonic rule; stored_areas: the union areas stored with the tensors, checked against the pool."""
    if stored_areas is not None:
        d = float(np.nanmax(np.abs(pool.areas() - stored_areas)))
        assert d < 1e-12, d
    R = {rule: nested_shortlist_area(pool, rule) for rule in MACHINE_RULES}
    got = [(pool.units["configuration"][i], pool.units["rule"][i]) for i in R["harmonic"]["sel"]]
    if shortlist is not None:
        assert got == [tuple(x) for x in shortlist], (fault_class, got, shortlist)
    everyone, per_class, entries = [], [], []
    for rule in MACHINE_RULES:
        X = R[rule]
        p, pm = X["places"], X["per_model"]
        listed = [pool.units["model"][i] for i in X["sel"]]
        row = dict(fault_class=fault_class, machine_rule=rule,
                   mean_of_five_reported=float(np.mean([q["reported"] for q in p[:SHORTLIST_WITH_NAMES]])),
                   mean_of_five_nested_choice_of_five=float(np.mean([q["nested"] for q in p[:SHORTLIST_WITH_NAMES]])),
                   mean_of_five_nested_fixed_models=float(np.mean([pm[m]["nested"] for m in listed[:SHORTLIST_WITH_NAMES]])),
                   without_names_reported=p[SHORTLIST_WITH_NAMES]["reported"], without_names_nested_choice=p[SHORTLIST_WITH_NAMES]["nested"],
                   without_names_nested_fixed_model=pm[listed[SHORTLIST_WITH_NAMES]]["nested"],
                   folds_with_the_same_five=X["same_five_in_folds"])
        row.update({f"place{j + 1}_nested": p[j]["nested"] for j in range(SHORTLIST_WITH_NAMES)})
        row.update({f"place{j + 1}_models_in_folds": ";".join(p[j]["models_in_folds"]) for j in range(len(p))})
        per_class.append(row)
        for q in pm.values():
            everyone.append({k: q[k] for k in ("model", "role", "configuration", "rule", "reported", "nested", "distinct_units", "in_list_in_folds")})
            everyone[-1] = dict(fault_class=fault_class, machine_rule=rule, **everyone[-1])
    harmonic, worst = R["harmonic"]["per_model"], R["worst"]["per_model"]
    others = per_model[per_model["role"] != "candidate"]
    rows = [(entry_label(j), pool.units["model"][i]) for j, i in enumerate(R["harmonic"]["sel"])]
    rows += [("best floor", others[others["role"] == "floor"].iloc[0]["model"]),
             ("best control", others[(others["role"] == "control") & (others["model"] != POSITIONAL_CONTROL)].iloc[0]["model"]),
             ("positional control", POSITIONAL_CONTROL)]
    for label, model in rows:
        n, o = harmonic[model], worst.get(model)
        r = dict(fault_class=fault_class, entry=label, model=model, configuration=n["configuration"], rule=n["rule"],
                 area_harmonic=n["reported"], nested_area_harmonic=n["nested"], distinct_units_in_folds=n["distinct_units"],
                 in_list_in_folds=n["in_list_in_folds"] if label.startswith("shortlist") else np.nan)
        r.update({f"nested_{m}": n[f"nested_{m}"] for m in MACHINES})
        r.update(units_in_folds=n["units_in_folds"], worst_rule_unit=f"{o['configuration']}|{o['rule']}" if o else "",
                 worst_rule_area=o["reported"] if o else np.nan, worst_rule_nested=o["nested"] if o else np.nan)
        entries.append(r)
    return everyone, per_class, entries


def write_tables(rows: tuple[list, list, list], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    everyone, per_class, entries = rows
    pd.DataFrame(everyone).to_csv(out / "nested.csv", index=False, float_format=FLOAT_FORMAT)
    pd.DataFrame(per_class).to_csv(out / "nested_per_class.csv", index=False, float_format=FLOAT_FORMAT)
    pd.DataFrame(entries).to_csv(out / "nested_entries.csv", index=False, float_format=FLOAT_FORMAT)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tensors", type=Path, required=True, help="folder of tensors_<class>.npz")
    ap.add_argument("--units", type=Path, required=True, help="folder of verified_units_<class>.csv.gz and area_per_fold_<class>.csv.gz")
    ap.add_argument("--all-units", type=Path, required=True, help="folder of units_<class>.csv.gz (every unit with its measures)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--alphabetical", action="store_true", help="break the ties by the public names (a check only)")
    a = ap.parse_args(argv)
    key = None if a.alphabetical else frozen_order_key()
    rows = ([], [], [])
    for fc in FAULT_CLASSES:
        t = JudgementTensors.load(a.tensors / f"tensors_{fc}.npz")
        units = read_csv(a.units / f"verified_units_{fc}.csv.gz")[["configuration", "rule", "model", "role"]]
        all_units = read_csv(a.all_units / f"units_{fc}.csv.gz")
        pool = UnitPool.from_tables(t, units, all_units, sort_key=key)
        per_model = per_model_table(all_units, read_csv(a.units / f"area_per_fold_{fc}.csv.gz"), sort_key=key)
        stored = np.load(a.tensors / f"tensors_{fc}.npz")["A"]
        for acc, new in zip(rows, class_tables(pool, per_model, fc, stored_areas=stored)):
            acc.extend(new)
    write_tables(rows, a.out)


if __name__ == "__main__":
    main()
