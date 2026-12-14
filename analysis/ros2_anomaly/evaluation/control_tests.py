"""The control tests of the shortlists: the entries judged in another way than the reported one.

rebasing_and_tail_areas judges the entries of the step and of the broken correlation without the rebasing of the
scores (on the judgement tables of the launch), and every entry with the windows after the fault counted as clean hours
with their false episodes (the tail). catches_by_target counts the catches with the right node of every entry by the
target of the injection (the dummy node or the real node of the stack, the visible or the shadow shape of a saturation),
with the area of every machine on the faults of that target. control_test_table and catches_by_target_table put the
tests side by side in the tables of the paper.

second_protocol_areas judges the entries of the shortlists under the second reference protocol of the launch: the same
units, with the thresholds and the judgement tables that the launch wrote for that protocol, read through the same
extracts of the outer scheme and with the same definition of a catch as the reported area (verified_units). For every
entry it gives the area of every machine the entry is judged on (the two robots for a configuration trained on them,
the three machines otherwise) and their harmonic mean.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from ros2_anomaly.evaluation.area import MACHINES, harmonic_mean
from ros2_anomaly.evaluation.intervals import clopper_pearson
from ros2_anomaly.evaluation.operating_points import POINT_LABELS
from ros2_anomaly.evaluation.launch_extracts import read_csv
from ros2_anomaly.evaluation.verified_units import FAULT_CLASSES, counted_runs, text_judgements, unit_tables

ROBOTS = MACHINES[:2]
FLOAT_FORMAT = "%.6f"


def judged_machines(configuration: str) -> tuple:
    """The machines an entry is judged on: the two robots for a configuration trained on them, else the three."""
    return ROBOTS if configuration.endswith("@two_robots") else MACHINES


def second_protocol_areas(per_run: pd.DataFrame, per_judgement: pd.DataFrame, entries: pd.DataFrame,
                          configuration_key: Callable | None = None, rule_key: Callable | None = None,
                          limit: int | None = None) -> pd.DataFrame:
    """The areas of the entries under the second reference protocol.

    per_run, per_judgement: the extracts of the outer scheme of that protocol, every class in one table (as
    launch_extracts writes them); entries: fault_class, place, model, configuration, rule of every entry, in the order
    of the output; configuration_key and rule_key: the order of the launch names, as in verified_units.unit_tables.
    One row per entry: the area of every machine it is judged on (NaN on the others and where the launch did not judge
    the unit under the protocol) and their harmonic mean. limit: the culprit rank limit (the one of the process when
    None)."""
    keys = set(zip(entries["configuration"], entries["rule"]))
    runs = counted_runs(per_run, per_run, limit)
    judgements = text_judgements(per_judgement)
    runs = runs[[(c, r) in keys for c, r in zip(runs["configuration"], runs["rule"])]]
    judgements = judgements[[(c, r) in keys for c, r in zip(judgements["configuration"], judgements["rule"])]]
    order = dict(configuration_key=configuration_key, rule_key=rule_key)
    tables = {fc: unit_tables(runs, judgements, fc, **order)[0] for fc in FAULT_CLASSES}
    rows = []
    for x in entries.itertuples(index=False):
        t = tables[x.fault_class]
        q = t[(t["configuration"] == x.configuration) & (t["rule"] == x.rule)]
        row = dict(fault_class=x.fault_class, place=x.place, model=x.model, configuration=x.configuration, rule=x.rule)
        judged = judged_machines(x.configuration)
        areas = {m: (float(q.iloc[0][f"area_{m}"]) if len(q) == 1 and m in judged else np.nan) for m in MACHINES}
        row.update({f"second_protocol_area_{m}": areas[m] for m in MACHINES})
        row["second_protocol_harmonic"] = harmonic_mean([areas[m] for m in judged]) if len(q) == 1 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


TEXT_RUN_COLUMNS = ("configuration", "rule", "model", "role", "dataset", "machine", "point", "run", "fault_class", "run_type", "arm")
TARGETS = {"dummy_node": "dummy node (probe)", "stack_node": "real node of the stack", "saturation": "visible shape", "shadow": "shadow shape"}
GROUPS = {"dummy node (probe)": "first", "visible shape": "first", "real node of the stack": "second", "shadow shape": "second"}
CLASS_ORDER = {fc: i for i, fc in enumerate(FAULT_CLASSES)}


def _text_runs(runs: pd.DataFrame) -> pd.DataFrame:
    d = runs.copy()
    for c in TEXT_RUN_COLUMNS:
        if c in d:
            d[c] = d[c].astype(str)
    return d


def _with_tail(judgements: pd.DataFrame) -> pd.DataFrame:
    """The windows after the fault counted as clean hours, with their false episodes."""
    g = judgements.copy()
    g["false_episodes"] = g["false_episodes"].fillna(0) + g["tail_episodes"].fillna(0)
    g["hours"] = g["hours"].fillna(0) + g["tail_hours"].fillna(0)
    return g


def _entry_areas(t: pd.DataFrame, x) -> dict:
    q = t[(t["configuration"] == x.configuration) & (t["rule"] == x.rule)]
    assert len(q) == 1, (x.fault_class, x.configuration, x.rule, len(q))
    return {m: float(q.iloc[0][f"area_{m}"]) for m in judged_machines(x.configuration)}


def rebasing_and_tail_areas(per_run_launch, per_judgement_launch, per_run_rebased, per_judgement_rebased, entries: pd.DataFrame,
                            configuration_key: Callable | None = None, rule_key: Callable | None = None) -> pd.DataFrame:
    """The areas of the entries without the rebasing (step and broken correlation: the counted runs and the judgements
    of the launch) and with the tail counted (on the tables of the reported judgement: rebased for the step and the
    broken correlation, of the launch for the slow drift). The runs are counted runs (caught, counted)."""
    order = dict(configuration_key=configuration_key, rule_key=rule_key)
    runs_l, runs_r = _text_runs(per_run_launch), _text_runs(per_run_rebased)
    jl, jr = text_judgements(per_judgement_launch), text_judgements(per_judgement_rebased)
    tables = {}
    for fc in FAULT_CLASSES:
        if fc == "slow_drift":
            tables[(fc, "tail_counted")] = unit_tables(runs_l, _with_tail(jl), fc, **order)[0]
        else:
            tables[(fc, "without_rebasing")] = unit_tables(runs_l, jl, fc, **order)[0]
            tables[(fc, "tail_counted")] = unit_tables(runs_r, _with_tail(jr), fc, **order)[0]
    rows = []
    for x in entries.itertuples(index=False):
        row = dict(fault_class=x.fault_class, place=x.place, model=x.model, configuration=x.configuration, rule=x.rule)
        for name in ("without_rebasing", "tail_counted"):
            t = tables.get((x.fault_class, name))
            if t is None:
                continue
            a = _entry_areas(t, x)
            row.update({f"{name}_area_{m}": a[m] for m in a})
            row[f"{name}_harmonic"] = harmonic_mean(a.values())
        rows.append(row)
    return pd.DataFrame(rows)


def catches_by_target(per_run_launch, per_judgement_launch, per_run_rebased, per_judgement_rebased, entries: pd.DataFrame,
                      configuration_key: Callable | None = None, rule_key: Callable | None = None) -> pd.DataFrame:
    """The catches with the right node of every entry by target, on the tables of the reported judgement (rebased for
    the step and the broken correlation, of the launch for the slow drift; only the runs that enter the area). Per
    machine the faults of the target, the catches at every point and the area where the machine has at least three
    faults; the sums over the machines, the share at one false episode per hour with its exact interval, and the
    harmonic mean of the areas where every machine has one."""
    order = dict(configuration_key=configuration_key, rule_key=rule_key)
    arms = {"launch": (_text_runs(per_run_launch), text_judgements(per_judgement_launch)),
            "rebased": (_text_runs(per_run_rebased), text_judgements(per_judgement_rebased))}
    rows = []
    for fc in FAULT_CLASSES:
        pr, pg = arms["launch" if fc == "slow_drift" else "rebased"]
        d = pr[(pr["fault_class"] == fc) & pr["counted"].astype(bool)]
        for arm in sorted(d["arm"].unique()):
            sub = d[d["arm"] == arm]
            present = tuple(m for m in MACHINES if m in set(sub["machine"]))
            t = unit_tables(sub, pg, fc, machines=present, **order)[0].set_index(["configuration", "rule"])
            for x in entries[entries["fault_class"] == fc].itertuples(index=False):
                q = t.loc[(x.configuration, x.rule)]
                target = TARGETS[arm]
                row = dict(fault_class=fc, place=x.place, model=x.model, configuration=x.configuration, rule=x.rule, group=GROUPS[target], target=target)
                total = {"faults": 0.0, **{p: 0.0 for p in POINT_LABELS}}
                areas = {}
                for m in judged_machines(x.configuration):
                    n = q.get(f"faults_{m}", np.nan)
                    n = 0.0 if n != n else float(n)
                    row[f"faults_{m}"] = n
                    total["faults"] += n
                    for pt in POINT_LABELS:
                        v = float(q[f"attributed_catches_{pt}_{m}"]) if n > 0 else 0.0
                        row[f"caught_right_node_{pt}_{m}"] = v
                        total[pt] += v
                    areas[m] = float(q[f"area_{m}"]) if n >= 3 else np.nan
                    row[f"area_{m}"] = areas[m]
                row["faults"] = total["faults"]
                for pt in POINT_LABELS:
                    row[f"caught_right_node_{pt}"] = total[pt]
                row["area_harmonic"] = harmonic_mean(areas.values()) if all(a == a for a in areas.values()) else np.nan
                low, high = clopper_pearson(total["p1"], int(round(total["faults"])))
                row.update(share_p1=total["p1"] / total["faults"], exact_low_p1=low, exact_high_p1=high)
                rows.append(row)
    return pd.DataFrame(rows)


def catches_by_target_table(by_target: pd.DataFrame) -> pd.DataFrame:
    """The table of the catches by target: one row per entry and target, sorted by class, place and group."""
    o = []
    for y in by_target.itertuples(index=False):
        d = dict(fault_class=y.fault_class, place=y.place, model=y.model, configuration=y.configuration, rule=y.rule, group=y.group, target=y.target,
                 faults=y.faults, caught_right_node_p1=y.caught_right_node_p1, share_p1=y.share_p1, exact_low_p1=y.exact_low_p1,
                 exact_high_p1=y.exact_high_p1, table_cell=f"{y.caught_right_node_p1:g}/{int(y.faults)}")
        for pt in ("p1over6", "p1over3", "p6"):
            d[f"caught_right_node_{pt}"] = getattr(y, f"caught_right_node_{pt}")
        for m in MACHINES:
            d[f"faults_{m}"] = getattr(y, f"faults_{m}", np.nan)
            d[f"caught_right_node_p1_{m}"] = getattr(y, f"caught_right_node_p1_{m}", np.nan)
            d[f"area_{m}"] = getattr(y, f"area_{m}", np.nan)
        d["area_harmonic"] = y.area_harmonic
        o.append(d)
    out = pd.DataFrame(o)
    return out.sort_values(["fault_class", "place", "group"], key=lambda s: s.map(CLASS_ORDER) if s.name == "fault_class" else s)


def control_test_table(entries: pd.DataFrame, rebasing_and_tail: pd.DataFrame, second_protocol: pd.DataFrame,
                       without_regime_change: pd.DataFrame | None = None) -> pd.DataFrame:
    """The control tests of every entry side by side: the reported areas (entries: reference_area_<m> and
    reference_harmonic, with training), without the rebasing (not for the slow drift, judged without it), with the
    tail counted, without the recording with a regime change (rebased and not; from its own table, NaN without it),
    and under the second reference protocol."""
    def one(t, x):
        if t is None:
            return {}
        q = t[(t["fault_class"] == x.fault_class) & (t["configuration"] == x.configuration) & (t["rule"] == x.rule)]
        return q.iloc[0].to_dict() if len(q) else {}
    rows = []
    for x in entries.itertuples(index=False):
        judged = judged_machines(x.configuration)
        r = dict(fault_class=x.fault_class, place=x.place, model=x.model, configuration=x.configuration, rule=x.rule, training=x.training)
        for m in MACHINES:
            r[f"reference_area_{m}"] = getattr(x, f"reference_area_{m}") if m in judged else np.nan
        r["harmonic_reference"] = x.reference_harmonic
        a, b, c = one(rebasing_and_tail, x), one(without_regime_change, x), one(second_protocol, x)
        for m in MACHINES:
            r[f"without_rebasing_area_{m}"] = a.get(f"without_rebasing_area_{m}", np.nan) if (m in judged and x.fault_class != "slow_drift") else np.nan
        r["harmonic_without_rebasing"] = a.get("without_rebasing_harmonic", np.nan) if x.fault_class != "slow_drift" else np.nan
        for m in MACHINES:
            r[f"tail_counted_area_{m}"] = a.get(f"tail_counted_area_{m}", np.nan) if m in judged else np.nan
        r["harmonic_tail_counted"] = a.get("tail_counted_harmonic", np.nan)
        for m in MACHINES:
            r[f"without_regime_change_area_{m}"] = b.get(f"without_regime_change_area_{m}", np.nan) if m in judged else np.nan
            r[f"without_regime_change_not_rebased_area_{m}"] = b.get(f"without_regime_change_not_rebased_area_{m}", np.nan) if m in judged else np.nan
        r["harmonic_without_the_recording_with_a_regime_change"] = b.get("without_regime_change_harmonic", np.nan)
        r["harmonic_without_the_recording_with_a_regime_change_not_rebased"] = b.get("without_regime_change_not_rebased_harmonic", np.nan)
        for m in MACHINES:
            r[f"second_reference_protocol_area_{m}"] = c.get(f"second_protocol_area_{m}", np.nan) if m in judged else np.nan
        r["harmonic_second_reference_protocol"] = c.get("second_protocol_harmonic", np.nan)
        rows.append(r)
    return pd.DataFrame(rows)


def shortlist_entries(document: dict) -> pd.DataFrame:
    """The entries of a shortlist document (shortlist.shortlist_document for every class): fault_class, place, model,
    configuration, rule; the places count from 1, and the entry without names is place N."""
    rows = []
    for fc in FAULT_CLASSES:
        for j, w in enumerate(document["classes"][fc]["entries"]):
            rows.append(dict(fault_class=fc, place="N" if w["without_names"] else str(j + 1), model=w["model"],
                             configuration=w["configuration"], rule=w["rule"]))
    return pd.DataFrame(rows)


def main(argv=None) -> None:
    import json
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--per-run", type=Path, required=True, help="per-run extract of the second reference protocol")
    ap.add_argument("--per-judgement", type=Path, required=True, help="per-judgement extract of the same protocol")
    ap.add_argument("--shortlists", type=Path, required=True, help="the shortlist document of the three classes (JSON)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    from ros2_anomaly.data import name_order
    read = pd.read_pickle if a.per_run.suffix == ".pkl" else read_csv
    out = second_protocol_areas(read(a.per_run), read(a.per_judgement), shortlist_entries(json.loads(a.shortlists.read_text())),
                                configuration_key=name_order.sort_key("configurations"), rule_key=name_order.sort_key("rules"))
    a.out.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out / "second_protocol.csv", index=False, float_format=FLOAT_FORMAT)


if __name__ == "__main__":
    main()
