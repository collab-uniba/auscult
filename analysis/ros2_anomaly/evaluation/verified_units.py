"""The units of a fault class from the outer-scheme extracts of the launch: catches with the right node, the area of
every machine on the union of the folds, and the area of every machine and fold.

A unit is a configuration and a persistence rule. For the step and the broken correlation a run counts as caught when
the detector ranks the culprit process within the culprit rank limit (evaluation.culprit_rank); for the slow drift only
the saturations count, and a run is
caught when the first warning comes at least ten minutes before the near death and the culprit is right (the answer of
the common attributor where the detector does not attribute or the arm is the shadow). For every machine, repetition and
operating point the share caught and the false episodes per clean hour are summed over the folds, then averaged over
the repetitions, and the area of the work is taken on the four operating points. The same is done fold by fold.

Groups, rows and columns follow the order of the names of the launch: configurations and rules by the sort keys given
(alphabetical when none is given), machines in the order of area.MACHINES, points in the order of their labels. The sums
over machines and folds are taken in that order, so every number comes out bit for bit as the launch code gave it.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from ros2_anomaly.evaluation import culprit_rank
from ros2_anomaly.evaluation.area import MACHINES, log_area
from ros2_anomaly.evaluation.launch_extracts import read_csv
from ros2_anomaly.evaluation.operating_points import POINT_LABELS

FAULT_CLASSES = ("step", "broken_correlation", "slow_drift")
SATURATION_TYPES = ("saturate_cpu", "saturate_mem", "saturate_cpu_shadow", "saturate_mem_shadow")
NOT_ATTRIBUTED, SHADOW_ARM = "not_attributed", "shadow"
DELAY_POINT = "p1over3"
RUN_COLUMNS = ["configuration", "rule", "repetition", "model", "role", "dataset", "machine", "outer_fold", "point", "run",
               "fault_class", "run_type", "caught", "counted", "catch", "delay_s", "vus_pr"]
_TEXT_RUN = ("configuration", "rule", "model", "role", "dataset", "machine", "point", "run", "fault_class", "run_type")
_TEXT_JUDGEMENT = ("configuration", "rule", "machine", "point", "model", "role", "dataset")


def true_values(s: pd.Series) -> pd.Series:
    """True where a column of the launch says true (True, 1, 1.0, as text or not); a missing value is false."""
    return s.astype(object).where(s.notna(), False).astype(str).str.lower().isin(("true", "1", "1.0"))


def counted_runs(per_run: pd.DataFrame, per_run_slow_drift: pd.DataFrame, limit: int | None = None) -> pd.DataFrame:
    """The per-run rows of the three classes with the two columns of the judgement: caught (with the right node) and
    counted (the run enters the area: every run of the step and of the broken correlation, the saturations of the slow
    drift). per_run gives the step and the broken correlation, per_run_slow_drift the slow drift. The right node is the
    column of the culprit rank limit (limit; the one of the process when None)."""
    right = culprit_rank.right_process_column(limit)
    a = per_run[per_run.fault_class.isin(["step", "broken_correlation"])].copy()
    a["caught"] = true_values(a[right])
    a["counted"] = True
    b = per_run_slow_drift[per_run_slow_drift.fault_class == "slow_drift"].copy()
    via_saturation = (b.attribution.astype(str) == NOT_ATTRIBUTED) | (b.arm.astype(str) == SHADOW_ARM)
    b["caught"] = b.warned_10min.astype(bool) & np.where(via_saturation, true_values(b.saturation_right),
                                                         true_values(b[right]))
    b["counted"] = b.run_type.astype(str).isin(SATURATION_TYPES)
    out = pd.concat([a[RUN_COLUMNS], b[RUN_COLUMNS]], ignore_index=True)
    for c in _TEXT_RUN:
        out[c] = out[c].astype(str)
    return out


def text_judgements(per_judgement: pd.DataFrame) -> pd.DataFrame:
    """The per-judgement extract with its name columns as text."""
    d = per_judgement.copy()
    for c in _TEXT_JUDGEMENT:
        d[c] = d[c].astype(str)
    return d


def _ordered(values, key: Callable | None) -> list:
    return sorted(set(values), key=key) if key is not None else sorted(set(values))


def _launch_order(tables, configuration_key=None, rule_key=None):
    """The categories of the four name columns in the order of the launch, shared by all the tables."""
    machine_rank = {m: i for i, m in enumerate(MACHINES)}
    point_rank = {p: i for i, p in enumerate(sorted(POINT_LABELS))}
    def values(c):
        return pd.concat([t[c] for t in tables]).unique()
    return {"configuration": _ordered(values("configuration"), configuration_key),
            "rule": _ordered(values("rule"), rule_key),
            "machine": _ordered(values("machine"), machine_rank.__getitem__),
            "point": _ordered(values("point"), point_rank.__getitem__)}


def _with_order(d: pd.DataFrame, order: dict) -> pd.DataFrame:
    d = d.copy()
    for c, cats in order.items():
        d[c] = pd.Categorical(d[c], categories=cats, ordered=True)
    return d


def unit_tables(runs: pd.DataFrame, judgements: pd.DataFrame, fault_class: str,
                configuration_key: Callable | None = None, rule_key: Callable | None = None,
                machines: tuple = MACHINES) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The table of the units of one class and the table of the area of every unit, machine and fold.

    runs: the rows of counted_runs; judgements: the rows of text_judgements of the extract of the same arm (the slow
    drift has its own). configuration_key and rule_key: sort keys of the order of the launch for the ties broken by
    name and for the order of rows and sums. machines: the machines of the summary columns (n_machines, area_mean,
    area_min, area_pool_mean), all of them by default; a subset of the runs that misses a machine gives the others."""
    order = _launch_order([runs, judgements], configuration_key, rule_key)
    d = _with_order(runs[(runs.fault_class == fault_class) & runs.counted], order)
    pg = _with_order(judgements, order)
    keys = ["configuration", "rule", "machine", "repetition"]
    pf = d.groupby(keys + ["outer_fold", "point"], observed=True).agg(
        catches=("caught", "sum"), faults=("run", "size"), distinct_runs=("run", "nunique")).reset_index()
    assert (pf.faults == pf.distinct_runs).all(), "a run twice in a fold"
    gf = pg.groupby(keys + ["outer_fold", "point"], observed=True).agg(
        false_episodes=("false_episodes", "sum"), hours=("hours", "sum"), n=("false_episodes", "size")).reset_index()
    assert (gf.n == 1).all(), "two judgements of the same fold"
    # union of the folds, per repetition
    pu = pf.groupby(keys + ["point"], observed=True).agg(catches=("catches", "sum"), faults=("faults", "sum")).reset_index()
    gu = gf.groupby(keys + ["point"], observed=True).agg(false_episodes=("false_episodes", "sum"), hours=("hours", "sum")).reset_index()
    u = pu.merge(gu, on=keys + ["point"], how="left", validate="one_to_one")
    u["y"] = u.catches / u.faults
    u["x"] = u.false_episodes / u.hours
    # mean over the repetitions of the ratios of every repetition
    um = u.groupby(["configuration", "rule", "machine", "point"], observed=True).agg(
        y=("y", "mean"), x=("x", "mean"), catches=("catches", "mean"), faults=("faults", "mean"),
        faults_min=("faults", "min"), faults_max=("faults", "max"), n_repetitions=("repetition", "nunique"),
        episodes_total=("false_episodes", "sum"), hours_total=("hours", "sum")).reset_index()
    um["x_pool"] = um.episodes_total / um.hours_total
    assert (um.faults_min == um.faults_max).all(), "different faults between repetitions"
    # per fold
    f = pf.merge(gf, on=keys + ["outer_fold", "point"], how="left", validate="one_to_one")
    f["y"] = f.catches / f.faults
    f["x"] = f.false_episodes / f.hours
    fm = f.groupby(["configuration", "rule", "machine", "outer_fold", "point"], observed=True).agg(
        y=("y", "mean"), x=("x", "mean")).reset_index()
    points = list(POINT_LABELS)
    rows: dict = {}
    for (c, r, m), g in um.groupby(["configuration", "rule", "machine"], observed=True):
        g = g.set_index("point").reindex(points)
        row = rows.setdefault((c, r), {})
        row[f"area_{m}"] = log_area(g.x.values, g.y.values)
        row[f"area_pool_{m}"] = log_area(g.x_pool.values, g.y.values)
        row[f"faults_{m}"] = float(g.faults.iloc[0])
        row[f"n_repetitions_{m}"] = int(g.n_repetitions.iloc[0])
        for p in points:
            row[f"attributed_catches_{p}_{m}"] = float(g.catches[p])
            row[f"false_alarms_per_hour_{p}_{m}"] = float(g.x[p])
    af = []
    for (c, r, m, k), g in fm.groupby(["configuration", "rule", "machine", "outer_fold"], observed=True):
        g = g.set_index("point").reindex(points)
        af.append((c, r, m, int(k), log_area(g.x.values, g.y.values)))
    af = pd.DataFrame(af, columns=["configuration", "rule", "machine", "fold", "area"])
    # af is in the order of the launch: group it by first appearance, never by the public names
    for (c, r), g in af.groupby(["configuration", "rule"], sort=False):
        row = rows[(c, r)]
        for m, gm in g.groupby("machine", sort=False):
            row[f"area_fold_n_{m}"] = len(gm)
            row[f"area_fold_mean_{m}"] = float(gm.area.mean())
            row[f"area_fold_std0_{m}"] = float(gm.area.std(ddof=0))
            row[f"area_fold_std1_{m}"] = float(gm.area.std(ddof=1)) if len(gm) > 1 else np.nan
        per_fold = g.groupby("fold").area.mean()          # every fold: the mean over the machines judged in it
        row["area_fold_n_folds"] = len(per_fold)
        row["area_fold_mean"] = float(per_fold.mean())
        row["area_fold_std0"] = float(per_fold.std(ddof=0))
        row["area_fold_std1"] = float(per_fold.std(ddof=1)) if len(per_fold) > 1 else np.nan
        row["area_fold_per_fold"] = " ".join(f"{int(k)}:{v:.4f}" for k, v in per_fold.items())
    # median delay at one false episode every three hours (runs truly caught) and mean VUS-PR (runs that count)
    q = d[d.point == DELAY_POINT]
    delay = q[q["catch"].astype(bool)].groupby(["configuration", "rule", "machine"], observed=True).delay_s.median()
    for (c, r, m), v in delay.items():
        rows[(c, r)][f"median_delay_{DELAY_POINT}_{m}"] = float(v)
    vus = q.groupby(["configuration", "rule", "machine"], observed=True).vus_pr.mean()
    for (c, r, m), v in vus.items():
        rows[(c, r)][f"vus_pr_{m}"] = float(v)
    t = pd.DataFrame.from_dict(rows, orient="index")
    t.index.names = ["configuration", "rule"]
    t = t.reset_index()
    first = judgements.drop_duplicates("configuration").set_index("configuration")
    t.insert(2, "model", t.configuration.map(first.model))
    t.insert(3, "role", t.configuration.map(first.role))
    areas = t[[f"area_{m}" for m in machines]]
    t["n_machines"] = areas.notna().sum(axis=1)
    t["area_mean"] = areas.mean(axis=1, skipna=False)
    t["area_min"] = areas.min(axis=1, skipna=False)
    t["area_pool_mean"] = t[[f"area_pool_{m}" for m in machines]].mean(axis=1, skipna=False)
    t["vus_pr_mean"] = t[[c for c in t.columns if c.startswith("vus_pr_")]].mean(axis=1)
    return t, af


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="the units of the three classes from the outer-scheme extracts of the launch")
    ap.add_argument("--per-run", required=True, help="per-run extract of the arm of the step and the broken correlation")
    ap.add_argument("--per-run-slow-drift", required=True, help="per-run extract of the arm of the slow drift")
    ap.add_argument("--per-judgement", required=True, help="per-judgement extract of the arm of the step and the broken correlation")
    ap.add_argument("--per-judgement-slow-drift", required=True, help="per-judgement extract of the arm of the slow drift")
    ap.add_argument("--out", required=True)
    ap.add_argument("--launch-order", action="store_true",
                    help="order configurations and rules as the launch did (configs/schema/order_*.tsv)")
    a = ap.parse_args(argv)
    keys = {}
    if a.launch_order:
        from ros2_anomaly.data import name_order
        keys = dict(configuration_key=name_order.sort_key("configurations"), rule_key=name_order.sort_key("rules"))
    t0 = time.time()
    runs = counted_runs(pd.read_pickle(a.per_run), pd.read_pickle(a.per_run_slow_drift))
    judged = {"main": text_judgements(pd.read_pickle(a.per_judgement)),
              "slow_drift": text_judgements(pd.read_pickle(a.per_judgement_slow_drift))}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for fc in FAULT_CLASSES:
        t, af = unit_tables(runs, judged["slow_drift" if fc == "slow_drift" else "main"], fc, **keys)
        t.to_csv(out / f"verified_units_{fc}.csv.gz", index=False)
        af.to_csv(out / f"area_per_fold_{fc}.csv.gz", index=False)
        print(f"{fc}: {len(t)} units, {int((t.role == 'candidate').sum())} candidates, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
