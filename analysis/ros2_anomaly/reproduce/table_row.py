"""A row of Table V from a per-recording judgement: the cells the paper prints for an entry of the development table.

From the per-recording judgement of an entry (the reading the table uses: not_counted for the fixed thresholds of the
Step and only_if_wrong for its gate and scale, per_recording.csv.gz of the Broken Correlation and of the Slow Drift),
over the machines and as means over the repetitions:

  Detected     the faults of the class with an alarm, at the threshold set for one false alarm per hour
  Localized    the faults detected with the right node there (the culprit rank limit of the judgement)
  False per h  the false alarms there per clean hour
  Harmonic     the area of every machine on the union of the folds, and their harmonic mean (times 100)
  T / P / S    the areas of the TIAGo, the TIAGo Pro and the simulation
  AUF1@k, AUP@k, AUR@k   with --bench (the bench file of the entry) and the reference moving24, for the Step and the
               Broken Correlation: the measures at k corrected for chance with the node condition, mean and standard
               deviation over the folds (reports/measures_moving.unit, the same objects and catches as the tables)

The counts are those of supplementary comparison-rows, the areas those of the development tables
(reports/tables/development.py), the measures those of reports/measures_moving.py; the module only reads them for one
entry and prints them as the table does.

    python -m ros2_anomaly.reproduce.table_row --class step --judgement JUDGEMENT.csv.gz [--bench BENCH.pkl --rule K36] \\
        --name NAME --out ROW.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ros2_anomaly.evaluation.area import harmonic_mean
from ros2_anomaly.evaluation.episodes import from_file_columns, read_recording_table
from ros2_anomaly.reports.tables.development import fold_cell, percent, recording_tensors, unit_areas
from ros2_anomaly.reproduce.supplementary import ALL, MACHINE_ORDER, count_text

CLASSES = ("step", "broken_correlation", "slow_drift")
POINT = "p1"
FILE_EPISODES = "false_episodes_"


def file_table(path) -> pd.DataFrame:
    """The judgement with the column names of the per-recording files of the step and of the broken correlation (the
    Slow Drift files write the false episodes under the names of the evaluation core)."""
    R = read_recording_table(path)
    return R.rename(columns={c: FILE_EPISODES + c[len("episodes_"):] for c in R.columns if c.startswith("episodes_")})


def counts(R: pd.DataFrame, fault_class: str, point: str = POINT) -> dict:
    """Per machine and over the machines: faults detected, localized, faults, false alarms and clean hours at `point`,
    each the sum over the recordings divided by the repetitions."""
    if set(R.fault_class.astype(str)) != {fault_class}:
        raise SystemExit(f"the judgement is of {sorted(set(R.fault_class.astype(str)))}, not {fault_class}")
    C = from_file_columns(R)
    reps = C.repetition.nunique()
    out = {}
    for m in MACHINE_ORDER:
        g = C[C.machine.astype(str) == m]
        ev = g.event.astype(bool).to_numpy()
        out[m] = dict(detected=float(g[f"caught_{point}"].to_numpy()[ev].astype(bool).sum() / reps),
                      localized=float(g[f"right_node_{point}"].to_numpy()[ev].astype(bool).sum() / reps),
                      faults=float(ev.sum() / reps), false_episodes=float(g[f"episodes_{point}"].to_numpy(float).sum() / reps),
                      clean_hours=float(g.clean_hours.to_numpy(float).sum() / reps))
    out[ALL] = {k: sum(out[m][k] for m in MACHINE_ORDER) for k in out[MACHINE_ORDER[0]]}
    return out


def row(name: str, fault_class: str, judgement: Path, bench: Path | None = None, rule: str | None = None) -> dict:
    """The cells of the row and the full values behind them."""
    R = file_table(judgement)
    c = counts(R, fault_class)
    a = unit_areas(*recording_tensors(R))
    h = harmonic_mean(a)
    d = dict(entry=name, fault_class=fault_class, judgement=str(judgement),
             detected=f"{count_text(c[ALL]['detected'])}/{count_text(c[ALL]['faults'])}",
             localized=f"{count_text(c[ALL]['localized'])}/{count_text(c[ALL]['faults'])}",
             false_per_hour=f"{c[ALL]['false_episodes'] / c[ALL]['clean_hours']:.2f}",
             harmonic=str(percent(h)), each_machine=" / ".join(str(percent(v)) for v in a),
             area_harmonic_full=float(h), **{f"area_{m}_full": float(v) for m, v in zip(MACHINE_ORDER, a)},
             **{f"{k}_{m}": v for m in MACHINE_ORDER + (ALL,) for k, v in c[m].items()})
    if bench is not None:
        if fault_class == "slow_drift":
            raise SystemExit("the measures at k of this module are those of the moving reference (Step, Broken Correlation)")
        from ros2_anomaly.reports import measures_moving  # noqa: PLC0415
        k = measures_moving.unit(name, Path(bench), R, rule or "S", None, {}, fault_class=fault_class)
        for q in ("auf1", "aup", "aur"):
            mean, sd = float(k[f"{q}_at_k_fold_mean"]), float(k[f"{q}_at_k_fold_std"])
            d[f"{q}_at_k"] = fold_cell(mean, sd).replace(r" $\pm$ ", " ± ").replace(r"$^{\ast}$", "*")
            d[f"{q}_at_k_fold_mean_full"], d[f"{q}_at_k_fold_std_full"] = mean, sd
    cells = [d["detected"], d["localized"], d["false_per_hour"], d["harmonic"], d["each_machine"]]
    cells += [d.get(f"{q}_at_k", "not computed here") for q in ("auf1", "aup", "aur")]
    d["printed"] = " & ".join(cells)
    return d


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ros2_anomaly.reproduce.table_row", description=__doc__.split("\n\n")[0])
    ap.add_argument("--class", dest="fault_class", required=True, choices=CLASSES)
    ap.add_argument("--judgement", required=True, type=Path, help="the per-recording judgement of the entry")
    ap.add_argument("--bench", type=Path, help="the bench file of the entry (moving24), for the measures at k")
    ap.add_argument("--rule", help="the persistence rule of the entry (S, K23, K36), for the measures at k")
    ap.add_argument("--name", required=True, help="the name of the entry in the output")
    ap.add_argument("--out", required=True, type=Path, help="a CSV file: one row, appended if the file exists")
    a = ap.parse_args(argv)
    d = row(a.name, a.fault_class, a.judgement, a.bench, a.rule)
    old = pd.read_csv(a.out, dtype=str, keep_default_na=False) if a.out.exists() else pd.DataFrame()
    pd.concat([old, pd.DataFrame([d]).astype(str)], ignore_index=True).to_csv(a.out, index=False)
    print(f"{a.name} ({a.fault_class}): {d['printed']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
