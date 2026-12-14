#!/usr/bin/env python3
"""FULL POSITIONAL ORACLE, with the fold left out.

A FLOOR, added after the first pass of the positional oracle: it can only lower the value of what was measured, so adding it is the safe direction. Same category as the stopwatch check.

The stopwatch (`increasing_index`) is the poorest positional score there is: monotone. If the position of the fault is almost constant, an adversary who knows the protocol can do much better, without ever looking at the data: the mean TEMPLATE of the labels of the OTHER boots is enough.

Two templates, both with the fold left out (no label of the judged run, and no label of its own boot, enters its score):

  oracle_fraction: the position is measured as a fraction of the recording;
  oracle_tail:     the position is measured as the distance from the END.

The CSV columns and the output file names are those of positional_oracle.py.

Usage:
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ros2_anomaly.evaluation.positional_oracle_loo \\
        --ds-r1 <ds_flag_20> --out <dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ros2_anomaly.config import LEGACY_DATASET_DIR
from ros2_anomaly.pipeline import remeasure_broken_correlation as rl
from ros2_anomaly.pipeline import evaluate_step as L1
from ros2_anomaly.pipeline import evaluate_broken_correlation_regimes as vlr
from ros2_anomaly.evaluation import positional_oracle as op

OLD_REGIME_NOTE = ("*regime rejected by the anti-oracle check, number only "
                   "for comparison")


def terrain_labels(dataset: Path, sel) -> dict:
    out = {}
    for r in sel:
        rid = r["run_id"]
        meta = json.loads((dataset / "P0" / rid / "meta.json").read_text())
        df = pd.read_csv(dataset / meta["input_session"] / "aggregated_000.csv",
                         usecols=["window_id"])
        wid = np.asarray(sorted(df["window_id"].unique()), dtype=int)
        y = rl.labels(meta, wid)
        if y.sum():
            out[rid] = (y.astype(int), r.get("fold", ""))
    return out


def fraction_template(y_others: list[np.ndarray], n: int) -> np.ndarray:
    """Mean of the other runs' labels mapped onto the fraction axis."""
    s = np.zeros(n, dtype=float)
    x = np.linspace(0.0, 1.0, n)
    for y in y_others:
        m = len(y)
        idx = np.clip(np.round(x * (m - 1)).astype(int), 0, m - 1)
        s += y[idx]
    return s / max(len(y_others), 1)


def tail_template(y_others: list[np.ndarray], n: int) -> np.ndarray:
    """Mean of the other runs' labels aligned to the END of the recording."""
    s = np.zeros(n, dtype=float)
    for y in y_others:
        m = len(y)
        for i in range(n):
            d = n - 1 - i          # distance from the end
            j = m - 1 - d
            if 0 <= j < m:
                s[i] += y[j]
    return s / max(len(y_others), 1)


def measure(dataset: Path, sel, terrain: str, note: str) -> list[dict]:
    labels = terrain_labels(dataset, sel)
    rows = []
    for rid, (y, fold) in labels.items():
        n = len(y)
        other_runs = [yy for k, (yy, f) in labels.items() if k != rid]
        other_folds = [yy for k, (yy, f) in labels.items() if f != fold]
        idx_r, info_r = op.restricted_indices(y)
        for name, s in (
                ("oracle_fraction_loo_run", fraction_template(other_runs, n)),
                ("oracle_fraction_loo_fold", fraction_template(other_folds, n)),
                ("oracle_tail_loo_run", tail_template(other_runs, n)),
                ("oracle_tail_loo_fold", tail_template(other_folds, n))):
            full = op.safe_vus(s, y)
            restr = op.safe_vus(np.asarray(s)[idx_r], y[idx_r])
            rows.append(dict(
                ground=terrain, run_id=rid, fold=fold, model=name,
                vus_pr=round(full, 4),
                vus_pr_restricted=round(restr, 4) if np.isfinite(restr) else "",
                n_windows=n, n_other_runs=len(other_runs),
                n_other_fold=len(other_folds), note=note))
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ds-r1", type=Path, required=True, help="dataset of regime R1")
    ap.add_argument("--ds-r2", type=Path, default=LEGACY_DATASET_DIR, help="dataset of regime R2")
    ap.add_argument("--out", type=Path, required=True, help="output folder")
    args = ap.parse_args(argv)
    ds1 = args.ds_r1.expanduser().resolve()
    ds2 = args.ds_r2.expanduser().resolve()
    out = args.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    sel_r1 = rl.select_runs(ds1)
    _, creep1 = L1.select(ds1, True)
    sel_r2 = vlr.select_runs_r2(ds2)
    _, creep2 = L1.select(ds2, False)
    creep2 = [c for c in creep2 if c["type"] == "cpu_creep"]

    rows = []
    rows += measure(ds1, sel_r1, "r1_corr", "")
    rows += measure(ds1, creep1, "r1_creep", "")
    rows += measure(ds2, sel_r2, "r2_corr", OLD_REGIME_NOTE)
    rows += measure(ds2, creep2, "r2_creep", OLD_REGIME_NOTE)
    df = pd.DataFrame(rows)
    df.to_csv(out / "oracle_loo_per_run.csv", index=False)
    pf = op.per_fold(df, "vus_pr")
    pf.to_csv(out / "oracle_loo_per_fold.csv", index=False)
    mf = op.fold_mean(pf, "vus_pr")
    pfr = op.per_fold(df, "vus_pr_restricted")
    mfr = op.fold_mean(pfr, "vus_pr_restricted")
    tab = mf.merge(mfr, on=["ground", "model"])
    tab.to_csv(out / "oracle_loo_table.csv", index=False)
    print(tab.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
