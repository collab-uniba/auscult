#!/usr/bin/env python3
"""placebo_decider_check.py: the floor of the decider.

It touches no other module and modifies no file of the `voting_ensemble` lane: it only adds a new CSV.

WHY IT EXISTS
The a-priori rules declare three floors (null, stopwatch, LOO positional oracle) and apply them ONLY to VUS-PR. The verdict of the lane, though, is not read from VUS-PR: it is read from the DECIDER, i.e. from "18 faults out of 23", "median latency 15 s", "zero pre-onset windows". For those three figures the rules declare no floor.

This script builds that floor: a blind DECIDER that opens no metric matrix and looks only at the shape of the labels of the runs of the OTHER folds. Score = the same LOO template of the third declared floor; decision = template >= 0.5. It is judged with exactly the same criteria as the lane (detected, latency, alarm precision >= 2 x prevalence) and with the same false-alarm rate on the same clean baselines.

THE RECORDINGS WITHOUT A FAULT ARE DISCOVERED, NOT WRITTEN HERE
Names written by hand exist in one dataset only: on another one the sessions are not found, the group stays empty and the check that must say whether the randomisation worked does not run. So the recordings WITHOUT a fault are discovered from the manifest of the dataset being judged: the `*__baseline` ones and the sessions marked `negative_check`, which are the SHAM recordings that extend_with_real_node_faults.py adds. The group takes the name of the dataset folder. With --baseline they are chosen by hand, with --exclude one removes what the cohabitation sentinel has flagged.

The configuration name, the CSV columns, the output file names and the note written in the rows are part of the outputs. The function sessions_without_fault keeps its name and parameters because tests/data calls it.

Usage:
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m ros2_anomaly.evaluation.placebo_decider_check \\
      --ds-overt <dataset> --out <output folder>

When the automatic list would include cohabited baselines, the sessions are named by hand:
  ... --ds-overt <dataset> --ds-r1 <dataset of regime R1> \\
      --baseline <block>__baseline <block>__baseline ...
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ros2_anomaly.config import LEGACY_DATASET_DIR  # noqa: E402
from ros2_anomaly.pipeline import evaluate_step as L1        # noqa: E402  (frozen, import only)
from ros2_anomaly.pipeline import step_real_node_faults as FR       # noqa: E402  (frozen, import only)

ALLOW = L1.ALLOW
LIFT = 2.0
NOTE = ("floor of the DECIDER: no metric read, only the shape of the "
        "labels of the runs of the other folds")


def sessions_without_fault(ds: Path, choices: list[str] | None = None,
                          exclude: set[str] | None = None) -> list[str]:
    """The recordings without a fault of a dataset ("sessions without a fault"), discovered and not written by hand.

    There are two kinds and both count:
      - the `*__baseline` ones, which are without fault but a fixed 15 minutes long;
      - the sessions marked `negative_check` in the manifest, i.e. the SHAM recordings on a real node: without fault and with the length drawn from the same distribution as the positives.
    With `choices` (choices) only the named ones are taken (among those that exist here), which is how numbers already published are reproduced; `exclude` (exclude) serves to remove the recordings the cohabitation sentinel has flagged.
    """
    man = ds / "manifest.json"
    sessions: dict = {}
    if man.is_file():
        sessions = json.loads(man.read_text()).get("sessions", {}) or {}
    if not sessions and (ds / "sessions").is_dir():
        sessions = {p.name: {} for p in (ds / "sessions").iterdir() if p.is_dir()}
    out = exclude or set()
    found = [
        n for n, v in sessions.items()
        if n not in out
        and not n.endswith("__pre")
        and (("baseline" in n) or (isinstance(v, dict)
                                   and v.get("negative_check")))
    ]
    if choices:
        found = [n for n in found if n in set(choices)]
    return sorted(found)


def fraction_template(y_others: list[np.ndarray], n: int) -> np.ndarray:
    """Identical to positional_oracle_loo.fraction_template."""
    s = np.zeros(n, dtype=float)
    x = np.linspace(0.0, 1.0, n)
    for y in y_others:
        m = len(y)
        s += y[np.clip(np.round(x * (m - 1)).astype(int), 0, m - 1)]
    return s / max(len(y_others), 1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ds-overt", type=Path, default=LEGACY_DATASET_DIR,
                    help="the dataset on which the overt terrain is read, i.e. "
                         "the one to judge")
    ap.add_argument("--ds-r1", type=Path, default=None,
                    help="a second dataset from which to take other "
                         "recordings without fault (optional)")
    ap.add_argument("--baseline", nargs="*", default=None,
                    help="the names of the sessions without fault to use. Without "
                         "this option they are discovered from the manifest: the "
                         "*__baseline ones and the sessions marked negative_check")
    ap.add_argument("--exclude", nargs="*", default=[],
                    help="sessions NOT to count among those without fault, for "
                         "example those the sentinel has flagged")
    # ── THE PER-BLOCK FILTER ── Without it, `--ds-overt <dataset>` judges ALL
    # the overt terrain of the dataset, that is also the 23 faults of the July
    # recordings, which build_dataset puts in every dataset. Measured
    # consequences, and there are two, both serious for an acceptance check: 1.
    # the summary prints `operating_caught` over 27 runs (23 from July, which
    # the placebo catches all) and not over 4, so the declared threshold "<= 1
    # out of 4" cannot be read anywhere; 2. for the 4 new runs the template
    # would come from the OTHER folds, i.e. from July, and not from the per-run
    # fallback on which the expectations were computed: measured over 60 seeds,
    # operating_caught of the four new runs is 0 in 15% of the seeds, 1 in 47%,
    # 2 in 30%, 3 in 8%, against 0 in 97% when the four are judged on their own.
    # The filter keeps only the runs whose run_id contains the given substring.
    ap.add_argument("--only-block", default=None,
                    help="judge only the overt runs whose run_id contains "
                         "this substring (for example block21). Without it, "
                         "the overt terrain is all of the dataset's, "
                         "July included")
    ap.add_argument("--out", type=Path, required=True, help="output folder")
    ap.add_argument("--template-threshold", type=float, default=0.5, help="template threshold")
    args = ap.parse_args(argv)
    dsf = args.ds_overt.expanduser().resolve()
    dsr = args.ds_r1.expanduser().resolve() if args.ds_r1 else None
    out = args.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    overt, _ = FR.select_overt_faults(dsf)
    if args.only_block:
        before = len(overt)
        overt = [r for r in overt if args.only_block in r["run_id"]]
        print(f"   overt terrain restricted to '{args.only_block}': "
              f"{len(overt)} runs out of {before}")
        if not overt:
            print(f"   no overt run with '{args.only_block}' in the run_id: "
                  f"the block did not enter the dataset", file=sys.stderr)
            return 2
    labels = {}
    for r in overt:
        meta = json.loads((dsf / "P0" / r["run_id"] / "meta.json").read_text())
        m_te = L1.build_matrix(L1.load_aggregated(dsf / meta["input_session"], ALLOW))
        wid = np.asarray(m_te.values.index, dtype=int)
        labels[r["run_id"]] = (L1.labels(meta, wid).astype(int), r["fold"], r["type"])

    n_folds = len({f for _, f, _ in labels.values()})
    if n_folds < 2:
        print("   WARNING: all the runs are in ONE fold only. The template "
              "'of the other boots' does not exist and we fall back on the other "
              "RUNS of the same fold (left out per run and not per fold), "
              "as check_fault_position._floors does. It is a weaker "
              "floor, and it must be written next to the number.", file=sys.stderr)

    rows = []
    for rid, (y, fold, fault_type) in labels.items():
        n = len(y)
        others = [yy for k, (yy, f, t) in labels.items() if f != fold]
        # ── THE FALLBACK, AND WHY NOT HAVING IT IS DANGEROUS ── With a single
        # block, build_dataset gives ONE fold to the whole block: `others` stays
        # empty, fraction_template([]) is a vector of zeros, the placebo raises
        # no alarm and the summary says "0 detected out of 4". That is, the floor
        # collapses by itself, and whoever reads concludes that the randomisation
        # worked when nothing was measured. It is the error in the worst
        # direction. Here we fall back on the other RUNS, exactly as
        # check_fault_position._floors does, and we say so.
        run_fallback = not others
        if run_fallback:
            others = [yy for k, (yy, f, t) in labels.items() if k != rid]
        dec = (fraction_template(others, n) >= args.template_threshold).astype(int)
        pos = np.flatnonzero(y == 1)
        onset, end = int(pos[0]), int(pos[-1])
        inside = np.zeros(n, bool)
        inside[onset:end + 1] = True
        pre = np.arange(n) < onset
        prev = float(y.mean())
        idx = np.flatnonzero((dec == 1) & inside)
        w = int(idx[0]) if idx.size else -1
        n_all = int(dec.sum())
        n_in = int(dec[inside].sum())
        prec = (n_in / n_all) if n_all else float("nan")
        rows.append(dict(
            ground="overt", run_id=rid, fold=fold, type=fault_type,
            configuration="positional_placebo_loo",
            n_windows=n, n_segment_windows=int(y.sum()),
            prevalence=round(prev, 4),
            detected=int(w >= 0),
            latency_s=(w - onset) * L1.WINDOW_S if w >= 0 else "",
            n_alarms=n_all, n_alarms_inside=n_in,
            alarm_precision=round(prec, 4) if np.isfinite(prec) else "",
            preonset_flagged=int(dec[pre].sum()),
            operating_caught=int(w >= 0 and np.isfinite(prec)
                                and prec >= LIFT * prev),
            left_outside=("run (one fold only)" if run_fallback else "fold"),
            note=NOTE))
    per_run = pd.DataFrame(rows)
    per_run.to_csv(out / "mm_acceptance_placebo_per_run.csv", index=False)

    everything = [y for y, f, t in labels.values()]
    false_rows = []
    # The groups are built from the datasets that were given, and the session
    # names are discovered from the manifest: no block name written by hand,
    # otherwise on a new dataset this check does not run.
    seen: set = set()
    # A session counts ONCE only, in the first dataset where it is found: the
    # two datasets overlap (ds_flag_20 also contains the July blocks) and
    # counting it twice would mix two groups that exist to be compared.
    already_taken: set = set(args.exclude)
    groups = []
    for ds in (dsf, dsr):
        if ds is None or ds in seen:
            continue
        seen.add(ds)
        names = sessions_without_fault(ds, args.baseline, set(already_taken))
        already_taken.update(names)
        if not names:
            print(f"   no recording without fault found in {ds}: "
                  f"this group does not enter the false-alarm count",
                  file=sys.stderr)
            continue
        groups.append((ds, names, ds.name))
        print(f"   recordings without fault in {ds.name}: {len(names)}")
        for n in names:
            print(f"      {n}")
    for ds, names, group in groups:
        for name in names:
            ses = ds / "sessions" / name
            if not ses.is_dir():
                continue
            df = L1.load_aggregated(ses, ALLOW)
            wids = np.asarray(sorted(df["window_id"].unique()), dtype=int)
            # The clean recordings of JULY are shorter than SPLIT_BASELINE
            # windows, and with a dataset that includes them this line would fail
            # with IndexError instead of giving a number. They are skipped and
            # declared: counting them with a different split would put two
            # definitions of "after the baseline" in the same false-alarm rate,
            # which is worse than having only one on fewer sessions.
            if len(wids) <= L1.SPLIT_BASELINE:
                print(f"   SKIPPED {name}: {len(wids)} windows, fewer than the "
                      f"{L1.SPLIT_BASELINE + 1} needed for the baseline split",
                      file=sys.stderr)
                continue
            n = int((wids >= wids[L1.SPLIT_BASELINE]).sum())
            dec = (fraction_template(everything, n) >= args.template_threshold).astype(int)
            false_rows.append(dict(group=group, session=name,
                                   configuration="positional_placebo_loo",
                                   n_evaluated_windows=n,
                                   flagged_windows=int(dec.sum()),
                                   window_fraction=round(float(dec.mean()), 4),
                                   note=NOTE))
    fa = pd.DataFrame(false_rows)
    fa.to_csv(out / "mm_acceptance_placebo_false_alarms.csv", index=False)

    lat = pd.to_numeric(per_run.latency_s, errors="coerce")
    row = dict(
        configuration="positional_placebo_loo",
        detected=int(per_run.detected.sum()), n_run=len(per_run),
        operating_caught=int(per_run.operating_caught.sum()),
        median_latency_s=float(lat.median()),
        preonset_total=int(per_run.preonset_flagged.sum()),
        n_fold=n_folds,
        left_outside=("run (one fold only)" if n_folds < 2 else "fold"))
    # One column per group, with the group name in it: fixed columns would not
    # exist on a different dataset, and the summary would fail there.
    if not fa.empty:
        ag = (fa.groupby("group")
              .agg(n=("n_evaluated_windows", "sum"),
                   seg=("flagged_windows", "sum")).reset_index())
        ag["fraction"] = (ag.seg / ag.n).round(4)
        for _, r in ag.iterrows():
            row[f"false_alarms_{r.group}"] = float(r.fraction)
    else:
        row["group_no_false_alarms"] = ""
        print("   WARNING: no recording without fault in any "
              "dataset, the false-alarm rate of the placebo was not "
              "computed", file=sys.stderr)
    row["note"] = NOTE
    summary = pd.DataFrame([row])
    summary.to_csv(out / "mm_acceptance_placebo_summary.csv", index=False)
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
