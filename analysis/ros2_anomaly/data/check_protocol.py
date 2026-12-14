#!/usr/bin/env python3
"""
Check of the anti-oracle protocol on a dataset built by build_dataset.py.

If a dummy node starts a fixed time before the injection and stops at its end, its derived d30_* columns are born at
the onset and die with the end of the fault: their mere presence is a perfect oracle (VUS-PR 1.0). This script checks
that a dataset carries neither that oracle nor the recipient leak (columns that enter the reference with a handful of
observations). Three checks:

  (a) ORACLE DEATH. For every fault run, the distance in windows between birth and death of every dummy node (and the
      birth of its d30_*) and onset and end of the labelled segment. Below MIN_DISTANCE_WINDOWS it is FAIL.
  (b) SUPPORT. For every metric column of a dummy node in the fault runs, the valid observations in the reference of
      the protocol, in four classes:
        - node or column ABSENT (support 0 with a sparse node, or a column not in the reference): FAIL, a recipient leak;
        - BELOW THRESHOLD (0 < n < MIN_REFERENCE_SUPPORT): FAIL;
        - ZERO SCALE (full support but a constant value, or a column never filled while the node is full in the
          reference): WARNING, not FAIL. A measured zero is an observation: the sink that receives and does not publish
          has pub_count zero for its whole life (the collector writes NA when the counter is zero, the pool writes 0.0).
          The median exists and the MAD is zero: the scale must be floored, not rejected;
        - ok: support >= threshold and values that are not constant.
      The coordinate and pass-through columns (COORDINATE_COLUMNS of build_dataset.py) are not metrics and do not count.
  (c) PRESENCE MODEL. The model that scores 1 where the d30 columns of the dummy node exist and 0 elsewhere. If its
      VUS-PR is not close to the null model, the presence of the columns is still an oracle: FAIL.

On data recorded without the anti-oracle protocol this script must fail (distance 0 on the death and on the birth of
the d30, VUS-PR 1.0): that expected failure is the test of the checker itself.

Usage:
    python -m ros2_anomaly.data.check_protocol --dataset <dataset> [--protocols P0 P1 P2]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ros2_anomaly.evaluation.vus_pr import vus_pr  # noqa: E402

# The columns that are not metrics (coordinates, pid and pass-through columns) and PROBE_PREFIXES live in build_dataset.py and
# are imported from there, so that there is one truth: build_dataset uses PROBE_PREFIXES for the rule on misplaced
# dummy nodes and this checker for the checks a/b/c. build_dataset.py has no side effects at import, and it cannot
# import from here without a cycle.
from ros2_anomaly.data.build_dataset import COORDINATE_COLUMNS, PROBE_PREFIXES  # noqa: E402
from ros2_anomaly.data import deposit, names  # noqa: E402

# ── Protocol thresholds ───────────────────────────────────────────────────────
# Declared and commented here, not scattered in the code.
#
# MIN_DISTANCE_WINDOWS: birth and death of a probe must be at least 4 windows
# away from onset and end of the labelled segment. With the tolerance of the
# range-aware metrics (half an event), a coincidence within 3 windows can
# still be exploited by a presence model.
MIN_DISTANCE_WINDOWS = 4
# MIN_REFERENCE_SUPPORT: minimum valid observations per probe column in the
# reference. 45 windows = 7.5 minutes of statistics: below that, median and
# MAD of a d30 are noise (the measured limit case is the d30 of the
# corr_broken_link sink that entered the reference with a single
# observation). The christening follows from this: 30 windows of d30 latency
# + 45 of support = 75 windows minimum life of the probe in the 00_baseline.
MIN_REFERENCE_SUPPORT = 45
# ORACLE_THRESHOLD: the VUS-PR of the presence model must stay within this
# distance from the null model (mean of random scores on the same run). 0.15
# absorbs the variance of the null on short runs without leaving room for a
# real oracle, which sits at 1.0.
ORACLE_THRESHOLD = 0.15
N_NULLS = 100          # random scores to estimate the null model
NULL_SEED = 20260812  # reproducibility

WINDOW_S = 10.0

# Coordinates + pid + schema 2 pass-through columns (schema_version,
# attribution_source, psutil_owner, generation): they are not metrics and the
# support is not computed on them. Single source: build_dataset.py.
NOT_METRIC_COLUMNS = set(COORDINATE_COLUMNS)


# The prefixes that identify a dummy node are PROBE_PREFIXES of build_dataset.py (imported above): the anti-oracle
# check (c) verifies that the PRESENCE of a dummy node carries no information about the label, and a dummy node that
# escapes the list skips the check silently. Every new dummy node is added THERE; `check_probe_names` below flags the
# suspicious names that do not appear. The classic dummy nodes of the injector with an exact name (/perception_logic,
# /slow_processor, ...: INJECTOR_PROBES_EXACT in build_dataset.py) are NOT in this list on purpose: adding them would
# trigger check (b) on every node_cpu_runaway and callback_slowdown run in P1, P2 and P3 (the dummy node is never in
# the reference), which is true but is a protocol choice to be taken separately.


def is_probe(node_name: str) -> bool:
    """The probes of the protocol, by the prefix declared in PROBE_PREFIXES."""
    return any(pre in node_name for pre in PROBE_PREFIXES)


def check_probe_names(node_names) -> list[str]:
    """Nodes that LOOK like probes but are not in PROBE_PREFIXES.

    Deliberately wide heuristic: better a false alarm here than a probe that
    skips the anti-oracle check without anybody noticing. The caller must
    STOP, not print a warning.
    """
    suspicious = ("probe", "dummy", "inject", "degrad", "flood", "leak", "creep")
    return sorted({
        n for n in node_names
        if not is_probe(n) and any(s in n.lower() for s in suspicious)
    })


def load_session(dataset: Path, name: str, cache: dict) -> pd.DataFrame:
    """A session of the dataset in public names: deposit.read_aggregate translates the legacy columns and node names
    when the private table is loaded, and stops on a column that is not public."""
    if name not in cache:
        cache[name] = deposit.read_aggregate(dataset / name / "aggregated_000.csv")
    return cache[name]


def shown(name: str) -> str:
    """The public name of a run or session for the messages; a name without a block (a pool) is shown as found."""
    return names.run_name(name) if names.block_number(name) is not None else name


def interval(meta: dict) -> tuple[int, int]:
    """(onset, end) as window INDICES relative to the first observed one."""
    rng = meta["anomaly"]["time_range_seconds"]
    a, b = rng.split("-")
    return int(float(a) // WINDOW_S), int(float(b) // WINDOW_S)


def node_positions(df: pd.DataFrame, node: str, first: int) -> pd.DataFrame:
    d = df[df["node_name"] == node]
    return d.assign(pos=d["window_id"].astype(int) - first)


def check_run(dataset: Path, proto: str, run_dir: Path,
              cache: dict, null_cache: dict) -> dict:
    meta = json.loads((run_dir / "meta.json").read_text())
    test_name = Path(meta["input_session"]).name
    ref_folder = Path(meta["baseline_session"]).name
    ref_name = shown(ref_folder)
    df = load_session(dataset / "sessions", test_name, cache)
    first = int(df["window_id"].min())
    onset, end = interval(meta)
    n_pos = int(df["window_id"].max()) - first + 1

    probes = sorted(n for n in df["node_name"].unique() if is_probe(n))
    outcome = {"run": shown(run_dir.name), "proto": proto, "dummy_nodes": probes,
               "fail": [], "warnings": [], "info": []}
    if not probes:
        outcome["info"].append("no dummy node: checks a/b/c not applicable")
        return outcome

    d30_cols = [c for c in df.columns if c.startswith("d30_")]

    # ── (a) birth and death against onset and end ──
    for node in probes:
        d = node_positions(df, node, first)
        birth, death = int(d["pos"].min()), int(d["pos"].max())
        d30_birth = None
        if d30_cols:
            valid = d[d[d30_cols].notna().any(axis=1)]
            if not valid.empty:
                d30_birth = int(valid["pos"].min())
        checks = [("birth", birth, onset), ("death", death, end)]
        if d30_birth is not None:
            checks.append(("d30_birth", d30_birth, onset))
        for label, event, reference in checks:
            dist = abs(event - reference)
            text = (f"{node} {label}={event} vs "
                    f"{'onset' if 'birth' in label else 'end'}="
                    f"{reference} (distance {dist})")
            if dist < MIN_DISTANCE_WINDOWS:
                outcome["fail"].append(f"(a) {text} < {MIN_DISTANCE_WINDOWS}")
            else:
                outcome["info"].append(f"(a) {text}")

    # ── (b) support in the reference for the probe columns ──
    # The reference of P0 is the pre-injection segment of the run itself,
    # which is short BY CONSTRUCTION (the life of the probe before the
    # degradation is its warm-up, 400-600 s plus the jitter, hence fewer than
    # 45 valid d30). There the sparse support is not the recipient leak but the
    # nature of protocol P0, and P0 is still covered by checks (a) and (c): so
    # on a __pre reference the defect is REPORTED without rejecting. On the
    # real references (00_baseline, long sessions, pool) support below
    # threshold is FAIL, and it is the reason for christening the probes in
    # the 00_baseline.
    pre_ref = ref_name.endswith("__pre")
    df_ref = load_session(dataset / "sessions", ref_folder, cache)
    for node in probes:
        d_test = df[df["node_name"] == node]
        d_ref = df_ref[df_ref["node_name"] == node]
        columns = [c for c in df.columns
                   if c not in NOT_METRIC_COLUMNS
                   and d_test[c].notna().any()]
        target = outcome["info"] if pre_ref else outcome["fail"]
        pre_note = " [warning only: __pre reference, short by construction]" \
            if pre_ref else ""
        if d_ref.empty:
            target.append(
                f"(b) {node} ABSENT from the reference {ref_name}: "
                f"support 0 on {len(columns)} columns{pre_note}")
            continue
        n_ref_rows = len(d_ref)
        absent, below_threshold, zero_scale = [], [], []
        for c in columns:
            if c not in d_ref.columns:
                # metric column entirely absent from the reference CSV
                absent.append((c, 0))
                continue
            support = int(d_ref[c].notna().sum())
            if support == 0:
                if n_ref_rows >= MIN_REFERENCE_SUPPORT:
                    # structural zero: the node is full in the reference but
                    # the column is never filled (the collector writes NA when
                    # the counter is zero: pub_count of the sink that receives
                    # and does not publish). Measured observations, constant
                    # value zero: zero scale, not absence.
                    zero_scale.append((c, n_ref_rows))
                else:
                    absent.append((c, 0))
            elif support < MIN_REFERENCE_SUPPORT:
                below_threshold.append((c, support))
            elif d_ref[c].nunique(dropna=True) <= 1:
                # full support but zero variance: zero MAD, dangerous for the
                # scale even though it is not a recipient leak
                zero_scale.append((c, support))
        if absent:
            names = ", ".join(c for c, _ in absent[:4])
            target.append(
                f"(b) {node} in {ref_name}: {len(absent)} columns ABSENT "
                f"from the reference (support 0): {names}"
                f"{', ...' if len(absent) > 4 else ''}{pre_note}")
        if below_threshold:
            worst = ", ".join(f"{c}={s}" for c, s in below_threshold[:4])
            target.append(
                f"(b) {node} in {ref_name}: {len(below_threshold)} columns "
                f"BELOW THRESHOLD (0 < n < {MIN_REFERENCE_SUPPORT}): "
                f"{worst}{', ...' if len(below_threshold) > 4 else ''}"
                f"{pre_note}")
        if zero_scale:
            detail = ", ".join(f"{c}={s}" for c, s in zero_scale[:4])
            outcome["warnings"].append(
                f"(b) WARNING {node} in {ref_name}: {len(zero_scale)} "
                f"columns with zero scale in the reference: the floor is needed "
                f"({detail}{', ...' if len(zero_scale) > 4 else ''})")
        if not absent and not below_threshold:
            outcome["info"].append(
                f"(b) {node} in {ref_name}: "
                f"{len(columns) - len(zero_scale)} columns with support >= "
                f"{MIN_REFERENCE_SUPPORT} and live scale"
                f"{f', {len(zero_scale)} with zero scale (warning)' if zero_scale else ''}")

    # ── (c) the presence model ──
    # Score 1 when in that window AT LEAST one probe d30 EXISTS, 0 otherwise.
    # It looks at no value: only at the presence of the columns.
    if d30_cols:
        score = np.zeros(n_pos)
        for node in probes:
            d = node_positions(df, node, first)
            valid = d[d[d30_cols].notna().any(axis=1)]
            score[valid["pos"].to_numpy()] = 1.0
        y = np.zeros(n_pos, dtype=int)
        y[max(onset, 0):min(end, n_pos - 1) + 1] = 1
        if y.sum() and score.std() > 0:
            v_pres = vus_pr(score, y)
            key = (n_pos, int(y.sum()), onset)
            if key not in null_cache:
                rng = np.random.default_rng(NULL_SEED)
                null_cache[key] = float(np.mean(
                    [vus_pr(rng.random(n_pos), y) for _ in range(N_NULLS)]))
            v_null = null_cache[key]
            text = (f"presence model: VUS-PR {v_pres:.3f} against "
                    f"null {v_null:.3f}")
            if v_pres > v_null + ORACLE_THRESHOLD:
                outcome["fail"].append(
                    f"(c) {text}: the presence of the d30 is still an oracle")
            else:
                outcome["info"].append(f"(c) {text}")
        else:
            outcome["info"].append(
                "(c) degenerate presence model (d30 always present or "
                "never): no presence oracle in this run")

    return outcome


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--protocols", nargs="+", default=None,
                    help="default: all the P* folders present in the dataset "
                         "(P0, P1, P2 and also the pools P3, P4)")
    ap.add_argument("-v", "--verbose", action="store_true",
                    help="also print the checks that passed")
    args = ap.parse_args(argv)

    dataset = args.dataset.expanduser()
    if not (dataset / "sessions").is_dir():
        print(f"dataset not found in {dataset}", file=sys.stderr)
        return 2
    # All the protocols present, not a fixed list: the current dataset also
    # has P3 and P4 (pool references), and the recipient leak must be looked
    # for there too. The format of the meta.json is identical.
    protocols = args.protocols or sorted(
        p.name for p in dataset.iterdir()
        if p.is_dir() and p.name.startswith("P") and p.name != "sessions")

    cache: dict = {}
    null_cache: dict = {}
    n_fail = n_ok = n_without = n_warnings = 0
    # Check (c) depends only on the test session, so it is evaluated once per
    # run and not once per protocol: here we keep track of the runs already
    # seen so as not to repeat the output.
    seen_c: set[str] = set()

    for proto in protocols:
        for run_dir in sorted((dataset / proto).iterdir(), key=lambda d: shown(d.name)):
            if not (run_dir / "meta.json").is_file():
                continue
            outcome = check_run(dataset, proto, run_dir, cache, null_cache)
            if not outcome["dummy_nodes"]:
                n_without += 1
                continue
            # (a) and (c) are identical in every protocol: they are printed
            # only the first time the run appears. (b) depends on the reference.
            first_time = outcome["run"] not in seen_c
            seen_c.add(outcome["run"])
            fail_lines = [r for r in outcome["fail"]
                          if r.startswith("(b)") or first_time]
            info_lines = [r for r in outcome["info"]
                          if r.startswith("(b)") or first_time]
            # the warnings all come from (b), which depends on the reference:
            # they are printed for every protocol, without counting as FAIL
            warning_lines = list(outcome["warnings"])
            n_warnings += len(warning_lines)
            if outcome["fail"]:
                n_fail += 1
            else:
                n_ok += 1
            if fail_lines or warning_lines or args.verbose:
                status = "FAIL" if outcome["fail"] else "PASS"
                print(f"[{status}] {proto}/{outcome['run']}")
                for r in fail_lines:
                    print(f"       {r}")
                for r in warning_lines:
                    print(f"       {r}")
                if args.verbose:
                    for r in info_lines:
                        print(f"       ok: {r}")

    print()
    print(f"== protocol check: {n_ok} runs PASS, {n_fail} runs FAIL, "
          f"{n_without} without dummy nodes (not applicable), "
          f"{n_warnings} zero-scale warnings")
    if n_fail:
        print("== the dataset still contains the oracle or the recipient "
              "leak: on data recorded without the anti-oracle protocol this "
              "is the EXPECTED outcome")
        return 1
    if n_ok == 0:
        print("== no run with dummy nodes: empty check, not a success")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
