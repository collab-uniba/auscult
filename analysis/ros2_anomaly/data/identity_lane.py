#!/usr/bin/env python3
"""
Deterministic identity and life-cycle lane, reading CSV only.

Reads the aggregates of runs (a run folder of the deposit, traces/<session>/aggregated_000.csv, or a dataset session)
and writes one events_<run>.csv per run, with one row per life-cycle event:

  BIRTH       node whose first window is > start+2 and that is absent from the run whitelist (the nodes seen in the
              first 2 windows)
  DEATH       node whose last window is < end-2 (the margin excludes the shutdown at the end of the run)
  RESPAWN     death and birth of the same name or of the PID chain (unknown_<pid> whose suffix is a PID of the dead
              node) within 6 windows: deduplicated into ONE event
  ZOMBIE      cb_count>0 with pid<=0 or rss_mb_mean<=0 for at least 3 consecutive windows, with a grace of 2 windows
              at the edges of the node's life (psutil attaches and detaches late)
  STITCH      unknown_<pid> row whose suffix matches a PID named in the same run: a PROPOSED join, the data are not
              touched
  MASS_EVENT  more than 20% of the active nodes are born or die in the same window: the individual events of the
              transient are absorbed into ONE restart event

Severity: dummy nodes and nodes of the ephemeral class (/_ros2cli_*, /orchestrator_v2, the injector and their
unknown_ continuations) are "expected"; everything else, including the continuations of real nodes and the unknowns
never named, is "to_triage".

Not in the lane: a frequency band rule on cb_count (|cb_count - spec| <= max(2, 10% spec)). The count it would take as
a specification is a constant of the idle regime of the blocks, not of the software: outside that regime it gives
12-47% false positives. It needs specifications conditioned on the regime, or nodes whose count does not depend on the
regime, and a suspension when the instrumental coverage degenerates (named nodes with cb_count 0 for whole sessions).

The input is read with deposit.read_aggregate: with the private table loaded (AUSCULT_LEGACY_NAMES) the legacy
columns, node names, block folders and run folders are translated at entry, and an unknown name stops the reading.

Usage:
    python -m ros2_anomaly.data.identity_lane --out <folder> CSV [CSV ...]
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import pandas as pd

from ros2_anomaly.data import deposit, names

# Margins and thresholds of the lane, all fixed in advance (node-area
# measurements): the settling transient after a restart is 30-80 s = 3-8 windows.
EDGE_MARGIN = 2            # grace windows at the start and end of the run
RESPAWN_WINDOWS = 6        # maximum death->birth distance for a respawn
MIN_ZOMBIE_WINDOWS = 3     # minimum length of a zombie episode
LIFE_EDGE_GRACE = 2        # windows ignored at the edges of the node's life
MASS_SHARE = 0.20          # share of active nodes that triggers the gate
MASS_MERGE = 3             # maximum gap in windows between two mass waves
ABSORB_BEFORE = 2          # absorption margin before the wave
ABSORB_AFTER = 8           # margin after: the measured settling is 3-8 windows

PROBES = {
    "/creep_probe", "/creeping_node", "/corr_thrleak", "/corr_pubratio",
    "/corr_probe", "/corr_link_sink", "/corr_link", "/corr_cpumsg",
    "/hri_dialogue_node", "/perception_logic", "/hungry_subscriber",
    "/slow_processor",
}
EPHEMERAL_EXACT = {"/orchestrator_v2"}
EPHEMERAL_PREFIXES = ("/_ros2cli_",)
# OUR service nodes, started by the collector itself: their birth is expected by construction.
INFRASTRUCTURE = {"/collector_graph_snapshot"}

EVENT_COLUMNS = ["run", "type", "node", "node_class", "severity",
                 "first_window", "last_window", "detail"]


def node_class(name: str, stitches: dict[str, str]) -> str:
    """Life-cycle class of the node; for stitchable unknowns the class is
    that of the named node the join brings them back to."""
    if name in PROBES:
        return "dummy_node"
    if name in INFRASTRUCTURE:
        return "infrastructure"
    if name in EPHEMERAL_EXACT or name.startswith(EPHEMERAL_PREFIXES):
        return "ephemeral"
    if name.startswith("unknown_"):
        target = stitches.get(name)
        if target is None:
            return "unknown"
        return "continuation:" + node_class(target, {})
    return "real"


def class_severity(cls: str) -> str:
    if cls in ("dummy_node", "ephemeral", "infrastructure") or cls in (
            "continuation:dummy_node", "continuation:ephemeral",
            "continuation:infrastructure"):
        return "expected"
    return "to_triage"


def stitching_map(df: pd.DataFrame) -> dict[str, str]:
    """Deterministic map unknown_<pid> -> named node with that PID.

    It is the same rule as the STITCH of analyse_run, exposed
    as a pure function so that build_dataset can apply it behind the
    --with-stitches flag: the numeric suffix of the unknown_ name must match a
    PID carried by a named node in the same run. If two names carried the same
    PID (never observed in the data) the last one in order of appearance wins,
    as in analyse_run. The data are not touched: the function only returns the
    proposed join.
    """
    if df.empty or "node_name" not in df.columns or "pid" not in df.columns:
        return {}
    named = df[~df["node_name"].str.startswith("unknown_")]
    name_of_pid: dict[int, str] = {}
    pid_num = pd.to_numeric(named["pid"], errors="coerce")
    valid = named[pid_num > 0]
    for name, pid in valid[["node_name", "pid"]].drop_duplicates() \
            .itertuples(index=False):
        name_of_pid[int(pid)] = name
    mapping: dict[str, str] = {}
    for name in sorted(df.loc[df["node_name"].str.startswith("unknown_"),
                              "node_name"].unique()):
        m = re.fullmatch(r"unknown_(\d+)", name)
        if m and int(m.group(1)) in name_of_pid:
            mapping[name] = name_of_pid[int(m.group(1))]
    return mapping


def load_run(path: Path) -> pd.DataFrame:
    columns = ["window_id", "node_name", "pid", "cb_count", "rss_mb_mean"]
    return deposit.read_aggregate(path)[columns]


def run_label(path: Path) -> str:
    """`<block>__<run>` in public names for a run folder of a block; otherwise the folder of the session (a dataset
    session or a long session), with the block word and the run type of a session name made public."""
    parts = path.resolve().parts
    for i in range(len(parts) - 2):
        block = names.block_folder(parts[i], strict=False)
        if names.BLOCK_FOLDER_RE.fullmatch(block):
            return block + "__" + names.run_folder(parts[i + 1])
    if path.name == "aggregated.csv":
        label = path.parent.name
    elif "traces" in parts:
        label = parts[parts.index("traces") - 1]
    else:
        label = path.parent.name
    return names.run_name(label) if names.block_number(label) is not None else label


def analyse_run(df: pd.DataFrame, run: str) -> tuple[list[dict], dict]:
    """Applies the lane to one run and returns (events, summary)."""
    events: list[dict] = []
    counts = dict(run=run, n_windows=0, n_nodes=0, births=0, deaths=0,
                  respawns=0, zombies=0, mass_events=0, stitches=0,
                  stitchable_rows=0)
    if df.empty:
        return events, counts

    rmin = int(df.window_id.min())
    rmax = int(df.window_id.max())
    counts["n_windows"] = df.window_id.nunique()
    counts["n_nodes"] = df.node_name.nunique()

    presence = df.groupby("node_name").window_id.agg(["min", "max"])

    # Named PIDs of the run: needed for the respawn chain and for the
    # stitching. A name can hold several PIDs (death and rebirth).
    named = df[~df.node_name.str.startswith("unknown_")]
    pids_of_name: dict[str, set[int]] = {}
    name_of_pid: dict[int, str] = {}
    for name, pid in named[named.pid > 0][["node_name", "pid"]] \
            .drop_duplicates().itertuples(index=False):
        pids_of_name.setdefault(name, set()).add(int(pid))
        name_of_pid[int(pid)] = name

    # STITCH: proposed join suffix -> named PID, data intact.
    stitches: dict[str, str] = {}
    rows_per_node = df.node_name.value_counts()
    for name in sorted(presence.index):
        m = re.fullmatch(r"unknown_(\d+)", name)
        if not m:
            continue
        suffix = int(m.group(1))
        target = name_of_pid.get(suffix)
        if target is None:
            continue
        stitches[name] = target
        counts["stitches"] += 1
        counts["stitchable_rows"] += int(rows_per_node[name])
        events.append(dict(
            run=run, type="STITCH", node=name,
            node_class=node_class(name, stitches),
            severity="expected",
            first_window=int(presence.loc[name, "min"]),
            last_window=int(presence.loc[name, "max"]),
            detail=f"proposed_join={target} pid={suffix} "
                   f"n_rows={int(rows_per_node[name])} (not applied)"))

    # Raw births and deaths, before the mass gate.
    whitelist = set(df[df.window_id <= rmin + EDGE_MARGIN - 1].node_name)
    births = {n: int(r["min"]) for n, r in presence.iterrows()
              if r["min"] > rmin + EDGE_MARGIN and n not in whitelist}
    deaths = {n: int(r["max"]) for n, r in presence.iterrows()
              if r["max"] < rmax - EDGE_MARGIN}

    # MASS_EVENT: if in one window more than 20% of the active nodes (run
    # median) are born or die, the transient is a restart: the individual
    # events inside the wave, with the absorption margin, collapse into a
    # single event (a restart of pal_startup produces about 190 births: they
    # must become ONE row).
    median_active = float(df.groupby("window_id").node_name.nunique().median())
    mass_threshold = MASS_SHARE * median_active
    events_per_window: dict[int, int] = {}
    for w in births.values():
        events_per_window[w] = events_per_window.get(w, 0) + 1
    for w in deaths.values():
        events_per_window[w] = events_per_window.get(w, 0) + 1
    mass_windows = sorted(w for w, k in events_per_window.items()
                          if k > mass_threshold)
    waves: list[list[int]] = []
    for w in mass_windows:
        if waves and w - waves[-1][1] <= MASS_MERGE:
            waves[-1][1] = w
        else:
            waves.append([w, w])
    for start, end in waves:
        a = start - ABSORB_BEFORE
        b = end + ABSORB_AFTER
        absorbed_births = [n for n, w in births.items() if a <= w <= b]
        absorbed_deaths = [n for n, w in deaths.items() if a <= w <= b]
        for n in absorbed_births:
            births.pop(n)
        for n in absorbed_deaths:
            deaths.pop(n)
        counts["mass_events"] += 1
        events.append(dict(
            run=run, type="MASS_EVENT", node="*", node_class="system",
            severity="to_triage", first_window=start, last_window=end,
            detail=f"restart: absorbed_births={len(absorbed_births)} "
                   f"absorbed_deaths={len(absorbed_deaths)} "
                   f"absorption=[{a},{b}] threshold={mass_threshold:.1f}"))

    # RESPAWN: a death and a birth of the same name or of the PID chain within
    # RESPAWN_WINDOWS become ONE event; no double counting.
    # Note: a true respawn under the same name is not observable here, because
    # the per-name presence merges the interval across the gap; the pair
    # visible in the data is death of the name + birth of the continuation
    # unknown_<pid> (PID chain). The check born != dead prevents a short-lived
    # node (born and dead mid-run) from pairing with itself.
    respawn: list[tuple[str, str]] = []
    used: set[str] = set()
    for dead, w_death in sorted(deaths.items(), key=lambda kv: kv[1]):
        candidates = []
        for born, w_birth in births.items():
            if born == dead or born in used:
                continue
            if not 0 <= w_birth - w_death <= RESPAWN_WINDOWS:
                continue
            m = re.fullmatch(r"unknown_(\d+)", born)
            if m and int(m.group(1)) in pids_of_name.get(dead, set()):
                candidates.append((w_birth, born))
        if candidates:
            chosen = min(candidates)[1]
            used.add(chosen)
            respawn.append((dead, chosen))
    for dead, born in respawn:
        w_death, w_birth = deaths.pop(dead), births.pop(born)
        cls = node_class(dead, stitches)
        counts["respawns"] += 1
        events.append(dict(
            run=run, type="RESPAWN", node=dead, node_class=cls,
            severity=class_severity(cls),
            first_window=w_death, last_window=w_birth,
            detail=f"reborn_as={born} death_window={w_death} "
                   f"birth_window={w_birth} (death+birth dedup)"))

    for name, w in sorted(births.items(), key=lambda kv: kv[1]):
        cls = node_class(name, stitches)
        counts["births"] += 1
        events.append(dict(
            run=run, type="BIRTH", node=name, node_class=cls,
            severity=class_severity(cls), first_window=w,
            last_window=w,
            detail=f"first_window={w} run_start={rmin}"))
    for name, w in sorted(deaths.items(), key=lambda kv: kv[1]):
        cls = node_class(name, stitches)
        counts["deaths"] += 1
        events.append(dict(
            run=run, type="DEATH", node=name, node_class=cls,
            severity=class_severity(cls), first_window=w,
            last_window=w,
            detail=f"last_window={w} run_end={rmax}"))

    # ZOMBIE: node alive for the tracing but without a process for psutil.
    # Grace of 2 windows at the edges of life: psutil attaches late at birth
    # and detaches early at death (108 named rows would be false positives
    # without the grace). One consecutive episode = ONE event.
    df_sorted = df.sort_values(["node_name", "window_id"])
    for name, g in df_sorted.groupby("node_name", sort=False):
        life = g.drop_duplicates("window_id")
        if len(life) <= 2 * LIFE_EDGE_GRACE:
            continue
        centre = life.iloc[LIFE_EDGE_GRACE:len(life) - LIFE_EDGE_GRACE]
        anomalous = (centre.cb_count > 0) & \
                    ((centre.pid <= 0) | (centre.rss_mb_mean <= 0))
        episode: list[int] = []
        windows = list(centre.window_id)
        for w, z in zip(windows, anomalous):
            if z and (not episode or w == episode[-1] + 1):
                episode.append(w)
                continue
            if len(episode) >= MIN_ZOMBIE_WINDOWS:
                _emit_zombie(events, counts, run, name, episode,
                             stitches)
            episode = [w] if z else []
        if len(episode) >= MIN_ZOMBIE_WINDOWS:
            _emit_zombie(events, counts, run, name, episode,
                         stitches)

    return events, counts


def _emit_zombie(events, counts, run, name, episode, stitches):
    cls = node_class(name, stitches)
    counts["zombies"] += 1
    events.append(dict(
        run=run, type="ZOMBIE", node=name, node_class=cls,
        severity=class_severity(cls),
        first_window=episode[0], last_window=episode[-1],
        detail=f"cb>0 with pid<=0 or rss<=0 for {len(episode)} "
               f"consecutive windows"))


def write_events(path: Path, events: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=EVENT_COLUMNS)
        w.writeheader()
        order = {"MASS_EVENT": 0, "RESPAWN": 1, "BIRTH": 2,
                 "DEATH": 3, "ZOMBIE": 4, "STITCH": 5}
        for e in sorted(events, key=lambda e: (order[e["type"]],
                                               e["first_window"],
                                               e["node"])):
            w.writerow(e)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("csv", nargs="+", type=Path,
                    help="aggregated_000.csv or aggregated.csv of the runs")
    ap.add_argument("--out", type=Path, required=True,
                    help="results directory (events + summary)")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    for path in args.csv:
        run = run_label(path)
        events, counts = analyse_run(load_run(path), run)
        write_events(args.out / f"events_{run}.csv", events)
        summary_rows.append(counts)
        print(f"{run}: births={counts['births']} deaths={counts['deaths']} "
              f"respawn={counts['respawns']} zombie={counts['zombies']} "
              f"mass={counts['mass_events']} stitches={counts['stitches']}")

    with open(args.out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
