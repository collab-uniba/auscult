#!/usr/bin/env python3
"""
Build the datasets of the sham runs of the development boots from the Auscult deposit.

In a sham run the injector drew the position of a fault, wrote the fault in anomaly_log.json and applied nothing: the
dataset builder discards it as a sham control. The sham datasets keep the sham runs of the development boots as runs
with a fault, over the interval the injector wrote, next to the other runs and the baselines of the same blocks, with
every node and the real machine, so that a detector can be judged on recordings in which nothing happened. One dataset
per machine: shams_tiago, shams_tiago_pro, shams_simulation.

THE CHOICE (blocks.tsv and runs.tsv of the deposit, nothing else)
  shams   the sham_stack_node runs kept by the analysis in the development blocks of the machine
  blocks  every block with a sham, then, only while the boots are fewer than MIN_BOOTS, the development blocks in name
          order that have a baseline, no saturation run, no run left out by the analysis other than an aggregate never
          decoded, and a boot not yet present

THE DATASET (the layout of build_dataset.py, legs P0 and P1)
  the baselines of the chosen blocks first, then their runs, with the cleaning of the launch datasets (derived
  features, no stitches, our nodes dropped, minimum column support 45, at least one clean window before the
  injection, the declared exclusions of build_launch_dataset.py)
  a sham run becomes a run with a fault: its interval is the one the injector wrote, computed as in
  anomaly_range_seconds without the sham branch; `sham` stays false in its entry (the meter and the bench would skip
  the run) and `recorded_sham` is true
  P1           robots: the baseline of the block; simulation: the baseline of ANOTHER chosen block, the closest by date
  long cleans  every chosen block also gives its baseline as a clean run, with the rule of the launch datasets
               (__pre of n_pre windows with ceil(0.6 n_pre) = ceil(0.6 x the median of n_pre_windows of the runs of
               the machine)); the median does not count the shams, which are not runs in the launch datasets
  boots        from the provenance_pre.json of the recordings, with boot_instant and group_boots of build_dataset.py;
               the provenance files are copied into archive/<machine>/blocks/, the source of the manifest, where
               evaluation.attribution.logical_cores looks for them
  registers    a perimeter, a launch registry and a fold assignment of the dataset alone, written and anchored with
               the launch code (perimeter.py, fold_assignment.py), and the empty list of sealed runs, so that the bench,
               the meter and the lanes read the dataset as a launch dataset (with PERIMETER_TEST_MODE=1)

Output, for every machine:
    <out>/<dataset>/root/<dataset>/   sessions/, P0/, P1/, folds.json, manifest.json
    <out>/<dataset>/registers/        boot_perimeter.json, launch_registry.json, fold_assignment.json (with its
                                      .sha256), sealed.json
    <out>/<dataset>/archive/<machine>/blocks/<block>/<run>/provenance_pre.json

Usage:
    python -m ros2_anomaly.data.build_sham_datasets choose --data <deposit> [--machines tiago,tiago_pro,simulation]
    python -m ros2_anomaly.data.build_sham_datasets build --data <deposit> --out <folder> [--machines ...]
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from ros2_anomaly.data import build_dataset as bd
from ros2_anomaly.data import deposit, names
from ros2_anomaly.data.build_launch_dataset import ADDED_TO_CATALOG, EXCLUDED, REFERENCE_SHARE, _closest, n_pre_for
from ros2_anomaly.evaluation.event_metrics import fault_class

MACHINES = ("tiago", "tiago_pro", "simulation")
DATASET_OF = {"tiago": "shams_tiago", "tiago_pro": "shams_tiago_pro", "simulation": "shams_simulation"}
SHAM_TYPE = "sham_stack_node"
MIN_BOOTS = 5
MIN_COLUMN_SUPPORT = 45
MIN_PRE_WINDOWS = 1
STRATUM_OF_CLASS = {"Step": "step", "Broken Correlation": "broken_correlation", "Slow Drift": "slow_drift"}
STRATUM_ORDER = ("step", "broken_correlation", "slow_drift", "long_clean")   # the last one a block holds wins
GUARDIAN_STOP = "guardian.stop"
SHAM_NOTE = ("sham run of a development boot: the injector wrote a fault at the drawn position and applied nothing; "
             "the sham dataset keeps it as a run with a fault")
DATASET_NOTE = ("sham dataset: the sham runs of the development boots kept as runs with a fault, with the other runs "
                "and the baselines of the same blocks, every node")


# ---------------------------------------------------------------- the choice
def choose(data_root: Path, machine: str) -> dict:
    """The shams and the blocks of the sham dataset of a machine, from blocks.tsv and runs.tsv only.

    Returns shams (run keys), blocks (block folder names, in the order of the choice), added (the block numbers taken
    to reach MIN_BOOTS), left_out ({block number: reason} for the blocks tried and not taken), boots, and folder
    ({block number: folder of the deposit})."""
    if machine not in MACHINES:
        raise ValueError(f"{machine}: not a machine of the deposit {MACHINES}")
    blocks = deposit.blocks_table(data_root)
    runs = deposit.runs_table(data_root)
    dev = {int(b["block"]): b for b in blocks if b["machine"] == machine and b["role"] == "development"}
    per_block: dict[int, list[dict]] = {}
    for r in runs:
        if r["machine"] == machine and int(r["block"]) in dev:
            per_block.setdefault(int(r["block"]), []).append(r)
    folder_name = {n: Path(dev[n]["folder"]).name for n in dev}
    shams = sorted((folder_name[n], r["run"]) for n, lst in per_block.items() for r in lst
                   if r["type"] == SHAM_TYPE and r["kept_by_analysis"] == "yes")
    with_sham = sorted({int(r["block"]) for lst in per_block.values() for r in lst
                        if r["type"] == SHAM_TYPE and r["kept_by_analysis"] == "yes"}, key=lambda n: folder_name[n])
    chosen = list(with_sham)
    boots = {dev[n]["boot"] for n in chosen}
    added, left_out = [], {}
    for n in sorted(dev, key=lambda n: folder_name[n]):
        if len(boots) >= MIN_BOOTS:
            break
        if n in chosen:
            continue
        lst = per_block.get(n, [])
        kept = [r for r in lst if r["kept_by_analysis"] == "yes"]
        if not any(r["type"] == "baseline" for r in kept):
            left_out[n] = "no baseline"
        elif any(r["type"].startswith("saturate_") for r in lst):
            left_out[n] = "saturation"
        elif any(r["kept_by_analysis"] == "no" and r["reason_not_kept"] != deposit.EMPTY_AGGREGATE_REASON for r in lst):
            left_out[n] = "a run left out by the analysis"
        elif dev[n]["boot"] in boots:
            left_out[n] = "boot already present"
        else:
            chosen.append(n)
            added.append(n)
            boots.add(dev[n]["boot"])
    if len(boots) < MIN_BOOTS:
        raise SystemExit(f"{machine}: only {len(boots)} boots, {MIN_BOOTS} needed")
    return dict(shams=[f"{b}__{run}" for b, run in shams], blocks=[folder_name[n] for n in chosen], added=added,
                left_out=left_out, boots=len(boots), folder={n: dev[n]["folder"] for n in chosen})


# ---------------------------------------------------------------- one block
def _interval(run_dir: Path, df: pd.DataFrame):
    """anomaly_range_seconds with the belts of the launch datasets (declared exclusions, guardian stop) and the sham
    rule: (range, info, is_sham). A saturation run is discarded (the sham datasets do not take saturations)."""
    rng, info = bd.anomaly_range_seconds(run_dir, df)
    key = f"{run_dir.parent.name}__{run_dir.name}"
    if key in EXCLUDED:
        return None, {**info, "reason": EXCLUDED[key]}, False
    if (run_dir / GUARDIAN_STOP).exists():
        return None, {**info, "reason": f"excluded: stop by the guardian ({GUARDIAN_STOP})"}, False
    if str(info.get("anomaly_type") or "").startswith("saturate_"):
        return None, {**info, "reason": "saturation: not taken by the sham datasets"}, False
    if rng is None and info.get("sham") and info.get("return_code") == 3 \
            and str(info.get("reason", "")).endswith("sham control"):
        a = bd._first_anomaly(run_dir)
        first = df.sort_values("window_id").iloc[0]
        t_first = bd.ns_of(str(first["window_start"]))
        s_rel = (int(a["start_ns"]) - t_first) / 1e9
        e_rel = (int(a["end_ns"]) - t_first) / 1e9
        if e_rel <= 0 or (e_rel - s_rel) < bd.WINDOW_SECONDS:
            return None, {**info, "reason": "sham without duration or outside the session"}, False
        deg = a.get("degradation") or {}
        info = {k: v for k, v in info.items() if k != "reason"}
        info.update({"sham": False, "recorded_sham": True,
                     "imitated_mechanism": (deg.get("parameters") or {}).get("declared_mechanism") or deg.get("mechanism"),
                     "recorded_command": a.get("command"), "sham_note": SHAM_NOTE})
        return f"{max(s_rel, 0.0):.0f}-{e_rel:.0f}", info, True
    return rng, info, False


def _baseline(data_root, out, man, block, machine, simulation, support, dropped):
    sessions = out / "sessions"
    base_dir = block / "00_baseline"
    base_csvs = deposit.aggregates(base_dir)
    base_name = f"{block.name}__baseline"
    if not base_csvs:
        man["expected_empty"].append(f"{block.name}: no baseline")
        return None
    st: dict = {}
    df = bd.load_clean(base_csvs, base_name, derived=True, stitches=False, stats=st, own_nodes=True)
    dropped.append(st)
    if bd.no_callbacks(df):
        man["without_callbacks"].append(base_name)
        return None
    info = bd.write_session(df, sessions / base_name)
    support[base_name] = bd.under_supported_columns(df, MIN_COLUMN_SUPPORT)
    sc = bd.copy_sidecar(bd.sidecar_sources(base_csvs, base_dir, data_root), sessions / base_name)
    if sc:
        st["sidecar"] = sc
    man["sessions"][base_name] = {**info, **st, "origin": str(base_dir),
                                  **({"machine_class": "simulation"} if simulation else {}), "machine": machine}
    return base_name


def _runs(data_root, out, man, block, machine, simulation, baselines, support, dropped, shams, empty_aggregates):
    """The runs of a block with the robot branch (P0, P1 on the baseline of the block) or the simulation branch (P0,
    P1 on the baseline of the closest other block) of build_dataset.py; no P2, P3 or P4."""
    sessions = out / "sessions"
    catalogue = bd.SIM_EVALUATION_CATALOG | ADDED_TO_CATALOG
    cls = {"machine_class": "simulation"} if simulation else {}
    for run_dir in deposit.run_folders(block):
        if run_dir.name.startswith("00_") or run_dir.name in bd.NOT_RUN_FOLDERS:
            continue
        key = f"{block.name}__{run_dir.name}"
        csvs = deposit.aggregates(run_dir)
        if not csvs:
            if (machine, names.block_number(block.name), run_dir.name) in empty_aggregates:
                man["discarded"][key] = bd.NO_CALLBACKS_REASON
                man["without_callbacks"].append(key)
            else:
                man["discarded"][key] = "no aggregated_000.csv"
            continue
        st: dict = {}
        df = bd.load_clean(csvs, key, derived=True, stitches=False, stats=st, own_nodes=True,
                           target=bd.run_target(run_dir))
        dropped.append(st)
        if df.empty:
            man["discarded"][key] = "empty csv after cleaning"
            continue
        if bd.no_callbacks(df):
            man["discarded"][key] = bd.NO_CALLBACKS_REASON
            man["without_callbacks"].append(key)
            continue
        rng, info, sham = _interval(run_dir, df)
        if rng is None:
            man["discarded"][key] = info.get("reason", "no ground truth")
            continue
        if simulation and info.get("anomaly_type") not in catalogue:
            man["discarded"][key] = f"anomaly {info.get('anomaly_type')} outside the simulation evaluation catalogue"
            continue
        test_name = f"{key}__test"
        t_info = bd.write_session(df, sessions / test_name)
        sc = bd.copy_sidecar(bd.sidecar_sources(csvs, run_dir, data_root), sessions / test_name)
        if sc:
            st["sidecar"] = sc
        man["sessions"][test_name] = {**t_info, **st, "origin": str(run_dir), **cls, "machine": machine}
        a = bd._first_anomaly(run_dir)
        pre, _ = bd.split_pre_injection(df, int(a["start_ns"]))
        n_pre = pre["window_id"].nunique() if not pre.empty else 0
        entry = {**info, "test_session": test_name, "protocols": [], **cls, "machine": machine}
        if simulation:
            entry["anti_oracle_protocol"] = "protocol" in a
            if "protocol" in a:
                entry["protocol"] = a["protocol"]
        if n_pre >= MIN_PRE_WINDOWS:
            pre_name = f"{key}__pre"
            p_info = bd.write_session(pre, sessions / pre_name)
            support[pre_name] = bd.under_supported_columns(pre, MIN_COLUMN_SUPPORT)
            man["sessions"][pre_name] = {**p_info, "origin": str(run_dir), **cls, "machine": machine}
            bd._write_meta(out / "P0" / key, pre_name, test_name, rng, support.get(pre_name), MIN_COLUMN_SUPPORT)
            entry["protocols"].append("P0")
        else:
            entry["p0_skipped"] = f"only {n_pre} clean windows before the injection"
        if not simulation:
            base_name = baselines.get(block.name)
            if base_name:
                bd._write_meta(out / "P1" / key, base_name, test_name, rng, support.get(base_name), MIN_COLUMN_SUPPORT)
                entry["protocols"].append("P1")
            entry["p2_skipped"] = f"no long session A for machine {machine}"
        else:
            others = [b for b in baselines if b != block.name]
            if others:
                chosen = _closest(block.name, others)
                bd._write_meta(out / "P1" / key, baselines[chosen], test_name, rng, support.get(baselines[chosen]),
                               MIN_COLUMN_SUPPORT)
                entry["p1_reference"] = baselines[chosen]
                entry["protocols"].append("P1")
            else:
                entry["p1_skipped"] = "no other simulation block with a baseline"
            entry["p2_skipped"] = "simulation D sessions not built (P2 is not a leg of the sham datasets)"
            entry["p3_skipped"] = "simulation pool not built (P3 is not a leg of the sham datasets)"
        entry["n_pre_windows"] = int(n_pre)
        entry["range_seconds"] = rng
        man["runs"][key] = entry
        if sham:
            shams.append(key)


def _long_cleans(out: Path, man: dict, blocks: list[str], machine: str, support: dict) -> dict:
    """The baseline of every chosen block as a clean run, with the rule of the long cleans of the launch datasets; the
    median of n_pre_windows is taken over the runs of the machine that are not long cleans and not shams."""
    sessions = out / "sessions"
    sess = man["sessions"]
    npre = [int(e["n_pre_windows"]) for e in man["runs"].values()
            if e.get("machine") == machine and e.get("n_pre_windows") is not None and not e.get("long_clean")
            and not e.get("recorded_sham")]
    if not npre:
        raise SystemExit(f"{machine}: no run with n_pre_windows, R cannot be computed")
    med = float(np.median(npre))
    R = int(math.ceil(REFERENCE_SHARE * med - 1e-9))
    n_pre = n_pre_for(R, med)
    done = {}
    for block in blocks:
        base, key = f"{block}__baseline", f"{block}__long_clean"
        if base not in sess:
            man["discarded"][key] = f"baseline {base} not written"
            continue
        d = pd.read_csv(sessions / base / "aggregated_000.csv", float_precision="round_trip", low_memory=False)
        w0 = int(d["window_id"].min())
        d["window_id"] = d["window_id"] - w0
        ws = np.sort(d["window_id"].unique())
        if len(ws) <= n_pre:
            man["discarded"][key] = (f"{len(ws)} windows, not more than n_pre {n_pre} (rule of the long cleans of the "
                                     f"launch: median of n_pre {med}, R {R})")
            continue
        pre = d[d["window_id"].isin(ws[:n_pre])]
        pre_name, test_name = f"{key}__pre", f"{key}__test"
        base_dir = Path(sess[base]["origin"])
        t_info = bd.write_session(d, sessions / test_name)
        sc = bd.copy_sidecar(sorted({c.parent for c in base_dir.glob("traces/*/aggregated_000.csv")} | {base_dir}),
                             sessions / test_name)
        sess[test_name] = {**t_info, **({"sidecar": sc} if sc else {}), "origin": sess[base]["origin"],
                           "machine": machine, "long_clean": True}
        p_info = bd.write_session(pre, sessions / pre_name)
        sess[pre_name] = {**p_info, "origin": sess[base]["origin"], "machine": machine, "long_clean": True}
        under = bd.under_supported_columns(pre, MIN_COLUMN_SUPPORT)
        support[pre_name] = under
        bd._write_meta(out / "P0" / key, pre_name, test_name, None, under, MIN_COLUMN_SUPPORT)
        mp = out / "P0" / key / "meta.json"
        meta = json.loads(mp.read_text())
        meta["long_clean"] = True
        mp.write_text(json.dumps(meta, indent=2))
        judged = int((ws >= R).sum())
        man["runs"][key] = {
            "anomaly_type": "none", "long_clean": True, "sham": False, "route": None,
            "start_seconds": None, "end_seconds": None, "duration_s": None, "range_seconds": None,
            "first_window_id": 0, "test_session": test_name, "protocols": ["P0"], "machine": machine,
            "n_pre_windows": int(n_pre), "reference_windows": R, "machine_median_n_pre_windows": med,
            "runs_in_median": len(npre), "baseline_windows": int(len(ws)), "judged_windows": judged,
            "judged_hours": round(judged * bd.WINDOW_SECONDS / 3600.0, 4),
            "baseline": base, "window_id_shift": w0,
            "discarded_shams": sorted(k for k in man["discarded"] if k.split("__", 1)[0] == block),
        }
        done[key] = {"n_pre": n_pre, "R": R, "windows": int(len(ws))}
    return {"median_n_pre": med, "R": R, "n_pre": n_pre, "done": done}


# ---------------------------------------------------------------- the dataset
def _sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _md5(p: Path) -> str:
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def build(data_root: Path, out_root: Path, machine: str) -> dict:
    """Writes the sham dataset of a machine and its registers under out_root/<dataset>/; returns the manifest."""
    choice = choose(data_root, machine)
    ds = DATASET_OF[machine]
    top = Path(out_root) / ds
    if top.exists():
        raise SystemExit(f"{top} exists: the builder never writes over a dataset")
    out = top / "root" / ds
    archive = top / "archive"
    simulation = deposit.machine_class(machine) == "simulation"
    out.mkdir(parents=True)
    empty_aggregates = deposit.empty_aggregate_runs(data_root)
    man = {"generated": datetime.now().isoformat(timespec="seconds"), "source": str(archive),
           "machines": [{"name": machine, "class": "simulation" if simulation else "robot",
                         "blocks_folder": str(Path(data_root) / machine)}],
           "rules": {"dropped_nodes": sorted(bd.DROP_NODES) + [x + "*" for x in bd.DROP_NODE_PREFIXES],
                     "own_nodes": {"active": True, "exact": sorted(bd.OWN_NODES_EXACT),
                                   "prefixes": list(bd.OWN_NODE_PREFIXES),
                                   "misplaced_dummy_nodes": ("the dummy nodes (PROBE_PREFIXES and INJECTOR_PROBES_EXACT) "
                                                             "stay only in the runs they are the target of; in the "
                                                             "references they all stay")},
                     "dropped_columns": sorted(bd.DROP_COLUMNS), "phantom_rows": [list(r) for r in bd.PHANTOM_ROWS],
                     "window_seconds": bd.WINDOW_SECONDS, "derived_features": list(bd.DERIVED_COLUMNS),
                     "stitches": False, "simulation_blocks": simulation, "minimum_column_support": MIN_COLUMN_SUPPORT,
                     "min_pre_windows": MIN_PRE_WINDOWS},
           "sessions": {}, "runs": {}, "discarded": {}, "expected_empty": [], "without_callbacks": []}
    block_dirs = [Path(data_root) / choice["folder"][names.block_number(b)] for b in choice["blocks"]]
    support, dropped, shams, baselines = {}, [], [], {}
    for block in block_dirs:                     # the baselines first: P1 of the simulation wants all of them
        b = _baseline(data_root, out, man, block, machine, simulation, support, dropped)
        if b:
            baselines[block.name] = b
    for block in block_dirs:
        _runs(data_root, out, man, block, machine, simulation, baselines, support, dropped, shams, empty_aggregates)
    long_cleans = _long_cleans(out, man, choice["blocks"], machine, support)
    # boots: the provenance of the recordings, as the launch builder reads them; for a long clean, all the
    # provenance files of its block
    instants, cores = {}, set()
    for key, e in man["runs"].items():
        block_name, _, run = key.partition("__")
        block = Path(data_root) / choice["folder"][names.block_number(block_name)]
        cand = [] if e.get("long_clean") else [block / run / "provenance_pre.json"]
        if not cand or not cand[0].is_file():
            cand = sorted(block.glob("*/provenance_pre.json"))
        ts = [t for q in cand if (t := bd.boot_instant(q)) is not None]
        if not ts or max(ts) - min(ts) > bd.BOOT_TOLERANCE_S:
            raise SystemExit(f"{key}: boot instant not derivable ({len(ts)} provenance files)")
        instants[key] = round(min(ts), 3)
    for block in block_dirs:
        for q in sorted(block.glob("*/provenance_pre.json")):
            dest = archive / machine / "blocks" / block.name / q.parent.name
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(q, dest / "provenance_pre.json")
            cores.add((deposit.read_json(q).get("host") or {}).get("cpu_cores_logical"))
    if len(cores) != 1 or None in cores:
        raise SystemExit(f"logical cores disagree or are missing: {cores}")
    boot_of = bd.group_boots(instants, bd.BOOT_TOLERANCE_S)
    folds, block_of = {}, {}
    for key in man["runs"]:
        folds.setdefault(boot_of[key], []).append(key)
        block_of[key] = key.split("__", 1)[0]
    man["fold_of_run"] = dict(boot_of)
    man["unresolved_boots"] = []
    man["boot_tolerance_s"] = bd.BOOT_TOLERANCE_S
    man["boot_instants"] = {k: v for k, v in sorted(instants.items())}
    man["boot_errors"] = bd.check_boots(boot_of, block_of)
    per_drop, per_own, per_probe = {}, {}, {}
    rows_drop = rows_own = 0
    for st in dropped:
        rows_own += int(st.get("own_node_rows_dropped", 0))
        rows_drop += int(st.get("rule_dropped_rows_total", 0))
        for src, dst in ((st.get("rule_dropped_rows", {}), per_drop), (st.get("own_nodes_dropped", {}), per_own),
                         (st.get("misplaced_dummy_nodes_dropped", {}), per_probe)):
            for k, v in src.items():
                dst[k] = dst.get(k, 0) + v
    man["own_nodes_dropped"] = {"rows": rows_own, "per_node": dict(sorted(per_own.items())),
                                "misplaced_dummy_nodes": dict(sorted(per_probe.items()))}
    man["rule_dropped_rows"] = {"rows": rows_drop, "per_node": dict(sorted(per_drop.items())),
                                "rules": sorted(bd.DROP_NODES) + [x + "*" for x in bd.DROP_NODE_PREFIXES]}
    man["totals"] = {"usable_runs": len(man["runs"]), "discarded_runs": len(man["discarded"]),
                     "written_sessions": len(man["sessions"]), "folds": len(folds), "own_node_rows_dropped": rows_own}
    man["sham_dataset"] = {
        "dataset": ds, "machine": machine, "note": DATASET_NOTE, "shams_as_runs": sorted(shams),
        "blocks": list(choice["blocks"]),
        "boots": {"rule": ("the provenance_pre.json of the recordings, with boot_instant and group_boots of the "
                           "launch builder")},
        "logical_cores": cores.pop(), "cores_source": "host.cpu_cores_logical of the provenance files of the recordings",
        "long_cleans": long_cleans,
        "scripts": {Path(__file__).name: _sha256(__file__), Path(bd.__file__).name: _sha256(bd.__file__)},
        "launch_options": ("--with-minimum-support --min-column-support 45 --min-pre-windows 1"
                           + (" --with-simulation-blocks" if simulation else "")),
    }
    _close(top, out, ds, machine, man, folds, block_of)
    return man


# ---------------------------------------------------------------- folds, manifest and registers
@contextlib.contextmanager
def _registers_in_use(perimeter: Path, registry: Path):
    """The launch code reads the perimeter and the registry from the environment: point it at the registers of the
    sham dataset while they are written, in test mode, and put the environment back afterwards."""
    keys = ("BOOT_PERIMETER", "LAUNCH_REGISTRY", "PERIMETER_TEST_MODE")
    old = {k: os.environ.get(k) for k in keys}
    os.environ.update(BOOT_PERIMETER=str(perimeter), LAUNCH_REGISTRY=str(registry), PERIMETER_TEST_MODE="1")
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _close(top: Path, out: Path, ds: str, machine: str, man: dict, folds: dict, block_of: dict) -> None:
    """folds.json and manifest.json; then the perimeter, the launch registry and the fold assignment, anchored."""
    from ros2_anomaly.orchestration.launch import fold_assignment as AF  # noqa: PLC0415
    from ros2_anomaly.orchestration.launch import perimeter as P  # noqa: PLC0415
    by_boot: dict[str, set] = {}
    for k, b in man["fold_of_run"].items():
        by_boot.setdefault(b, set()).add(man["boot_instants"][k])
    for b, s in by_boot.items():
        if b != f"boot_{int(min(s))}" or max(s) - min(s) > bd.BOOT_TOLERANCE_S:
            raise SystemExit(f"boot {b} with instants {sorted(s)}")
    if bd.group_boots(man["boot_instants"]) != man["fold_of_run"]:
        raise SystemExit("group_boots does not give fold_of_run back")
    development = {}
    for k, e in man["runs"].items():
        n = names.block_number(block_of[k])
        stratum = "long_clean" if e.get("long_clean") else STRATUM_OF_CLASS[fault_class(e["anomaly_type"])]
        prev = development.get(n)
        if prev and prev["boot"] != man["fold_of_run"][k]:
            raise SystemExit(f"block {n} in two boots")
        if prev is None or STRATUM_ORDER.index(stratum) > STRATUM_ORDER.index(prev["stratum"]):
            development[n] = {"block": n, "boot": man["fold_of_run"][k], "stratum": stratum}
    # the run names sort as the names that the launch code wrote: date and block first, the numbered runs before the
    # baseline and the long clean
    folds = {b: sorted(r) for b, r in sorted(folds.items())}
    (out / "folds.json").write_text(json.dumps(folds, indent=2))
    (out / "manifest.json").write_text(json.dumps(man, indent=2, ensure_ascii=False))
    reg_dir = top / "registers"
    reg_dir.mkdir(parents=True)
    fp, fr, fa = reg_dir / "boot_perimeter.json", reg_dir / "launch_registry.json", reg_dir / "fold_assignment.json"
    now = datetime.now().isoformat(timespec="seconds")
    per = {"schema": P.SCHEMA, "written": f"{now}, ros2_anomaly/data/build_sham_datasets.py", "key": "(machine, block)",
           "note": (f"sham dataset {ds}: the machine {machine} is the real one, in a root with registers of its own; no "
                    "block of the launch datasets"),
           "machines": {machine: {"dataset_of_origin": str(out),
                                  "development": sorted(development.values(), key=lambda v: v["block"]),
                                  "sealed": [], "division_test": [], "reserved": [], "pilot": [],
                                  "outside_launch": [], "never_in_paper": []}},
           P.ALL: [], "pilot_seeds": {"seeds": []}, "removed_runs": {}, "pool": {}}
    fp.write_text(json.dumps(per, indent=1, ensure_ascii=False) + "\n")
    reg = {"schema": P.REGISTRY_SCHEMA, "created": now, "source": f"sham dataset {ds}, ros2_anomaly/data/build_sham_datasets.py",
           "rule": "as the launch registry: folder, md5 of manifest and folds, perimeter and assignment anchored",
           "launch_root": {"active": str(out.parent), "superseded": []},
           "dataset": {ds: {"folder": str(out), "md5_manifest": _md5(out / "manifest.json"),
                            "md5_folds": _md5(out / "folds.json")}},
           "perimeter": {"file": str(fp), "sha256": _sha256(fp), "strata_to_extract": [], "declared_not_recorded": []},
           "fixed_selection_sha256": None, "fixed_selection_file": None,
           "code_fingerprint": {"state": "not_frozen",
                                "note": "sham dataset (PERIMETER_TEST_MODE=1), where the code fingerprint is not asked"},
           "assignment_sha256": None, "assignment_sha256_file": None, "assignment_file": None,
           "assignment_perimeter_sha256": None, "written_assignment": None}
    fr.write_text(json.dumps(reg, indent=1, ensure_ascii=False) + "\n")
    with _registers_in_use(fp, fr):
        AF.write(AF.build(P.assignment_input(), ""), fa)
        P.fix_assignment(fa)
        sealed = P.sealed_json({ds: out}, doc=P.read())
    (reg_dir / "sealed.json").write_text(json.dumps(sealed, indent=1, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- command line
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="the datasets of the sham runs of the development boots")
    ap.add_argument("command", choices=("choose", "build"))
    ap.add_argument("--data", type=Path, required=True, help="the deposit")
    ap.add_argument("--out", type=Path, help="the folder of the sham datasets (build)")
    ap.add_argument("--machines", default=",".join(MACHINES))
    args = ap.parse_args(argv)
    machines = [m for m in args.machines.split(",") if m]
    if args.command == "choose":
        out = {}
        for m in machines:
            c = choose(args.data, m)
            c.pop("folder")
            out[m] = c
        print(json.dumps(out, indent=1))
        return 0
    if args.out is None:
        ap.error("build needs --out")
    for m in machines:
        man = build(args.data, args.out, m)
        print(f"{DATASET_OF[m]}: {len(man['runs'])} runs (shams {len(man['sham_dataset']['shams_as_runs'])}), "
              f"{len(man['sessions'])} sessions, {man['totals']['folds']} boots, not written {man['discarded']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
