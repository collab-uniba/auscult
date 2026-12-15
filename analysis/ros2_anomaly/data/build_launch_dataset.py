#!/usr/bin/env python3
"""Builds the five datasets of the launch from the deposit: build_dataset.py with the launch rules around it.

build_dataset.py (ros2_anomaly.data.build_dataset) stays UNCHANGED, and its md5 is checked (BD_MD5_EXPECTED). This
wrapper IMPORTS it and replaces only a few globals of the module before calling bd.main():

  1. SIM_EVALUATION_CATALOG: plus the four saturations and sham_stack_node. Without them the simulation saturation
     blocks and the long clean recordings would stay out as outside the evaluation catalogue. The sham stays out of
     the runs anyway: its injection log has return code 3, so it is a sham control.

  2. anomaly_range_seconds, called by the robot and the simulation branches. The original is called and then, in
     this order:
       a. a run in the declared exclusion list (EXCLUDED below): discarded with the written reason;
       b. a run folder with guardian.stop: discarded (stop by the guardian); no run of the deposit has it, it is a
          safety belt;
       c. saturate_*: the entry gets t_near_death, release (seconds from the first window of the __test session, like
          start_seconds and end_seconds), saturation_reason, saturation_resource, near_death_ns, release_ns; the
          shadow ones get route = "shadow"; if the reason of the near death is not "ceiling" the run is discarded as
          failed.

  3. P1 rule of the launch: in simulation the P1 leg takes the baseline of ANOTHER block with the closest date, but
     ONLY among the baselines of the development boots. The rule of build_dataset is nested inside bd.main and cannot
     be replaced, so once the build is finished, for every simulation run whose p1_reference is not of development,
     the choice is redone with the SAME rule (minimum of (distance in days between the YYYY-MM-DD prefixes, block
     name)) on the development candidates of the same machine only, P1/<run>/meta.json is rewritten with
     bd._write_meta and the list of the series under support of the new baseline (captured during the build by
     wrapping bd.write_session and bd.under_supported_columns, which stay identical), and the manifest gets: the new
     p1_reference in the entry, p1_reference_any_role with the old one, and the list in launch.p1_changed. The robot
     runs have P1 on the baseline of the same block and are not touched.

Safety belts: the md5 of the wrapper is read at the start and checked again at the end of the build; at the end every
declared exclusion of the machines built must have been seen by anomaly_range_seconds, and no run with the same block
number and the same run folder may be among the runs (a renamed link would bring it back in silently): otherwise an
error, exit status 3. An exclusion is expected only if its block is in the list of its machine; if the list holds the
same block number under another name, it is an error.

  4. Long clean recordings: every block of the long_clean stratum among the development boots (simulation 121 and
     227, TIAGo 141 and 230, TIAGo Pro 207 and 208) becomes the fault-free run `<block>__long_clean` of its boot:
     __test = the baseline of the block (window_id shifted from 0), __pre = its first n_pre windows, with n_pre chosen
     so that ceil(0.6 x n_pre) = R = ceil(0.6 x median of n_pre_windows of the runs of the machine in the dataset):
     the P0 reference (the in-sample windows of the event measures, n_ref of the measurement bench) is thus the first
     R windows and the judged part the rest, as for a fault run. P0 only (P1 and the pools contain the same baseline).
     The launch datasets held the runs of every block, the held-out sessions too, so their median, and with it n_pre,
     is not the one of the development blocks alone: n_pre is taken from configs/launch/long_clean_prologue.json, the
     values of the launch (86 on the TIAGo, 77 on the TIAGo Pro, 81 in simulation), unless --long-clean-prologue says
     otherwise (from-data: the median of the runs of the dataset being built; or machine=n_pre,...).
     Manifest entry with long_clean true, anomaly_type none, start, end and range null; in folds.json under the boot
     of the block, checked with the instant of the builder. The sham stays discarded.

  5. P3 and P4 pools: pool_sessions wrapped; the baselines of the blocks whose role is not development are removed
     from the frames; the long sessions stay. The manifest of the pooled session writes blocks_in_pool (the one of the
     builder, if there was one, in blocks_with_anti_oracle_protocol), long_sessions_in_pool and blocks_out_of_pool.
     Without blocks out of development the pool is identical byte for byte.

The role, stratum and boot of every block come from blocks.tsv of the deposit (or from the table given with
--blocks-table, in the same format). Before the build the wrapper refuses a deposit folder that holds blocks whose role
is not development (the held-out sessions, the division test, the randomly drawn targets) or that the table does not
list: the builder would put them into the folds of the development sessions without a word. The launch datasets are
built from the development blocks alone, unpacked as REPRODUCE.md says (What you need). Nothing else changes: cleaning, sessions, legs P0-P4, folds and manifest are those
of build_dataset.py. In addition the wrapper refuses an output folder that already exists (the builder writes with
exist_ok and would overwrite) and, once the build is finished, adds to the manifest the key "launch" with the md5 of the
builder and of the wrapper, the command line, the added catalogue and the exclusion list.

Usage (the arguments of build_dataset.py, plus --blocks-table and --long-clean-prologue):
    python -m ros2_anomaly.data.build_launch_dataset --data <deposit> --machines tiago \\
        --with-minimum-support --min-column-support 45 --min-pre-windows 1 --out <dataset folder>
--machines takes a machine (its blocks are those of the machine folder of the deposit) or machine:<folder of block
links>; --help prints this text and the options of build_dataset.py.
"""
from __future__ import annotations

import hashlib
import json
import sys
import weakref
from pathlib import Path

from ros2_anomaly.data import build_dataset as bd
from ros2_anomaly.data import deposit, names

# The builder sits next to this wrapper, in the same package: it is the file `bd` is imported from.
BD_FILE = Path(__file__).resolve().parent / "build_dataset.py"
BD_MD5_EXPECTED = "15ec4a71edd89bc520b980dd4d0103d1"


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


WRAPPER = Path(__file__).resolve()

SATURATION = frozenset({"saturate_cpu", "saturate_mem",
                        "saturate_cpu_shadow", "saturate_mem_shadow"})
ADDED_TO_CATALOG = SATURATION | {"sham_stack_node"}

# Declared exclusion list (run key -> reason), written before the numbers. The reasons are written to the manifest
# as they are.
EXCLUDED = {
    "2026-10-30_block216__01_saturate_cpu":
        "excluded: CPU saturation failed by verify_run (near death by temperature after 2 s)",
    "2026-10-28_block210__01_saturate_cpu":
        "excluded: CPU saturation failed by verify_run (near death by temperature, CPU 40.2% < 45%)",
    "2026-10-28_block211__02_saturate_cpu_shadow":
        "excluded: CPU saturation failed by verify_run (near death by temperature)",
    "2026-10-29_block218__01_saturate_cpu":
        "excluded: CPU saturation failed by verify_run (ceiling touched by a spike, final median below the threshold)",
    "2026-10-20_block180__01_corr_link_stack_node":
        "excluded: the injection fell back to another mechanism",
    "2026-10-05_block163__03_corr_link_stack_node":
        "excluded: the injection fell back to another mechanism",
    "2026-10-23_block197__03_node_cpu_runaway":
        "excluded: emergency stop pressed during the run",
    "2026-10-02_block157__01_corr_thread_leak":
        "excluded: same type and run seed as a run of a sealed boot (sealed block 163)",
    "2026-10-02_block157__02_corr_broken_link":
        "excluded: same type and run seed as a run of a sealed boot (sealed block 163)",
    "2026-10-02_block157__03_corr_link_stack_node":
        "excluded: same type and run seed as a run of a sealed boot (sealed block 163)",
    "2026-10-22_block190__01_cpu_impulse_stack_node":
        "excluded: same type and run seed as a run of a sealed boot (sealed block 179)",
    "2026-10-21_block194__01_cpu_impulse_stack_node":
        "excluded: same type and run seed as a run of a sealed boot (sealed block 179)",
    "2026-10-21_block184__01_corr_broken_link":
        "excluded: same type and run seed as a run of a sealed boot (sealed block 180)",
    "2026-10-21_block183__01_callback_correlation":
        "excluded: same type and run seed as a run of a sealed boot (sealed block 196)",
    "2026-10-30_block216__02_saturate_mem_shadow":
        "excluded: same seed 5 (same draws) as the sealed block 220; block 216 is out of the launch",
    "2026-10-27_block203__01_saturate_mem":
        "excluded: spontaneous regime change of the nodes tied to pb27 inside the label",
    "2026-10-27_block203__02_saturate_cpu_shadow":
        "excluded: spontaneous regime change of the nodes tied to pb27 inside the label",
}

# machine of every exclusion: it is checked only if that machine is built
EXCLUDED_MACHINE = {
    "2026-10-30_block216__01_saturate_cpu": "tiago",
    "2026-10-05_block163__03_corr_link_stack_node": "tiago",
    "2026-10-28_block210__01_saturate_cpu": "simulation",
    "2026-10-28_block211__02_saturate_cpu_shadow": "simulation",
    "2026-10-29_block218__01_saturate_cpu": "simulation",
    "2026-10-20_block180__01_corr_link_stack_node": "tiago_pro",
    "2026-10-23_block197__03_node_cpu_runaway": "tiago_pro",
    "2026-10-02_block157__01_corr_thread_leak": "tiago",
    "2026-10-02_block157__02_corr_broken_link": "tiago",
    "2026-10-02_block157__03_corr_link_stack_node": "tiago",
    "2026-10-22_block190__01_cpu_impulse_stack_node": "tiago_pro",
    "2026-10-21_block194__01_cpu_impulse_stack_node": "tiago_pro",
    "2026-10-21_block184__01_corr_broken_link": "tiago_pro",
    "2026-10-21_block183__01_callback_correlation": "tiago_pro",
    "2026-10-30_block216__02_saturate_mem_shadow": "tiago",
    "2026-10-27_block203__01_saturate_mem": "tiago_pro",
    "2026-10-27_block203__02_saturate_cpu_shadow": "tiago_pro",
}
assert set(EXCLUDED_MACHINE) == set(EXCLUDED)
SEEN: set[str] = set()


def _block_and_run(key: str) -> tuple[str, str]:
    """(block number, run folder) of a key <date>_block<N>__<run>."""
    block, _, run = key.partition("__")
    return str(names.block_number(block)), run


# ------------------------------------------------------------ roles of the blocks (blocks.tsv)
DEVELOPMENT = "development"
UNKNOWN_ROLE = "unknown"
# precedence when the machine is not known (looked up by number): the most closed role wins
PRECEDENCE = ("sealed", "division_test", "reserved", "pilot", "never_in_paper", "outside_launch", DEVELOPMENT)
BLOCKS_TABLE: list[Path] = []      # the table read, set by main()


def blocks_table() -> list[dict]:
    """The rows of the blocks table (blocks.tsv of the deposit or --blocks-table): machine, block, role, stratum and
    boot of every block, checked."""
    rows = deposit.read_tsv(BLOCKS_TABLE[0])
    for r in rows:
        names.public("machine", r["machine"])
        names.public("role", r["role"])
        names.public("stratum", r["stratum"])
    return rows


def role(machine: str | None, block: int, table: list[dict]) -> str:
    """The role of the pair (machine, block); with machine None the most closed role among the machines that list the
    number. A pair not listed is unknown: never development."""
    found = {r["role"] for r in table if int(r["block"]) == int(block) and (machine is None or r["machine"] == machine)}
    for r in PRECEDENCE:
        if r in found:
            return r
    return UNKNOWN_ROLE


def p1_forbidden(man: dict, table: list[dict]) -> list:
    """The runs of the manifest whose p1_reference is the baseline of a boot that is NOT development."""
    sess = man.get("sessions") or {}
    out = []
    for run, r in sorted((man.get("runs") or {}).items()):
        ref = r.get("p1_reference")
        if not ref:
            continue
        m_ref = (sess.get(ref) or {}).get("machine") or r.get("machine")
        nb = [n for n in (names.block_number(ref),) if n is not None]
        roles = sorted({role(m_ref, b, table) for b in nb}) or [UNKNOWN_ROLE]
        bad = [x for x in roles if x != DEVELOPMENT]
        if bad:
            out.append({"run": run, "p1_reference": ref, "machine": m_ref})
    return out


def blocks_outside_development(data_root: Path, machines_text: str, table: list[dict]) -> list[str]:
    """The block folders that the build would read (the machine folders of --machines, as build_dataset.py resolves
    them) whose role in the blocks table is not development, as `<machine>/<folder> (<role>)`."""
    out = []
    for m in bd.parse_machines(machines_text):
        folder = Path(data_root) / m["name"] / m["blocks_folder"]
        if not folder.is_dir():
            continue
        for b in deposit.blocks(folder):
            n = names.block_number(b.name)
            if role(m["name"], n, table) != DEVELOPMENT:
                listed = sorted({r["role"] for r in table if r["machine"] == m["name"] and int(r["block"]) == n})
                out.append(f"{m['name']}/{b.name} ({', '.join(listed) or 'not in the blocks table'})")
    return out


def table_sha256() -> str:
    return hashlib.sha256(BLOCKS_TABLE[0].read_bytes()).hexdigest()


_original = bd.anomaly_range_seconds


def anomaly_range_seconds(run_dir: Path, df_test):
    rng, info = _original(run_dir, df_test)
    key = f"{run_dir.parent.name}__{run_dir.name}"
    if key in EXCLUDED:
        SEEN.add(key)
        return None, {**info, "reason": EXCLUDED[key]}
    if (run_dir / "guardian.stop").exists():
        return None, {**info, "reason": "excluded: stop by the guardian (guardian.stop)"}
    kind = info.get("anomaly_type") or ""
    if kind in SATURATION:
        a = bd._first_anomaly(run_dir)
        tgt = a.get("target") or {}
        sat = tgt.get("saturation") or {}
        first = df_test.sort_values("window_id").iloc[0]
        t_first = bd.ns_of(str(first["window_start"]))
        qm = sat.get("near_death_ns")
        rel = tgt.get("release_ns", a.get("release_ns"))
        info = {**info,
                "t_near_death": None if qm is None else round((int(qm) - t_first) / 1e9, 3),
                "release": None if rel is None else round((int(rel) - t_first) / 1e9, 3),
                "saturation_reason": sat.get("reason"),
                "saturation_resource": sat.get("resource"),
                "near_death_ns": qm,
                "release_ns": rel}
        if kind.endswith("_shadow"):
            info["route"] = "shadow"
        reason = sat.get("reason")
        if reason is not None:
            names.field_value(reason, "anomaly_log.json target.saturation.reason")
        if reason != "ceiling":
            return None, {**info, "reason": f"excluded: near death by {reason}, not by the ceiling (failed)"}
    return rng, info


# ------------------------------------------------------------ P1 rule
SUPPORT: dict[str, list] = {}      # session -> series under support, as in the builder
_LAST_WRITTEN: list = [None, None]  # (id of the frame, name of the session)
_write_session_orig = bd.write_session
_under_supported_orig = bd.under_supported_columns


def write_session(df, out_dir):
    _LAST_WRITTEN[:] = [id(df), Path(out_dir).name]
    _register_name(df, Path(out_dir).name)
    for p in POOL:
        if p["session"] is None and p["id"] == id(df) and p["ref"]() is df:
            p["session"] = Path(out_dir).name
    return _write_session_orig(df, out_dir)


# ------------------------------------------------------------ pools without blocks outside development
DF_NAMES: dict = {}         # id of the frame -> (weak reference, name of the session)
POOL: list = []             # composition of every pool emitted, in order
_load_clean_orig = bd.load_clean
_pool_orig = bd.pool_sessions


def _register_name(df, name):
    try:
        DF_NAMES[id(df)] = (weakref.ref(df), name)
    except TypeError:
        pass


def _df_name(df):
    v = DF_NAMES.get(id(df))
    return v[1] if v is not None and v[0]() is df else None


def _number(name: str):
    return names.block_number(name)


def load_clean(*a, **k):
    df = _load_clean_orig(*a, **k)
    _register_name(df, k.get("session_name", a[1] if len(a) > 1 else ""))
    return df


def pool_sessions(frames):
    table = blocks_table()
    kept = []
    comp = {"blocks_in_pool": [], "long_sessions_in_pool": [], "blocks_out_of_pool": {},
            "unnamed_frames": 0}
    for f in frames:
        if f is None or f.empty:
            kept.append(f)
            continue
        name = _df_name(f)
        if name is None:
            comp["unnamed_frames"] += 1
            kept.append(f)
            continue
        n = _number(name)
        if n is None:
            comp["long_sessions_in_pool"].append(name)
            kept.append(f)
            continue
        r = role(None, n, table)
        if r == DEVELOPMENT:
            comp["blocks_in_pool"].append(name.split("__", 1)[0])
            kept.append(f)
        else:
            comp["blocks_out_of_pool"][name.split("__", 1)[0]] = r
    out = _pool_orig(kept)
    POOL.append({"id": id(out), "ref": weakref.ref(out), "session": None, **comp})
    return out


def write_pool(man: dict) -> list[str]:
    # the error texts go into the manifest (check_errors) as they are
    errors = []
    for p in POOL:
        s = p["session"]
        if s is None:
            continue
        if p["unnamed_frames"]:
            errors.append(f"pool {s}: {p['unnamed_frames']} frames without a name, composition not verifiable")
        e = man["sessions"].get(s)
        if e is None:
            errors.append(f"pool {s} written but missing from the manifest")
            continue
        if "blocks_in_pool" in e:
            e["blocks_with_anti_oracle_protocol"] = e["blocks_in_pool"]
        e["blocks_in_pool"] = p["blocks_in_pool"]
        e["long_sessions_in_pool"] = p["long_sessions_in_pool"]
        e["blocks_out_of_pool"] = p["blocks_out_of_pool"]
    return errors


# ------------------------------------------------------------ long clean recordings
EXPECTED_LONG_CLEANS = {"simulation": {121, 227}, "tiago": {141, 230}, "tiago_pro": {207, 208}}
# The prologue of the long clean runs (n_pre, hence R = ceil(0.6 n_pre)) as the launch built it: the launch datasets
# held the runs of every block of a machine, the held-out sessions too, and R came from the median prologue of all of
# them. A dataset built from the development blocks alone takes it from this file, so that its long clean runs are those
# of the launch; --long-clean-prologue from-data computes it from the runs of the dataset being built instead.
LONG_CLEAN_PROLOGUE_FILE = Path(__file__).resolve().parents[2] / "configs" / "launch" / "long_clean_prologue.json"
LONG_CLEAN_N_PRE: dict[str, int] = {}     # {machine: n_pre of the long clean runs}; empty: from the data
REFERENCE_SHARE = 0.6     # event_metrics.P0_REFERENCE_SHARE and the reference share of the measurement bench, checked


def n_pre_for(r: int, median: float) -> int:
    """The integer n closest to the median with ceil(0.6 n) = r (at equal distance the smaller)."""
    import math  # noqa: PLC0415
    cand = [n for n in range(max(1, r - 1), 2 * r + 3) if math.ceil(REFERENCE_SHARE * n - 1e-9) == r]
    return min(cand, key=lambda n: (abs(n - median), n))


def long_cleans(out: Path, man: dict, argv: list[str], present: dict) -> tuple[dict, list[str]]:
    # the error texts go into the manifest (launch_long_cleans.errors and check_errors) as they are
    import math  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415
    from ros2_anomaly.evaluation import event_metrics  # noqa: PLC0415
    errors: list[str] = []
    if event_metrics.P0_REFERENCE_SHARE != REFERENCE_SHARE:
        return {}, [f"event_metrics.P0_REFERENCE_SHARE {event_metrics.P0_REFERENCE_SHARE} != {REFERENCE_SHARE}"]
    table = blocks_table()
    with_support = "--with-minimum-support" in argv
    threshold = int(argv[argv.index("--min-column-support") + 1]) if "--min-column-support" in argv else 45
    sessions = out / "sessions"
    sess = man["sessions"]
    folds = json.loads((out / "folds.json").read_text())
    done: dict = {}
    for env in man.get("machines", []):
        mac = env["name"]
        entries = [r for r in table if r["machine"] == mac and r["role"] == DEVELOPMENT
                   and r["stratum"] == "long_clean"]
        numbers = {int(v["block"]) for v in entries}
        if numbers != EXPECTED_LONG_CLEANS.get(mac, set()):
            errors.append(f"long cleans of {mac} in the perimeter {sorted(numbers)}, expected "
                          f"{sorted(EXPECTED_LONG_CLEANS.get(mac, set()))}")
        npre = [int(e["n_pre_windows"]) for e in man["runs"].values()
                if e.get("machine") == mac and e.get("n_pre_windows") is not None and not e.get("long_clean")]
        if not npre:
            errors.append(f"{mac}: no run with n_pre_windows, R cannot be computed")
            continue
        med = float(np.median(npre))
        if mac in LONG_CLEAN_N_PRE:
            n_pre = int(LONG_CLEAN_N_PRE[mac])
            R = int(math.ceil(REFERENCE_SHARE * n_pre - 1e-9))
        else:
            R = int(math.ceil(REFERENCE_SHARE * med - 1e-9))
            n_pre = n_pre_for(R, med)
        for v in sorted(entries, key=lambda v: int(v["block"])):
            n = int(v["block"])
            found = sorted(b for b in present.get(mac, set()) if _number(b) == n)
            if len(found) != 1:
                errors.append(f"long clean {mac} {n}: {len(found)} folders in the list ({found})")
                continue
            block = found[0]
            base, key = f"{block}__baseline", f"{block}__long_clean"
            if base not in sess:
                errors.append(f"long clean {key}: baseline {base} not written by the builder")
                continue
            real = [k for k in man["runs"] if k.split("__", 1)[0] == block]
            if real:
                errors.append(f"long clean {key}: the block has fault runs {real}")
                continue
            d = pd.read_csv(sessions / base / "aggregated_000.csv", float_precision="round_trip",
                            low_memory=False)
            w0 = int(d["window_id"].min())
            d["window_id"] = d["window_id"] - w0
            ws = np.sort(d["window_id"].unique())
            if len(ws) <= n_pre:
                errors.append(f"long clean {key}: {len(ws)} windows, not more than n_pre {n_pre}")
                continue
            pre = d[d["window_id"].isin(ws[:n_pre])]
            pre_name, test_name = f"{key}__pre", f"{key}__test"
            base_dir = Path(sess[base]["origin"])
            extra = {k: sess[base][k] for k in ("machine_class",) if k in sess[base]}
            t_info = _write_session_orig(d, sessions / test_name)
            sc = bd.copy_sidecar(sorted({c.parent for c in base_dir.glob("traces/*/aggregated_000.csv")}
                                        | {base_dir}), sessions / test_name)
            sess[test_name] = {**t_info, **({"sidecar": sc} if sc else {}), "origin": str(base_dir),
                               "machine": mac, **extra, "long_clean": True}
            p_info = _write_session_orig(pre, sessions / pre_name)
            sess[pre_name] = {**p_info, "origin": str(base_dir), "machine": mac, **extra, "long_clean": True}
            under = _under_supported_orig(pre, threshold) if with_support else None
            bd._write_meta(out / "P0" / key, pre_name, test_name, None, under, threshold if with_support else None)
            mp = out / "P0" / key / "meta.json"
            meta = json.loads(mp.read_text())
            meta["long_clean"] = True
            mp.write_text(json.dumps(meta, indent=2))
            # boot: the one of the blocks table, checked with the instant of the builder (provenance of the sham)
            boot = v.get("boot")
            block_dir = Path(env["blocks_folder"]) / block
            if not block_dir.is_absolute():
                block_dir = Path(man["source"]) / mac / env["blocks_folder"] / block
            inst = [t for q in sorted(block_dir.glob("*/provenance_pre.json"))
                    if (t := bd.boot_instant(q)) is not None]
            instant = None
            if inst and max(inst) - min(inst) <= bd.BOOT_TOLERANCE_S:
                instant = min(inst)
                boot_names = bd.group_boots({**man["boot_instants"], key: instant})
                changed = [k for k, nm in man["fold_of_run"].items()
                           if k in boot_names and boot_names[k] != nm]
                if changed:
                    errors.append(f"long clean {key}: the instant would rename the boots of {changed}")
                if boot_names[key] != boot:
                    errors.append(f"long clean {key}: boot from the instant {boot_names[key]}, in the perimeter {boot}")
            else:
                errors.append(f"long clean {key}: boot instant not derivable ({len(inst)} provenance files)")
            if not boot:
                errors.append(f"long clean {key}: boot missing from the perimeter")
                continue
            judged = int((ws >= R).sum())
            man["runs"][key] = {
                "anomaly_type": "none", "long_clean": True, "sham": False, "route": None,
                "start_seconds": None, "end_seconds": None, "duration_s": None, "range_seconds": None,
                "first_window_id": 0, "test_session": test_name, "protocols": ["P0"], "machine": mac, **extra,
                "n_pre_windows": int(n_pre), "reference_windows": R, "machine_median_n_pre_windows": med,
                "runs_in_median": len(npre), "baseline_windows": int(len(ws)),
                "judged_windows": judged,
                "judged_hours": round(judged * bd.WINDOW_SECONDS / 3600.0, 4),
                "baseline": base, "window_id_shift": w0,
                "discarded_shams": sorted(k for k in man.get("discarded", {}) if k.split("__", 1)[0] == block),
            }
            folds.setdefault(boot, []).append(key)
            man["fold_of_run"][key] = boot
            if instant is not None:
                man["boot_instants"][key] = round(instant, 3)
            done[key] = {k: man["runs"][key][k] for k in ("machine", "n_pre_windows", "reference_windows",
                                                          "machine_median_n_pre_windows", "baseline_windows",
                                                          "judged_windows", "judged_hours")}
            done[key]["boot"] = boot
    (out / "folds.json").write_text(json.dumps(folds, indent=2))
    man["totals"]["usable_runs"] = man["totals"].get("usable_runs", 0) + len(done)
    man["totals"]["written_sessions"] = len(sess)
    man["totals"]["folds"] = len(folds)
    return done, errors


def under_supported_columns(df, threshold):
    r = _under_supported_orig(df, threshold)
    if _LAST_WRITTEN[0] == id(df):
        SUPPORT[_LAST_WRITTEN[1]] = list(r)
    return r


def _date(name: str):
    from datetime import datetime  # noqa: PLC0415
    return datetime.fromisoformat(name[:10]).date()


def _closest(block_name: str, candidates: list[str]) -> str:
    """The rule of the builder, identical: closest date, at equal days the smaller name."""
    ref = _date(block_name)
    return min(candidates, key=lambda c: (abs((_date(c) - ref).days), c))


def p1_rule(out: Path, man: dict, argv: list[str]) -> tuple[dict, list[str]]:
    """Rewrites the simulation P1 legs outside development. Returns (changed, errors); the error texts go into the
    manifest (check_errors) as they are."""
    table = blocks_table()
    with_support = "--with-minimum-support" in argv
    threshold = 45
    if "--min-column-support" in argv:
        threshold = int(argv[argv.index("--min-column-support") + 1])
    sess = man["sessions"]
    num = names.block_number
    changed: dict = {}
    errors: list[str] = []
    for key in sorted(man["runs"]):
        e = man["runs"][key]
        old = e.get("p1_reference")
        if not old or e.get("machine_class") != "simulation":
            continue
        mac = e.get("machine")
        r_old = role(mac, num(old), table)
        if r_old == DEVELOPMENT:
            # check of the capture: the list written by the builder must coincide
            if with_support:
                meta = json.loads((out / "P1" / key / "meta.json").read_text())
                written = (meta.get("minimum_support") or {}).get("not_judgeable_columns")
                if written != SUPPORT.get(old):
                    errors.append(f"P1 of {key}: captured support of {old} differs from the builder's")
            continue
        block = key.split("__", 1)[0]
        bases = {s[: -len("__baseline")]: s for s, v in sess.items()
                 if s.endswith("__baseline") and v.get("machine") == mac and v.get("machine_class") == "simulation"}
        others = [b for b in bases if b != block and role(mac, num(b), table) == DEVELOPMENT]
        if not others:
            errors.append(f"P1 of {key}: no candidate development baseline")
            continue
        new = bases[_closest(block, others)]
        if with_support and new not in SUPPORT:
            errors.append(f"P1 of {key}: support of {new} not captured")
            continue
        bd._write_meta(out / "P1" / key, new, e["test_session"], e["range_seconds"],
                       SUPPORT.get(new) if with_support else None, threshold if with_support else None)
        e["p1_reference_any_role"] = old
        e["p1_reference"] = new
        e["p1_rule"] = "development baselines only"
        changed[key] = {"from": old, "from_role": r_old, "to": new}
    left = p1_forbidden(man, table)
    if left:
        errors.append(f"P1 still outside development after the rule: {[c['run'] for c in left]}")
    return changed, errors


def _out_of(argv: list[str]) -> Path | None:
    for i, x in enumerate(argv):
        if x == "--out" and i + 1 < len(argv):
            return Path(argv[i + 1])
        if x.startswith("--out="):
            return Path(x.split("=", 1)[1])
    return None


def _take_option(argv: list[str], option: str) -> tuple[str | None, list[str]]:
    """The value of a wrapper option and argv without it (the builder does not know it)."""
    out, value, skip = [], None, False
    for i, x in enumerate(argv):
        if skip:
            skip = False
            continue
        if x == option and i + 1 < len(argv):
            value, skip = argv[i + 1], True
        elif x.startswith(option + "="):
            value = x.split("=", 1)[1]
        else:
            out.append(x)
    return value, out


def main(argv: list[str]) -> int:
    # The two md5 guards: the md5 of the wrapper at the start (checked again at the end of the build) and the builder
    # unchanged.
    if any(x in ("-h", "--help") for x in argv):
        print(__doc__)
        return bd.main(["--help"])
    wrapper_md5_start = md5(WRAPPER)
    if md5(BD_FILE) != BD_MD5_EXPECTED:
        raise SystemExit(f"{BD_FILE}: md5 {md5(BD_FILE)} differs from {BD_MD5_EXPECTED}, "
                         "the builder has changed: stopping")
    table_path, argv_bd = _take_option(list(argv), "--blocks-table")
    prologue, argv_bd = _take_option(argv_bd, "--long-clean-prologue")
    LONG_CLEAN_N_PRE.clear()
    if prologue is None:
        LONG_CLEAN_N_PRE.update(json.loads(LONG_CLEAN_PROLOGUE_FILE.read_text())["n_pre_windows"])
    elif prologue != "from-data":
        for x in prologue.split(","):
            if x.strip():
                m, _, n = x.partition("=")
                LONG_CLEAN_N_PRE[m.strip()] = int(n)
    out = _out_of(argv_bd)
    if out is None:
        raise SystemExit("--out is required")
    if out.exists():
        raise SystemExit(f"{out} already exists: a dataset is never overwritten")
    data, _ = _take_option(list(argv_bd), "--data")
    if table_path is None:
        if data is None:
            raise SystemExit("--data is required")
        table_path = str(Path(data) / "blocks.tsv")
    BLOCKS_TABLE[:] = [Path(table_path)]
    table = blocks_table()
    if data is not None:
        machines_text, _ = _take_option(list(argv_bd), "--machines")
        outside = blocks_outside_development(Path(data), machines_text or bd.DEFAULT_MACHINES, table)
        if outside:
            raise SystemExit(
                f"{data} holds {len(outside)} blocks outside the development sessions, which the build would put into "
                f"the folds of the development sessions: {', '.join(outside[:8])}{' ...' if len(outside) > 8 else ''}. "
                "The launch datasets are built from the development blocks alone: unpack only those, as REPRODUCE.md "
                "says (What you need), and build from that folder. Nothing was written.")
    bd.SIM_EVALUATION_CATALOG = bd.SIM_EVALUATION_CATALOG | ADDED_TO_CATALOG
    bd.anomaly_range_seconds = anomaly_range_seconds
    bd.write_session = write_session
    bd.under_supported_columns = under_supported_columns
    bd.load_clean = load_clean
    bd.pool_sessions = pool_sessions
    rc = bd.main(argv_bd)
    # the error texts below go into the manifest (check_errors) as they are
    errors: list[str] = []
    md5_end = md5(WRAPPER)
    if md5_end != wrapper_md5_start:
        errors.append(f"md5 of the wrapper changed during the build: "
                      f"{wrapper_md5_start} -> {md5_end}")
    mf = out / "manifest.json"
    if mf.is_file():
        man = json.loads(mf.read_text())
        p1_changed, errors_p1 = p1_rule(out, man, argv_bd)
        errors += errors_p1
        present: dict[str, set] = {}
        for a in man.get("machines", []):
            folder = Path(man["source"]) / a["name"] / a["blocks_folder"]
            present[a["name"]] = {b.name for b in deposit.blocks(folder)} if folder.is_dir() else set()
        expected, not_applicable = [], []
        for k, m in sorted(EXCLUDED_MACHINE.items()):
            if m not in present:
                continue
            block_name = k.split("__", 1)[0]
            n = _block_and_run(k)[0]
            if block_name in present[m]:
                expected.append(k)
            elif any(str(_number(b)) == n for b in present[m]):
                errors.append(f"exclusion {k}: block {n} listed under another name")
            else:
                not_applicable.append(k)
        for k in expected:
            if k not in SEEN:
                errors.append(f"declared exclusion not found: {k}")
        signatures = {_block_and_run(k) for k in EXCLUDED}
        for k in man.get("runs", {}):
            if _block_and_run(k) in signatures:
                errors.append(f"excluded run back under another name: {k}")
        errors += write_pool(man)
        done, errors_lc = long_cleans(out, man, argv_bd, present)
        errors += errors_lc
        man["launch_long_cleans"] = {
            "long_cleans": done,
            "rule": "long clean runs: runs without a fault, P0 only, R = ceil(0.6 x median n_pre_windows of the "
                    "machine); P3 and P4 pools without the blocks outside development",
            **({"n_pre_windows": dict(sorted(LONG_CLEAN_N_PRE.items())),
                "n_pre_from": "the prologue of the launch (configs/launch/long_clean_prologue.json or "
                              "--long-clean-prologue)"} if LONG_CLEAN_N_PRE else {}),
            "pools": {p["session"]: {k: p[k] for k in ("blocks_in_pool", "long_sessions_in_pool",
                                                       "blocks_out_of_pool")}
                      for p in POOL if p["session"]},
            "errors": errors_lc,
        }
        excluded_text = json.dumps(EXCLUDED, sort_keys=True, ensure_ascii=False)
        man["launch"] = {
            "builder": str(BD_FILE),
            "builder_md5": md5(BD_FILE),
            "wrapper": str(WRAPPER),
            "wrapper_md5": wrapper_md5_start,
            "expected_exclusions": expected,
            "exclusions_block_not_listed": not_applicable,
            "exclusions_seen": sorted(SEEN),
            "check_errors": errors,
            "p1_rule": "simulation P1 leg on baselines of development boots only, with the closest-date rule of the "
                       "builder",
            "perimeter_sha256": table_sha256(),
            "p1_changed": p1_changed,
            "command_line": [sys.executable, str(WRAPPER)] + list(argv),
            "added_to_simulation_catalogue": sorted(ADDED_TO_CATALOG),
            "declared_exclusions": EXCLUDED,
            "exclusions_sha256": hashlib.sha256(excluded_text.encode()).hexdigest()[:16],
            "builder_rc": rc,
        }
        mf.write_text(json.dumps(man, indent=2, ensure_ascii=False))
    else:
        errors.append(f"{mf} missing at the end of the build")
    if errors:
        for e in errors:
            print(f"ERROR: {e}", file=sys.stderr)
        return 3
    return rc


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
