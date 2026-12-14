#!/usr/bin/env python3
"""
Build a clean, labelled dataset from the Auscult deposit.

A run of the dataset is a folder with a meta.json pointing at two sessions, a reference one (training, clean) and a
test one, the layout the evaluation code reads:

    <out>/sessions/<name>/aggregated_000.csv     cleaned sessions
    <out>/P0/<block>__<run>/meta.json            reference = the clean windows before the injection, same run
    <out>/P1/<block>__<run>/meta.json            reference = the baseline of the block
    <out>/P2/<block>__<run>/meta.json            reference = a long session of another boot, same machine
    <out>/P3/<block>__<run>/meta.json            reference = the pool of the clean data of the machine
    <out>/P4/<block>__<run>/meta.json            reference = the pool of the machine and of the simulation
    <out>/folds.json                             map boot -> runs
    <out>/manifest.json                          counts, hashes, rules applied

THE REFERENCE PROTOCOLS
  P0  reference = the clean windows BEFORE the injection, in the same run. Removes boot, drift and label leakage.
  P1  reference = 00_baseline of the same block: same boot, up to two hours of drift away.
  P2  reference = a long session of another day and boot (session A of the machine; session D, the idle recorded with
      the dummy nodes running, for the runs whose dummy nodes session A lacks).
  P3  reference = the union of the clean data of the machine (long sessions and block baselines).
  P4  reference = P3 joined with the clean data of the simulation.

CLEANING RULES (each with the number that justifies it)
  nodes dropped
    /orchestrator_v2     the orchestrator of the background: its pub_count is a deterministic function of the phase
                         (eta^2 = 0.914)
    /_ros2cli_*          the command-line nodes of the injector: their appearance IS the fault
    unknown_<pid>        rows the post-processing did not attribute (5.6% of the rows)
    our own nodes        the tools that record, not the robot: the /collector_* nodes (motion witness, graph snapshot)
                         and the orchestrator. The collector records them, because they are what was running; the
                         dataset drops them (OWN_NODES_EXACT and OWN_NODE_PREFIXES, count in the manifest;
                         --keep-own-nodes keeps them). The motion witness alone had 14 rows in a baseline.
    misplaced dummy nodes a dummy node of the injector (corr_*, creep_probe, perception_logic, slow_processor, ...)
                         in a run it is NOT the target of: callback_slowdown, for example, survives SIGTERM and ends up
                         in the next recording. In the reference sessions (00_baseline, long sessions) ALL the dummy
                         nodes stay: their presence in the baseline is what gives them support in P1.
  rows dropped
    the phantom row of /gripper_left_controller (the pid of a short-lived command-line process taken for the
    controller)
  columns dropped
    io_read_kbs          zero on 100% of the rows
    gpu_*                zero on 100% (no GPU on the robots)
    cb_cpu_share         binary {0,1} on named nodes: no information
    cpu_freq_ghz         holds GHz, and on a hybrid CPU it is ill defined
  columns kept as coordinates, not metrics (COORDINATE_COLUMNS)
    pid                  which process produced the row: the psutil columns are identical for all the nodes of one
                         process in 100% of the (block, run, window, pid) groups with more than one node (139,683
                         groups over 17 development boots, median 3 nodes, maximum 45), so the per-process
                         deduplication needs it. The models pick their metrics with an allowlist, so it never enters
                         them.
  convention
    window_id computed with t0 truncated to microseconds, otherwise it is off by ONE window on every row

ATTRIBUTION OF THE PROCESS COLUMNS
  attribution_source  passthrough: how the post-processing attributed the row, cb=<source>|sys=<source>
  generation          passthrough: generation of the stack inside the same boot (restarts inside the trace)
  schema_version      passthrough, reported in the session manifest
  NA callback fields  stay NA (missing series), never turned into zero
  psutil_owner        one psutil measurement, several node names: the measurement stays only on the owner's row, the
                      other rows get NA psutil columns (mask_shared_psutil)
  creation session    with the stack restarted inside the creation session trace, sys= also carries
                      psutil_shared_creation_session (metrics copied from the sampled row with the same pid),
                      absent_creation_session (right pid, no sampled row: empty psutil) and psutil_exclusive_substring
                      (process found by a substring of the command line). The dataset reads them by substring: every
                      sys=psutil_shared* is a copy to mask, every sys=absent* is already NA, and the sampled row
                      (psutil_exclusive*) that shares the pid with the copies IS the owner (derive_psutil_owner).
  sidecar             graph*.json, node_pid_map*.json, tombstone*.json found next to the CSVs, and the graph of the
                      run in graphs/ of the deposit, are copied into the session folder inside the dataset

MACHINES (--machines)
  The machines to read, comma separated, each <machine>[:<blocks folder>]: tiago, tiago_pro, simulation. The class
  (robot or simulation) comes from configs/schema/public_names.tsv. The blocks folder is the machine folder of the
  deposit unless given (a folder of links to a selection of blocks, for example). Long sessions that are not blocks are
  read from <machine>/long_sessions/ when the deposit carries them. Session names carry the machine: <machine>_A,
  pool_<machine>, pool_<machine>_and_simulation, simulation_D_<date>.
  Flags, all off by default:
    --with-stitches           applies the unknown_<pid> -> named node join of identity_lane.stitching_map
    --with-minimum-support    marks as not judgeable the node::metric series with fewer than --min-column-support
                              observations in the reference (list in the run's meta.json)
    --with-simulation-blocks  the simulation blocks become evaluation runs with their own protocols: P0 before the
                              injection (like the robots), P1 the baseline of ANOTHER simulation block, P2 the
                              simulation D session closest in time, P3 the HONEST pool of the simulation baselines
                              (only blocks with the anti-oracle protocol, minimum 2: MIN_SIM_POOL_BLOCKS); each run
                              declares in the manifest its machine class and anti_oracle_protocol (from the content of
                              anomaly_log.json); without the flag the simulation blocks are only P4 pool baselines

Usage:
    python -m ros2_anomaly.data.build_dataset --data <deposit> --out <dataset folder>
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

from ros2_anomaly.data import deposit, names

log = logging.getLogger("build_dataset")

# --- cleaning rules ----------------------------------------------------------
DROP_NODE_PREFIXES = ("unknown_", "/_ros2cli_")
DROP_NODES = {"/orchestrator_v2"}
DROP_COLUMNS = {
    "io_read_kbs",
    "gpu_util_pct", "gpu_mem_used_mb", "gpu_mem_total_mb", "gpu_temp_c",
    "cb_cpu_share",
    "cpu_freq_ghz",
}
# (session, window, node) to drop by hand: pid of a short-lived command-line process attributed to the controller,
# with a CPU spike inside an idle phase
PHANTOM_ROWS = [("2026-07-29_B_b-safe-motion-60min", 99, "/gripper_left_controller")]

WINDOW_SECONDS = 10.0
#: The discard reason of a run without callbacks: cb_count and pub_count zero on every row of its aggregate. It is
#: also the reason of a run whose empty aggregate the deposit leaves out (deposit.empty_aggregate_runs).
NO_CALLBACKS_REASON = "cb_count and pub_count zero on every row: trace never post-processed or raw CTF missing"
#: Subfolders of a block that are not runs: the trace of the creation session (creation_session/). Without this
#: list it would end up among the runs discarded for lack of an aggregated_000.csv.
NOT_RUN_FOLDERS = frozenset({"creation_session"})

# --- attribution of the process columns ------------------------------------------
#
# Columns that pass UNTOUCHED into the dataset: coordinates, not features. The loaders pick the metrics with an
# allowlist, so extra passthrough columns never enter the models.
SCHEMA2_PASSTHROUGH = ("schema_version", "attribution_source", "psutil_owner",
                       "generation")
# Columns that come from the psutil sampling of the process: the ones NOT to photocopy when several node names share
# the same process.
PSUTIL_COLUMNS = ("cpu_pct_mean", "cpu_pct_max", "rss_mb_mean", "rss_mb_max",
                  "vms_mb_mean", "num_threads_mean", "io_read_kbs",
                  "io_write_kbs", "vol_ctx_per_s", "invol_ctx_per_s")
# Side files copied next to the session in the dataset.
SIDECAR_V2 = ("graph*.json", "node_pid_map*.json", "tombstone*.json")
# Coordinates left out of the per-column support count: the columns the dataset CARRIES and that no model looks at.
# The pid is here, and not in DROP_COLUMNS: it is the entity metadata used to deduplicate psutil per process.
COORDINATE_COLUMNS = {"window_start", "window_end", "window_id", "node_name",
                      "pid"} | set(SCHEMA2_PASSTHROUGH)
# The shared, exclusive and absent tokens of the sys= part of attribution_source (configs/schema/public_names.tsv)
SHARED_TOKEN = "psutil_shared"
EXCLUSIVE_TOKEN = "psutil_exclusive"

# --- simulation blocks as evaluation runs (--with-simulation-blocks) -------------
#
# The run types of the simulation that enter EVALUATION: the correlation family, the creep, the faults on a node of
# the stack and the two dummy-node faults of the step blocks. The criterion is on the CONTENT (anomaly_type inside
# anomaly_log.json), not on the folder names. A type missing from this set raises no error: the run is DISCARDED as
# outside the simulation evaluation catalogue and is listed in the manifest among the discarded ones.
SIM_EVALUATION_CATALOG = frozenset({
    # the five correlations and the dummy-node creep
    "callback_correlation", "corr_publish_ratio", "corr_cpu_per_message",
    "corr_thread_leak", "corr_broken_link", "cpu_creep",
    # the faults on a node of the stack
    "cpu_impulse_stack_node", "cpu_step_stack_node",
    "freeze_stack_node", "creep_stack_node", "corr_link_stack_node",
    # the two dummy-node faults of the step blocks, which live through the whole recording
    "node_cpu_runaway", "callback_slowdown",
})
#: The prefixes that identify a DUMMY node, a node that exists only because the injector added it. The anti-oracle
#: check of the run verification looks only at these: a dummy node that escapes the list skips the check silently.
#: Every new dummy node is added here.
PROBE_PREFIXES = (
    "corr_",        # the five correlation ones: probe, pubratio, cpumsg, thrleak, link
    "creep_probe",  # the slow degradation
    "mem_probe",    # memory leak or pressure
    "io_probe",     # I/O step and drift
    "thr_probe",    # thread drift
    "fd_probe",     # file descriptor leak
    "param_flood",  # flood of the parameter service
    "qos_probe",    # incompatible QoS
    "coda_probe",   # insufficient queue depth
    "relay_probe",  # relay, for the propagation chain
    "py_probe",     # rclpy dummy nodes: they test the wire observer
)
#: The classic dummy nodes of the injector, by exact name: the nodes that its scenarios start by default. They are not
#: in PROBE_PREFIXES because the run verification does not check them; here they serve only the misplaced dummy node
#: rule (drop_own_nodes).
INJECTOR_PROBES_EXACT = frozenset({
    "/perception_logic",   # node_cpu_runaway: busy loop
    "/slow_processor",     # callback_slowdown: sleep in the callback
    "/hri_dialogue_node",  # hri_memory_leak
    "/hungry_subscriber",  # topic_subscriber_storm
    "/creeping_node",      # creep battery
})


def is_probe(node_name: str) -> bool:
    """True if the node is a dummy node of the injector: by a prefix of PROBE_PREFIXES (as a substring) or by an
    exact name of INJECTOR_PROBES_EXACT."""
    return (node_name in INJECTOR_PROBES_EXACT
            or any(pre in node_name for pre in PROBE_PREFIXES))


# --- OUR nodes: recording tools, not the robot -------------------------------
#
# The collector starts nodes of its own inside the recording, and the orchestrator is a node too: they are what was
# running, so the collector records them; but they are not the observed system, and a model must not see them. The
# prefix catches every tool of the collector. /orchestrator_v2 is also in DROP_NODES: it stays dropped even with
# --keep-own-nodes.
OWN_NODES_EXACT = frozenset({
    "/orchestrator_v2",
    "/collector_motion_witness_node",
    "/collector_graph_snapshot",
})
OWN_NODE_PREFIXES = ("/collector_",)


def is_own_node(node_name: str) -> bool:
    return (node_name in OWN_NODES_EXACT
            or any(node_name.startswith(p) for p in OWN_NODE_PREFIXES))


DEFAULT_MACHINES = "tiago_pro,simulation"
MACHINE_CLASSES = ("robot", "simulation")


def parse_machines(text: str) -> list[dict]:
    """From "tiago,simulation:<folder>" to a list of machines: {name, class, blocks_folder}.

    Each entry is <machine>[:<blocks folder>]; the machine must be a public machine name, and its class comes from the
    name table. Without a blocks folder the blocks are read from the machine folder of the deposit."""
    machines = []
    for entry in [v.strip() for v in text.split(",") if v.strip()]:
        name, _, folder = entry.partition(":")
        if name not in names.public_names("machine"):
            raise ValueError(f"machine '{name}' is not a machine of the deposit "
                             f"({', '.join(sorted(names.public_names('machine')))})")
        if any(a["name"] == name for a in machines):
            raise ValueError(f"machine '{name}' listed twice")
        machines.append({"name": name, "class": deposit.machine_class(name),
                         "blocks_folder": folder or "."})
    if not machines:
        raise ValueError("--machines is empty")
    return machines

# The simulation P3 pool is HONEST: only the 00_baseline of the blocks recorded with the anti-oracle protocol enter it
# (the "protocol" field inside anomaly_log.json, the same criterion on the CONTENT as the anti_oracle_protocol field of
# the manifest). A reference pool serves to give statistical support, and a baseline carrying columns under the
# minimum support manufactures the recipient flaw for everybody: one baseline brought into the pool the only 32 real
# observations of pub_count of /corr_link_sink (32 < 45) and failed the P3 of corr_broken_link of EVERY other block.
# The blocks without the protocol stay evaluation runs with the P0/P1/P2 legs and their baselines stay in the P4 pool:
# they only lose the P3 leg, declared in the run's manifest (p3_skipped). Below this minimum of honest blocks the pool
# degenerates into a single baseline and the P3 leg is emitted for nobody.
MIN_SIM_POOL_BLOCKS = 2


def ns_of(iso: str) -> int:
    return int(datetime.fromisoformat(iso).timestamp() * 1e9)


# --- derived features --------------------------------------------------------
#
# RATIOS. A ratio makes a correlation explicit: if two metrics are normally proportional, their ratio is constant and
# a break of the relation becomes a LEVEL excursion on a single feature, the cheapest way to give a model (even a
# univariate one) access to the joint structure.
#   r_p95_mean  captures the designed correlation fault: normal ~1.25, faulty ~2.0.
#   r_pub_cb    captures a drop of the publications against the callbacks.
#
# DELTA OVER k WINDOWS. A 10 s window cannot hold a slow degradation: +2 MB/min is +0.33 MB per window, below any
# threshold. The delta over k=30 windows (5 minutes) brings the ramp into the per-window vector.
RATIOS = {
    "r_pub_cb":    ("pub_count", "cb_count"),
    "r_cpu_cb":    ("cpu_pct_mean", "cb_count"),
    "r_p95_mean":  ("cb_p95_us", "cb_mean_us"),
    "r_std_mean":  ("cb_std_us", "cb_mean_us"),
    "r_max_p95":   ("cb_max_us", "cb_p95_us"),
    "r_ictx_vctx": ("invol_ctx_per_s", "vol_ctx_per_s"),
}
DELTA_METRICS = ("rss_mb_mean", "cpu_pct_mean", "num_threads_mean",
                 "vol_ctx_per_s", "invol_ctx_per_s")
DELTA_K = 30  # 5 minutes with 10 s windows


def add_derived(df: pd.DataFrame, k: int = DELTA_K) -> pd.DataFrame:
    """Add ratios and deltas over k windows, per node."""
    df = df.sort_values(["node_name", "window_id"]).copy()
    eps = 1e-9
    for name, (a, b) in RATIOS.items():
        if a in df.columns and b in df.columns:
            num = pd.to_numeric(df[a], errors="coerce")
            den = pd.to_numeric(df[b], errors="coerce")
            # zero denominator -> undefined ratio, not zero: NaN, which the loader drops as "series missing in that
            # window"
            df[name] = (num / den.where(den.abs() > eps)).replace(
                [float("inf"), float("-inf")], pd.NA)
    g = df.groupby("node_name", sort=False)
    for m in DELTA_METRICS:
        if m in df.columns:
            v = pd.to_numeric(df[m], errors="coerce")
            df[f"d{k}_{m}"] = v - g[m].shift(k)
    return df


DERIVED_COLUMNS = tuple(RATIOS) + tuple(f"d{DELTA_K}_{m}" for m in DELTA_METRICS)


def _first_anomaly(run_dir: Path) -> dict:
    """The first entry of anomaly_log.json, read through the deposit reader (names checked)."""
    return deposit.read_json(run_dir / "anomaly_log.json")["anomalies"][0]


def run_target(run_dir: Path) -> tuple[str, ...] | None:
    """The target names declared in anomaly_log.json, with the slash.

    The target field has three shapes in the data: {process_name, impl, pid} for the dummy nodes (process_name
    without slash: "corr_link", "perception_logic"), {node_name, process_name, ...} for the faults on a node of the
    stack ("/move_group"), {target_node, target_pid} for a dropped publication. All three are collected, with a
    leading slash. A run with an anomaly_log but no target returns the empty tuple: no dummy node is its own. A run
    WITHOUT anomaly_log (or with an unreadable one) returns None, "do not judge the dummy nodes": that run is discarded
    right after (anomaly_range_seconds) and enters no session, so counting its dummy nodes as misplaced would be a
    number about nothing.
    """
    log_path = run_dir / "anomaly_log.json"
    if not log_path.is_file():
        return None
    try:
        a = _first_anomaly(run_dir)
    except names.UnknownName:
        raise
    except Exception:  # noqa: BLE001
        return None
    t = a.get("target") or {}
    found = []
    for field in ("node_name", "process_name", "target_node"):
        v = t.get(field)
        if v:
            v = str(v)
            found.append(v if v.startswith("/") else "/" + v)
    return tuple(dict.fromkeys(found))


def is_run_probe(probe_name: str, target: tuple[str, ...]) -> bool:
    """True if the dummy node is the target of the run or one of its companions.

    The companion is the node with the same name plus a suffix: corr_link (target of corr_broken_link) has its sink in
    /corr_link_sink, and the fault shows on the sink. The rule is "equal, or equal plus underscore": /corr_link_sink
    yes, /corr_linkX no.
    """
    return any(probe_name == t or probe_name.startswith(t + "_")
               for t in target)


def drop_own_nodes(df: pd.DataFrame, session_name: str = "",
                   stats: dict | None = None,
                   target: tuple[str, ...] | None = None
                   ) -> pd.DataFrame:
    """Drop our tools and the misplaced dummy nodes, and declare it.

    Two rules, both in CLEANING RULES at the top of the file:
      * our nodes (OWN_NODES_EXACT, OWN_NODE_PREFIXES) leave EVERY session;
      * the dummy nodes of the injector (is_probe) leave the RUNS they are not the target of. `target` None means a
        reference session (00_baseline, long session): there all the dummy nodes stay, because their presence in the
        baseline is what gives them support in P1. A tuple, even an empty one, means a run with an injection: only the
        target's dummy node and its companions stay (is_run_probe).
    The count goes into `stats` (rows and nodes dropped) and from there into the manifest.
    """
    node_names = df["node_name"].astype("string")
    own = node_names.map(is_own_node).fillna(False).astype(bool)
    misplaced = pd.Series(False, index=df.index)
    if target is not None:
        misplaced = node_names.map(
            lambda n: is_probe(n) and not is_run_probe(n, target)
        ).fillna(False).astype(bool)
    drop = own | misplaced
    n = int(drop.sum())
    if stats is not None and n:
        stats["own_node_rows_dropped"] = n
        stats["own_nodes_dropped"] = {
            str(k): int(v)
            for k, v in node_names[own].value_counts().sort_index().items()}
        if misplaced.any():
            stats["misplaced_dummy_nodes_dropped"] = {
                str(k): int(v)
                for k, v in node_names[misplaced].value_counts().sort_index()
                .items()}
    if n:
        log.info("   %s: %d rows of our nodes or misplaced dummy nodes dropped "
                 "(%s)", session_name, n,
                 ", ".join(sorted(set(node_names[drop].astype(str)))[:6]))
        df = df[~drop]
    return df


def clean(df: pd.DataFrame, session_name: str = "",
          stats: dict | None = None, own_nodes: bool = True,
          target: tuple[str, ...] | None = None) -> pd.DataFrame:
    """Apply the cleaning rules to an aggregated CSV already loaded.

    `own_nodes` False (--keep-own-nodes) skips only the rule of our nodes and of the misplaced dummy nodes;
    DROP_NODES stays.
    """
    n0 = len(df)
    mask = ~df["node_name"].isin(DROP_NODES)
    for pref in DROP_NODE_PREFIXES:
        mask &= ~df["node_name"].str.startswith(pref)
    # The rows dropped by DROP_NODES and DROP_NODE_PREFIXES are COUNTED by name in the manifest (rule_dropped_rows),
    # like those of our nodes: a row dropped without a trace is the flaw the dataset declares to have removed. The
    # unknown_<pid> rows carry the psutil of processes traced without a name (ros2_control, gazebo): the count makes
    # that loss visible.
    if stats is not None:
        dropped = df.loc[~mask, "node_name"].value_counts()
        if len(dropped):
            stats["rule_dropped_rows"] = {str(k): int(v) for k, v in dropped.items()}
            stats["rule_dropped_rows_total"] = int(dropped.sum())
    df = df[mask]
    if own_nodes:
        df = drop_own_nodes(df, session_name, stats, target)
    for sess, wid, node in PHANTOM_ROWS:
        if sess and sess in session_name:
            df = df[~((df["window_id"] == wid) & (df["node_name"] == node))]
    df = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns])
    log.debug("  cleaning %s: %d -> %d rows", session_name, n0, len(df))
    return df


def apply_stitches(df: pd.DataFrame, session_name: str = "",
                   stats: dict | None = None) -> pd.DataFrame:
    """Give the unknown_<pid> rows back to the named node that owns that pid.

    The map is the deterministic one of identity_lane.stitching_map (the name suffix is the pid of a named node in the
    same run). It must be applied BEFORE clean(), which otherwise throws the unknown_ rows away. It is behind the
    --with-stitches flag, off by default. The unknown_ rows without a match stay as they are and clean() drops them.
    """
    from ros2_anomaly.data.identity_lane import stitching_map
    mapping = stitching_map(df)
    n = 0
    if mapping:
        sel = df["node_name"].isin(mapping.keys())
        n = int(sel.sum())
        df = df.copy()
        df.loc[sel, "node_name"] = df.loc[sel, "node_name"].map(mapping)
        log.info("   %s: stitched %d rows over %d unknown_ names",
                 session_name, n, len(mapping))
    if stats is not None:
        stats["stitched_rows"] = n
        stats["stitches"] = dict(sorted(mapping.items()))
    return df


def derive_psutil_owner(df: pd.DataFrame) -> pd.DataFrame:
    """Elect the psutil owner when the collector does not write it.

    The collector DECLARES the shared processes (sys=psutil_shared inside attribution_source) but does not elect an
    owner: the election happens here. Deterministic rule: inside each (window_id, pid) the owner is the
    lexicographically smallest name among the rows declared shared. A psutil_owner column written by the collector
    would win, and this function would not be called.

    With the creation session the (window, pid) group also holds the SAMPLED row, sys=psutil_exclusive or
    psutil_exclusive_substring, from which the post-processing copied the psutil onto the
    sys=psutil_shared_creation_session rows of the same pid (for example /move_group sampled plus
    /move_group_private_* and two /transform_listener_impl_* copied, 89 windows). Electing the smallest name among the
    shared rows alone would leave TWO copies per pid, the sampled one and the elected one, the photocopy the mask has
    to remove. So: if the group holds exactly one sampled row, that row is the owner (the node the discovery attached
    the process to, with a name stable across boots, while the copied names carry a pointer that changes at every
    start); otherwise the smallest shared name. Without the creation session the shared groups have no sampled rows and
    the first rule never applies.
    """
    if "attribution_source" not in df.columns or "pid" not in df.columns \
            or "window_id" not in df.columns:
        return df
    att = df["attribution_source"].astype("string").fillna("")
    shared = att.str.contains(SHARED_TOKEN, regex=False)
    if not shared.any():
        return df
    df = df.copy()
    node_names = df["node_name"].astype("string")
    key = [df["window_id"], df["pid"]]
    owner_shared = node_names.where(shared).groupby(key).transform("min")
    sys_p = att.str.extract(r"sys=([A-Za-z_]+)", expand=False).fillna("")
    direct = sys_p.str.startswith(EXCLUSIVE_TOKEN)
    n_direct = direct.astype(int).groupby(key).transform("sum")
    direct_name = node_names.where(direct).groupby(key).transform("min")
    owner = owner_shared.where(n_direct != 1, direct_name)
    df["psutil_owner"] = owner.where(shared, "")
    return df


def mask_shared_psutil(df: pd.DataFrame, session_name: str = "",
                       stats: dict | None = None) -> pd.DataFrame:
    """One psutil measurement, several node names: no photocopies.

    The measurement stays ONLY on the owner's row (psutil_owner == node_name); on the rows of the other names that
    share the process the psutil columns become NaN, which the loader treats as a missing series. This way no model
    receives the same column repeated under different names (49,610 copies in one census). The owner comes from the
    psutil_owner column, derived by derive_psutil_owner(). Without attribution_source or psutil_owner the function
    touches nothing.
    """
    if "psutil_owner" not in df.columns:
        return df
    owner = df["psutil_owner"].astype("string")
    copied = (owner.notna() & (owner.str.strip() != "")
              & (owner != df["node_name"].astype("string")))
    n = int(copied.sum())
    if n:
        cols = [c for c in PSUTIL_COLUMNS if c in df.columns]
        df = df.copy()
        df.loc[copied, cols] = float("nan")
        log.info("   %s: %d rows with shared psutil masked (measurement "
                 "left to the owner)", session_name, n)
    if stats is not None:
        stats["masked_psutil_rows"] = n
    return df


def under_supported_columns(df: pd.DataFrame, threshold: int) -> list[str]:
    """node::metric series with fewer than `threshold` observations that are not NA.

    It is the minimum per-column support against the recipient flaw: a column that entered the reference with a
    handful of observations (extreme case: the d30 columns of the corr_broken_link sink, with ONE observation) produces
    meaningless reference statistics. The series under the threshold are only MARKED not judgeable in the run's
    meta.json, not removed.
    """
    metrics = [c for c in df.columns if c not in COORDINATE_COLUMNS]
    if df.empty or not metrics:
        return []
    num = df[metrics].apply(pd.to_numeric, errors="coerce")
    counts = num.notna().groupby(df["node_name"]).sum()
    out = [f"{node}::{m}"
           for node, row in counts.iterrows()
           for m in metrics if int(row[m]) < threshold]
    return sorted(out)


def sidecar_sources(csvs: list[Path], folder: Path, data_root: Path) -> list[Path]:
    """The folders where the side files of a session are looked for: the run folder (or long session), the traces/*
    of its CSVs and, in a deposit, the folder of graphs/ that mirrors the run."""
    sources = {c.parent for c in csvs} | {folder}
    graphs = deposit.graph_folder(data_root, folder)
    if graphs is not None:
        sources.add(graphs)
    return sorted(sources)


def copy_sidecar(sources: list[Path], out_dir: Path) -> list[str]:
    """Copy the side files next to the session.

    Look for graph*.json, node_pid_map*.json and tombstone*.json in every source folder (see sidecar_sources) and copy
    them into the session folder inside the dataset, where the downstream code finds them without feeding them to the
    models. On a name clash (graph.json of the run and of its trace, for example) the later copy gets the prefix of its
    source folder. The content is copied: the timestamps of the files carry nothing the dataset needs. A graph read from
    the raw archive through the private table keeps the keys of the recorder, so it is translated as the deposit
    translates it (names.translate_json_text): the readers of the dataset read the public keys. A graph of the deposit
    is public already and is copied as it is.
    """
    import shutil
    copied: list[str] = []
    seen: set[str] = set()
    for base in sources:
        for pattern in SIDECAR_V2:
            for p in sorted(base.glob(pattern)):
                dest = out_dir / (p.name if p.name not in seen
                                  else f"{p.parent.name}__{p.name}")
                seen.add(p.name)
                out_dir.mkdir(parents=True, exist_ok=True)
                if pattern == "graph*.json" and names.has_legacy_names():
                    text = p.read_text(encoding="utf-8")
                    public_text = names.translate_json_text(text, "graph.json")
                    if public_text != text:
                        dest.write_text(public_text, encoding="utf-8")
                        copied.append(dest.name)
                        continue
                shutil.copyfile(p, dest)
                copied.append(dest.name)
    return sorted(copied)


def count_attribution(df: pd.DataFrame) -> dict[str, int] | None:
    """Rows per class of the sys= part of attribution_source.

    It serves the manifest (rows_per_sys_source, counted on the source CSV, BEFORE cleaning): how many rows have the
    system metrics sampled (psutil_exclusive*), copied (psutil_shared*, masked downstream) or missing (absent,
    absent_creation_session: nodes with a trace but no sampled process). Without the column None is returned.
    """
    if "attribution_source" not in df.columns or df.empty:
        return None
    att = df["attribution_source"].astype("string").fillna("")
    sys_p = att.str.extract(r"sys=([A-Za-z_]+)", expand=False).fillna("?")
    return {str(k): int(v) for k, v in sys_p.value_counts().sort_index().items()}


def load_clean(csv_paths: list[Path], session_name: str,
               derived: bool = True, stitches: bool = False,
               stats: dict | None = None, own_nodes: bool = True,
               target: tuple[str, ...] | None = None) -> pd.DataFrame:
    """Load, clean and derive one session.

    `target` None = reference session (all the dummy nodes stay); a tuple = run with an injection (only the target's
    dummy nodes stay). `own_nodes` False keeps the collector nodes (--keep-own-nodes).
    """
    df = pd.concat([deposit.read_aggregate(p) for p in csv_paths], ignore_index=True)
    if stats is not None and "schema_version" in df.columns:
        sv = pd.to_numeric(df["schema_version"], errors="coerce")
        if sv.notna().any():
            stats["schema_version"] = int(sv.max())
    if stats is not None:
        counts = count_attribution(df)
        if counts:
            stats["rows_per_sys_source"] = counts
    if stitches:
        df = apply_stitches(df, session_name, stats)
    # The election of the psutil owner needs the pid, and it must be made on the whole (window, pid) group: clean()
    # drops ROWS (unknown_, our nodes, misplaced dummy nodes), so the election comes first.
    df = derive_psutil_owner(df)
    df = clean(df, session_name, stats, own_nodes, target)
    df = mask_shared_psutil(df, session_name, stats)
    # The rest pauses of the background: the run folder is two levels above the CSV (run/traces/session_x/).
    if csv_paths:
        df = drop_rest_windows(df, Path(csv_paths[0]).resolve().parents[2],
                               session_name, stats)
    return add_derived(df) if derived else df


def _phase_is_rest(phase_name: str) -> bool:
    """True for a rest phase of the background (rest_<n>). The stem of every phase name must be a public value."""
    stem = phase_name
    head, _, tail = phase_name.rpartition("_")
    if head and tail.isdigit():
        stem = head
    return names.field_value(stem, "activity.json phases[].name") == "rest"


def drop_rest_windows(df: pd.DataFrame, run_dir: Path,
                      session_name: str = "",
                      stats: dict | None = None) -> pd.DataFrame:
    """Drop the windows that fall inside the rest pauses of the background.

    The long baseline of the TIAGo Pro uses the same regime as the background of the blocks, broken by 90 s pauses
    ("rest_N" in activity.json) every 30 minutes, because the head pan of the Pro loses the continuous stream of
    trajectories after an hour and a half. During the pauses the robot is still: those windows are another regime and
    do NOT enter the reference. Every window that overlaps a rest phase even in part is dropped (the times in
    activity.json are in UTC ns, like window_start and window_end of the CSV). Without activity.json, or without rest
    phases, the DataFrame comes back as it is.
    """
    att = run_dir / "activity.json"
    if not att.is_file() or "window_start" not in df.columns:
        return df
    try:
        phases = deposit.read_json(att).get("phases") or []
    except names.UnknownName:
        raise
    except Exception:  # noqa: BLE001
        return df
    rests = [(int(f["start_ns"]), int(f["end_ns"])) for f in phases
             if _phase_is_rest(str(f.get("name", "")))
             and f.get("start_ns") is not None and f.get("end_ns") is not None]
    if not rests:
        return df
    w_start = pd.to_datetime(df["window_start"], format="mixed", utc=True).astype("int64")
    w_end = pd.to_datetime(df["window_end"], format="mixed", utc=True).astype("int64")
    mask = pd.Series(False, index=df.index)
    for a, b in rests:
        mask |= (w_start < b) & (w_end > a)
    dropped = sorted(df.loc[mask, "window_id"].unique().tolist())
    if stats is not None:
        stats["rest_phases"] = len(rests)
        stats["rest_windows_dropped"] = len(dropped)
    if dropped:
        log.info("%s: %d windows in the %d rest pauses of the background dropped from the reference (window_id %s..%s)",
                 session_name, len(dropped), len(rests), dropped[0], dropped[-1])
    return df[~mask].copy()


def no_callbacks(df: pd.DataFrame) -> bool:
    """True if cb_count and pub_count are zero on EVERY row.

    It is not a session without callbacks: it is a session whose trace was never decoded, or whose raw trace no
    longer exists. The two cases cannot be told apart from the CSV, and in both half of the features are fake zeros
    that a model would receive as real measurements.
    """
    for col in ("cb_count", "pub_count"):
        if col in df.columns and (pd.to_numeric(df[col], errors="coerce")
                                  .fillna(0) > 0).any():
            return False
    return True


def write_session(df: pd.DataFrame, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "aggregated_000.csv"
    df.to_csv(path, index=False)
    return {
        "rows": int(len(df)),
        "windows": int(df["window_id"].nunique()),
        "nodes": int(df["node_name"].nunique()),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()[:16],
    }


def pool_sessions(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Join several clean sessions into a single reference.

    The window_ids are shifted so that they do not collide: each session starts again where the previous one ends.
    The derived features (d30_*) are already computed INSIDE each session by load_clean, so no delta is born across the
    seam, which would be a jump between two boots presented as a ramp, exactly the kind of fault to detect.
    """
    out, offset = [], 0
    for df in frames:
        if df is None or df.empty:
            continue
        d = df.copy()
        d["window_id"] = d["window_id"] - int(d["window_id"].min()) + offset
        offset = int(d["window_id"].max()) + 1
        out.append(d)
    if not out:
        return pd.DataFrame()
    return pd.concat(out, ignore_index=True)


def degradation_provenance(a: dict) -> dict:
    """Where the degradation of a run comes from: a dummy node of ours or a node of the stack.

    `anomaly_type` does not tell the two routes apart: the runs whose folders are called corr_link_stack_node have
    anomaly_type corr_broken_link, like the dummy-node runs. The two routes are different experiments:

      dummy node   the target is corr_link, a C++ node of the injector started for the run. It does NOT exist in the
                   baseline, so for those runs the only possible reference is P0. The degradation is produced by the
                   node itself, inside its own code.
      stack node   the target is a production node of the robot (/move_group, /target_detector_server), present in
                   every baseline, hence with every protocol available. The degradation is netem on its UDP ports,
                   outside the node, and it also falls on the nodes it talks to.

    These fields keep the distinction in the data without splitting the type. The injection log carries either the
    key `dummy_node` or the key `degradation`, never both; `mechanism`, `effective_mechanism` and `fallback` have the
    same name inside both, so they are read from the dictionary that is present. Two shapes are normalised here:
    `dummy_node.activation` is a STRING ("activated") while `degradation.activation` is a dictionary with the key
    `outcome`; and `dummy_node.fallback` is an empty string where `degradation.fallback` is False. The raw value stays
    next to the normalised one.
    """
    deg = a.get("degradation") if isinstance(a.get("degradation"), dict) else None
    probe = a.get("dummy_node") if isinstance(a.get("dummy_node"), dict) else None
    source = deg if deg is not None else (probe if probe is not None else {})
    route = "stack_node" if deg is not None else ("dummy_node" if probe is not None else "unknown")
    eff = source.get("activation")
    if isinstance(eff, dict):
        outcome = eff.get("outcome")
    elif isinstance(eff, str):
        outcome = eff or None
    else:
        outcome = None
    fallback = source.get("fallback")
    tgt = a.get("target") if isinstance(a.get("target"), dict) else {}
    return {
        "route": route,
        "mechanism": source.get("mechanism"),
        "effective_mechanism": source.get("effective_mechanism"),
        "fallback": bool(fallback),
        "fallback_raw": fallback,
        "sham": bool(source.get("sham")),
        "activation_outcome": outcome,
        "target_name": tgt.get("node_name") or tgt.get("process_name"),
        "target_is_stack_node": bool(tgt.get("node_name")),
    }


def anomaly_range_seconds(run_dir: Path, df_test: pd.DataFrame) -> tuple[str, dict] | tuple[None, dict]:
    """Interval of the fault in seconds from the start of the test session.

    The evaluation renormalises the test set so that the first observed window is 0, so the ground truth is expressed
    relative to that one.
    """
    log_path = run_dir / "anomaly_log.json"
    if not log_path.exists():
        return None, {"reason": "no anomaly_log.json"}
    try:
        a = _first_anomaly(run_dir)
    except names.UnknownName:
        raise
    except Exception as exc:  # noqa: BLE001
        return None, {"reason": f"unreadable anomaly_log.json: {exc}"}

    start_ns, end_ns = int(a["start_ns"]), int(a["end_ns"])
    first = df_test.sort_values("window_id").iloc[0]
    t_first = ns_of(str(first["window_start"]))
    w_first = int(first["window_id"])

    s_rel = (start_ns - t_first) / 1e9
    e_rel = (end_ns - t_first) / 1e9
    info = {
        "anomaly_type": a.get("anomaly_type"),
        # The route of the degradation is here, and not in the two places that build the run's entry, because this
        # function is called by both branches (robot and simulation) and by the discard exits: the provenance also
        # travels with the discarded runs and the sham controls.
        **degradation_provenance(a),
        "return_code": a.get("return_code"),
        "target": (a.get("target") or {}).get("process_name")
                  or (a.get("target") or {}).get("target_node"),
        "duration_s": a.get("duration_seconds"),
        "first_window_id": w_first,
        "start_seconds": round(s_rel, 3),
        "end_seconds": round(e_rel, 3),
    }
    if e_rel <= 0:
        return None, {**info, "reason": "anomaly entirely before the session"}
    # An injection that ran without producing a fault is a negative control (sham), not a positive: it does not count
    # as an event to detect, otherwise recall would be computed on a fault that is not there.
    if a.get("return_code") not in (0, None) or (e_rel - s_rel) < WINDOW_SECONDS:
        return None, {**info, "reason": "injection failed or without duration: sham control"}
    return f"{max(s_rel, 0.0):.0f}-{e_rel:.0f}", info


def split_pre_injection(df: pd.DataFrame, start_ns: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split into (clean windows before the injection, the whole run)."""
    # w_start is unused, but parsing it fails loudly on a malformed window_start
    w_start = pd.to_datetime(df["window_start"], format="mixed", utc=True)  # noqa: F841
    w_end = pd.to_datetime(df["window_end"], format="mixed", utc=True)
    cutoff = pd.Timestamp(start_ns, unit="ns", tz="UTC")
    pre = df[w_end <= cutoff]
    return pre, df


# ------------------------------------------------------------------------ boot
# The boot, not the folder, is the grouping unit of the folds: two blocks recorded without a reboot in between are a
# single fold, and counting them apart would inflate the degrees of freedom of the paired test with a repetition that
# is not one. The boot instant comes from the provenance: capture instant minus uptime.
#
# Declared tolerance for saying that two recordings come from the same boot. Inside a block the spread of the instant
# lies between 0.014 and 0.097 seconds, and the distance between two different boots never goes below twenty minutes:
# five seconds sit two orders of magnitude above the worst internal gap and three below the separation between boots.
BOOT_TOLERANCE_S = 5.0


def boot_instant_candidates(j: object) -> list[tuple[str, float, str]]:
    """The boot instants declared by a provenance already loaded.

    A «stamp» is a JSON object that carries `captured_ns` or `captured_at`. The `uptime_s` that belongs to it is
    looked for in two places only, in this order: in the SAME object, and in its direct child `host`. Nowhere else: in
    a file with two stamps the two values must come from the same object.

    `captured_ns` has sub-second precision and is preferred; with `captured_at` alone the instant is truncated to the
    second.

    Returns [(path in the JSON, unix instant in seconds, field used)].
    """
    out: list[tuple[str, float, str]] = []

    def visit(o: object, path: str) -> None:
        if isinstance(o, dict):
            if "captured_ns" in o or "captured_at" in o:
                up = o.get("uptime_s")
                if up is None and isinstance(o.get("host"), dict):
                    up = o["host"].get("uptime_s")
                if up is not None:
                    try:
                        if o.get("captured_ns") is not None:
                            t, field = int(o["captured_ns"]) / 1e9, "captured_ns"
                        else:
                            t = datetime.fromisoformat(
                                str(o["captured_at"]).replace("Z", "+00:00")
                            ).timestamp()
                            field = "captured_at"
                        out.append((path or "<root>", t - float(up), field))
                    except (TypeError, ValueError):
                        pass
            for k, v in o.items():
                visit(v, f"{path}.{k}" if path else str(k))
        elif isinstance(o, list):
            for v in o:
                visit(v, f"{path}[]")

    visit(j, "")
    return out


def boot_instant(prov: Path, log_: logging.Logger | None = None) -> float | None:
    """Boot instant from a provenance_pre.json, in unix seconds, or None.

    None is never silent: the caller turns it into a fold name that says the reason (__NO_PROVENANCE,
    __AMBIGUOUS_BOOT) and lists it in the manifest.
    """
    lg = log_ or logging.getLogger(__name__)
    try:
        j = deposit.read_json(prov)
    except names.UnknownName:
        raise
    except Exception as e:                                  # noqa: BLE001
        lg.error("unreadable provenance %s: %s", prov, e)
        return None
    cand = boot_instant_candidates(j)
    if not cand:
        lg.error("provenance without a (captured_*, uptime_s) pair: %s", prov)
        return None
    values = [c[1] for c in cand]
    if max(values) - min(values) > BOOT_TOLERANCE_S:
        lg.error("provenance with %d stamps disagreeing by more than %.1f s (%s): %s",
                 len(cand), BOOT_TOLERANCE_S,
                 "; ".join(f"{p}={v:.3f}" for p, v, _ in cand), prov)
        return None
    return min(values)


def group_boots(instants: dict[str, float],
                tolerance: float = BOOT_TOLERANCE_S
                ) -> dict[str, str]:
    """From {run_key: instant} to {run_key: boot name}.

    Single-linkage grouping on the sorted instants: a new group opens when the jump from the previous instant exceeds
    the tolerance. The name is `boot_<unix second of the first instant of the group>`, readable and independent of how
    many runs the group holds.
    """
    out: dict[str, str] = {}
    name, prev = "", None
    for k, t in sorted(instants.items(), key=lambda kv: (kv[1], kv[0])):
        if prev is None or (t - prev) > tolerance:
            name = f"boot_{int(t)}"
        out[k] = name
        prev = t
    return out


def check_boots(boot_names: dict[str, str],
                block_of: dict[str, str]) -> list[str]:
    """The two checks of the boots: an error if a block yields two boot keys or a key covers two blocks.

    The errors are returned, not raised: the caller writes them in the manifest and prints them. The second condition
    is legitimate where several blocks share a boot; in the deposit one block holds one boot, except the two
    simulation blocks that share one.
    """
    per_block: dict[str, set[str]] = {}
    per_name: dict[str, set[str]] = {}
    for k, n in boot_names.items():
        b = block_of[k]
        per_block.setdefault(b, set()).add(n)
        per_name.setdefault(n, set()).add(b)
    errors: list[str] = []
    for b, ns in sorted(per_block.items()):
        if len(ns) > 1:
            errors.append(f"block {b} yields {len(ns)} boot keys: {sorted(ns)}")
    for n, bs in sorted(per_name.items()):
        if len(bs) > 1:
            errors.append(f"boot key {n} covers {len(bs)} blocks: {sorted(bs)}")
    return errors

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="root of the deposit")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-pre-windows", type=int, default=12,
                    help="runs with fewer clean windows before the injection than this produce no P0")
    ap.add_argument("--no-pooled", action="store_true",
                    help="skip P3 and P4, the pooled references")
    ap.add_argument("--no-derived", action="store_true",
                    help="do not compute ratios and deltas over k windows "
                         "(for the ablation: with and without derived features)")
    ap.add_argument("--with-stitches", action="store_true",
                    help="apply the unknown_<pid> -> named node join of "
                         "identity_lane.stitching_map; off by default: "
                         "without the flag the unknown_ rows are dropped")
    ap.add_argument("--with-simulation-blocks", action="store_true",
                    help="the blocks of the simulation machines of --machines "
                         "in the simulation evaluation catalogue become "
                         "evaluation runs with their own protocols (P0 before "
                         "the injection like the robots, P1 baseline of ANOTHER "
                         "simulation block, P2 simulation D session closest in "
                         "time, P3 HONEST pool of only the baselines of the "
                         "blocks with the anti-oracle protocol, minimum 2 "
                         "blocks); each simulation run declares in the manifest "
                         "its machine class and whether it comes from the "
                         "anti-oracle protocol; off by default: without the "
                         "flag the simulation blocks are only P4 pool "
                         "baselines")
    ap.add_argument("--with-minimum-support", action="store_true",
                    help="mark as not judgeable the node::metric series with "
                         "fewer than --min-column-support observations in "
                         "the reference that are not NA")
    ap.add_argument("--min-column-support", type=int, default=45,
                    help="minimum observations in the reference for a "
                         "node::metric series to be judgeable (default 45 = "
                         "7.5 minutes with 10 s windows: below that, the "
                         "reference mean and variance cannot support a "
                         "judgement; the extreme case measured is the "
                         "recipient flaw, d30 columns of the "
                         "corr_broken_link sink that entered with one single "
                         "observation)")
    ap.add_argument("--machines", default=DEFAULT_MACHINES,
                    help="machines to read, comma separated, each "
                         "<machine>[:<blocks folder>]; the class (robot or "
                         "simulation) comes from the name table; default "
                         "'%(default)s'. Example: tiago,simulation")
    ap.add_argument("--keep-own-nodes", action="store_true",
                    help="do NOT drop the collector nodes (/collector_*) and "
                         "the misplaced dummy nodes (a dummy node in a run it "
                         "is not the target of); by default they are dropped "
                         "and counted in the manifest. /orchestrator_v2 stays "
                         "dropped anyway (DROP_NODES, eta^2 = 0.914)")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(message)s",
    )

    try:
        machines = parse_machines(args.machines)
    except ValueError as exc:
        log.error("--machines: %s", exc)
        return 2
    robot_envs = [a for a in machines if a["class"] == "robot"]
    sim_envs = [a for a in machines if a["class"] == "simulation"]
    own_nodes = not args.keep_own_nodes

    data_root, out = args.data.expanduser(), args.out.expanduser()
    sessions = out / "sessions"
    manifest: dict = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "source": str(data_root),
        "machines": machines,
        "rules": {
            "dropped_nodes": sorted(DROP_NODES) + [p + "*" for p in DROP_NODE_PREFIXES],
            "own_nodes": {
                "active": own_nodes,
                "exact": sorted(OWN_NODES_EXACT),
                "prefixes": list(OWN_NODE_PREFIXES),
                "misplaced_dummy_nodes": ("the dummy nodes (PROBE_PREFIXES and INJECTOR_PROBES_EXACT) stay only in "
                                          "the runs they are the target of; in the references they all stay"),
            },
            "dropped_columns": sorted(DROP_COLUMNS),
            "phantom_rows": [list(r) for r in PHANTOM_ROWS],
            "window_seconds": WINDOW_SECONDS,
            "derived_features": [] if args.no_derived else list(DERIVED_COLUMNS),
            "stitches": bool(args.with_stitches),
            "simulation_blocks": bool(args.with_simulation_blocks),
            "minimum_column_support": (args.min_column_support
                                       if args.with_minimum_support else None),
            "schema2": "passthrough columns " + ", ".join(SCHEMA2_PASSTHROUGH)
                       + "; shared psutil masked outside the owner (with the creation session the owner is the "
                         "sampled row, psutil_exclusive*); sidecar files copied into the session",
        },
        "sessions": {},
        "runs": {},
        "discarded": {},
    }

    def _long_name(env: dict, letter: str) -> str:
        """<machine>_A, <machine>_B, ...; simulation_D_<date> for the simulation D sessions."""
        return f"{env['name']}_{letter}"

    def _pool_name(env: dict, suffix: str = "") -> str:
        """pool_<machine> for P3, pool_<machine>_and_simulation for P4."""
        return f"pool_{env['name']}{suffix}"

    def _blocks_folder(env: dict) -> Path:
        return data_root / env["name"] / env["blocks_folder"]

    # ---- 1. the long robot sessions: P2 reference and clean training ----
    log.info("== long sessions (P2 reference and training)")
    # machine -> letter (A, B, C, D) -> name of the written session
    long_sessions: dict[str, dict[str, str]] = {a["name"]: {} for a in robot_envs}
    # Folders expected to produce something that do not: the symptom of a broken input is a missing message, not an
    # error, so they are listed.
    expected_empty: list[str] = []
    no_cb: list[str] = []
    # runs whose aggregate the deposit leaves out because it is empty: the launch discarded them for lack of callbacks
    empty_aggregates = deposit.empty_aggregate_runs(data_root)
    reference_nodes: dict[str, set[str]] = {}
    # Machines whose folder exists under --data: a listed machine that does not exist is reported and put among the
    # expected empty, and a --machines in which NO folder exists is a wrong --data (exit with an error, after section 2).
    found: dict[str, bool] = {}
    for a in machines:
        found[a["name"]] = (data_root / a["name"]).is_dir()
        if not found[a["name"]]:
            log.error("   machine %s: folder %s missing", a["name"],
                      data_root / a["name"])
            expected_empty.append(a["name"])
    # run key -> block folder on disk: the fold resolver reads the provenance from here
    block_folder: dict[str, Path] = {}
    # rows and nodes dropped by the rule of our nodes, over the whole dataset
    dropped_own: dict[str, int] = {}
    dropped_probes: dict[str, int] = {}
    dropped_by_rule: dict[str, int] = {}
    own_rows_total = 0
    drop_rows_total = 0

    def _record_dropped(st: dict) -> None:
        nonlocal own_rows_total, drop_rows_total
        own_rows_total += int(st.get("own_node_rows_dropped", 0))
        drop_rows_total += int(st.get("rule_dropped_rows_total", 0))
        for k, v in st.get("rule_dropped_rows", {}).items():
            dropped_by_rule[k] = dropped_by_rule.get(k, 0) + v
        for k, v in st.get("own_nodes_dropped", {}).items():
            dropped_own[k] = dropped_own.get(k, 0) + v
        for k, v in st.get("misplaced_dummy_nodes_dropped", {}).items():
            dropped_probes[k] = dropped_probes.get(k, 0) + v
    # Under-supported series for every session usable as a reference; filled only with --with-minimum-support.
    under_support: dict[str, list[str]] = {}

    def _support(name: str, df: pd.DataFrame) -> None:
        if args.with_minimum_support:
            under_support[name] = under_supported_columns(
                df, args.min_column_support)
            if under_support[name]:
                log.info("   %-28s %d series under support %d",
                         name, len(under_support[name]),
                         args.min_column_support)

    # All the clean data of each robot, set aside for the pooled references P3 and P4: per machine, because a pool that
    # mixes two machines is a different experiment from "is it worth joining all the clean data I have".
    frames_robot: dict[str, list[pd.DataFrame]] = {
        a["name"]: [] for a in robot_envs}
    for env in robot_envs:
        # A long session keeps its aggregate either at the top of its folder or under traces/<session>/: both places
        # are read.
        candidates = deposit.long_sessions(data_root / env["name"])
        for d in candidates:
            # The E sessions hold an injected fault: they are not clean references and must NOT end up among the P2
            # references or in the P3 and P4 pools.
            if d.name.startswith("session_E"):
                log.info("   %-28s excluded from the references (not clean)", d.name)
                continue
            csvs = [c for c in sorted(d.glob("aggregated*.csv")) if c.suffix == ".csv"]
            if not csvs:
                csvs = sorted(d.glob("traces/*/aggregated_*.csv"))
                csvs = [c for c in csvs if c.suffix == ".csv"]
            if not csvs:
                log.error("   %-28s EXPECTED but without any aggregated*.csv", d.name)
                expected_empty.append(d.name)
                continue
            letter = d.name.split("_")[1]            # A, B, C, D
            name = _long_name(env, letter)           # tiago_pro_A, ...
            if name in manifest["sessions"]:
                log.error("   %-28s two long sessions with the same letter "
                          "%s on machine %s: kept the first, skipped "
                          "this one", d.name, letter, env["name"])
                continue
            st: dict = {}
            df = load_clean(csvs, d.name, derived=not args.no_derived,
                            stitches=args.with_stitches, stats=st,
                            own_nodes=own_nodes)
            _record_dropped(st)
            info = write_session(df, sessions / name)
            _support(name, df)
            sc = copy_sidecar(sidecar_sources(csvs, d, data_root),
                              sessions / name)
            if sc:
                st["sidecar"] = sc
            long_sessions[env["name"]][letter] = name
            reference_nodes[name] = set(df["node_name"].unique())
            frames_robot[env["name"]].append(df)
            manifest["sessions"][name] = {**info, **st, "origin": str(d),
                                          "machine": env["name"]}
            log.info("   %-10s %6d rows  %4d windows  %3d nodes",
                     name, info["rows"], info["windows"], info["nodes"])

        if "A" not in long_sessions[env["name"]]:
            # A machine without long sessions: the P2 leg of its runs is skipped and declared in the manifest
            # (p2_skipped); a wrong --data is caught by the "nothing found" check at the end of section 2.
            log.error("   machine %s: session A missing, no P2 for its "
                      "runs", env["name"])

    # ---- 2. the injection blocks ----
    n_ok = 0
    # machine -> block name -> written baseline session (for P1)
    robot_baselines: dict[str, dict[str, str]] = {a["name"]: {} for a in robot_envs}
    robot_blocks: list[tuple[dict, Path]] = []
    for env in robot_envs:
        folder = _blocks_folder(env)
        if not folder.is_dir() and (data_root / env["name"]).is_dir():
            log.error("   machine %s: blocks folder %s missing",
                      env["name"], folder)
            expected_empty.append(f"{env['name']}/{env['blocks_folder']}")
        robot_blocks += [(env, b) for b in deposit.blocks(folder)] if folder.is_dir() else []
    for env, block in robot_blocks:
        base_dir = block / "00_baseline"
        base_csvs = deposit.aggregates(base_dir)
        base_name = f"{block.name}__baseline"
        st_base: dict = {}
        if base_csvs and base_name in manifest["sessions"]:
            log.error("== %s  name clash with an already written baseline "
                      "(same block name on another machine): "
                      "baseline skipped, no P1", block.name)
            manifest["discarded"][f"{env['name']}::{base_name}"] = \
                "name clash with a baseline of another machine"
            base_csvs = []
        if base_csvs:
            df_base = load_clean(base_csvs, base_name, derived=not args.no_derived,
                                 stitches=args.with_stitches, stats=st_base,
                                 own_nodes=own_nodes)
            _record_dropped(st_base)
            if no_callbacks(df_base):
                log.error("== %s  baseline WITHOUT CALLBACKS: no P1", block.name)
                no_cb.append(base_name)
                base_csvs = []
                df_base = None
        if base_csvs:
            info = write_session(df_base, sessions / base_name)
            _support(base_name, df_base)
            sc = copy_sidecar(sidecar_sources(base_csvs, base_dir, data_root),
                              sessions / base_name)
            if sc:
                st_base["sidecar"] = sc
            frames_robot[env["name"]].append(df_base)
            robot_baselines[env["name"]][block.name] = base_name
            manifest["sessions"][base_name] = {**info, **st_base,
                                               "origin": str(base_dir),
                                               "machine": env["name"]}
            log.info("== %s  (baseline: %d windows)", block.name, info["windows"])
        else:
            log.warning("== %s  (no 00_baseline: no P1)", block.name)

        for run_dir in deposit.run_folders(block):
            # 00_baseline is the reference, not a run; the creation session is not a run folder
            if run_dir.name.startswith("00_") or run_dir.name in NOT_RUN_FOLDERS:
                continue
            key = f"{block.name}__{run_dir.name}"
            if key in manifest["runs"] or key in manifest["discarded"]:
                manifest["discarded"][f"{env['name']}::{key}"] = \
                    "name clash with a run of another machine"
                log.error("   %-34s name CLASH with a run of another "
                          "machine: skipped", key)
                continue
            csvs = deposit.aggregates(run_dir)
            if not csvs:
                if (env["name"], names.block_number(block.name), run_dir.name) in empty_aggregates:
                    manifest["discarded"][key] = NO_CALLBACKS_REASON
                    no_cb.append(key)
                    log.error("   %-34s DISCARDED: no callbacks (aggregate empty, not deposited)", run_dir.name)
                else:
                    manifest["discarded"][key] = "no aggregated_000.csv"
                continue
            st_run: dict = {}
            df = load_clean(csvs, key, derived=not args.no_derived,
                            stitches=args.with_stitches, stats=st_run,
                            own_nodes=own_nodes,
                            target=run_target(run_dir))
            _record_dropped(st_run)
            if df.empty:
                manifest["discarded"][key] = "empty csv after cleaning"
                continue
            if no_callbacks(df):
                manifest["discarded"][key] = NO_CALLBACKS_REASON
                no_cb.append(key)
                log.error("   %-34s DISCARDED: no callbacks (%s)",
                          run_dir.name, manifest["discarded"][key][:40])
                continue

            rng, info = anomaly_range_seconds(run_dir, df)
            if rng is None:
                manifest["discarded"][key] = info.get("reason", "no ground truth")
                log.info("   %-34s DISCARDED (%s)", run_dir.name, manifest["discarded"][key])
                continue

            test_name = f"{key}__test"
            t_info = write_session(df, sessions / test_name)
            sc = copy_sidecar(sidecar_sources(csvs, run_dir, data_root),
                              sessions / test_name)
            if sc:
                st_run["sidecar"] = sc
            manifest["sessions"][test_name] = {**t_info, **st_run,
                                               "origin": str(run_dir),
                                               "machine": env["name"]}

            a = _first_anomaly(run_dir)
            pre, _ = split_pre_injection(df, int(a["start_ns"]))
            n_pre = pre["window_id"].nunique() if not pre.empty else 0

            entry = {**info, "test_session": test_name, "protocols": [],
                     "machine": env["name"]}
            block_folder[key] = block

            # P0 - reference internal to the run
            if n_pre >= args.min_pre_windows:
                pre_name = f"{key}__pre"
                p_info = write_session(pre, sessions / pre_name)
                _support(pre_name, pre)
                manifest["sessions"][pre_name] = {**p_info, "origin": str(run_dir),
                                                  "machine": env["name"]}
                _write_meta(out / "P0" / key, pre_name, test_name, rng,
                            under_support.get(pre_name),
                            args.min_column_support)
                entry["protocols"].append("P0")
            else:
                entry["p0_skipped"] = f"only {n_pre} clean windows before the injection"

            # P1 - baseline of the same block
            if block.name in robot_baselines[env["name"]]:
                _write_meta(out / "P1" / key, base_name, test_name, rng,
                            under_support.get(base_name),
                            args.min_column_support)
                entry["protocols"].append("P1")

            # P2 - another boot, another day, SAME machine.
            #
            # The reference is not always session A. The correlation faults run on dummy nodes (corr_*) that did not
            # exist in the idle of session A: using it there would ask the model "do you see a node never seen?"
            # instead of "do you see the broken relation?". For those runs the reference is session D, the idle
            # recorded with the dummy nodes running. The sessions are those of the run's machine: another robot is
            # not another boot, it is another machine.
            test_nodes = set(df["node_name"].unique())
            env_long = long_sessions[env["name"]]
            ref_p2 = env_long.get("A")
            # The dummy nodes by declared prefix (is_probe: PROBE_PREFIXES plus INJECTOR_PROBES_EXACT).
            probes = {n for n in test_nodes if is_probe(n)}
            if ref_p2 is None:
                entry["p2_skipped"] = (
                    f"no long session A for machine {env['name']}")
            else:
                if probes and not probes <= reference_nodes.get(ref_p2, set()):
                    ref_d = env_long.get("D")
                    if ref_d and probes <= reference_nodes.get(ref_d, set()):
                        ref_p2 = ref_d
                    else:
                        entry["p2_warning"] = (
                            f"{len(probes)} dummy nodes missing from every "
                            f"reference")
                        log.warning("   %-34s P2 without a band for %d dummy nodes",
                                    run_dir.name, len(probes))
                _write_meta(out / "P2" / key, ref_p2, test_name, rng,
                            under_support.get(ref_p2),
                            args.min_column_support)
                entry["p2_reference"] = ref_p2
                entry["protocols"].append("P2")

            entry["n_pre_windows"] = int(n_pre)
            entry["range_seconds"] = rng
            manifest["runs"][key] = entry
            n_ok += 1
            log.info("   %-34s %-22s %6s s  pre=%3d  %s",
                     run_dir.name, info["anomaly_type"], rng, n_pre,
                     "+".join(entry["protocols"]))

    if not any(found.values()):
        log.error("== nothing found on any machine (%s) under %s: "
                  "wrong --data or --machines",
                  ", ".join(a["name"] for a in machines), data_root)
        return 1

    # ---- 2bis. P3 and P4: POOLED references ----
    #
    # P0, P1 and P2 answer "how much does a distant reference cost", and keep the references apart. P3 and P4 answer
    # "is it worth joining all the clean data I have?". What does NOT enter: the windows before and after the
    # injection of the runs; they are clean, but they belong to the TEST sessions, and training on them would be a leak.
    if not args.no_pooled and manifest["runs"]:
        # The simulation frames (long sessions and 00_baseline of the blocks) of ALL the listed simulation machines,
        # read once and joined to the clean data of each robot for its P4. P4 adds the simulation: the node graph is
        # different, so it brings many series that do not exist on the robot, and that is the question, whether extra
        # simulated data helps or only adds columns the model has to learn to ignore.
        frames_sim = []
        for sim_env in sim_envs:
            for d in deposit.long_sessions(data_root / sim_env["name"]):
                csvs = [c for c in sorted(d.glob("aggregated*.csv"))
                        if c.suffix == ".csv"]
                if csvs:
                    st_s: dict = {}
                    frames_sim.append(load_clean(
                        csvs, d.name, derived=not args.no_derived,
                        stitches=args.with_stitches, stats=st_s,
                        own_nodes=own_nodes))
                    _record_dropped(st_s)
            for b in deposit.blocks(_blocks_folder(sim_env)):
                cs = deposit.aggregates(b / "00_baseline")
                if cs:
                    st_s = {}
                    dfb = load_clean(cs, f"{b.name}__baseline",
                                     derived=not args.no_derived,
                                     stitches=args.with_stitches,
                                     stats=st_s, own_nodes=own_nodes)
                    _record_dropped(st_s)
                    if no_callbacks(dfb):
                        log.error("   %s baseline without callbacks: out of "
                                  "the pool", b.name)
                        no_cb.append(f"{b.name}__baseline")
                    else:
                        frames_sim.append(dfb)

        for env in robot_envs:
            env_runs = {k: e for k, e in manifest["runs"].items()
                        if e.get("machine") == env["name"]}
            if not env_runs:
                continue
            p3_name = _pool_name(env)                 # pool_tiago
            df_pool = pool_sessions(frames_robot[env["name"]])
            if not df_pool.empty:
                info = write_session(df_pool, sessions / p3_name)
                _support(p3_name, df_pool)
                manifest["sessions"][p3_name] = {
                    **info, "machine": env["name"],
                    "origin": "union: long sessions and block baselines"}
                log.info("== P3  pooled reference %s: %d windows, %d nodes",
                         env["name"], info["windows"], info["nodes"])
                for key, e in env_runs.items():
                    _write_meta(out / "P3" / key, p3_name,
                                e["test_session"], e["range_seconds"],
                                under_support.get(p3_name),
                                args.min_column_support)
                    e["protocols"].append("P3")

            if frames_sim and not df_pool.empty:
                p4_name = _pool_name(env, "_and_simulation")     # pool_tiago_and_simulation
                df_rs = pool_sessions(frames_robot[env["name"]] + frames_sim)
                info = write_session(df_rs, sessions / p4_name)
                _support(p4_name, df_rs)
                manifest["sessions"][p4_name] = {
                    **info, "machine": env["name"],
                    "origin": "union: robot and simulation ("
                               + ", ".join(a["name"] for a in sim_envs)
                               + ")"}
                log.info("== P4  pooled reference %s+simulation: %d windows, "
                         "%d nodes", env["name"], info["windows"],
                         info["nodes"])
                for key, e in env_runs.items():
                    _write_meta(out / "P4" / key, p4_name,
                                e["test_session"], e["range_seconds"],
                                under_support.get(p4_name),
                                args.min_column_support)
                    e["protocols"].append("P4")

    # ---- 2ter. the SIMULATION blocks as evaluation runs ----
    #
    # Behind --with-simulation-blocks, off by default: without the flag this section runs nothing.
    #
    # Protocols of the simulation runs (a missing leg is declared in the manifest, as for the robots):
    #   P0  clean windows of the run itself before the injection (like the robots)
    #   P1  00_baseline of ANOTHER simulation block: the one whose date (YYYY-MM-DD prefix of the name) is closest; on
    #       a tie the smaller name wins
    #   P2  the simulation D session (idle of the same machine, a long session named <date>_D_*) closest in time, same
    #       rule
    #   P3  HONEST pool: union of the 00_baseline of ONLY the blocks with the anti-oracle protocol (criterion and
    #       minimum at MIN_SIM_POOL_BLOCKS); the P3 leg exists only if the honest pool exists and the block itself is
    #       part of it: the other blocks lose it and declare it in the manifest (p3_skipped)
    #   P4  a leg only for the robot runs; the simulation blocks enter the P4 pool as baselines, EVEN those without the
    #       protocol
    if args.with_simulation_blocks:
        log.info("== simulation blocks as evaluation runs (--with-simulation-blocks)")

        # Machine class and anti-oracle provenance declared for EVERY run, robot ones included: the selection of the
        # folds downstream must not guess from the names. Presence of the optional field "protocol" in
        # anomaly_log.json = recorded with the anti-oracle protocol.
        for e in manifest["runs"].values():
            e["machine_class"] = "robot"
            try:
                orig = Path(manifest["sessions"][e["test_session"]]["origin"])
                a0 = deposit.read_json(orig / "anomaly_log.json")["anomalies"][0]
                e["anti_oracle_protocol"] = "protocol" in a0
            except names.UnknownName:
                raise
            except Exception:
                e["anti_oracle_protocol"] = False

        def _name_date(name: str):
            return datetime.fromisoformat(name[:10]).date()

        def _nearest(block_name: str, candidates: list[str]) -> str:
            """The candidate whose date is closest to that of the block.

            The date is the YYYY-MM-DD prefix of the folder name; at equal distance in days the smaller name wins. One
            rule for P1 and P2.
            """
            ref = _name_date(block_name)
            return min(candidates,
                       key=lambda c: (abs((_name_date(c) - ref).days), c))

        # Each simulation machine is a world of its own: its D sessions, its blocks, its honest pool.
        for sim_env in sim_envs:
            sim_blocks_folder = _blocks_folder(sim_env)
            sim_pool_name = _pool_name(sim_env)        # pool_simulation
            log.info("== simulation machine %s (blocks in %s)", sim_env["name"],
                     sim_blocks_folder)
            # -- the simulation D sessions: the P2 reference of the same machine --
            d_sessions: list[str] = []       # folder names of the D sessions
            d_name_of: dict[str, str] = {}   # folder -> written session name
            for d in deposit.long_sessions(data_root / sim_env["name"]):
                if "_D_" not in d.name:
                    continue
                csvs = [c for c in sorted(d.glob("aggregated*.csv"))
                        if c.suffix == ".csv"]
                if not csvs:
                    csvs = [c for c in sorted(d.glob("traces/*/aggregated_*.csv"))
                            if c.suffix == ".csv"]
                if not csvs:
                    log.error("   %-28s simulation D EXPECTED but without aggregated*.csv",
                              d.name)
                    expected_empty.append(d.name)
                    continue
                name = _long_name(sim_env, f"D_{d.name[:10]}")
                if name in manifest["sessions"]:
                    log.error("   %-28s two simulation D sessions with the same date: kept the "
                              "first, skipped this one", d.name)
                    continue
                st_d: dict = {}
                df_d = load_clean(csvs, d.name, derived=not args.no_derived,
                                  stitches=args.with_stitches, stats=st_d,
                                  own_nodes=own_nodes)
                _record_dropped(st_d)
                if no_callbacks(df_d):
                    log.error("   %-28s simulation D WITHOUT CALLBACKS: out of the "
                              "references", d.name)
                    no_cb.append(name)
                    continue
                info = write_session(df_d, sessions / name)
                _support(name, df_d)
                sc = copy_sidecar(sidecar_sources(csvs, d, data_root),
                                  sessions / name)
                if sc:
                    st_d["sidecar"] = sc
                manifest["sessions"][name] = {**info, **st_d,
                                              "origin": str(d),
                                              "machine_class": "simulation", "machine": sim_env["name"]}
                d_sessions.append(d.name)
                d_name_of[d.name] = name
                log.info("   %-14s %6d rows  %4d windows  %3d nodes",
                         name, info["rows"], info["windows"], info["nodes"])

            # -- the simulation blocks in scope: criterion on the content --
            sim_blocks: list[Path] = []
            # block name -> recorded with the anti-oracle protocol: True only if ALL the runs of the block declare the
            # "protocol" field in their anomaly_log.json (same criterion as the per-run field of the manifest)
            block_has_protocol: dict[str, bool] = {}
            for block in deposit.blocks(sim_blocks_folder):
                types: set = set()
                with_protocol: list[bool] = []
                for log_path in sorted(block.glob("*/anomaly_log.json")):
                    try:
                        anomalies = deposit.read_json(log_path).get("anomalies", [])
                        for a0 in anomalies:
                            types.add(a0.get("anomaly_type"))
                        if anomalies:
                            with_protocol.append("protocol" in anomalies[0])
                    except names.UnknownName:
                        raise
                    except Exception:
                        continue
                if types & SIM_EVALUATION_CATALOG:
                    sim_blocks.append(block)
                    block_has_protocol[block.name] = (bool(with_protocol)
                                                      and all(with_protocol))
                elif not types and any(block.glob("*/*/anomaly_log.json")):
                    # anomaly_log one level below the expected one: the signature of a doubled folder in a transfer
                    log.error("   %-28s simulation block with one folder level too "
                              "many: skipped",
                              block.name)
                    expected_empty.append(block.name)
                else:
                    log.info("   %-28s outside the evaluation catalogue: only "
                             "a P4 pool baseline", block.name)

            # -- the baselines of the blocks in scope: P1 legs and P3 pool --
            sim_baselines: dict[str, str] = {}    # block name -> baseline session
            # (block name, frame): the name serves the filter of the honest pool
            sim_baseline_frames: list[tuple[str, pd.DataFrame]] = []
            for block in sim_blocks:
                base_dir = block / "00_baseline"
                base_csvs = deposit.aggregates(base_dir)
                if not base_csvs:
                    log.warning("== %s  (no simulation 00_baseline)", block.name)
                    continue
                base_name = f"{block.name}__baseline"
                if base_name in manifest["sessions"]:
                    log.error("== %s  name clash with an already written "
                              "session: simulation baseline skipped", block.name)
                    continue
                st_base = {}
                df_base = load_clean(base_csvs, base_name,
                                     derived=not args.no_derived,
                                     stitches=args.with_stitches,
                                     stats=st_base, own_nodes=own_nodes)
                _record_dropped(st_base)
                if no_callbacks(df_base):
                    log.error("== %s  simulation baseline WITHOUT CALLBACKS: out of "
                              "the references", block.name)
                    # the same baseline may already be out of the P4 pool (section 2bis): never listed twice
                    if base_name not in no_cb:
                        no_cb.append(base_name)
                    continue
                info = write_session(df_base, sessions / base_name)
                _support(base_name, df_base)
                sc = copy_sidecar(sidecar_sources(base_csvs, base_dir, data_root),
                                  sessions / base_name)
                if sc:
                    st_base["sidecar"] = sc
                manifest["sessions"][base_name] = {**info, **st_base,
                                                   "origin": str(base_dir),
                                                   "machine_class": "simulation", "machine": sim_env["name"]}
                sim_baselines[block.name] = base_name
                sim_baseline_frames.append((block.name, df_base))
                log.info("== %s  (simulation baseline: %d windows)",
                         block.name, info["windows"])

            # -- the HONEST P3 pool: only baselines of blocks with the protocol --
            in_pool = sorted(n for n, _ in sim_baseline_frames
                             if block_has_protocol.get(n, False))
            excluded_from_pool = sorted(n for n, _ in sim_baseline_frames
                                        if not block_has_protocol.get(n, False))
            for label in excluded_from_pool:
                log.info("   %-28s baseline without the anti-oracle protocol: "
                         "out of the honest pool (keeps the P1 leg and the P4 pool)", label)
            has_sim_pool = False
            if not args.no_pooled and len(in_pool) >= MIN_SIM_POOL_BLOCKS:
                df_ps = pool_sessions([df for n, df in sim_baseline_frames
                                       if n in in_pool])
                if not df_ps.empty:
                    info = write_session(df_ps, sessions / sim_pool_name)
                    _support(sim_pool_name, df_ps)
                    manifest["sessions"][sim_pool_name] = {
                        **info, "machine_class": "simulation", "machine": sim_env["name"],
                        "origin": "union: 00_baseline of the simulation blocks with the anti-oracle protocol only "
                                  "(honest pool)",
                        "blocks_in_pool": in_pool,
                        "blocks_without_anti_oracle_protocol": excluded_from_pool}
                    log.info("== P3 simulation  honest pool: %d windows, %d nodes, "
                             "%d blocks (%d excluded without protocol)",
                             info["windows"], info["nodes"], len(in_pool),
                             len(excluded_from_pool))
                    has_sim_pool = True
            elif not args.no_pooled and sim_baseline_frames:
                log.warning("== P3 simulation  honest pool NOT emitted: %d blocks with the "
                            "anti-oracle protocol, minimum %d (below it the pool "
                            "degenerates into the single baseline)",
                            len(in_pool), MIN_SIM_POOL_BLOCKS)

            # -- the simulation runs: same cleaning and discard rules as the robots --
            for block in sim_blocks:
                for run_dir in deposit.run_folders(block):
                    if (run_dir.name.startswith("00_")
                            or run_dir.name in NOT_RUN_FOLDERS):
                        continue
                    key = f"{block.name}__{run_dir.name}"
                    if key in manifest["runs"] or key in manifest["discarded"]:
                        manifest["discarded"][f"{sim_env['name']}::{key}"] = \
                            "name clash with a run already written (robot or another simulation machine)"
                        log.error("   %-34s name CLASH with an already written "
                                  "run: skipped", key)
                        continue
                    csvs = deposit.aggregates(run_dir)
                    if not csvs:
                        if (sim_env["name"], names.block_number(block.name), run_dir.name) in empty_aggregates:
                            manifest["discarded"][key] = NO_CALLBACKS_REASON
                            no_cb.append(key)
                            log.error("   %-34s DISCARDED: no callbacks (aggregate empty, not deposited)",
                                      run_dir.name)
                        else:
                            manifest["discarded"][key] = "no aggregated_000.csv"
                        continue
                    st_run = {}
                    df = load_clean(csvs, key, derived=not args.no_derived,
                                    stitches=args.with_stitches, stats=st_run,
                                    own_nodes=own_nodes,
                                    target=run_target(run_dir))
                    _record_dropped(st_run)
                    if df.empty:
                        manifest["discarded"][key] = "empty csv after cleaning"
                        continue
                    if no_callbacks(df):
                        manifest["discarded"][key] = NO_CALLBACKS_REASON
                        no_cb.append(key)
                        log.error("   %-34s DISCARDED: no callbacks (%s)",
                                  run_dir.name, manifest["discarded"][key][:40])
                        continue

                    rng, info = anomaly_range_seconds(run_dir, df)
                    if rng is None:
                        manifest["discarded"][key] = info.get(
                            "reason", "no ground truth")
                        log.info("   %-34s DISCARDED (%s)", run_dir.name,
                                 manifest["discarded"][key])
                        continue
                    if info.get("anomaly_type") not in SIM_EVALUATION_CATALOG:
                        manifest["discarded"][key] = (
                            f"anomaly {info.get('anomaly_type')} outside the "
                            f"simulation evaluation catalogue")
                        log.info("   %-34s DISCARDED (%s)", run_dir.name,
                                 manifest["discarded"][key])
                        continue

                    test_name = f"{key}__test"
                    t_info = write_session(df, sessions / test_name)
                    sc = copy_sidecar(sidecar_sources(csvs, run_dir, data_root),
                                      sessions / test_name)
                    if sc:
                        st_run["sidecar"] = sc
                    manifest["sessions"][test_name] = {**t_info, **st_run,
                                                       "origin": str(run_dir),
                                                       "machine_class": "simulation", "machine": sim_env["name"]}

                    a = _first_anomaly(run_dir)
                    pre, _ = split_pre_injection(df, int(a["start_ns"]))
                    n_pre = pre["window_id"].nunique() if not pre.empty else 0

                    entry = {**info, "test_session": test_name, "protocols": [],
                             "machine_class": "simulation", "machine": sim_env["name"],
                             "anti_oracle_protocol": "protocol" in a}
                    if "protocol" in a:
                        entry["protocol"] = a["protocol"]

                    # P0 - like the robots: reference internal to the run, before the injection
                    if n_pre >= args.min_pre_windows:
                        pre_name = f"{key}__pre"
                        p_info = write_session(pre, sessions / pre_name)
                        _support(pre_name, pre)
                        manifest["sessions"][pre_name] = {**p_info,
                                                          "origin": str(run_dir),
                                                          "machine_class": "simulation", "machine": sim_env["name"]}
                        _write_meta(out / "P0" / key, pre_name, test_name, rng,
                                    under_support.get(pre_name),
                                    args.min_column_support)
                        entry["protocols"].append("P0")
                    else:
                        entry["p0_skipped"] = \
                            f"only {n_pre} clean windows before the injection"

                    # P1 - the 00_baseline of ANOTHER simulation block
                    others = [b for b in sim_baselines if b != block.name]
                    if others:
                        chosen = _nearest(block.name, others)
                        _write_meta(out / "P1" / key, sim_baselines[chosen],
                                    test_name, rng,
                                    under_support.get(sim_baselines[chosen]),
                                    args.min_column_support)
                        entry["p1_reference"] = sim_baselines[chosen]
                        entry["protocols"].append("P1")
                    else:
                        entry["p1_skipped"] = \
                            "no other simulation block with a baseline"

                    # P2 - the simulation D session closest in time
                    if d_sessions:
                        chosen_d = _nearest(block.name, d_sessions)
                        _write_meta(out / "P2" / key, d_name_of[chosen_d],
                                    test_name, rng,
                                    under_support.get(d_name_of[chosen_d]),
                                    args.min_column_support)
                        entry["p2_reference"] = d_name_of[chosen_d]
                        entry["protocols"].append("P2")
                    else:
                        entry["p2_skipped"] = "no simulation D session"

                    # P3 - the HONEST pool of the simulation baselines: the leg exists only if the honest pool exists
                    # and the block itself is part of it; otherwise the absence is declared in the manifest
                    if has_sim_pool and block_has_protocol.get(block.name, False):
                        _write_meta(out / "P3" / key, sim_pool_name, test_name, rng,
                                    under_support.get(sim_pool_name),
                                    args.min_column_support)
                        entry["protocols"].append("P3")
                    elif not block_has_protocol.get(block.name, False):
                        entry["p3_skipped"] = (
                            "block without the anti-oracle protocol: out of the honest pool, no P3 leg")
                    elif not args.no_pooled:
                        entry["p3_skipped"] = (
                            f"no honest pool: at least {MIN_SIM_POOL_BLOCKS} blocks with the anti-oracle protocol "
                            f"are needed")

                    entry["n_pre_windows"] = int(n_pre)
                    entry["range_seconds"] = rng
                    manifest["runs"][key] = entry
                    block_folder[key] = block
                    n_ok += 1
                    log.info("   %-34s %-22s %6s s  pre=%3d  %s",
                             run_dir.name, info["anomaly_type"], rng, n_pre,
                             "+".join(entry["protocols"]))

    # ---- 3. fold map: the unit is the boot ----
    # The unit is the BOOT, not the folder: see boot_instant() and group_boots() at module level.

    def _run_boot_instant(block_name: str, run_name: str):
        """Boot instant of the SINGLE run, not of the block.

        A block can be recorded over several boots and several blocks can share a boot, so the boot of the first run
        of a block is not the boot of the block: the fold would be "one block", and the same boot could end up in two
        folds, in training and in test at once. At equal size a reference that covers the judged interval gives
        0.0078 false alarms against 0.1583 at 8.67 minutes of distance.

        Returns (unix_instant_s, reason). The instant is None when it cannot be resolved, and then `reason` says why;
        the fallback is not silent. The block folder is the one the run was READ from (block_folder), so two machines
        with a block of the same name are not confused. The value is an instant and not a name: the name is assigned
        by group_boots() over all the runs, because a tolerance applies between two instants.
        """
        d = block_folder.get(f"{block_name}__{run_name}")
        if d is not None:
            prov = d / run_name / "provenance_pre.json"
            if prov.is_file():
                t = boot_instant(prov, log)
                if t is not None:
                    return t, ""
            # the run has no provenance of its own: if the whole BLOCK lies inside the tolerance the boot is unique and
            # the fallback is safe
            found_instants = []
            for q in sorted(d.glob("*/provenance_pre.json")):
                t = boot_instant(q, log)
                if t is not None:
                    found_instants.append(t)
            if found_instants and (max(found_instants) - min(found_instants)) <= BOOT_TOLERANCE_S:
                return min(found_instants), ""
            if len(found_instants) > 1:
                # a block over several boots and a run without its own provenance: guessing here is the defect
                return None, "AMBIGUOUS_BOOT"
        return None, "NO_PROVENANCE"

    instants: dict[str, float] = {}
    reasons: dict[str, str] = {}
    for key in manifest["runs"]:
        b, _, r = key.partition("__")
        t, reason = _run_boot_instant(b, r)
        if t is None:
            reasons[key] = reason
        else:
            instants[key] = t

    # The fold name is assigned on ALL the runs together: the five-second tolerance is a distance between instants,
    # not a rounding.
    boot_names = group_boots(instants, BOOT_TOLERANCE_S)
    cache: dict[str, str] = {}
    folds = {}
    unresolved: list[str] = []
    for key in manifest["runs"]:
        b, _, r = key.partition("__")
        label = boot_names.get(key)
        if label is None:
            label = f"{b}__{reasons[key]}"
            unresolved.append(key)
        cache[key] = label
        folds.setdefault(label, []).append(key)

    # The two checks of the boots: a block must not yield two keys, and a key must not cover two blocks. They are
    # printed and recorded without stopping the build.
    boot_errors = check_boots(
        boot_names, {k: k.partition("__")[0] for k in boot_names})

    # The fallback is not silent: it ends up in the fold name (visible in folds.json without opening anything else),
    # in the manifest, and in an error at the end. A fold called __NO_PROVENANCE or __AMBIGUOUS_BOOT is not a boot and
    # must not be used as one in any statistic.
    manifest["fold_of_run"] = cache
    manifest["unresolved_boots"] = unresolved
    manifest["boot_tolerance_s"] = BOOT_TOLERANCE_S
    manifest["boot_instants"] = {k: round(v, 3) for k, v in sorted(instants.items())}
    manifest["boot_errors"] = boot_errors
    import json
    (out / "folds.json").write_text(json.dumps(folds, indent=2))
    if unresolved:
        log.error("== %d runs without a resolvable boot: they are NOT valid "
                  "folds and must be excluded or repaired before any per-boot "
                  "statistic. List: %s",
                  len(unresolved), ", ".join(sorted(unresolved)[:20]))
    for e in boot_errors:
        log.error("== boot: %s", e)
    if boot_errors:
        log.error("== %d violations of the «one block, one boot» rule "
                  "with tolerance %.1f s: before using folds.json as a "
                  "grouping they must be explained one by one.",
                  len(boot_errors), BOOT_TOLERANCE_S)
    n_boot = sum(1 for k in folds if k.startswith("boot_"))
    log.info("== folds: %d resolved boots, %d unresolved groups, %d runs",
             n_boot, len(folds) - n_boot, len(cache))

    if expected_empty:
        log.error("== %d expected folders produced nothing: %s",
                  len(expected_empty), ", ".join(expected_empty))
    if no_cb:
        log.error("== %d sessions discarded for lack of callbacks: %s",
                  len(no_cb), ", ".join(no_cb))
    manifest["expected_empty"] = expected_empty
    manifest["without_callbacks"] = no_cb

    # What the rule of our nodes dropped, over the whole dataset: per node (our tools) and per misplaced dummy node.
    # With --keep-own-nodes it stays at zero and is written anyway.
    manifest["own_nodes_dropped"] = {
        "rows": own_rows_total,
        "per_node": dict(sorted(dropped_own.items())),
        "misplaced_dummy_nodes": dict(sorted(dropped_probes.items())),
    }
    # The rows dropped by DROP_NODES and DROP_NODE_PREFIXES, by name (unknown_<pid>, /_ros2cli_*, /orchestrator_v2),
    # so the manifest says everything that left the dataset.
    manifest["rule_dropped_rows"] = {
        "rows": drop_rows_total,
        "per_node": dict(sorted(dropped_by_rule.items())),
        "rules": sorted(DROP_NODES) + [p + "*" for p in DROP_NODE_PREFIXES],
    }
    if drop_rows_total:
        log.info("== DROP rules: %d rows dropped (%s)", drop_rows_total,
                 ", ".join(f"{k} {v}" for k, v in sorted(dropped_by_rule.items())[:12]))
    if own_rows_total:
        log.info("== our nodes: %d rows dropped (%s)%s", own_rows_total,
                 ", ".join(f"{k} {v}" for k, v in sorted(dropped_own.items())),
                 (" and misplaced dummy nodes: "
                  + ", ".join(f"{k} {v}" for k, v in sorted(dropped_probes.items()))
                  if dropped_probes else ""))

    manifest["totals"] = {
        "usable_runs": n_ok,
        "discarded_runs": len(manifest["discarded"]),
        "written_sessions": len(manifest["sessions"]),
        "folds": len(folds),
        "own_node_rows_dropped": own_rows_total,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))

    log.info("")
    log.info("== done")
    log.info("   usable runs      : %d", n_ok)
    log.info("   discarded runs   : %d", len(manifest["discarded"]))
    log.info("   folds (boots)    : %d  -> %s", len(folds), ", ".join(sorted(folds)))
    log.info("   dataset in       : %s", out)
    return 0


def _write_meta(run_out: Path, baseline: str, test: str, rng: str,
                unjudgeable: list[str] | None = None,
                threshold: int | None = None) -> None:
    import json
    run_out.mkdir(parents=True, exist_ok=True)
    meta = {
        "baseline_session": f"sessions/{baseline}",
        "input_session": f"sessions/{test}",
        "window_size_s": WINDOW_SECONDS,
        "anomaly": {"time_range_seconds": rng},
    }
    # Only with --with-minimum-support: the list of the reference series under the threshold, marked not judgeable
    # for this run. Without the flag the key does not exist.
    if unjudgeable is not None:
        meta["minimum_support"] = {
            "observation_threshold": threshold,
            "reference": baseline,
            "n_not_judgeable": len(unjudgeable),
            "not_judgeable_columns": unjudgeable,
        }
    (run_out / "meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    sys.exit(main())
