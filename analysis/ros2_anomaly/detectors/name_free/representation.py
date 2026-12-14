#!/usr/bin/env python3
"""Name-free representation: from (window, node) to an anonymous matrix.

WHY THIS FILE EXISTS.

The matrix of the by-name correlation models has the node NAMES as columns: ros2_anomaly/detectors/broken_correlation/data.py:196 builds the series key as node_name + "::" + metric, and the pivot that follows turns those names into the columns. A model trained this way learns "/move_group uses a lot of CPU", not "a node that publishes maps uses a lot of CPU". Between the TIAGo and the TIAGo Pro only 52% of the node names exist on both machines, while the MESSAGE TYPES are shared at 89-90% and 84-87% of the nodes have a type signature that is present on the other machine too. On a never-seen machine half of the names will not exist, and a model bound to the names will have nothing to say.

Here the node name serves ONE thing only: grouping the rows of the same node inside the same run. It does not choose a model, it does not choose a stored reference, it never enters a column of the matrix. The proof is not a promise in a comment: name_invariance_test() renames every node with a random token, in the CSV and in the graph together, and checks that the matrix comes out identical bit for bit.

THE THREE CHANNELS, AND THE REASON FOR EACH.

  Channel 1 SEES the level. Raw columns plus the robust z computed on the protocol's reference. In the literature it is measured that removing the level hurts the detection of level anomalies, and our Step class is exactly a permanent shift of the mean: if the channel that sees the level is not there, Step becomes invisible by construction.

  Channel 2 is BLIND to the level. Comparison with the PEERS of the same instant. Peers are not defined by name but by ROLE, read from graph.json: which message TYPES the node touches, as publisher or as subscriber. A node that is unwell compared with its peers is unwell on a never-seen machine too, because the comparison is internal to the window and uses no memory.

  Channel 3, the RELATIONS inside the row. Ratios and residuals between pairs of columns of the same row. The Broken Correlation class is a relation between channels, not a level: it survives any per-series normalisation, and so a channel that normalises per series cannot see it on its own.

NO INFORMATION FROM THE FUTURE. Every reference statistic is computed on the windows of the protocol's reference session only (P0 the pre-injection of the same run, P1 the block baseline, P3 the pool of a world, P4 the robot plus simulation pool). The test windows never enter a median, a MAD or a line.

Command-line usage:

    python -m ros2_anomaly.detectors.name_free.representation \
        --dataset <campaign datasets>/C2_robot \
        --protocol P0 \
        --run 2026-09-23_blocco140__02_congelamento_nodo_vero \
        --role cascata --out /tmp/rappr

Python usage:

    from ros2_anomaly.detectors.name_free.representation import load_run, RepresentationBuilder
    run = load_run(dataset, "P0", run_name)
    builder = RepresentationBuilder(role_definition="cascade")
    rap = builder.adapt_and_transform(run)
    rap.X, rap.columns, rap.channels, rap.index, rap.machine_matrix

The executor of the name-free lane and the invariance check use this module through a fixed interface, and those names do not change: load_run, load_session, _load_graph, remove_edges, RepresentationBuilder (its keyword arguments and adapt_and_transform), the fields of Run, the fields of the representation (X, columns, channels, index, machine_matrix, abstention_c2, diagnostics), Columns.pair_base, VERSION and FORBIDDEN_COLUMNS.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import string
import sys
import time
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger("representation")

#: Version of the representation. It is for whoever writes the results: two tables made with two different versions are not comparable, and the version must end up in the results file, not in a chat.
#: Version 1.1, because census_columns removes the six columns forbidden by the contract (see FORBIDDEN_COLUMNS). The matrices of 1.0 contained them, so a number of 1.0 and one of 1.1 do not belong in the same table.
VERSION = "name-free 1.1 (io_write_kbs and d30_* out, contract V10 and V09)"

# ──────────────────────────────────────────────────────────────────────────
# DECLARED CONSTANTS. Each with its reason.
# ──────────────────────────────────────────────────────────────────────────

#: Minimum number of peers for channel 2 to say something. Default 10.
#: REASON: below ten peers a relative score is noise in disguise. With m peers the rank of any point is uniformly distributed over m+1 values, so with m=4 the maximum occurs 1/5 of the times even if all nodes are healthy: a fifth of false alarms from nothing. It is the same limit that Breunig et al. call MinPtsLB in LOF, and the reason is the same: below that threshold the local density cannot be estimated and the relative score becomes a lottery. Measured on this campaign: with the exact type signature only 41.1% of the nodes reach ten peers, with the coarse class 100%, and the cascade keeps them all without throwing away the fine granularity where it exists.
MIN_PEERS = 10

#: Minimum number of reference observations for a per-node statistic to be considered estimable. Default 45.
#: REASON: it is the same threshold the dataset is built with (field supporto_minimo.soglia_osservazioni inside every meta.json, value 45). Keeping a different one here would mean judging cells that the dataset has already declared not judgeable. When meta.json declares it, it is read from there and this one stays only as the fallback value.
MIN_REFERENCE_OBSERVATIONS = 45

#: Factor that makes the MAD comparable with a Gaussian standard deviation. Mathematical constant, 1/Phi^-1(0.75).
MAD_SCALE = 1.4826

#: Limit at which every standardised score is clipped. Default 50.
#: REASON: it only serves to keep infinities and NaN out of the matrix when a reference scale is zero. The widest operating point of the whole project is k_alert = 10 of the Step class, so a clip at 50 touches no value inside the working band: it separates "enormously out" from "infinite", not "in" from "out".
SCORE_CLIP = 50.0

#: Quantity added to numerator and denominator of the log ratio.
#: REASON: all 24 base columns are non-negative (measured on run 2026-09-23_blocco140__02: minima between 0 and 82.31), and many are zero for whole stretches (cb_count at rest, io_write_kbs). Without the epsilon the log ratio diverges on every zero. The value is small with respect to the resolution of the columns, which are integer counts or microseconds with two decimals.
RATIO_EPS = 1e-6

#: Maximum number of reference rows used to fit the lines of channel 3.
#: REASON: the P3 reference is the pool of a whole world, about half a million rows (the pool_robot of C2 weighs 157 MB). The residuals of 276 pairs on half a million rows are 1.1 GB of 64-bit floats, to estimate two parameters of a line and a MAD. Twenty thousand rows are enough with three orders of magnitude of margin.
MAX_POOL_REFERENCE_ROWS = 20_000

#: Seed of the sampling above. REASON: it is the date, and it only serves to make the matrix identical between two executions.
SAMPLE_SEED = 20261017

#: Minimum length of a node name for check_no_names to look for it inside column names. REASON: a short name like "io" appears by chance inside normal words and would trigger the check on healthy columns.
MIN_NAME_LENGTH_CHECK = 4

#: Width of the buckets used for the coarse class of the number of types. REASON: the boundaries double because the difference that matters is of order of magnitude, not of one unit. A node with 4 types and one with 5 do the same job, one with 4 and one with 30 do not. Measured on run 2026-09-23_blocco140__02: 4 non-empty classes over 158 nodes, the largest with 84, and 100% of the nodes reach ten peers.
TYPE_COUNT_BUCKETS = (0, 1, 2, 4, 8, 16, 32)

#: The columns of the aggregated CSV that are NOT measured quantities.
#: REASON: window_start and window_end are the window bounds (ISO strings), window_id is the window counter, node_name is the name and in this file only a grouping key, pid is the process identifier and changes at every boot, attribution_source and psutil_owner say HOW the row was attributed (they are diagnostics of the collector, not state of the node), generation is the node's rebirth counter. None of the eight is a quantity of the observed system and none enters the matrix.
NON_QUANTITY_COLUMNS = (
    "window_start", "window_end", "window_id", "node_name", "pid",
    "attribution_source", "generation", "psutil_owner",
)

#: The MACHINE columns: identical on every node of the same window.
#: REASON: they are ten in the historical schema of the collector and five survive build_dataset, which deletes the others (DROPPED_UPSTREAM_COLUMNS in ros2_anomaly/detectors/broken_correlation/data.py). Replicated per node they inflate any per-node count: a host spike alone exceeds a K=2 threshold on ALL the nodes at once. This is why here they do NOT enter the per-(window, node) matrix: they go into a separate matrix, one row per window, that a model can use once per window.
MACHINE_COLUMNS = (
    "global_cpu_pct", "global_ram_pct", "global_ram_avail_mb",
    "load_avg_1m", "load_avg_5m",
    # the five that the schema foresees but build_dataset deletes: they stay declared because a dataset rebuilt tomorrow might keep them.
    "cpu_freq_ghz", "gpu_util_pct", "gpu_mem_used_mb", "gpu_mem_total_mb",
    "gpu_temp_c",
)

#: Columns that are ALREADY a ratio between two other columns of the same row.
#: REASON: r_pub_cb is pub_count/cb_count, r_cpu_cb is cb_cpu_time_us/cb_count, r_p95_mean is cb_p95_us/cb_mean_us, and so on. Generating the pairs on these too would redo relations the row already contains, and would create exact duplicates in channel 3. They stay in channel 1, where they are quantities in every respect.
ALREADY_RATIO_COLUMNS = (
    "r_pub_cb", "r_cpu_cb", "r_p95_mean", "r_std_mean", "r_max_p95",
    "r_ictx_vctx",
)

#: Columns that are ALREADY a difference in time (30 windows).
#: REASON: d30_* is the 30-window delta of the column of the same name. They are the only per-node columns that can be negative (measured: d30_invol_ctx_per_s goes down to -4474.07), so the log ratio is not defined on them. They stay in channel 1 and out of channel 3.
#: screening: they no longer stay even in channel 1, FORBIDDEN_COLUMNS below removes them. The list stays because it is the name of the group and because the channel 3 filter still uses it, to no effect.
TIME_DELTA_COLUMNS = (
    "d30_rss_mb_mean", "d30_cpu_pct_mean", "d30_num_threads_mean",
    "d30_vol_ctx_per_s", "d30_invol_ctx_per_s",
)

#: screening. The two exclusions of the contract, not a choice of this file, written with the same reason as the M7 mechanism module, which removes them too.
#:  - d30_* : contract V09. The probe was born 30 windows before the onset and died with the fault, so those columns existed if and only if the window was inside the fault. Alone they give VUS-PR 1.0. Measured on the 18 validation runs: in these data they do not act as an oracle (filled in 39-51% of the rows, almost equally inside and outside the fault), but the contract forbids them anyway and the violation remains.
#:  - io_write_kbs : contract V10. It lights up only in the injector's probes, and the ONE-row rule `io_write != 0` is worth VUS-PR 0.8788 alone. Measured on the 9 validation runs of C1: non-zero in 6 runs out of 9, each time on a single node, the probe or the injected node, and 100% of its non-zero windows are inside the fault. It is an oracle, not a signal.
#: In version 1.0 all six entered channel 1 and channel 2, and io_write_kbs also the pairs of channel 3.
FORBIDDEN_COLUMNS = TIME_DELTA_COLUMNS + ("io_write_kbs",)
FORBIDDEN_COLUMN_REASON = {
    **{c: ("forbidden by the contract V09: the probe was born 30 windows before "
           "the onset and died with the fault, the column existed only inside the "
           "fault and alone gave VUS-PR 1.0")
       for c in TIME_DELTA_COLUMNS},
    "io_write_kbs": ("forbidden by the contract V10: it lights up only in the probes "
                     "of the injector, the rule io_write != 0 is worth VUS-PR 0.8788 "
                     "alone; a measured oracle (6 validation runs "
                     "out of 9, a single node, 100% inside "
                     "the fault)"),
}

#: The available role definitions, from the finest to the coarsest. The cascade tries them in this order.
CASCADE_ORDER = ("type_signature", "packages_signature", "class_pub_sub",
                 "coarse_class")
ROLE_DEFINITIONS = CASCADE_ORDER + ("cascade",)


# ──────────────────────────────────────────────────────────────────────────
# THE COLUMNS: which go in, which go out, for what reason.
# ──────────────────────────────────────────────────────────────────────────

@dataclass
class Columns:
    """The census of the CSV columns, with the reason for each exclusion. pair_base is read by the invariance check and keeps its name."""

    all_columns: list[str]
    per_node: list[str]          # node quantities, channel 1 and channel 2
    machine: list[str]           # host quantities, separate matrix
    pair_base_columns: list[str]       # subset of per_node used by channel 3
    excluded: dict[str, str]     # column -> reason

    def summary(self) -> dict:
        # Besides the counts also the LISTS. Whoever writes the cell outcome must be able to say which quantities went in, not only how many: a downstream check that looks for io_write_kbs among the columns used cannot do it on a number. Keys added, none removed, so whoever read the previous summary reads the same.
        return {
            "n_columns_csv": len(self.all_columns),
            "n_per_node": len(self.per_node),
            "n_machine": len(self.machine),
            "n_pair_base_columns": len(self.pair_base_columns),
            "n_excluded": len(self.excluded),
            "excluded": self.excluded,
            "per_node": list(self.per_node),
            "machine": list(self.machine),
            "pair_base_columns": list(self.pair_base_columns),
            "forbidden_from_contract": [c for c in self.all_columns if c in FORBIDDEN_COLUMNS],
        }


def census_columns(df: pd.DataFrame) -> Columns:
    """Splits the columns of the aggregated CSV into per-node quantities, machine quantities and exclusions, writing the reason for each exclusion.

    It starts from ALL the columns present in the header. A column goes out only for one of four declared reasons: it is not a quantity, it is forbidden by the CONTRATTO (FORBIDDEN_COLUMNS), it is a quantity of the machine and not of the node, or it is not numeric.

    THE COUNT, measured on the header of the CSVs of this campaign (session 2026-09-23_blocco140__02 of C2_robot):

        48  columns in the header
      -  5  keys and identifiers: window_start, window_end, window_id, node_name, pid
      = 43  the "43 columns" the project talks about
      -  3  collector diagnostics, not quantities: attribution_source, generation, psutil_owner
      -  5  MACHINE quantities present: global_cpu_pct, global_ram_pct, global_ram_avail_mb, load_avg_1m, load_avg_5m. In the historical schema they are ten, the other five (cpu_freq_ghz and the four gpu_*) are deleted upstream by build_dataset
      = 35  per-node quantities, which are channel 1 and channel 2
      - 11  already derived: six ratios r_* and five deltas d30_*
      = 24  base columns of channel 3, that is 276 unordered pairs

    screening, the count. The six FORBIDDEN_COLUMNS (the five d30_* and io_write_kbs) go out before everything else, with the contract reason among the exclusions:
      = 35  per-node quantities of 1.0
      -  6  forbidden by the contract V09 and V10
      = 29  per-node quantities, channel 1 and channel 2
      -  6  ratios r_* already made (the d30_* do not get this far)
      = 23  base columns of channel 3, that is 253 unordered pairs
    """
    all_columns = list(df.columns)
    excluded: dict[str, str] = {}
    per_node: list[str] = []
    machine: list[str] = []

    for c in all_columns:
        if c in NON_QUANTITY_COLUMNS:
            excluded[c] = "not a quantity: key, identifier or diagnostic of the collector"
            continue
        # Before any other use. A forbidden column that reached per_node would enter channel 1, channel 2 and (io_write_kbs) the pairs of channel 3.
        if c in FORBIDDEN_COLUMNS:
            excluded[c] = FORBIDDEN_COLUMN_REASON[c]
            continue
        if c in MACHINE_COLUMNS:
            machine.append(c)
            continue
        if not pd.api.types.is_numeric_dtype(df[c]):
            excluded[c] = "non-numeric column not foreseen by the schema"
            continue
        per_node.append(c)

    import os as _os  # noqa: PLC0415
    if _os.environ.get("NAME_FREE_SET"):
        # The name-free lane restricted to a column set plus the six ratios (column_sets.name_free_columns); without the
        # variable the census is the one above.
        from ros2_anomaly.detectors.broken_correlation.column_sets import name_free_columns  # noqa: PLC0415
        kept = name_free_columns(per_node)
        for c in per_node:
            if c not in kept:
                excluded[c] = f"outside the column set {_os.environ['NAME_FREE_SET']}"
        per_node = kept
    base = [c for c in per_node
            if c not in ALREADY_RATIO_COLUMNS and c not in TIME_DELTA_COLUMNS]
    return Columns(all_columns=all_columns, per_node=per_node, machine=machine,
                   pair_base_columns=base, excluded=excluded)


# ──────────────────────────────────────────────────────────────────────────
# LOADING A RUN. The logic of the meta and of the injection windows is copied from ros2_anomaly/pipeline/run_slow_drift.py:169-260, not reinvented.
# ──────────────────────────────────────────────────────────────────────────

@dataclass
class Run:
    """A run of a protocol, ready to be transformed. Its fields are read and replaced by name by the executor of the name-free lane, so they keep their names."""

    dataset: Path
    protocol: str
    name: str
    df_ref: pd.DataFrame          # (window, node) rows of the reference
    df_test: pd.DataFrame         # (window, node) rows of the test
    graph: dict                   # graph.json of the test session
    window_size_s: float
    anomalous_windows: np.ndarray  # boolean per test window, in order
    id_windows: np.ndarray       # window_id of the test, sorted
    culprit: str | None         # target.node_name of the anomaly_log, it is A LABEL
    anomaly_type: str | None
    observation_threshold: int
    ref_session: str
    test_session: str
    # The first window of the test BEFORE the meter's edges, that is the origin of the labels. None if the edges were not removed; with the default, whoever built a Run with the previous fields still builds it.
    w0_test: int | None = None


def list_runs(dataset: str | Path, protocol: str = "P0") -> list[str]:
    """The names of the runs of a protocol, in order. For whoever loops."""
    d = Path(dataset) / protocol
    return sorted(x.name for x in d.iterdir()
                  if x.is_dir() and (x / "meta.json").is_file())


def load_session(folder: Path) -> pd.DataFrame:
    """Reads the aggregated_*.csv of a session in WIDE format.

    The wide format (one row per window and node, one column per quantity) is what is needed here: the long format of the Broken Correlation data loader already smears the node name into the series key, that is it does exactly what this file must avoid.
    """
    folder = Path(folder)
    files = sorted(folder.glob("aggregated_*.csv"))
    if not files:
        raise FileNotFoundError(f"no aggregated_*.csv in {folder}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    for c in ("window_id", "node_name"):
        if c not in df.columns:
            raise ValueError(f"{folder}: the column '{c}' is missing")
    df["window_id"] = df["window_id"].astype(int)
    df["node_name"] = df["node_name"].astype(str)
    return df

def _load_graph(dataset: Path, test_session: str, manifest: dict) -> dict:
    """The graph.json of the test session.

    It sits next to the session inside the dataset for all test sessions. If it is missing, the raw folder declared in the manifest is used instead, which is the original run on disk.
    """
    local = dataset / test_session / "graph.json"
    if local.is_file():
        return json.loads(local.read_text())
    entry = (manifest.get("sessions") or {}).get(Path(test_session).name) or {}
    origin = entry.get("origin")
    if origin:
        alt_path = Path(origin) / "graph.json"
        if alt_path.is_file():
            return json.loads(alt_path.read_text())
    raise FileNotFoundError(
        f"graph.json found neither in {local} nor in the raw folder: "
        "without a graph channel 2 has no role to start from")


def _culprit_of_run(dataset: Path, run_name: str, test_session: str,
                    manifest: dict) -> tuple[str | None, str | None]:
    """The target node and the anomaly type.

    The culprit is in the target field of the anomaly_log.json of the raw run. It serves as a LABEL for evaluation, never as an input of the model.

    Two forms of target, verified on the campaign data. In the stack_node arm there is target.node_name with the leading slash, for example "/move_group". In the probe arm there is only target.process_name without a slash, for example "corr_probe", while in the CSV that node is called "/corr_probe". If only node_name is read, all the correlation-breaking runs stay without a culprit, that is precisely the family channel 3 is needed for.
    """
    session_entry = (manifest.get("sessions") or {}).get(Path(test_session).name) or {}
    origin = session_entry.get("origin")
    if origin:
        anomaly_log = Path(origin) / "anomaly_log.json"
        if anomaly_log.is_file():
            try:
                data = json.loads(anomaly_log.read_text())
                an = (data.get("anomalies") or [None])[0]
                if an:
                    t = an.get("target") or {}
                    return (t.get("node_name") or t.get("process_name"),
                            an.get("anomaly_type"))
            except (ValueError, KeyError):
                log.warning("anomaly_log.json unreadable in %s", origin)
    entry = (manifest.get("runs") or {}).get(run_name) or {}
    return entry.get("target_name"), entry.get("anomaly_type")


def _resolve_node_name(name: str | None, nodes: set[str]) -> str | None:
    """Brings the target name into the form the CSV uses.

    The CSV always writes the leading slash (measured: 0 names out of 158 without a slash in the run of block 156), the anomaly_log of the probe arm does not. If after the normalisation the name does not exist among the observed nodes, None is returned with a warning: better no label than a label that matches no row.
    """
    if not name:
        return None
    for candidate in (name, "/" + name.lstrip("/")):
        if candidate in nodes:
            return candidate
    log.warning("target '%s' matches no observed node", name)
    return None


def remove_edges(df: pd.DataFrame, session: str | Path) -> pd.DataFrame:
    """The edges of the new meter.

    The rows of the first window of the session and those of the last are dropped, except for the `__pre`, whose last window is a cut and not an edge. The `window_id` values stay those read: no second renumbering, so the labels do not slip. An empty session comes back as it is.
    """
    if df.empty:
        return df
    w = df["window_id"].to_numpy(dtype=np.int64)
    drop = w == w.min()
    if not Path(str(session)).name.endswith("__pre"):
        drop |= w == w.max()
    return df[~drop]


def load_run(dataset: str | Path, protocol: str, run_name: str, *,
               read_test: bool = True, edges: bool = False) -> Run:
    """Loads reference, test, graph and labels of a run.

    screening, `read_test=False`. The threshold calibration on P0 makes the model of a training run learn from its __pre and score the block baseline: of the __test only the graph is needed, which gives the peer roles to that run's model, not its rows. With read_test=False the test CSV is not read, df_test stays empty with the reference columns, the windows and the culprit stay empty. The default leaves everything as it was.

    The keyword arguments read_test and bordi are passed by name by the executor of the name-free lane, so they keep their names.
    """
    dataset = Path(dataset)
    folder = dataset / protocol / run_name
    meta = json.loads((folder / "meta.json").read_text())
    manifest = json.loads((dataset / "manifest.json").read_text())

    # run_l3.py accepts both names of the field because the meta.json files already on disk use input_session. Same tolerance here, same reason.
    sess_test = meta.get("test_session") or meta["input_session"]
    sess_ref = meta["baseline_session"]
    window_s = float(meta.get("window_size_s", 10.0))
    threshold = int((meta.get("minimum_support") or {}).get(
        "observation_threshold", MIN_REFERENCE_OBSERVATIONS))

    t0 = time.time()
    df_ref = load_session(dataset / sess_ref)
    if edges:
        # The new meter: the reference loses its edges before any statistic (head, tail, scale, model)
        w0_ref = int(df_ref["window_id"].min()) if len(df_ref) else 0
        df_ref = remove_edges(df_ref, sess_ref)
        ref_name = Path(str(sess_ref)).name
        if ref_name.endswith("__pre") and len(df_ref):
            # Point 1b of the meter contract: THE HOLD-OUT. Of the __pre the first 60% is kept, window_id - w0 < ceil(0.6 * n_pre_windows) from the manifest; the rest is clean out-of-sample material in the __test, on which the event-metrics module calibrates and counts false alarms.
            entry = (manifest.get("runs") or {}).get(ref_name[: -len("__pre")]) or {}
            n_pre = entry.get("n_pre_windows")
            if n_pre is None:
                n_pre = int(df_ref["window_id"].max()) - w0_ref + 1
            holdout = int(np.ceil(0.6 * int(n_pre)))
            df_ref = df_ref[df_ref["window_id"].to_numpy(dtype=np.int64) - w0_ref
                            < holdout]
    if not read_test:
        graph = _load_graph(dataset, sess_test, manifest)
        _, kind = _culprit_of_run(dataset, run_name, sess_test, manifest)
        log.info("loaded %d reference rows in %.1f s, test not read "
                 "(only its graph)", len(df_ref), time.time() - t0)
        return Run(dataset=dataset, protocol=protocol, name=run_name,
                   df_ref=df_ref, df_test=df_ref.iloc[0:0].copy(), graph=graph,
                   window_size_s=window_s,
                   anomalous_windows=np.zeros(0, dtype=bool),
                   id_windows=np.zeros(0, dtype=np.int64), culprit=None,
                   anomaly_type=kind, observation_threshold=threshold,
                   ref_session=sess_ref, test_session=sess_test)
    df_test = load_session(dataset / sess_test)
    log.info("loaded %d reference rows and %d test rows in %.1f s",
             len(df_ref), len(df_test), time.time() - t0)

    graph = _load_graph(dataset, sess_test, manifest)
    culprit, kind = _culprit_of_run(dataset, run_name, sess_test, manifest)
    culprit = _resolve_node_name(culprit, set(df_test["node_name"]))

    # The injection windows. anomaly.time_range_seconds is a STRING "start-end", not a pair of numbers: indexing it as a list gave the DIGITS. The origin is the FIRST window of the test session, not the t0 of the recording, and it must not be subtracted a second time: both things are documented in run_l3.py and verified there on the creep of block 9.
    window_ids = np.sort(df_test["window_id"].unique())
    anomalous = np.zeros(len(window_ids), dtype=bool)
    rng = (meta.get("anomaly") or {}).get("time_range_seconds")
    if isinstance(rng, str):
        start, _, end = rng.partition("-")
        rng = (float(start), float(end)) if end else None
    if rng and len(rng) == 2:
        w0 = int(window_ids[0])
        i0 = int(np.floor(float(rng[0]) / window_s))
        i1 = int(np.ceil(float(rng[1]) / window_s))
        anomalous = np.array([i0 <= (int(w) - w0) < i1 for w in window_ids])

    # The new meter: the edges of the test are removed AFTER the labels, which stay computed from the first window of the whole session; that window is kept in w0_test for whoever writes the coordinates.
    w0_test = None
    if edges and len(window_ids):
        w0_test = int(window_ids[0])
        df_test = remove_edges(df_test, sess_test)
        keep = np.isin(window_ids, df_test["window_id"].unique())
        window_ids, anomalous = window_ids[keep], anomalous[keep]

    return Run(dataset=dataset, protocol=protocol, name=run_name,
               df_ref=df_ref, df_test=df_test, graph=graph,
               window_size_s=window_s, anomalous_windows=anomalous,
               id_windows=window_ids, culprit=culprit, anomaly_type=kind,
               observation_threshold=threshold, ref_session=sess_ref,
               test_session=sess_test, w0_test=w0_test)


# ──────────────────────────────────────────────────────────────────────────
# THE ROLE. It is read from the graph, never from the name.
# ──────────────────────────────────────────────────────────────────────────

def types_per_node(graph: dict) -> tuple[dict[str, set], dict[str, set]]:
    """For each node of the graph, the message types published and subscribed.

    graph.json has one entry per topic with `publisher` and `subscriber`, and inside each the node and the TYPE. The topic name is not used: topics have names that change between machines (namespaces, robot prefixes), while the type is a shared ROS package name.
    """
    pub: dict[str, set] = defaultdict(set)
    sub: dict[str, set] = defaultdict(set)
    for t in graph.get("topics") or []:
        for entry in t.get("publisher") or []:
            n = entry.get("node")
            if n:
                pub[n].add(str(entry.get("type")))
        for entry in t.get("subscriber") or []:
            n = entry.get("node")
            if n:
                sub[n].add(str(entry.get("type")))
    return pub, sub


def _bucket(k: int) -> int:
    for limit in TYPE_COUNT_BUCKETS:
        if k <= limit:
            return limit
    return TYPE_COUNT_BUCKETS[-1] * 2


def role_keys(graph: dict, nodes: list[str], definition: str
              ) -> dict[str, object]:
    """The role key of each node, for one definition.

    Four definitions, from the finest to the coarsest:

      type_signature        the exact set of types touched. It is the most precise and least populated role: measured on this campaign, 62 nodes out of 158 stay alone and only 41.1% reach ten peers.
      packages_signature   the same types reduced to the ROS package that declares them (sensor_msgs, nav_msgs). A package survives a change of machine better than a type.
      class_pub_sub    the bucket of the number of published types and of subscribed ones, as a pair. It separates producers from consumers without looking at WHAT.
      coarse_class the bucket of the number of types touched only. It is the coarsest and most populated: measured on this campaign it brings 100% of the nodes to ten peers.

    A node absent from the graph has no role: the key is None and channel 2 will abstain on it. No fallback role is invented, because a wrong role produces a wrong comparison and a wrong comparison produces an alarm from nothing.
    """
    pub, sub = types_per_node(graph)
    keys_out: dict[str, object] = {}
    for n in nodes:
        p, s = pub.get(n), sub.get(n)
        if p is None and s is None:
            keys_out[n] = None
            continue
        p = p or set()
        s = s or set()
        if definition == "type_signature":
            keys_out[n] = frozenset(p | s)
        elif definition == "packages_signature":
            keys_out[n] = frozenset(str(t).split("/")[0] for t in (p | s))
        elif definition == "class_pub_sub":
            keys_out[n] = (_bucket(len(p)), _bucket(len(s)))
        elif definition == "coarse_class":
            keys_out[n] = _bucket(len(p | s))
        else:
            raise ValueError(f"unknown role definition: {definition}")
    return keys_out


@dataclass
class Roles:
    """The assignment of roles and the members of each group."""

    group: dict[str, tuple]            # node -> (level, key)
    members: dict[tuple, list[str]]    # group -> nodes that belong to it
    without_role: list[str]            # nodes absent from the graph
    levels_used: dict[str, int]        # level name -> how many nodes


def assign_roles(graph: dict, nodes: list[str], definition: str,
                 min_peers: int = MIN_PEERS, margin: int = 0) -> Roles:
    """Assigns to each node its peer group.

    With a single definition the group is simply the set of nodes that share the key. With "cascade" the finest definition is tried first and one goes down only when the peers are not enough: so the 41% of nodes that have a populated type signature are compared with those that really do the same job, and the rest is not left uncovered. Measured on run 2026-09-23_blocco140__02 of the 238: 65 nodes at the level of the exact signature, 1 at the package signature, 50 at the pub/sub class, 42 at the coarse class, zero uncovered.

    THE MARGIN, and why it exists. The cascade chooses the level looking at the ROSTER of the group in the graph, not at who is present window by window. A group with exactly min_peers + 1 members is on the edge: it is enough that one member does not appear in a window for channel 2 to abstain in that window. Measured on run 2026-09-23_blocco140__02: ten nodes end up in a class_pub_sub group of 11 members and abstain in 164 windows out of 169, because /play_motion2_mgr almost never appears. They are 1640 of the 1655 abstained rows of that run. With margin = 2 those ten nodes go down to the next level and channel 2 speaks; with margin = 0 they stay at the finest level and abstain. Neither is wrong, so the choice is a parameter and not a hidden decision. Default 0, that is the finest granularity is kept and paid for in abstentions.
    """
    levels = CASCADE_ORDER if definition == "cascade" else (definition,)
    keys_per_level = {level: role_keys(graph, nodes, level) for level in levels}
    counts = {level: Counter(v for v in ch.values() if v is not None)
              for level, ch in keys_per_level.items()}

    group: dict[str, tuple] = {}
    without: list[str] = []
    used: Counter = Counter()
    for n in nodes:
        chosen = None
        for level in levels:
            k = keys_per_level[level].get(n)
            if k is None:
                continue
            if counts[level][k] - 1 >= min_peers + margin:
                chosen = (level, k)
                break
        if chosen is None:
            # No level reaches the minimum. The coarsest available level is kept as the group anyway: channel 2 will abstain for the number of peers, and the abstention will be explicit instead of hidden behind an invented group.
            for level in reversed(levels):
                k = keys_per_level[level].get(n)
                if k is not None:
                    chosen = (level, k)
                    break
        if chosen is None:
            without.append(n)
            continue
        group[n] = chosen
        used[chosen[0]] += 1

    members: dict[tuple, list[str]] = {}
    for g in set(group.values()):
        level, k = g
        members[g] = [n for n in nodes if keys_per_level[level].get(n) == k]
    return Roles(group=group, members=members, without_role=without,
                 levels_used=dict(used))


# ──────────────────────────────────────────────────────────────────────────
# ROBUST STATISTICS. Median and MAD, with two declared fallbacks on the scale.
# ──────────────────────────────────────────────────────────────────────────

def _median_and_scale(A: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Median, robust scale and count per column, ignoring NaNs.

    The scale is 1.4826 times the MAD. Two fallbacks, in this order, when the MAD is zero because more than half of the observations are identical: the interquartile range divided by 1.349, then the standard deviation. If that is zero too the column is really constant in the reference, and _score() handles the score without dividing by zero.
    """
    # An all-NaN column is a legitimate case, not an error: it means that quantity was never observed for that node. numpy warns at every empty slice and the warning adds nothing here, because the count n already says which columns are empty and whoever reads uses it.
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        n = np.isfinite(A).sum(axis=0)
        empty = n == 0
        med = np.full(A.shape[1], np.nan)
        scale = np.zeros(A.shape[1])
        if A.shape[0] == 0 or bool(empty.all()):
            return med, scale, n
        med_tmp = np.nanmedian(np.where(np.isfinite(A), A, np.nan), axis=0)
        mad = np.nanmedian(np.abs(A - med_tmp), axis=0)
        sc = MAD_SCALE * np.nan_to_num(mad, nan=0.0)
        q1 = np.nanpercentile(np.where(np.isfinite(A), A, np.nan), 25, axis=0)
        q3 = np.nanpercentile(np.where(np.isfinite(A), A, np.nan), 75, axis=0)
        iqr = np.nan_to_num((q3 - q1) / 1.349, nan=0.0)
        sc = np.where(sc > 0, sc, iqr)
        sd = np.nan_to_num(np.nanstd(A, axis=0), nan=0.0)
        sc = np.where(sc > 0, sc, sd)
        med = np.where(empty, np.nan, med_tmp)
        scale = np.where(empty, 0.0, sc)
    return med, scale, n


def _score(X: np.ndarray, med: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """(x - median) / scale, clipped, with the zero scale handled by hand.

    A zero scale means a constant reference: a value different from the median is infinitely surprising and infinity does not fit in a matrix. The clip is put with the right sign, which is a finite number far from any operating point (the widest k of the project is 10).
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        d = X - med
        z = np.where(scale > 0, d / np.where(scale > 0, scale, 1.0),
                     np.sign(d) * SCORE_CLIP)
        z = np.clip(z, -SCORE_CLIP, SCORE_CLIP)
        z = np.where(np.isfinite(X) & np.isfinite(med), z, np.nan)
    return z


def _leave_one_out_median(sub: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Median of the peers EXCLUDING the element itself, for each element, and MAD of the group.

    The centre is computed leaving the node out because it is what the score subtracts: if the sick node enters its own median, it subtracts part of the fault by itself. The scale instead is computed on the whole group: the MAD is a median too, one point out of eleven moves it at most by one order statistic, and the code stays readable.

    sub has shape (m, k) and may contain NaN. Returns (LOO median (m,k), group MAD (k,)).
    """
    m, k = sub.shape
    fin = np.isfinite(sub)
    cnt = fin.sum(axis=0)                      # finite peers per column
    order = np.argsort(sub, axis=0, kind="stable")   # NaNs end up at the bottom
    sorted_vals = np.take_along_axis(sub, order, axis=0)
    pos = np.empty((m, k), dtype=np.int64)
    row_idx = np.repeat(np.arange(m, dtype=np.int64)[:, None], k, axis=1)
    np.put_along_axis(pos, order, row_idx, axis=0)

    length = np.maximum(cnt - 1, 0)            # length after the removal
    j1 = np.maximum((length - 1) // 2, 0)[None, :].repeat(m, axis=0)
    j2 = (length // 2)[None, :].repeat(m, axis=0)
    # skipping one's own position, the index j shifts by one
    o1 = np.where(j1 >= pos, j1 + 1, j1)
    o2 = np.where(j2 >= pos, j2 + 1, j2)
    o1 = np.clip(o1, 0, m - 1)
    o2 = np.clip(o2, 0, m - 1)
    med_loo = 0.5 * (np.take_along_axis(sorted_vals, o1, axis=0)
                     + np.take_along_axis(sorted_vals, o2, axis=0))
    med_loo = np.where(fin & (length[None, :] > 0), med_loo, np.nan)

    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med_g = np.nanmedian(np.where(fin, sub, np.nan), axis=0)
        mad_g = np.nanmedian(np.abs(sub - med_g), axis=0)
    return med_loo, np.nan_to_num(mad_g, nan=0.0)


# ──────────────────────────────────────────────────────────────────────────
# CHANNEL 3. The pairs: log ratio and residual of the reference line.
# ──────────────────────────────────────────────────────────────────────────

def _pairs(n: int) -> tuple[np.ndarray, np.ndarray]:
    """All unordered pairs (i < j) of n columns."""
    i, j = np.triu_indices(n, k=1)
    return i, j


def _fit_lines(A: np.ndarray, idx_i: np.ndarray, idx_j: np.ndarray
               ) -> dict[str, np.ndarray]:
    """For each pair (i, j) the line i = alpha + beta*j on the rows of A.

    A are the REFERENCE rows, with NaN where the cell was not observed. The least squares are computed in a block with three matrix products instead of a loop over 276 pairs: the mask of finite values acts as an indicator, so every sum is restricted to the rows where BOTH columns exist, which is the right thing and also the fastest.
    """
    M = np.isfinite(A).astype(np.float64)
    V = np.where(np.isfinite(A), A, 0.0)
    N = M.T @ M
    Si = V.T @ M            # sum of i over the rows where i and j exist
    Sj = M.T @ V            # sum of j
    Sij = V.T @ V
    Sjj = M.T @ (V * V)
    den = N * Sjj - Sj * Sj
    with np.errstate(invalid="ignore", divide="ignore"):
        beta = np.where(den > 0, (N * Sij - Si * Sj) / np.where(den > 0, den, 1.0), 0.0)
        alpha = np.where(N > 0, (Si - beta * Sj) / np.where(N > 0, N, 1.0), 0.0)
    a = alpha[idx_i, idx_j]
    b = beta[idx_i, idx_j]
    n = N[idx_i, idx_j]
    # the residuals on the reference rows, to get their median and MAD
    R = A[:, idx_i] - a - b * A[:, idx_j]
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        # same thing: a pair never observed together gives an empty slice, and the count n already flags it.
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(R, axis=0) if R.shape[0] else np.full(len(a), np.nan)
        mad = (np.nanmedian(np.abs(R - med), axis=0) if R.shape[0]
               else np.full(len(a), np.nan))
    scale = MAD_SCALE * np.nan_to_num(mad, nan=0.0)
    if R.shape[0]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            sd = np.nan_to_num(np.nanstd(R, axis=0), nan=0.0)
        scale = np.where(scale > 0, scale, sd)
    return {"alpha": a, "beta": b, "n": n,
            "med": np.nan_to_num(med, nan=0.0), "scale": scale,
            "raw_med": med}


def _log_ratio(A: np.ndarray, idx_i: np.ndarray, idx_j: np.ndarray) -> np.ndarray:
    """log((a + eps) / (b + eps)) for each pair of the same row.

    The ratio is taken in logarithm for two reasons. First: a/b and b/a become the same number with the sign changed, so one unordered pair is enough instead of two ordered ones, that is half the columns. Second: a relation that doubles and one that halves become equally large, while on a linear scale the first is 2 and the second 0.5.
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.log((A[:, idx_i] + RATIO_EPS) / (A[:, idx_j] + RATIO_EPS))


# ──────────────────────────────────────────────────────────────────────────
# THE OUTPUT.
# ──────────────────────────────────────────────────────────────────────────

@dataclass
class Representation:
    """The matrix and everything needed to read it.

    X has one row for each (window, node) pair of the TEST session and one column for each derived quantity. `index` holds window_id and node_name: the name lives there, outside the matrix, because it serves to group and to evaluate, not to decide. The field names are read by the executor of the name-free lane and by the invariance check, so they keep their names.
    """

    X: np.ndarray
    columns: list[str]
    channels: list[str]
    index: pd.DataFrame
    machine_matrix: pd.DataFrame
    abstention_c2: np.ndarray
    diagnostics: dict = field(default_factory=dict)

    def channel_columns(self, channel: str) -> list[str]:
        return [c for c, k in zip(self.columns, self.channels) if k == channel]

    def channel_counts(self) -> dict[str, int]:
        return dict(Counter(self.channels))


# ──────────────────────────────────────────────────────────────────────────
# THE BUILDER.
# ──────────────────────────────────────────────────────────────────────────

class RepresentationBuilder:
    """Turns a run into a matrix that does not know what the nodes are called.

    The class name, its keyword arguments and adapt_and_transform are the interface used by the executor of the name-free lane, so they keep their names.

    Parameters:
      role_definition  one of type_signature, packages_signature, class_pub_sub, coarse_class, cascata.
      min_tied           minimum peers for channel 2 to speak (default 10, see MIN_PEERS).
      cascade_margin    how many peers MORE than min_tied the roster of a group must have for the cascade to stop at that level. It guards against groups on the edge, see assign_roles. Default 0.
      max_pairs         if given, keeps only the most STABLE pairs in the global reference (smallest MAD of the log ratio). It is the declared reduction rule: a relation that is tight in the reference is the one whose break means something, a relation that is already loose cannot break visibly. Default None, that is all are kept.
      canali             which channels to build, by default all three.
    """

    def __init__(self, role_definition: str = "cascade",
                 min_peers: int = MIN_PEERS,
                 cascade_margin: int = 0,
                 max_pairs: int | None = None,
                 channels: tuple[str, ...] = ("C1", "C2", "C3")):
        if role_definition not in ROLE_DEFINITIONS:
            raise ValueError(f"role_definition must be in {ROLE_DEFINITIONS}")
        self.role_definition = role_definition
        self.min_peers = int(min_peers)
        self.cascade_margin = int(cascade_margin)
        self.max_pairs = max_pairs
        self.channels = tuple(channels)

    # ---- reference ---------------------------------------------------

    def _level_references(self, A_ref: np.ndarray, ref_nodes: np.ndarray,
                          nodes: list[str], roles: Roles, threshold: int):
        """The three reference sources, from the most specific to the widest.

        1. the node itself, when it has enough reference windows;
        2. the pool of its role PEERS, which is a name-free source and works also for a node that was never in the reference;
        3. the whole reference together.

        The third level exists because a node can appear in the test and not in the reference: measured on this campaign, run 2026-09-23_blocco140__02 has 4 test nodes that are not in its pre and 9 that are not in the block baseline. Without a fallback those rows would all come out NaN, that is the new node would be invisible precisely in the case this work must cover.
        """
        k = A_ref.shape[1]
        ref_index: dict[str, np.ndarray] = {}
        for n, idx in pd.Series(np.arange(len(ref_nodes))).groupby(
                pd.Series(ref_nodes)).groups.items():
            ref_index[str(n)] = np.asarray(idx, dtype=np.int64)

        global_stats = _median_and_scale(A_ref)
        per_group: dict[tuple, tuple] = {}
        for g, members in roles.members.items():
            rows = _pool_rows(ref_index, members)
            per_group[g] = (_median_and_scale(A_ref[rows]) if len(rows)
                            else (np.full(k, np.nan), np.zeros(k), np.zeros(k, int)))

        med = np.full((len(nodes), k), np.nan)
        scale = np.zeros((len(nodes), k))
        source = np.zeros((len(nodes), k), dtype=np.int8)   # 0 own, 1 peers, 2 global
        n_obs = np.zeros(len(nodes))
        for i, n in enumerate(nodes):
            rows = ref_index.get(n)
            if rows is not None and len(rows):
                m_n, s_n, c_n = _median_and_scale(A_ref[rows])
                n_obs[i] = len(rows)
            else:
                m_n = np.full(k, np.nan); s_n = np.zeros(k); c_n = np.zeros(k, int)
            good_n = (c_n >= threshold) & np.isfinite(m_n)

            g = roles.group.get(n)
            m_p, s_p, c_p = per_group.get(g, (np.full(k, np.nan), np.zeros(k),
                                              np.zeros(k, int)))
            good_p = (c_p >= threshold) & np.isfinite(m_p)

            m_g, s_g, c_g = global_stats
            med[i] = np.where(good_n, m_n, np.where(good_p, m_p, m_g))
            scale[i] = np.where(good_n, s_n, np.where(good_p, s_p, s_g))
            source[i] = np.where(good_n, 0, np.where(good_p, 1, 2))
        return med, scale, source, n_obs, ref_index, global_stats

    # ---- the work ----------------------------------------------------

    def adapt_and_transform(self, run: Run) -> Representation:
        t_start = time.time()
        col = census_columns(run.df_test)
        # the reference must have the same quantities: the intersection is kept and what is missing is declared.
        missing = [c for c in col.per_node if c not in run.df_ref.columns]
        if missing:
            log.warning("columns missing from the reference, excluded: %s", missing)
            for c in missing:
                col.excluded[c] = "missing from the reference session"
            col.per_node = [c for c in col.per_node if c not in missing]
            col.pair_base_columns = [c for c in col.pair_base_columns if c not in missing]
        per_node = col.per_node
        k = len(per_node)

        # ---- test rows, sorted ----
        test = run.df_test.sort_values(["window_id", "node_name"],
                                       kind="stable").reset_index(drop=True)
        A = test[per_node].to_numpy(dtype=np.float64)
        node_of_row = test["node_name"].to_numpy()
        window_of_row = test["window_id"].to_numpy()
        nodes = sorted(set(node_of_row.tolist()))
        node_pos = {n: i for i, n in enumerate(nodes)}
        n_rows = len(test)

        # ---- roles ----
        roles = assign_roles(run.graph, nodes, self.role_definition,
                             self.min_peers, self.cascade_margin)

        # ---- reference ----
        ref = run.df_ref
        A_ref = ref[per_node].to_numpy(dtype=np.float64)
        ref_nodes = ref["node_name"].to_numpy()
        med, scale, source, n_obs, ref_index, global_stats = self._level_references(
            A_ref, ref_nodes, nodes, roles, run.observation_threshold)

        blocks: list[np.ndarray] = []
        names: list[str] = []
        channels: list[str] = []

        def append_block(M: np.ndarray, names_m: list[str], channel: str):
            blocks.append(np.asarray(M, dtype=np.float32))
            names.extend(names_m)
            channels.extend([channel] * len(names_m))

        diag: dict = {"columns": col.summary(),
                      "role_definition": self.role_definition,
                      "min_peers": self.min_peers,
                      "cascade_margin": self.cascade_margin,
                      "observation_threshold": run.observation_threshold,
                      "n_test_nodes": len(nodes),
                      "n_test_windows": int(len(run.id_windows)),
                      "used_levels_roles": roles.levels_used,
                      "nodes_without_role": roles.without_role,
                      "n_peer_groups": len(roles.members)}

        # ---- CHANNEL 1 ----
        node_idx_of_row = np.array([node_pos[n] for n in node_of_row])
        if "C1" in self.channels:
            append_block(A, [f"c1_raw__{c}" for c in per_node], "C1")
            Z = _score(A, med[node_idx_of_row], scale[node_idx_of_row])
            append_block(Z, [f"c1_z__{c}" for c in per_node], "C1")
            f = source[node_idx_of_row]
            flags_c1 = np.column_stack([
                (f == 0).mean(axis=1), (f == 1).mean(axis=1), (f == 2).mean(axis=1),
                n_obs[node_idx_of_row]])
            append_block(flags_c1, ["c1_own_ref_frac", "c1_peer_ref_frac",
                                    "c1_global_ref_frac", "c1_n_node_ref_obs"],
                         "FLAG")
            diag["c1_cell_reference_source"] = {
                "own": int((source == 0).sum()), "peers": int((source == 1).sum()),
                "global": int((source == 2).sum())}
            diag["nodes_without_reference_own"] = sorted(
                n for n in nodes if n not in ref_index)

        # ---- CHANNEL 2 ----
        abstained = np.ones(n_rows, dtype=bool)
        if "C2" in self.channels:
            from scipy.stats import rankdata
            S = np.full((n_rows, k), np.nan)
            R = np.full((n_rows, k), np.nan)
            n_peers_row = np.zeros(n_rows)
            frac_columns_abstained = np.ones(n_rows)
            rows_per_window = defaultdict(list)
            for i, w in enumerate(window_of_row):
                rows_per_window[int(w)].append(i)
            groups_present = sorted({roles.group[n] for n in nodes
                                     if n in roles.group}, key=repr)
            for w, rows in rows_per_window.items():
                rows = np.asarray(rows)
                local = {node_of_row[i]: i for i in rows}
                for g in groups_present:
                    members = [m for m in roles.members[g] if m in local]
                    if not members:
                        continue
                    own = [m for m in members if roles.group.get(m) == g]
                    if not own:
                        continue
                    idx = np.array([local[m] for m in members])
                    sub = A[idx]
                    m_total = len(members)
                    n_peers = m_total - 1
                    own_idx = np.array([local[m] for m in own])
                    n_peers_row[own_idx] = n_peers
                    if n_peers < self.min_peers:
                        continue      # abstention: NaN is left, not zero
                    med_loo, _ = _leave_one_out_median(sub)
                    _, scale_g, cnt_g = _median_and_scale(sub)
                    deviation = _score(sub, med_loo, scale_g)
                    rank = (rankdata(sub, axis=0, nan_policy="omit") - 1.0) \
                        / np.maximum(cnt_g - 1, 1)
                    # a column with too few FINITE peers abstains by itself
                    too_few = (cnt_g - 1) < self.min_peers
                    deviation[:, too_few] = np.nan
                    rank[:, too_few] = np.nan
                    mapping = {m: p for p, m in enumerate(members)}
                    sel = np.array([mapping[m] for m in own])
                    S[own_idx] = deviation[sel]
                    R[own_idx] = rank[sel]
                    abstained[own_idx] = False
                    frac_columns_abstained[own_idx] = float(too_few.mean())
            append_block(S, [f"c2_peer_gap__{c}" for c in per_node], "C2")
            append_block(R, [f"c2_peer_rank__{c}" for c in per_node], "C2")
            append_block(np.column_stack([n_peers_row, abstained.astype(float),
                                          frac_columns_abstained]),
                         ["c2_n_peers", "c2_abstained", "c2_abstained_column_frac"],
                         "FLAG")
            abstained_per_node = {}
            for n in nodes:
                m = node_of_row == n
                abstained_per_node[n] = float(abstained[m].mean())
            diag["c2_abstained_rows"] = int(abstained.sum())
            diag["c2_abstained_row_fraction"] = float(abstained.mean())
            diag["c2_always_abstaining_nodes"] = sorted(
                n for n, v in abstained_per_node.items() if v >= 1.0)
            diag["c2_sometimes_abstaining_nodes"] = sorted(
                n for n, v in abstained_per_node.items() if 0.0 < v < 1.0)
            diag["c2_group_size"] = {
                repr(g): len(m) for g, m in sorted(roles.members.items(), key=repr)}

        # ---- CHANNEL 3 ----
        if "C3" in self.channels and len(col.pair_base_columns) >= 2:
            base = col.pair_base_columns
            base_pos = np.array([per_node.index(c) for c in base])
            A_base = A[:, base_pos]
            A_ref_base = A_ref[:, base_pos]
            i_c, j_c = _pairs(len(base))

            # REDUCTION RULE, declared. The most STABLE pairs in the reference are kept: smallest MAD of the log ratio. A relation that is tight in the reference is the one whose break shows; one that is already loose cannot break measurably.
            if self.max_pairs is not None and len(i_c) > self.max_pairs:
                sampled = _sample(np.arange(len(A_ref_base)))
                L = _log_ratio(A_ref_base[sampled], i_c, j_c)
                with np.errstate(invalid="ignore"), warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    median = np.nanmedian(L, axis=0)
                    width = np.nanmedian(np.abs(L - median), axis=0)
                width = np.where(np.isfinite(width), width, np.inf)
                keep = np.argsort(width)[:self.max_pairs]
                keep.sort()
                i_c, j_c = i_c[keep], j_c[keep]
                diag["c3_discarded_pairs"] = int(len(_pairs(len(base))[0]) - len(i_c))

            pair_names = [f"{base[a]}|{base[b]}" for a, b in zip(i_c, j_c)]

            # the reference lines: once for the global pool, once per peer group, once per node. Same cascade as channel 1.
            fit_global = _fit_lines(A_ref_base[_sample(np.arange(len(A_ref_base)))],
                                    i_c, j_c)
            fit_group: dict[tuple, dict] = {}
            for g, members in roles.members.items():
                rows = _pool_rows(ref_index, members)
                fit_group[g] = (_fit_lines(A_ref_base[_sample(rows)], i_c, j_c)
                                if len(rows) else None)

            P = len(i_c)
            RES = np.full((n_rows, P), np.nan)
            source_c3 = np.full(n_rows, 2.0)
            without_ref = np.ones(n_rows)
            rows_per_test_node = defaultdict(list)
            for idx_r, n in enumerate(node_of_row):
                rows_per_test_node[n].append(idx_r)
            for n, rows in rows_per_test_node.items():
                rows = np.asarray(rows)
                own_rows = ref_index.get(n)
                if own_rows is not None and len(own_rows) >= run.observation_threshold:
                    # the own reference goes through the sampling too: in P3 and P4 a node can have thousands of windows, and the cap keeps memory constant across protocols.
                    fit = _fit_lines(A_ref_base[_sample(own_rows)], i_c, j_c)
                    level = 0.0
                else:
                    fit = fit_group.get(roles.group.get(n))
                    level = 1.0
                    if fit is None:
                        fit, level = fit_global, 2.0
                sub = A_base[rows]
                res = sub[:, i_c] - fit["alpha"] - fit["beta"] * sub[:, j_c]
                z = _score(res, fit["med"], fit["scale"])
                without = fit["n"] < run.observation_threshold
                z[:, without] = np.nan
                RES[rows] = z
                source_c3[rows] = level
                without_ref[rows] = float(without.mean())
            RAP = _log_ratio(A_base, i_c, j_c)
            append_block(RAP, [f"c3_ratio__{s}" for s in pair_names], "C3")
            append_block(RES, [f"c3_residual__{s}" for s in pair_names], "C3")
            append_block(np.column_stack([source_c3, without_ref]),
                         ["c3_ref_source", "c3_frac_pairs_without_ref"], "FLAG")
            diag["c3_n_base_columns"] = len(base)
            diag["c3_base_columns"] = base
            diag["c3_n_pairs"] = int(P)
            diag["c3_row_reference_source"] = {
                "own": int((source_c3 == 0).sum()),
                "peers": int((source_c3 == 1).sum()),
                "global": int((source_c3 == 2).sum())}

        # ---- THE MACHINE COLUMNS, one row per window and that is all ----
        mac = pd.DataFrame(index=pd.Index(run.id_windows, name="window_id"))
        machine_present = [c for c in col.machine if c in run.df_test.columns]
        if machine_present:
            per_window = (test.groupby("window_id")[machine_present]
                          .agg(["first", "nunique"]))
            values = per_window.xs("first", axis=1, level=1).reindex(run.id_windows)
            n_unique = per_window.xs("nunique", axis=1, level=1)
            diag["machine_windows_not_constants"] = {
                c: int((n_unique[c] > 1).sum()) for c in machine_present}
            ref_mac = (run.df_ref.groupby("window_id")[machine_present].first()
                       .to_numpy(dtype=np.float64))
            m_mac, s_mac, _ = _median_and_scale(ref_mac)
            V = values.to_numpy(dtype=np.float64)
            Zm = _score(V, m_mac, s_mac)
            for p, c in enumerate(machine_present):
                mac[f"m_raw__{c}"] = V[:, p]
                mac[f"m_z__{c}"] = Zm[:, p]

        # ---- assembly ----
        X = np.hstack(blocks) if blocks else np.zeros((n_rows, 0), np.float32)
        anomalous_of_window = dict(zip(run.id_windows.tolist(),
                                       run.anomalous_windows.tolist()))
        row_index = pd.DataFrame({
            "window_id": window_of_row,
            "node_name": node_of_row,
            "anomalous_window": [bool(anomalous_of_window.get(int(w), False))
                                 for w in window_of_row],
            "is_culprit": (node_of_row == run.culprit) if run.culprit else False,
        })
        diag.update({
            "run": run.name, "protocol": run.protocol,
            "dataset": str(run.dataset), "anomaly_type": run.anomaly_type,
            "culprit": run.culprit,
            "reference_session": run.ref_session,
            "test_session": run.test_session,
            "shape_X": list(X.shape),
            "columns_per_channel": dict(Counter(channels)),
            "n_anomalous_windows": int(run.anomalous_windows.sum()),
            "seconds": round(time.time() - t_start, 2),
        })
        rap = Representation(X=X, columns=names, channels=channels, index=row_index,
                             machine_matrix=mac, abstention_c2=abstained,
                             diagnostics=diag)
        check_no_names(rap, nodes)
        return rap


def _pool_rows(ref_index: dict[str, np.ndarray],
               members: list[str]) -> np.ndarray:
    """The reference rows of the members of a group, concatenated.

    The guard on the empty case is needed: a peer group can have all its members absent from the reference, and it really happens. With the type_signature definition on run 2026-09-23_blocco140__02 a whole group has not even one row in the pre, and np.concatenate of an empty list raises ValueError instead of returning an empty pool.
    """
    pieces = [ref_index[m] for m in members if m in ref_index]
    if not pieces:
        return np.array([], dtype=np.int64)
    return np.concatenate(pieces)


def missing_mask(rap: Representation) -> np.ndarray:
    """Where the matrix has no number. True = missing.

    It is needed because "missing" is information, not noise: channel 2 abstaining and a cell never observed by the collector are two things different from a zero, and a model that confuses them learns something false.
    """
    return ~np.isfinite(rap.X)


def fill_neutral(rap: Representation) -> tuple[np.ndarray, np.ndarray]:
    """Fills the gaps of the STANDARDISED columns only, with the mask.

    Many models do not accept NaN. The standardised columns have a neutral value that need not be invented and uses no test statistic: zero for z, deviation and residual (no deviation), and 0.5 for the rank (half of the peers above and half below). The RAW columns and the RATIOS have no neutral value, so they stay NaN: the policy for those must be declared by whoever trains, for example with the median of their own training fold, and this file does not choose it behind their back.

    Returns (filled matrix, mask of what was missing).
    """
    missing = missing_mask(rap)
    X = rap.X.copy()
    neutral = {"c1_z__": 0.0, "c2_peer_gap__": 0.0, "c2_peer_rank__": 0.5,
               "c3_residual__": 0.0}
    for p, name in enumerate(rap.columns):
        for prefix, value in neutral.items():
            if name.startswith(prefix):
                column = X[:, p]
                column[~np.isfinite(column)] = value
                X[:, p] = column
                break
    return X, missing


def _sample(rows: np.ndarray) -> np.ndarray:
    """Cuts a set of reference rows to a declared maximum.

    REASON: the P3 reference is a pool of a whole world, about half a million rows. The residuals of 276 pairs on half a million rows are 1.1 GB of 64-bit floats for an object that serves to estimate two parameters of a line and a MAD. Twenty thousand rows are already three orders of magnitude beyond what is needed. The seed is fixed, so two executions give the same matrix.

    THE ROWS ARE SORTED BEFORE DRAWING, and this is the point (measured). rng.choice chooses by POSITION: the same set of rows listed in another order gives another sample. _pool_rows concatenates the rows of the members of a group IN THE ALPHABETICAL ORDER of the node names, so without this sorting the sample of channel 3 depended on the name. Measured on C2_robot/P3, run 2026-09-23_blocco140__02: without the sorting name_invariance_test gives equal=false with 336 different cells, all in c3_residual__* columns. Sorting removes the dependence without changing anything else: the positional order of the reference rows is the same whatever the nodes are called.
    """
    rows = np.asarray(rows)
    if len(rows) <= MAX_POOL_REFERENCE_ROWS:
        return rows
    rows = np.sort(rows)
    rng = np.random.default_rng(SAMPLE_SEED)
    return np.sort(rng.choice(rows, size=MAX_POOL_REFERENCE_ROWS, replace=False))


def check_no_names(rap: Representation, nodes: list[str]) -> None:
    """Checks that no node name ended up in a column name.

    It is a cheap check and catches the easiest error: a column built per node instead of per role. The real proof is the invariance, further below.
    """
    pieces = [n.strip("/") for n in nodes]
    pieces = [n for n in pieces if len(n) >= MIN_NAME_LENGTH_CHECK]
    dirty = [c for c in rap.columns if any(n in c for n in pieces)]
    if dirty:
        raise AssertionError(
            f"{len(dirty)} columns contain a node name: {dirty[:5]}")


# ──────────────────────────────────────────────────────────────────────────
# THE PROOF. Rename everything and see whether anything changes.
# ──────────────────────────────────────────────────────────────────────────

def name_invariance_test(run: Run, builder: RepresentationBuilder,
                         seed: int = SAMPLE_SEED) -> dict:
    """Renames every node with a random token and compares the two matrices.

    The name is changed IN THE SAME WAY in the CSV and in the graph, so the roles stay the same and the only thing that changes is the string. If the matrix is really name-free, the two outputs coincide row by row once realigned on the original node. It is the proof that a comment cannot give: a model trained on the first matrix behaves the same way on the second, that is on a machine that calls the nodes differently.
    """
    rng = random.Random(seed)
    nodes = sorted(set(run.df_test["node_name"]) | set(run.df_ref["node_name"]))
    graph_nodes = set()
    for t in run.graph.get("topics") or []:
        for role in ("publisher", "subscriber"):
            for e in t.get(role) or []:
                if e.get("node"):
                    graph_nodes.add(e["node"])
    translate = {}
    for n in sorted(set(nodes) | graph_nodes):
        translate[n] = "/" + "".join(rng.choice(string.ascii_lowercase) for _ in range(12))

    graph2 = json.loads(json.dumps(run.graph))
    for t in graph2.get("topics") or []:
        for role in ("publisher", "subscriber"):
            for e in t.get(role) or []:
                if e.get("node"):
                    e["node"] = translate[e["node"]]
    df_test2 = run.df_test.copy()
    df_test2["node_name"] = df_test2["node_name"].map(translate)
    df_ref2 = run.df_ref.copy()
    df_ref2["node_name"] = df_ref2["node_name"].map(translate)

    run2 = Run(dataset=run.dataset, protocol=run.protocol, name=run.name,
               df_ref=df_ref2, df_test=df_test2, graph=graph2,
               window_size_s=run.window_size_s,
               anomalous_windows=run.anomalous_windows, id_windows=run.id_windows,
               culprit=translate.get(run.culprit), anomaly_type=run.anomaly_type,
               observation_threshold=run.observation_threshold,
               ref_session=run.ref_session, test_session=run.test_session)

    a = builder.adapt_and_transform(run)
    b = builder.adapt_and_transform(run2)
    if a.columns != b.columns:
        return {"equal": False, "why": "the column names do not match"}

    # realignment: the (window, node) row of a must correspond to the (window, translate[node]) row of b.
    key_a = list(zip(a.index.window_id.tolist(),
                     [translate[n] for n in a.index.node_name]))
    key_b = list(zip(b.index.window_id.tolist(), b.index.node_name.tolist()))
    position = {c: i for i, c in enumerate(key_b)}
    if len(position) != len(key_b):
        return {"equal": False, "why": "duplicated (window, node) keys"}
    order = np.array([position[c] for c in key_a])
    Xa, Xb = a.X, b.X[order]
    equal = np.array_equal(np.nan_to_num(Xa, nan=-12345.0),
                           np.nan_to_num(Xb, nan=-12345.0))
    different = (~((Xa == Xb) | (np.isnan(Xa) & np.isnan(Xb)))).sum(axis=0)
    return {
        "equal": bool(equal),
        "n_rows": int(Xa.shape[0]),
        "n_columns": int(Xa.shape[1]),
        "different_cells": int(different.sum()),
        "different_columns": [c for c, d in zip(a.columns, different.tolist()) if d][:10],
    }


# ──────────────────────────────────────────────────────────────────────────
# WRITING AND COMMAND LINE.
# ──────────────────────────────────────────────────────────────────────────

def save(rap: Representation, folder: str | Path) -> Path:
    """Writes matrix, index, column names and diagnostics."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "X.npz", X=rap.X,
                        abstention_c2=rap.abstention_c2)
    rap.index.to_csv(folder / "index.csv", index=False)
    rap.machine_matrix.to_csv(folder / "machine.csv")
    (folder / "columns.json").write_text(json.dumps(
        {"columns": rap.columns, "channels": rap.channels}, indent=1))
    (folder / "diagnostics.json").write_text(json.dumps(
        rap.diagnostics, indent=1, ensure_ascii=False, default=str))
    return folder


def _print_summary(rap: Representation, run: Run) -> None:
    d = rap.diagnostics
    c = rap.channel_counts()
    print()
    print("=" * 78)
    print(f"RUN {run.name}  protocol {run.protocol}")
    print(f"  anomaly type       {run.anomaly_type}")
    print(f"  culprit (a label, NOT an input)  {run.culprit}")
    print(f"  reference {run.ref_session}")
    print(f"  test      {run.test_session}")
    print("-" * 78)
    print(f"MATRIX SHAPE  {rap.X.shape[0]} rows x {rap.X.shape[1]} columns")
    print(f"  rows = (window, node) of the test: {d['n_test_windows']} windows "
          f"x {d['n_test_nodes']} nodes (not all nodes are in all windows)")
    print(f"  injection windows: {d['n_anomalous_windows']}")
    print()
    print("COLUMNS PER CHANNEL")
    labels = {"C1": "channel 1, sees the level (raw + causal z)",
              "C2": "channel 2, blind to the level (deviation and rank among peers)",
              "C3": "channel 3, relations in the row (ratios and residuals)",
              "FLAG": "flags, they say where the number comes from and when it is missing"}
    for k in ("C1", "C2", "C3", "FLAG"):
        if k in c:
            print(f"  {k:4s} {c[k]:5d}   {labels[k]}")
    print(f"  machine columns, OUTSIDE the per-node matrix: "
          f"{rap.machine_matrix.shape[1]} over {rap.machine_matrix.shape[0]} windows")
    print()
    print("CSV COLUMNS EXCLUDED, with the reason")
    for col, why in d["columns"]["excluded"].items():
        print(f"  {col:22s} {why}")
    print()
    print("CHANNEL 2: ABSTENTIONS")
    print(f"  role definition {d['role_definition']}, minimum peers {d['min_peers']}")
    print(f"  cascade levels used: {d['used_levels_roles']}")
    print(f"  peer groups: {d['n_peer_groups']}")
    print(f"  abstained rows {d['c2_abstained_rows']} out of {rap.X.shape[0]} "
          f"({100 * d['c2_abstained_row_fraction']:.2f}%)")
    always = d["c2_always_abstaining_nodes"]
    sometimes = d["c2_sometimes_abstaining_nodes"]
    print(f"  nodes that ALWAYS abstain: {len(always)}")
    for n in always[:12]:
        g = "without a role (absent from the graph)" if n in d["nodes_without_role"] \
            else "peer group below the minimum in the window"
        print(f"      {n:46s} {g}")
    if len(always) > 12:
        print(f"      ... and {len(always) - 12} more")
    print(f"  nodes that abstain ONLY IN SOME windows: {len(sometimes)}")
    for n in sometimes[:12]:
        print(f"      {n:46s} peers present below the minimum in those windows")
    if len(sometimes) > 12:
        print(f"      ... and {len(sometimes) - 12} more")
    print()
    print("WHERE THE REFERENCE COMES FROM")
    print(f"  channel 1, cells: {d.get('c1_cell_reference_source')}")
    print(f"  channel 3, rows: {d.get('c3_row_reference_source')}")
    without = d.get("nodes_without_reference_own") or []
    print(f"  test nodes ABSENT from the reference (fallback on peers or global): "
          f"{len(without)}")
    for n in without[:10]:
        print(f"      {n}")
    print()
    print(f"CHANNEL 3: {d.get('c3_n_base_columns')} base columns, "
          f"{d.get('c3_n_pairs')} pairs, 2 forms per pair")
    print(f"MACHINE: non-constant windows per column "
          f"{d.get('machine_windows_not_constants')}")
    print(f"time {d['seconds']} s")
    print("=" * 78)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dataset", required=True)
    p.add_argument("--protocol", default="P0")
    p.add_argument("--run", required=True)
    p.add_argument("--role", default="cascade", choices=list(ROLE_DEFINITIONS))
    p.add_argument("--min-peers", type=int, default=MIN_PEERS)
    p.add_argument("--cascade-margin", type=int, default=0,
                   help="extra peers required for the cascade to stop at a "
                        "level: it raises the granularity of the comparison or "
                        "lowers the abstentions, see assign_roles")
    p.add_argument("--max-pairs", type=int, default=None)
    p.add_argument("--channels", default="C1,C2,C3")
    p.add_argument("--out", default=None)
    p.add_argument("--invariance-check", action="store_true",
                   help="renames all nodes and checks that the matrix does not change")
    p.add_argument("--compare-roles", action="store_true",
                   help="measures the peer coverage for each role definition")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")

    run = load_run(a.dataset, a.protocol, a.run)
    if a.compare_roles:
        nodes = sorted(set(run.df_test["node_name"]))
        print(f"\nPEER COVERAGE on {len(nodes)} test nodes, minimum {a.min_peers}")
        for d in CASCADE_ORDER:
            ch = role_keys(run.graph, nodes, d)
            cnt = Counter(v for v in ch.values() if v is not None)
            ok = sum(1 for n in nodes if ch[n] is not None
                     and cnt[ch[n]] - 1 >= a.min_peers)
            alone = sum(1 for n in nodes if ch[n] is not None and cnt[ch[n]] == 1)
            print(f"  {d:18s} groups {len(cnt):3d}  alone {alone:3d}  "
                  f"with >= {a.min_peers} peers {ok:3d}/{len(nodes)} "
                  f"({100 * ok / len(nodes):5.1f}%)")

    builder = RepresentationBuilder(
        role_definition=a.role, min_peers=a.min_peers,
        cascade_margin=a.cascade_margin, max_pairs=a.max_pairs,
        channels=tuple(x.strip() for x in a.channels.split(",") if x.strip()))
    rap = builder.adapt_and_transform(run)
    _print_summary(rap, run)

    if a.invariance_check:
        print("\nNAME INVARIANCE TEST (renames all nodes and compares again)")
        outcome = name_invariance_test(run, builder)
        print(" ", json.dumps(outcome, ensure_ascii=False))
        if not outcome.get("equal"):
            return 2
    if a.out:
        where = save(rap, a.out)
        print(f"\nwritten in {where}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
