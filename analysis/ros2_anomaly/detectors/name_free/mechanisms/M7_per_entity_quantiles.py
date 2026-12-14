#!/usr/bin/env python3
"""M7. Quantiles and rank INSIDE THE NODE, with no shared scale at all.

WHAT IT DOES, IN FIVE LINES. Every cell (node, metric) of every test window becomes its position inside the clean history of THAT node: the empirical CDF of its reference windows, read at mid-rank. Inside the support of the reference the number is a rank, so it is invariant to any increasing transformation of that metric and independent of how the other nodes behave. Outside the support the rank saturates and no longer orders anything: the excess is measured in units of the distance between two quantiles OF THE REFERENCE OF THAT NODE, that is with the only scale that crosses neither nodes nor machines. The score of the node in the window is the maximum over the judgeable cells; the score of the window is a conformal p calibrated on the clean windows of the current recording, which is the only way not to make the maximum depend on the number of live nodes.

WHY THESE LINES AND NOT OTHERS. The reason for each choice sits next to the constant or the function, with the measurement that justifies it and its source.

NOTHING OF THIS CROSSES A MACHINE TIED TO A NAME. The state of the mechanism is a dictionary (node, metric) -> sorted array of clean values, built from the reference session of the current recording and thrown away at the end of the recording. Zero learned parameters, zero references stored at training time, zero tables indexed by a name. The name serves one purpose only: grouping the rows of the same node. It is the ALLOWED side of the frozen distinction (contract V02, V03).

MODES
    dummy_node   structural measurements on the CLEAN data only: length of the references, all-empty cells, resolution of p, saturation of the maximum, stability of the reference between first and second half. Looks neither at the labels nor at the outcome.
    run          the mechanism on a dataset and a protocol. Writes node_scores.csv (the schema of the name-free runner, so that the existing meter reads it unchanged), windows.csv with the conformal p per window, cells.csv with the VERIFIABLE CONDITION per cell.
    invariance   the renaming invariance check, BIT FOR BIT: every node is renamed with a token and the score matrix must come out identical, compared on the bytes.
    seeds        runs the same cell with the eight frozen seeds and checks that the output is identical: the mechanism is deterministic and this is the check, not a declaration.

USAGE
    python -m ros2_anomaly.detectors.name_free.mechanisms.M7_per_entity_quantiles \
        dummy_node --dataset $AUSCULT_CAMPAIGN_DATASETS/C2_robot --protocol P0
    python -m ros2_anomaly.detectors.name_free.mechanisms.M7_per_entity_quantiles \
        run --dataset $AUSCULT_CAMPAIGN_DATASETS/C2_robot --protocol P0 \
        --out $AUSCULT_NAME_FREE_DIR/M7_C2_P0
    python -m ros2_anomaly.detectors.name_free.mechanisms.M7_per_entity_quantiles \
        invariance --dataset $AUSCULT_CAMPAIGN_DATASETS/C2_robot --protocol P0 --how-many 3

The six sealed boots (blocks 128 and 129 in simulation, 149, 150, 163 and 166 on the robot) are excluded by default in every mode. With --with-sealed they are included, and that is only for the final confirmation, once.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ros2_anomaly.orchestration.launch import perimeter_names as PN

# ---------------------------------------------------------------------------
# THE COLUMNS. The census is the one of ros2_anomaly/detectors/name_free/representation.py
# (COLONNE_NON_GRANDEZZA, COLONNE_MACCHINA), copied and not reinvented, plus the
# two exclusions the contract imposes.
# ---------------------------------------------------------------------------

#: Keys, identifiers and diagnostics of the collector. None of them is a
#: quantity of the observed system. `node_name` and `pid` stay, but only as
#: grouping keys: they never enter a column.
NON_QUANTITY_COLUMNS = (
    "window_start", "window_end", "window_id", "node_name", "pid",
    "attribution_source", "generation", "psutil_owner",
)

#: MACHINE quantities, identical on every node of the same window. Out.
#: REASON: one host spike alone crosses a threshold on ALL nodes at once
#: (memory «Machine metrics inflate K»: 9 quantities replicated on every
#: node). Under a per-node map they would be even worse, because they would
#: fire every node in the same window and the maximum across nodes would no
#: longer distinguish anything.
MACHINE_COLUMNS = (
    "global_cpu_pct", "global_ram_pct", "global_ram_avail_mb",
    "load_avg_1m", "load_avg_5m",
    "cpu_freq_ghz", "gpu_util_pct", "gpu_mem_used_mb", "gpu_mem_total_mb",
    "gpu_temp_c",
)

#: The two exclusions of the contract, not a choice of this module.
#:  - d30_* : contract V09. The probe was born 30 windows before the onset and
#:    died with the fault, so those columns existed if and only if the
#:    window was inside the fault. Alone they give VUS-PR 1.0.
#:  - io_write_kbs : contract V10. It lights up only in the probes
#:    of the injector, and the ONE-line rule `io_write != 0` is worth VUS-PR
#:    0.8788 alone.
FORBIDDEN_COLUMNS = (
    "d30_rss_mb_mean", "d30_cpu_pct_mean", "d30_num_threads_mean",
    "d30_vol_ctx_per_s", "d30_invol_ctx_per_s",
    "io_write_kbs",
)

#: Sealed boots: they are the confirmation, they are neither calibrated on nor looked at.
#: The perimeter says which they are for (machine, block): PN.is_sealed(run, dataset),
#: used by run_list. SEALED_BLOCKS and RESERVED_BLOCKS stay only for whoever
#: imports them by number (M12, M14): union of the numbers over all the machines, on
#: C1-C3 the six sealed and the three reserved blocks of before.
SEALED_BLOCKS = PN.numbers(PN.SEALED)

#: The three reserved blocks (protocol.RESERVED_BLOCKS,
#: screening amendment): not used for learning, for the
#: threshold or for judging. They serve the mains of M12 and M13, which build the
#: white list of the pool on their own when a person launches them; in the runner
#: the list arrives ready-made, from the split.
RESERVED_BLOCKS = PN.numbers(PN.RESERVED)

# ---------------------------------------------------------------------------
# THE CONSTANTS OF THE MECHANISM, each with its reason.
# ---------------------------------------------------------------------------

#: How many reference windows are needed for a cell (node, metric) to be
#: judgeable. REASON: with m windows the empirical CDF has resolution 1/m and the
#: tail has a single anchor point. At m = 20 the resolution is 0.05, that is
#: the rank distinguishes twenty levels; below, the «quantile» is a count in
#: disguise. The clean reference of a recording has from 41 to 233
#: windows, median 106, and a node lives 90-280
#: windows, so the threshold does not cut normal nodes: it cuts those that
#: are born or die inside the reference.
M_MIN_CELL = 20

#: How many judgeable cells are needed for a row (window, node) to count.
#: REASON: FRACTION_MIN_OBSERVED = 0.25 of run_name_free.py, measured on
#: the fact that the observed fraction per row is bimodal, one group at 0.20 and one
#: at 0.425-0.55. The low group are the rows where nothing is known about the node
#: and only the machine columns remain, which here are already out. On 29
#: columns 0.25 gives 7.25, that is 8.
MIN_CELLS_PER_ROW = 8

#: How many judged nodes are needed for a ranking to make sense.
#: REASON: MIN_TIED_DEFAULT = 10 of run_name_free.py and of
#: representation.py. The same number, or this mechanism would judge
#: nodes that the other one has already decided not to look at.
MIN_JUDGED_NODES = 10

#: How many reference windows are needed for the conformal p to have a useful
#: resolution. REASON: the finest p is 1/(M+1). At M = 40 it is 0.0244.
#: Below, a threshold finer than that cannot be reached and a «p < 0.01»
#: would be a number the mechanism cannot produce.
M_REF_MIN = 40

#: The two quantiles of the reference that give the scale of the tail.
#: REASON: a distance between two points of the reference OF THAT NODE is needed, not
#: a dispersion estimated on the test session. The dispersion taken from the
#: test is the measured damage: `punta_studentizzata` goes to 0/35 on the other
#: targets and `iforest` collapses from 36/57 to 6/57, because p95 and median are
#: computed with the injection included and the denominator grows with the numerator
#: (research on normalisation, 4.3). Here the two quantiles come from the
#: reference session only, never from the test: it is the only causal form
#: (contract V26).
SCALE_QUANTILES = (0.05, 0.95)

#: The maximum share of windows of the SECOND half of the
#: reference that break through the maximum of the FIRST half. It is the
#: regime gate. REASON: under stationarity that share is 1/(|A|+1), that is
#: about 0.02 with |A| = 50. The rank is invariant to scale and NOT to regime:
#: moving to a new regime the percentile saturates near 1 and stays there
#: (design of the name-free lane, confirmed by ecod_control which survives the change of
#: reference with a drop of 0.078 and does not survive the change of regime,
#: 0.466-0.797). And the regime inside the reference exists and is measured: in
#: ALL the simulation baselines, between 750 and 790 s, the durations of the
#: callbacks of /move_group and of the controllers rise 4-8 times and stay
#: (memory «Regime step in simulation», blocks 50-55). The value 0.25
#: is ten times the expectation under stationarity.
MAX_OUTSIDE_SHARE = 0.25

#: Minimum share of valid rows (window, node) for the cell to count.
#: REASON, and the number was fixed looking at the CLEAN DATA and at no
#: outcome: on the probe of 3 robot runs the share of valid rows lies between
#: 0.5741 and 0.6106, on 4 simulation runs between 0.8710 and 0.9062. On the robot
#: more than half of the cells (node, metric) have no usable
#: reference, so a threshold at 0.60 would reject the robot by construction.
#: At 0.50 the gate lets the measured regime through and catches the real
#: collapse, that is the recording in which the reference does not describe the test.
#: This calibration is declared: it was made BEFORE the prediction and
#: BEFORE any outcome measurement, on clean data and without labels.
MIN_VALID_ROW_SHARE = 0.50

#: The score of the node for the run is the mean of its peak windows.
#: REASON: WINDOWS_OF_PEAK = 3 of run_name_free.py, measured: the injections
#: last 3-4 windows inside runs of 169-190 windows, and with a statistic over
#: the whole run the culprit ends at rank 92 of 130, with one concentrated
#: on the event at rank 4. Three because it is the duration of the injections of this
#: catalogue, and because the mean of three is not moved by an isolated peak
#: like the maximum. The same number as the runner, or the two scores cannot be
#: compared.
PEAK_WINDOWS = 3
SCORE_QUANTILE = 0.95

#: The eight frozen seeds. The mechanism is deterministic and does not use them: the
#: `seeds` mode checks that the output is identical on all eight.
FROZEN_SEEDS = (0, 1, 7, 42, 101, 555, 2024, 8888)

VERSION = "M7.1 2026-10-17"

#: Hook for the RENAMING INVARIANCE CHECK, and for nothing else. When it is
#: not None, every node name read from the CSV is replaced with its
#: token. It lives here and not inside the mechanism because the mechanism must not
#: know it exists: if renaming changed something, the check must
#: notice it.
RENAMING: dict[str, str] | None = None

#: The hook of the READ SURVEILLANCE, and it lives here
#: for the same reason as RENAMING: the mechanism must not know it. When it is not
#: None it is an object with two methods, `session(name)` and `run(name)`, that
#: `load_session` and `read_meta` call BEFORE opening the file: if the
#: session or the run are not allowed in the current phase they raise
#: PermissionError, and the file is not opened. The mechanism runner sets it
#: (`esegui_meccanismi._Sorveglianza`). The reason is measured in wave_10: the
#: pool of M12 and M13 contained the test boots of the split, and
#: nobody saw it because every arm chose its runs by itself
#: (verification of the screening, 1.4). With the hook the forbidden read does not
#: happen, and the allowed ones are counted: the trace of the cell lists them.
WATCH = None

#: (point 1): The hook of the EDGES of the
#: new meter, and it lives here for the same reason as the two above: the
#: mechanism runner sets it with the placeholder `__meter` and removes it at the end,
#: the mechanism does not know it. When it is true `load_session` removes the rows
#: of the first window of every session and those of the last one, except for
#: the `__pre` (their last one is a cut, not an edge). The `window_id`
#: stay as read, and the first window of the session BEFORE the cut
#: goes into `df.attrs["w0"]`: it is the origin of the fault labels, and whoever
#: took it from the minimum of the rows must take it from there (`w0_of`).
EDGES = False

#: The windows read per session when EDGES is true, that is
#: {name: (w0, windows after the cut)}. The runner needs it to write
#: all the windows of the `__test`, even those the mechanism does not
#: score (the prefix on P0, the windows where everyone abstains).
READ_WINDOWS: dict = {}


def w0_of(df: pd.DataFrame) -> int:
    """The first window of the session before the edges.

    Without edges it is the minimum of the rows, as before; with edges it is the one saved by `load_session` in `attrs`, because the minimum of the remaining rows is one window further on and would shift the fault.
    """
    if "w0" in getattr(df, "attrs", {}):
        return int(df.attrs["w0"])
    return int(df["window_id"].min()) if len(df) else 0


# ---------------------------------------------------------------------------
# READING. The logic of the metas and of the injection windows is the one of
# run_name_free.py and of run_l3.py, copied and not reinvented.
# ---------------------------------------------------------------------------

def block_of(run: str) -> str:
    m = re.search(r"block(\d+)", str(run))
    return m.group(1) if m else "?"


def run_list(dataset: Path, protocol: str, with_sealed: bool) -> list[str]:
    names = sorted(p.name for p in (dataset / protocol).iterdir() if p.is_dir())
    if with_sealed:
        return names
    return [n for n in names if not PN.is_sealed(n, dataset)]


_MANIFEST: dict[str, dict] = {}
_FOLD: dict[str, dict] = {}


def read_meta(dataset: Path, protocol: str, run: str) -> dict:
    """meta.json of the run, with the fields that live in the manifest and not in the meta.

    build_dataset._write_meta writes four fields (baseline_session, input_session, window_size_s, anomaly) and does NOT write the target: that lives in the manifest, entry `run`. The merge is the one of run_name_free.py:586-606, copied and not reinvented.
    """
    if WATCH is not None:
        WATCH.run(run)
    meta = json.loads((dataset / protocol / run / "meta.json").read_text())
    # The reference of the cell, on P1. The launch worker imports the module
    # only when the cell needs it, so its presence in sys.modules (under its package name) is the switch.
    if "ros2_anomaly.orchestration.launch.p1_reference" in sys.modules:
        meta = sys.modules["ros2_anomaly.orchestration.launch.p1_reference"].apply(meta, dataset, protocol, run)
    key = str(dataset)
    if key not in _MANIFEST:
        _MANIFEST[key] = json.loads((dataset / "manifest.json").read_text())
    entry = (_MANIFEST[key].get("runs") or {}).get(run)
    if entry:
        for field in ("anomaly_type", "target", "target_name", "duration_s"):
            if field in entry:
                meta.setdefault(field, entry[field])
    if "anomaly_range_seconds" not in meta:
        an = meta.get("anomaly") or {}
        if an.get("time_range_seconds"):
            meta["anomaly_range_seconds"] = an["time_range_seconds"]
    return meta


def fold_of(dataset: Path, run: str) -> str:
    """The BOOT of the run, from folds.json. The fold is the boot, never the
    block (contract V52)."""
    key = str(dataset)
    if key not in _FOLD:
        data = json.loads((dataset / "folds.json").read_text())
        _FOLD[key] = {r: f for f, rs in data.items() for r in rs}
    return _FOLD[key].get(run, "")


def session_of(meta: dict, which: str) -> str:
    """The meta of this campaign uses baseline_session and input_session."""
    if which == "ref":
        for k in ("baseline_session", "reference_session", "ref_session"):
            if k in meta:
                return str(meta[k])
        raise KeyError("no reference session in the meta")
    for k in ("input_session", "test_session"):
        if k in meta:
            return str(meta[k])
    raise KeyError("no test session in the meta")


def useful_columns(header: list[str]) -> list[str]:
    """The columns that enter the map, with the declared census."""
    out = set(NON_QUANTITY_COLUMNS) | set(MACHINE_COLUMNS) | set(FORBIDDEN_COLUMNS)
    cols = [c for c in header if c not in out]
    import os as _os  # noqa: PLC0415
    if _os.environ.get("NAME_FREE_SET"):
        # restricted to a column set plus the six ratios (column_sets.name_free_columns); without the variable as above
        from ros2_anomaly.detectors.broken_correlation.column_sets import name_free_columns  # noqa: PLC0415
        cols = name_free_columns(cols)
    return cols


def load_session(dataset: Path, name: str) -> tuple[pd.DataFrame, list[str]]:
    """Reads a session and returns (rows, columns used).

    The rows are NOT reordered. The reading order of the files is the lexicographic one of the names, which is the order of the blocks aggregated_000, aggregated_001 and so on. No sorting by node name: sampling by position over rows sorted by name is one of the three causes why the name-free runner is NOT invariant to renaming. Here there is no sampling and no such sorting.
    """
    if WATCH is not None:
        WATCH.session(session_name(name))
    files = sorted(glob.glob(str(dataset / name / "aggregated_*.csv")))
    if not files:
        raise FileNotFoundError(f"no aggregated_*.csv in {dataset / name}")
    header = list(pd.read_csv(files[0], nrows=0).columns)
    cols = useful_columns(header)
    used = ["window_id", "node_name", "pid"] + cols
    pieces = [pd.read_csv(f, usecols=[c for c in used if c in header])
              for f in files]
    df = pd.concat(pieces, ignore_index=True)
    if RENAMING is not None:
        df["node_name"] = df["node_name"].astype(str).map(
            lambda n: RENAMING.get(n, n))
    if EDGES and len(df):
        # The new meter: drop the first window and, if the session
        # is not a __pre, the last one. The window_id are not renumbered.
        w = df["window_id"].to_numpy(dtype=np.int64)
        w0, w1 = int(w.min()), int(w.max())
        drop = w == w0
        if not session_name(name).endswith("__pre"):
            drop |= w == w1
        holdout = None
        if session_name(name).endswith("__pre"):
            # point 1b of the meter contract: THE HOLDOUT. A
            # __pre is always read as reference (P0, pseudo-run of the
            # baseline, pools of M12 and M13, sessions of M14), and only
            # its first 60% is kept: window_id - w0 < ceil(0.6 * n_pre_windows) of the
            # manifest. The rest is clean out of sample in the __test.
            key = str(dataset)
            if key not in _MANIFEST:
                _MANIFEST[key] = json.loads(
                    (Path(dataset) / "manifest.json").read_text())
            pre_run = session_name(name)[: -len("__pre")]
            n_pre = ((_MANIFEST[key].get("runs") or {}).get(pre_run) or {}).get(
                "n_pre_windows")
            n_pre = int(n_pre) if n_pre is not None else (w1 - w0 + 1)
            holdout = int(np.ceil(0.6 * n_pre))
            drop |= (w - w0) >= holdout
        df = df[~drop].reset_index(drop=True)
        df.attrs["w0"] = w0
        df.attrs["removed_edges"] = True
        if holdout is not None:
            df.attrs["holdout"] = holdout
        READ_WINDOWS[session_name(name)] = (
            w0, np.unique(df["window_id"].to_numpy(dtype=np.int64)))
    return df, cols


def anomalous_windows(window_ids: np.ndarray, meta: dict, window_s: float) -> np.ndarray:
    """Which windows lie inside the injection. Used ONLY for the columns
    score_pre, anom_score and delta, which are CEILINGS with the oracle and
    enter no decision of the mechanism."""
    mask = np.zeros(len(window_ids), dtype=bool)
    rng = meta.get("anomaly_range_seconds")
    if isinstance(rng, str):
        start, _, end = rng.partition("-")
        rng = (float(start), float(end)) if end else None
    if not rng or len(rng) != 2 or not len(window_ids):
        return mask
    # Two traps already paid for in run_l3.py: time_range_seconds is a STRING
    # "start-end" and the origin is ALREADY relative to the first window of the
    # test session, so it must not be subtracted a second time.
    w0 = int(window_ids[0])
    i0 = int(np.floor(float(rng[0]) / window_s))
    i1 = int(np.ceil(float(rng[1]) / window_s))
    rel = window_ids.astype(np.int64) - w0
    return (rel >= i0) & (rel < i1)


def target_of(meta: dict) -> str:
    """The culprit, with the leading slash like the node_name. VERIFIED
    by the runner on C2_robot: with the slash all 57 targets appear
    as a node in their own test session."""
    b = str(meta.get("target_name") or meta.get("target") or "").strip()
    if b and not b.startswith("/"):
        b = "/" + b
    return b


# ---------------------------------------------------------------------------
# THE SUPPORT, THE EMBARGO AND THE FAULT WINDOWS, in one
# place only. M12, M13 and the adapter of the mechanism runner use them,
# and three copies of the same rule are the way the three diverge. Nothing
# of this changes `run_run` of M7: it is material for whoever builds the
# operating point and the pool.
# ---------------------------------------------------------------------------

def session_name(session: str) -> str:
    """The name of the session as it is in `datasets/<ds>/sessions`.

    The metas write `sessions/<name>`, the screening trace wants the bare name: a check that compares the two forms never finds anything, and approves.
    """
    return Path(str(session)).name


def session_path(session: str) -> str:
    """The path relative to the dataset, that is the form `load_session`
    wants: the bare name goes under `sessions/`, the one of the meta stays."""
    s = str(session)
    return s if "/" in s else f"sessions/{s}"


def internal_boundary(ref_name: str, run: str | None) -> bool:
    """True if the reference is the `__pre` of the run itself.

    It is the only case in which support and judgment lie in the SAME recording: in 210 runs out of 210 the `__pre` is an exact prefix of the `__test` (the protocol module, defect T09). It is the same rule as the inner boundary of the fold-thresholds module, which decides the embargo of the Broken Correlation.
    """
    return run is not None and session_name(ref_name) == f"{run}__pre"


def trim_support(df_ref: pd.DataFrame, ref_name: str, embargo: int
                 ) -> tuple[pd.DataFrame, int, int | None]:
    """The support without its last `embargo` windows, if it is a `__pre`.

    Returns (rows kept, windows removed, limit). The limit is the first window AFTER the `__pre`, that is the one where the fault begins: the `__pre` ends zero or one window from the injection in all runs (map of the Broken Correlation, 20 October). Without the cut the last windows of the support and the first of the fault overlap six times, with paired autocorrelation +0.653 against -0.008 on disjoint cells (nucleo.EMBARGO_FINESTRE_PER_LATO): it is the leak the embargo closes. A baseline is a recording of its own and is not cut.
    """
    if df_ref.empty or not session_name(ref_name).endswith("__pre"):
        return df_ref, 0, None
    w = df_ref["window_id"].to_numpy(dtype=np.int64)
    limit = int(w.max()) + 1
    if df_ref.attrs.get("holdout") is not None:
        # With the meter the __pre arrives already held out at its
        # first 60%, and between the end of the support and the fault lie the other
        # 40% windows of the __pre: the embargo that separated support and fault is
        # the holdout itself, and removing another 30 windows would leave an
        # empty support on short __pre (41 windows -> 24 -> none).
        embargo = 0
    keep = w < (limit - int(embargo))
    removed = int(np.unique(w[~keep]).size)
    return df_ref[keep], removed, limit


def anomalous_windows_by_row(row_windows: np.ndarray, meta: dict, window_s: float,
                             w0: int) -> np.ndarray:
    """The fault windows ROW BY ROW, with the origin of the SESSION.

    `anomalous_windows` takes the origin from the first entry it receives. M12 and M13 passed it the windows row by row, grouped by node in name order, so the origin was the first window of the first node and not the first of the session: a node born after the start shifted the whole fault. Here the origin is passed explicitly, and it is the first window of the WHOLE test session, taken before any cut.
    """
    w = np.asarray(row_windows, dtype=np.int64)
    if w.size == 0:
        return np.zeros(0, dtype=bool)
    return anomalous_windows(np.concatenate([[int(w0)], w]), meta, window_s)[1:]


def session_support(dataset: Path, protocol: str, session: str
                    ) -> tuple[str | None, str | None, str]:
    """The reference with which a BASELINE is scored outside a run.

    It serves the threshold and the negatives of the screening (rule 2 of the screening): the baseline of a block is scored against the reference that the protocol gives to the runs of the SAME block, as if it were the test of one of them. On P0 it is the `__pre` of the first run of the block in name order, that is the closest recording in the same boot; on P1 it is the baseline that run declares. Among the runs of the block the first one whose reference the surveillance allows is taken, if there is a surveillance: a run of the simulation P1 may point to a test boot, and that one is not read.

    Returns (reference as written in the meta, supporting run, reason). A None reference means rejected, and the reason says why. If the reference is the session itself, as on the robot P1, the score would be IN SAMPLE, and it is rejected.
    """
    name = session_name(session)
    if not name.endswith("__baseline"):
        return None, None, (f"{name}: only the baselines are scored outside a "
                            "run, every other session belongs to a run")
    prefix = name[: -len("__baseline")] + "__"
    folder = dataset / protocol
    siblings = sorted(p.name for p in folder.iterdir()
                      if p.name.startswith(prefix) and (p / "meta.json").is_file())
    if not siblings:
        return None, None, (f"no run of the block {prefix[:-2]} in "
                            f"{protocol}: the baseline has no reference "
                            "of the protocol to be scored with")
    reasons = []
    for run in siblings:
        if WATCH is not None and not WATCH.admitted_run(run):
            reasons.append(f"{run}: run not admitted")
            continue
        meta = read_meta(dataset, protocol, run)
        ref = session_of(meta, "ref")
        if session_name(ref) == name:
            return None, run, (f"the reference of {run} is {name} itself: the "
                               "score would be in sample")
        if WATCH is not None and not WATCH.admitted_session(
                session_name(ref)):
            reasons.append(f"{run}: reference {session_name(ref)} not admitted")
            continue
        return ref, run, f"reference of {run}"
    return None, None, ("no run of the block has an admitted reference: "
                        + "; ".join(reasons[:4]))


# ---------------------------------------------------------------------------
# THE MECHANISM. Three functions, and the computation is per (node, metric).
# ---------------------------------------------------------------------------

class NodeReference:
    """The state of the mechanism for ONE node: a column -> sorted array.

    It contains no learned parameters. It does not contain the name: the name is the key of the dictionary that contains it, and is thrown away with it at the end of the recording.
    """

    __slots__ = ("sorted_values", "scale", "m")

    def __init__(self) -> None:
        self.sorted_values: dict[str, np.ndarray] = {}
        self.scale: dict[str, float] = {}
        self.m: dict[str, int] = {}

    def add(self, column: str, values: np.ndarray) -> str:
        """Tries to build the cell. Returns "" if it is judgeable, the reason if not."""
        v = values[np.isfinite(values)]
        if v.size < M_MIN_CELL:
            return "few windows"
        v = np.sort(v, kind="stable")
        qa, qb = np.quantile(v, SCALE_QUANTILES[0]), np.quantile(v, SCALE_QUANTILES[1])
        s = float(qb - qa)
        if s <= 0.0:
            # The reference is constant on 90 windows out of 100: the distance between
            # the two quantiles is zero and the excess has no unit. Declared
            # fallback to the full range.
            s = float(v[-1] - v[0])
        if s <= 0.0:
            # Entirely constant reference. The cell is NOT judgeable.
            # It is not worth zero: giving +infinity to any deviation would make
            # a single bit decide the run, which is exactly the trap of
            # io_write and of the immobility features (contract V10, V18).
            return "constant reference"
        self.sorted_values[column] = v
        self.scale[column] = s
        self.m[column] = int(v.size)
        return ""


def depth(ref: NodeReference, column: str, x: np.ndarray,
          loo: bool) -> np.ndarray:
    """The depth d of each value x inside the clean history of the node.

    d = 0 at the centre of the reference, d = 1 - 1/m at the observed extreme of the reference, d > 1 - 1/m outside the support. Inside the support d is a function of the RANK only, so invariant to any increasing transformation of the metric. Outside, the distance is measured in units of (q95 - q05) OF THE REFERENCE OF THAT NODE, so invariant to affine transformations. The distinction must be declared and not hidden: the rank no longer orders anything as soon as it leaves the support, and without the tail the maximum over 150 nodes would be saturated in every window.

    loo = True is for the points of the REFERENCE: each one is compared with the other m-1 and not with itself. Without this correction the conformal calibration would be in sample, which is forbidden (contract V57).
    """
    v = ref.sorted_values[column]
    m = ref.m[column]
    s = ref.scale[column]
    x = np.asarray(x, dtype=float)
    L = np.searchsorted(v, x, side="left").astype(float)
    R = np.searchsorted(v, x, side="right").astype(float)

    if loo:
        mm = float(m - 1)
        if mm <= 0:
            return np.full(x.shape, np.nan), np.zeros(x.shape, dtype=bool)
        u = (L + 0.5 * np.maximum(R - 1.0 - L, 0.0)) / mm
        single_max = (x == v[-1]) & ((R - L) == 1.0)
        single_min = (x == v[0]) & ((R - L) == 1.0)
        vmax = np.where(single_max, v[-2] if m >= 2 else v[-1], v[-1])
        vmin = np.where(single_min, v[1] if m >= 2 else v[0], v[0])
        core = 1.0 - 1.0 / mm
    else:
        mm = float(m)
        u = (L + 0.5 * (R - L)) / mm
        vmax = np.full(x.shape, v[-1])
        vmin = np.full(x.shape, v[0])
        core = 1.0 - 1.0 / mm

    d = 2.0 * np.abs(u - 0.5)
    above = x > vmax
    below = x < vmin
    d = np.where(above, core + (x - vmax) / s, d)
    d = np.where(below, core + (vmin - x) / s, d)
    alive = np.isfinite(x)
    d = np.where(alive, d, np.nan)
    outside = (above | below) & alive
    return d, outside


def build_state(df_ref: pd.DataFrame, cols: list[str]
                ) -> tuple[dict[str, NodeReference], dict]:
    """The state for all nodes of the reference, plus the census of the cells."""
    state: dict[str, NodeReference] = {}
    reasons: dict[str, int] = {}
    n_cells = 0
    for node, g in df_ref.groupby("node_name", sort=True):
        r = NodeReference()
        for c in cols:
            n_cells += 1
            reason = r.add(c, g[c].to_numpy(dtype=float))
            if reason:
                reasons[reason] = reasons.get(reason, 0) + 1
        if r.sorted_values:
            state[node] = r
    census = {
        "n_ref_nodes": int(df_ref["node_name"].nunique()),
        "n_nodes_with_state": len(state),
        "n_possible_cells": n_cells,
        "n_judgeable_cells": int(sum(len(r.sorted_values) for r in state.values())),
        "discarded_cells": reasons,
    }
    return state, census


#: The two aggregators over the cells of a node in a window.
#:
#: "max" is M7 as designed: the maximum of the depth. It is the choice that
#: ban 6 of the name-free L2 project imposes, measured: changing
#: the operator from maximum to mean, q90, top-k, median or rank is worse in
#: all five cases with p < 1e-5 (ban 6).
#:
#: "share_outside" is M7b, and it exists because of a measurement of M7 itself: with "max" the
#: median score of EVERY node is 0.90-0.98, that is the maximum over the 13-27
#: cells is at its ceiling in the typical window, and the only thing that orders the
#: nodes is how far they go BEYOND the ceiling. That part is measured in units of
#: (q95 - q05) of the node, that is it is governed by 1/node_scale, which is a
#: per-node constant: the node with the narrowest clean history wins. Every
#: per-node constant is a name in disguise (contract V05). "share_outside"
#: removes the scale entirely: it counts HOW MANY of the judgeable cells of the node
#: lie outside their own support, divided by how many there are. No scale, only
#: rank, and it uses the thing that distinguishes a real degradation from a random
#: excursion: a degradation moves many metrics of the same node together.
#: Ties are broken with the mean of the BOUNDED part of the depth,
#: weighted 1e-3: the share changes in steps of at least 1/29 = 0.0345, so a
#: term below 1e-3 never reorders two different shares.
AGGREGATORS = ("max", "share_outside")
TIE_BREAK_WEIGHT = 1e-3


def score(df: pd.DataFrame, cols: list[str],
              state: dict[str, NodeReference], loo: bool,
              aggregator: str = "max") -> pd.DataFrame:
    """From rows (window, node) to scores per row.

    THE AGGREGATION OVER THE CELLS IS THE MAXIMUM, and it is not a free choice: ban 6 of the name-free L2 project says not to change the operator from maximum to mean, q90, top-k, median or rank, all measured worse with p < 1e-5 (pure rank gives 0.292 against a null of 0.229). «What must change is what the maximum is applied TO», and that is exactly what this mechanism does (ban 6).
    """
    out_n: list[str] = []
    out_w: list[int] = []
    out_d: list[float] = []
    out_c: list[int] = []
    out_m: list[str] = []
    for node, g in df.groupby("node_name", sort=True):
        r = state.get(node)
        w = g["window_id"].to_numpy(dtype=np.int64)
        if r is None or not r.sorted_values:
            out_n.extend([node] * len(w))
            out_w.extend(w.tolist())
            out_d.extend([np.nan] * len(w))
            out_c.extend([0] * len(w))
            out_m.extend([""] * len(w))
            continue
        columns = [c for c in cols if c in r.sorted_values]
        D = np.full((len(w), len(columns)), np.nan, dtype=float)
        F = np.zeros((len(w), len(columns)), dtype=bool)
        for j, c in enumerate(columns):
            D[:, j], F[:, j] = depth(r, c, g[c].to_numpy(dtype=float), loo=loo)
        alive = np.isfinite(D)
        n_alive = alive.sum(axis=1)
        with np.errstate(invalid="ignore"):
            which = np.nanargmax(np.where(alive, D, -np.inf), axis=1)
            dmax = np.nanmax(np.where(alive, D, -np.inf), axis=1)
        good = n_alive >= MIN_CELLS_PER_ROW
        if aggregator == "share_outside":
            den = np.maximum(n_alive, 1)
            share = np.sum(F & alive, axis=1) / den
            bounded = np.sum(np.where(alive, np.minimum(D, 1.0), 0.0), axis=1) / den
            dmax = share + TIE_BREAK_WEIGHT * bounded
        dmax = np.where(good, dmax, np.nan)
        out_n.extend([node] * len(w))
        out_w.extend(w.tolist())
        out_d.extend(dmax.tolist())
        out_c.extend(n_alive.tolist())
        out_m.extend([columns[int(q)] if b else ""
                      for q, b in zip(which.tolist(), good.tolist())])
    return pd.DataFrame({"node_name": out_n, "window_id": out_w,
                         "d": out_d, "n_cells": out_c, "metric": out_m})


def window_statistic(rows: pd.DataFrame) -> pd.Series:
    """T(w) = maximum over the judged nodes of the window."""
    v = rows.dropna(subset=["d"])
    if v.empty:
        return pd.Series(dtype=float)
    return v.groupby("window_id")["d"].max()


def conformal_p(t_test: pd.Series, t_ref: np.ndarray) -> pd.Series:
    """p = (1 + #{T_ref >= T}) / (1 + M). With the +1 it is valid under
    exchangeability; the resolution is 1/(M+1) and the gate checks it."""
    r = np.sort(t_ref[np.isfinite(t_ref)])
    M = r.size
    if M == 0:
        return pd.Series(np.nan, index=t_test.index)
    greater = M - np.searchsorted(r, t_test.to_numpy(dtype=float), side="left")
    return pd.Series((1.0 + greater) / (1.0 + M), index=t_test.index)


# ---------------------------------------------------------------------------
# THE VERIFIABLE CONDITION, declared beforehand and checked in the code.
# ---------------------------------------------------------------------------

def gate(diag: dict) -> tuple[str, str]:
    """Returns ("ok", "") or ("failed", reason).

    The five checks, in the order in which they switch each other off. If one does not pass the cell is FAILED and its number is NOT reported as a result.
    """
    if diag["parameters_bound_to_name"] != 0:
        return "failed", "G4 parameters tied to a name"
    if diag["m_ref_windows"] < M_REF_MIN:
        return "failed", (f"G2 resolution: {diag['m_ref_windows']} windows of "
                           f"reference, minimum {M_REF_MIN}")
    if diag["n_judged_nodes"] < MIN_JUDGED_NODES:
        return "failed", (f"G3 only {diag['n_judged_nodes']} judged nodes, "
                           f"minimum {MIN_JUDGED_NODES}")
    if diag["valid_row_share"] < MIN_VALID_ROW_SHARE:
        return "failed", (f"G3 valid rows {diag['valid_row_share']:.3f}, "
                           f"minimum {MIN_VALID_ROW_SHARE:.3f}")
    if not np.isfinite(diag["share_outside_max_A"]):
        return "failed", "G1 regime gate not computable"
    if diag["share_outside_max_A"] > MAX_OUTSIDE_SHARE:
        return "failed", (f"G1 regime: the second half of the reference breaks through the "
                           f"maximum of the first in {diag['share_outside_max_A']:.3f} "
                           f"of the windows, ceiling {MAX_OUTSIDE_SHARE}")
    return "ok", ""


def regime_gate(df_ref: pd.DataFrame, cols: list[str],
                aggregator: str = "max") -> tuple[float, int, int]:
    # `aggregator` is accepted and IGNORED: see the comment further down.
    """G1. The reference is split into first and second half by window_id, the map is
    built on the first and one looks at how many windows of the second
    break through the maximum of the first. Under stationarity the share is
    1/(|A|+1). No labels, only clean data.

    No guard interval between the two halves: the windows are DISJOINT
    by 10 s and on disjoint cells the measured autocorrelation is -0.008
    (memory «Dependence of L3: artefact of the sliding window»).
    The 30-window embargo of the contract sits at the FOLD boundary, which is
    another place.
    """
    w = np.sort(df_ref["window_id"].unique())
    if w.size < 2 * M_MIN_CELL:
        return float("nan"), int(w.size), 0
    cut = w[w.size // 2]
    A = df_ref[df_ref["window_id"] < cut]
    B = df_ref[df_ref["window_id"] >= cut]
    state_A, _ = build_state(A, cols)
    if not state_A:
        return float("nan"), int(A["window_id"].nunique()), int(B["window_id"].nunique())
    # THE GATE ALWAYS USES THE MAXIMUM AGGREGATOR, whatever the one of the
    # mechanism, and the reason was measured: with "share_outside" the
    # window statistic is BOUNDED, the maximum on the first half of the
    # reference saturates, and nothing in the second half can break through it. The
    # two runs the maximum gate rejects (blocco144__04 with 0.793 and
    # blocco151__03 with 0.429) come out at exactly 0.000 with "share_outside": the
    # gate becomes BLIND. Non-stationarity is a property of the
    # DATA, not of the aggregator, so it is always measured the same way.
    pA = score(A, cols, state_A, loo=True, aggregator="max")
    pB = score(B, cols, state_A, loo=False, aggregator="max")
    tA = window_statistic(pA)
    tB = window_statistic(pB)
    if tA.empty or tB.empty:
        return float("nan"), int(tA.size), int(tB.size)
    share = float(np.mean(tB.to_numpy() > float(tA.max())))
    return share, int(tA.size), int(tB.size)


# ---------------------------------------------------------------------------
# ONE RUN, FROM START TO END.
# ---------------------------------------------------------------------------

def run_run(dataset: Path, protocol: str, run: str,
               with_gate_regime: bool = True,
               aggregator: str = "max") -> dict:
    t0 = time.time()
    meta = read_meta(dataset, protocol, run)
    ref_name = session_of(meta, "ref")
    test_name = session_of(meta, "test")
    df_ref, cols = load_session(dataset, ref_name)
    df_test, cols_t = load_session(dataset, test_name)
    cols = [c for c in cols if c in cols_t]

    state, census = build_state(df_ref, cols)
    p_ref = score(df_ref, cols, state, loo=True, aggregator=aggregator)
    p_test = score(df_test, cols, state, loo=False, aggregator=aggregator)
    t_ref = window_statistic(p_ref)
    t_test = window_statistic(p_test)
    p = conformal_p(t_test, t_ref.to_numpy(dtype=float))

    window_s = float(meta.get("window_size_s", 10.0))
    w_test = np.sort(df_test["window_id"].unique())
    # With the edges the origin is the first window before the cut
    anom = (anomalous_windows_by_row(w_test, meta, window_s, w0_of(df_test))
           if df_test.attrs.get("removed_edges") else
           anomalous_windows(w_test, meta, window_s))
    anom_map = dict(zip(w_test.tolist(), anom.tolist()))

    regime_share, nA, nB = (regime_gate(df_ref, cols, aggregator)
                            if with_gate_regime else (float("nan"), 0, 0))

    n_rows = len(p_test)
    diag = {
        "parameters_bound_to_name": 0,
        "m_ref_windows": int(t_ref.size),
        "n_judged_nodes": int(p_test.dropna(subset=["d"])["node_name"].nunique()),
        "valid_row_share": float(np.mean(np.isfinite(p_test["d"].to_numpy()))) if n_rows else 0.0,
        "share_outside_max_A": regime_share,
        "n_windows_A": nA,
        "n_windows_B": nB,
        "resolution_p": 1.0 / (t_ref.size + 1) if t_ref.size else float("nan"),
    }
    outcome, reason = gate(diag)

    target = target_of(meta)
    peers = p_test.dropna(subset=["d"]).groupby("window_id")["node_name"].nunique()
    node_rows = []
    for node, g in p_test.groupby("node_name", sort=True):
        v = g.dropna(subset=["d"])
        row = {
            "protocol": protocol,
            "model": "m7_quantiles" if aggregator == "max" else "m7b_quota",
            "seed": 0,
            "run": run, "fold": fold_of(dataset, run), "node": node,
            "target_name": int(node == target),
            "n_windows": int(g["window_id"].nunique()),
            "n_valid_rows": int(len(v)),
            "median_peers": float(peers.reindex(g["window_id"].unique()).median())
            if len(peers) else np.nan,
        }
        if v.empty:
            row.update({
                "abstained": 1,
                "reason": "no own reference" if node not in state
                          else "no row with enough judgeable cells",
                "score": "", "peak_score": "", "mean_score": "",
                "median_score": "", "score_p95": "", "score_max": "",
                "score_pre": "", "anom_score": "", "delta": "",
                "metric_of_peak": "", "median_cells": 0,
            })
            node_rows.append(row)
            continue
        d = np.sort(v["d"].to_numpy(dtype=float))[::-1]
        peak = float(np.mean(d[:PEAK_WINDOWS]))
        inside = np.array([anom_map.get(int(x), False)
                           for x in v["window_id"].to_numpy()], dtype=bool)
        vv = v["d"].to_numpy(dtype=float)
        pre = float(np.median(vv[~inside])) if (~inside).any() else np.nan
        an_ = float(np.median(vv[inside])) if inside.any() else np.nan
        row.update({
            "abstained": 0, "reason": "",
            "score": peak, "peak_score": peak,
            "mean_score": float(np.mean(vv)),
            "median_score": float(np.median(vv)),
            "score_p95": float(np.quantile(vv, SCORE_QUANTILE)),
            "score_max": float(np.max(vv)),
            "score_pre": pre if np.isfinite(pre) else "",
            "anom_score": an_ if np.isfinite(an_) else "",
            "delta": (an_ - pre) if (np.isfinite(pre) and np.isfinite(an_)) else "",
            "metric_of_peak": str(v.sort_values("d").iloc[-1]["metric"]),
            "median_cells": int(np.median(v["n_cells"].to_numpy())),
        })
        node_rows.append(row)

    node_tab = pd.DataFrame(node_rows)
    model_name = "m7_quantiles" if aggregator == "max" else "m7b_quota"
    win_tab = pd.DataFrame({
        "protocol": protocol, "model": model_name, "seed": 0,
        "run": run, "window_id": t_test.index.to_numpy(),
        "T": t_test.to_numpy(dtype=float),
        "p_conformal": p.to_numpy(dtype=float),
        "window_score": 1.0 - p.to_numpy(dtype=float),
        "anomalous": [int(anom_map.get(int(x), False)) for x in t_test.index],
    })

    judged = node_tab[node_tab["abstained"] == 0]
    t_present = int(target in set(df_test["node_name"].unique()))
    t_judged = int(target in set(judged["node"]))
    ties = rank = np.nan
    if t_judged and len(judged) >= 2:
        s = judged["score"].to_numpy(dtype=float)
        mine = float(judged.loc[judged["target_name"] == 1, "score"].iloc[0])
        above = int(np.sum(s > mine))
        ties = int(np.sum(s == mine))
        rank = above + (ties + 1) / 2.0
    cell = {
        "protocol": protocol, "model": model_name, "seed": 0, "run": run,
        "outcome": outcome, "reason": reason,
        "version": VERSION,
        "fold": fold_of(dataset, run),
        "anomaly": str(meta.get("anomaly_type", "")),
        "target_name": target,
        "present_target": t_present,
        "judged_target": t_judged,
        "reference": ref_name,
        "n_ref_rows": int(len(df_ref)),
        "n_ref_windows": int(df_ref["window_id"].nunique()),
        "n_test_rows": int(len(df_test)),
        "n_test_windows": int(len(t_test)),
        "n_anomalous_windows": int(np.sum(anom)),
        "n_test_nodes": int(df_test["node_name"].nunique()),
        "n_judged_nodes": int(len(judged)),
        "n_abstained_nodes": int(len(node_tab) - len(judged)),
        "target_rank": rank,
        "n_tied": ties,
        "top1": int(rank == 1.0) if np.isfinite(rank) else "",
        "n_columns": len(cols),
        "seconds": round(time.time() - t0, 2),
    }
    cell.update({k: v for k, v in diag.items()})
    cell.update({k: v for k, v in census.items() if k != "discarded_cells"})
    cell["discarded_cells"] = json.dumps(census["discarded_cells"],
                                        sort_keys=True)
    return {"node": node_tab, "windows": win_tab, "cell": cell,
            "node_state": len(state)}


# ---------------------------------------------------------------------------
# MODE dummy_node. STRUCTURAL measurements on the clean data only: no labels,
# no outcome. They serve to justify the choices of the mechanism, not to
# measure its yield.
# ---------------------------------------------------------------------------

def probe(dataset: Path, protocol: str, run: str) -> dict:
    meta = read_meta(dataset, protocol, run)
    df_ref, cols = load_session(dataset, session_of(meta, "ref"))
    state, cens = build_state(df_ref, cols)
    p = score(df_ref, cols, state, loo=True)
    v = p.dropna(subset=["d"])
    typical_core = 1.0 - 1.0 / max(np.median([r.m[c] for r in state.values()
                                              for c in r.sorted_values]) - 1, 1) \
        if state else float("nan")
    outside = v[v["d"] >= typical_core] if np.isfinite(typical_core) else v.iloc[:0]
    per_window = outside.groupby("window_id")["node_name"].nunique()
    n_win = int(v["window_id"].nunique())
    regime_share, nA, nB = regime_gate(df_ref, cols)
    possible = max(cens["n_possible_cells"], 1)
    return {
        "run": run,
        "block": block_of(run),
        "n_columns": len(cols),
        "n_ref_nodes": cens["n_ref_nodes"],
        "n_ref_windows": int(df_ref["window_id"].nunique()),
        "n_nodes_with_state": cens["n_nodes_with_state"],
        "possible_cells": cens["n_possible_cells"],
        "judgeable_cells": cens["n_judgeable_cells"],
        "death_cell_share": round(1.0 - cens["n_judgeable_cells"] / possible, 4),
        "window_few_cells": cens["discarded_cells"].get("few windows", 0),
        "constants_cells": cens["discarded_cells"].get("constant reference", 0),
        "resolution_p": round(1.0 / (n_win + 1), 5) if n_win else float("nan"),
        "valid_row_share": round(float(np.mean(np.isfinite(p["d"].to_numpy()))), 4),
        "nodes_outside_support_per_window": round(float(per_window.mean()), 2)
        if len(per_window) else 0.0,
        "share_windows_with_a_node_outside": round(len(per_window) / n_win, 4)
        if n_win else float("nan"),
        "share_outside_max_A": round(regime_share, 4) if np.isfinite(regime_share) else regime_share,
        "n_windows_A": nA, "n_windows_B": nB,
    }


# ---------------------------------------------------------------------------
# MODE invariance. BIT FOR BIT, not with a tolerance.
# ---------------------------------------------------------------------------

def _fingerprint(tab: pd.DataFrame) -> str:
    """md5 of the bytes of the scores only, sorted by node. The names do not enter
    the fingerprint: what enters is the sorted SET of the scores and their
    correspondence with the node, remapped by the inverse of the renaming."""
    t = tab[["node", "score", "median_score", "score_max",
             "abstained"]].copy()
    t = t.sort_values("node", kind="stable").reset_index(drop=True)
    h = hashlib.md5()
    h.update(np.asarray(t["abstained"], dtype=np.int64).tobytes())
    for c in ("score", "median_score", "score_max"):
        x = pd.to_numeric(t[c], errors="coerce").to_numpy(dtype=np.float64)
        h.update(x.tobytes())
    h.update("\x00".join(t["node"].astype(str)).encode())
    return h.hexdigest()


def invariance(dataset: Path, protocol: str, run: str, seed: int = 0,
               aggregator: str = "max") -> dict:
    global RENAMING
    RENAMING = None
    base = run_run(dataset, protocol, run, with_gate_regime=False,
                      aggregator=aggregator)
    names = sorted(base["node"]["node"].astype(str).unique())
    rng = np.random.default_rng(seed)
    tokens = [f"/n{int(x):012d}" for x in rng.permutation(len(names))]
    forward = dict(zip(names, tokens))
    backward = {v: k for k, v in forward.items()}
    RENAMING = forward
    try:
        alt = run_run(dataset, protocol, run, with_gate_regime=False,
                         aggregator=aggregator)
    finally:
        RENAMING = None
    t = alt["node"].copy()
    t["node"] = t["node"].astype(str).map(backward)
    i1, i2 = _fingerprint(base["node"]), _fingerprint(t)
    comparison = base["node"].merge(t, on="node", suffixes=("_a", "_b"))
    different = 0
    for c in ("score", "median_score", "score_max", "score_p95",
              "abstained", "n_valid_rows"):
        a = pd.to_numeric(comparison[c + "_a"], errors="coerce").to_numpy(dtype=np.float64)
        b = pd.to_numeric(comparison[c + "_b"], errors="coerce").to_numpy(dtype=np.float64)
        different += int(np.sum(~((a == b) | (np.isnan(a) & np.isnan(b)))))
    return {"run": run, "n_nodes": len(names), "n_compared_rows": len(comparison),
            "n_different_cells": different, "md5_before": i1, "md5_after": i2,
            "identical": bool(different == 0 and i1 == i2 and len(comparison) == len(names))}


# ---------------------------------------------------------------------------
# MODE semi. The mechanism is deterministic: it is verified, not declared.
# ---------------------------------------------------------------------------

def seed_check(dataset: Path, protocol: str, run: str,
               aggregator: str = "max") -> dict:
    fingerprints = []
    for s in FROZEN_SEEDS:
        np.random.seed(s)
        r = run_run(dataset, protocol, run, with_gate_regime=False,
                       aggregator=aggregator)
        fingerprints.append(_fingerprint(r["node"]))
    return {"run": run, "seeds": list(FROZEN_SEEDS),
            "distinct_fingerprints": len(set(fingerprints)),
            "deterministic": len(set(fingerprints)) == 1,
            "md5": fingerprints[0]}


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def _print_table(rows: list[dict], columns: list[str]) -> None:
    width = {c: max(len(c), *(len(f"{r.get(c, '')}") for r in rows)) for c in columns}
    print(" | ".join(c.ljust(width[c]) for c in columns))
    print("-|-".join("-" * width[c] for c in columns))
    for r in rows:
        print(" | ".join(f"{r.get(c, '')}".ljust(width[c]) for c in columns))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=("dummy_node", "run", "invariance", "seeds"))
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--protocol", default="P0")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--how-many", type=int, default=0,
                    help="how many runs, 0 = all")
    ap.add_argument("--run", default=None, help="a single run, by name")
    ap.add_argument("--with-sealed", action="store_true",
                    help="EXCLUDED by default: they are the confirmation")
    ap.add_argument("--aggregator", choices=AGGREGATORS, default="max",
                    help="max = M7, share_outside = M7b. See AGGREGATORS.")
    a = ap.parse_args(argv)

    all_runs = ([a.run] if a.run else
                run_list(a.dataset, a.protocol, a.with_sealed))
    if a.how_many:
        all_runs = all_runs[:a.how_many]
    print(f"# {VERSION}  dataset {a.dataset.name}  protocol {a.protocol}  "
          f"{len(all_runs)} runs"
          f"{'  WITH the sealed ones' if a.with_sealed else '  without the six sealed ones'}"
          f"  aggregator {a.aggregator}")

    if a.mode == "dummy_node":
        rows = []
        for r in all_runs:
            try:
                rows.append(probe(a.dataset, a.protocol, r))
            except Exception as e:  # noqa: BLE001
                print(f"# {r}: {type(e).__name__}: {e}", file=sys.stderr)
        if not rows:
            return 1
        t = pd.DataFrame(rows)
        if a.out:
            a.out.mkdir(parents=True, exist_ok=True)
            t.to_csv(a.out / "probe.csv", index=False)
        num = [c for c in t.columns if c not in ("run", "block")]
        print()
        print("# SUMMARY, minimum / median / maximum over", len(t), "runs")
        for c in num:
            x = pd.to_numeric(t[c], errors="coerce").dropna()
            if x.empty:
                continue
            print(f"{c:38s} {x.min():12.4f} {x.median():12.4f} {x.max():12.4f}")
        return 0

    if a.mode == "invariance":
        rows = [invariance(a.dataset, a.protocol, r,
                           aggregator=a.aggregator) for r in all_runs]
        _print_table(rows, ["run", "n_nodes", "n_compared_rows",
                            "n_different_cells", "identical"])
        print()
        for r in rows:
            print(f"# {r['run']}: md5 {r['md5_before']} -> {r['md5_after']}")
        all_same = all(r["identical"] for r in rows)
        print(f"\nRENAMING INVARIANCE: {'IDENTICAL bit for bit' if all_same else 'BROKEN'}"
              f" on {len(rows)} runs")
        return 0 if all_same else 1

    if a.mode == "seeds":
        rows = [seed_check(a.dataset, a.protocol, r,
                           aggregator=a.aggregator) for r in all_runs]
        _print_table(rows, ["run", "distinct_fingerprints", "deterministic", "md5"])
        return 0 if all(r["deterministic"] for r in rows) else 1

    # mode run
    if a.out is None:
        print("--out is required", file=sys.stderr)
        return 2
    a.out.mkdir(parents=True, exist_ok=True)
    nodes, wins, cells = [], [], []
    for i, r in enumerate(all_runs, 1):
        try:
            res = run_run(a.dataset, a.protocol, r,
                             aggregator=a.aggregator)
        except Exception as e:  # noqa: BLE001
            cells.append({"protocol": a.protocol,
                          "model": ("m7_quantiles" if a.aggregator == "max"
                                      else "m7b_quota"),
                          "seed": 0, "run": r, "outcome": "failed",
                          "reason": f"{type(e).__name__}: {e}"})
            print(f"# {i}/{len(all_runs)} {r}: FAILED {type(e).__name__}: {e}",
                  file=sys.stderr)
            continue
        c = res["cell"]
        if c["outcome"] != "ok":
            # FAILED cell: the scores do NOT enter node_scores.csv, or
            # someone would read them as a result.
            cells.append(c)
            print(f"# {i}/{len(all_runs)} {r}: FAILED  {c['reason']}")
            continue
        nodes.append(res["node"])
        wins.append(res["windows"])
        cells.append(c)
        print(f"# {i}/{len(all_runs)} {r}: ok  judged nodes "
              f"{c['n_judged_nodes']}/{c['n_test_nodes']}  target rank "
              f"{c['target_rank']}  {c['seconds']} s")
    if nodes:
        pd.concat(nodes, ignore_index=True).to_csv(a.out / "node_scores.csv",
                                                   index=False)
        pd.concat(wins, ignore_index=True).to_csv(a.out / "windows.csv", index=False)
    pd.DataFrame(cells).to_csv(a.out / "cells.csv", index=False)
    ok = sum(1 for c in cells if c["outcome"] == "ok")
    print(f"\n# cells ok {ok}/{len(cells)}, failed {len(cells) - ok}")
    print(f"# written to {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
