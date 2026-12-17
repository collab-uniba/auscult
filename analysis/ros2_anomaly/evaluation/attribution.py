"""Attribution: the «who» next to the «when».

The yardstick (event_metrics.py) says whether and when a model catches a fault; here we ask which node it points at in the window of the alarm, and compare it with the true culprit of the run and with four floors computed in the SAME window, so that only the «who» changes. Nothing of event_metrics.py is touched: read, segments, calibrate, alarms, onsets, judge, false_alarms_per_hour, sham_catch are imported and the correction for chance is redone with the same formula (event_metrics.evaluate_cell, the "expected_catches_per_chance" lines).

What is here:
- culprits(run, dataset): the culprit set from the manifest and from the pid of the CSV of the run (section 2);
- attribute(npz, run, K): catch, attributed catch at K by name and by process, rank (section 3);
- the floors of section 4 and the attributed sham catch, inside the rows of attribute and of table;
- saturation_attributor(...): section 5, 30 windows, Theil-Sen, half-and-half thresholds;
- table(npz_folder, dataset): a CSV per model and run with all the columns.

For the pilot with a drawn target, in columns of their own (the other columns and the summary do not change):
- `constant_node` can be passed to evaluate, attribute and table (default /move_group), and it is written in a column;
- the model on the clean data computed on EVERY run (caught or not), with the ranks of the culprit process in the two orders of ties: `clean_rank_*` with the culprit FIRST (binding) and `clean_rank_*_after` alongside; `rise` (culprit judged on the clean data and outside the first 5) and `pilot_success` = att_proc_K5 and rise;
- the runs of the pilot blocks (PILOT_BLOCKS by number, PILOT_SEEDS by block seed) are refused in Cell, so in attribute and table; only the pilot reader opens them, with pilot_reading=True.

The npz of a cell may additionally hold `nodes` (strings, never object) and `node_score` (float32, rows aligned with run and window_id, columns with nodes, NaN where the node is absent); if they are missing the cell does not attribute and what remains is the «when», the floors that do not need the model and the saturation attributor.

Two ways to calibrate the threshold, the catch stays the one of event_metrics.judge:
- "E12" (default): the single yardstick of the final launch (ros2_anomaly/bench/s_E12_single_meter.py), one boot left out at a time, all the runs of the file judged (pool and judged runs);
- "meter": event_metrics.evaluate_cell, threshold on the clean data of the pool, only the judged runs judged.

The column names of the output CSV and the string values written in it ("outside_graph", "shadow", "dummy_node", ...) are an interface.

Usage:
  python -m ros2_anomaly.evaluation.attribution --dataset C1_sim --npz <folder or file.npz ...> --out attribution.csv
"""
import argparse
import json
import math
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from ros2_anomaly.config import RAW_ARCHIVE_DIR, RUNS_DIR
from ros2_anomaly.evaluation import event_metrics as meter
from ros2_anomaly.orchestration.launch import perimeter

# ---------------------------------------------------------------- constants of the rule (not to be touched)
OUT_OF_GRAPH = "outside_graph"             # right answer of the *_shadow saturation runs (sections 2 and 5)
NOT_ATTRIBUTED = "not_attributed"
NO_GROWTH = "absent_growth"               # the machine does not grow in the 30 windows: nothing to explain
KAPPA = (1, 5)                               # K = 5 main measure, K = 1 alongside (section 3)
MAIN_K = 5
CONSTANT_NODE = "/move_group"                # floor 1 of section 4
BLIND_PRIOR_SEED = 20261104                  # The draw of the ties of the blind prior, per run
SAT_WINDOWS = 30                             # section 5: the 30 windows (5 minutes) ending with the alarm
SAT_FIRST_SHARE = 0.5                        # no process explains at least half of the growth ...
SAT_UNEXPLAINED = 0.5                        # ... and the unexplained part is at least half: out of the graph
# sat_correct, the answer of the saturation attributor that the judgements read: right when the process it ranks first
# is the culprit process, as the paper defines it (sat_att_proc_K1). Up to version 1.2.0 of the analysis it was the
# culprit node among the first five (sat_att_node_K5). The pre-registered test of the randomly drawn targets keeps its
# own top-five criterion (MAIN_K in pilot_success and rise).
SAT_CORRECT_K = 1

# The logical cores are read from provenance_pre.json (host.cpu_cores_logical) of the run, then from
# cohabitation.json (logical_cores). Fallback only if neither is there, with the values read in the provenance
# files: simulation 20 (block 120), TIAGo 16 (block 143, NOT 8), TIAGo Pro 24 (block 199).
FALLBACK_CORES = {"simulation": 20, "tiago": 16, "tiago_pro": 24}

# The sealed test stays closed: no CSV of these blocks is opened without the verified seal. The list comes from
# the perimeter (sealed, test of the split and reserved, by number over all the machines; the strata to extract
# count as sealed). The pilot does NOT enter: PILOT_BLOCKS below stays apart.
SEALED_BLOCKS = set(perimeter.numbers(("sealed", "division_test", "reserved"), allow_to_extract=True))
# OPEN_SEALED opens nothing by itself: only the verified seal opens (perimeter.verified_seal,
# SEAL_LAUNCH). Left at True without a seal it stops the process.
OPEN_SEALED = False


def sealed_open():
    """True only with the verified seal of the test (SEAL.json with the sha256 of fixed_selection and of the
    perimeter)."""
    if perimeter.verified_seal():
        return True
    if OPEN_SEALED:
        raise SystemExit("OPEN_SEALED without a verified seal: the sealed runs are opened only with the seal")
    return False

# The pilot with a drawn target: its runs are read only by the pilot reader
# (orchestration/launch/pilot_reader.py). A block belongs to the pilot by number (a fixed list, the BC blocks are
# added when recorded) or by the block seed of the pre-registration (block_master_seed of position_plan.tsv). A
# single source: fold_assignment.py and the pilot reader import it from here. They are NOT sealed: run_csv opens
# them, Cell and table refuse them.
PILOT_BLOCKS = frozenset({222, 228, 229, 233, 234, 235, 236})   # 233-236: BC seeds 3003, 3004, 3001, 3005
PILOT_SEEDS = frozenset({2001, 2003, 2027, 3001, 3003, 3004, 3005})
_BLOCK_SEED = {}

CSV_COLUMNS = ("window_id", "node_name", "pid", "cpu_pct_mean", "rss_mb_mean",
               "global_cpu_pct", "global_ram_avail_mb", "global_ram_pct")


# ---------------------------------------------------------------- dataset, manifest, CSV
_MAN, _CSV, _BOOT = {}, {}, {}


def _folder(dataset):
    return meter.dataset_dir(str(dataset))


def _manifest(dataset):
    c = _folder(dataset)
    if c not in _MAN:
        _MAN[c] = json.loads((c / "manifest.json").read_text())
    return _MAN[c]


def _manifest_row(run, dataset):
    mr = _manifest(dataset)["runs"].get(run)
    if mr is None:
        raise SystemExit(f"run {run} not in the manifest of {_folder(dataset)}")
    return mr


def block(run):
    m = re.search(r"block(\d+)", run)
    return int(m.group(1)) if m else None


def is_sealed(run):
    sealed = set(SEALED_BLOCKS)
    # sealed.json of the launch, derived from the perimeter (perimeter.py sealed-json --write)
    f = RUNS_DIR / "sealed.json"
    if f.exists():
        for c in json.loads(f.read_text())["configurations"].values():
            sealed |= {int(b.replace("block", "")) for b in c["blocks"]}
    return block(run) in sealed


def block_seed(run, dataset):
    """block_master_seed from the position_plan.tsv of the folder of the block, reached from the origin of the
    __test session in the manifest (no search in the archive). None if it is not there. Cached per block."""
    name = run.partition("__")[0]
    key = (str(_folder(dataset)), name)
    if key not in _BLOCK_SEED:
        seed = None
        man = _manifest(dataset)
        mr = man.get("runs", {}).get(run) or {}
        o = (man.get("sessions", {}).get(mr.get("test_session", ""), {}) or {}).get("origin")
        f = Path(o).parent / "position_plan.tsv" if o else None
        if f is not None and f.is_file():
            m = re.search(r"block_master_seed=(\d+)", f.read_text().partition("\n")[0])
            seed = int(m.group(1)) if m else None
        _BLOCK_SEED[key] = seed
    return _BLOCK_SEED[key]


def pilot(run, dataset):
    """True if the run belongs to a block of the pilot, by number or by block seed."""
    return block(run) in PILOT_BLOCKS or block_seed(run, dataset) in PILOT_SEEDS


def run_csv(run, dataset):
    """The rows of the __test of the run (only the needed columns), cached for the whole table."""
    key = (_folder(dataset), run)
    if key not in _CSV:
        if is_sealed(run) and not sealed_open():
            raise SystemExit(f"{run}: sealed block, the CSV is not opened without the verified seal")
        mr = _manifest_row(run, dataset)
        f = _folder(dataset) / "sessions" / mr["test_session"] / "aggregated_000.csv"
        header = pd.read_csv(f, nrows=0).columns
        d = pd.read_csv(f, usecols=[c for c in CSV_COLUMNS if c in header])
        d["node_name"] = d["node_name"].astype(str)
        _CSV[key] = d
    return _CSV[key]


def boots(dataset):
    """run -> boot, from folds.json (the same source as measurement_bench.load, used by E12)."""
    c = _folder(dataset)
    if c not in _BOOT:
        folds = json.loads((c / "folds.json").read_text())
        _BOOT[c] = {r: boot for boot, rs in folds.items() for r in rs}
    return _BOOT[c]


def logical_cores(run, dataset):
    """(number of logical cores, source). First the provenance of the run, then cohabitation.json, then the fallback."""
    man = _manifest(dataset)
    mr = _manifest_row(run, dataset)
    bl, _, run_folder = run.partition("__")
    root = Path(man.get("source", str(RAW_ARCHIVE_DIR)))
    machine = mr.get("machine", "")
    candidates = sorted((root / machine).glob(f"*/{bl}/{run_folder}")) + \
        sorted((root / "_staging").glob(f"{bl}/{run_folder}"))
    for d in candidates:
        p = d / "provenance_pre.json"
        if p.exists():
            n = (json.loads(p.read_text()).get("host") or {}).get("cpu_cores_logical")
            if n:
                return int(n), str(p)
    for d in candidates:
        p = d / "cohabitation.json"
        if p.exists():
            n = json.loads(p.read_text()).get("logical_cores")
            if n:
                return int(n), str(p)
    if machine in FALLBACK_CORES:
        return FALLBACK_CORES[machine], f"fallback for {machine} (provenance and cohabitation missing)"
    raise SystemExit(f"{run}: unknown logical cores for machine {machine!r}")


# ---------------------------------------------------------------- section 2: the true culprit
def culprits(run, dataset):
    """The culprit set of the run.

    None for the sham run (a control, no culprit); OUT_OF_GRAPH for the *_shadow saturations; otherwise a dict with `names` (the target with the CSV name and, for a probe corr_broken_link, its companion: the rule «equal, or equal plus underscore» of build_dataset.sonda_della_run), `process` (all the nodes that in the same window have the pid of one of the names: never by substring, /play_motion2_executor/_move_group_node is another process), `pid`, `present` (the target has rows in the __test)."""
    mr = _manifest_row(run, dataset)
    fault_type = mr["anomaly_type"]
    if mr.get("sham"):
        return None
    if fault_type.endswith("_shadow"):
        return OUT_OF_GRAPH
    b = "/" + str(mr["target_name"]).lstrip("/")      # the manifest writes the probes without the slash
    real_node = bool(mr.get("target_is_stack_node"))
    d = run_csv(run, dataset)
    in_csv = set(d["node_name"].unique())
    if fault_type == "corr_broken_link" and not real_node:
        # the probe pair: corr_link and its sink, two processes, both culprits
        names = {n for n in in_csv if n == b or n.startswith(b + "_")} | {b}
    else:
        names = {b}
    keys = d.loc[d["node_name"].isin(names), ["window_id", "pid"]].dropna().drop_duplicates()
    same = d.merge(keys, on=["window_id", "pid"])
    process = frozenset(set(same["node_name"]) | names)
    arm = ("shadow" if fault_type.endswith("_shadow") else "saturation" if fault_type in meter.SATURATION
           else "stack_node" if real_node else "dummy_node")
    return dict(run=run, type=fault_type, target_name=b, arm=arm, names=frozenset(names), process=process,
                pid=tuple(sorted(int(p) for p in keys["pid"].unique())), present=b in in_csv,
                first_window_id=int(mr.get("first_window_id", 0)))


# ---------------------------------------------------------------- ranks
def rank(v, node_names, culprit_set, culprit_first=False):
    """(rank, live nodes) of the best node of the set in row v. Live = finite score. On ties the culprit goes
    after: rank = 1 + non-culprit nodes with score >= that of the best culprit. NaN if no culprit is judged
    in this row. With `culprit_first` (the rise of the pilot) on ties the culprit goes first: rank = 1 +
    non-culprit nodes with score > that of the best culprit."""
    v = np.asarray(v, float)
    live = np.isfinite(v)
    inside = np.array([n in culprit_set for n in node_names], bool)
    n = int(live.sum())
    if not (live & inside).any():
        return np.nan, n
    best = v[live & inside].max()
    above = (v > best) if culprit_first else (v >= best)
    return 1 + int((live & ~inside & above).sum()), n


def normalised_rank(r, n):
    return (r - 1) / (n - 1) if np.isfinite(r) and n > 1 else np.nan


def chance_expectation(n, f, K):
    """Exact probability that K nodes taken at random among n contain at least one of the f culprits."""
    if n <= 0 or f <= 0:
        return 0.0
    K = min(K, n)
    return 1.0 - math.comb(n - f, K) / math.comb(n, K)


# ---------------------------------------------------------------- the window of the alarm
def alarm_row(r, rule, theta, k):
    """Index in the segment of the first row of the first episode that counts as a catch, or None.

    event_metrics.judge does not return the row: its condition is redone with its functions and its tolerance, and we check that catch and delay come back identical to judge."""
    if not np.isfinite(theta):
        i = None
    else:
        st = meter.onsets(meter.alarms(r, rule, theta, k), rule)
        inside = [i for i in st if r["t1"][i] > r["a"] and r["t0"][i] <= r["b"] + meter.CATCH_TOLERANCE]
        i = int(inside[0]) if inside else None
    p, x = meter.judge(r, rule, theta, k)
    if p != (i is not None) or (p and not np.isclose(x, r["t1"][i] - r["a"])):
        raise AssertionError(f"{r['run']}: alarm row different from event_metrics.judge")
    return i


def sham_row(r, rule, theta, k, duration):
    """First row of the episode that catches the fake fault of the clean stretch (condition of event_metrics.sham_catch)."""
    if not np.isfinite(theta) or not r["clean"].any():
        return None
    st = meter.onsets(meter.alarms(r, rule, theta, k), rule)
    a = r["t0"][r["clean"]].min()
    inside = [i for i in st if r["clean"][i] and r["t0"][i] <= a + duration + meter.CATCH_TOLERANCE]
    return int(inside[0]) if inside else None


def window_id_of(r, i):
    """window_id of the npz for row i of the segment: t1 = (w + 1) * 10 whatever the step (event_metrics.segments)."""
    return int(round(r["t1"][i] / meter.WINDOW_S)) - 1


# ---------------------------------------------------------------- section 5: the saturation attributor
def theil_sen(y, x=None):
    """Theil-Sen slope: median of the slopes between all pairs of finite points (as
    scipy.stats.theilslopes). NaN with fewer than two points."""
    y = np.asarray(y, float)
    x = np.arange(len(y), dtype=float) if x is None else np.asarray(x, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(y) < 2:
        return np.nan
    i, j = np.triu_indices(len(y), 1)
    dx = x[j] - x[i]
    m = dx != 0
    return float(np.median((y[j] - y[i])[m] / dx[m])) if m.any() else np.nan


def saturation_attributor(d, w_csv, n_cores, K=KAPPA, culprit=None):
    """Section 5 on a session CSV `d` (columns of CSV_COLUMNS), alarm in the raw window `w_csv`
    (window_id of the npz + first_window_id).

    Machine: Theil-Sen of global_cpu_pct and of minus global_ram_avail_mb over the 30 windows ending with the alarm; the resource is the one with the largest relative slope (CPU: percentage points / 100; memory: MB / total RAM, the total RAM from avail / (1 - global_ram_pct / 100)). Processes: unique pid, psutil of the owner row (the other rows are NaN), CPU = cpu_pct_mean / logical cores, memory = rss_mb_mean. Share = process slope / machine slope; unexplained = 1 - sum of the positive shares; out of the graph if the share of the first < 0.5 and the unexplained part >= 0.5, otherwise the first process. `culprit`: the dict of culprits(), for the rank; OUT_OF_GRAPH for the shadow run."""
    windows = np.arange(w_csv - SAT_WINDOWS + 1, w_csv + 1)
    x = d[d["window_id"].isin(windows)]
    out = dict(window_sat=int(x["window_id"].nunique()), sat_n_core=n_cores)
    if x.empty:
        return dict(out, response_sat=None)
    glob = x.groupby("window_id")[["global_cpu_pct", "global_ram_avail_mb", "global_ram_pct"]].median()
    glob = glob.reindex(windows)
    slope_cpu = theil_sen(glob["global_cpu_pct"].to_numpy(), windows)
    slope_mem = theil_sen(-glob["global_ram_avail_mb"].to_numpy(), windows)
    ram_total = float(np.nanmedian(glob["global_ram_avail_mb"] / (1.0 - glob["global_ram_pct"] / 100.0)))
    rel = {"cpu": slope_cpu / 100.0, "mem": slope_mem / ram_total if ram_total > 0 else np.nan}
    rel = {r: (v if np.isfinite(v) else -np.inf) for r, v in rel.items()}
    resource = max(rel, key=rel.get)
    out.update(sat_pend_cpu=slope_cpu, sat_pend_mem_mb=slope_mem, total_ram_sat_mb=ram_total,
               sat_rel_cpu=rel["cpu"], sat_rel_mem=rel["mem"], resource_sat=resource)
    machine_slope = slope_cpu if resource == "cpu" else slope_mem
    column = "cpu_pct_mean" if resource == "cpu" else "rss_mb_mean"
    proc = (x.dropna(subset=[column, "pid"]).groupby(["pid", "window_id"])[column].max()
            .unstack("window_id").reindex(columns=windows))
    if resource == "cpu":
        proc = proc / n_cores
    slopes = {int(p): theil_sen(proc.loc[p].to_numpy(), windows) for p in proc.index}
    nodes_of = x.dropna(subset=["pid"]).groupby("pid")["node_name"].agg(lambda s: sorted(set(s)))
    if not (np.isfinite(machine_slope) and machine_slope > 0):
        return dict(out, response_sat=NO_GROWTH, first_share_sat=np.nan, sat_not_explained=np.nan)
    share = {p: (v / machine_slope if np.isfinite(v) else np.nan) for p, v in slopes.items()}
    order = sorted((p for p in share if np.isfinite(share[p])), key=lambda p: -share[p])
    first = order[0] if order else None
    q1 = share[first] if first is not None else 0.0
    unexplained = 1.0 - sum(q for q in share.values() if np.isfinite(q) and q > 0)
    outside = q1 < SAT_FIRST_SHARE and unexplained >= SAT_UNEXPLAINED
    out.update(first_share_sat=q1, sat_not_explained=unexplained,
               sat_pid_first=first, first_node_sat=" ".join(nodes_of.get(first, [])) if first else "",
               response_sat=OUT_OF_GRAPH if outside else "process",
               top_sat=" ".join(f"{p}:{share[p]:.3f}" for p in order[:5]))
    # the nodes inherit the share of their process; the rank of the culprit, after on ties
    if isinstance(culprit, dict):
        node_names, v = [], []
        for p in order:
            for n in nodes_of.get(p, []):
                node_names.append(n)
                v.append(share[p])
        r_node, _ = rank(v, node_names, culprit["process"])
        culprit_pids = set(culprit["pid"])
        inside_p = [p in culprit_pids for p in order]
        vq = np.array([share[p] for p in order])
        r_proc = (1 + int(((~np.array(inside_p, bool)) & (vq >= vq[inside_p].max())).sum())
                  if any(inside_p) else np.nan)
        out.update(node_rank_sat=r_node, sat_rank_proc=r_proc)
        for kk in K:
            out[f"sat_att_node_K{kk}"] = bool(not outside and np.isfinite(r_node) and r_node <= kk)
            out[f"sat_att_proc_K{kk}"] = bool(not outside and np.isfinite(r_proc) and r_proc <= kk)
        out["sat_correct"] = out[f"sat_att_proc_K{SAT_CORRECT_K}"] if SAT_CORRECT_K in K else np.nan
    elif culprit == OUT_OF_GRAPH:
        out["sat_correct"] = bool(outside)
    return out


def saturation(run, dataset, w_npz, K=KAPPA):
    """The saturation attributor on a run of the dataset, alarm in the window_id of the npz `w_npz`."""
    cul = culprits(run, dataset)
    mr = _manifest_row(run, dataset)
    n_cores, source = logical_cores(run, dataset)
    w_csv = int(w_npz) + int(mr.get("first_window_id", 0))
    out = saturation_attributor(run_csv(run, dataset), w_csv, n_cores, K, cul)
    out["sat_source_core"] = source
    return out


# ---------------------------------------------------------------- section 4: the CPU floor
def cpu_floor(run, dataset, w_npz, cul, K=KAPPA):
    """The process that uses the most CPU in the window of the alarm (raw window = w + first_window_id):
    rank of the culprit process among the pids with cpu_pct_mean, and by name among the owner rows."""
    mr = _manifest_row(run, dataset)
    d = run_csv(run, dataset)
    x = d[(d["window_id"] == int(w_npz) + int(mr.get("first_window_id", 0)))].dropna(subset=["cpu_pct_mean"])
    out = dict(n_proc_cpu=int(x["pid"].nunique()))
    pp = x.groupby("pid")["cpu_pct_mean"].max()
    # per process: the «labels» are true/false (the pid belongs to the culprit), the culprit is the set {True}
    r_proc, _ = rank(pp.to_numpy(), [p in set(cul["pid"]) for p in pp.index], {True})
    r_name, _ = rank(x["cpu_pct_mean"].to_numpy(), list(x["node_name"]), cul["names"])
    out.update(pav_cpu_rank_proc=r_proc, pav_cpu_rank_name=r_name)
    for kk in K:
        out[f"pav_cpu_proc_K{kk}"] = bool(np.isfinite(r_proc) and r_proc <= kk)
        out[f"pav_cpu_name_K{kk}"] = bool(np.isfinite(r_name) and r_name <= kk)
    return out


# ---------------------------------------------------------------- one cell
class Cell:
    """A score file with the thresholds of the yardstick and the node score matrix aligned with the segments."""

    def __init__(self, f, dataset=None, mode="E12", pilot_reading=False):
        self.f = Path(f)
        self.d, self.info = meter.read(self.f)
        self.dataset = dataset if dataset is not None else self.info["dataset"]
        if Path(str(self.info["dataset"])).name != _folder(self.dataset).name:
            raise SystemExit(f"{self.f}: the file belongs to {self.info['dataset']}, not to {self.dataset}")
        self.mode = mode
        self.man = _manifest(self.dataset)["runs"]
        # the pilot is read only by the pilot reader, with its registry
        if not pilot_reading:
            inside = sorted({str(r) for r in np.unique(self.d["run"]) if pilot(str(r), self.dataset)})
            if inside:
                raise SystemExit(f"{self.f}: {len(inside)} runs of blocks of the pilot ({inside[:3]}): they are read "
                                 "only by the pilot reader")
        with np.load(self.f, allow_pickle=False) as z:
            if "nodes" in z.files and "node_score" in z.files:
                self.nodes = [str(n) for n in z["nodes"]]
                self.M = z["node_score"].astype(float)
                if self.M.shape != (len(self.d["run"]), len(self.nodes)):
                    raise SystemExit(f"{self.f}: node_score {self.M.shape} for {len(self.d['run'])} rows "
                                     f"and {len(self.nodes)} nodes")
            else:
                self.nodes, self.M = None, None
        self.attribution = (NOT_ATTRIBUTED if self.M is None
                            else str(self.info.get("attribution", "node")))
        self.index = {(str(r), str(o), int(w)): i for i, (r, o, w) in
                      enumerate(zip(self.d["run"], self.d["role"], self.d["window_id"]))}
        self.segs = meter.segments(self.d, self.info, self.man)
        self.rules = ("G",) if any(s["G"] is not None for s in self.segs) else meter.RULES
        self._calibrations = {}

    # the npz rows of a segment, in the order (and with the filter) of event_metrics.segments
    def rows(self, r):
        role = r["role"] + ("_baseline" if r["base"] else "")
        return np.array([self.index[(r["run"], role, window_id_of(r, i))] for i in range(len(r["t1"]))])

    def calibrations(self, rule, point_value):
        """{run: (theta, k, lam)} of the judged runs, the clean stretches for the sham catch {run: [seg]}, and
        the median duration of the fake fault. Same steps as event_metrics.evaluate_cell or as E12."""
        key = (rule, point_value)
        if key in self._calibrations:
            return self._calibrations[key]
        test = [r for r in self.segs if not r["base"]]
        judged, shams = {}, {}
        if self.mode == "meter":
            def pick(role):
                everything = [r for r in self.segs if r["role"] == role]
                bases = [r for r in everything if r["base"]]
                t = [r for r in everything if not r["base"]]
                pre = [r for r in t if r["clean"].any()]
                return t, (pre if pre else bases)
            pool_test, pool_clean = pick("calibration_pool")
            judged_test, judged_clean = pick("judged")
            pool_all = pool_test + [r for r in pool_clean if r["base"]]
            duration = float(np.median([r["b"] - r["a"] for r in pool_test + judged_test]))
            v = np.concatenate([r["s"][r["clean"]] for r in pool_all])
            v = v[np.isfinite(v)]
            k = float(np.quantile(np.log1p(np.maximum(v, 0)), meter.QUANTILE_K_CU)) if v.size else 0.0
            th = meter.calibrate(pool_all, rule, k, point_value)
            lam = meter.false_alarms_per_hour(pool_all, rule, th, k) if np.isfinite(th) else 0.0
            lam = lam if np.isfinite(lam) else 0.0
            for r in judged_test:
                judged[r["run"]] = (r, th, k, lam)
            for r in judged_clean:
                shams.setdefault(r["run"], []).append((r, th, k))
        else:
            boot = boots(self.dataset)
            clean = [r for r in test if r["clean"].any()]
            duration = float(np.median([r["b"] - r["a"] for r in test]))
            for a in sorted({boot[r["run"]] for r in test}):
                inside = [r for r in clean if boot[r["run"]] != a]
                v = np.concatenate([r["s"][r["clean"]] for r in inside])
                v = v[np.isfinite(v)]
                k = float(np.quantile(np.log1p(np.maximum(v, 0)), meter.QUANTILE_K_CU)) if v.size else 0.0
                th = meter.calibrate(inside, rule, k, point_value)
                lam = meter.false_alarms_per_hour(inside, rule, th, k) if np.isfinite(th) else 0.0
                lam = lam if np.isfinite(lam) else 0.0
                for r in test:
                    if boot[r["run"]] == a:
                        judged[r["run"]] = (r, th, k, lam)
                        if r["clean"].any():
                            shams.setdefault(r["run"], []).append((r, th, k))
        self._calibrations[key] = (judged, shams, duration)
        return self._calibrations[key]

    # ------------------------------------------------------------ the row of a run
    def evaluate(self, run, rule="S", point_value=1.0, K=KAPPA, saturation_mode=None, constant_node=CONSTANT_NODE,
                 blind_prior=None):
        """`blind_prior` = the declared list of the probe nodes (None: no column, and the other outputs do not change by a
        byte); with the list, the columns pav_blind_prior_* next to the constant node
        (blind_prior_floor)."""
        if self.man.get(run, {}).get("sham"):
            # the sham run is a control without culprit, and event_metrics.segments skips it: no catch to attribute
            return dict(run=run, type=self.man[run]["anomaly_type"], rule=rule, point_value=point_value,
                        attribution=self.attribution, arm="sham", catch=None)
        judged, shams, duration = self.calibrations(rule, point_value)
        if run not in judged:
            raise SystemExit(f"{self.f}: run {run} not judged in mode {self.mode}")
        r, th, k, lam = judged[run]
        mr = self.man[run]
        cul = culprits(run, self.dataset)
        i = alarm_row(r, rule, th, k)
        chance = 1.0 - np.exp(-lam * (r["b"] - r["a"] + meter.CATCH_TOLERANCE) / 3600.0)
        row = dict(run=run, type=r["type"], fault_class=r["fault_class"], role=r["role"], rule=rule, point_value=point_value,
                   threshold=th, attribution=self.attribution, catch=i is not None,
                   delay_s=(r["t1"][i] - r["a"]) if i is not None else np.nan, chance=chance,
                   first_window_id=int(mr.get("first_window_id", 0)), constant_node=constant_node)
        if cul is None:
            return dict(row, arm="sham")
        if cul == OUT_OF_GRAPH:
            row.update(arm="shadow", target_name=OUT_OF_GRAPH, name_culprits="", culprits_proc="")
        else:
            row.update(arm=cul["arm"], target_name=cul["target_name"], present_target=cul["present"],
                       name_culprits=" ".join(sorted(cul["names"])),
                       culprits_proc=" ".join(sorted(cul["process"])),
                       pid_culprit=" ".join(map(str, cul["pid"])))
        M = self.M[self.rows(r)] if self.M is not None else None
        w = window_id_of(r, i) if i is not None else None
        row.update(alarm_window=w, window_csv=(w + row["first_window_id"]) if w is not None else None)

        # how many live nodes: in the window of the alarm; without a catch the median over the rows of the
        # catch interval (t1 > a and t0 <= b + 30); without node scores, the nodes of the CSV in that window
        interval = (r["t1"] > r["a"]) & (r["t0"] <= r["b"] + meter.CATCH_TOLERANCE)
        if M is not None:
            live = np.isfinite(M).sum(axis=1)
            n_live = int(live[i]) if i is not None else (float(np.median(live[interval]))
                                                         if interval.any() else np.nan)
        else:
            d = run_csv(run, self.dataset)
            wc = (np.array([window_id_of(r, j) for j in range(len(r["t1"]))]) + row["first_window_id"])
            count = d.groupby("window_id")["node_name"].nunique()
            per_row = count.reindex(wc).to_numpy(float)
            n_live = (float(per_row[i]) if i is not None else
                      float(np.nanmedian(per_row[interval])) if interval.any() else np.nan)
        row["n_alive"] = n_live
        for kk in K:
            row[f"chance_att_K{kk}"] = chance * min(kk, n_live) / n_live if n_live and n_live > 0 else np.nan
        # Exact attributed chance (rule, section 8 point 6): the probability that a node of the culprit
        # process (or with the culprit name) falls among the first K at random, with f live culprit nodes
        # out of n. This is subtracted, not K/n, because a process with more nodes is more likely to come out.
        if isinstance(cul, dict) and M is not None and n_live == n_live and n_live > 0:
            fin = np.isfinite(M)
            m_proc = np.array([x in cul["process"] for x in self.nodes])
            m_name = np.array([x in cul["names"] for x in self.nodes])
            fp, fn = (fin & m_proc).sum(axis=1), (fin & m_name).sum(axis=1)
            if i is not None:
                f_proc, f_name = int(fp[i]), int(fn[i])
            elif interval.any():
                f_proc, f_name = int(round(np.median(fp[interval]))), int(round(np.median(fn[interval])))
            else:
                f_proc = f_name = 0
            nn = int(round(n_live))
            for kk in K:
                row[f"chance_att_proc_K{kk}"] = chance * chance_expectation(nn, f_proc, kk)
                row[f"chance_att_name_K{kk}"] = chance * chance_expectation(nn, f_name, kk)
        else:
            for kk in K:
                row[f"chance_att_proc_K{kk}"] = row[f"chance_att_K{kk}"] if isinstance(cul, dict) else 0.0
                row[f"chance_att_name_K{kk}"] = row[f"chance_att_K{kk}"] if isinstance(cul, dict) else 0.0

        # the model: attributed catch, rank, the top five
        if M is not None and i is not None:
            v = M[i]
            if isinstance(cul, dict):
                rn, n = rank(v, self.nodes, cul["names"])
                rp, _ = rank(v, self.nodes, cul["process"])
                row.update(judged_culprit=bool(np.isfinite(rp)), name_rank=rn, rank_proc=rp,
                           name_norm_rank=normalised_rank(rn, n), rank_norm_proc=normalised_rank(rp, n))
                for kk in K:
                    row[f"att_name_K{kk}"] = bool(np.isfinite(rn) and rn <= kk)
                    row[f"att_proc_K{kk}"] = bool(np.isfinite(rp) and rp <= kk)
            else:
                # shadow run: pointing at a node is an error
                for kk in K:
                    row[f"att_name_K{kk}"] = row[f"att_proc_K{kk}"] = False
            vv = np.where(np.isfinite(v), v, -np.inf)
            o = [j for j in np.argsort(-vv, kind="stable")[:5] if np.isfinite(v[j])]
            row["top5"] = " ".join(self.nodes[j] for j in o)
        elif M is not None:
            for kk in K:
                row[f"att_name_K{kk}"] = row[f"att_proc_K{kk}"] = False

        # the floors, in the same window of the alarm; without a catch the attributed catch of the floor is 0.
        # On the shadow run every floor points at a node, so it is always wrong
        if cul == OUT_OF_GRAPH:
            row.update(pav_constant_name=False, pav_constant_proc=False)
        if isinstance(cul, dict):
            constant_name = constant_node in cul["names"]
            constant_proc = constant_node in cul["process"]
            row.update(pav_constant_name=bool(i is not None and constant_name),
                       pav_constant_proc=bool(i is not None and constant_proc))
            if i is not None:
                if M is not None:
                    live_i = [n for n, x in zip(self.nodes, M[i]) if np.isfinite(x)]
                else:
                    d = run_csv(run, self.dataset)
                    live_i = list(d.loc[d["window_id"] == row["window_csv"], "node_name"].unique())
                n = len(live_i)
                f_name = sum(x in cul["names"] for x in live_i)
                f_proc = sum(x in cul["process"] for x in live_i)
                for kk in K:
                    row[f"pav_chance_K{kk}"] = min(kk, n) / n if n else np.nan
                    row[f"pav_chance_name_K{kk}"] = chance_expectation(n, f_name, kk)
                    row[f"pav_chance_proc_K{kk}"] = chance_expectation(n, f_proc, kk)
                row.update(cpu_floor(run, self.dataset, w, cul, K))
                if M is not None:
                    row.update(self.clean_floor(r, M, cul, K))
            else:
                for kk in K:
                    for c in ("pav_chance", "pav_chance_name", "pav_chance_proc", "pav_cpu_proc", "pav_cpu_name"):
                        row[f"{c}_K{kk}"] = 0.0 if c.startswith("pav_chance") else False
                    if M is not None:
                        row[f"pav_clean_name_K{kk}"] = row[f"pav_clean_proc_K{kk}"] = False
            # the rise of the pilot: the model on the clean data on EVERY run, in its own columns; the pav_pulito_*
            # above stay those of the rule (0 without a catch), and the summary does not change
            if M is not None:
                row.update(self.rise(r, M, cul))
                rp = row.get("rank_proc", np.nan) if i is not None else np.nan
                row["pilot_success"] = bool(np.isfinite(rp) and rp <= MAIN_K and row["rise"])
            else:
                row["pilot_success"] = False

        if blind_prior is not None and cul is not None:
            row.update(self.blind_prior_floor(run, i, M, cul, row.get("window_csv"), blind_prior))

        # the attributed sham catch: in the first row of the episode that catches the fake fault, is the
        # culprit of the run (the same as the real fault) the first node?
        stretches = shams.get(run, [])
        row["sham_segments"] = len(stretches)
        row["catch_sham"] = 0
        for kk in K:
            row[f"sham_att_name_K{kk}"] = row[f"sham_att_proc_K{kk}"] = 0
        for rf, thf, kf in stretches:
            j = sham_row(rf, rule, thf, kf, duration)
            if j is None:
                continue
            row["catch_sham"] += 1
            if M is not None and isinstance(cul, dict):
                vf = self.M[self.rows(rf)][j]
                rn, _ = rank(vf, self.nodes, cul["names"])
                rp, _ = rank(vf, self.nodes, cul["process"])
                for kk in K:
                    row[f"sham_att_name_K{kk}"] += int(np.isfinite(rn) and rn <= kk)
                    row[f"sham_att_proc_K{kk}"] += int(np.isfinite(rp) and rp <= kk)
        if M is None or not isinstance(cul, dict):
            for kk in K:
                row[f"sham_att_name_K{kk}"] = row[f"sham_att_proc_K{kk}"] = np.nan

        # the saturation attributor: ONLY on the saturation runs (rule, section 8 point 10); on the other
        # runs a model that does not attribute counts zero attributed catches
        use_sat = saturation_mode if saturation_mode is not None else (r["type"] in meter.SATURATION)
        if use_sat and i is not None:
            row.update(saturation(run, self.dataset, w, K))
        return row

    def blind_prior_floor(self, run, i, M, cul, csv_window, probes):
        """The blind prior of the catalogue (row 31; floors.blind_prior_floor): in the window of the alarm it points at one
        of the declared probes that is live, without looking at the telemetry; no live probe: it abstains (it counts
        as not caught). Ties: a draw with the seed BLIND_PRIOR_SEED and the crc32 of the run name (it does not
        depend on the order). The list is not read from the judged run. On the shadow run it points at a node, so it
        is always wrong."""
        import zlib                                              # noqa: PLC0415
        out = dict(pav_blind_prior_name=False, pav_blind_prior_proc=False, pav_blind_prior_node="",
                   pav_blind_prior_abstained=None)
        if i is None:
            return out
        if M is not None:
            live_i = [n for n, x in zip(self.nodes, M[i]) if np.isfinite(x)]
        else:
            d = run_csv(run, self.dataset)
            live_i = list(d.loc[d["window_id"] == csv_window, "node_name"].unique())
        probes = set(probes)
        present = sorted(n for n in set(live_i) if n in probes)
        out["pav_blind_prior_abstained"] = not present
        if not present:
            return out
        rng = np.random.default_rng([BLIND_PRIOR_SEED, zlib.crc32(str(run).encode())])
        chosen = present[int(rng.integers(len(present)))]
        out["pav_blind_prior_node"] = chosen
        if isinstance(cul, dict):
            out["pav_blind_prior_name"] = chosen in cul["names"]
            out["pav_blind_prior_proc"] = chosen in cul["process"]
        return out

    def clean_floor(self, r, M, cul, K):
        """The first K nodes of the median of the model's node scores on the clean stretch of the same run.
        If the out-of-sample clean stretch is empty (Slow Drift pool) all the rows of the __test that end
        before the fault are used, even in sample, and this is written down."""
        P, source = self.clean_rows(r, M)
        out = dict(pav_clean_rows=len(P), pav_clean_from=source)
        if not len(P):
            for kk in K:
                out[f"pav_clean_name_K{kk}"] = out[f"pav_clean_proc_K{kk}"] = False
            return out
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)       # nodes never live in the clean data: NaN median
            med = np.nanmedian(P, axis=0)
        rn, _ = rank(med, self.nodes, cul["names"])
        rp, _ = rank(med, self.nodes, cul["process"])
        out.update(pav_clean_rank_name=rn, pav_clean_rank_proc=rp)
        for kk in K:
            out[f"pav_clean_name_K{kk}"] = bool(np.isfinite(rn) and rn <= kk)
            out[f"pav_clean_proc_K{kk}"] = bool(np.isfinite(rp) and rp <= kk)
        return out

    def clean_rows(self, r, M):
        """(rows of the node scores on the clean stretch of the run, where from): the out-of-sample clean stretch,
        or if it is empty the rows of the __test that end before the fault, in sample (rule, section 8 point 8)."""
        P = M[r["clean"]]
        if len(P):
            return P, "clean"
        sel = (self.d["run"] == r["run"]) & (self.d["role"] == r["role"])
        w = self.d["window_id"][sel].astype(int)
        return self.M[np.where(sel)[0][(w + 1) * meter.WINDOW_S <= r["a"]]], "before the fault, in sample"

    def rise(self, r, M, cul):
        """The rise of the pilot, on every run caught or not: the culprit process is NOT among the first 5 in the
        median of the node scores of the clean stretch of the same run. On ties the culprit goes FIRST (binding);
        with the culprit after, it is reported alongside. A culprit without a score on the clean data (NaN median,
        or empty clean stretch): no rise, that is a failure."""
        P, source = self.clean_rows(r, M)
        out = dict(row_clean=len(P), clean_from=source)
        if not len(P):
            med = np.full(len(self.nodes), np.nan)
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)   # nodes never live in the clean data: NaN median
                med = np.nanmedian(P, axis=0)
        rn, n = rank(med, self.nodes, cul["names"], culprit_first=True)
        rp, _ = rank(med, self.nodes, cul["process"], culprit_first=True)
        rn_d, _ = rank(med, self.nodes, cul["names"])
        rp_d, _ = rank(med, self.nodes, cul["process"])
        vv = np.where(np.isfinite(med), med, -np.inf)
        o = [j for j in np.argsort(-vv, kind="stable")[:5] if np.isfinite(med[j])]
        judged = bool(np.isfinite(rp))
        out.update(alive_clean=n, judged_culprit_clean=judged,
                   clean_rank_proc=rp, name_rank_clean=rn, clean_rank_proc_after=rp_d,
                   clean_rank_name_after=rn_d, top5_clean=" ".join(self.nodes[j] for j in o),
                   rise=bool(judged and rp > MAIN_K),
                   rise_after=bool(judged and rp_d > MAIN_K))
        return out


_CELLS = {}


def _cell(npz, dataset=None, mode="E12"):
    key = (str(Path(npz).resolve()), str(dataset), mode)
    if key not in _CELLS:
        _CELLS[key] = Cell(npz, dataset, mode)
    return _CELLS[key]


# ---------------------------------------------------------------- section 3: attribute
def attribute(npz, run, K=KAPPA, rule="S", point_value=1.0, dataset=None, mode="E12", constant_node=CONSTANT_NODE):
    """For one run of a score file: catch, window of the alarm, attributed catch at K by process and by name
    (on ties the culprit after), rank and normalised rank, the floors and the attributed sham catch. Without
    `nodes` and `node_score` in the file: attribution = «not_attributes», the model columns are missing
    and the saturation attributor is there. `constant_node`: the node of the constant floor (default
    /move_group; in the pilot with a drawn target it is reported per target)."""
    return _cell(npz, dataset, mode).evaluate(run, rule, point_value, K, constant_node=constant_node)


# ---------------------------------------------------------------- section 6: the table
def table(npz_folder, dataset, out=None, mode="E12", K=KAPPA, constant_node=CONSTANT_NODE):
    """One CSV per model and run: one row per file, rule, point and judged run. `npz_folder` is a folder
    (all the .npz) or a list of files. Sealed runs are skipped and counted."""
    if isinstance(npz_folder, (list, tuple)):
        files = [Path(f) for f in npz_folder]
    else:
        files = sorted(Path(npz_folder).glob("*.npz"))
    rows, skipped = [], set()
    for f in files:
        c = Cell(f, dataset, mode)
        base = {kk: c.info.get(kk) for kk in ("signature", "arm", "model", "protocol", "seed")}
        base.update(file=str(f), dataset=_folder(dataset).name, mode=mode,
                    node_reduction=c.info.get("node_reduction", c.info.get("as_attribution")))
        for rule in c.rules:
            for point_value in meter.OPERATING_POINTS:
                judged, _, _ = c.calibrations(rule, point_value)
                for run in sorted(judged):
                    if is_sealed(run) and not sealed_open():
                        skipped.add(run)
                        continue
                    rows.append(dict(base, **c.evaluate(run, rule, point_value, K, constant_node=constant_node)))
        if mode == "meter":
            check_against_meter(f, c, rows)
    df = pd.DataFrame(rows)
    if skipped:
        print(f"skipped {len(skipped)} sealed runs", file=sys.stderr)
    if out is not None:
        df.to_csv(out, index=False)
    return df


def check_against_meter(f, c, rows):
    """In metro mode the catches must come back as those of event_metrics.evaluate_cell, rule by rule."""
    cells, _ = meter.evaluate_cell(f, {})
    ours = pd.DataFrame([x for x in rows if x["file"] == str(f)])
    for cc in cells:
        if "rule" not in cc:
            continue
        sel = ours[(ours.rule == cc["rule"]) & (ours.point_value == cc["point_value"])]
        if int(sel.catch.sum()) != int(cc["catches"]) or not np.isclose(sel.chance.sum(), cc["expected_catches_per_chance"]):
            raise AssertionError(f"{f} {cc['rule']} {cc['point_value']}: catches {sel.catch.sum()} against "
                                 f"{cc['catches']} of event_metrics.evaluate_cell")


def summary(df, K=KAPPA):
    """Per cell (file, rule, point) and class: catches, attributed catches and chance, beyond chance."""
    g = df[df.arm != "sham"].groupby(["file", "model", "rule", "point_value", "fault_class"], dropna=False)
    cols = {"run": ("run", "size"), "catches": ("catch", "sum"), "chance": ("chance", "sum")}
    for kk in K:
        for c in (f"att_proc_K{kk}", f"att_name_K{kk}", f"chance_att_K{kk}", f"chance_att_proc_K{kk}",
                  f"chance_att_name_K{kk}", f"pav_chance_K{kk}",
                  f"pav_cpu_proc_K{kk}", f"pav_clean_proc_K{kk}", f"sham_att_proc_K{kk}"):
            if c in df:
                cols[c] = (c, "sum")
    cols["pav_constant_proc"] = ("pav_constant_proc", "sum")
    cols["sham_segments"] = ("sham_segments", "sum")
    cols["catch_sham"] = ("catch_sham", "sum")
    s = g.agg(**{k: v for k, v in cols.items() if v[0] in df}).reset_index()
    s["catches_beyond_chance"] = s.catches - s.chance
    for kk in K:
        if f"att_proc_K{kk}" in s:
            s[f"att_proc_K{kk}_beyond_chance"] = s[f"att_proc_K{kk}"] - s[f"chance_att_proc_K{kk}"]
        if f"att_name_K{kk}" in s:
            s[f"att_name_K{kk}_beyond_chance"] = s[f"att_name_K{kk}"] - s[f"chance_att_name_K{kk}"]
    return s


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--npz", nargs="+", required=True, help="a folder or some .npz files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", dest="mode", default="E12", choices=("E12", "meter"))
    a = ap.parse_args(argv)
    src = a.npz[0] if len(a.npz) == 1 and Path(a.npz[0]).is_dir() else a.npz
    df = table(src, a.dataset, a.out, a.mode)
    summary(df).to_csv(Path(a.out).with_name(Path(a.out).stem + "_per_cell.csv"), index=False)
    print(f"{len(df)} rows in {a.out}")


if __name__ == "__main__":
    sys.exit(main())
