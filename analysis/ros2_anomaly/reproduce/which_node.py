"""Which node the detectors name at an alarm, on the development boots.

The tables of the paper count a fault as caught when, at the first alarm inside the fault, a node of the process of the
injected node is among the nodes the detector ranks first (the culprit rank limit of ``evaluation.culprit_rank``). This
stage reads, in the window of every such alarm, which node the detector actually puts first, and sets beside it the
exact random expectation and the node controls of the paper:

- the place of the injected node in the ranking of the detector (a tie counts against it), the probability that it is
  first when ties are broken at random, the nodes alive, the exact random value of the injected node first (injected
  nodes alive over nodes alive) and of the process criterion (``attribution.chance_expectation``);
- the node controls, in the same window: always /move_group; a live dummy node (abstaining when none is alive); a random
  node; the process with most processor time; the detector itself on the clean windows of the same run; and the target
  prior, which names the dummy node when one is alive and otherwise /move_group (for the Slow Drift, otherwise outside
  the graph);
- for the Slow Drift detectors that name no node, and for the shadow saturations, the answer of the shared attributor
  of the saturations, recomputed on the session rows with its node ranking;
- on the clean windows before the onset, how often the injected node (dummy node or /move_group) is first and among the
  nodes within the limit, against chance, and the false episodes per clean hour of the runs with a live dummy node
  against those that target a node of the stack.

Inputs: the per-recording judgement of each row (columns of ``evaluation.episodes.RECORDING_COLUMNS``), its bench file
(``alarms.bench``), the truth of the development runs (``read_truth``) and the rows of the __test session of every
fault run, from the launch datasets built from the deposit (``session_rows``). Nothing here reads a held-out boot.

The per-catch tables (``catches``, ``clean_before_onset``) are reduced by ``aggregate`` to the tables of the numbers:
per row, machine and point (``per_row``), the areas (``areas``), per target (``per_target``), the clean windows before
the onset (``before_onset_alarms``, ``before_onset_ranking``) and the place of /move_group in its process
(``move_group_in_process``). ``first_node`` and ``process_first`` give the counts of the first-node criterion
(the culprit process ranked first), and ``node_table_development`` the development row of the node table of the paper.
"""
from __future__ import annotations

import json
import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd
from scipy.stats import beta, chi2

from ros2_anomaly.alarms.bench import read_bench_file
from ros2_anomaly.evaluation import culprit_rank
from ros2_anomaly.evaluation.area import MACHINES, harmonic_mean
from ros2_anomaly.evaluation.attribution import (SAT_FIRST_SHARE, SAT_UNEXPLAINED, SAT_WINDOWS, chance_expectation,
                                                 rank, theil_sen)
from ros2_anomaly.evaluation.episodes import per_machine
from ros2_anomaly.evaluation.operating_points import POINT_LABELS

# ---------------------------------------------------------------------------------------------------- constants
MOVE_GROUP = "/move_group"
OUT_OF_GRAPH = "out_of_graph"
ALL = "all"
# the dummy nodes of the recordings: the nodes of the probe arm and of the visible saturations
DUMMY_NODES = frozenset({"/corr_cpumsg", "/corr_link", "/corr_link_sink", "/corr_probe", "/corr_pubratio", "/corr_thrleak",
                         "/creep_probe", "/perception_logic", "/slow_processor"})
# logical cores of the machines, the fallback of the shared attributor of the saturations
FALLBACK_CORES = {"tiago": 16, "tiago_pro": 24, "simulation": 20}
SESSION_COLUMNS = ("window_id", "node_name", "pid", "cpu_pct_mean", "rss_mb_mean", "global_cpu_pct", "global_ram_avail_mb",
                   "global_ram_pct")
# the targets of a fault and the arms of a recording, in the order the tables are written
TARGETS = ("other_node", "dummy_node", "outside_ros", "move_group")
ARMS = ("dummy_node", "stack", "outside_ros", "long_clean")
RATIO_ARM = "ratio_dummy_over_stack"
CONTROLS = ("always_move_group", "live_dummy_node", "target_prior", "random_node", "most_processor_time",
            "method_clean_windows")
FIRST, PROCESS = "injected_node_first", "caught"
FAULT_CLASSES = ("step", "broken_correlation", "slow_drift")
BOTTOM = -1e18


@dataclass(frozen=True)
class Row:
    """A row of the which-node tables: an entry of a shortlist or a comparison row, with its paper names."""
    row: str
    fault_class: str
    role: str                  # entry, best_simple, best_control, positional_oracle
    position: str              # 1-5 or N for an entry of a shortlist, empty for a comparison row
    model: str
    config: str
    configuration: str         # the public name of the detector configuration


ROWS = (
    Row("S1", "step", "entry", "1", "Ridge regression", "cost given work; top-5 nodes", "ridge_cost_on_work_top5"),
    Row("S2", "step", "entry", "2", "Ridge regression", "cost given work; max node", "ridge_cost_on_work_max"),
    Row("S3", "step", "entry", "3", "Peer comparison", "shrunk regression on peer median, narrow", "peer_median_shrunk_regression_narrow"),
    Row("S4", "step", "entry", "4", "Mahalanobis distance", "per node, Ledoit-Wolf", "mahalanobis_node_ledoit_wolf"),
    Row("S5", "step", "entry", "5", "Peer comparison", "series minus peer median, narrow", "peer_median_difference_narrow"),
    Row("SN", "step", "entry", "N", "Empirical quantile depth", "share of cells outside the reference range", "name_free_quantile_depth_share_outside"),
    Row("Sc1", "step", "best_simple", "", "Mahalanobis distance", "per node, plain", "mahalanobis_node_plain"),
    Row("Sc2", "step", "best_control", "", "Deep SVDD", "per node; untrained; max node", "deep_svdd_node_untrained_max"),
    Row("Sc3", "step", "positional_oracle", "", "Positional oracle", "fault positions of the training runs", "positional_oracle"),
    Row("B1", "broken_correlation", "entry", "1", "Topic-graph relations", "flow and in-node pairs, moving level", "topic_graph_relations"),
    Row("B2", "broken_correlation", "entry", "2", "Learned column pairs", "recent-past residual, tail evidence", "learned_column_pairs"),
    Row("B3", "broken_correlation", "entry", "3", "PCA", "per node, two-stage fusion", "pca_node_two_stage"),
    Row("B4", "broken_correlation", "entry", "4", "Gradient-boosted trees", "supervised, rows of (node, window)", "gradient_boosted_trees"),
    Row("B5", "broken_correlation", "entry", "5", "Autoencoder", "dense, fitted on the reference of the run", "dense_autoencoder"),
    Row("BN", "broken_correlation", "entry", "N", "Empirical quantile depth", "per cell of a node, max", "name_free_quantile_depth_max"),
    Row("Bc1", "broken_correlation", "best_simple", "", "Mahalanobis distance", "per node, plain", "mahalanobis_node_plain"),
    Row("Bc2", "broken_correlation", "best_control", "", "Steadiness", "expanding against rolling s.d.", "steadiness"),
    Row("Bc3", "broken_correlation", "positional_oracle", "", "Positional oracle", "fault positions of the training runs", "positional_oracle"),
    Row("D1", "slow_drift", "entry", "1", "Time to exhaustion", "Theil-Sen extrapolation, machine CPU and memory", "time_to_exhaustion"),
    Row("D2", "slow_drift", "entry", "2", "Gradient-boosted trees", "supervised, rows of (node, window)", "gradient_boosted_trees"),
    Row("D3", "slow_drift", "entry", "3", "Robust z-score", "machine CPU and free memory (margin)", "robust_zscore_machine_margin"),
    Row("D4", "slow_drift", "entry", "4", "Theil-Sen slope", "30 windows, CPU", "theil_sen_slope_cpu"),
    Row("D5", "slow_drift", "entry", "5", "Voting ensemble", "band, z-score, POT, adaptive window", "voting_ensemble"),
    Row("DN", "slow_drift", "entry", "N", "Masked autoencoder", "one network shared by all nodes", "name_free_masked_autoencoder_shared"),
    Row("Dc1", "slow_drift", "best_simple", "", "z-score", "per series, count beyond k", "zscore"),
    Row("Dc2", "slow_drift", "best_control", "", "Positional oracle", "fault positions of the training runs", "positional_oracle"),
)
ROW = {r.row: r for r in ROWS}


# ---------------------------------------------------------------------------------------------------- inputs
def session_rows(dataset: Path, run: str) -> pd.DataFrame:
    """The rows of the __test session of a run of a launch dataset, with the columns the stage reads: the measured columns
    as float32, window_id and pid as integers, node_name categorical (as the launch reader keeps them)."""
    dataset = Path(dataset)
    entry = json.loads((dataset / "manifest.json").read_text())["runs"][run]
    f = dataset / "sessions" / entry["test_session"] / "aggregated_000.csv"
    d = pd.read_csv(f, usecols=list(SESSION_COLUMNS), low_memory=False)[list(SESSION_COLUMNS)]
    for c in SESSION_COLUMNS:
        if c == "node_name":
            continue
        d[c] = pd.to_numeric(d[c], errors="raise")
        if c not in ("window_id", "pid"):
            d[c] = d[c].astype(np.float32)
    d["node_name"] = d["node_name"].astype("category")
    return d


def read_truth(path: Path) -> dict:
    """{run: truth} of the development fault runs: run_type, arm (probe, stack_node, saturation, shadow),
    injected_nodes, culprit_process (the nodes of the process of the injected nodes) and first_window_id."""
    doc = json.loads(Path(path).read_text())
    return {run: dict(v, injected_nodes=list(v["injected_nodes"]), culprit_process=list(v["culprit_process"]))
            for run, v in doc.items()}


def read_judgement(path: Path, entry: str | None = None) -> pd.DataFrame:
    """The per-recording judgement of a row (one row per repetition and recording); `entry` keeps the rows of one entry
    when the file holds several."""
    R = pd.read_csv(path, dtype={"entry": str, "machine": str}, float_precision="round_trip")
    R = R.rename(columns={f"false_episodes_{p}": f"episodes_{p}" for p in POINT_LABELS})   # as the step stage writes them
    if entry is not None:
        R = R[R.entry == entry].copy()
    if R.entry.nunique() != 1:
        raise ValueError(f"{path}: {R.entry.nunique()} entries")
    for p in POINT_LABELS:
        for c in (f"caught_{p}", f"right_node_{p}"):
            if c in R.columns:
                R[c] = R[c].map(lambda v: (str(v) == "True") if isinstance(v, str) else (bool(v) if v == v else False))
    for c in ("event", "long_clean"):
        R[c] = R[c].map(lambda v: (str(v) == "True") if isinstance(v, str) else bool(v))
    return R.reset_index(drop=True)


def target_of(truth: dict | None) -> str | None:
    """The target group of a fault: dummy_node (probe and visible saturation), move_group, other_node, outside_ros
    (shadow saturation); None for a run without a fault."""
    if truth is None:
        return None
    if truth["arm"] == "shadow":
        return "outside_ros"
    if truth["arm"] in ("probe", "saturation"):
        return "dummy_node"
    return "move_group" if list(truth["injected_nodes"]) == [MOVE_GROUP] else "other_node"


# ---------------------------------------------------------------------------------------------------- ranks
def pessimistic_rank(v, culprit) -> float:
    """1 plus the alive nodes outside the culprit mask with a score at least that of the best alive culprit node; NaN
    when no culprit node is alive (the rank of the attribution rule)."""
    v = np.asarray(v, float)
    names = np.arange(len(v))
    r, _ = rank(v, names, set(names[np.asarray(culprit, bool)].tolist()))
    return float(r)


def among_first(v, culprit, k: int) -> float:
    """Exact probability that a culprit node is among the first k when ties are broken at random. v: scores (NaN = not
    alive); culprit: mask. With all scores equal it is 1 - C(n - q, k) / C(n, k)."""
    v = np.asarray(v, float)
    alive = np.isfinite(v)
    c = np.asarray(culprit, bool) & alive
    if not c.any():
        return 0.0
    best = v[c].max()
    others = alive & ~np.asarray(culprit, bool)
    above = int((others & (v > best)).sum())
    tied = int((others & (v == best)).sum())
    culprit_tied = int((c & (v == best)).sum())
    r = k - above
    if r <= 0:
        return 0.0
    if r > tied:
        return 1.0
    return 1.0 - math.comb(tied, r) / math.comb(tied + culprit_tied, r)


def saturation_ranking(d: pd.DataFrame, w_csv: int, n_cores: int, process: set, limit: int) -> dict:
    """The shared attributor of the saturations (Section V-D) on the session rows, in the 30 windows ending with the
    alarm, with the ranking of the nodes: every node takes the share of the growth of its process. Returns the answer,
    whether it names the culprit process within the limit and first, the rank of the culprit process and the
    probability of the culprit first with ties broken at random."""
    windows = np.arange(w_csv - SAT_WINDOWS + 1, w_csv + 1)
    x = d[d["window_id"].isin(windows)]
    out = dict(windows=int(x["window_id"].nunique()))
    if x.empty:
        return dict(out, answer=None, within_limit=False, first=False, node_rank=np.nan)
    glob = x.groupby("window_id")[["global_cpu_pct", "global_ram_avail_mb", "global_ram_pct"]].median().reindex(windows)
    slope_cpu = theil_sen(glob["global_cpu_pct"].to_numpy(), windows)
    slope_mem = theil_sen(-glob["global_ram_avail_mb"].to_numpy(), windows)
    ram_total = float(np.nanmedian(glob["global_ram_avail_mb"] / (1.0 - glob["global_ram_pct"] / 100.0)))
    rel = {"cpu": slope_cpu / 100.0, "mem": slope_mem / ram_total if ram_total > 0 else np.nan}
    rel = {r: (v if np.isfinite(v) else -np.inf) for r, v in rel.items()}
    resource = max(rel, key=rel.get)
    machine_slope = slope_cpu if resource == "cpu" else slope_mem
    column = "cpu_pct_mean" if resource == "cpu" else "rss_mb_mean"
    proc = (x.dropna(subset=[column, "pid"]).groupby(["pid", "window_id"])[column].max().unstack("window_id")
            .reindex(columns=windows))
    if resource == "cpu":
        proc = proc / n_cores
    slopes = {int(p): theil_sen(proc.loc[p].to_numpy(), windows) for p in proc.index}
    nodes_of = x.dropna(subset=["pid"]).groupby("pid")["node_name"].agg(lambda s: sorted(set(s)))
    if not (np.isfinite(machine_slope) and machine_slope > 0):
        return dict(out, answer="no_growth", within_limit=False, first=False, node_rank=np.nan)
    share = {p: (v / machine_slope if np.isfinite(v) else np.nan) for p, v in slopes.items()}
    order = sorted((p for p in share if np.isfinite(share[p])), key=lambda p: -share[p])
    first = order[0] if order else None
    q1 = share[first] if first is not None else 0.0
    unexplained = 1.0 - sum(q for q in share.values() if np.isfinite(q) and q > 0)
    outside = q1 < SAT_FIRST_SHARE and unexplained >= SAT_UNEXPLAINED
    out.update(answer=OUT_OF_GRAPH if outside else "process", outside=bool(outside))
    names, v = [], []
    for p in order:
        for n in nodes_of.get(p, []):
            names.append(n)
            v.append(share[p])
    v = np.array(v, float)
    inside = np.array([n in process for n in names], bool)
    rn = pessimistic_rank(v, inside) if len(v) else np.nan
    out.update(node_rank=rn, within_limit=bool(not outside and np.isfinite(rn) and rn <= limit),
               first=bool(not outside and np.isfinite(rn) and rn <= 1),
               first_random_ties=(0.0 if outside else among_first(v, inside, 1)) if len(v) else 0.0)
    return out


# ---------------------------------------------------------------------------------------------------- per catch
def _views(doc: dict) -> dict:
    m = {}
    for (rep, _k), v in doc["views"].items():
        for key in v["judged"]:
            run = str(doc["recordings"][key]["run"])
            if (rep, run) in m:
                raise ValueError(f"run {run} judged twice in repetition {rep}")
            m[(rep, run)] = key
    return m


def _node_scores(rec: dict, slow_drift: bool):
    """The node scores and the rank of the culprit process the judge reads: raw for the Slow Drift, rebased otherwise."""
    if slow_drift:
        return rec.get("node_scores"), rec.get("rank_raw")
    M = rec["node_scores"] if rec.get("node_scores_rebased") is None else rec["node_scores_rebased"]
    return M, rec.get("rank_rebased")


def _cpu_of_nodes(x, U):
    """The value of the processor control for every node: cpu_pct_mean of its process (the owner row, the largest over
    the rows of the pid) in the window; nodes without a value go to the bottom but stay candidates."""
    if x is None or not len(x):
        return np.full(len(U), BOTTOM)
    pc = x.dropna(subset=["cpu_pct_mean", "pid"]).groupby("pid")["cpu_pct_mean"].max().to_dict()
    pid_of = {n: p for n, p in zip(x.node_name, x.pid) if p == p}
    v = np.array([pc.get(pid_of.get(n), np.nan) for n in U], float)
    v[~np.isfinite(v)] = BOTTOM
    return v


def _clean_median(M, clean):
    if M is None or not clean.any():
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.nanmedian(M[clean].astype(float), axis=0)


def _with_bottom(v, culprit):
    """For the controls that rank by a value: the nodes outside the culprit without a value go to the bottom, a culprit
    without a value stays unranked (not attributed)."""
    v = np.asarray(v, float).copy()
    v[~np.isfinite(v) & ~culprit] = BOTTOM
    return v


class _Sessions:
    """The session rows of the fault runs, kept in memory with their windows."""

    def __init__(self, reader: Callable[[str, str], pd.DataFrame]):
        self.reader = reader
        self.kept = {}

    def __call__(self, run, machine):
        k = (run, machine)
        if k not in self.kept:
            d = self.reader(run, machine)[list(SESSION_COLUMNS)].copy()
            self.kept[k] = (d, {w: g for w, g in d.groupby("window_id")})
        return self.kept[k]


def _one_catch(rec, truth, i, slow_drift, attributes, M, rk, med, sessions, limit):
    machine, run = rec["machine"], str(rec["run"])
    target = target_of(truth)
    shadow = target == "outside_ros"
    injected, process = set(truth["injected_nodes"]), set(truth["culprit_process"])
    w_csv = int(rec["window"][i]) + int(truth["first_window_id"])
    d, per_window = sessions(run, machine)
    x = per_window.get(w_csv)
    o = dict(bench_window=int(rec["window"][i]), session_rows=0 if x is None else len(x))
    if M is not None:
        xs = M[i].astype(float)
        alive = np.isfinite(xs)
        U = [rec["nodes"][j] for j in np.flatnonzero(alive)]
        xu = xs[alive]
    else:
        U = sorted(set(x.node_name)) if x is not None else []
        xu, alive = None, None
    n = len(U)
    mn = np.array([u in injected for u in U], bool)
    mp = np.array([u in process for u in U], bool)
    o.update(alive_nodes=n, process_alive=int(mp.sum()), injected_alive=int(mn.sum()))
    # ------------------------------------------------ the detector
    sat = None
    if slow_drift and rec.get("saturation_right") is not None:
        sat = bool(rec["saturation_right"][i])
    if slow_drift and (shadow or not attributes):
        o["right_node_recomputed"] = sat
        if shadow:
            o.update(caught_recomputed=sat, injected_node_first=sat, injected_node_first_random_ties=float(sat),
                     process_rank=np.nan, node_rank=np.nan)
        else:
            a = saturation_ranking(d, w_csv, FALLBACK_CORES[machine], process, limit)
            o.update(caught_recomputed=bool(a["within_limit"]), injected_node_first=bool(a["first"]),
                     injected_node_first_random_ties=float(a.get("first_random_ties", float(a["first"]))),
                     process_rank=a.get("node_rank", np.nan), node_rank=a.get("node_rank", np.nan),
                     attributor_agrees=bool(a["within_limit"]) == sat, attributor_answer=str(a.get("answer")))
    elif xu is None:
        o.update(right_node_recomputed=False, caught_recomputed=False, injected_node_first=False,
                 injected_node_first_random_ties=0.0, process_rank=np.nan, node_rank=np.nan)
    else:
        rp = pessimistic_rank(xu, mp)
        rn = pessimistic_rank(xu, mn)
        o.update(right_node_recomputed=bool(np.isfinite(rp) and rp <= limit), process_rank=rp, node_rank=rn,
                 caught_recomputed=bool(np.isfinite(rp) and rp <= limit), injected_node_first=bool(np.isfinite(rn) and rn <= 1),
                 injected_node_first_random_ties=among_first(xu, mn, 1),
                 process_rank_bench=float(rk[i]) if rk is not None else np.nan)
        if target == "move_group" and MOVE_GROUP in U:
            j = U.index(MOVE_GROUP)
            o["move_group_place_in_process"] = int((xu[mp] >= xu[j]).sum())
            o["move_group_process_nodes"] = int(mp.sum())
    # ------------------------------------------------ exact random values
    o["caught_random_node"] = 0.0 if shadow else chance_expectation(n, int(mp.sum()), limit)
    o["injected_node_first_random_node"] = 0.0 if (shadow or n == 0) else float(mn.sum()) / n
    # ------------------------------------------------ the node controls and the target prior
    o["always_move_group_injected_node_first"] = float((MOVE_GROUP in injected) and not shadow)
    o["always_move_group_caught"] = float((MOVE_GROUP in process) and not shadow)
    dummies = [u for u in U if u in DUMMY_NODES]
    if dummies and not shadow:
        o["live_dummy_node_injected_node_first"] = sum(u in injected for u in dummies) / len(dummies)
        o["live_dummy_node_caught"] = sum(u in process for u in dummies) / len(dummies)
    else:
        o["live_dummy_node_injected_node_first"] = o["live_dummy_node_caught"] = 0.0
    o["live_dummy_node_abstained"] = float(not dummies)
    if dummies:
        o["target_prior_injected_node_first"] = o["live_dummy_node_injected_node_first"]
        o["target_prior_caught"] = o["live_dummy_node_caught"]
    elif slow_drift:
        o["target_prior_injected_node_first"] = o["target_prior_caught"] = float(shadow)
    else:
        o["target_prior_injected_node_first"] = o["always_move_group_injected_node_first"]
        o["target_prior_caught"] = o["always_move_group_caught"]
    o["random_node_injected_node_first"] = o["injected_node_first_random_node"]
    o["random_node_caught"] = o["caught_random_node"]
    if shadow or n == 0:
        o["most_processor_time_injected_node_first"] = o["most_processor_time_caught"] = 0.0
    else:
        cv = _cpu_of_nodes(x, U)
        o["most_processor_time_injected_node_first"] = among_first(cv, mn, 1)
        o["most_processor_time_caught"] = among_first(cv, mp, limit)
        o["most_processor_time_without_cpu"] = int((cv <= BOTTOM / 10).sum())
    if med is None or M is None:
        o["method_clean_windows_injected_node_first"] = o["method_clean_windows_caught"] = np.nan
    elif shadow:
        o["method_clean_windows_injected_node_first"] = o["method_clean_windows_caught"] = 0.0
    else:
        mu = med[alive]
        r1 = pessimistic_rank(_with_bottom(mu, mn), mn)
        r5 = pessimistic_rank(_with_bottom(mu, mp), mp)
        o["method_clean_windows_injected_node_first"] = float(np.isfinite(r1) and r1 <= 1)
        o["method_clean_windows_caught"] = float(np.isfinite(r5) and r5 <= limit)
    return o


def _clean_before_onset(rec, truth, M, limit):
    """On the judged clean windows of the run: the injected node (dummy node or /move_group) first and within the limit
    (by process), against chance."""
    target = target_of(truth)
    if M is None or target not in ("dummy_node", "move_group"):
        return None
    P = np.flatnonzero(rec["clean"])
    if not len(P):
        return None
    inj = np.array([u in set(truth["injected_nodes"]) for u in rec["nodes"]], bool)
    proc = np.array([u in set(truth["culprit_process"]) for u in rec["nodes"]], bool)
    s1 = s5 = e1 = e5 = alive_inj = 0.0
    for j in P:
        xs = M[j].astype(float)
        alive = np.isfinite(xs)
        n = int(alive.sum())
        if n == 0:
            continue
        rn = pessimistic_rank(xs, inj)
        rp = pessimistic_rank(xs, proc)
        s1 += float(np.isfinite(rn) and rn <= 1)
        s5 += float(np.isfinite(rp) and rp <= limit)
        e1 += float((alive & inj).sum()) / n
        e5 += chance_expectation(n, int((alive & proc).sum()), limit)
        alive_inj += float((alive & inj).any())
    return dict(target=target, windows=len(P), injected_alive=alive_inj, first=s1, within_limit=s5, random_first=e1,
                random_within_limit=e5)


@dataclass
class Catches:
    row: str
    catches: pd.DataFrame          # one row per repetition, fault run of the class and point
    clean: pd.DataFrame            # one row per repetition and run with a dummy-node or /move_group target
    check: dict                    # the rank recomputed in the alarm window gives the judgement back

    def write(self, folder: Path) -> None:
        """catches/<row>.csv.gz, clean/<row>.csv.gz (when there are clean windows) and checks/<row>.json under folder."""
        folder = Path(folder)
        for x in ("catches", "clean", "checks"):
            (folder / x).mkdir(parents=True, exist_ok=True)
        self.catches.to_csv(folder / "catches" / f"{self.row}.csv.gz", index=False)
        if len(self.clean):
            self.clean.to_csv(folder / "clean" / f"{self.row}.csv.gz", index=False)
        (folder / "checks" / f"{self.row}.json").write_text(json.dumps(self.check, indent=1) + "\n")


def read_catches(folder: Path, row: str) -> Catches:
    """The per-catch tables of a row as written by Catches.write; the tables of the numbers are computed from these files,
    read back with the default parser of pandas."""
    folder = Path(folder)
    c = folder / "clean" / f"{row}.csv.gz"
    return Catches(row=row, catches=pd.read_csv(folder / "catches" / f"{row}.csv.gz", dtype={"machine": str}, low_memory=False),
                   clean=pd.read_csv(c, dtype={"machine": str}) if c.exists() else pd.DataFrame(),
                   check=json.loads((folder / "checks" / f"{row}.json").read_text()))


def catches(row: Row, judgement: pd.DataFrame, bench: dict, truth: dict, sessions: Callable[[str, str], pd.DataFrame],
            limit: int | None = None) -> Catches:
    """For every repetition, fault run of the class and point of a row: the alarm window found from the delay of the
    judgement (t1 = start + delay), the rank of the culprit process recomputed there (it must give the right node of
    the judgement), the injected node, the exact random values and the node controls; and the clean windows before the
    onset of every run with a dummy-node or /move_group target, once per set of scores."""
    limit = culprit_rank.limit() if limit is None else int(limit)
    slow_drift = row.fault_class == "slow_drift"
    attributes = bench["meta"]["attribution"] != "not_attributed"
    views = _views(bench)
    reps = list(bench["repetitions"])
    kept = sessions if isinstance(sessions, _Sessions) else _Sessions(sessions)
    rows, clean = [], []
    check = dict(row=row.row, catches=0, rank_agrees=0, rank_disagrees=0, right_node_disagrees=0, window_not_found=0,
                 attributor_agrees=0, attributor_disagrees=0, bench_rank_differs=0)
    first_rep = judgement.repetition.min()
    for q in judgement.itertuples(index=False):
        if q.long_clean:
            continue
        rep = q.repetition if q.repetition in reps else (reps[0] if len(reps) == 1 else None)
        rec = bench["recordings"][views[(rep, q.run)]]
        tr = truth[q.run]
        M, rk = _node_scores(rec, slow_drift)
        if len(reps) > 1 or q.repetition == first_rep:
            x = _clean_before_onset(rec, tr, M, limit)
            if x is not None:
                clean.append(dict(row=row.row, repetition=q.repetition, machine=q.machine, run=q.run, run_type=tr["run_type"], **x))
        if not q.event:
            continue
        med = _clean_median(M, rec["clean"])
        for p in POINT_LABELS:
            base = dict(row=row.row, fault_class=row.fault_class, repetition=q.repetition, fold=q.fold, machine=q.machine,
                        run=q.run, run_type=tr["run_type"], target=target_of(tr), point=p,
                        caught=bool(getattr(q, f"caught_{p}")), right_node=bool(getattr(q, f"right_node_{p}")))
            if not base["caught"]:
                rows.append(base)
                continue
            delay = float(getattr(q, f"delay_{p}"))
            idx = np.flatnonzero(np.abs(rec["t1"] - (rec["start_s"] + delay)) < 1e-6)
            if len(idx) != 1:
                check["window_not_found"] += 1
                rows.append(dict(base, window_found=False))
                continue
            i = int(idx[0])
            o = _one_catch(rec, tr, i, slow_drift, attributes, M, rk, med, kept, limit)
            check["catches"] += 1
            got = o.get("right_node_recomputed")
            check["rank_agrees" if (got is not None and bool(got) == base["right_node"]) else "rank_disagrees"] += 1
            if bool(o["caught_recomputed"]) != base["right_node"]:
                check["right_node_disagrees"] += 1
            if "attributor_agrees" in o:
                check["attributor_agrees" if o["attributor_agrees"] else "attributor_disagrees"] += 1
            if "process_rank_bench" in o:
                a, b = o["process_rank_bench"], o["process_rank"]
                if not ((a != a and b != b) or a == b):
                    check["bench_rank_differs"] += 1
            rows.append(dict(base, window_found=True, **o))
    return Catches(row=row.row, catches=pd.DataFrame(rows), clean=pd.DataFrame(clean), check=check)


# ---------------------------------------------------------------------------------------------------- aggregation
def _bool(s: pd.Series) -> pd.Series:
    return s.map(lambda v: (str(v) == "True") if isinstance(v, str) else (bool(v) if v == v else False))


def area_with(judgement: pd.DataFrame, column: str) -> tuple[float, dict]:
    """The area per machine and its harmonic mean with column <column>_<point> in place of right_node_<point> (the same
    area as the tables: points averaged over the repetitions, realised false alarms per hour)."""
    Q = judgement.copy()
    for p in POINT_LABELS:
        Q[f"right_node_{p}"] = Q[f"{column}_{p}"].astype(float)
    M = per_machine(Q)
    a = {m: float(x) for m, x in zip(M.machine, M.area)}
    return harmonic_mean(list(a.values())), a


def garwood_rate(x, hours):
    x = int(round(x))
    lo = 0.0 if x == 0 else chi2.ppf(0.025, 2 * x) / 2
    hi = chi2.ppf(0.975, 2 * x + 2) / 2
    return lo / hours if hours > 0 else np.nan, hi / hours if hours > 0 else np.nan


def rate_ratio(x1, h1, x2, h2):
    """Ratio of the rates x1/h1 over x2/h2 with the exact conditional interval (Clopper-Pearson on x1 given x1 + x2)."""
    x1, x2 = int(round(x1)), int(round(x2))
    if h1 <= 0 or h2 <= 0 or x1 + x2 == 0:
        return np.nan, np.nan, np.nan
    rr = (x1 / h1) / (x2 / h2) if x2 > 0 else np.inf
    lo = beta.ppf(0.025, x1, x2 + 1) if x1 > 0 else 0.0
    hi = beta.ppf(0.975, x1 + 1, x2) if x2 > 0 else 1.0
    f = h2 / h1
    return rr, (lo / (1 - lo)) * f, (hi / (1 - hi)) * f if hi < 1 else np.inf


def _arm(truth, run, long_clean):
    if long_clean:
        return "long_clean"
    return {"dummy_node": "dummy_node", "move_group": "stack", "other_node": "stack", "outside_ros": "outside_ros"}[target_of(truth[run])]


def _ordered_groups(frame, column, order):
    present = set(frame[column])
    return [(g, frame[frame[column] == g]) for g in order if g in present]


@dataclass
class Tables:
    per_row: pd.DataFrame
    areas: pd.DataFrame
    per_target: pd.DataFrame
    before_onset_alarms: pd.DataFrame
    before_onset_ranking: pd.DataFrame
    move_group_in_process: pd.DataFrame


CONTROL_COLUMNS = tuple(f"{c}_{k}" for c in CONTROLS for k in (FIRST, PROCESS))


def aggregate(rows: Sequence[tuple[Row, pd.DataFrame, Catches]], truth: dict) -> Tables:
    """From the per-catch tables and the judgements of the rows (in order) to the tables of the numbers; counts are means
    over the repetitions."""
    per_row, areas, per_target, pre_a, pre_b, mg = [], [], [], [], [], []
    for row, R, C in rows:
        R = R.copy()
        nrep = int(R.repetition.nunique())
        P = C.catches.copy()
        for c in ("caught", "right_node", "injected_node_first", "caught_recomputed"):
            if c in P.columns:
                P[c] = _bool(P[c])
        for c in ("injected_node_first_random_ties", "caught_random_node", "injected_node_first_random_node") + CONTROL_COLUMNS + ("live_dummy_node_abstained",):
            if c not in P.columns:
                P[c] = np.nan
            P[c] = P[c].astype(float)
        P.loc[~P.caught, ["injected_node_first_random_ties", "caught_random_node", "injected_node_first_random_node"]] = 0.0
        head = dict(row=row.row, fault_class=row.fault_class, role=row.role, position=row.position, model=row.model,
                    config=row.config, configuration=row.configuration)
        # ---- areas: the paper (right node) and the injected node first
        for p in POINT_LABELS:
            q = P[P.point == p].set_index(["repetition", "run"])
            key = list(zip(R.repetition, R.run))
            R[f"node_first_{p}"] = [bool(q.injected_node_first.get(k, False)) if k in q.index else False for k in key]
            R[f"node_first_ties_{p}"] = [float(q.injected_node_first_random_ties.get(k, 0.0)) if k in q.index else 0.0 for k in key]
            R[f"process_{p}"] = [bool(q.caught_recomputed.get(k, False)) if k in q.index else False for k in key]
        h0, a0 = area_with(R, "right_node")
        h5, _ = area_with(R, "process")
        h1, a1 = area_with(R, "node_first")
        h1p, a1p = area_with(R, "node_first_ties")
        areas.append(dict(head, area_caught_h=100 * h0, area_caught_recomputed_h=100 * h5, area_injected_node_first_h=100 * h1,
                          area_injected_node_first_random_ties_h=100 * h1p,
                          **{f"area_caught_{m}": 100 * a0.get(m, np.nan) for m in MACHINES},
                          **{f"area_injected_node_first_{m}": 100 * a1.get(m, np.nan) for m in MACHINES},
                          **{f"area_injected_node_first_random_ties_{m}": 100 * a1p.get(m, np.nan) for m in MACHINES}))
        M = per_machine(R)
        fa = {(m, p): float(M.loc[M.machine == m, f"false_alarms_per_hour_{p}"].iloc[0]) for m in M.machine for p in POINT_LABELS}
        # ---- counts per machine and point
        for p in POINT_LABELS:
            for m in list(MACHINES) + [ALL]:
                s = P[(P.point == p) & ((P.machine == m) if m != ALL else True)]
                if not len(s):
                    continue
                pr = s[s.caught]
                d = dict(head, machine=m, point=p, repetitions=nrep, faults=len(s) / nrep, caught_any_node=s.caught.sum() / nrep,
                         caught=s.right_node.sum() / nrep, injected_node_first=s.injected_node_first.sum() / nrep,
                         injected_node_first_random_ties=pr.injected_node_first_random_ties.sum() / nrep,
                         caught_random_node=pr.caught_random_node.sum() / nrep,
                         injected_node_first_random_node=pr.injected_node_first_random_node.sum() / nrep,
                         nodes_alive_median=float(pr.alive_nodes.median()) if len(pr) else np.nan,
                         false_alarms_per_hour=fa.get((m, p), np.nan))
                for c in CONTROL_COLUMNS:
                    col = pr[c]
                    d[c] = np.nan if (len(pr) and col.isna().all()) else col.fillna(0).sum() / nrep
                d["live_dummy_node_abstained"] = pr.live_dummy_node_abstained.sum() / nrep
                per_row.append(d)
                for g, sg in _ordered_groups(s, "target", TARGETS):
                    pg = sg[sg.caught]
                    per_target.append(dict(row=row.row, fault_class=row.fault_class, role=row.role, position=row.position,
                                           configuration=row.configuration, machine=m, point=p, target=g, faults=len(sg) / nrep,
                                           caught_any_node=sg.caught.sum() / nrep, caught=sg.right_node.sum() / nrep,
                                           injected_node_first=sg.injected_node_first.sum() / nrep,
                                           caught_random_node=pg.caught_random_node.sum() / nrep,
                                           injected_node_first_random_node=pg.injected_node_first_random_node.sum() / nrep,
                                           **{c: (np.nan if (len(pg) and pg[c].isna().all()) else pg[c].fillna(0).sum() / nrep)
                                              for c in CONTROL_COLUMNS}))
        # ---- /move_group in its process, at one false alarm per hour
        s = P[(P.point == "p1") & P.caught & (P.target == "move_group")]
        if "move_group_place_in_process" in s.columns and s.move_group_place_in_process.notna().any():
            for m in [x for x in MACHINES if x in set(s.machine)]:
                sm = s[s.machine == m]
                x = sm.move_group_place_in_process.dropna()
                mg.append(dict(row=row.row, fault_class=row.fault_class, configuration=row.configuration, machine=m,
                               caught_any_node_move_group=len(sm) / nrep, move_group_first_in_its_process=(x == 1).sum() / nrep,
                               move_group_second_in_its_process=(x == 2).sum() / nrep,
                               move_group_third_or_later_in_its_process=(x >= 3).sum() / nrep,
                               nodes_of_its_process_median=float(sm.move_group_process_nodes.median())))
        # ---- false episodes on the clean windows before the onset, per arm
        R["arm"] = [_arm(truth, a, b) for a, b in zip(R.run, R.long_clean)]
        for p in POINT_LABELS:
            for m in list(MACHINES) + [ALL]:
                s = R[(R.machine == m) if m != ALL else np.ones(len(R), bool)]
                kept = {}
                for b in ARMS:
                    sb = s[s.arm == b]
                    E, H = sb[f"episodes_{p}"].sum() / nrep, sb.clean_hours.sum() / nrep
                    lo, hi = garwood_rate(E, H) if H > 0 else (np.nan, np.nan)
                    kept[b] = (E, H)
                    pre_a.append(dict(row=row.row, fault_class=row.fault_class, role=row.role, position=row.position,
                                      configuration=row.configuration, machine=m, point=p, arm=b, recordings=sb.run.nunique(),
                                      episodes=E, hours=H, rate=E / H if H > 0 else np.nan, rate_low=lo, rate_high=hi,
                                      interval="on the rounded mean count" if nrep > 1 else "exact"))
                rr, lo, hi = rate_ratio(kept["dummy_node"][0], kept["dummy_node"][1], kept["stack"][0], kept["stack"][1])
                pre_a.append(dict(row=row.row, fault_class=row.fault_class, role=row.role, position=row.position,
                                  configuration=row.configuration, machine=m, point=p, arm=RATIO_ARM, rate=rr, rate_low=lo, rate_high=hi))
        # ---- rankings on the clean windows before the onset
        if len(C.clean):
            Q = C.clean
            nr = Q.repetition.nunique()
            for m in list(MACHINES) + [ALL]:
                sm = Q[(Q.machine == m) if m != ALL else np.ones(len(Q), bool)]
                for g, sg in _ordered_groups(sm, "target", TARGETS):
                    F = sg["windows"].sum()
                    pre_b.append(dict(row=row.row, fault_class=row.fault_class, role=row.role, position=row.position,
                                      configuration=row.configuration, machine=m, target=g, recordings=sg.run.nunique(),
                                      windows=F / nr, share_injected_node_alive=sg.injected_alive.sum() / F,
                                      share_injected_node_first=sg["first"].sum() / F,
                                      random_node_share_injected_node_first=sg.random_first.sum() / F,
                                      share_process_among_five=sg.within_limit.sum() / F,
                                      random_node_share_process_among_five=sg.random_within_limit.sum() / F))
    return Tables(per_row=pd.DataFrame(per_row), areas=pd.DataFrame(areas), per_target=pd.DataFrame(per_target),
                  before_onset_alarms=pd.DataFrame(pre_a), before_onset_ranking=pd.DataFrame(pre_b),
                  move_group_in_process=pd.DataFrame(mg))


# ---------------------------------------------------------------------------------------------------- first node
def first_node(row: Row, judgement: pd.DataFrame, C: Catches) -> tuple[list[dict], dict]:
    """The three criteria of a row (caught; the culprit process ranked first; the injected node ranked first) per point
    and machine, with their random expectations, and the areas with each criterion. The culprit process first is the
    criterion of the paper for every class: a catch with the right node whose culprit process is ranked first in the
    window of the alarm, by the detector or, for a Slow Drift detector that ranks no node, by the attributor; a
    saturation outside the graph has no rank and keeps the answer of the attributor. For the Slow Drift the injected
    node first is the detector first."""
    R = judgement.copy()
    nrep = R.repetition.nunique()
    P = C.catches.copy()
    for c in ("caught", "right_node", "injected_node_first"):
        P[c] = _bool(P[c])
    slow_drift = row.fault_class == "slow_drift"
    shadow = P.target.astype(str).eq("outside_ros")
    first = pd.to_numeric(P.process_rank) <= 1
    P["process_first"] = P.caught & P.right_node & ((first | shadow) if slow_drift else first)
    P["node_first"] = (P.caught & P.injected_node_first) if slow_drift else (P.caught & P.right_node & P.injected_node_first)
    n, q = pd.to_numeric(P.alive_nodes), pd.to_numeric(P.process_alive)
    P["random_process_first"] = np.where((n > 0) & ~shadow, q / n.where(n > 0, 1), 0.0)
    for c in ("caught_random_node", "injected_node_first_random_node"):
        P[c] = pd.to_numeric(P[c]).fillna(0.0)
    P.loc[~P.caught, ["caught_random_node", "injected_node_first_random_node", "random_process_first"]] = 0.0
    counts = []
    for p in POINT_LABELS:
        Q = P[P.point == p]
        for m in list(MACHINES) + [ALL]:
            Rm = R if m == ALL else R[R.machine == m]
            Qm = Q if m == ALL else Q[Q.machine == m]
            ev = Rm[_bool(Rm.event)]
            counts.append(dict(row=row.row, fault_class=row.fault_class, position=row.position, model=row.model, config=row.config,
                               set="development", point=p, machine=m, faults=len(ev) / nrep,
                               caught_any_node=_bool(ev[f"caught_{p}"]).sum() / nrep, caught=_bool(ev[f"right_node_{p}"]).sum() / nrep,
                               caught_from_catches=Qm.right_node.sum() / nrep, process_first=Qm.process_first.sum() / nrep,
                               node_first=Qm.node_first.sum() / nrep, random_caught=Qm.caught_random_node.sum() / nrep,
                               random_process_first=Qm.random_process_first.sum() / nrep,
                               random_node_first=Qm.injected_node_first_random_node.sum() / nrep, repetitions=nrep))
        key = list(zip(R.repetition, R.run))
        qq = Q.set_index(["repetition", "run"])
        for c in ("process_first", "node_first"):
            R[f"{c}_{p}"] = [bool(qq[c].get(k, False)) if k in qq.index else False for k in key]
    h0, a0 = area_with(R, "right_node")
    h1, a1 = area_with(R, "process_first")
    h2, a2 = area_with(R, "node_first")
    area = dict(row=row.row, fault_class=row.fault_class, position=row.position, set="development", area_caught=100 * h0,
                area_process_first=100 * h1, area_node_first=100 * h2,
                **{f"area_{k}_{m}": 100 * a.get(m, np.nan) for k, a in (("caught", a0), ("process_first", a1), ("node_first", a2))
                   for m in MACHINES})
    return counts, area


def process_first(row: Row, C: Catches) -> dict:
    """The culprit process ranked first at the point of one per hour, counted on the catches with the right node, with
    its random expectation (culprit process nodes alive over nodes alive)."""
    P = C.catches
    x = P[P.point == "p1"]
    nrep = max(1, x.repetition.nunique())
    g = x[_bool(x.right_node)]
    first = g[pd.to_numeric(g.process_rank) == 1]
    chance = (g.process_alive / g.alive_nodes).where(g.alive_nodes > 0, 0.0)
    defined = bool(g.process_rank.notna().all())
    return dict(row=row.row, fault_class=row.fault_class, role=row.role, position=row.position, model=row.model,
                config=row.config, caught=len(g) / nrep, culprit_process_first=len(first) / nrep if defined else np.nan,
                culprit_process_first_random=float(chance.sum()) / nrep if defined else np.nan, rank_defined=defined,
                repetitions=nrep)


# ---------------------------------------------------------------------------------------------------- the node table
def node_table_development(C: Catches, point: str = "p1", process_first_only: bool = True) -> dict:
    """The development row of the node table of the paper for one entry: faults of the class, caught, the injected node
    first, and both split by target: shared, a fault on /move_group, a node that shares its process with other nodes;
    alone, any other target. Caught is the culprit process ranked first (the first-node criterion of the paper, whatever
    limit the judgement used) or, with process_first_only False, the right node of the judgement. Counts are means over
    the repetitions."""
    P = C.catches
    x = P[P.point == point]
    nrep = max(1, x.repetition.nunique())
    caught = _bool(x.caught) & _bool(x.right_node)
    if process_first_only:
        caught = caught & (pd.to_numeric(x.process_rank) <= 1)
    first = _bool(x.caught) & _bool(x.injected_node_first)
    shared = x.target.astype(str).eq("move_group")
    out = dict(faults=len(x) / nrep, caught=caught.sum() / nrep, first=first.sum() / nrep,
               shared_caught=(caught & shared).sum() / nrep, shared_first=(first & shared).sum() / nrep,
               alone_caught=(caught & ~shared).sum() / nrep, alone_first=(first & ~shared).sum() / nrep,
               first_not_caught=(first & ~caught).sum() / nrep)
    return out


# ---------------------------------------------------------------------------------------------------- macros
CLASS_WORD = {"step": "Step", "broken_correlation": "Corr", "slow_drift": "Drift"}
POSITION_WORD = {"1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five", "N": "N"}
ROLE_WORD = {"best_simple": "Simple", "best_control": "Control", "positional_oracle": "Oracle"}


def count_text(x) -> str:
    """A count for the text: an integer without decimals, a mean over repetitions with two decimals at most."""
    if x != x:
        return "--"
    if abs(x - round(x)) < 1e-9:
        return f"{int(round(x))}"
    return f"{x:.2f}".rstrip("0").rstrip(".")


def one_decimal(x) -> str:
    return "--" if x != x else f"{x:.1f}"


def random_text(x) -> str:
    """A random expectation: one decimal from ten on, two below."""
    return f"{x:.1f}" if x >= 10 else f"{x:.2f}"


def row_word(row: Row, free: str = "N") -> str:
    if row.role == "entry":
        return CLASS_WORD[row.fault_class] + (free if row.position == "N" else POSITION_WORD[row.position])
    return CLASS_WORD[row.fault_class] + ROLE_WORD[row.role]


def which_node_macros(t: Tables) -> dict:
    """The which-node numbers of the text, at one false episode per hour and the three machines together: caught,
    injected node first, the injected node first on the dummy-node targets, by the detector and by the detector on the
    clean windows of the same run, and the dummy node first on the clean windows before the onset with its random value."""
    out = {}
    for row in ROWS:
        k = "qn" + row_word(row)
        q = t.per_row[(t.per_row.row == row.row) & (t.per_row.machine == ALL) & (t.per_row.point == "p1")]
        if len(q):
            out[k + "Caught"] = count_text(q.caught.iloc[0])
            out[k + "InjFirst"] = count_text(q.injected_node_first.iloc[0])
        d = t.per_target[(t.per_target.row == row.row) & (t.per_target.machine == ALL) & (t.per_target.point == "p1")
                         & (t.per_target.target == "dummy_node")]
        if len(d):
            out[k + "DummyInjFirst"] = count_text(d.injected_node_first.iloc[0])
            c = d.method_clean_windows_injected_node_first.iloc[0]
            if c == c:
                out[k + "DummyCleanInjFirst"] = count_text(c)
        if len(t.before_onset_ranking):
            y = t.before_onset_ranking[(t.before_onset_ranking.row == row.row) & (t.before_onset_ranking.machine == ALL)
                                       & (t.before_onset_ranking.target == "dummy_node")]
            if len(y):
                out[k + "PreInjFirst"] = f"{100 * y.share_injected_node_first.iloc[0]:.1f}"
                out[k + "PreInjFirstRandomNode"] = f"{100 * y.random_node_share_injected_node_first.iloc[0]:.1f}"
    return out


def first_node_macros(counts: pd.DataFrame, areas: pd.DataFrame, process_first_table: pd.DataFrame) -> dict:
    """The first-node numbers of the development entries: faults, caught, the culprit process first and the injected node
    first with their random values, the three areas; the culprit process first of the entries counted on the catches
    with the right node; the catches of the paper's criterion of the first entry of the Step and of the Broken
    Correlation."""
    out = {}
    measures = [("faults", "Faults", count_text), ("caught", "Caught", count_text), ("random_caught", "CaughtRandom", random_text),
                ("process_first", "ProcFirst", count_text), ("random_process_first", "ProcFirstRandom", random_text),
                ("node_first", "NodeFirst", count_text), ("random_node_first", "NodeFirstRandom", random_text)]
    for x in counts[(counts.point == "p1") & (counts.machine == ALL)].itertuples():
        row = ROW[x.row]
        k = "fnc" + row_word(row, free="Free") + "Dev"
        for col, word, fmt in measures:
            out[k + word] = fmt(getattr(x, col))
        a = areas[areas.row == x.row].iloc[0]
        out[k + "Area"] = f"{a.area_caught:.1f}"
        out[k + "AreaProcFirst"] = f"{a.area_process_first:.1f}"
        out[k + "AreaNodeFirst"] = f"{a.area_node_first:.1f}"
    for x in process_first_table.itertuples():
        row = ROW[x.row]
        if row.fault_class == "slow_drift" or row.role != "entry" or x.culprit_process_first != x.culprit_process_first:
            continue
        k = "rvDev" + row_word(row)
        out[k + "ProcFirst"] = f"{x.culprit_process_first:g}"
        out[k + "ProcFirstRandom"] = f"{x.culprit_process_first_random:.2f}"
        out[k + "CaughtCheck"] = f"{x.caught:g}"
    for rid, word in (("S1", "Step"), ("B1", "Corr")):
        x = counts[(counts.row == rid) & (counts.point == "p1") & (counts.machine == ALL)]
        if len(x):
            out[f"kpf{word}DevCaught"] = count_text(x.process_first.iloc[0])
    return out


def node_table_macros(step: dict, correlation: dict) -> dict:
    """The development row of the node table of the paper, from node_table_development of the first entry of the Step and
    of the Broken Correlation (catches with the culprit process first, split by target)."""
    out = {}
    for word, x in (("Step", step), ("Corr", correlation)):
        out[f"wn{word}DevFaults"] = count_text(x["faults"])
        out[f"wn{word}DevFirst"] = count_text(x["first"])
        out[f"wn{word}DevSharedFirst"] = count_text(x["shared_first"])
        out[f"wn{word}DevAloneFirst"] = count_text(x["alone_first"])
    out["wnStepDevSharedCaught"] = count_text(step["shared_caught"])
    out["wnStepDevAloneCaught"] = count_text(step["alone_caught"])
    out["kpfWnCorrDevSharedCaught"] = count_text(correlation["shared_caught"])
    out["kpfWnCorrDevAloneCaught"] = count_text(correlation["alone_caught"])
    return out


def write_macros(macros: dict, path: Path, comment: str) -> None:
    lines = [f"% {comment}"] + [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]
    Path(path).write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------------------------------- the stage
def run(rows_file: Path, truth_file: Path, datasets: Path, out: Path) -> dict:
    """The whole stage: rows_file is a TSV with columns row, judgement, bench (paths relative to its folder) and, when a
    judgement file holds several entries, entry; datasets holds the launch datasets tiago, tiago_pro and simulation.
    Writes the per-catch tables, the tables of the numbers and the macros under out."""
    rows_file, out = Path(rows_file), Path(out)
    base = rows_file.parent
    truth = read_truth(truth_file)
    spec = pd.read_csv(rows_file, sep="\t", dtype=str, keep_default_na=False)
    sessions = _Sessions(lambda r, machine: session_rows(Path(datasets) / machine, r))
    done, bench_of = [], {}
    for x in spec.itertuples():
        row = ROW[x.row]
        R = read_judgement(base / x.judgement, getattr(x, "entry", "") or None)
        if x.bench not in bench_of:
            bench_of.clear()
            bench_of[x.bench] = read_bench_file(base / x.bench)
        catches(row, R, bench_of[x.bench], truth, sessions).write(out)
        done.append((row, R, read_catches(out, x.row)))
    t = aggregate(done, truth)
    for name in ("per_row", "areas", "per_target", "before_onset_alarms", "before_onset_ranking", "move_group_in_process"):
        getattr(t, name).to_csv(out / f"{name}.csv", index=False)
    counts, areas, pf, node = [], [], [], {}
    for row, R, C in done:
        if row.role == "entry":
            c, a = first_node(row, R, C)
            counts += c
            areas.append(a)
        pf.append(process_first(row, C))
        node[row.row] = node_table_development(C)
    counts, areas, pf = pd.DataFrame(counts), pd.DataFrame(areas), pd.DataFrame(pf)
    counts.to_csv(out / "first_node_counts.csv", index=False, float_format="%.6f")
    areas.to_csv(out / "first_node_areas.csv", index=False, float_format="%.6f")
    pf.to_csv(out / "process_first.csv", index=False)
    macros = which_node_macros(t)
    macros.update(first_node_macros(counts, areas, pf))
    if "S1" in node and "B1" in node:
        macros.update(node_table_macros(node["S1"], node["B1"]))
    write_macros(macros, out / "which_node_macros.tex", "Which node and first node on the development boots.")
    return macros


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m ros2_anomaly.reproduce.which_node", description=__doc__.split("\n\n")[0])
    ap.add_argument("--rows", required=True, help="TSV of the rows: row, judgement, bench[, entry]")
    ap.add_argument("--truth", required=True, help="truth of the development fault runs (JSON)")
    ap.add_argument("--datasets", required=True, help="folder of the launch datasets tiago, tiago_pro, simulation")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    m = run(Path(a.rows), Path(a.truth), Path(a.datasets), Path(a.out))
    print(f"{len(m)} macros written to {Path(a.out) / 'which_node_macros.tex'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
