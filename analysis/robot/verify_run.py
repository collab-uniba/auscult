"""verify_run.py: does the injected anomaly show in the collected data?

To be launched AFTER the post-processing, on a run produced by run_block.sh.
It is not a detector and does not replace Step: it answers lower-level
questions, but they are the ones that must be true before it is worth running
Step.

    1. does the injection window fall inside the recording?
       If the injection started before the collector was ready, or after it
       had already stopped, the run is lost and no model would notice.

    2. does the target process appear in the CSV?
       The node-level anomalies rename the process (hri_dialogue_node,
       perception_logic, ...). If that name is not among the node_name values,
       the collector did not attribute the load and the localisation, which is
       the point of the paper, cannot be checked on this run.

    3. do the metrics of the target really move in the injected windows?
       Raw comparison between the median during the injection and the one in
       the clean windows before. If nothing moves, the injection was too weak
       or hit the wrong place.

Usage:
    python3 verify_run.py <run_folder>
    python3 verify_run.py experiments/results/blocchi/blocco1/*/     # all of them
"""

from __future__ import annotations

import csv
import glob
import json
import math
import os
import statistics
import sys
from pathlib import Path

GREEN, RED, YELLOW, RESET = "\033[0;32m", "\033[0;31m", "\033[0;33m", "\033[0m"

# The repository checkout this script belongs to: REPO_DIR from the
# environment (as the shell scripts of robot/ export it), otherwise the parent
# of robot/. Only configs are read from it, never data.
REPO_DIR = Path(os.environ.get("REPO_DIR") or Path(__file__).resolve().parents[1])
STEP_CONFIG = REPO_DIR / "configs" / "step_detector.yaml"

# Columns expected to move, per anomaly type. They only serve to decide what
# to print: the real comparison is made by Step on all 13.
#
# The node-level ones look at per-node columns, filtered on the target process.
# The synthetic ones hit the host and have no target: there the global_*
# columns are looked at, which are equal on all the rows of the same window.
EXPECTED_COLUMNS = {
    "hri_memory_leak": ["rss_mb_mean", "rss_mb_max", "vms_mb_mean"],
    "node_cpu_runaway": ["cpu_pct_mean", "cpu_pct_max"],
    "callback_slowdown": ["cb_mean_us", "cb_p95_us", "cb_max_us"],
    "topic_subscriber_storm": ["num_threads_mean", "cpu_pct_mean", "cb_count"],
    "tf_publisher_drop": ["cb_count", "pub_count"],
    "cpu_burst_60s": ["global_cpu_pct", "load_avg_1m"],
    "cpu_pulse_5s": ["global_cpu_pct"],
    "cpu_pulse_15s": ["global_cpu_pct"],
    "cpu_drift_5min": ["global_cpu_pct", "load_avg_1m"],
    "ram_exhaust_90s": ["global_ram_pct", "global_ram_avail_mb"],
    "io_disk_90s": ["io_write_kbs", "io_read_kbs", "global_cpu_pct"],
    "network_throttle_60s": ["cb_mean_us", "global_cpu_pct"],
    "topic_spike": ["cb_count", "pub_count", "cb_mean_us"],
    # The faults on the REAL NODE of the campaign (run_block.sh, nodo_vero arm).
    # Here the column that sees the fault is the take latency, not the callback
    # duration nor the CPU: measured on block 101 (sim TIAGo,
    # target /move_group), freeze take_lat_p95_us from 331 to 894224 us while
    # cpu_pct_mean does x0.51 and cb_mean_us x0.87; CPU impulse take_lat_p95_us
    # from 335 to 7.2 million us with cpu_pct_mean x0.11. With the default
    # columns (cpu, rss, cb_mean_us) the freeze came out "!" and the run was
    # good. cb_count is in the list of the two overt faults because a node
    # stopped with SIGSTOP or throttled to 2% consumes fewer messages (medians
    # 38728 -> 21163 at the freeze): it is the second quantity that notices.
    # The step and the ramp do NOT include it: on the ramp cb_count moves little
    # and late, and keeping it would only have added a yellow line.
    "congelamento_nodo_vero": ["take_lat_p95_us", "cpu_pct_mean", "cb_count"],
    "cpu_impulso_nodo_vero": ["take_lat_p95_us", "cpu_pct_mean", "cb_count"],
    "cpu_gradino_nodo_vero": ["take_lat_p95_us", "cpu_pct_mean"],
    # The fake one: the degrader attaches to the node and does nothing (finta:
    # true in the manifest). It is the negative control of the nodo_vero arm: the
    # same three columns as the overt faults are looked at and the run is good
    # if NONE moves. The yardstick is the same as for the positives (doubling or
    # halving of the median): if the fake one passed it in the positive sense,
    # the mere attachment would disturb the target and the positives would not
    # be attributable to the fault.
    "finta_nodo_vero": ["take_lat_p95_us", "cpu_pct_mean", "cb_count"],
}
DEFAULT_COLUMNS = ["cpu_pct_mean", "rss_mb_mean", "cb_mean_us"]

# Types that are negative controls: they pass if NOTHING moves, and say so.
NEGATIVE_CONTROLS = {"finta_nodo_vero"}

# The real-node twins carry in the manifest the anomaly_type of the twin
# DUMMY NODE, not their own: run_block.sh writes "cpu_creep" also for
# creep_nodo_vero, because build_dataset.py is frozen on six names and would
# discard a run called creep_nodo_vero (run_block.sh, comment on
# tipo_anomalia_nel_log). The arm is read from protocollo.braccio. Without this
# map the creep on the real node ended in the dummy node branch and was judged on
# cpu_pct_mean, which under CPU starvation GOES DOWN (block 102:
# KO "does not rise" on a run where the CPU was throttled on
# purpose).
# The map was INCOMPLETE and that was the defect. The correlation
# twin (anomaly_type corr_broken_link in the manifest, nodo_vero arm) was not
# there, so it ended in the CROSS pair branch, which looks for the child of the
# DUMMY NODE's fork(). On a real node hit by netem that child does not and cannot
# exist: the KO was impossible to avoid by construction and came out identical
# on 157, 161, 163, 166, 168, 170 and 174. Now the twin has its own branch
# (REAL_NODE_ARC) and its own criterion.
REAL_NODE_TWINS = {"cpu_creep": "creep_nodo_vero",
                   "corr_broken_link": "corr_link_nodo_vero"}

# ── The corr_* family: here the comparison on the marginals is NOT enough ──
#
# These five anomalies break the RELATIONSHIP between two metrics while
# leaving each of the two inside its band. Looking at them one at a time is
# blind by construction, and that is why they exist: they are the only ones a
# univariate detector cannot see.
#
# So the RATIO between the two is looked at, and two things are required
# together: that the ratio moves, and that the marginals do NOT move. If those
# move too, the injection is too strong and Step would see it by itself,
# making the experiment useless instead of negative.
# Step gating threshold, from configs/step_detector.yaml. It serves to estimate
# here the same band the detector would use.
#
# k_gating is PER METRIC and goes from 3.0 to 8.0: using a single one is wrong
# in both directions, and in the dangerous direction it is quite wrong. With a
# fixed 6.0 the band of pub_count (k=3.0) comes out TWICE as wide as the real
# one and that of cb_mean_us / cb_p95_us (k=4.4478) 35% wider: runs that Step
# actually flags would be passed, that is exactly those that make the
# experiment useless. In the opposite direction, cb_count and vol_ctx_per_s
# (k=8.0) would come out narrower than the real ones and good runs would be
# rejected.
K_GATING_DEFAULT = 6.0
_K_CACHE: dict[str, float] | None = None


def k_gating(metric: str) -> float:
    """k_gating of the metric, read from the real Step configuration."""
    global _K_CACHE
    if _K_CACHE is None:
        _K_CACHE = {}
        try:
            import yaml
            d = (yaml.safe_load(STEP_CONFIG.read_text()) or {}).get("metrics") or {}
            _K_CACHE = {k: float(v.get("k_gating", K_GATING_DEFAULT))
                        for k, v in d.items() if isinstance(v, dict)}
        except Exception:
            _K_CACHE = {}
    return _K_CACHE.get(metric, K_GATING_DEFAULT)

# The creep: here what matters is not how much it rises, but HOW it rises and
# WHEN it leaves the band. The point of the anomaly is that no window is out of
# band at the start, so Step cannot flag it early; the instant when the ramp
# leaves the band by itself is the reference against which the lead of Slow
# Drift is measured, and without that instant the result does not exist.
#
# On the real node the ramp is a cgroup quota that tightens (fame_cpu_cgroup):
# the target's CPU goes down instead of up, and what rises is the take
# latency. The two twins are judged with the same yardstick (instant of
# leaving the band, monotony of the ramp), only the column changes.
# take_lat_p95_us is not in configs/step_detector.yaml, so the band uses the
# fallback k (6.0): it is an estimate, and it must be said when quoted.
CREEP = {"cpu_creep": "cpu_pct_mean", "creep_nodo_vero": "take_lat_p95_us"}

# The saturation of the machine: it is
# judged on the MACHINE metric, which is replicated on every row of the window.
# It bites if at near death the machine CPU is at least SATURATION_CPU_MIN or
# the available memory at most SATURATION_MEM_MAX_MB. The _ombra ones have no
# target node by construction: the culprit is outside ROS.
SATURATION = {"satura_cpu": "global_cpu_pct", "satura_cpu_ombra": "global_cpu_pct",
              "satura_mem": "global_ram_avail_mb", "satura_mem_ombra": "global_ram_avail_mb"}
SATURATION_CPU_MIN = 70.0
SATURATION_MEM_MAX_MB = 6000.0
# The memory threshold is calibrated on the floor of the TIAGo Pro (4096 MB).
# When the record writes a different floor (2048 on the TIAGo, half of its
# RAM) the threshold scales with the same ratio: 6000 on the TIAGo Pro, 3000
# on the TIAGo. Without a floor in the record it stays 6000.
SATURATION_PRO_FLOOR_MB = 4096.0
# The CPU threshold scales with the ceiling written in the record, as the
# memory one scales with the floor: 70 with the ceiling 0.85 (TIAGo Pro and
# TIAGo), 45 with the 0.55 of the simulation, where the laptop holds a CPU of
# about 0.56 at its working temperature.
SATURATION_PRO_CEILING = 0.85

PAIRS = {
    "callback_correlation": ("cb_p95_us", "cb_mean_us"),
    "corr_publish_ratio": ("pub_count", "cb_count"),
    "corr_cpu_per_message": ("cpu_pct_mean", "cb_count"),
    "corr_thread_leak": ("cpu_pct_mean", "num_threads_mean"),
}

# corr_broken_link relates the publications of one node to the callbacks of
# ANOTHER, so the ratio is not on a single row and must be built by crossing two
# series on window_id. That is why it exists: the per-node models, which see one
# row at a time, are blind to it by construction, and only a global model can
# catch it.
#
# The publishing node is the one the injector declares as target; the
# receiving node is the child born from the fork() of the corr_chain mode,
# named like the target plus the suffix _sink.
CROSS_PAIRS = {
    "corr_broken_link": ("pub_count", "cb_count", "_sink"),
}

# ── The two criteria decided ────────────────────────────
#
# THE BROKEN ARC ON THE REAL NODE. There is no sink to find: there is a target
# throttled by netem, and what breaks is the take of the messages. The
# criterion is the ratio between the median take latency during injection and
# the one in the clean part, on the nodes of the target process, with the rest
# of the graph as background. A priori threshold x10, chosen on the background
# measured and not on the results: the nodes not hit stay at
# 1.02-1.11 as median and 1.45-3.03 at the 95th percentile, while the target
# does x81.9 (168), x92.2 (170) and x14.0 (174) on the p95. Declared limit: the
# node-pid map does not resolve the children of the fork, so only the nodes
# that carry the name of the target process are counted and the
# transform_listener that live in the same process stay out. The criterion is
# therefore CONSERVATIVE.
REAL_NODE_ARC = {"corr_link_nodo_vero": ("take_lat_p95_us", 10.0)}
MIN_CLEAN_WINDOWS, MIN_INJECTION_WINDOWS = 10, 5

# THE CREEP RAMP. The two old rules were wrong for two different reasons,
# measured on seven power-ons (143, 145, 147, 149, 168, 170, 175).
# "The last third sits above the first by half" is a MULTIPLICATIVE rule on an
# ADDITIVE drift: the CPU starts from a base around 28-35 and rises by 16
# points, so it does x1.33-x1.42 and does not reach x1.5 by arithmetic, not by
# weakness of the injection. "It leaves the Step band" cannot happen: the band
# asks for 26.7-27.4 percentage points and the catalogue draws at most 25
# points (length 900-1500 s at 1.0 pp/min). The two lines stay printed as
# context, the verdict is the slope with its null: measured between +0.933
# and +0.974 pp/min against 1.0 declared to the injector, with the clean part
# flat in all seven (p between 0.39 and 0.96). A priori thresholds: significant
# trend at 1%, clean part without trend at 5%.
P_TREND, P_CLEAN = 0.01, 0.05


def sen_slope(x: list[float], y: list[float]) -> float:
    """Theil-Sen slope: median of the slopes of all the pairs."""
    s = [(y[j] - y[i]) / (x[j] - x[i])
         for i in range(len(x) - 1) for j in range(i + 1, len(x))
         if x[j] != x[i]]
    return statistics.median(s) if s else 0.0


def mann_kendall(y: list[float]) -> tuple[float, float]:
    """Monotone trend: (tau, p) with the normal approximation of S."""
    n = len(y)
    if n < 4:
        return 0.0, 1.0
    s = sum((y[j] > y[i]) - (y[j] < y[i])
            for i in range(n - 1) for j in range(i + 1, n))
    var = n * (n - 1) * (2 * n + 5) / 18.0
    if var <= 0 or s == 0:
        return 0.0, 1.0
    z = (s - (1 if s > 0 else -1)) / math.sqrt(var)
    return (s / (n * (n - 1) / 2),
            2 * (1 - 0.5 * (1 + math.erf(abs(z) / math.sqrt(2)))))


def ratios_per_node(rows: list[dict], column: str, w_start: int,
                    w_end: int) -> dict[str, float]:
    """Ratio median(injection)/median(clean before), node by node."""
    clean: dict[str, list[float]] = {}
    inj: dict[str, list[float]] = {}
    for x in rows:
        try:
            w, n, v = int(x["window_id"]), x["node_name"], float(x[column])
        except (ValueError, KeyError, TypeError):
            continue
        if w < w_start:
            clean.setdefault(n, []).append(v)
        elif w <= w_end:
            inj.setdefault(n, []).append(v)
    out = {}
    for n in set(clean) & set(inj):
        if len(clean[n]) >= MIN_CLEAN_WINDOWS and len(inj[n]) >= MIN_INJECTION_WINDOWS:
            m = statistics.median(clean[n])
            if m > 0:
                out[n] = statistics.median(inj[n]) / m
    return out


def two_levels(values: list[float]):
    """The clean part of a two-level counter is not unimodal.

    The correlation dummy node publishes between `corr-n-min` and `corr-n-max`, so
    the clean windows of `pub_count` sit on two levels and `median +- k * MAD`
    measures the distance BETWEEN the two levels or the spread inside just one,
    depending on how many clean windows fell on each. On seven
    `corr_broken_link` runs that inject identically the band went from
    [5.986, 11.614] to [3.496, 18.496] to [10.420, 15.700], and the verdict
    changed with it.

    The band is NOT changed: it is the same as Step's (median plus or minus
    k_gating times the MAD) and must stay the same, otherwise verify_run
    rejects runs that Step would not flag. The defect is declared next to the
    verdict.

    The largest jump between consecutive values of the clean part is looked
    for: if it splits the sample into two groups that each hold at least a
    fifth of the points, and if the jump alone is worth at least a quarter of
    the range, the two levels are there. Returns (median of the low one, median
    of the high one, how many low, how many high, top of the low one, base of
    the high one), or None.
    """
    v = sorted(values)
    if len(v) < 10 or v[-1] == v[0]:
        return None
    value_range = v[-1] - v[0]
    minimum = max(2, len(v) // 5)
    i_max, jump_max = None, 0.0
    for i in range(minimum - 1, len(v) - minimum):
        jump = v[i + 1] - v[i]
        if jump > jump_max:
            i_max, jump_max = i, jump
    if i_max is None or jump_max < 0.25 * value_range:
        return None
    low, high = v[:i_max + 1], v[i_max + 1:]
    return (statistics.median(low), statistics.median(high),
            len(low), len(high), low[-1], high[0])


# ── The culprit is a PROCESS, not a substring ───────────────────────────────
#
# Taking the rows whose node_name contains target.process_name works while the
# target is always /move_group, and fails with a drawn target: "analyzers"
# would sit inside the name of any node that contains it, and the service
# nodes of the same process (transform_listener_impl_*) would stay out. The
# culprit is the set of the nodes of the process of the target, that is the
# rows with the same pid:
#
#   1. target.pid, when it is there and appears in the pid column of the CSV:
#      all and only the rows with that pid. It is the case of the degrader and
#      of the dummy nodes.
#   2. otherwise the name: the exact node ("/" + process_name) or a node that
#      starts with that name followed by "_" (the *_private_* of MoveIt, the
#      *_sink of the dummy node), and then all the rows of the pids of those nodes.
#
# UNRESOLVED_PIDS are the values the collector writes when the pid does not
# resolve: grouping them would join nodes that have nothing in common.
UNRESOLVED_PIDS = {"", "0", "-1", "None"}


def full_node_name(n) -> str:
    return "/" + str(n or "").lstrip("/")


def culprit(rec: dict, rows: list[dict]) -> tuple[set[str], set[str], str]:
    """The pids and the nodes of the culprit process, and how they were found."""
    t = rec.get("target") or {}
    pid = t.get("pid")
    if pid is not None and str(pid) not in UNRESOLVED_PIDS:
        nodes = {r["node_name"] for r in rows if str(r.get("pid")) == str(pid)}
        if nodes:
            return {str(pid)}, nodes, "pid"
    name = t.get("process_name")
    if not name:
        return set(), set(), "none"
    base = full_node_name(name)
    by_name = {r["node_name"] for r in rows
               if r["node_name"] == base or r["node_name"].startswith(base + "_")}
    pids = {str(r.get("pid")) for r in rows if r["node_name"] in by_name} - UNRESOLVED_PIDS
    nodes = by_name | {r["node_name"] for r in rows if str(r.get("pid")) in pids}
    return pids, nodes, "name"


def median_or_none(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def check_saturation(rec: dict, anomaly_type: str, rows: list[dict],
                     w_start: int, w_end: int) -> bool:
    col = SATURATION[anomaly_type]
    if col not in rows[0]:
        print(f"  {YELLOW}!{RESET}  column {col} missing from the CSV")
        return False
    per_w: dict[int, float] = {}
    for r in rows:
        try:
            per_w.setdefault(int(r["window_id"]), float(r[col]))
        except (TypeError, ValueError):
            continue
    before = [v for w, v in per_w.items() if w < w_start]
    end = [v for w, v in per_w.items() if w_end - 3 <= w <= w_end]
    sat = ((rec.get("target") or {}).get("saturazione")) or {}
    if sat:
        print(f"  near death at {sat.get('quasi_morte_dall_onset_s')} s from the onset, "
              f"reason {sat.get('motivo')}, start {sat.get('partenza')}, "
              f"extreme {sat.get('estremo')}")
    if not before or not end:
        print(f"  {RED}KO{RESET}  not enough windows before or at near death")
        return False
    m0, m1 = median_or_none(before), median_or_none(end)
    print(f"     {col:<20} before {m0:10.1f}  at near death {m1:10.1f}  x{m1 / m0 if m0 else 0:.2f}")
    if col == "global_cpu_pct":
        cpu_threshold = SATURATION_CPU_MIN
        if sat.get("tetto_cpu"):
            cpu_threshold = SATURATION_CPU_MIN * float(sat["tetto_cpu"]) / SATURATION_PRO_CEILING
        ok = m1 >= cpu_threshold
        threshold = f"machine CPU >= {cpu_threshold:.0f}%"
    else:
        mb_threshold = SATURATION_MEM_MAX_MB
        if sat.get("pavimento_mem_mb"):
            mb_threshold = SATURATION_MEM_MAX_MB * float(sat["pavimento_mem_mb"]) / SATURATION_PRO_FLOOR_MB
        ok = m1 <= mb_threshold
        threshold = f"available memory <= {mb_threshold:.0f} MB"
    print(f"  {GREEN + 'ok' if ok else RED + 'KO'}{RESET}  {threshold} at near death")
    return ok


def print_two_levels(name: str, med: float, mad: float, clean_values: list[float]) -> None:
    """Prints the two-level warning for the clean part of a marginal, if any."""
    levels = two_levels(clean_values)
    if not levels:
        return
    low, high, n_low, n_high, top_low, base_high = levels
    in_gap = top_low < med < base_high
    where = ("in the gap between the two" if in_gap else
             "inside the " + ("low" if med <= top_low else "high") + " level")
    print(f"       {YELLOW}the clean part of {name} sits on TWO "
          f"levels{RESET}, {low:.0f} ({n_low} windows) and "
          f"{high:.0f} ({n_high}): the median {med:.0f} falls "
          f"{where}, and the MAD is {mad:.0f} against half the "
          f"distance between the levels of {(high - low) / 2:.0f}. On "
          f"two humps `median +- k * MAD` is not a normality "
          f"band")
    if abs(n_low - n_high) <= 2:
        print(f"       {YELLOW}and the count is balanced{RESET} "
              f"({n_low} against {n_high}): one more window on "
              f"one side moves the median to the other level "
              f"and the MAD goes from the spread INSIDE a level "
              f"to the distance BETWEEN the two. The verdict above is "
              f"decided by that window, not by the injection")


def check_run(run: Path) -> bool:
    print(f"\n=== {run.name} ===")

    log = run / "anomaly_log.json"
    if not log.is_file():
        print(f"  {YELLOW}!{RESET}  no anomaly_log.json: is it a baseline?")
        return True
    rec = json.loads(log.read_text())["anomalies"][0]
    logged_type = rec["anomaly_type"]
    arm = (rec.get("protocollo") or {}).get("braccio")
    anomaly_type = logged_type
    if arm == "nodo_vero" and logged_type in REAL_NODE_TWINS:
        anomaly_type = REAL_NODE_TWINS[logged_type]

    infos = sorted(glob.glob(str(run / "traces" / "session_*" / "session_info.json")))
    if not infos:
        print(f"  {RED}KO{RESET}  no session_info.json: the collector did not close")
        return False
    sess = Path(infos[-1]).parent
    info = json.loads((sess / "session_info.json").read_text())
    t0 = int(info["t0_ns"]) if "t0_ns" in info else int(info.get("start_time_ns", 0))
    w_s = float((info.get("config") or {}).get("window_seconds", 10.0))
    if not t0:
        print(f"  {RED}KO{RESET}  session_info.json without t0_ns: I cannot align the times")
        return False

    # t0_ns must be truncated to the microsecond before using it. The CSV
    # serialises window_start to the microsecond, t0_ns also has the
    # nanoseconds, and those remainders shift EVERY window by one position:
    # verified on session C, 24445 rows out of 24445 wrong with the published
    # t0, zero after truncation. Whoever aligns activity.json or
    # hri_presence.jsonl with the untruncated formula has all the labels
    # shifted by one.
    t0 = (t0 // 1000) * 1000
    w_start = int((rec["start_ns"] - t0) // (w_s * 1e9))
    w_end = int((rec["end_ns"] - t0) // (w_s * 1e9))
    described = (anomaly_type if anomaly_type == logged_type
                 else f"{logged_type} on the real node -> {anomaly_type}")
    print(f"  type {described}, injection {rec['duration_seconds']:.0f}s, "
          f"windows {w_start}-{w_end}")

    # The FALLBACK changes the mechanism, not the label. The log says so
    # (degrado.ripiego, degrado.meccanismo_effettivo) and none of the criteria
    # below looked at it: on corr_link_nodo_vero the fallback to micro-freezes
    # raises take_lat_p95_us like a broken arc, so the run passed the criterion
    # while stating something false. Measured on block 180 of the Pro on 20
    # X230.5 on /move_group_private_*, with 2884 SIGSTOP bursts
    # out of 2884 and no netem line.
    deg = rec.get("degrado") or {}
    if deg.get("ripiego"):
        mec = deg.get("meccanismo") or "?"
        mec_eff = deg.get("meccanismo_effettivo") or "?"
        print(f"  {YELLOW}!{RESET}  FALLBACK: the declared mechanism was "
              f"'{mec}', the one executed is '{mec_eff}'. The verdict below "
              f"holds for the EXECUTED mechanism, not for the label "
              f"'{logged_type}': before counting this run in its class "
              f"it must be relabelled or excluded.")
        for t in (deg.get("ripieghi_tentati") or []):
            print(f"       tried and failed: {t}")
        lim = (deg.get("parametri") or {}).get("limite_dichiarato")
        if lim:
            print(f"       limit declared by the injector: {lim}")

    csv_f = sess / "aggregated_000.csv"
    if not csv_f.is_file():
        print(f"  {YELLOW}!{RESET}  aggregated_000.csv missing: the post-processing is missing")
        return False
    with csv_f.open() as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        print(f"  {RED}KO{RESET}  empty CSV")
        return False

    wid = [int(r["window_id"]) for r in rows]
    w_min, w_max = min(wid), max(wid)
    all_ok = True

    # 1. the injection window falls inside the recording
    if w_start < w_min or w_end > w_max:
        print(f"  {RED}KO{RESET}  injection outside the recording "
              f"(windows {w_min}-{w_max}): run to redo")
        return False
    margin_before = w_start - w_min
    margin_after = w_max - w_end
    if margin_before < 6:
        print(f"  {YELLOW}!{RESET}  only {margin_before} clean windows before "
              f"the injection: few for a comparison")
        all_ok = False
    else:
        print(f"  {GREEN}ok{RESET}  {margin_before} clean windows before, "
              f"{margin_after} after")

    if anomaly_type in SATURATION:
        return check_saturation(rec, anomaly_type, rows, w_start, w_end) and all_ok

    # 2. the target process appears among the nodes
    target = (rec.get("target") or {}).get("process_name")
    culprit_pids, culprit_nodes, how = culprit(rec, rows)

    def of_culprit(r: dict) -> bool:
        # By pid when the culprit was found by pid, or by name with a resolved
        # pid; by name only if no pid resolved.
        if culprit_pids:
            return str(r.get("pid")) in culprit_pids
        return r["node_name"] in culprit_nodes

    target_pid = (rec.get("target") or {}).get("pid")
    if target and how == "name" and target_pid is not None and \
            str(target_pid) not in UNRESOLVED_PIDS:
        print(f"  {YELLOW}!{RESET}  the pid {target_pid} of the record does not appear "
              f"in the CSV: the culprit is searched by name")
    if target:
        nodes = {r["node_name"] for r in rows}
        # The node with the exact name first, then the others in order: the
        # first one is the one printed.
        present = sorted(culprit_nodes, key=lambda n: (n != full_node_name(target), n))
        if present:
            print(f"  {GREEN}ok{RESET}  target '{target}' attributed "
                  f"as {present[0]}")
        else:
            print(f"  {RED}KO{RESET}  '{target}' does not appear among the "
                  f"{len(nodes)} nodes: load not attributed, this run does not "
                  f"serve to validate the localisation")
            all_ok = False
            target = None

    # 2bis. the node hit is the drawn target. Only if the plan has drawn one:
    # without bersaglio_nodo there is nothing to compare and the run is judged
    # without this check.
    drawn = (rec.get("protocollo") or {}).get("bersaglio_nodo")
    if drawn:
        hit = (rec.get("target") or {}).get("node_name")
        if full_node_name(hit) != full_node_name(drawn):
            print(f"  {RED}KO{RESET}  the record says hit '{hit}' but "
                  f"the drawn target is '{drawn}': this run does not "
                  f"follow the protocol of the drawn target")
            all_ok = False
        else:
            print(f"  {GREEN}ok{RESET}  hit the drawn target {drawn}")

    # 3ter. the creep: monotony and instant of leaving the band
    if anomaly_type in CREEP:
        col = CREEP[anomaly_type]
        if col not in rows[0]:
            print(f"  {YELLOW}!{RESET}  column {col} missing from the CSV")
            return False
        sel = [x for x in rows if target and of_culprit(x)]
        if not sel:
            print(f"  {RED}KO{RESET}  no row for the target")
            return False
        pre, dur = [], []
        for x in sorted(sel, key=lambda r: int(r["window_id"])):
            w = int(x["window_id"])
            try:
                v = float(x[col])
            except (ValueError, KeyError):
                continue
            if w < w_start:
                pre.append(v)
            elif w <= w_end:
                dur.append((w, v))
        if len(pre) < 4 or len(dur) < 6:
            print(f"  {YELLOW}!{RESET}  not enough data: {len(pre)} clean "
                  f"windows and {len(dur)} of ramp")
            return False

        med = statistics.median(pre)
        mad = statistics.median([abs(v - med) for v in pre]) or 1e-9
        threshold = med + k_gating(col) * mad
        print(f"  {col}: baseline band up to {threshold:.2f}")
        if anomaly_type == "creep_nodo_vero" and "cpu_pct_mean" in rows[0]:
            # Context, not verdict: the tightening quota must make the target's
            # CPU GO DOWN. If it does not go down, the ramp did not bite and the
            # latency cannot rise.
            cpu_pre, cpu_dur = [], []
            for x in sel:
                w = int(x["window_id"])
                try:
                    v = float(x["cpu_pct_mean"])
                except (ValueError, KeyError):
                    continue
                (cpu_pre if w < w_start else cpu_dur if w <= w_end else []).append(v)
            a, b = median_or_none(cpu_pre), median_or_none(cpu_dur)
            if a and b is not None:
                print(f"     cpu_pct_mean of the target: clean {a:.2f}, "
                      f"ramp {b:.2f} (x{b / a:.2f}; the quota tightens, it must go down)")

        # The ramp must rise, and the honest way to say it is to compare the
        # first third with the last: a median over the whole ramp sits halfway
        # and does not tell a climb from a step.
        n = len(dur)
        first = statistics.median([v for _, v in dur[: n // 3]])
        last = statistics.median([v for _, v in dur[-(n // 3):]])
        print(f"     first third {first:>8.2f}   last third {last:>8.2f}")

        outside = [w for w, v in dur if v > threshold]
        if outside:
            when = outside[0]
            fraction = (when - w_start) / max(1, w_end - w_start)
            print(f"  {GREEN}ok{RESET}  it leaves the band at window {when}, "
                  f"that is at {fraction:.0%} of the ramp: it is the Step instant "
                  f"against which the lead of Slow Drift is measured")
            early = fraction < 0.25
            if early:
                print(f"  {YELLOW}!{RESET}  it leaves too early: Step catches it almost "
                      f"at once and the measurable lead shrinks to nothing.")
                # THE LEVER IS NOT pct_per_min, and saying so was wrong advice
                # (fixed on block 181 of the Pro). If the exit is
                # at 0% of the ramp, at the first instant the intensity is still
                # zero, so the slope has nothing to do with it: what bites is the
                # STARTING LEVEL of the quota. In the real-node arm the degrader
                # sets it equal to the measured average consumption of the target
                # (`base_cpu_frazione_di_un_core`, 0.036 of a core on 181) over a
                # 100 ms period: for a bursty process with 40 threads that is
                # already a throttling, and the take latency does x45 in the
                # first window.
                if fraction <= 0.02:
                    print("       it is the FIRST instant, when the intensity "
                          "is still zero: it is not the slope, it is the starting "
                          "level of the quota (base_cpu_frazione_di_un_"
                          "core, equal to the average consumption of the target over a "
                          "100 ms period). To get a drift instead "
                          "of a step the quota must start from a "
                          "MULTIPLE of the base and go down to it.")
                else:
                    print("       lower pct_per_min, or widen the "
                          "starting quota.")
        else:
            print("       it never leaves the band: for Step this ramp stays "
                  "inside the band for the whole recording, so "
                  "the lead over Step has no reference instant and is "
                  "reported as a censored lower bound. It is a RESULT, "
                  "not a defect of the run (decided on 17/10/2026).")
            early = False

        # THE VERDICT: a drift is a trend, so it is measured with a trend test.
        # The ratio between two thirds stays printed above as context.
        xs = [float(w) for w, _ in dur]
        ys = [v for _, v in dur]
        per_min = 60.0 / w_s if w_s else 6.0
        slope = sen_slope(xs, ys) * per_min
        tau, p_dur = mann_kendall(ys)
        slope_pre = sen_slope([float(i) for i in range(len(pre))], pre) * per_min
        _, p_pre = mann_kendall(pre)
        print(f"     slope: ramp {slope:+.3f}/min (tau {tau:+.2f}, "
              f"p {p_dur:.1e}), clean {slope_pre:+.3f}/min (p {p_pre:.2f})")
        rises = slope > 0 and p_dur < P_TREND and p_pre >= P_CLEAN
        if rises:
            print(f"  {GREEN}ok{RESET}  the ramp rises and it is a drift: monotone "
                  f"trend with p {p_dur:.1e} below {P_TREND}, and the clean part "
                  f"is flat (p {p_pre:.2f}, threshold {P_CLEAN})")
        else:
            print(f"  {RED}KO{RESET}  it is not a drift: slope {slope:+.3f}/min, "
                  f"p of the trend {p_dur:.1e} (must be below {P_TREND}), "
                  f"p of the clean part {p_pre:.2f} (must be above {P_CLEAN})")
        if outside and early:
            print(f"  {YELLOW}!{RESET}  it leaves the band at {fraction:.0%} of the "
                  f"ramp: the measurable lead shrinks, but the run stays "
                  f"usable")
        return all_ok and rises

    # 3ter. the BROKEN ARC ON THE REAL NODE: there is no sink to find, there is a
    # target throttled by netem. The ratio of the take latency is measured on
    # the nodes of the target process, with the rest of the graph as background.
    if anomaly_type in REAL_NODE_ARC:
        col, threshold = REAL_NODE_ARC[anomaly_type]
        if not target:
            print(f"  {RED}KO{RESET}  without a target I do not know on which nodes "
                  f"to measure the ratio")
            return False
        if col not in rows[0]:
            print(f"  {RED}KO{RESET}  column {col} missing from the CSV: this "
                  f"run has an old schema and the criterion does not apply")
            return False
        r = ratios_per_node(rows, col, w_start, w_end)
        of_target = {n: v for n, v in r.items() if n in culprit_nodes}
        background = sorted(v for n, v in r.items() if n not in culprit_nodes)
        if not of_target:
            print(f"  {RED}KO{RESET}  no node of the process '{target}' "
                  f"has at least {MIN_CLEAN_WINDOWS} clean windows and "
                  f"{MIN_INJECTION_WINDOWS} of injection: the ratio cannot be computed")
            return False
        node_max = max(of_target, key=lambda k: of_target[k])
        maximum = of_target[node_max]
        med_background = statistics.median(background) if background else float("nan")
        p95_background = (background[int(0.95 * (len(background) - 1))]
                          if background else float("nan"))
        print(f"  {col}: target x{maximum:.1f} on {node_max}")
        print(f"     background on {len(background)} nodes of the graph: median "
              f"x{med_background:.2f}, 95th x{p95_background:.2f}")
        if "take_lat_mean_us" in rows[0] and col != "take_lat_mean_us":
            alt = {n: v for n, v in
                   ratios_per_node(rows, "take_lat_mean_us", w_start, w_end).items()
                   if n in culprit_nodes}
            if alt:
                print(f"     for comparison, take_lat_mean_us: x{max(alt.values()):.1f}")
        if maximum >= threshold:
            print(f"  {GREEN}ok{RESET}  the arc is broken on the target: x{maximum:.1f} "
                  f"against the a priori threshold x{threshold:.0f}, with the graph "
                  f"background at x{med_background:.2f}")
        else:
            print(f"  {RED}KO{RESET}  x{maximum:.1f} below the a priori threshold "
                  f"x{threshold:.0f}: the injection does not show on the target")
            all_ok = False
        return all_ok

    # 3ter. the CROSS pair: numerator from one node, denominator from another
    if anomaly_type in CROSS_PAIRS:
        num, den, suffix = CROSS_PAIRS[anomaly_type]
        if not target:
            print(f"  {RED}KO{RESET}  without a target I do not know which pair of "
                  f"nodes to cross")
            return False
        # The source is in the process of the dummy node; the sink is the child of a
        # fork(), so it has ANOTHER pid, and it is taken by name: it starts
        # with the name of the dummy node and ends with the suffix.
        n_src = sorted(n for n in culprit_nodes if not n.endswith(suffix))
        n_dst = sorted(n for n in {r["node_name"] for r in rows}
                       if n.endswith(suffix) and
                       (n in culprit_nodes or n.startswith(full_node_name(target) + "_")))
        # The sink can appear as 'unknown_<pid>' instead of with its name. It is
        # born from a fork() and so it has the parent's command line, while the
        # collector's discovery.py resolves node -> PID looking for the node name
        # right there: 'corr_link_sink' appears nowhere and the PID is not
        # resolved. The data are there and are right, only the label is wrong.
        # The node is recognised anyway because the sink is the only one that
        # receives and never publishes: median of pub_count at zero.
        # Two windows with the right name are enough and then it is lost: the
        # count must be made on how many really cover the run, not on how many
        # labels exist.
        dst_windows = len({r["window_id"] for r in rows
                           if r["node_name"] in set(n_dst)})
        if dst_windows < 10:
            cand = []
            for n in {r["node_name"] for r in rows if
                      r["node_name"].startswith("unknown_")}:
                own = [r for r in rows if r["node_name"] == n]
                pubs, cbs = [], []
                for r in own:
                    try:
                        pubs.append(float(r[num])); cbs.append(float(r[den]))
                    except (ValueError, KeyError):
                        pass
                if len(cbs) >= 10 and median_or_none(pubs) == 0 and median_or_none(cbs) > 0:
                    cand.append(n)
            if len(cand) == 1:
                n_dst = n_dst + cand
                print(f"  {YELLOW}!{RESET}  the sink appears as {cand[0]}, not "
                      f"as '{target}_sink': the collector does not resolve the PID "
                      f"of a fork() child. The data are good, it is the label "
                      f"that is missing. Fixed in degrading_node.cpp with prctl.")
        if not n_src or not n_dst:
            print(f"  {RED}KO{RESET}  one of the two ends of the arc is missing: "
                  f"source {n_src or 'missing'}, destination "
                  f"{n_dst or 'missing'}. Without the fork() child there "
                  f"is no relationship between nodes to break")
            return False
        # The sink can change label halfway through the run: all its rows are
        # taken, whether under the real name or under 'unknown_<pid>'.
        src = n_src[0]
        dst_set = set(n_dst)
        dst = " + ".join(sorted(dst_set))

        # One row per (node, window): index by window_id and rebuild the ratio
        # only on the windows where both are present.
        a_per_w, b_per_w = {}, {}
        for x in rows:
            try:
                w = int(x["window_id"])
            except (ValueError, KeyError):
                continue
            if x["node_name"] == src:
                try:
                    a_per_w[w] = float(x[num])
                except (ValueError, KeyError):
                    pass
            elif x["node_name"] in dst_set:
                try:
                    b_per_w[w] = float(x[den])
                except (ValueError, KeyError):
                    pass

        pre_r, dur_r = [], []
        pre_n, dur_n, pre_d, dur_d = [], [], [], []
        for w in sorted(set(a_per_w) & set(b_per_w)):
            a, b = a_per_w[w], b_per_w[w]
            if b == 0:
                continue
            if w < w_start:
                pre_r.append(a / b); pre_n.append(a); pre_d.append(b)
            elif w <= w_end:
                dur_r.append(a / b); dur_n.append(a); dur_d.append(b)
        if not pre_r or not dur_r:
            print(f"  {YELLOW}!{RESET}  not enough windows in common between {src} and {dst}: "
                  f"{len(pre_r)} clean, {len(dur_r)} in injection")
            return False

        ra, rb = median_or_none(pre_r), median_or_none(dur_r)
        jump = rb / ra if ra else float("inf")
        print(f"  cross ratio {src}.{num} / {dst}.{den}:")
        print(f"     clean {ra:>10.3f}   injection {rb:>10.3f}   x{jump:.2f}")

        print("  marginals, which must stay INSIDE the baseline band:")
        marginals_still = True
        for name, node, pv, dv in ((num, src, pre_n, dur_n),
                                   (den, dst, pre_d, dur_d)):
            b = median_or_none(dv)
            if b is None or len(pv) < 4:
                continue
            med = statistics.median(pv)
            mad = statistics.median([abs(v - med) for v in pv]) or 1e-9
            k = k_gating(name)
            lo, hi = med - k * mad, med + k * mad
            inside = lo <= b <= hi
            marginals_still = marginals_still and inside
            print(f"     {GREEN if inside else YELLOW}{node}.{name:<12}{RESET} "
                  f"band [{lo:.2f}, {hi:.2f}]   injection {b:>10.2f}"
                  f"{'' if inside else '   <-- OUT of band'}")
            print_two_levels(name, med, mad, pv)

        moves = jump >= 1.3 or jump <= 0.77
        if moves and marginals_still:
            print(f"  {GREEN}ok{RESET}  the arc between the two nodes breaks while "
                  f"each of the two, seen alone, stays normal: it is the case "
                  f"the per-node models cannot see")
        elif moves and not marginals_still:
            print(f"  {YELLOW}!{RESET}  the arc breaks but one of the two marginals "
                  f"leaves the band: Step would see it by itself and the run no "
                  f"longer shows that the global model is needed")
        else:
            print(f"  {RED}KO{RESET}  the ratio between the two nodes does not move: "
                  f"the injection did not break the arc")
        return all_ok and moves and marginals_still

    # 3bis. the corr_* family: the ratio is looked at, not the marginals
    if anomaly_type in PAIRS:
        num, den = PAIRS[anomaly_type]
        if num not in rows[0] or den not in rows[0]:
            print(f"  {YELLOW}!{RESET}  columns {num} or {den} missing from the CSV")
            return False
        sel = [x for x in rows if target and of_culprit(x)]
        if not sel:
            print(f"  {RED}KO{RESET}  no row for the target: "
                  f"without the node the ratio cannot be computed")
            return False
        pre_r, dur_r = [], []
        pre_n, dur_n, pre_d, dur_d = [], [], [], []
        for x in sel:
            w = int(x["window_id"])
            try:
                a, b = float(x[num]), float(x[den])
            except (ValueError, KeyError):
                continue
            if b == 0:
                continue
            if w < w_start:
                pre_r.append(a / b); pre_n.append(a); pre_d.append(b)
            elif w <= w_end:
                dur_r.append(a / b); dur_n.append(a); dur_d.append(b)
        if not pre_r or not dur_r:
            print(f"  {YELLOW}!{RESET}  not enough data for the ratio")
            return False

        ra, rb = median_or_none(pre_r), median_or_none(dur_r)
        jump = rb / ra if ra else float("inf")
        print(f"  ratio {num}/{den} (node {target}):")
        print(f"     clean {ra:>10.3f}   injection {rb:>10.3f}   x{jump:.2f}")

        # The marginals must stay INSIDE THE BAND of the baseline, which is not
        # the same as staying still. The node varies the scale of the durations
        # on purpose, so in the baseline every metric ranges a lot and the
        # median moves even without a fault. What matters is whether the value
        # during the degradation falls inside the interval the baseline has
        # already visited: if it does, Step has no reason to flag it, and it is
        # exactly the condition that makes the anomaly invisible to a univariate
        # detector.
        #
        # The band is computed as Step computes it: median plus or minus k times
        # the median absolute deviation, with the k_gating OF THE METRIC taken
        # from configs/step_detector.yaml (3.0 for pub_count, 4.4478 for the
        # cb_*, 6.0 for cpu and rss, 8.0 for cb_count and the context
        # switches). Using the empirical percentiles would be stricter than the
        # real detector and would reject runs Step would not flag, that is
        # exactly the ones needed.
        #
        # num_threads_mean is NOT among the 13 Step metrics: there the band is an
        # estimate with the fallback k, and for corr_thread_leak it must be said
        # that on that side Step is blind because it does not look at all, not
        # because it looks and does not see.
        print("  marginals, which must stay INSIDE the baseline band:")
        marginals_still = True
        for name, pv, dv in ((num, pre_n, dur_n), (den, pre_d, dur_d)):
            b = median_or_none(dv)
            if b is None or len(pv) < 4:
                continue
            med = statistics.median(pv)
            mad = statistics.median([abs(v - med) for v in pv]) or 1e-9
            k = k_gating(name)
            lo, hi = med - k * mad, med + k * mad
            inside = lo <= b <= hi
            marginals_still = marginals_still and inside
            print(f"     {GREEN if inside else YELLOW}{name:<18}{RESET} "
                  f"band [{lo:.2f}, {hi:.2f}]   injection {b:>10.2f}"
                  f"{'' if inside else '   <-- OUT of band'}")
            print_two_levels(name, med, mad, pv)

        moves = jump >= 1.3 or jump <= 0.77
        if moves and marginals_still:
            print(f"  {GREEN}ok{RESET}  the ratio moves and the marginals "
                  f"stay still: it is exactly the case Broken Correlation needs")
        elif moves and not marginals_still:
            print(f"  {YELLOW}!{RESET}  the ratio moves but the marginals move "
                  f"too: injection too strong, Step would see it by itself "
                  f"and the run no longer shows that the pair is needed")
        else:
            print(f"  {RED}KO{RESET}  the ratio does not move: the injection "
                  f"broke no relationship")
        return all_ok and moves and marginals_still

    # 3. the metrics move
    expected = EXPECTED_COLUMNS.get(anomaly_type, DEFAULT_COLUMNS)
    columns = [c for c in expected if c in rows[0]]
    if not columns:
        print(f"  {YELLOW}!{RESET}  none of the expected columns is in the CSV")
        return all_ok
    if len(columns) < len(expected):
        # The collector CSVs without the middleware take have no take_lat_*:
        # rmw_take was not on. We go on with what is there, but it must be said,
        # because on the real node that is precisely the column that sees the
        # fault and without it the verdict can change.
        missing = ", ".join(c for c in expected if c not in rows[0])
        print(f"  {YELLOW}!{RESET}  expected columns missing from the CSV: {missing} "
              f"(collector without these columns): only "
              f"{', '.join(columns)} are looked at")
    negative = anomaly_type in NEGATIVE_CONTROLS

    # The zeros are kept: a cb_count that goes to zero during a SIGSTOP is
    # exactly the signal, discarding it would hide the only thing to see.
    def sample(node_filter: bool):
        pre, dur = {c: [] for c in columns}, {c: [] for c in columns}
        for r in rows:
            if node_filter and not of_culprit(r):
                continue
            w = int(r["window_id"])
            where = pre if w < w_start else (dur if w <= w_end else None)
            if where is None:
                continue
            for c in columns:
                try:
                    where[c].append(float(r.get(c) or ""))
                except ValueError:
                    pass
        return pre, dur

    global_only = all(c.startswith(("global_", "load_avg")) for c in columns)
    pre, dur = sample(node_filter=bool(target) and not global_only)
    scope = f"node {target}" if (target and not global_only) else "the whole host"

    # A shadow node is BORN with the injection: before it does not exist, so it
    # has no clean windows and the before/during comparison is not defined. It
    # is not a defect of the run, it is how these anomalies are made. Verified on
    # topic_subscriber_storm: /hungry_subscriber lives 7 windows, all inside the
    # injection, with 169% CPU and 816 MB. The run was good and this script said
    # "not enough data".
    if target and not global_only and not any(pre[c] for c in columns):
        print(f"  {GREEN}ok{RESET}  '{target}' is born with the injection: no "
              f"clean window under its name, the absolute values are looked at")
        alive = False
        for c in columns:
            b = median_or_none(dur[c])
            if b is None:
                print(f"     {c:<18} no data")
                continue
            # Rough thresholds, they only serve to tell "the process does
            # something" from "the process exists and sits still".
            threshold = {"cpu_pct_mean": 10.0, "cpu_pct_max": 10.0,
                         "rss_mb_mean": 50.0, "rss_mb_max": 50.0,
                         "num_threads_mean": 2.0}.get(c, 0.0)
            strong = b > threshold
            alive = alive or strong
            print(f"     {GREEN if strong else YELLOW}{c:<18}{RESET} "
                  f"during the injection {b:>10.2f}")
        if not alive:
            print(f"  {YELLOW}!{RESET}  the process exists but sits still: "
                  f"the injection did not do what it should")
        return all_ok and alive

    print(f"  change ({scope}):")
    moved = False
    for c in columns:
        a, b = median_or_none(pre[c]), median_or_none(dur[c])
        if a is None or b is None:
            print(f"     {c:<16} not enough data")
            continue
        # Wide threshold on purpose: tried on a fake window taken at random
        # inside session C, two metrics of /amcl already moved by 25% from noise
        # alone. An injected anomaly must do much more: a saturated core or a
        # 500 ms callback more than doubles. Below doubling nothing is said
        # here, it is Step with its bands that must decide, not this script.
        if a == 0:
            factor = "from zero" if b > 0 else "still at zero"
            strong = b > 0
        else:
            r = b / a
            factor = f"x{r:.2f}"
            strong = r >= 2.0 or r <= 0.5
        if strong:
            moved = True
        # In a negative control green is the metric that does NOT move.
        good = (not strong) if negative else strong
        print(f"     {GREEN if good else YELLOW}{c:<16}{RESET} "
              f"clean {a:>10.2f}  injection {b:>10.2f}   {factor}")
    if negative:
        if moved:
            print(f"  {RED}KO{RESET}  negative control failed: a metric "
                  f"doubles or halves during a fake run. The mere attachment "
                  f"of the degrader disturbs the target, or the window is "
                  f"contaminated by something else: the positives of this block "
                  f"are not attributable to the fault")
            return False
        print(f"  {GREEN}ok{RESET}  negative control: no metric must "
              f"move, and none doubles or halves (same yardstick as the "
              f"positives)")
        return all_ok
    if not moved:
        print(f"  {YELLOW}!{RESET}  no metric doubles or halves: "
              f"injection too weak, wrong target, or signal "
              f"visible only to the Step bands")
        all_ok = False

    return all_ok


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    run_dirs = [Path(a) for a in sys.argv[1:] if Path(a).is_dir()]
    if not run_dirs:
        print("no valid folder", file=sys.stderr)
        return 2
    outcomes = [check_run(d) for d in sorted(run_dirs)]
    good = sum(1 for e in outcomes if e)
    print(f"\n{good}/{len(outcomes)} usable runs")
    return 0 if good == len(outcomes) else 1


if __name__ == "__main__":
    sys.exit(main())
