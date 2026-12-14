#!/usr/bin/env python3
"""
cohabitation_sentinel.py - two arms against exogenous load on the laptop.

##############################################################################
# WHY IT EXISTS
##############################################################################
The investigation of block 19
closed like this: the sequential false alarms on the baselines of blocks 19 and
20 are not a node gone mad and not a flaw of the method, they are
CONTAMINATION. On the RECORDING machine (the simulation laptop, i7-12700H, 20
logical cores, 31.0 GB, the sim in a docker container) processes appeared
OUTSIDE the traced ROS graph: in block 19 from window 67 out of 92 the global
CPU rises from 29 to 42%, the global RAM from 16.6 to 28%, the load from 6.5
to 10.8, while the ROS nodes stay still (sum of the RSS of the nodes 12922 ->
12923 MB, total callbacks slightly down). The callback latencies rise by
13-18% on the five most hit nodes and the sequential detector, rightly, rings.
In block 20 the same signature sits in windows 0-51, that is inside the
calibration.

A gate in the preflight alone would NOT have saved block 19, because there the
disturbance arrived eleven minutes after the start. That is why there are two
arms.

  ARM A, the gate: before recording, it watches the machine for a declared
  time and says whether it is quiet enough. It runs on the laptop, inside the
  container, so only the standard library plus psutil if present.

  ARM B, the judge: after the recording, on the data, it reads the machine
  columns already present in the windows and says whether the recording was
  cohabited, with the incriminated windows and the severity.

##############################################################################
# THE RULE, AND WHY THIS ONE (a priori thresholds)
##############################################################################
The criterion is NOT an absolute CPU level. The sim consumes a lot of it by
itself and it changes from sitting to sitting: the medians of global CPU of the
six baselines b15-b20 lie between 27.1 and 33.8%, and the level alone separates
nothing. The criterion is the STATIONARITY of the machine, with a veto.

  1. We look for the CONTIGUOUS STRETCH of windows in which the machine is in a
     regime different from the rest of the recording (median of the stretch
     minus median of the rest), separately for global RAM and global CPU. The
     stretch lasts at least 9 windows (90 s, below that it is not a regime, it
     is a spike) and at most half the recording (beyond that, the "rest" is no
     longer the reference), and it must be FULL: at least two thirds of its
     windows beyond half of the shift, otherwise five spike windows inside a
     stretch of nine would move its median and a spike is not a regime.

  2. It rejects only if RAM and CPU move TOGETHER and IN THE SAME DIRECTION. An
     occupant that weighs on the machine takes memory and cores together; when
     it leaves it releases them together. It serves not to reject whoever only
     allocates memory: in run 01 of block 15 the global RAM makes a 1.4 GB step
     at window 38 with CPU and load still and the latencies of the nodes are not
     affected.

  3. ROS GRAPH VETO. If on the suspect stretch the sum of the RSS of the traced
     nodes explains at least HALF of the movement of the global RAM, or the sum
     of the CPU of the nodes (divided by the logical cores) explains at least
     HALF of the movement of the global CPU, then the load belongs to the
     MEASURED SYSTEM and it is not cohabitation: it is the injected fault, or
     the sim. It is the distinction needed, the fault is inside the graph and
     the cohabitation outside. On block 19 the veto does not fire: RSS of the
     nodes +2.4 MB against +2312 MB of machine, CPU of the nodes +1.01 machine
     points against +6.77.

##############################################################################
# THE THRESHOLDS, WHERE THEY COME FROM (never calibrated on b19 and b20)
##############################################################################
Calibration population: the four baselines of the CLEAN blocks 15, 16, 17 and
18. They are the only runs whose cleanliness is certified by two tests
independent of this one: the end/start ratios of the latencies of the nodes
stay within 4% (indagine_b19, table of point 3) and the Step lane measures
0.2228-0.2778 of cells out of band against 0.4044 of b19.

Maximum measured on those four baselines, with the statistic of point 1:

    RAM shift of the worst stretch : 0.53 percentage points (b18, windows 17-35)
    CPU shift of the worst stretch : 0.90 percentage points (b17, windows 71-79)

Declared rule: threshold = 2 times the clean maximum, rounded up to the half
point. So

    RAM_THRESHOLD_PP = 1.5   (2 x 0.53 = 1.06 -> 1.5; margin 2.8 times on clean)
    CPU_THRESHOLD_PP = 2.0   (2 x 0.90 = 1.80 -> 2.0; margin 2.2 times on clean)

Severity: score = min(ram_shift/1.5 ; cpu_shift/2.0), zero if the two
directions disagree or if the veto fires.

    score < 1        QUIETA      the recording is valid
    1 <= s < 2       SOSPETTA    it is marked, not thrown away
    s >= 2           COABITATA   it is marked, declared in NOTE.md and in the paper

The factor 2 on the threshold and the factor 2 on the severity are chosen
BEFORE looking at b19 and b20, and were not touched afterwards. What they
produce is said by the SUMMARY of the lane: b19 baseline 3.38 and b20 baseline
2.48, both COABITATA; the 28 runs of blocks 15-18 stay below 0.45 except 01 and
02 of block 18, which turn out to be a real event straddling the two
recordings (RAM +8.0 points with the RSS of the nodes still, 17:13:56-17:22:32
of, continuous across the 65 s of pause between the two recordings).

##############################################################################
# THE THRESHOLDS OF ARM A
##############################################################################
The gate works on one minute, not on a quarter of an hour, and on one minute
the clean machine moves much more.

Calibration statistic, REDONE BY THE CHECK because the numbers
written here could not be reproduced with the declared recipe. Exact
recipe, so anybody can redo it: on the 28 runs of blocks 15-18, sliding windows
6 windows of 10 s wide (60 s) with step 1, index i from 0 to n-7, 3466 samples
in all; occupied RAM = total_ram - global_ram_avail_mb; for each sample, median
of the last two minus median of the first two (it is the same arithmetic as
judge_sample with n=6, third=2).

    difference of occupied RAM   p50 -0.3 MB   p95 73 MB   p99 399 MB
                                 p99.9 1643 MB   max 2896 MB
    CPU shift                    p50 +0.02 pp  p95 1.07 pp  p99 3.46 pp
                                 p99.9 6.24 pp   max 10.27 pp

The thresholds did NOT change: they stay those fixed, and the redone
percentiles confirm them where they were.

    A_RAM_MB   = 600   between the p99 (399 MB) and the p99.9 (1643 MB) of the
                       clean data: it stops 0.55% of the clean minutes. Only the
                       GROWTH is looked at: whoever frees memory is not an
                       occupant arriving.
    A_CPU_PP   = 6.0   about the p99.9 of the clean data (6.24 points over 3466
                       minutes); here the absolute value is looked at, because on
                       one minute even a CPU drop means a non-stationary machine.
                       It stops 0.32% of the clean minutes.
    A_LOAD     = 9.0 with ratio load1/load15 >= 1.25, and BOTH are needed
                       (of the 28 clean preflights only one exceeds 9.0, and it
                        is 01 of block 18, which this same sentinel flags; the
                        maximum clean ratio is 1.22)
    A_AVAIL_MB = 6144  safety floor, not calibrated: below 6 GB free the
                       container and the trace have no margin

Mind the load rule, and the check confirmed it number by number: 9.0 sits
BELOW the clean maximum (9.29) and 1.25 sits 3 hundredths ABOVE the maximum
clean ratio (1.22). It is the conjunction that never makes the rule fire on
the 28 clean preflights, and the only preflight that makes it fire, block 20,
does so by 6 hundredths of ratio. Practically no margin: it is a declared rule,
not a demonstrated capability.

All the RAM measurements of arm A are in MiB, as the collector writes them
(vm.available / 1024 / 1024 in system_metrics.py): psutil and the /proc
fallback must give the same number.

Honesty about the gate: on a single minute the separation between clean and
dirty does NOT exist in a clear-cut way, and the gate is not a fine detector.
The preflight of block 20 (load 9.86 rising, 1m/15m 1.28) sits just above every
clean preflight, and the preflight of block 19 (5.91 flat) was entirely normal
because the disturbance had yet to arrive. The gate serves not to start on a
machine already occupied; saying whether the recording is good is arm B's job.

##############################################################################
# THE THIRD VERDICT OF ARM B: CONTAMINATA
##############################################################################
The rule above judges only the load FOREIGN to the ROS graph, and that is right
for the laptop. On the robot however something else happened. In blocks 23
and 26 of campaign 2 on the TIAGo Pro (14 and), during the run
cpu_gradino_nodo_vero, PAL's metrics daemon /statsdcc grew from 0.9 GB to 27 GB
of RSS in 400 s (27256 MB in 23, 27128 MB in 26), the machine RAM went to 99%
with 177-351 MB free (19 and 23 windows above 80%), then statsdcc died and RAM
went back to 21%. In 23 it had already started in the run creep_nodo_vero
(13413 MB in the last ten windows). The ROS graph veto did its job: /statsdcc
is a traced node, its RSS explains all the movement of the global RAM, and the
verdict was QUIETA with d_ram_pp 77 and 78. But a machine reclaiming pages at
400 MB free is a different machine: the latencies of those windows are not the
robot's, and the sentinel must say so even if the culprit is inside the graph.

It is a real grey failure of the robot, not injected, and memory_monitor.sh of
 had already seen it once (statsdcc at 26 GB after hri_memory_leak).
Verdict CONTAMINATA when at least one of the three holds, in at least one
window:

    C_RAM_PCT   = 80     global_ram_pct above 80: on the Pro (31.9 GB) that is
                         6.4 GB free, that is the floor A_AVAIL_MB of arm A
                         (6144 MB) said as a percentage. It sits 50 points above
                         the clean median of the robot (21% outside the stretch
                         in blocks 23 and 26, 28-30% in 24) and 18 below the 98%
                         from which the free RAM goes below one gigabyte. In 26
                         the climb of statsdcc crosses 35-80% in 17 windows and
                         then holds 23 above 80; in 23 it is above 80 from window
                         4, for 19 windows
    C_RSS_MB    = 5000   a traced node or process with rss_mb_mean above 5000
                         MB: the largest process of the Pro in clean regime is
                         /rgbd_container at 1328 MB (block 26), and 5 GB is almost
                         four times that; statsdcc at 13 GB in 23/02 and at 27 GB
                         in 23/03 and 26/03 exceeds it
    C_AVAIL_MB  = 1500   global_ram_avail_mb below 1500: the same threshold as
                         memory_monitor.sh (SOGLIA_MB), below which the
                         kernel swaps and the latencies are no longer the
                         robot's; in 24, clean, the minimum is 22352 MB

The three thresholds are a priori, chosen on the numbers of
blocks 23, 24 and 26 as they are, and were not calibrated against anything
else: block 24 (clean, maximum RAM 29.9%, no process above 1328 MB) stays
QUIETA, 23/02, 23/03 and 26/03 become CONTAMINATA. The verdict CONTAMINATA wins
over the other three; the cohabitation one stays in the JSON as
verdetto_coabitazione, with its score, so nothing is lost. The summary lines of
the runs not contaminated are the same as before, byte for byte.

Exit code 4. Whoever reads the code (run_block.sh, archive_block.sh) must have
the case: a contaminated run is marked in REGISTRO_RACCOLTA.md and in NOTE.md,
and if possible redone.

##############################################################################
# INTERFACE KEPT
##############################################################################
The verdict values (QUIETA, SOSPETTA, COABITATA, CONTAMINATA, INDECIDIBILE,
OCCUPATA), the keys of the coabitazione.json and of the arm A JSON, the reason
texts written into them and the CLI flags are on-disk or command-line
interface and keep their names. The text printed by arm B is pasted verbatim
into the block's NOTE.md by archive_block.sh (and the NOTE.md of the clean
blocks must stay identical), so it is kept as it was too.

##############################################################################
# USAGE
##############################################################################
Arm A, on the laptop, inside the container:

    python3 robot/cohabitation_sentinel.py
    python3 robot/cohabitation_sentinel.py --secondi 180
    python3 robot/cohabitation_sentinel.py --avvisa-e-basta

Arm B, where the analysis is done:

    python3 robot/cohabitation_sentinel.py --verifica <run>
    python3 robot/cohabitation_sentinel.py --verifica <block>
    python3 robot/cohabitation_sentinel.py --verifica <aggregated_000.csv>

Exit codes: 0 quiet, 1 suspect, 2 cohabited, 3 usage error or unreadable
data, 4 contaminated. With --avvisa-e-basta arm A always exits 0.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

VERSION = "1.1.0"
CALIBRATION_DATE = "2026-08-14"
CONTAMINATION_DATE = "2026-09-16"

# ── thresholds of arm B (see the header) ──
RAM_THRESHOLD_PP = 1.5
CPU_THRESHOLD_PP = 2.0
VETO_SHARE = 0.5          # fraction of the movement explained by the ROS graph
MIN_WINDOWS = 9           # 90 s: below that it is not a regime, it is a spike
SUSPECT_SEVERITY = 1.0
COHABITED_SEVERITY = 2.0

# ── contamination thresholds of the machine (see the header) ──
C_RAM_PCT = 80.0          # global_ram_pct above this in at least one window
C_RSS_MB = 5000.0         # a traced process with rss_mb_mean above this
C_AVAIL_MB = 1500.0       # global_ram_avail_mb below this in at least one window
CONTAMINATED_EXIT_CODE = 4

# ── thresholds of arm A (see the header) ──
A_RAM_MB = 600.0
A_CPU_PP = 6.0
A_LOAD = 9.0
A_LOAD_RATIO = 1.25
A_AVAIL_MB = 6144.0

# ── column names: looked up in the data, not taken for granted ──
CPU_NAMES = ("global_cpu_pct", "cpu_pct_global", "sys_cpu_pct", "host_cpu_pct")
RAM_NAMES = ("global_ram_pct", "ram_pct_global", "sys_ram_pct", "host_ram_pct")
AVAIL_NAMES = ("global_ram_avail_mb", "ram_avail_mb", "mem_available_mb")
LOAD_NAMES = ("load_avg_1m", "loadavg_1m", "load_1m", "load")
LOAD5_NAMES = ("load_avg_5m", "loadavg_5m", "load_5m")
FREQ_NAMES = ("cpu_freq_ghz", "cpu_freq_mhz")
GPU_NAMES = ("gpu_util_pct", "gpu_mem_used_mb", "gpu_temp_c")
RSS_NAMES = ("rss_mb_mean", "rss_mb", "rss_mb_max")
NODE_CPU_NAMES = ("cpu_pct_mean", "cpu_pct", "cpu_pct_max")
WINDOW_NAMES = ("window_id", "window", "win_id")
NODE_NAMES = ("node_name", "node", "nodo")

BLD = "\033[1m"; GRN = "\033[0;32m"; YEL = "\033[0;33m"; RED = "\033[0;31m"; NC = "\033[0m"
if not sys.stdout.isatty() or os.environ.get("NO_COLOR"):
    BLD = GRN = YEL = RED = NC = ""


# ═══════════════════════════════════════════════════════════════════════════
# common helpers
# ═══════════════════════════════════════════════════════════════════════════

def median(v):
    s = sorted(v)
    n = len(s)
    if n == 0:
        return float("nan")
    m = n // 2
    return float(s[m]) if n % 2 else (s[m - 1] + s[m]) / 2.0


def quantile(v, q):
    s = sorted(v)
    if not s:
        return float("nan")
    i = q * (len(s) - 1)
    lo = int(i)
    hi = min(lo + 1, len(s) - 1)
    return float(s[lo] + (s[hi] - s[lo]) * (i - lo))


def first_column(header, candidates):
    for c in candidates:
        if c in header:
            return c
    return None


def to_number(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if v != v:
        return None
    return v


# ═══════════════════════════════════════════════════════════════════════════
# ARM B - the judge, on the data
# ═══════════════════════════════════════════════════════════════════════════

class Windows:
    """Per-window series derived from an aggregated_*.csv."""

    def __init__(self, csv_path: Path):
        self.path = Path(csv_path)
        self.machine_columns = []
        with self.path.open(newline="") as fh:
            reader = csv.DictReader(fh)
            header = reader.fieldnames or []
            c_win = first_column(header, WINDOW_NAMES)
            c_cpu = first_column(header, CPU_NAMES)
            c_ram = first_column(header, RAM_NAMES)
            c_avail = first_column(header, AVAIL_NAMES)
            c_load = first_column(header, LOAD_NAMES)
            c_freq = first_column(header, FREQ_NAMES)
            c_rss = first_column(header, RSS_NAMES)
            c_ncpu = first_column(header, NODE_CPU_NAMES)
            c_node = first_column(header, NODE_NAMES)
            if c_win is None or c_cpu is None or c_ram is None:
                raise ValueError(
                    f"{self.path}: the machine columns are missing "
                    f"(looked for {WINDOW_NAMES}, {CPU_NAMES}, {RAM_NAMES})")
            for _name, cand in (("cpu", CPU_NAMES), ("ram", RAM_NAMES),
                                ("ram_libera", AVAIL_NAMES), ("load", LOAD_NAMES),
                                ("load5", LOAD5_NAMES), ("freq", FREQ_NAMES)):
                found = first_column(header, cand)
                if found:
                    self.machine_columns.append(found)
            for g in GPU_NAMES:
                if g in header:
                    self.machine_columns.append(g)

            raw = {}
            for row in reader:
                w = row.get(c_win)
                try:
                    w = int(float(w))
                except (TypeError, ValueError):
                    continue
                d = raw.setdefault(w, {"cpu": [], "ram": [], "lib": [],
                                       "load": [], "freq": [],
                                       "rss": 0.0, "cpun": 0.0, "nodi": 0,
                                       "rss_max": (0.0, "", "")})
                for key, col in (("cpu", c_cpu), ("ram", c_ram),
                                 ("lib", c_avail), ("load", c_load),
                                 ("freq", c_freq)):
                    if col:
                        v = to_number(row.get(col))
                        if v is not None:
                            d[key].append(v)
                node = str(row.get(c_node, "")) if c_node else ""
                if c_rss:
                    # The largest process of the window, for the contamination
                    # verdict: here the unknown_<pid> COUNT,
                    # because a 27 GB process weighs on the machine even
                    # without a name. In the sum below instead they stay out.
                    v = to_number(row.get(c_rss))
                    if v is not None and v > d["rss_max"][0]:
                        d["rss_max"] = (v, node, str(row.get("pid", "")))
                if node.startswith("unknown_"):
                    # dataset rule: the unattributed PIDs are not nodes
                    continue
                if c_rss:
                    v = to_number(row.get(c_rss))
                    if v is not None:
                        d["rss"] += v
                if c_ncpu:
                    v = to_number(row.get(c_ncpu))
                    if v is not None:
                        d["cpun"] += v
                d["nodi"] += 1

        self.windows = sorted(raw)
        self.cpu = [median(raw[w]["cpu"]) for w in self.windows]
        self.ram = [median(raw[w]["ram"]) for w in self.windows]
        self.avail = [median(raw[w]["lib"]) if raw[w]["lib"] else float("nan")
                      for w in self.windows]
        self.load = [median(raw[w]["load"]) if raw[w]["load"] else float("nan")
                     for w in self.windows]
        self.rss = [raw[w]["rss"] for w in self.windows]
        self.rss_max = [raw[w]["rss_max"] for w in self.windows]
        self.node_cpu = [raw[w]["cpun"] for w in self.windows]
        self.nodes = [raw[w]["nodi"] for w in self.windows]

        # Total RAM of the machine: available / (1 - percentage/100). On the real
        # data it gives 31709 MB on every row of the six baselines, that is the
        # 31.0 GB of the laptop.
        tot = []
        for avail, pct in zip(self.avail, self.ram):
            if avail == avail and pct == pct and pct < 99.0:
                tot.append(avail / (1.0 - pct / 100.0))
        self.ram_total_mb = median(tot) if tot else float("nan")

    def __len__(self):
        return len(self.windows)

    def truncate_before(self, onset_ns: int) -> int:
        """Keeps only the windows that end before the onset. Returns how many.

        For the satura_* types: after the
        onset the RAM going down and the CPU going up ARE the fault, and judging
        them here would give CONTAMINATA to every successful run. The question
        of the sentinel, that is whether somebody else cohabited with the stack,
        is asked on the stretch before.
        """
        end = {}
        with self.path.open(newline="") as fh:
            for row in csv.DictReader(fh):
                try:
                    w = int(float(row.get("window_id")))
                    t = row.get("window_end") or ""
                    ns = int(datetime.fromisoformat(t).timestamp() * 1e9)
                except (TypeError, ValueError):
                    continue
                end.setdefault(w, ns)
        keep = [i for i, w in enumerate(self.windows) if end.get(w, 0) and end[w] <= onset_ns]
        for name in ("windows", "cpu", "ram", "avail", "load", "rss", "rss_max",
                     "node_cpu", "nodes"):
            v = getattr(self, name)
            setattr(self, name, [v[i] for i in keep])
        return len(keep)


def find_logical_cores(start: Path, default: int = 20):
    """The logical cores serve to convert the CPU of the nodes into machine points.

    They are read from provenance_pre.json if present (it is the file the
    collector writes next to the run). If not, the DECLARED default is used: 20,
    the cores of the simulation laptop. The ROS graph veto changes no verdict on
    any of the 42 historical runs with 8, 20 or 32 cores. The source string
    ("predefinito dichiarato" for the default) goes into the JSON.
    """
    p = Path(start).resolve()
    for _ in range(5):
        cand = p / "provenance_pre.json"
        if cand.is_file():
            try:
                j = json.loads(cand.read_text())
                n = int((j.get("host") or {}).get("cpu_cores_logical") or 0)
                if n > 0:
                    return n, str(cand)
            except Exception:
                pass
        if p.parent == p:
            break
        p = p.parent
    return default, "predefinito dichiarato"


def candidate_lengths(n, lmin):
    """Geometric grid of lengths between lmin and n/2, both ends included."""
    lmax = max(lmin, n // 2)
    out = []
    L = lmin
    while L <= lmax:
        out.append(int(L))
        L = max(L + 1, L * 1.3)
    if lmax not in out:
        out.append(int(lmax))
    return sorted(set(x for x in out if lmin <= x <= lmax and n - x >= lmin))


def worst_stretch(series, lmin):
    """Contiguous stretch whose median deviates most from the median of the rest.

    Returns (shift, start, end_excluded). Length between lmin and n/2, so the
    stretch is always the minority and the "rest" stays the reference.

    The stretch must be FULL: at least two thirds of its windows sit beyond half
    of the shift. Without this constraint five spike windows inside a stretch of
    nine are enough to move its median, and a spike is not a regime: the
    contamination lasts minutes, not a breath.
    """
    n = len(series)
    if n < 2 * lmin:
        return 0.0, 0, 0
    best = (0.0, 0, 0)
    best_fullness = 0.0
    for L in candidate_lengths(n, lmin):
        for lo in range(0, n - L + 1):
            hi = lo + L
            inside = series[lo:hi]
            outside = series[:lo] + series[hi:]
            if len(outside) < lmin:
                continue
            m_out = median(outside)
            d = median(inside) - m_out
            if abs(d) < 1e-9 or abs(d) < abs(best[0]) - 1e-9:
                continue
            limit = m_out + 0.5 * d
            full = sum(1 for v in inside
                       if (v >= limit if d > 0 else v <= limit))
            fullness = full / float(len(inside))
            if fullness * 3 < 2.0:
                continue
            # at equal shift the PUREST stretch wins: a clean step sits entirely
            # inside the disturbance, not across its edge
            if (abs(d) > abs(best[0]) + 1e-9) or (fullness > best_fullness):
                best = (d, lo, hi)
                best_fullness = fullness
    return best


def shift_on(series, lo, hi):
    inside = series[lo:hi]
    outside = series[:lo] + series[hi:]
    if not inside or not outside:
        return 0.0
    return median(inside) - median(outside)


def extend_stretch(series, lo, hi):
    """Widens the stretch as long as the windows stay beyond half of the shift.

    The score is computed on the WORST stretch, which is the statistic the
    thresholds are calibrated on. But to tell the reader which windows to look
    at, the real extent of the disturbance is needed, not its core: on the
    baseline of block 19 the core is 83-91, the disturbance starts at 67.
    """
    n = len(series)
    inside = median(series[lo:hi])
    outside = median(series[:lo] + series[hi:])
    shift = inside - outside
    if abs(shift) < 1e-9:
        return lo, hi
    limit = outside + 0.5 * shift
    beyond = (lambda v: v >= limit) if shift > 0 else (lambda v: v <= limit)
    i = lo
    while i > 0 and beyond(series[i - 1]):
        i -= 1
    j = hi
    while j < n and beyond(series[j]):
        j += 1
    return i, j


def ranges(windows):
    """[20, 21, 22, 30] -> "20-22,30": the hit windows, compact."""
    if not windows:
        return "-"
    pieces = []
    start = prev = windows[0]
    for w in windows[1:]:
        if w == prev + 1:
            prev = w
            continue
        pieces.append(f"{start}-{prev}" if prev != start else f"{start}")
        start = prev = w
    pieces.append(f"{start}-{prev}" if prev != start else f"{start}")
    return ",".join(pieces)


def judge_contamination(f: Windows):
    """The third verdict: did the machine run out of memory?

    Three conditions, per window, each enough by itself: global RAM above
    C_RAM_PCT, available RAM below C_AVAIL_MB, a traced process with mean RSS
    above C_RSS_MB. There is no minimum number of windows: a window at 400 MB
    free is already a window in which the latencies are not the robot's. The
    reason texts go into the JSON and are kept as they were.
    """
    over_ram, under_avail, over_rss = [], [], []
    ram_max = (float("-inf"), None)
    avail_min = (float("inf"), None)
    rss_max = (0.0, "", "", None)
    for w, pct, avail, (rss, node, pid) in zip(f.windows, f.ram, f.avail, f.rss_max):
        if pct == pct:
            if pct > ram_max[0]:
                ram_max = (pct, w)
            if pct > C_RAM_PCT:
                over_ram.append(w)
        if avail == avail:
            if avail < avail_min[0]:
                avail_min = (avail, w)
            if avail < C_AVAIL_MB:
                under_avail.append(w)
        if rss > rss_max[0]:
            rss_max = (rss, node, pid, w)
        if rss > C_RSS_MB:
            over_rss.append(w)
    hit = sorted(set(over_ram) | set(under_avail) | set(over_rss))
    reasons = []
    if over_ram:
        reasons.append(f"RAM globale oltre {C_RAM_PCT:.0f}% in {len(over_ram)} finestre "
                       f"(massimo {ram_max[0]:.1f}% alla finestra {ram_max[1]})")
    if under_avail:
        reasons.append(f"RAM libera sotto {C_AVAIL_MB:.0f} MB in {len(under_avail)} finestre "
                       f"(minimo {avail_min[0]:.0f} MB alla finestra {avail_min[1]})")
    if over_rss:
        reasons.append(f"{rss_max[1] or 'pid ' + rss_max[2]} a {rss_max[0]:.0f} MB di RSS "
                       f"alla finestra {rss_max[3]}, oltre {C_RSS_MB:.0f} in "
                       f"{len(over_rss)} finestre")
    return {
        "contaminata": bool(hit),
        "motivi": reasons,
        "finestre_colpite": ranges(hit),
        "n_finestre_colpite": len(hit),
        "ram_pct_max": round(ram_max[0], 2) if ram_max[1] is not None else None,
        "finestra_ram_pct_max": ram_max[1],
        "n_finestre_ram_oltre": len(over_ram),
        "ram_avail_min_mb": round(avail_min[0], 1) if avail_min[1] is not None else None,
        "finestra_ram_avail_min": avail_min[1],
        "n_finestre_libera_sotto": len(under_avail),
        "rss_max_mb": round(rss_max[0], 1),
        "processo_rss_max": rss_max[1] or None,
        "pid_rss_max": rss_max[2] or None,
        "finestra_rss_max": rss_max[3],
        "n_finestre_rss_oltre": len(over_rss),
        "soglie": {"ram_pct": C_RAM_PCT, "rss_mb": C_RSS_MB,
                   "ram_avail_mb": C_AVAIL_MB},
        "data_soglie": CONTAMINATION_DATE,
    }


def apply_contamination(outcome: dict, f: Windows) -> dict:
    """Adds the contamination judgement and, if it fires, makes the CONTAMINATA
    verdict win while keeping the cohabitation one."""
    cont = judge_contamination(f)
    outcome["contaminazione"] = cont
    outcome["verdetto_coabitazione"] = outcome["verdetto"]
    if cont["contaminata"]:
        outcome["verdetto"] = "CONTAMINATA"
    return outcome


def judge_windows(f: Windows, logical_cores: int):
    """Applies the rule declared at the head of the file. Returns a dictionary."""
    n = len(f)
    lmin = max(MIN_WINDOWS, n // 10)
    outcome = {
        "finestre": n,
        "finestre_min_tratto": lmin,
        "ram_totale_mb": round(f.ram_total_mb, 1) if f.ram_total_mb == f.ram_total_mb else None,
        "core_logici": logical_cores,
    }
    if n < 2 * lmin:
        outcome.update(verdetto="INDECIDIBILE", punteggio=0.0,
                       motivo=f"solo {n} finestre, ne servono almeno {2 * lmin}")
        return apply_contamination(outcome, f)

    d_ram, lo_r, hi_r = worst_stretch(f.ram, lmin)
    d_cpu, lo_c, hi_c = worst_stretch(f.cpu, lmin)

    candidates = []
    for (lo, hi, origin) in ((lo_r, hi_r, "ram"), (lo_c, hi_c, "cpu")):
        s_ram = shift_on(f.ram, lo, hi)
        s_cpu = shift_on(f.cpu, lo, hi)
        s_load = shift_on(f.load, lo, hi) if any(v == v for v in f.load) else float("nan")
        s_rss = shift_on(f.rss, lo, hi)
        s_ncpu = shift_on(f.node_cpu, lo, hi)
        s_ram_mb = (s_ram / 100.0 * f.ram_total_mb
                    if f.ram_total_mb == f.ram_total_mb else float("nan"))
        s_ncpu_pp = s_ncpu / float(logical_cores)

        # ROS graph veto: how much of the movement belongs to the traced nodes
        q_ram = (s_rss / s_ram_mb) if abs(s_ram_mb) > 1e-6 else 0.0
        q_cpu = (s_ncpu_pp / s_cpu) if abs(s_cpu) > 1e-6 else 0.0
        veto = (q_ram >= VETO_SHARE) or (q_cpu >= VETO_SHARE)

        agree = (s_ram * s_cpu) > 0
        if not agree:
            score = 0.0
            reason = "RAM e CPU si muovono in versi opposti"
        elif veto:
            score = 0.0
            reason = ("il grafo ROS spiega il movimento "
                      f"(RSS {q_ram * 100:.0f}%, CPU nodi {q_cpu * 100:.0f}%)")
        else:
            score = min(abs(s_ram) / RAM_THRESHOLD_PP, abs(s_cpu) / CPU_THRESHOLD_PP)
            reason = "macchina fuori regime, grafo ROS fermo"
        origin_series = f.ram if origin == "ram" else f.cpu
        elo, ehi = extend_stretch(origin_series, lo, hi)
        candidates.append({
            "origine": origin, "da": f.windows[lo], "a": f.windows[hi - 1],
            "lunghezza": hi - lo,
            "estensione_da": f.windows[elo], "estensione_a": f.windows[ehi - 1],
            "estensione_lunghezza": ehi - elo,
            "scarto_ram_pp": round(s_ram, 3),
            "scarto_ram_mb": round(s_ram_mb, 1) if s_ram_mb == s_ram_mb else None,
            "scarto_cpu_pp": round(s_cpu, 3),
            "scarto_load": round(s_load, 3) if s_load == s_load else None,
            "scarto_rss_nodi_mb": round(s_rss, 1),
            "scarto_cpu_nodi_pp_macchina": round(s_ncpu_pp, 3),
            "quota_ram_dei_nodi": round(q_ram, 3),
            "quota_cpu_dei_nodi": round(q_cpu, 3),
            "veto_grafo_ros": bool(veto),
            "punteggio": round(score, 3),
            "motivo": reason,
        })

    candidates.sort(key=lambda c: c["punteggio"], reverse=True)
    chosen = candidates[0]
    p = chosen["punteggio"]
    if p >= COHABITED_SEVERITY:
        verdict = "COABITATA"
    elif p >= SUSPECT_SEVERITY:
        verdict = "SOSPETTA"
    else:
        verdict = "QUIETA"

    outcome.update({
        "verdetto": verdict,
        "punteggio": p,
        "tratto": chosen,
        "tratti_esaminati": candidates,
        "escursione_ram_pp": round(quantile(f.ram, 0.95) - quantile(f.ram, 0.05), 3),
        "escursione_cpu_pp": round(quantile(f.cpu, 0.95) - quantile(f.cpu, 0.05), 3),
        "ram_pct_mediana": round(median(f.ram), 2),
        "cpu_pct_mediana": round(median(f.cpu), 2),
        "load_mediano": round(median([v for v in f.load if v == v]), 2) if any(v == v for v in f.load) else None,
        "rss_nodi_mb_mediana": round(median(f.rss), 1),
        "nodi_mediani": int(median(f.nodes)),
        "colonne_macchina_trovate": f.machine_columns,
    })
    return apply_contamination(outcome, f)


def run_csv(target: Path):
    """From a run folder, a session folder or a CSV to the right CSV."""
    b = Path(target)
    if b.is_file():
        return b
    for pattern in ("traces/session_*/aggregated_*.csv", "session_*/aggregated_*.csv",
                    "aggregated_*.csv"):
        found = sorted(b.glob(pattern))
        found = [t for t in found if not t.name.endswith(".psutil_only")]
        if found:
            return found[0]
    return None


SATURATION_TYPES = {"satura_cpu", "satura_mem", "satura_cpu_ombra", "satura_mem_ombra"}


def saturation_onset(csv_path: Path):
    """start_ns of the injection if the run is of a satura_* type, otherwise None.

    The run folder is the one that contains traces/session_*/ and its
    anomaly_log.json, written by the injector.
    """
    for up in list(Path(csv_path).parents)[:4]:
        log = up / "anomaly_log.json"
        if log.is_file():
            try:
                d = json.loads(log.read_text())
                a = (d.get("anomalies") or [d])[0] if isinstance(d, dict) else d[0]
            except (ValueError, IndexError, AttributeError):
                return None
            if a.get("anomaly_type") in SATURATION_TYPES and a.get("start_ns"):
                return int(a["start_ns"])
            return None
    return None


def runs_inside(target: Path):
    """List of (name, csv) of the runs: a single one, or all those of a block."""
    b = Path(target)
    direct = run_csv(b)
    if direct is not None:
        return [(b.name if b.is_dir() else b.parent.name, direct)]
    out = []
    if b.is_dir():
        for sub in sorted(p for p in b.iterdir() if p.is_dir()):
            c = run_csv(sub)
            if c is not None:
                out.append((sub.name, c))
    return out


def output_path(csv_path: Path, target: Path):
    """coabitazione.json goes next to the run, not inside traces/."""
    p = Path(csv_path).resolve()
    for parent in p.parents:
        if parent.name == "traces":
            return parent.parent / "coabitazione.json"
    if Path(target).is_dir():
        return Path(target).resolve() / "coabitazione.json"
    return p.parent / "coabitazione.json"


# The printing of arm B: its text is pasted into NOTE.md by archive_block.sh,
# so it is kept exactly as it was (see the header).

def print_contamination(outcome, indent="       "):
    """The lines of the CONTAMINATA verdict: hit windows and culprit."""
    c = outcome.get("contaminazione") or {}
    print(f"{indent}finestre colpite {c.get('finestre_colpite')} "
          f"({c.get('n_finestre_colpite')} su {outcome['finestre']}); "
          f"coabitazione a parte: {outcome.get('verdetto_coabitazione')} "
          f"{outcome.get('punteggio', 0):.2f}")
    for m in c.get("motivi") or []:
        print(f"{indent}{m}")


def print_verdict(name, outcome, verbose=True):
    v = outcome["verdetto"]
    colour = {"QUIETA": GRN, "SOSPETTA": YEL, "COABITATA": RED,
              "CONTAMINATA": RED}.get(v, YEL)
    print(f"   {colour}{v:<11}{NC} {name}   punteggio {outcome['punteggio']:.2f}")
    if v == "CONTAMINATA":
        # Always, even in silent mode: it is the verdict that says the machine
        # was no longer the same, and the culprit must be readable without
        # opening the JSON.
        print_contamination(outcome)
        if outcome.get("verdetto_coabitazione") == "INDECIDIBILE":
            print(f"       {outcome.get('motivo', '')}")
        return
    if v == "INDECIDIBILE":
        print(f"       {outcome.get('motivo', '')}")
        return
    if not verbose or v == "QUIETA":
        return
    t = outcome.get("tratto") or {}
    print(f"       finestre incriminate {t.get('estensione_da')}-{t.get('estensione_a')} "
          f"({t.get('estensione_lunghezza')} su {outcome['finestre']}), "
          f"cuore del disturbo {t.get('da')}-{t.get('a')}")
    print(f"       RAM globale {t.get('scarto_ram_pp'):+.2f} punti "
          f"({t.get('scarto_ram_mb'):+.0f} MB), CPU globale "
          f"{t.get('scarto_cpu_pp'):+.2f} punti, load "
          f"{t.get('scarto_load') if t.get('scarto_load') is not None else float('nan'):+.2f}")
    print(f"       grafo ROS: RSS nodi {t.get('scarto_rss_nodi_mb'):+.1f} MB "
          f"({t.get('quota_ram_dei_nodi') * 100:.0f}% del movimento), CPU nodi "
          f"{t.get('scarto_cpu_nodi_pp_macchina'):+.2f} punti macchina "
          f"({t.get('quota_cpu_dei_nodi') * 100:.0f}%)")
    print(f"       {t.get('motivo')}")


def arm_b(args):
    target = Path(args.verifica).expanduser()
    if not target.exists():
        print(f"   {RED}STOP{NC} non esiste: {target}", file=sys.stderr)
        return 3
    runs = runs_inside(target)
    if not runs:
        print(f"   {RED}STOP{NC} nessun aggregated_*.csv sotto {target}", file=sys.stderr)
        return 3

    print()
    print(f"{BLD}== sentinella di coabitazione, braccio B (giudice){NC}")
    print(f"   soglie a priori del {CALIBRATION_DATE}: RAM {RAM_THRESHOLD_PP} punti, "
          f"CPU {CPU_THRESHOLD_PP} punti, veto grafo ROS al {VETO_SHARE * 100:.0f}%")
    # The contamination thresholds are NOT printed here: the line above is the
    # same as before and the NOTE.md of the clean blocks must stay identical.
    # They appear in the summary and in the JSON when the verdict fires.
    print(f"   bersaglio: {target}")
    print()

    worst = 0
    rows = []
    for name, csv_path in runs:
        try:
            f = Windows(csv_path)
            onset = saturation_onset(csv_path)
            if onset:
                n = f.truncate_before(onset)
                print(f"   {name}: saturazione, giudicate solo le {n} finestre prima dell'onset")
            cores, cores_source = find_logical_cores(csv_path.parent)
            outcome = judge_windows(f, cores)
        except Exception as exc:  # unreadable data: say it, do not pretend
            print(f"   {RED}ILLEGGIBILE{NC} {name}: {exc}")
            worst = max(worst, 3)
            continue
        outcome.update({
            "run": name,
            "csv": str(csv_path),
            "sorgente_core_logici": cores_source,
            "versione_sentinella": VERSION,
            "data_taratura": CALIBRATION_DATE,
            "soglie": {"ram_pp": RAM_THRESHOLD_PP, "cpu_pp": CPU_THRESHOLD_PP,
                       "quota_veto": VETO_SHARE,
                       "sospetta": SUSPECT_SEVERITY,
                       "coabitata": COHABITED_SEVERITY},
            "generato_il": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        })
        print_verdict(name, outcome, verbose=not args.silenzioso)
        rows.append(outcome)
        worst = max(worst, {"QUIETA": 0, "SOSPETTA": 1, "COABITATA": 2,
                            "INDECIDIBILE": 0,
                            "CONTAMINATA": CONTAMINATED_EXIT_CODE}[outcome["verdetto"]])
        if not args.niente_file:
            out = Path(args.json) if args.json else output_path(csv_path, target)
            try:
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(outcome, indent=2, ensure_ascii=False) + "\n")
                if not args.silenzioso:
                    print(f"       verdetto in {out}")
            except OSError as exc:
                print(f"   {YEL}!{NC}    non riesco a scrivere il verdetto: {exc}")

    if len(rows) > 1:
        print()
        print(f"   {BLD}riepilogo{NC}")
        print(f"   {'run':<28} {'verdetto':<11} {'punt':>5} {'d_ram_pp':>9} "
              f"{'d_cpu_pp':>9} {'finestre':>12}")
        for e in rows:
            t = e.get("tratto") or {}
            # on a quiet run the stretch means nothing: it is only the least
            # flat point of a flat recording, and printing it confuses
            where = (f"{t.get('estensione_da')}-{t.get('estensione_a')}"
                     if e["punteggio"] > 0 else "-")
            if e["verdetto"] == "CONTAMINATA":
                # here the windows are those of the contamination, not of the
                # cohabitation stretch: it is the verdict that is read
                where = (e.get("contaminazione") or {}).get("finestre_colpite", "-")
                if len(where) > 12:
                    where = where[:11] + "+"
            print(f"   {e['run'][:28]:<28} {e['verdetto']:<11} {e['punteggio']:>5.2f} "
                  f"{t.get('scarto_ram_pp', 0):>9.2f} {t.get('scarto_cpu_pp', 0):>9.2f} "
                  f"{where:>12}")
        n_c = sum(1 for e in rows if e["verdetto"] == "COABITATA")
        n_s = sum(1 for e in rows if e["verdetto"] == "SOSPETTA")
        n_k = sum(1 for e in rows if e["verdetto"] == "CONTAMINATA")
        if n_k:
            # The block of the contaminated runs goes below the table, so the
            # table stays the same as before and NOTE.md pastes it whole.
            print()
            print(f"   {RED}contaminazione della macchina{NC} (soglie a priori del "
                  f"{CONTAMINATION_DATE}: RAM globale oltre {C_RAM_PCT:.0f}%, "
                  f"RSS di un processo oltre {C_RSS_MB:.0f} MB, RAM libera sotto "
                  f"{C_AVAIL_MB:.0f} MB)")
            for e in rows:
                if e["verdetto"] != "CONTAMINATA":
                    continue
                print(f"   {RED}CONTAMINATA{NC} {e['run']}")
                print_contamination(e, indent="       ")
        print()
        print(f"   {len(rows)} run: {len(rows) - n_c - n_s - n_k} quiete, "
              f"{n_s} sospette, {n_c} coabitate"
              + (f", {n_k} contaminate" if n_k else ""))
    if worst == CONTAMINATED_EXIT_CODE:
        print()
        print(f"   {RED}Una o piu' run sono CONTAMINATE: la macchina ha finito la memoria.{NC}")
        print("   Le latenze di quelle finestre non sono del robot. La run si marchia nel")
        print("   REGISTRO_RACCOLTA.md e nel NOTE.md del blocco (verdetto e colpevole sono")
        print("   in coabitazione.json), e se l'accensione e' ancora viva si rifa'. Prima")
        print("   di rifarla: guardare che il processo colpevole sia morto o tornato")
        print("   piccolo (ps -o rss,comm -C <nome>), altrimenti la run dopo nasce uguale.")
    elif worst:
        print()
        print(f"   {YEL}La registrazione NON si butta.{NC} Si marchia: il verdetto e' in")
        print("   coabitazione.json accanto alla run, e va riportato nel NOTE.md del")
        print("   blocco e nella riga dei falsi baseline del paper.")
    print()
    return worst


# ═══════════════════════════════════════════════════════════════════════════
# ARM A - the gate, before recording
# ═══════════════════════════════════════════════════════════════════════════

def _psutil():
    try:
        import psutil  # noqa: F401
        return psutil
    except Exception:
        return None


class ProcReader:
    """Fallback without psutil: /proc/stat, /proc/meminfo, /proc/loadavg.

    Inside the container /proc/meminfo and /proc/stat are the HOST's (docker
    does not isolate them), so the machine measurements stay those of the
    laptop. The list of processes instead is only the container's: if the load
    comes from outside, the top processes below do not show it.
    """

    def __init__(self):
        self.previous = self._jiffies()

    @staticmethod
    def _jiffies():
        try:
            with open("/proc/stat") as fh:
                for line in fh:
                    if line.startswith("cpu "):
                        v = [int(x) for x in line.split()[1:]]
                        idle = v[3] + (v[4] if len(v) > 4 else 0)
                        return sum(v), idle
        except OSError:
            pass
        return None

    def cpu_pct(self):
        now = self._jiffies()
        if now is None or self.previous is None:
            return float("nan")
        dt = now[0] - self.previous[0]
        di = now[1] - self.previous[1]
        self.previous = now
        if dt <= 0:
            return float("nan")
        return 100.0 * (1.0 - di / dt)

    @staticmethod
    def memory():
        tot = avail = None
        try:
            with open("/proc/meminfo") as fh:
                for line in fh:
                    if line.startswith("MemTotal:"):
                        tot = float(line.split()[1]) / 1024.0
                    elif line.startswith("MemAvailable:"):
                        avail = float(line.split()[1]) / 1024.0
        except OSError:
            pass
        if tot is None or avail is None:
            return float("nan"), float("nan"), float("nan")
        return tot, avail, 100.0 * (tot - avail) / tot

    @staticmethod
    def load():
        try:
            with open("/proc/loadavg") as fh:
                p = fh.read().split()
            return float(p[0]), float(p[1]), float(p[2])
        except (OSError, ValueError, IndexError):
            return float("nan"), float("nan"), float("nan")

    @staticmethod
    def processes():
        """(pid, name, cpu_jiffies, rss_mb) for every visible process."""
        out = []
        for entry in os.listdir("/proc"):
            if not entry.isdigit():
                continue
            try:
                with open(f"/proc/{entry}/stat") as fh:
                    text = fh.read()
                closed = text.rfind(")")
                name = text[text.find("(") + 1:closed]
                fields = text[closed + 2:].split()
                jif = int(fields[11]) + int(fields[12])
                rss = int(fields[21]) * (os.sysconf("SC_PAGE_SIZE") / (1024.0 * 1024.0))
            except (OSError, ValueError, IndexError):
                continue
            out.append((int(entry), name, jif, rss))
        return out


def sample(seconds, step=2.0):
    """Samples the machine. Returns the history and the top processes.

    The keys of the history dictionary are those of the arm A JSON and of the
    tests, and keep their names.
    """
    ps = _psutil()
    history = {"t": [], "cpu": [], "ram_usata_mb": [], "ram_libera_mb": [],
               "ram_pct": [], "load1": [], "load5": [], "load15": []}
    proc0 = {}
    if ps is not None:
        ps.cpu_percent(interval=None)
        for p in ps.process_iter(["pid", "name"]):
            try:
                proc0[p.pid] = (p.info.get("name") or "?", sum(p.cpu_times()[:2]))
            except Exception:
                continue
    else:
        reader = ProcReader()
        for pid, name, jif, _ in reader.processes():
            proc0[pid] = (name, jif)

    t0 = time.time()
    n = max(2, int(seconds / step))
    for i in range(n):
        time.sleep(step)
        if ps is not None:
            cpu = ps.cpu_percent(interval=None)
            vm = ps.virtual_memory()
            # MiB, not decimal MB: the collector writes global_ram_avail_mb as
            # vm.available / (1024*1024) (system_metrics.py) and A_RAM_MB is
            # calibrated on those numbers. With /1e6 the two roads gave the same
            # name to two different units, 4.9% apart between psutil and /proc.
            tot_mb = vm.total / (1024.0 * 1024.0)
            avail_mb = vm.available / (1024.0 * 1024.0)
            pct = vm.percent
            l1, l5, l15 = os.getloadavg()
        else:
            cpu = reader.cpu_pct()
            tot_mb, avail_mb, pct = ProcReader.memory()
            l1, l5, l15 = ProcReader.load()
        history["t"].append(time.time() - t0)
        history["cpu"].append(cpu)
        history["ram_libera_mb"].append(avail_mb)
        history["ram_usata_mb"].append(tot_mb - avail_mb)
        history["ram_pct"].append(pct)
        history["load1"].append(l1)
        history["load5"].append(l5)
        history["load15"].append(l15)

    duration = max(1e-6, time.time() - t0)
    by_cpu, by_ram = [], []
    if ps is not None:
        hz = 1.0
        for p in ps.process_iter(["pid", "name", "memory_info"]):
            try:
                name = p.info.get("name") or "?"
                now = sum(p.cpu_times()[:2])
                before = proc0.get(p.pid, (name, now))[1]
                by_cpu.append((100.0 * (now - before) / duration / hz, p.pid, name))
                by_ram.append((p.info["memory_info"].rss / (1024.0 * 1024.0),
                               p.pid, name))
            except Exception:
                continue
    else:
        hz = os.sysconf("SC_CLK_TCK")
        for pid, name, jif, rss in ProcReader.processes():
            before = proc0.get(pid, (name, jif))[1]
            by_cpu.append((100.0 * (jif - before) / hz / duration, pid, name))
            by_ram.append((rss, pid, name))
    by_cpu.sort(reverse=True)
    by_ram.sort(reverse=True)
    return history, by_cpu[:5], by_ram[:5], (ps is not None), duration


def judge_sample(history):
    """The arm A verdict on a sample. The rejection texts go into the JSON."""
    n = len(history["cpu"])
    third = max(1, n // 3)

    def valid(v):
        return [x for x in v if x == x]
    cpu = valid(history["cpu"])
    ram = valid(history["ram_usata_mb"])
    avail = valid(history["ram_libera_mb"])
    l1 = valid(history["load1"])
    l15 = valid(history["load15"])

    d_ram = (median(ram[-third:]) - median(ram[:third])) if len(ram) >= 2 else 0.0
    d_cpu = (median(cpu[-third:]) - median(cpu[:third])) if len(cpu) >= 2 else 0.0
    free = median(avail) if avail else float("nan")
    load1 = median(l1) if l1 else float("nan")
    load15 = median(l15) if l15 else float("nan")
    ratio = (load1 / load15) if (load15 == load15 and load15 > 0) else float("nan")

    rejections = []
    if d_ram >= A_RAM_MB:
        rejections.append(f"la RAM occupata cresce di {d_ram:+.0f} MB nel campione "
                          f"(soglia {A_RAM_MB:.0f}): qualcosa sta allocando adesso")
    if abs(d_cpu) >= A_CPU_PP:
        rejections.append(f"la CPU della macchina si sposta di {d_cpu:+.1f} punti "
                          f"nel campione (soglia {A_CPU_PP:.1f}): non e' stazionaria")
    if load1 >= A_LOAD and ratio >= A_LOAD_RATIO:
        rejections.append(f"il carico e' alto E in salita: load1 {load1:.2f} "
                          f"(soglia {A_LOAD:.1f}), load1/load15 {ratio:.2f} "
                          f"(soglia {A_LOAD_RATIO:.2f})")
    if free == free and free < A_AVAIL_MB:
        rejections.append(f"solo {free / 1024:.1f} GB di RAM libera "
                          f"(pavimento {A_AVAIL_MB / 1024:.1f} GB)")

    return {
        "campioni": n,
        "cpu_mediana_pct": round(median(cpu), 2) if cpu else None,
        "cpu_scarto_pp": round(d_cpu, 2),
        "ram_usata_mediana_mb": round(median(ram), 1) if ram else None,
        "ram_crescita_mb": round(d_ram, 1),
        "ram_libera_mb": round(free, 1) if free == free else None,
        "load1": round(load1, 2) if load1 == load1 else None,
        "load15": round(load15, 2) if load15 == load15 else None,
        "load1_su_load15": round(ratio, 3) if ratio == ratio else None,
        "bocciature": rejections,
        "verdetto": "OCCUPATA" if rejections else "QUIETA",
    }


def arm_a(args):
    print()
    print(f"{BLD}== cohabitation sentinel, arm A (gate){NC}")
    print(f"   watching the machine for {args.secondi} s before recording.")
    ps = _psutil()
    print(f"   source: {'psutil' if ps else '/proc/stat, /proc/meminfo, /proc/loadavg (fallback)'}")
    if os.path.exists("/.dockerenv"):
        print("   inside a container: the machine measurements are the HOST's (the")
        print("   laptop), the list of processes is only the container's.")
    history, top_cpu, top_ram, with_psutil, duration = sample(args.secondi)
    outcome = judge_sample(history)
    outcome.update({"secondi_richiesti": args.secondi, "secondi_effettivi": round(duration, 1),
                    "con_psutil": with_psutil, "versione_sentinella": VERSION,
                    "data_taratura": CALIBRATION_DATE,
                    "soglie": {"ram_mb": A_RAM_MB, "cpu_pp": A_CPU_PP,
                               "load": A_LOAD, "load_rapporto": A_LOAD_RATIO,
                               "ram_libera_mb": A_AVAIL_MB},
                    "generato_il": time.strftime("%Y-%m-%dT%H:%M:%S%z")})

    print()
    print(f"   measured in {duration:.0f} s over {outcome['campioni']} samples:")
    print(f"     machine CPU     {outcome['cpu_mediana_pct']}%  "
          f"(shift between last and first third {outcome['cpu_scarto_pp']:+.2f} points, "
          f"threshold {A_CPU_PP})")
    print(f"     occupied RAM    {outcome['ram_usata_mediana_mb']:.0f} MB  "
          f"(growth {outcome['ram_crescita_mb']:+.0f} MB, threshold {A_RAM_MB:.0f})")
    print(f"     available RAM   {outcome['ram_libera_mb']:.0f} MB  "
          f"(floor {A_AVAIL_MB:.0f})")
    print(f"     load            load1 {outcome['load1']}  load15 {outcome['load15']}  "
          f"ratio {outcome['load1_su_load15']}  (thresholds {A_LOAD} and {A_LOAD_RATIO})")

    if args.json:
        try:
            Path(args.json).write_text(json.dumps(outcome, indent=2, ensure_ascii=False) + "\n")
            print(f"   verdict in {args.json}")
        except OSError as exc:
            print(f"   {YEL}!{NC}    cannot write the verdict: {exc}")

    if outcome["verdetto"] == "QUIETA":
        print()
        print(f"   {GRN}QUIETA{NC}  the machine is fine for recording.")
        print("   Mind: the gate only sees now. In block 19 the disturbance arrived")
        print("   eleven minutes after the start, and there arm B is needed.")
        print()
        return 0

    print()
    print(f"   {RED}OCCUPATA{NC}  do not record now:")
    for b in outcome["bocciature"]:
        print(f"     - {b}")
    print()
    print("   Top processes by CPU:")
    for v, pid, name in top_cpu:
        print(f"     {v:7.1f}%  pid {pid:<8} {name}")
    print("   Top processes by RAM:")
    for v, pid, name in top_ram:
        print(f"     {v:7.0f} MB pid {pid:<8} {name}")
    print()
    print(f"   {BLD}Remedy{NC}: close what the recording does not need (browser,")
    print("   editor, analysis lanes, builds, other containers), wait for the load")
    print("   to go down and relaunch. If you do not see the culprit above, the")
    print("   process is OUTSIDE the container: look for it on the laptop with 'top'")
    print("   or 'htop' in a terminal of the host, not in here.")
    print("   In an emergency it can be skipped with SALTA_SENTINELLA=1, but the")
    print("   recording is born marked and must be declared in the block's NOTE.md.")
    print()
    return 2


# ═══════════════════════════════════════════════════════════════════════════

def main(argv=None):
    p = argparse.ArgumentParser(
        prog="cohabitation_sentinel.py",
        description="Cohabitation sentinel: gate before recording "
                    "(arm A) and judge on the recorded data (arm B).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Exit codes: 0 quiet, 1 suspect, 2 cohabited or occupied, "
               "3 error, 4 contaminated (the machine ran out of memory).")
    p.add_argument("--secondi", type=int, default=60,
                   help="arm A: how long to watch the machine (default 60)")
    p.add_argument("--avvisa-e-basta", action="store_true", dest="avvisa_e_basta",
                   help="arm A: print the verdict but always exit 0")
    p.add_argument("--verifica", metavar="TARGET",
                   help="arm B: folder of a run, folder of a whole block, "
                        "session folder or aggregated_*.csv")
    p.add_argument("--json", metavar="FILE",
                   help="where to write the verdict (default: coabitazione.json "
                        "next to the run)")
    p.add_argument("--niente-file", action="store_true", dest="niente_file",
                   help="arm B: do not write coabitazione.json")
    p.add_argument("--silenzioso", action="store_true",
                   help="arm B: only the verdict line per run")
    args = p.parse_args(argv)

    if args.verifica:
        return arm_b(args)
    rc = arm_a(args)
    return 0 if args.avvisa_e_basta else rc


if __name__ == "__main__":
    sys.exit(main())
