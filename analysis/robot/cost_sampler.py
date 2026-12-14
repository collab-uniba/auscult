#!/usr/bin/env python3
"""Cost sampler: it measures the machine, not our tracepoints.

WHY IT EXISTS. The cost of the observer cannot be measured with the columns of
the collector, because in the arm with the instrument off the collector is not
there: a THIRD instrument is needed, identical in the two arms, that looks at
the machine from the outside. This is that instrument. robot/instrument_cost.sh
starts it once per cell, and ros2_anomaly/instrument/cost.py computes the cost
from the files it writes.

WHAT IT MEASURES, one row per second:
  cpu_tot_pct        CPU of the whole machine (psutil, system-wide)
  cpu_strumento_pct  sum of the CPU of our measurement processes (collector,
                     lttng-sessiond, lttng-consumerd, babeltrace2)
  cpu_sfondo_pct     sum of the CPU of the orchestrator of the background,
                     which is there in BOTH arms and is therefore not a cost
  cpu_resto_pct      sum of the CPU of everything else (the ROS stack)
  rss_strumento_mb   resident memory of our measurement processes
  rss_resto_mb       resident memory of everything else
  scritti_mb         bytes written to disk since the start of the sampler
                     (cumulative)
  mem_usata_mb       used memory of the SYSTEM (total minus free, buffers and
                     cache)
  mem_disponib_mb    available memory of the SYSTEM (MemAvailable of the
                     kernel)
  mem_condivisa_mb   SHARED memory of the system (shmem): this is where the
                     ring buffer of LTTng lives, counted ONCE
  n_proc             how many processes the round has seen

The names of the file, of the columns and of the first comment line are those
of the archive; the deposit translates them.

WHY THE THREE SYSTEM COLUMNS. Summing the RSS of the processes does NOT
measure the memory: the ring buffer (4 MiB x 8 sub-buffers x n_core, that is
512 MB on a machine with 16 cores) lives in shared memory and is mapped into
EVERY traced process, so every process counts it in its own RSS. On the TIAGo
this produced an apparent increase of 66.3 GB on a machine with 15.4 GB of
physical RAM, that is five times the memory that exists; 66,253 MB divided by
512 MB gives 129 traced processes, and the arithmetic closes. The row that
answers the question is mem_condivisa_mb, because shmem counts those pages
once; mem_disponib_mb is the second witness, because MemAvailable excludes the
shared memory and therefore really goes down when the buffer is allocated.

The sampler itself is NOT counted: its pid and its children are excluded.
"""
import argparse
import os
import sys
import time
from datetime import datetime, timezone

try:
    import psutil
except ImportError:
    sys.exit("psutil not available: the sampler wants the same psutil as the collector")

INSTRUMENT_KEYS = ("ros2_collector", "lttng-sessiond", "lttng-consumerd",
                   "lttng-relayd", "babeltrace2", "lttng ")
BACKGROUND_KEYS = ("orchestrator_v2.py",)


def classify(p, own_pid):
    """Three classes: instrument (the cost), background (the same in the two arms), rest."""
    if p.pid == own_pid:
        return None
    try:
        cmdline = " ".join(p.cmdline()) or p.name()
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return None
    if "cost_sampler.py" in cmdline:
        return None
    for k in INSTRUMENT_KEYS:
        if k in cmdline:
            return "instrument"
    for k in BACKGROUND_KEYS:
        if k in cmdline:
            return "background"
    return "rest"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="TSV file to write")
    ap.add_argument("--etichetta", required=True, help="name of the cell, for example 01_spento")
    ap.add_argument("--secondi", type=int, required=True, help="length of the sampling")
    ap.add_argument("--periodo", type=float, default=1.0)
    a = ap.parse_args()

    own_pid = os.getpid()
    # A first empty round: psutil returns 0.0 at the first call of
    # cpu_percent, so the cache is primed before the first row is written.
    seen = {}
    for p in psutil.process_iter(["pid"]):
        try:
            p.cpu_percent(None)
            seen[p.pid] = p
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    psutil.cpu_percent(None)
    io0 = psutil.disk_io_counters()
    written0 = io0.write_bytes if io0 else 0
    time.sleep(a.periodo)

    with open(a.out, "w", buffering=1) as f:
        f.write("# etichetta=%s inizio=%s periodo_s=%.1f n_cpu=%d mem_totale_mb=%.1f\n"
                % (a.etichetta, datetime.now(timezone.utc).isoformat(), a.periodo,
                   psutil.cpu_count(), psutil.virtual_memory().total / 1048576.0))
        f.write("t_iso\tcpu_tot_pct\tcpu_strumento_pct\tcpu_sfondo_pct\tcpu_resto_pct"
                "\trss_strumento_mb\trss_resto_mb\tscritti_mb"
                "\tmem_usata_mb\tmem_disponib_mb\tmem_condivisa_mb\tn_proc\n")
        end = time.monotonic() + a.secondi
        while time.monotonic() < end:
            t0 = time.monotonic()
            cpu_tot = psutil.cpu_percent(None)
            sums = {"instrument": 0.0, "background": 0.0, "rest": 0.0}
            rss = {"instrument": 0.0, "rest": 0.0}
            n = 0
            for p in psutil.process_iter(["pid"]):
                c = classify(p, own_pid)
                if c is None:
                    continue
                try:
                    q = p.cpu_percent(None)
                    m = p.memory_info().rss / 1048576.0
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
                sums[c] += q
                if c in rss:
                    rss[c] += m
                n += 1
            io = psutil.disk_io_counters()
            written = ((io.write_bytes - written0) / 1048576.0) if io else 0.0
            vm = psutil.virtual_memory()
            shared = getattr(vm, "shared", 0.0) / 1048576.0
            f.write("%s\t%.1f\t%.1f\t%.1f\t%.1f\t%.1f\t%.1f\t%.1f\t%.1f\t%.1f\t%.1f\t%d\n"
                    % (datetime.now(timezone.utc).isoformat(), cpu_tot,
                       sums["instrument"], sums["background"], sums["rest"],
                       rss["instrument"], rss["rest"], written,
                       vm.used / 1048576.0, vm.available / 1048576.0, shared, n))
            pause = a.periodo - (time.monotonic() - t0)
            if pause > 0:
                time.sleep(pause)


if __name__ == "__main__":
    main()
