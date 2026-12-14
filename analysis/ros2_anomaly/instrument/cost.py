"""Cost of the instrument: a paired contrast of four cells within one boot, with tracing off, on, on and off.

The measurement. Within one settled boot, four cells of twelve minutes are recorded in the order off, on, on, off,
with the same background scenario running in all four and a minute of guard between them. A sampler that is not
part of the instrument records the machine once per second: the processor of the whole machine, the processor of
the instrument's processes (collector and tracer daemons), of the background scenario and of every other process,
the resident memory of the instrument and of the rest, the bytes written to disk, and the used, available and shared
memory of the system. One file per cell, `sample_<NN>_<arm>.tsv`, opens with a comment line that gives the cell
label, the start time, the sampling period, the number of logical CPUs and the memory of the machine.

The estimator. With the two cells of the on arm in the middle and the two of the off arm at the ends,

    cost = (on2 + on3) / 2 - (off1 + off4) / 2

cancels a drift that is linear in time, whatever its slope: the mean of the two ends estimates the value the off arm
would have had in the middle. A comparison of two cells would charge the cost with that drift.

What is reported. The main figure is the processor of the whole machine on the means of the cells: the instrument
consumes in bursts, so the median of a cell describes a typical second and the mean the total work, and only the
means balance (the cost of the machine against the instrument's processes plus the rest). Next to it, per column,
the contrast on the medians, two replicas that redo the contrast on the first and on the second halves of every
cell (both corrected for the drift; their difference measures the variability at the scale of six minutes), and a
linearity check: with four equally spaced cells, half the difference of the two raw contrasts equals a third of the
drift between the two off cells only when the drift is linear. No p-value and no interval are computed: one sample
per second is strongly autocorrelated, and a test on the samples would call any difference significant.

Across boots, a boot is one replica of the machine: the figure is the median of the per-boot contrasts and the range
between them, never an interval from the samples.

Two cautions on memory, both properties of the machine and not of this code. The tracer's ring buffers live in
shared memory mapped into every traced process, so the resident memory of the rest counts them once per process and
is not a memory cost; the shared memory of the system counts them once, and the available memory of the system is
the cost. Samplers without the three system columns measure processor and disk only.

Usage:
    python -m ros2_anomaly.instrument.cost BOOT_FOLDER [BOOT_FOLDER ...] [--discard 60] [--json OUT] [--cells-csv OUT]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics as st
import sys
from pathlib import Path

SAMPLE_PREFIX = "sample_"
SAMPLE_SUFFIX = ".tsv"
ARM_ENABLED, ARM_DISABLED = "enabled", "disabled"   # the arm of a cell; its label ends with on or off

# Columns every sampler writes, and the three system-memory columns of the later samplers.
COLUMNS = ["cpu_total_pct", "cpu_instrument_pct", "cpu_background_pct", "cpu_rest_pct",
           "rss_instrument_mb", "rss_rest_mb"]
SYSTEM_MEMORY_COLUMNS = ["mem_used_mb", "mem_available_mb", "mem_shared_mb"]
WRITTEN_COLUMN = "written_mb"
WRITTEN_RATE = "written_mb_per_min"

# Samples dropped at the start of every cell, on and off alike (one sample per second): the start of the collector
# and the first reading of the process sampler. Dropping them on one arm only would bring back the drift.
DISCARD_SAMPLES = 60

# The columns the contrast is computed for, in report order, with their description and unit.
CONTRAST_COLUMNS = [
    ("cpu_total_pct", "processor of the whole machine", "points % of the machine"),
    ("cpu_rest_pct", "processor of the ROS stack (rest)", "points % of one CPU"),
    ("cpu_background_pct", "processor of the background (control)", "points % of one CPU"),
    ("rss_rest_mb", "resident memory of the rest", "MB"),
    ("mem_shared_mb", "shared memory of the system", "MB"),
    ("mem_available_mb", "available memory of the system", "MB"),
    ("mem_used_mb", "used memory of the system", "MB"),
    (WRITTEN_RATE, "bytes written to disk", "MB/min"),
]


def read_cell(path, discard: int = DISCARD_SAMPLES) -> tuple[dict, list[dict]]:
    """The comment fields and the rows of one cell, the first `discard` samples dropped (all of them if the cell has
    no more than `discard`)."""
    meta, lines = {}, []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("#"):
                for token in line.lstrip("# ").split():
                    if "=" in token:
                        key, value = token.split("=", 1)
                        meta[key] = value
                continue
            lines.append(line)
    if not lines:
        return meta, []
    rows = list(csv.DictReader(lines, delimiter="\t"))
    return meta, rows[discard:] if len(rows) > discard else []


def cell_statistics(rows: list[dict]) -> dict:
    """Median, mean and interquartile range of every column, and the write rate of the cell (the written bytes are
    cumulative from the start of the sampler, so the rate is the difference of the last and first rows kept)."""
    out = {"n_samples": len(rows)}
    if not rows:
        return out
    present = [c for c in COLUMNS + SYSTEM_MEMORY_COLUMNS if c in rows[0]]
    out["has_system_memory"] = all(c in rows[0] for c in SYSTEM_MEMORY_COLUMNS)
    for c in present:
        v = sorted(float(r[c]) for r in rows)
        q = st.quantiles(v, n=4) if len(v) >= 4 else [v[0], v[0], v[-1]]
        out[c + "_median"] = st.median(v)
        out[c + "_mean"] = st.fmean(v)
        out[c + "_iqr"] = q[2] - q[0]
    first, last = float(rows[0][WRITTEN_COLUMN]), float(rows[-1][WRITTEN_COLUMN])
    minutes = len(rows) / 60.0
    out[WRITTEN_RATE] = (last - first) / minutes if minutes > 0 else 0.0
    out["written_mb_total"] = last - first
    return out


def _statistic(rows: list[dict], key: str):
    return cell_statistics(rows).get(key)


def read_boot(folder, discard: int = DISCARD_SAMPLES) -> tuple[list[dict], list[list[dict]]]:
    """The cells of one boot in file order (their statistics, label, arm, CPUs and machine memory) and their rows."""
    folder = Path(folder)
    names = sorted(n for n in os.listdir(folder) if n.startswith(SAMPLE_PREFIX) and n.endswith(SAMPLE_SUFFIX))
    if not names:
        raise FileNotFoundError(f"no {SAMPLE_PREFIX}*{SAMPLE_SUFFIX} in {folder}")
    cells, raw = [], []
    for name in names:
        meta, rows = read_cell(folder / name, discard)
        raw.append(rows)
        label = meta.get("label", name)
        s = cell_statistics(rows)
        s["cell"], s["arm"] = label, (ARM_ENABLED if label.endswith("on") else ARM_DISABLED)
        s["n_cpu"] = int(meta.get("n_cpu", 0))
        if "mem_total_mb" in meta:
            s["mem_total_mb"] = float(meta["mem_total_mb"])
        cells.append(s)
    return cells, raw


def boot_cost(folder, discard: int = DISCARD_SAMPLES) -> dict:
    """Every contrast of one boot. Without two on cells and two off cells that hold samples the contrast is not
    computed (`contrast_computed` is false): a drift could not be told apart from the cost."""
    cells, raw = read_boot(folder, discard)
    out = {"folder": Path(folder).name, "discard": discard, "cells": cells,
           "n_cpu": cells[0]["n_cpu"], "mem_total_mb": cells[0].get("mem_total_mb"),
           "has_system_memory": bool(cells[0].get("has_system_memory"))}
    on = [c for c in cells if c["arm"] == ARM_ENABLED and c["n_samples"]]
    off = [c for c in cells if c["arm"] == ARM_DISABLED and c["n_samples"]]
    out["contrast_computed"] = len(on) == 2 and len(off) == 2
    if not out["contrast_computed"]:
        out["n_enabled"], out["n_disabled"] = len(on), len(off)
        return out
    i_on = [i for i, c in enumerate(cells) if c["arm"] == ARM_ENABLED]
    i_off = [i for i, c in enumerate(cells) if c["arm"] == ARM_DISABLED]
    contrasts, balance = {}, {}
    for column, _, _ in CONTRAST_COLUMNS:
        k = column if column == WRITTEN_RATE else column + "_median"
        km = column if column == WRITTEN_RATE else column + "_mean"
        if k not in cells[0]:
            continue

        def paired(subset, k=k):
            """The contrast on the four cells, each reduced to `subset` of its rows."""
            v = []
            for i in range(len(cells)):
                d = subset(raw[i])
                v.append(_statistic(d, k) if d else None)
            if any(x is None for x in v):
                return None
            return st.fmean([v[i] for i in i_on]) - st.fmean([v[i] for i in i_off])

        whole = paired(lambda d: d)
        first = paired(lambda d: d[:len(d) // 2])
        second = paired(lambda d: d[len(d) // 2:])
        on_mean = st.fmean([x[km] for x in on])
        off_mean = st.fmean([x[km] for x in off])
        balance[column] = on_mean - off_mean
        on_med = st.fmean([x[k] for x in on])
        off_med = st.fmean([x[k] for x in off])
        raw1 = on[0][k] - off[0][k]
        raw2 = on[1][k] - off[1][k]
        drift = off[1][k] - off[0][k]
        contrasts[column] = {
            "enabled_median": on_med, "disabled_median": off_med, "cost_median": whole,
            "cost_median_relative_pct": 100.0 * (on_med - off_med) / off_med if off_med else None,
            "enabled_mean": on_mean, "disabled_mean": off_mean, "cost_mean": on_mean - off_mean,
            "cost_mean_relative_pct": 100.0 * (on_mean - off_mean) / off_mean if off_mean else None,
            "bursts": bool(off_med and abs(on_mean - on_med) > max(1.0, 0.5 * abs(on_med))),
            "first_half": first, "second_half": second,
            "half_difference": abs(first - second) if first is not None and second is not None else None,
            "drift_between_disabled_cells": drift, "drift_third": drift / 3.0, "raw_half_difference": (raw1 - raw2) / 2.0,
        }
    out["contrasts"] = contrasts
    n_cpu = cells[0]["n_cpu"] or 0
    if n_cpu and "cpu_total_pct" in balance:
        machine = balance["cpu_total_pct"] * n_cpu
        instrument = (st.fmean([x["cpu_instrument_pct_mean"] for x in on])
                      - st.fmean([x["cpu_instrument_pct_mean"] for x in off]))
        stack = balance.get("cpu_rest_pct", 0.0)
        parts = instrument + stack
        out["balance"] = {
            "machine_pct": balance["cpu_total_pct"], "machine_cpu_points": machine,
            "instrument_cpu_points": instrument, "stack_cpu_points": stack, "parts_cpu_points": parts,
            "unattributed_cpu_points": machine - parts,
            "unattributed_share_pct": 100.0 * abs(machine - parts) / abs(machine) if machine else 0.0,
        }
    direct = {}
    for column in ("cpu_instrument_pct", "rss_instrument_mb"):
        for stat in ("median", "mean"):
            direct[f"{column}_{stat}"] = {"enabled": st.fmean([x[f"{column}_{stat}"] for x in on]),
                                          "disabled": st.fmean([x[f"{column}_{stat}"] for x in off])}
    out["instrument_direct"] = direct
    return out


def summary(boots: list[dict]) -> dict:
    """The figures across boots: the median and the range of the per-boot processor contrasts on the means, in points
    of the machine and in logical CPUs; the shares of the instrument's processes and of the stack in the cost; and,
    on the boots whose sampler recorded system memory, the memory cost, its share of the machine's memory and the
    share of it that is shared memory (the tracer's ring buffers). Memory is given on the contrast of the medians
    and on that of the means."""
    done = [b for b in boots if b.get("contrast_computed")]
    per_boot = [b["contrasts"]["cpu_total_pct"]["cost_mean"] for b in done]
    out = {"boots": [b["folder"] for b in done], "machine_cost_pct_per_boot": per_boot}
    if per_boot:
        n_cpu = done[0]["n_cpu"]
        out["machine_cost_pct_median"] = st.median(per_boot)
        out["machine_cost_pct_min"] = min(per_boot)
        out["machine_cost_pct_max"] = max(per_boot)
        out["machine_cost_pct_range"] = max(per_boot) - min(per_boot)
        out["n_cpu"] = n_cpu
        out["logical_cpus_median"] = out["machine_cost_pct_median"] * n_cpu / 100.0
    shares = []
    for b in done:
        bal = b.get("balance")
        if bal and bal["machine_cpu_points"]:
            shares.append({"boot": b["folder"],
                           "instrument_share": bal["instrument_cpu_points"] / bal["machine_cpu_points"],
                           "stack_share": bal["stack_cpu_points"] / bal["machine_cpu_points"],
                           "unattributed_share": bal["unattributed_cpu_points"] / bal["machine_cpu_points"]})
    out["processor_shares"] = shares
    memory = []
    for b in done:
        c = b["contrasts"]
        if not b["has_system_memory"] or "mem_available_mb" not in c:
            continue
        total = b["mem_total_mb"]
        row = {"boot": b["folder"], "mem_total_mb": total}
        for stat in ("median", "mean"):
            cost = -c["mem_available_mb"]["cost_" + stat]
            shared = c["mem_shared_mb"]["cost_" + stat]
            row[f"memory_cost_mb_{stat}"] = cost
            row[f"memory_cost_share_of_machine_{stat}"] = cost / total if total else None
            row[f"shared_mb_{stat}"] = shared
            row[f"shared_share_of_cost_{stat}"] = shared / cost if cost else None
        memory.append(row)
    out["memory"] = memory
    return out


def _f(fmt: str, value) -> str:
    return "none" if value is None else fmt % value


def report(boot: dict) -> str:
    """The contrasts of one boot as text: the same quantities, in the same order and with the same precision, as the
    analysis that produced the figure of the paper."""
    lines = [f"== instrument cost, {boot['folder']}",
             "   cells: " + ", ".join(c["cell"] for c in boot["cells"]),
             f"   initial samples dropped per cell: {boot['discard']}",
             f"   logical CPUs of the machine: {boot['n_cpu'] or 'not declared'}"]
    empty = [c["cell"] for c in boot["cells"] if not c["n_samples"]]
    if empty:
        lines.append("   cells without usable samples: " + ", ".join(empty))
    lines += ["", "   cell                n   cpu_total  cpu_instr   cpu_backgr   cpu_rest  rss_instr   rss_rest  written"]
    for c in boot["cells"]:
        if not c["n_samples"]:
            continue
        lines.append("   %-15s %5d  %7.2f  %9.2f  %10.2f  %9.2f  %9.1f  %9.1f  %7.1f"
                     % (c["cell"], c["n_samples"], c["cpu_total_pct_median"], c["cpu_instrument_pct_median"],
                        c["cpu_background_pct_median"], c["cpu_rest_pct_median"], c["rss_instrument_mb_median"],
                        c["rss_rest_mb_median"], c[WRITTEN_RATE]))
    lines.append("   (medians per cell; cpu_total in points % of the whole machine, the other cpu columns in points % of "
                 "one CPU summed over processes, rss in MB, written in MB/min of the whole machine)")
    lines.append("")
    if not boot["contrast_computed"]:
        lines.append("   no contrast: it needs two on cells and two off cells with samples, found %d and %d"
                     % (boot["n_enabled"], boot["n_disabled"]))
        return "\n".join(lines) + "\n"
    lines.append("== paired contrast (on2 + on3)/2 - (off1 + off4)/2, which cancels a linear drift")
    n_cpu = boot["n_cpu"]
    for column, name, unit in CONTRAST_COLUMNS:
        if column not in boot["contrasts"]:
            continue
        c = boot["contrasts"][column]
        if column == "cpu_total_pct":
            unit = ("points %% of the machine (%d CPUs)" % n_cpu) if n_cpu else "points % of the machine"
        rel = (" (%+.1f%% relative)" % c["cost_median_relative_pct"]) if c["cost_median_relative_pct"] is not None else ""
        lines.append("   %-40s on %10.2f  off %10.2f  cost %+9.2f %s%s"
                     % (name, c["enabled_median"], c["disabled_median"], c["cost_median"], unit, rel))
        rel = (" (%+.1f%% relative)" % c["cost_mean_relative_pct"]) if c["cost_mean_relative_pct"] is not None else ""
        bursts = "  <-- bursts: mean and median differ, the cost is the mean" if c["bursts"] else ""
        lines.append("   %-40s on the means: on %10.2f  off %10.2f  cost %+9.2f%s%s"
                     % ("", c["enabled_mean"], c["disabled_mean"], c["cost_mean"], rel, bursts))
        if c["first_half"] is not None and c["second_half"] is not None:
            lines.append("   %-40s half-cell replicas: first halves %+.2f, second halves %+.2f (difference %.2f)"
                         % ("", c["first_half"], c["second_half"], c["half_difference"]))
        lines.append("   %-40s drift between the off cells %+.2f, a third of it %+.2f; half difference of the raw "
                     "contrasts %+.2f (equal when the drift is linear)"
                     % ("", c["drift_between_disabled_cells"], c["drift_third"], c["raw_half_difference"]))
    lines.append("")
    bal = boot.get("balance")
    if bal:
        lines += ["== balance of the processor, on the means and in points of one CPU",
                  "   cost measured on the whole machine: %+.1f points (%+.2f%% of %d CPUs)"
                  % (bal["machine_cpu_points"], bal["machine_pct"], n_cpu),
                  "   sum of the parts (instrument %+.1f + stack %+.1f): %+.1f points"
                  % (bal["instrument_cpu_points"], bal["stack_cpu_points"], bal["parts_cpu_points"]),
                  "   attributed to no process: %+.1f points (%.0f%% of the total)"
                  % (bal["unattributed_cpu_points"], bal["unattributed_share_pct"]), ""]
    if not boot["has_system_memory"]:
        lines += ["   the sampler of this boot did not record system memory: memory is not measured here", ""]
    lines.append("== what the instrument's processes consume (a direct measure, not a contrast)")
    for column, name, unit in (("cpu_instrument_pct", "processor of the instrument's processes", "points % of one CPU"),
                               ("rss_instrument_mb", "resident memory of the instrument's processes", "MB")):
        for stat in ("median", "mean"):
            v = boot["instrument_direct"][f"{column}_{stat}"]
            lines.append("   %-46s %-8s on %9.2f  off %9.2f %s" % (name, stat, v["enabled"], v["disabled"], unit))
    return "\n".join(lines) + "\n"


def summary_report(s: dict) -> str:
    lines = ["== across boots (one boot is one replica of the machine)",
             "   processor of the whole machine on the means, per boot: "
             + ", ".join("%+.2f" % v for v in s["machine_cost_pct_per_boot"])]
    if s["machine_cost_pct_per_boot"]:
        lines += ["   median %.2f%% of the machine (%.2f logical CPUs of %d), range %.2f points (%.2f to %.2f)"
                  % (s["machine_cost_pct_median"], s["logical_cpus_median"], s["n_cpu"], s["machine_cost_pct_range"],
                     s["machine_cost_pct_min"], s["machine_cost_pct_max"])]
    for r in s["processor_shares"]:
        lines.append("   %s: instrument %.0f%%, stack %.0f%%, attributed to no process %.0f%% of the machine's cost"
                     % (r["boot"], 100 * r["instrument_share"], 100 * r["stack_share"], 100 * r["unattributed_share"]))
    for r in s["memory"]:
        lines.append("   %s: memory %.2f MB on the medians (%.2f%% of %.1f MB), %.2f MB on the means; shared %.2f MB, "
                     "%.1f%% of the cost on the medians" % (
                         r["boot"], r["memory_cost_mb_median"], 100 * r["memory_cost_share_of_machine_median"],
                         r["mem_total_mb"], r["memory_cost_mb_mean"], r["shared_mb_median"],
                         100 * r["shared_share_of_cost_median"]))
    return "\n".join(lines) + "\n"


def write_cells_csv(boot: dict, path) -> None:
    """One row per cell with every statistic, columns in sorted order."""
    keys = sorted({k for c in boot["cells"] for k in c})
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for c in boot["cells"]:
            w.writerow(c)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("boots", nargs="+", help="folders of the boots, each with its sample_*.tsv files")
    ap.add_argument("--discard", type=int, default=DISCARD_SAMPLES,
                    help="samples dropped at the start of every cell (default %(default)s)")
    ap.add_argument("--json", default=None, help="write every boot and the summary across boots to this file")
    ap.add_argument("--cells-csv", default=None,
                    help="write the table of the cells to this file (one boot), or to this folder (several)")
    a = ap.parse_args(argv)
    boots = [boot_cost(b, a.discard) for b in a.boots]
    for b in boots:
        sys.stdout.write(report(b) + "\n")
    s = summary(boots)
    sys.stdout.write(summary_report(s))
    if a.cells_csv:
        if len(boots) == 1:
            write_cells_csv(boots[0], a.cells_csv)
        else:
            os.makedirs(a.cells_csv, exist_ok=True)
            for b in boots:
                write_cells_csv(b, Path(a.cells_csv) / f"{b['folder']}.cells.csv")
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump({"boots": boots, "summary": s}, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
