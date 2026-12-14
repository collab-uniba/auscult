"""Length cap of a recording session: the processor clock along a long idle recording.

A block is capped at 168 minutes. The cap rests on one measurement: in an idle recording of the TIAGo Pro, with the
robot still, the processor clock fell from 3.80 GHz at the start to 3.60 GHz at the end of a recording of 163 minutes,
so that a longer block would hold two clock regimes. This module reads the per-window clock of such a recording
(`cpu_freq_ghz`, a machine column with one value per window) and reports the length of the recording, the median
clock over the first and the last ten minutes, and the median clock per block of twenty minutes, which shows where
along the recording the clock settles at its final level.

The clock must have one value per window: the rows of one window all carry the machine reading taken for it. The
rows whose clock is empty or zero are left out and counted: they are the rows of the unattributed path, which do not
carry the clock of the machine (the recordings of that time wrote their machine columns as zero), so reading them
would mix a non-reading with the reading of the window. The count is printed and written in the result (4,358 rows of
70,629 in the idle recording behind the cap, none in its psutil-only parts). A window with two different readings
stops the reading instead of being averaged, and so does a window without any reading.

Usage:
    python -m ros2_anomaly.instrument.session_cap CSV [CSV ...] [--json OUT]
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics as st
import sys

WINDOW_S = 10.0          # length of a collector window
EDGE_WINDOWS = 60        # ten minutes at each end of the recording
BLOCK_MINUTES = 20       # blocks of the profile along the recording
CLOCK_COLUMN = "cpu_freq_ghz"


class MixedClock(ValueError):
    """A window whose rows carry more than one clock value."""


def read_clock(paths, column: str = CLOCK_COLUMN, counts: dict | None = None) -> dict[int, float]:
    """{window id: clock} from one or more aggregated CSV files (the parts of one recording). If `counts` is given,
    it receives the rows read and the rows left out because they carry no reading (empty or zero)."""
    seen: dict[int, set] = {}
    rows = unread = 0
    for path in paths:
        with open(path, encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                rows += 1
                w = int(row["window_id"])
                values = seen.setdefault(w, set())
                cell = row[column]
                if cell.strip() == "" or float(cell) == 0.0:
                    unread += 1
                    continue
                values.add(cell)
    out = {}
    for w in sorted(seen):
        values = seen[w]
        if len(values) != 1:
            raise MixedClock(f"window {w} carries {len(values)} readings of {column}: {sorted(values)}")
        out[w] = float(next(iter(values)))
    if counts is not None:
        counts.update(rows_read=rows, rows_without_reading=unread)
    return out


def summary(clock: dict[int, float], edge: int = EDGE_WINDOWS, block_minutes: int = BLOCK_MINUTES,
            window_s: float = WINDOW_S) -> dict:
    """Length of the recording, the median clock at its two ends and per block of `block_minutes`."""
    ids = sorted(clock)
    values = [clock[w] for w in ids]
    per_block = int(round(block_minutes * 60 / window_s))
    blocks = []
    for i in range(0, len(ids), per_block):
        part = values[i:i + per_block]
        blocks.append({"first_window": ids[i], "last_window": ids[i + len(part) - 1],
                       "start_min": i * window_s / 60.0, "end_min": (i + len(part)) * window_s / 60.0,
                       "windows": len(part), "median_ghz": st.median(part)})
    end_level = st.median(values[-edge:])
    reached = next((b for b in blocks if b["median_ghz"] == end_level), None)
    return {
        "n_windows": len(ids), "first_window": ids[0], "last_window": ids[-1],
        "contiguous": ids == list(range(ids[0], ids[-1] + 1)),
        "window_s": window_s, "duration_min": len(ids) * window_s / 60.0,
        "edge_windows": edge, "start_median_ghz": st.median(values[:edge]), "end_median_ghz": end_level,
        "min_ghz": min(values), "max_ghz": max(values),
        "block_minutes": block_minutes, "blocks": blocks,
        "end_level_first_block_start_min": reached["start_min"] if reached else None,
    }


def report(s: dict) -> str:
    lines = ["== processor clock along the recording",
             "   windows %d (ids %d to %d%s), %.0f s each: %.1f minutes"
             % (s["n_windows"], s["first_window"], s["last_window"], "" if s["contiguous"] else ", with gaps",
                s["window_s"], s["duration_min"]),
             "   median clock over the first %d windows %.2f GHz, over the last %d windows %.2f GHz (range %.2f to %.2f)"
             % (s["edge_windows"], s["start_median_ghz"], s["edge_windows"], s["end_median_ghz"], s["min_ghz"],
                s["max_ghz"]),
             "   median clock per block of %d minutes:" % s["block_minutes"]]
    for b in s["blocks"]:
        lines.append("     minutes %5.1f to %5.1f (%3d windows): %.2f GHz" % (b["start_min"], b["end_min"], b["windows"],
                                                                         b["median_ghz"]))
    if s["end_level_first_block_start_min"] is not None:
        lines.append("   the clock is at its final level from the block that starts at minute %.1f"
                     % s["end_level_first_block_start_min"])
    if "rows_without_reading" in s:
        lines.append("   rows read %d; rows without a reading of the clock (empty or zero, the unattributed rows) left "
                     "out %d" % (s["rows_read"], s["rows_without_reading"]))
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("csv", nargs="+", help="the aggregated CSV files of one recording")
    ap.add_argument("--edge", type=int, default=EDGE_WINDOWS, help="windows at each end (default %(default)s)")
    ap.add_argument("--block-minutes", type=int, default=BLOCK_MINUTES, help="minutes per block (default %(default)s)")
    ap.add_argument("--json", default=None, help="write the summary to this file")
    a = ap.parse_args(argv)
    counts: dict = {}
    s = summary(read_clock(a.csv, counts=counts), a.edge, a.block_minutes)
    s.update(counts)
    sys.stdout.write(report(s))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(s, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
