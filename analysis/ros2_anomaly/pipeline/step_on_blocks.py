#!/usr/bin/env python3
"""step_on_blocks.py: runs the Step detector (L1) on all the runs of one or more blocks.

##############################################################
# WHY IT EXISTS                                              #
##############################################################
Running the CLI by hand on one run at a time works, but the path to pass is
not the block one: it is <block>/<run>/traces/session_<ts>/, two levels further
down. Pointing at the block, the reader finds no CSV and L1 exits clean with
zero rows, which reads as "nothing anomalous" instead of "I did not find the
data".

Above all, the interesting question is not how many alarms L1 fired on a run:
it is whether it fired them INSIDE the injection window and ON the hit node.
Those two comparisons need anomaly_log.json and session_info.json, which this
script reads by itself.

##############################################################
# WHAT IT MEASURES, AND WHY THESE THREE COLUMNS              #
##############################################################
inside/outside how many alarms fall in the injection window and how many
               outside. A detector that fires a lot but always outside has
               detected nothing, it only has noise.

top node       the node with the most alarms. To be compared with the true
               target, which is in anomaly_log.json under target.process_name.

target         where the target ranks in the ranking. It is the LOCALISATION
               measure, and it is the one that collapses when the reference
               comes from another boot: a fault that chokes the machine shows
               up first on the nodes that were already working rather than on
               the one that caused it.

Usage:
  python3 -m ros2_anomaly.pipeline.step_on_blocks \
      --baseline <folder of an idle baseline session> \
      <folder of a block>

  # cold start, without an external reference: the comparison between the two protocols
  python3 -m ros2_anomaly.pipeline.step_on_blocks <block>

  # several blocks at once, and the summary CSV
  python3 -m ros2_anomaly.pipeline.step_on_blocks --csv /tmp/l1.csv <block1> <block2>
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

from ros2_anomaly.config import CONFIGS_DIR

# Configuration of the Step detector.
STEP_CONFIG = CONFIGS_DIR / "step_detector.yaml"

GREEN = "\033[0;32m"; YELLOW = "\033[0;33m"; RED = "\033[0;31m"; END = "\033[0m"


def session_of(run: Path) -> Path | None:
    """The session_<ts> folder inside the run, the one L1 can read."""
    tr = run / "traces"
    if not tr.is_dir():
        return None
    sess = sorted(tr.glob("session_*"))
    return sess[-1] if sess else None


def injection_windows(run: Path, sess: Path) -> tuple[int, int, str | None]:
    """Start and end windows of the injection, and name of the target.

    t0_ns must be truncated to the microsecond before use: the CSV serialises
    window_start to the microsecond, t0_ns also has the nanoseconds, and those
    remainders shift EVERY window by one position. Checked on session C, 24445
    rows out of 24445 wrong with the published t0, zero after truncation.
    """
    log = run / "anomaly_log.json"
    info = sess / "session_info.json"
    if not log.is_file() or not info.is_file():
        return (-1, -1, None)
    rec = json.loads(log.read_text())["anomalies"][0]
    inf = json.loads(info.read_text())
    t0 = int(inf.get("t0_ns") or inf.get("start_time_ns") or 0)
    if not t0 or not rec.get("start_ns"):
        return (-1, -1, None)
    t0 = (t0 // 1000) * 1000
    w = float((inf.get("config") or {}).get("window_seconds", 10.0)) * 1e9
    target = (rec.get("target") or {}).get("process_name")
    return (int((rec["start_ns"] - t0) // w), int((rec["end_ns"] - t0) // w), target)


def run_l1(sess: Path, out: Path, baseline: Path | None) -> bool:
    argv = [sys.executable, "-m", "ros2_anomaly.detectors.step.cli",
            "--config", str(STEP_CONFIG),
            "--input-directory", str(sess),
            "--output-directory", str(out),
            "--batch"]
    if baseline:
        argv += ["--baseline-directory", str(baseline)]
    env = dict(os.environ)
    r = subprocess.run(argv, capture_output=True, text=True, env=env)
    return r.returncode == 0 and (out / "gating.csv").is_file()


def read_outputs(out: Path, w_start: int, w_end: int, target: str | None) -> dict:
    alerts = out / "alerts.csv"
    gating = out / "gating.csv"
    rows = list(csv.DictReader(alerts.open())) if alerts.is_file() else []

    inside = outside = 0
    per_node: Counter = Counter()
    for a in rows:
        try:
            w = int(a["window_id"])
        except (ValueError, KeyError):
            continue
        if w_start >= 0 and w_start <= w <= w_end:
            inside += 1
        else:
            outside += 1
        per_node[a["node_name"]] += 1

    dirty = tot = 0
    if gating.is_file():
        for g in csv.DictReader(gating.open()):
            tot += 1
            if g.get("is_clean") == "0":
                dirty += 1

    ranking = [n for n, _ in per_node.most_common()]
    position = None
    if target:
        for i, n in enumerate(ranking):
            if target in n:
                position = i + 1
                break

    return {
        "alarms": len(rows), "inside": inside, "outside": outside,
        "dirty_pct": (100.0 * dirty / tot) if tot else 0.0,
        "top": ranking[0] if ranking else "-",
        "position": position,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("blocks", nargs="+", type=Path)
    p.add_argument("--baseline", type=Path, default=None,
                   help="clean reference session. Without it, L1 starts cold")
    p.add_argument("--out", type=Path, default=Path("/tmp/l1_blocks"))
    p.add_argument("--csv", type=Path, default=None, help="summary as CSV")
    a = p.parse_args()

    if a.baseline and not a.baseline.is_dir():
        print(f"{RED}STOP{END} baseline does not exist: {a.baseline}")
        return 1

    mode = f"with reference {a.baseline.name}" if a.baseline else "cold start"
    print(f"\nL1 on {len(a.blocks)} blocks, {mode}\n")
    print(f"{'run':<28}{'alarms':>8}{'inside':>8}{'outside':>7}{'dirty':>9}  "
          f"{'top node':<28}{'target'}")
    print("-" * 108)

    csv_rows = []
    for block in a.blocks:
        if not block.is_dir():
            print(f"{RED}skip{END} {block}: does not exist")
            continue
        for run in sorted(block.glob("[0-9][0-9]_*")):
            sess = session_of(run)
            if sess is None:
                continue
            w_start, w_end, target = injection_windows(run, sess)
            out = a.out / block.name / run.name
            out.mkdir(parents=True, exist_ok=True)
            if not run_l1(sess, out, a.baseline):
                print(f"{run.name:<28}{RED}L1 failed{END}")
                continue
            r = read_outputs(out, w_start, w_end, target)

            # Without an injection the run is a baseline: the alarms are all
            # false positives by definition, and there is no target.
            if w_start < 0:
                pos = f"{YELLOW}baseline{END}"
            elif not target:
                # System anomalies (topic_spike, io_disk, ram_exhaust,
                # cpu_burst) hit the whole machine and declare no
                # process_name. Here localisation is not wrong, it is a
                # question that does not arise: calling it "absent" would make
                # a failure of what is not even an attempt.
                pos = "n/a"
            elif r["position"] is None:
                pos = f"{RED}absent{END}"
            elif r["position"] == 1:
                pos = f"{GREEN}1st{END}"
            elif r["position"] <= 3:
                pos = f"{YELLOW}#{r['position']}{END}"
            else:
                pos = f"{RED}#{r['position']}{END}"

            print(f"{run.name:<28}{r['alarms']:>8}{r['inside']:>8}{r['outside']:>7}"
                  f"{r['dirty_pct']:>8.2f}%  {r['top']:<28}{pos}")
            csv_rows.append({
                "block": block.name, "run": run.name,
                "target_name": target or "", "w_ini": w_start, "w_fin": w_end,
                "alarms": r["alarms"], "inside": r["inside"], "outside": r["outside"],
                "dirty_pct": round(r["dirty_pct"], 3),
                "node_top": r["top"], "target_position": r["position"] or "",
                "reference": a.baseline.name if a.baseline else "cold",
            })

    if a.csv and csv_rows:
        with a.csv.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(csv_rows[0]))
            w.writeheader()
            w.writerows(csv_rows)
        print(f"\nsummary: {a.csv}")

    with_target = [r for r in csv_rows if r["target_name"]]
    first = [r for r in with_target if r["target_position"] == 1]
    if with_target:
        print(f"\nlocalisation: the target is first in "
              f"{len(first)}/{len(with_target)} runs")
    print(f"full output in {a.out}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
