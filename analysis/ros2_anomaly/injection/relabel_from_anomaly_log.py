"""Realign the labels/metrics of a part B run to the ground truth of anomaly_log.json.

Why it is needed:
    With --anomaly-start 0, run_one.sh measures start/end of the WHOLE
    degrading_node process (clean baseline included), so the initial
    metrics.json labels windows 0-29 as anomalous too. The anomaly_log.json
    written by the node instead delimits ONLY the degradation. This script
    rebuilds the t0 of the test session from meta.json, converts the
    start_ns/end_ns of the log into seconds relative to the session, reruns
    the labeller and updates the anomaly block of meta.json.

Usage (from the repo root):
    python3 ros2_anomaly/injection/relabel_from_anomaly_log.py \
        --run-dir experiments/results/phase5_sim_v2/runs/hri_memory_leak_run1
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--window-size-s", type=float, default=10.0)
    args = p.parse_args()

    run = Path(args.run_dir)
    meta_path = run / "meta.json"
    log_path = run / "anomaly_log.json"
    if not meta_path.exists():
        sys.exit(f"ERROR: {meta_path} does not exist")
    if not log_path.exists():
        sys.exit(f"ERROR: {log_path} does not exist (the node did not write the ground truth)")

    meta = json.loads(meta_path.read_text())
    an = meta.get("anomaly") or {}
    if not an.get("actual_start_ns") or not an.get("time_range_seconds"):
        sys.exit("ERROR: meta.json without actual_start_ns/time_range_seconds, "
                 "cannot rebuild the t0 of the test session")

    # run_one launched the node at +old_start_s from the t0 of the test session:
    # t0 = actual_start_ns - old_start_s. With --anomaly-start 0, old_start_s ~ 0.
    old_range = str(an["time_range_seconds"])
    old_start_s = float(old_range.split("-")[0])
    test_start_ns = int(an["actual_start_ns"]) - int(old_start_s * 1e9)

    rec = json.loads(log_path.read_text())["anomalies"][0]
    if not rec.get("start_ns"):
        sys.exit("ERROR: anomaly_log.json with start_ns=0 (degradation never started?)")

    new_start_s = (rec["start_ns"] - test_start_ns) / 1e9
    new_end_s = (rec["end_ns"] - test_start_ns) / 1e9
    new_range = f"{new_start_s:.3f}-{new_end_s:.3f}"
    print(f"[relabel] {run.name}: range {old_range} -> {new_range} "
          f"(windows {int(new_start_s // args.window_size_s)}-"
          f"{int(new_end_s // args.window_size_s)})")

    subprocess.run(
        [sys.executable, "-m", "ros2_anomaly.evaluation.labeller",
         "--gating", str(run / "gating.csv"),
         "--output", str(run),
         "--window-size-s", str(args.window_size_s),
         "--anomaly-time-range", new_range],
        check=True,
    )

    an.update({
        "actual_start_ns": rec["start_ns"],
        "actual_end_ns": rec["end_ns"],
        "time_range_seconds": new_range,
        "declared_duration_seconds": rec.get("degrade_s"),
        # The value is written to meta.json as it always was (on-disk content).
        "ground_truth_source": "anomaly_log.json (solo finestra di degradazione)",
    })
    meta["anomaly"] = an
    meta_path.write_text(json.dumps(meta, indent=2))
    print("[relabel] metrics.json regenerated, meta.json updated")
    return 0


if __name__ == "__main__":
    sys.exit(main())
