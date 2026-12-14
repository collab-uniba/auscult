#!/usr/bin/env python3
"""CPU, memory, GPU and disks of the machine during the launch, one run only (experiment launch/machine), one point per
minute, with the system/ names that MLflow shows in the System metrics tab. It ends when the executor dies (--pid). The metric names
(system/..., machine/...), the experiment, the run name and the run description are part of the MLflow interface of the
launch."""
import argparse
import os
import shutil
import subprocess
import time

from ros2_anomaly.config import CAMPAIGN_DIR, LAUNCH_MLFLOW_DIR
from ros2_anomaly.tracking import mlflow_tracking as TM


def sample(previous):
    v = list(map(int, open("/proc/stat").readline().split()[1:8]))
    tot, idle = sum(v), v[3] + v[4]
    cpu = 100.0 * (1 - (idle - previous[1]) / max(tot - previous[0], 1)) if previous else None
    mem = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo") if ":" in l and len(l.split()) >= 2}
    # the two disks: the data disk that holds the campaign (the parent of config.CAMPAIGN_DIR) and the local disk that
    # holds the MLflow store (the parent of config.LAUNCH_MLFLOW_DIR)
    d = {"system/system_memory_usage_percentage": 100.0 * (1 - mem["MemAvailable"] / mem["MemTotal"]),
         "system/system_memory_usage_megabytes": (mem["MemTotal"] - mem["MemAvailable"]) / 1024,
         "system/disk_available_megabytes": shutil.disk_usage(CAMPAIGN_DIR.parent).free / 2**20,
         "machine/local_disk_free_gb": shutil.disk_usage(LAUNCH_MLFLOW_DIR.parent).free / 2**30,
         "machine/load_1min": os.getloadavg()[0],
         "machine/dentry": int(open("/proc/sys/fs/dentry-state").read().split()[0])}
    if cpu is not None:
        d["system/cpu_utilization_percentage"] = cpu
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=20).stdout
        for i, l in enumerate(q.strip().splitlines()):
            u, m = [float(x) for x in l.split(",")]
            d[f"system/gpu_{i}_utilization_percentage"] = u
            d[f"system/gpu_{i}_memory_usage_megabytes"] = m
    except Exception:                                          # noqa: BLE001
        pass
    return d, (tot, idle)


def main():
    # telemetry off before mlflow is imported (at import time in the frozen script; here importing does nothing)
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    p = argparse.ArgumentParser(description="CPU, memory, GPU and disks of the machine as one MLflow run, until --pid dies")
    p.add_argument("--pid", type=int, required=True, help="pid of the executor of the launch")
    p.add_argument("--step", type=float, default=60.0, dest="step", help="seconds between two points")
    a = p.parse_args()
    from mlflow.entities import Metric
    c = TM.client()
    r = c.create_run(TM.experiment("launch/machine"), run_name=time.strftime("machine %Y-%m-%d %H:%M"),
                     tags={"mlflow.note.content": "CPU, memory, GPU and disks of the server during the launch, one point per minute."})
    rid, previous, i = r.info.run_id, None, 0
    while os.path.exists(f"/proc/{a.pid}"):
        d, previous = sample(previous)
        try:
            now = int(time.time() * 1000)
            c.log_batch(rid, metrics=[Metric(k, float(v), now, i) for k, v in d.items()])
        except Exception as e:                                 # noqa: BLE001
            print(f"machine: {e!r}", flush=True)
        i += 1
        time.sleep(a.step)
    c.set_terminated(rid, "FINISHED")


if __name__ == "__main__":
    main()
