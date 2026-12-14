#!/usr/bin/env python3
"""Check that the corr_* modes really break a pair WITHOUT making Step fire.

The collector derives pub_count and cb_count from the LTTng tracepoints and the
rest from psutil. Here the same quantities are measured without a tracing
stack: the counts are declared by the node itself via --stats-file (one row per
10 s window, and they are by construction the same events rclcpp_publish and
callback_start count), the process metrics are sampled from /proc.

It does not replace the real capture. It isolates the only thing that can make
a session on the robot useless: whether the degradation point falls inside or
outside the Step band.

Usage:
    python3 valida_corr.py --mode corr_pub --baseline-s 180 --degrade-s 60

The keys of the --out JSON file keep their names.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import psutil

WINDOW_S = 10.0
# k_gating is PER METRIC, not a single one: in configs/step_detector.yaml it
# goes from 3.0 to 8.0. Using a single one is wrong in both directions and in
# the dangerous one it is very wrong - with a fixed 6.0 the pub_count band comes
# out twice as wide as the real one, and anomalies that Step actually flags
# would be promoted.
#
# And it must NOT be multiplied by 1.4826: ros2_anomaly/detectors/step/
# series_detector.py computes half_width = k_gating * MAD on the RAW MAD, and
# the 4.4478 already absorbs that factor (3.0 / 0.6745, that is three robust
# sigmas). Multiplying it again would widen the band by 48%.
K_GATING = {
    "cb_mean_us": 4.4478, "cb_p95_us": 4.4478, "cb_p99_us": 4.4478,
    "cb_max_us": 4.4478, "cb_std_us": 6.0, "cb_count": 8.0,
    "pub_count": 3.0, "cb_cpu_share": 6.0, "cpu_pct_mean": 6.0,
    "cpu_pct_max": 6.0, "rss_mb_mean": 6.0,
    "vol_ctx_per_s": 8.0, "invol_ctx_per_s": 8.0,
    # num_threads_mean is NOT among the 13 Step metrics: here it is an estimate
    # with the fallback k. For corr_thr it means that on that side Step is blind
    # because it does not look at all, not because it looks and does not see -
    # it must be said.
    "num_threads_mean": 6.0, "sink_cb_count": 8.0,
}
K_FALLBACK = 6.0

# For every mode, the pair that must break. The names are those of the
# collector columns; sink_cb_count is the cb_count of the second node of
# corr_chain.
PAIRS = {
    "corr":       ("cb_p95_us", "cb_mean_us"),
    "corr_pub":   ("pub_count", "cb_count"),
    "corr_cpu":   ("cpu_pct_mean", "cb_count"),
    "corr_thr":   ("cpu_pct_mean", "num_threads_mean"),
    "corr_chain": ("pub_count", "sink_cb_count"),
}

METRICS = ("pub_count", "cb_count", "sink_cb_count", "cb_mean_us",
           "cb_p95_us", "cpu_pct_mean", "rss_mb_mean", "num_threads_mean",
           "vol_ctx_per_s", "invol_ctx_per_s")


def sample(proc: psutil.Process, stop: threading.Event, out: list) -> None:
    """Sample /proc once a second, as the collector does."""
    proc.cpu_percent(None)
    prev = proc.num_ctx_switches()
    t_prev = time.monotonic()
    while not stop.is_set():
        time.sleep(1.0)
        try:
            cur = proc.num_ctx_switches()
            now = time.monotonic()
            dt = max(now - t_prev, 1e-6)
            out.append({
                "t": now,
                "cpu_pct_mean": proc.cpu_percent(None),
                "rss_mb_mean": proc.memory_info().rss / 1e6,
                "num_threads_mean": float(proc.num_threads()),
                "vol_ctx_per_s": (cur.voluntary - prev.voluntary) / dt,
                "invol_ctx_per_s": (cur.involuntary - prev.involuntary) / dt,
            })
            prev, t_prev = cur, now
        except psutil.Error:
            return


def band(values: list[float], metric: str = "") -> tuple[float, float, float]:
    """Step band median +- k*robust_sigma, without floors.

    The k is that OF THE METRIC, read from configs/step_detector.yaml.

    The floors (absolute_floor, relative_floor) can only WIDEN the half width,
    never narrow it. Checking against the band without floors is therefore the
    conservative test: if the degradation fits inside it, it fits inside also
    with the floors active.
    """
    s = sorted(values)
    n = len(s)
    med = s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])
    dev = sorted(abs(v - med) for v in s)
    mad = dev[n // 2] if n % 2 else 0.5 * (dev[n // 2 - 1] + dev[n // 2])
    hw = K_GATING.get(metric, K_FALLBACK) * mad
    return med - hw, med + hw, med


def fit_line(bx: list[float], by: list[float]) -> tuple[float, float, float]:
    """Least-squares regression plus standard deviation of the residuals."""
    n = len(bx)
    mx, my = sum(bx) / n, sum(by) / n
    sxx = sum((v - mx) ** 2 for v in bx)
    if sxx <= 0:
        return 0.0, my, 0.0
    b = sum((bx[i] - mx) * (by[i] - my) for i in range(n)) / sxx
    a0 = my - b * mx
    res = [by[i] - (a0 + b * bx[i]) for i in range(n)]
    sd = (sum(r * r for r in res) / max(n - 2, 1)) ** 0.5
    return b, a0, sd


def _find_binary(given: str) -> str:
    """The dummy node binary, looked for in the known places if it was not passed.

    Order: what the user asked for, then the install workspaces of the three
    machines (inj_ws on the robot, anomaly_ws in the container, ws under /root
    where the old default was), then the PATH.
    """
    if given:
        return given
    import glob as _g
    for pattern in ("/home/*/inj_ws/install/degrading_node_cpp/lib/degrading_node_cpp/degrading_node",
                    "/home/*/anomaly_ws/install/degrading_node_cpp/lib/degrading_node_cpp/degrading_node",
                    "/home/*/*_ws/install/degrading_node_cpp/lib/degrading_node_cpp/degrading_node",
                    "/root/ws/install/degrading_node_cpp/lib/degrading_node_cpp/degrading_node"):
        for c in sorted(_g.glob(pattern)):
            if os.access(c, os.X_OK):
                return c
    # fallback: a recursive search in the workspaces, because the colcon layout
    # can change from one machine to another
    for root in sorted(_g.glob("/home/*/*_ws/install")) + sorted(_g.glob("/home/*/*_ws/build")):
        for c in sorted(_g.glob(root + "/**/degrading_node", recursive=True)):
            if os.path.isfile(c) and os.access(c, os.X_OK):
                return c
    raise SystemExit("cannot find the dummy node binary: pass it with --bin")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=sorted(PAIRS))
    ap.add_argument("--baseline-s", type=float, default=180.0)
    ap.add_argument("--degrade-s", type=float, default=60.0)
    ap.add_argument("--bin", default="",
                    help="the dummy node binary; empty = look for it in the known places "
                         "(see _find_binary). The old default was under /root, which "
                         "the recording user cannot traverse: measured on the "
                         "TIAGo on 2026-10-02, 'Permission denied'.")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    # A leftover of the previous test with the SAME node name publishes on the
    # same topic, and the new node counts its callbacks as its own: measured on
    # Cb_count at 24000 where the maximum possible is 16000, with the
    # relation distorted and the residual inflated from 8 to 2935. The "does not
    # pass" result was an artefact of the contamination.
    # The scan skipped itself and its own ancestors, so passing
    # --bin (which puts "degrading_node" in the command line of THIS process)
    # made the script kill itself: measured on the server, the
    # program exited right after printing the leftovers. Now the own pid and the
    # whole chain of parents are excluded.
    _mine = {os.getpid()}
    try:
        _mine |= {x.pid for x in psutil.Process(os.getpid()).parents()}
    except psutil.Error:
        pass
    for q in psutil.process_iter(["cmdline"]):
        if q.pid in _mine:
            continue
        cmd = " ".join(q.info.get("cmdline") or [])
        if "degrading_node" in cmd and "--mode" in cmd:
            print(f"[{a.mode}] leftover to terminate: pid {q.pid}", flush=True)
            try:
                q.kill()
                q.wait(timeout=10)
            except psutil.Error:
                pass
    time.sleep(2.0)

    stats = Path(tempfile.mkdtemp()) / "stats.csv"
    name = f"corr_probe_{a.mode}"
    binary = _find_binary(a.bin)
    argv = [binary, "--mode", a.mode, "--node-name", name,
            "--baseline-s", str(a.baseline_s), "--degrade-s", str(a.degrade_s),
            "--heartbeat-hz", "100", "--stats-file", str(stats)]
    if a.mode == "corr":
        argv += ["--corr-msgs-per-tick", "10"]

    print(f"[{a.mode}] start: {' '.join(argv)}", flush=True)
    p = subprocess.Popen(argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(3.0)
    if p.poll() is not None:
        print(f"[{a.mode}] the node died at once (rc={p.returncode})")
        return 1

    proc = psutil.Process(p.pid)
    samples: list = []
    stop = threading.Event()
    threading.Thread(target=sample, args=(proc, stop, samples),
                     daemon=True).start()
    t_start = time.monotonic()
    try:
        while p.poll() is None:
            time.sleep(2.0)
    finally:
        stop.set()
        if p.poll() is None:
            p.terminate()
        p.wait(timeout=15)

    if not stats.exists():
        print(f"[{a.mode}] the node did not write {stats}")
        return 1

    # The count windows (from the node) and the psutil ones (from here) start
    # at the same instant up to the 3 s of initial wait: they are aligned on the
    # relative time, not on the index.
    windows: list[dict] = []
    with stats.open() as f:
        for r in csv.DictReader(f):
            t_rel = float(r["t_rel"])
            t_abs = t_start + t_rel - 3.0
            camp = [c for c in samples
                    if t_abs - WINDOW_S <= c["t"] < t_abs]
            if not camp:
                continue
            w = {"t_rel": t_rel, "dt_s": float(r["dt_s"]),
                 "degrade": int(r["degrade"]),
                 "pub_count": int(r["pub_count"]),
                 "cb_count": int(r["cb_count"]),
                 "sink_cb_count": int(r["sink_cb_count"]),
                 "cb_mean_us": float(r.get("cb_mean_us") or 0.0),
                 "cb_p95_us": float(r.get("cb_p95_us") or 0.0)}
            for k in ("cpu_pct_mean", "rss_mb_mean", "num_threads_mean",
                      "vol_ctx_per_s", "invol_ctx_per_s"):
                w[k] = sum(c[k] for c in camp) / len(camp)
            windows.append(w)

    # corr_chain: the consumer is a separate process and writes its own windows
    # apart. They are aligned on the relative time, not on the index: the two
    # processes start two seconds apart.
    sink_csv = Path(str(stats) + ".sink")
    if a.mode == "corr_chain":
        if not sink_csv.exists():
            print(f"[{a.mode}] the consumer did not write {sink_csv}: "
                  f"the fork did not work")
            return 1
        with sink_csv.open() as f:
            sink_rows = [(float(r["t_rel"]), int(r["sink_cb_count"]))
                         for r in csv.DictReader(f)]
        for w in windows:
            nearest = min(sink_rows, key=lambda r: abs(r[0] - w["t_rel"]),
                          default=None)
            w["sink_cb_count"] = nearest[1] if nearest else 0

    # First two windows: start-up and exploration of the ROS graph, they are not
    # steady state. Last window: almost always truncated, the node exits half
    # way. Counting it would make every count look out of band, which is an
    # artefact.
    clean = [f for f in windows if not f["degrade"]][2:]
    degraded = [f for f in windows if f["degrade"]]
    if degraded and degraded[-1]["dt_s"] < WINDOW_S * 0.9:
        degraded = degraded[:-1]
    if len(clean) < 6 or len(degraded) < 2:
        print(f"[{a.mode}] not enough windows: "
              f"{len(clean)} clean, {len(degraded)} degraded")
        return 1

    y, x = PAIRS[a.mode]
    print(f"\n=== {a.mode}: broken pair  {y}  <->  {x} ===")
    print(f"    {len(clean)} clean windows, {len(degraded)} degraded\n")

    marginals_ok = True
    rows = {}
    for k in METRICS:
        lo, hi, med = band([f[k] for f in clean], k)
        val = sum(f[k] for f in degraded) / len(degraded)
        inside = lo <= val <= hi
        if k in (y, x) and not inside:
            marginals_ok = False
        note = "" if inside else ("  <-- STEP FIRES" if k in (y, x) else "  (outside)")
        mark = ">>" if k in (y, x) else "  "
        print(f" {mark} {k:17s} clean {med:10.2f}   degraded {val:10.2f}   "
              f"band [{lo:10.2f},{hi:10.2f}]{note}")
        rows[k] = {"mediana": med, "degrado": val, "lo": lo, "hi": hi,
                   "dentro": inside}

    b, a0, sd = fit_line([f[x] for f in clean], [f[y] for f in clean])
    if sd <= 0:
        print(f"\n    {x} does not vary in the baseline: no relation to break")
        return 1
    dx = sum(f[x] for f in degraded) / len(degraded)
    dy = sum(f[y] for f in degraded) / len(degraded)
    expected = a0 + b * dx
    sigma = abs(dy - expected) / sd
    print(f"\n    clean relation     {y} = {b:.4f}*{x} + {a0:.2f}"
          f"   (residual sd {sd:.3f})")
    print(f"    in degradation     {x} = {dx:.2f}  ->  expected {y} = {expected:.2f}, "
          f"measured {dy:.2f}")
    print(f"    distance           {sigma:.1f} standard deviations")

    # If the residual is a large fraction of the scale, the relation was not
    # tight and the verdict would be on the noise. Better to say so than to give
    # a number.
    scale = (sum(abs(f[y]) for f in clean) / len(clean)) or 1.0
    noise = sd / scale
    if noise > 0.05:
        print(f"    WARNING: residual equal to {noise:.1%} of the scale of {y}. "
              f"The clean relation is not tight: check that there is no "
              f"second process publishing on the same topics.")

    ok = marginals_ok and sigma >= 5.0
    print(f"\n    OUTCOME: {'PASSES' if ok else 'DOES NOT PASS'}   "
          f"(marginals in band: {marginals_ok}, break >= 5 sd: {sigma >= 5.0})\n")

    if a.out:
        Path(a.out).write_text(json.dumps(
            {"mode": a.mode, "coppia": [y, x], "sigma": sigma,
             "marginali_in_banda": marginals_ok, "ok": ok,
             "pendenza": b, "intercetta": a0, "sd_residuo": sd,
             "metriche": rows, "finestre": windows}, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
