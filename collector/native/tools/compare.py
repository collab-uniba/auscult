#!/usr/bin/env python3
"""compare.py: puts the C++ aggregator against the Python path.

##############################################################
# WHY IT EXISTS                                              #
##############################################################
A faster aggregator that produces different numbers is useless: the data collected with the two paths would end up in the same table without being comparable.

This script takes an already archived session, for which the Python path has already written its CSV, redoes the same work with the C++ aggregator starting from the SAME trace bytes, and compares column by column.

Usage:
  python3 native/tools/compare.py /path/session_<ts> \\
      --binary native/build/ros2_trace_agg

--stream is the file where the stream of the aggregator is kept for the rebuild (default /tmp/agg_stream.bin).
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "src"))

from ros2_collector.state import SharedState                      # noqa: E402
from ros2_collector.native_consumer import read_records           # noqa: E402
from ros2_collector.window_flusher import _trace_statistics       # noqa: E402
from ros2_collector.config import DEFAULT_CONFIG                  # noqa: E402


TRACE_COLUMNS = ["cb_count", "pub_count", "cb_mean_us", "cb_std_us",
                 "cb_min_us", "cb_max_us", "cb_p95_us", "cb_p99_us"]


def archived_csv(sess: Path) -> dict:
    """(window_id, node_name) -> row, from the CSV already produced by Python."""
    out = {}
    for f in sorted(sess.glob("aggregated_*.csv")):
        if f.name.endswith(".psutil_only"):
            continue
        with f.open() as fh:
            for r in csv.DictReader(fh):
                out[(int(r["window_id"]), r["node_name"])] = r
    return out


def run_aggregator(binary: str, ctf: Path, t0: int, win_ns: int,
                   dest: Path) -> float:
    argv = [binary, "--ctf", str(ctf), "--t0-ns", str(t0),
            "--window-ns", str(win_ns), "--stats-seconds", "3600"]
    t = time.monotonic()
    with dest.open("wb") as fh:
        p = subprocess.run(argv, stdout=fh, stderr=subprocess.PIPE, text=False)
    duration = time.monotonic() - t
    err = p.stderr.decode("utf-8", "replace")
    for line in err.splitlines():
        if line.startswith("[agg]"):
            print("   " + line)
    if p.returncode != 0:
        print("the aggregator exited with code", p.returncode)
        print(err[-2000:])
        sys.exit(1)
    return duration


def seed_from_info(state, info: dict) -> int:
    """Seed the attribution maps from `nodes_discovered`.

    Almost all the nodes already exist when tracing starts, so their rcl_node_init does not appear in the trace: in this session there are SEVEN. Without seeding, every event ends up in unknown_<pid>, which is exactly the error documented in postprocess.py line 446 (30 rows out of 4078).

    Live this seeding is done by discover_ros2_nodes_fallback by querying the ROS graph; offline it is recovered from session_info.json, which is exactly what the post-processing path does.
    """
    n = 0
    ambiguous = set()
    for name, d in (info.get("nodes_discovered") or {}).items():
        pid = int(d.get("pid", 0) or 0)
        state.node_pid_map.setdefault(name, pid)
        if pid <= 0:
            continue
        other = state.pid_node_map.get(pid)
        if other is None:
            state.pid_node_map[pid] = name
            n += 1
        elif other != name:
            ambiguous.add(pid)
    state.ambiguous_pids.update(ambiguous)
    return n


def rebuild(stream: Path, config: dict, t0: int, info: dict) -> dict:
    """Read the stream back and fill SharedState as the collector would.

    The resolution of the names goes through the real handlers of TraceConsumer, which is the point of the division of labour: here there is no second copy of that logic.
    """
    from ros2_collector.trace_consumer import TraceConsumer

    state = SharedState(config)
    state.t0 = t0
    state.clock_offset = 0
    tc = TraceConsumer(state, "confronto")
    tc._clock_calibrated = True
    n_seeded = seed_from_info(state, info)
    print(f"   nodes seeded from session_info: {n_seeded}")

    handler = {
        "ros2:rcl_node_init": lambda f, pid: tc._handle_node_init(f, pid),
        "ros2:rcl_subscription_init": lambda f, pid: tc._handle_subscription_init(f, pid),
        "ros2:rclcpp_subscription_init": lambda f, pid: tc._handle_rclcpp_subscription_init(f),
        "ros2:rclcpp_subscription_callback_added":
            lambda f, pid: tc._handle_subscription_callback_added(f),
        "ros2:rcl_publisher_init": lambda f, pid: tc._handle_publisher_init(f, pid),
        "ros2:rcl_timer_init": lambda f, pid: tc._handle_timer_init(f, pid),
        "ros2:rclcpp_timer_link_node": lambda f, pid: tc._handle_timer_link_node(f, pid),
        "ros2:rclcpp_timer_callback_added":
            lambda f, pid: tc._handle_timer_callback_added(f, pid),
    }

    n_meta = 0
    n_win = 0
    with stream.open("rb") as fh:
        for kind, obj, durations in read_records(fh):
            if kind == "M":
                h = handler.get(obj.get("n"))
                if h:
                    h(obj.get("f") or {}, int(obj.get("pid", 0)))
                    n_meta += 1
            elif kind == "W":
                n_win += 1
                _pour_window(state, obj, durations)
    print(f"   metadata applied: {n_meta}   windows read: {n_win}")
    return state


def _pour_window(state, obj, durations):
    wid = int(obj["wid"])
    groups = obj.get("cb") or []
    cuts, start = [], 0
    for g in groups:
        n_samples = int(g[6])
        cuts.append((start, start + n_samples))
        start += n_samples

    for i, g in enumerate(groups):
        pid, handle, n, total, mn, mx, _ = (int(x) for x in g)
        hint = state.callback_topic_map.get(handle)
        node = state.get_node_for_event(pid, handle, topic_hint=hint)
        if not state.should_track_node(node):
            continue
        nwd = state.windows[wid][node]
        nwd.cb_count += n
        nwd.cb_sum_ns += total
        if n:
            nwd.cb_min_ns = min(nwd.cb_min_ns, mn)
            nwd.cb_max_ns = max(nwd.cb_max_ns, mx)
        a, b = cuts[i]
        if b > a and durations is not None:
            nwd.cb_ns_arrays.append(durations[a:b])

    for p in obj.get("pub") or []:
        pid, handle, count = int(p[0]), int(p[1]), int(p[2])
        entry = state.publisher_map.get(handle)
        if entry is not None:
            node = entry[0]
        else:
            topic = state.publisher_topic_map.get(handle)
            node = state.get_node_for_event(pid, topic_hint=topic)
        if not state.should_track_node(node):
            continue
        state.windows[wid][node].pub_count += count


def compare(expected: dict, state) -> int:
    """Column by column comparison. Returns the number of serious differences."""
    obtained = {}
    for wid, per_node in state.windows.items():
        for node, nwd in per_node.items():
            s = _trace_statistics(nwd)
            obtained[(wid, node)] = {
                "cb_count": nwd.cb_count, "pub_count": nwd.pub_count,
                **{k: round(s[k], 2) for k in
                   ("cb_mean_us", "cb_std_us", "cb_min_us", "cb_max_us",
                    "cb_p95_us", "cb_p99_us")},
            }

    expected_keys = {k for k, r in expected.items()
                     if int(r.get("cb_count") or 0) or int(r.get("pub_count") or 0)}
    obtained_keys = {k for k, r in obtained.items()
                     if r["cb_count"] or r["pub_count"]}

    only_py = expected_keys - obtained_keys
    only_cpp = obtained_keys - expected_keys
    common = expected_keys & obtained_keys

    print("\n   (window, node) keys with trace data:")
    print(f"     in common         {len(common)}")
    print(f"     Python only       {len(only_py)}")
    print(f"     C++ only          {len(only_cpp)}")

    if only_py:
        print("     examples Python only:", sorted(only_py)[:5])
    if only_cpp:
        print("     examples C++ only   :", sorted(only_cpp)[:5])

    diff = defaultdict(int)
    worst = defaultdict(float)
    examples = defaultdict(list)
    for k in sorted(common):
        a, b = expected[k], obtained[k]
        for col in TRACE_COLUMNS:
            va = float(a.get(col) or 0)
            vb = float(b[col])
            if col in ("cb_count", "pub_count"):
                if int(va) != int(vb):
                    diff[col] += 1
                    if len(examples[col]) < 3:
                        examples[col].append((k, int(va), int(vb)))
            else:
                d = abs(va - vb)
                if d > worst[col]:
                    worst[col] = d
                # Two hundredths: it is the resolution of the column itself, which is rounded to two decimals.
                if d > 0.02:
                    diff[col] += 1
                    if len(examples[col]) < 3:
                        examples[col].append((k, va, vb))

    print("\n   column           differences  maximum gap")
    serious = 0
    for col in TRACE_COLUMNS:
        n = diff[col]
        p = "" if col in ("cb_count", "pub_count") else f"{worst[col]:.6f}"
        status = "ok" if n == 0 else "DIFFERENT"
        print(f"   {col:<16} {n:>10}   {p:>14}  {status}")
        if n:
            serious += n
            for e in examples[col]:
                print(f"       {e}")
    return serious


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", type=Path)
    ap.add_argument("--binary", default="native/build/ros2_trace_agg")
    ap.add_argument("--stream", type=Path, default=Path("/tmp/agg_stream.bin"))
    a = ap.parse_args()

    sess = a.session
    info = json.loads((sess / "session_info.json").read_text())
    t0 = int(info.get("t0_ns") or info.get("start_time_ns"))
    win_s = float((info.get("config") or {}).get("window_seconds", 10.0))
    ctf = sess / "ctf"

    print(f"session  : {sess}")
    print(f"t0       : {t0}")
    print(f"window   : {win_s}s")

    print("\n== C++ aggregator")
    duration = run_aggregator(a.binary, ctf, t0, int(win_s * 1e9), a.stream)
    print(f"   time: {duration:.2f}s   stream: {a.stream.stat().st_size/1e6:.1f} MB")

    print("\n== rebuild in Python")
    config = dict(DEFAULT_CONFIG)
    config["window_seconds"] = win_s
    state = rebuild(a.stream, config, t0, info)

    print("\n== comparison with the archived CSV")
    expected = archived_csv(sess)
    print(f"   rows in the CSV: {len(expected)}")
    serious = compare(expected, state)

    print()
    if serious == 0:
        print("IDENTICAL: the native path reproduces the archived CSV.")
        return 0
    print(f"{serious} differences to explain before trusting the native path.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
