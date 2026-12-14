#!/usr/bin/env python3
"""capture_provenance.py: takes a snapshot of the environment of ONE collection session.

Why it exists. Neither the collector nor run_one.sh records the hardware or the
kind of simulator. The result is that the repo holds, without it showing:

  * 199 sessions taken with Gazebo Classic 11 (nodes /gazebo, /gazebo_ros2_control)
  * a container that today runs Ignition Fortress 6.16 (/gz_ros2_control, /bridge_ros_gz)
  * 118 runs with the hostname of the simulation laptop, kernel 6.17, python 3.10
  * completely different development machines (32 EPYC cores, 125 GB, KVM)

Comparing Step or Broken Correlation across sessions taken in different
environments makes no sense, but today nothing prevents it because the
information is not saved anywhere.

This script produces a provenance JSON and, above all, a COMPATIBILITY
FINGERPRINT: a short hash of only the fields that MUST match for two sessions
to be comparable. Different fingerprints = not comparable, full stop.

Usage:
    python3 capture_provenance.py --out provenance.json
    python3 capture_provenance.py --out p.json --session-dir traces/session_XXX
    python3 capture_provenance.py --compare a.json b.json

No mandatory dependency beyond the standard library: psutil and rclpy are used
if present, otherwise it falls back on /proc and on the ros2 CLI.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

TIMEOUT = 15

# The fields that make two sessions comparable. Changing one of them means
# changing experiment, not continuing the same one.
FINGERPRINT_FIELDS = (
    ("host", "hostname"),
    ("host", "cpu_model"),
    ("host", "cpu_cores_logical"),
    ("host", "ram_total_gb"),
    ("host", "virtualization"),
    ("simulator", "flavour"),
    ("simulator", "version"),
    ("ros", "distro"),
    ("ros", "rmw"),
    ("collector", "window_seconds"),
)


def _run(cmd: list[str], timeout: int = TIMEOUT) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return (r.stdout or r.stderr or "").strip()
    except Exception:  # noqa: BLE001
        return ""


def _read(path: str) -> str:
    try:
        return Path(path).read_text(errors="replace").strip()
    except Exception:  # noqa: BLE001
        return ""


# ---------------------------------------------------------------------------
# Host
# ---------------------------------------------------------------------------


def collect_host() -> dict[str, Any]:
    cpuinfo = _read("/proc/cpuinfo")
    model = ""
    m = re.search(r"^model name\s*:\s*(.+)$", cpuinfo, re.M)
    if m:
        model = m.group(1).strip()
    logical = cpuinfo.count("processor\t:") or os.cpu_count() or 0
    physical = len(set(re.findall(r"^core id\s*:\s*(\d+)$", cpuinfo, re.M))) or None

    ram_gb = None
    m = re.search(r"^MemTotal:\s+(\d+) kB$", _read("/proc/meminfo"), re.M)
    if m:
        ram_gb = round(int(m.group(1)) / 1024 / 1024, 1)

    gov = _read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor") or None

    in_container = (
        Path("/.dockerenv").exists()
        or "docker" in _read("/proc/1/cgroup")
        or "containerd" in _read("/proc/1/cgroup")
    )

    return {
        "hostname": socket.gethostname(),
        "kernel": platform.release(),
        "system": platform.system(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpu_model": model,
        "cpu_cores_logical": logical,
        "cpu_cores_physical": physical,
        "cpu_governor": gov,
        "ram_total_gb": ram_gb,
        "virtualization": _run(["systemd-detect-virt"]) or "unknown",
        "in_container": bool(in_container),
        "container_hint": os.environ.get("HOSTNAME", "") if in_container else "",
        "uptime_s": round(float((_read("/proc/uptime") or "0").split()[0]), 1),
        "loadavg": _read("/proc/loadavg").split()[:3],
    }


# ---------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------


# The order MATTERS: the most specific patterns first, otherwise the word
# "gazebo" inside "ign gazebo -r" makes Ignition look like Classic.
_SIM_PATTERNS = (
    ("ignition", ("ign gazebo", "ign-gazebo", "ignition-gazebo", "/usr/bin/ign")),
    ("gz_sim", ("gz sim", "gz-sim", "/usr/bin/gz ")),
    ("gazebo_classic", ("gzserver", "/usr/bin/gazebo", "gazebo-11")),
)

# ROS nodes that identify the simulator unambiguously.
_SIM_NODE_MARKERS = (
    ("gazebo_classic", ("/gazebo_ros2_control", "/gazebo_ros_planar_move", "/gazebo")),
    ("gz_based", ("/gz_ros2_control", "/bridge_ros_gz", "/ros_gz_bridge")),
)


def _running_sim() -> dict[str, str]:
    """Finds the simulator process by reading /proc, without dependencies."""
    for flavour, keys in _SIM_PATTERNS:
        for pid_dir in Path("/proc").iterdir():
            if not pid_dir.name.isdigit():
                continue
            cmdline = _read(str(pid_dir / "cmdline")).replace("\x00", " ").strip()
            if cmdline and any(k in cmdline for k in keys):
                return {"flavour": flavour, "cmdline": cmdline[:400], "pid": pid_dir.name}
    return {}


def _sim_from_graph(nodes: list[str]) -> str:
    """Infers the simulator from the ROS nodes. More reliable than the cmdline."""
    for flavour, markers in _SIM_NODE_MARKERS:
        if any(n in nodes for n in markers):
            return flavour
    return ""


def collect_simulator() -> dict[str, Any]:
    out: dict[str, Any] = {
        "flavour": "none",
        "version": "",
        "detected_from": "",
        "cmdline": "",
        "installed": {},
        "world": "",
    }

    if shutil.which("gzserver"):
        v = _run(["gzserver", "--version"])
        m = re.search(r"version\s+([0-9][0-9.]*)", v)
        out["installed"]["gazebo_classic"] = m.group(1) if m else v.splitlines()[0][:60]
    if shutil.which("ign"):
        out["installed"]["ignition"] = _run(["ign", "gazebo", "--versions"]).splitlines()[0] \
            if _run(["ign", "gazebo", "--versions"]) else _run(["ign", "--version"])[:40]
    if shutil.which("gz"):
        gzv = _run(["gz", "sim", "--versions"]) or _run(["gz", "--version"])
        out["installed"]["gz_sim"] = gzv.splitlines()[0] if gzv else ""

    running = _running_sim()
    if running:
        out["flavour"] = running["flavour"]
        out["cmdline"] = running["cmdline"]
        out["detected_from"] = f"processo pid {running['pid']}"
        m = re.search(r"world[_ =:]+(\S+)", running["cmdline"])
        if m:
            out["world"] = m.group(1)

    # The ROS graph is the most reliable source: /gz_ros2_control and
    # /gazebo_ros2_control cannot be confused. The texts of detected_from and
    # flavour_conflict go into the JSON and are kept as they were.
    nodes = [n.strip() for n in _run(["ros2", "node", "list"], timeout=25).splitlines()
             if n.strip().startswith("/")]
    from_graph = _sim_from_graph(nodes)
    out["flavour_from_graph"] = from_graph
    if from_graph:
        classic = from_graph == "gazebo_classic"
        proc_classic = out["flavour"] == "gazebo_classic"
        if out["flavour"] == "none":
            out["flavour"] = "gazebo_classic" if classic else "gz_sim"
            out["detected_from"] = "grafo ROS"
        elif classic != proc_classic:
            out["flavour_conflict"] = (
                f"processo dice {out['flavour']}, grafo dice {from_graph}: "
                "vince il grafo"
            )
            out["flavour"] = "gazebo_classic" if classic else out["flavour"]
            if not classic and proc_classic:
                out["flavour"] = "gz_sim"
            out["detected_from"] = "grafo ROS (conflitto con la cmdline)"

    out["version"] = out["installed"].get(out["flavour"], "")
    if not out["version"] and out["flavour"] in ("gz_sim", "ignition"):
        out["version"] = out["installed"].get("gz_sim") or out["installed"].get("ignition", "")
    return out


# ---------------------------------------------------------------------------
# ROS
# ---------------------------------------------------------------------------


def collect_ros() -> dict[str, Any]:
    nodes_raw = _run(["ros2", "node", "list"], timeout=25)
    nodes = sorted({n.strip() for n in nodes_raw.splitlines() if n.strip().startswith("/")})

    controllers: dict[str, str] = {}
    ctl_raw = _run(["ros2", "control", "list_controllers"], timeout=25)
    for line in ctl_raw.splitlines():
        clean = re.sub(r"\x1b\[[0-9;]*m", "", line).split()
        if len(clean) >= 3:
            controllers[clean[0]] = clean[-1]

    trace_status = _run(["ros2", "run", "tracetools", "status"], timeout=20)
    trace_enabled = None
    if "enabled" in trace_status.lower():
        trace_enabled = True
    elif "disabled" in trace_status.lower():
        trace_enabled = False

    # simulator marker seen from the graph: tells Classic from Ignition
    sim_nodes = [n for n in nodes if re.search(r"gazebo|/gz_|bridge_ros_gz", n)]

    return {
        "distro": os.environ.get("ROS_DISTRO", ""),
        "domain_id": os.environ.get("ROS_DOMAIN_ID", "0"),
        "rmw": os.environ.get("RMW_IMPLEMENTATION", "") or _run(["ros2", "doctor", "--report"])[:0] or "default",
        "localhost_only": os.environ.get("ROS_LOCALHOST_ONLY", ""),
        "n_nodes": len(nodes),
        "nodes": nodes,
        "simulator_nodes": sim_nodes,
        "controllers": controllers,
        "tracetools_status": trace_status.splitlines()[0] if trace_status else "",
        "tracing_enabled": trace_enabled,
    }


# ---------------------------------------------------------------------------
# Tracing and collector
# ---------------------------------------------------------------------------


def collect_tracing() -> dict[str, Any]:
    bt2_ok = False
    try:
        import bt2  # noqa: F401
        bt2_ok = True
    except Exception:  # noqa: BLE001
        pass
    return {
        "lttng": _run(["lttng", "--version"]).splitlines()[0] if shutil.which("lttng") else "",
        "babeltrace2": _run(["babeltrace2", "--version"]).splitlines()[0] if shutil.which("babeltrace2") else "",
        "python_bt2_importable": bt2_ok,
        "sessiond_running": bool(_run(["pgrep", "-x", "lttng-sessiond"])),
        "relayd_running": bool(_run(["pgrep", "-x", "lttng-relayd"])),
        "user_in_tracing_group": "tracing" in _run(["id", "-nG"]).split(),
    }


def collect_collector(collector_dir: Path | None) -> dict[str, Any]:
    out: dict[str, Any] = {"dir": str(collector_dir) if collector_dir else "", "found": False}
    if collector_dir is None or not collector_dir.is_dir():
        return out
    out["found"] = True
    out["git_commit"] = _run(["git", "-C", str(collector_dir), "rev-parse", "--short", "HEAD"])
    out["git_dirty"] = bool(_run(["git", "-C", str(collector_dir), "status", "--porcelain"]))
    cfg = collector_dir / "config.yaml"
    if cfg.is_file():
        text = cfg.read_text(errors="replace")

        def grab(key: str, cast=str):
            m = re.search(rf"^\s*{key}\s*:\s*(\S+)", text, re.M)
            if not m:
                return None
            try:
                return cast(m.group(1))
            except Exception:  # noqa: BLE001
                return m.group(1)

        out.update({
            "window_seconds": grab("window_seconds", int),
            "grace_period_seconds": grab("grace_period_seconds", int),
            "save_mode": grab("save_mode"),
            "rolling_minutes": grab("rolling_minutes", int),
            "subbuf_size_bytes": grab("subbuf_size_bytes", int),
            "num_subbuf": grab("num_subbuf", int),
            "gpu_metrics": grab("gpu_metrics"),
            "n_tracepoints": len(re.findall(r"^\s*-\s*ros2:", text, re.M)),
        })
    return out


def collect_repo(repo_dir: Path | None) -> dict[str, Any]:
    if repo_dir is None or not repo_dir.is_dir():
        return {"found": False}
    return {
        "found": True,
        "dir": str(repo_dir),
        "git_commit": _run(["git", "-C", str(repo_dir), "rev-parse", "--short", "HEAD"]),
        "git_dirty": bool(_run(["git", "-C", str(repo_dir), "status", "--porcelain"])),
    }


# ---------------------------------------------------------------------------
# Fingerprint
# ---------------------------------------------------------------------------


def compute_fingerprint(prov: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    parts: dict[str, Any] = {}
    for section, key in FINGERPRINT_FIELDS:
        parts[f"{section}.{key}"] = prov.get(section, {}).get(key)
    blob = json.dumps(parts, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:12], parts


def build(collector_dir: Path | None, repo_dir: Path | None,
          session_dir: Path | None, note: str) -> dict[str, Any]:
    prov: dict[str, Any] = {
        "schema": "session-provenance-v1",
        "captured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "captured_ns": time.time_ns(),
        "note": note,
        "host": collect_host(),
        "simulator": collect_simulator(),
        "ros": collect_ros(),
        "tracing": collect_tracing(),
        "collector": collect_collector(collector_dir),
        "repo": collect_repo(repo_dir),
        "session_dir": str(session_dir) if session_dir else "",
    }
    fp, parts = compute_fingerprint(prov)
    prov["compatibility_fingerprint"] = fp
    prov["compatibility_fields"] = parts
    return prov


def summarize(prov: dict[str, Any]) -> str:
    h, s, r, t = prov["host"], prov["simulator"], prov["ros"], prov["tracing"]
    sim = f"{s['flavour']} {s.get('version','')}".strip()
    if s["flavour"] == "none":
        sim = "no simulator detected (real robot?)"
    lines = [
        f"fingerprint     {prov['compatibility_fingerprint']}",
        f"host            {h['hostname']}  ({h['cpu_model'] or '?'}, "
        f"{h['cpu_cores_logical']} core, {h['ram_total_gb']} GB, virt={h['virtualization']})",
        f"kernel/python   {h['kernel']} / {h['python']}"
        + ("  [inside a container]" if h["in_container"] else ""),
        f"simulator       {sim}",
        f"sim nodes       {', '.join(r['simulator_nodes']) or '(none)'}",
        f"ROS             {r['distro']}  domain={r['domain_id']}  nodes={r['n_nodes']}"
        f"  controllers={len(r['controllers'])}",
        f"tracing         {r['tracetools_status'] or '?'}"
        f"   bt2={'yes' if t['python_bt2_importable'] else 'NO'}"
        f"   tracing group={'yes' if t['user_in_tracing_group'] else 'NO'}",
    ]
    c = prov["collector"]
    if c.get("found"):
        lines.append(
            f"collector       git={c.get('git_commit','?')}"
            f"{'+dirty' if c.get('git_dirty') else ''}"
            f"  window={c.get('window_seconds')}s  save={c.get('save_mode')}"
            f"  buffer={c.get('subbuf_size_bytes')}x{c.get('num_subbuf')}"
            f"  tracepoint={c.get('n_tracepoints')}"
        )
    if r["tracing_enabled"] is False:
        lines.append("  !! TRACING DISABLED: cb_* and pub_count will stay at zero")
    if s["flavour"] == "ignition" or s["flavour"] == "gz_sim":
        lines.append("  !! Ignition/gz-sim simulator: NOT comparable with the historical "
                     "data taken with Gazebo Classic 11")
    return "\n".join(lines)


def compare(a: dict[str, Any], b: dict[str, Any]) -> int:
    fa, fb = a["compatibility_fingerprint"], b["compatibility_fingerprint"]
    print(f"A  {fa}   {a['host']['hostname']}  {a['captured_at']}")
    print(f"B  {fb}   {b['host']['hostname']}  {b['captured_at']}")
    if fa == fb:
        print("\nCOMPARABLE: same fingerprint.")
        return 0
    print("\nNOT COMPARABLE. Fields that differ:")
    for k in a["compatibility_fields"]:
        va, vb = a["compatibility_fields"][k], b["compatibility_fields"].get(k)
        if va != vb:
            print(f"  {k}\n      A = {va}\n      B = {vb}")
    return 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Provenance of a collection session.")
    p.add_argument("--out", type=Path, default=None, help="JSON file to write.")
    p.add_argument("--collector-dir", type=Path,
                   default=Path(os.environ.get("COLLECTOR_DIR", Path(__file__).resolve().parents[2] / "collector")))
    p.add_argument("--repo-dir", type=Path, default=Path.cwd())
    p.add_argument("--session-dir", type=Path, default=None,
                   help="Collector session to attach the provenance to.")
    p.add_argument("--note", default="", help="Free note (e.g. 'session A idle 130 min').")
    p.add_argument("--compare", nargs=2, type=Path, metavar=("A.json", "B.json"))
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)

    if args.compare:
        return compare(json.loads(args.compare[0].read_text()),
                       json.loads(args.compare[1].read_text()))

    prov = build(args.collector_dir, args.repo_dir, args.session_dir, args.note)
    if not args.quiet:
        print(summarize(prov))
    out = args.out
    if out is None and args.session_dir:
        out = args.session_dir / "provenance.json"
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(prov, indent=2), encoding="utf-8")
        if not args.quiet:
            print(f"\nwritten to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
