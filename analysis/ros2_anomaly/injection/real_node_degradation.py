"""real_node_degradation.py: degrades a real ROS 2 node FROM THE OUTSIDE, without touching its code.

WHY IT EXISTS.
In the corpus collected with the honest protocol the node that falls ill is always one of our dummy nodes
(/corr_probe, /corr_pubratio, /corr_cpumsg, /corr_thrleak, /corr_link, /creep_probe).
They are real ROS 2 nodes, but they are nodes we added ourselves: their output does not enter the
control loop, so no propagation is observed, and their clean behaviour is more stationary than that
of a production node, so "normal" is easier to model.
This module serves the TWIN-ARM COMPARISON: the same fault, in the same campaign, once on the dummy node
and once on a real node of the stack, and the measure that answers the objection is the paired
difference between the two twin rows.
The arm and the pair are declared with --braccio and --coppia and end up in the log.

WHAT IT DOES.
Given the NAME of a ROS node (for example /move_group) it finds its process and degrades it from the
outside for a declared duration, then puts everything back as it was.
It does not touch the node's code, does not recompile it, does not relaunch it: it acts on its process.
The ground truth stays EXACT, because we know which process we throttled, with which mechanism and
in which second.

THE MECHANISMS, in order of priority.
  fame_cpu                CPU starvation with a ramp, the twin of our slow degradation.
                          Preferred mode: quota on the control group (cgroup v2, cpu.max).
                          Fallback: processes competing on the same set of cores.
  congelamenti            short bursts of SIGSTOP and SIGCONT.
  pressione_memoria       memory.high on the target's control group; declared fallback.
  declassamento_priorita  nice 19 and SCHED_IDLE on all the target's threads.
  ritardo_messaggi        netem on the target's UDP ports, to break a correlation.
  ciclo_di_vita           deactivates a MANAGED node with `ros2 lifecycle set deactivate` and
                          reactivates it at the end. It is the only mechanism in the file that
                          zeroes the flow without any operating system resource being scarce:
                          cpu, memory and threads stay still while cb_count and pub_count go to
                          zero. The ground truth has an independent witness, the topic
                          <node>/transition_event, which however is an ORACLE and must never be
                          fed to a detector.

The mode actually used and any fallback are ALWAYS declared in the log, in the fields
degrado.meccanismo_effettivo and degrado.ripiego: a campaign in which nobody knows which tool bit
cannot be analysed.

THE GROUND TRUTH.
The log is an anomaly_log.json in the same format the pipeline already reads (the keys that
build_dataset.anomaly_range_seconds and shared.eval.labeller actually consume are anomaly_type,
start_ns, end_ns, duration_seconds, return_code and target.process_name).
Everything else lives in the extra field "degrado", which old readers ignore.
One detail is deliberate: if the efficacy check says the injection did not bite, the exit code is
non-zero, and build_dataset on its own downgrades the run to a sham control instead of counting it
as a positive to detect.
An injection that silently does not bite is the easiest way to ruin a campaign.

SAFETY.
The restore is guaranteed even if this process dies or is interrupted.
Three overlapping nets: a signal handler, a finally block, and a detached GUARDIAN that keeps the
restore recipe on disk and applies it if the parent disappears (SIGKILL included).
Recipes left orphaned are applied by hand with --ripristina-orfani.
There is a list of FORBIDDEN targets (motion control and safety) and an explicit switch,
--conferma-robot-fisico, is needed to run outside the simulation.

USAGE.
    # dry run, touches nothing
    python3 real_node_degradation.py --nodo /talker --meccanismo fame_cpu --durata-s 600 --dry-run

    # CPU starvation with a ramp of +3%/min for 20 minutes
    python3 real_node_degradation.py --nodo /move_group --meccanismo fame_cpu \\
        --durata-s 1200 --rampa-per-minuto 3 \\
        --log-file /path/run/anomaly_log.json --braccio nodo_vero --coppia creep_01

    # short freezes
    python3 real_node_degradation.py --nodo /expressive_eyes --meccanismo congelamenti \\
        --durata-s 300 --stop-ms 200 --periodo-ms 1000 --log-file .../anomaly_log.json

    # lifecycle step on a managed node (the cheapest one in the catalogue)
    python3 real_node_degradation.py --nodo /play_motion2_mgr --meccanismo ciclo_di_vita \\
        --durata-s 60 --tipo-anomalia ciclo_di_vita_disattivato \\
        --log-file .../anomaly_log.json --braccio nodo_vero

    # SHAM RECORDING: everything but the fault, it is the negative control
    python3 real_node_degradation.py --nodo /move_group --meccanismo fame_cpu \\
        --durata-s 40 --finta --log-file .../anomaly_log.json --braccio nodo_vero

    # cleanup of orphaned recipes
    python3 real_node_degradation.py --ripristina-orfani

EXIT CODES.
    0  injection performed and the efficacy check says it bit
    2  safety refusal or wrong usage (nothing was touched)
    3  injection performed but it did NOT bite: the run counts as a sham control.
       The sham recording of --finta also exits with it, on purpose: this way
       no reader can mistake it for a positive. The two are told apart by
       degrado.finta in the log, not by the exit code.
    4  the target process disappeared during the injection
    5  the restore failed: to be looked at by hand, right away
    6  the target was not found
"""

from __future__ import annotations

import argparse
import errno
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

# ── Constants ───────────────────────────────────────────────────────────────

MECHANISMS = (
    "fame_cpu",
    "congelamenti",
    "pressione_memoria",
    "declassamento_priorita",
    "ritardo_messaggi",
    "ciclo_di_vita",
)

CGROUP_ROOT = Path("/sys/fs/cgroup")
HZ = os.sysconf("SC_CLK_TCK")

# Where the restore recipes end up: the guardian reads them and --ripristina-orfani
# reads them again. Overridable for the tests with DEGRADATORE_STATO.
STATE_DIR = Path(os.environ.get("DEGRADATORE_STATO", "/tmp/degradatore_nodo_vero"))

# FORBIDDEN targets on the physical robot: motion control and safety.
# The comparison is by SUBSTRING on the node name and on the process command
# line, as tf_publisher_drop.sh does, because a node can show up with or
# without a namespace and the substring is the only defence that cannot be
# bypassed by distraction.
# Throttling one of these on a real robot can make it fall or move in an
# uncommanded way: it is not a risk this experiment has to run.
VIETATI = (
    "controller_manager",
    "ros2_control_node",
    "joint_state_broadcaster",
    "joint_trajectory_controller",
    "robot_state_publisher",
    "mobile_base_controller",
    "base_controller",
    "arm_controller",
    "arm_left_controller",
    "arm_right_controller",
    "torso_controller",
    "head_controller",
    "gripper_controller",
    "safety",
    "emergency",
    "estop",
    "e_stop",
    "twist_mux",
    "cmd_vel",
    "laser_filter",
    "pal_safety",
    "collision",
    "watchdog",
    # nav2, added before block B (a reserved block with anomalies).
    # With the base live, throttling one of these can make a hundred and fifty kilos
    # of robot swerve. Checked one by one: none was covered by the entries above.
    # The targets of block B stay those of the catalogue, /move_group and the dummy nodes: this
    # tuple is the net against distraction, not the selection mechanism.
    "controller_server",
    "planner_server",
    "costmap",
    "velocity_smoother",
    "bt_navigator",
    "amcl",
    # nav2, second round, added after a reserved block: on its real graph (172 nodes) the 29 previous entries
    # covered 32 nodes and left these fourteen open to attack:
    #   /behavior_server, /global_behavior_server  run the recoveries (spin in
    #     place, back up, drive on) and PUBLISH ON cmd_vel: they move the base;
    #   /waypoint_follower, /navigate_to_waypoint, /navigate_through_waypoints,
    #     /navigate_to_target, /navigate_to_zone and the two _rclcpp_node: they send goals;
    #   /docking_manager  drives the base to dock with the charging station;
    #   /lifecycle_manager_navigation, _localization, _laser, _advanced_navigation
    #     do not move the base, but throttling them can switch off half the stack,
    #     laser and localization included.
    # Checked before adding them: no target of the TIAGo catalogue contains
    # one of these five (they are all /move_group), so no launch is blocked.
    # Like the six: a net against distraction, not a selection mechanism.
    "behavior_server",
    "docking",
    "lifecycle_manager",
    "navigate_",
    "waypoint",
)

# A real ROS node takes tens of MB: below this threshold we have almost
# certainly hooked a shell (launch shell, log wrapper) and throttling it
# would produce nothing. Same threshold and same reason as tf_publisher_drop.sh,
# where the SIGSTOP ended up on the wrapper and the run looked successful.
MIN_RSS_KB = 10 * 1024

# Process names that are never the node: shells, launchers, log tools.
SHELLS = {
    "bash", "sh", "dash", "zsh", "pgrep", "ps", "tee", "unbuffer", "multilog",
    "timeout", "env", "su", "sudo", "xargs", "docker", "flock",
}
# "ros2 run" came in here, measured in the container and not
# inferred. A node started with `ros2 run demo_nodes_cpp talker --ros-args -r
# __node:=nodo_finto_stack` produces TWO processes: the ros2cli launcher (26 MB
# of Python, above the shell threshold, with the node name on the command
# line, hence rank 2 for __node:=) and the real node. Without this entry the
# LAUNCHER won, and the consequences were two, both silent: throttling the
# launcher does not touch the node, and the launcher has no UDP port, so the
# message delay was declared impossible on a node that does have ports
# (7410, 7411, 34311, seen with ss).
# It is the same error already documented in anomaly_injector._degrading_bin,
# where the collector attributed the node to the launcher's PID.
# The degrader's own process is skipped in every form it can be started in:
# by file path (real_node_degradation.py, also how it relaunches itself), as a
# module (python3 -m ros2_anomaly.injection.real_node_degradation), and under
# its old file name (degrada_nodo_vero.py) from a checkout that predates the
# restructure.
SHELL_CMDLINE_PATTERNS = ("pgrep", "real_node_degradation.py",
                          "ros2_anomaly.injection.real_node_degradation",
                          "degrada_nodo_vero.py", "ros2 launch", "ros2 run",
                          "multilog", "unbuffer")

# How the collector names the kind of match (discovery._NOME_RANGO).
RANK_NAME = {4: "mappa_collector", 3: "esatto", 2: "ros_args", 1: "sottostringa"}


class SafetyRefusal(Exception):
    """The degrader stops before touching anything."""


class Fallback(Exception):
    """The preferred mode is not available: move on to the declared fallback."""


# ── Reading /proc ───────────────────────────────────────────────────────────


def _alive(pid: int) -> bool:
    if pid is None:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError as e:
        return e.errno == errno.EPERM


def _stat_fields(pid: int) -> list[str] | None:
    """Fields of /proc/<pid>/stat, with comm handled properly (it can contain spaces)."""
    if pid is None:
        return None
    try:
        line = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return None
    cut = line.rfind(")")
    if cut < 0:
        return None
    return [line[: line.find(" ")], line[line.find("(") + 1: cut]] + line[cut + 2:].split()


def _tids_of(pid: int) -> list[int]:
    if pid is None:
        return []
    try:
        return sorted(int(t) for t in os.listdir(f"/proc/{pid}/task"))
    except OSError:
        return []


def _cmdline(pid: int) -> str:
    if pid is None:
        return ""
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return ""
    return raw.replace(b"\0", b" ").decode("utf-8", "replace").strip()


def _comm(pid: int) -> str:
    if pid is None:
        return ""
    try:
        return Path(f"/proc/{pid}/comm").read_text().strip()
    except OSError:
        return ""


def _rss_kb(pid: int) -> int:
    if pid is None:
        return 0
    try:
        for r in Path(f"/proc/{pid}/status").read_text().splitlines():
            if r.startswith("VmRSS:"):
                return int(r.split()[1])
    except OSError:
        pass
    return 0


def snapshot(pid: int) -> dict | None:
    """Snapshot of the process counters: it is the basis of the efficacy check.

    Everything summed over ALL threads, not just the leader: in a ROS node the work
    lives in the executor spins, which are almost never the main thread.
    """
    fields = _stat_fields(pid)
    if fields is None:
        return None
    utime = int(fields[13])
    stime = int(fields[14])
    state = fields[2]
    voluntary = involuntary = majflt = 0
    for tid in _tids_of(pid):
        try:
            text = Path(f"/proc/{pid}/task/{tid}/status").read_text()
        except OSError:
            continue
        for r in text.splitlines():
            if r.startswith("voluntary_ctxt_switches:"):
                voluntary += int(r.split()[1])
            elif r.startswith("nonvoluntary_ctxt_switches:"):
                involuntary += int(r.split()[1])
        c = _task_stat_fields(pid, tid)
        if c:
            majflt += int(c[11])
    return {
        "t": time.monotonic(),
        "tick_cpu": utime + stime,
        "stato": state,
        "n_thread": len(_tids_of(pid)),
        "rss_kb": _rss_kb(pid),
        "ctx_volontari": voluntary,
        "ctx_involontari": involuntary,
        "majflt": majflt,
    }


def _task_stat_fields(pid: int, tid: int) -> list[str] | None:
    try:
        line = Path(f"/proc/{pid}/task/{tid}/stat").read_text()
    except OSError:
        return None
    cut = line.rfind(")")
    if cut < 0:
        return None
    return [line[: line.find(" ")], line[line.find("(") + 1: cut]] + line[cut + 2:].split()


def difference(a: dict, b: dict) -> dict:
    """Rates between two snapshots: it is what gets compared before and during."""
    dt = max(1e-6, b["t"] - a["t"])
    return {
        "finestra_s": round(dt, 3),
        "cpu_pct": round((b["tick_cpu"] - a["tick_cpu"]) / HZ / dt * 100.0, 2),
        "ctx_involontari_al_s": round((b["ctx_involontari"] - a["ctx_involontari"]) / dt, 2),
        "ctx_volontari_al_s": round((b["ctx_volontari"] - a["ctx_volontari"]) / dt, 2),
        "majflt_al_s": round((b["majflt"] - a["majflt"]) / dt, 3),
        "rss_kb": b["rss_kb"],
        "n_thread": b["n_thread"],
    }


# ── Resolving ROS node -> pid ───────────────────────────────────────────────
#
# Same convention as the collector (discovery._find_node_pid): the WHOLE process
# list is examined before deciding, and the substring match wins only if
# nobody offers an exact match or a __node:= token.
# The reason is the same: the orchestration shells carry the node name in their
# own arguments and would win a naive scan, attributing the fault to the
# wrong process.
# On top of that, shells and launchers are discarded here and, at equal rank, the
# highest resident memory wins, as tf_publisher_drop.sh does.


def _collector_map(path: Path, node_name: str) -> int | None:
    """Reads the collector's node_pid_map.json: it is the most reliable match.

    The collector writes it from rcl_node_init, that is from the tracepoint, not from a
    search in /proc: when it is there, there is nothing to discuss.
    The entry still open is taken (fino_a_quando_ns null), that is the live
    generation of the node.
    """
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    nodes = data.get("nodi") or {}
    history = nodes.get(node_name) or nodes.get("/" + node_name.lstrip("/"))
    if not history:
        return None
    for entry in reversed(history):
        if entry.get("fino_a_quando_ns") is None:
            pid = int(entry["pid"])
            return pid if _alive(pid) else None
    return None


def _process_list() -> list[int]:
    return sorted(int(p) for p in os.listdir("/proc") if p.isdigit())


def find_node_pid(node_name: str, node_map: Path | None = None,
                  processes: list[int] | None = None) -> tuple[int | None, str | None]:
    """Finds the process that hosts a ROS node. Returns (pid, match_kind)."""
    if node_map is not None and node_map.exists():
        pid = _collector_map(node_map, node_name)
        if pid is not None:
            return pid, RANK_NAME[4]

    wanted = node_name.split("/")[-1]
    token = f"__node:={wanted}"
    me = os.getpid()
    parent = os.getppid()

    best_pid: int | None = None
    best_rank = 0
    best_rss = -1
    for pid in (processes if processes is not None else _process_list()):
        if pid in (me, parent):
            continue
        line = _cmdline(pid)
        if not line:
            continue  # kernel thread
        comm = _comm(pid)
        if comm in SHELLS or any(g in line for g in SHELL_CMDLINE_PATTERNS):
            continue
        pieces = line.split()
        base0 = pieces[0].rsplit("/", 1)[-1] if pieces else ""
        if base0 == wanted or comm == wanted[:15]:
            rank = 3
        elif any(p == token for p in pieces):
            rank = 2
        elif wanted in line:
            rank = 1
        else:
            continue
        rss = _rss_kb(pid)
        if rank > best_rank or (rank == best_rank and rss > best_rss):
            best_rank, best_pid, best_rss = rank, pid, rss

    if best_pid is None:
        return None, None
    return best_pid, RANK_NAME[best_rank]


# ── Safety ──────────────────────────────────────────────────────────────────


def in_simulation() -> tuple[bool, str]:
    """Tells whether we are running in the simulation, and with which clue."""
    for var in ("IGN_PARTITION", "GZ_PARTITION", "TIAGO_GZ_WS", "GAZEBO_MASTER_URI"):
        if os.environ.get(var):
            return True, f"variabile d'ambiente {var}"
    if os.environ.get("DEGRADATORE_AMBIENTE", "").lower() in ("sim", "simulazione"):
        return True, "DEGRADATORE_AMBIENTE=sim"
    for pid in _process_list():
        comm = _comm(pid)
        if comm in ("gzserver", "gz", "ign", "ruby", "gzsim"):
            line = _cmdline(pid)
            if "sim" in line or "gazebo" in line or comm.startswith("gz"):
                return True, f"processo {comm} (pid {pid})"
    return False, "nessun indizio di simulazione"


def check_target(node_name: str, pid: int, *, conferma_robot_fisico: bool,
                 consenti_vietato: bool) -> dict:
    """Refuses before touching anything. Returns the report of the checks."""
    sim, clue = in_simulation()
    line = _cmdline(pid)
    needle = f"{node_name} {line}".lower()
    hit = [v for v in VIETATI if v in needle]

    if hit and not (consenti_vietato and sim):
        raise SafetyRefusal(
            f"il bersaglio {node_name} (pid {pid}) contiene {hit}: e' nella lista dei "
            f"vietati (controllo del movimento e sicurezza) e NON viene toccato. "
            f"La deroga esiste solo in simulazione e solo con --consenti-bersaglio-vietato."
        )
    if not sim and not conferma_robot_fisico:
        raise SafetyRefusal(
            f"{clue}: sembra il robot fisico. Serve --conferma-robot-fisico per procedere, "
            f"e prima di passarlo va guardata la lista dei vietati."
        )
    # The shell check only makes sense if a process is about to be THROTTLED.
    # With pid None (only `ciclo_di_vita`, which acts on the node's contract and
    # not on the process) there is nothing to throttle and the RSS measure would
    # give 0, that is a refusal for a reason that does not apply.
    rss = 0
    if pid is not None:
        rss = _rss_kb(pid)
        if rss < MIN_RSS_KB:
            raise SafetyRefusal(
                f"il pid {pid} occupa solo {rss // 1024} MB: e' quasi certamente un guscio "
                f"(shell di avvio o wrapper di log), non il nodo. Strozzarlo non produrrebbe nulla."
            )
    return {
        "simulazione": sim,
        "indizio_ambiente": clue,
        "conferma_robot_fisico": bool(conferma_robot_fisico),
        "vietati_colpiti": hit,
        "deroga_vietato": bool(hit and consenti_vietato and sim),
        "rss_mb": round(rss / 1024, 1),
        "riga_comando": line[:300],
    }


# ── Lifecycle of managed nodes (ros2 lifecycle) ─────────────────────────────
#
# It sits up here, before the recipe, because the RESTORE needs it: a managed
# node left inactive is not a measurement residue like a quota or a nice, it is
# a piece of the stack that no longer answers, that is a real fault left on the
# system. Hence the reactivation must live in the recipe, that is in the place
# also applied by the signal handler, by the guardian after a SIGKILL and by
# --ripristina-orfani the next day, and not only in the happy path.

ACTIVE = "active"
INACTIVE = "inactive"

# From a wanted state to the transition that brings us back. It only serves to put
# things back as they were: the degrader never brings a node where it was not.
TRANSITION_FOR_STATE = {"active": "activate", "inactive": "deactivate"}

# Topics that every node publishes just because it exists: they are not its
# work flow and measuring them would say nothing about whether the node works.
SERVICE_TOPICS = ("/rosout", "/parameter_events")


def _ros2(argv: list[str], timeout: float = 15.0) -> tuple[int, str, str]:
    """A ros2cli command, with the maximum time we are willing to wait for it.

    PYTHONUNBUFFERED because ros2cli prints with print() and on a pipe the line
    would stay in the buffer: when we are the ones closing the process, whatever it
    printed and has not flushed yet is lost, and a count at zero because of the
    buffer reads as "did not bite".
    """
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    try:
        r = subprocess.run(["ros2", *argv], capture_output=True, text=True,
                           timeout=timeout, env=env)
        return r.returncode, r.stdout or "", r.stderr or ""
    except FileNotFoundError:
        return 127, "", "ros2 non e' nel PATH"
    except subprocess.TimeoutExpired as e:
        out = e.stdout if isinstance(e.stdout, str) else ""
        return 124, out or "", f"nessuna risposta entro {timeout}s"
    except OSError as e:
        return 125, "", f"{type(e).__name__}: {e}"


def lifecycle_state(node: str, timeout: float = 15.0) -> str | None:
    """The state of a managed node, None if it could not be read.

    The shape of the answer is checked, not the exit code: `ros2 lifecycle
    get` on a node that does not exist can return 0 while printing an error, and
    taking that output as good would mean declaring a state we did not
    read.
    """
    _, out, _ = _ros2(["lifecycle", "get", node], timeout)
    m = re.search(r"([a-z_]+)\s*\[\d+\]", out)
    return m.group(1) if m else None


def managed_nodes(timeout: float = 15.0) -> list[str]:
    _, out, _ = _ros2(["lifecycle", "nodes"], timeout)
    return [r.strip() for r in out.splitlines() if r.strip().startswith("/")]


def published_topics(node: str, timeout: float = 15.0) -> list[str]:
    """The topics the node publishes on, read from `ros2 node info`.

    The output has section headers indented by two spaces and entries by
    four: that indentation is followed instead of looking for colons
    everywhere, otherwise the message type (which has colons) enters the
    list as if it were a topic.
    """
    _, out, _ = _ros2(["node", "info", node], timeout)
    inside = False
    found: list[str] = []
    for line in out.splitlines():
        if line.startswith("    "):
            if inside and ":" in line:
                found.append(line.split(":")[0].strip())
        elif line.startswith("  "):
            inside = line.strip().lower().startswith("publisher")
    return found


def _shut_down(p: subprocess.Popen, wait: float = 3.0) -> None:
    """Closes a ros2cli that runs continuously: SIGINT first, then the hard way.

    SIGINT and not SIGKILL because ros2cli catches it and exits flushing what
    it printed; with SIGKILL the last part of the output is lost, that is
    messages that already arrived are lost.
    """
    try:
        os.killpg(os.getpgid(p.pid), signal.SIGINT)
    except OSError:
        try:
            p.terminate()
        except OSError:
            return
    try:
        p.wait(timeout=wait)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(os.getpgid(p.pid), signal.SIGKILL)
    except OSError:
        try:
            p.kill()
        except OSError:
            pass
    try:
        p.wait(timeout=2)
    except subprocess.TimeoutExpired:
        pass


def _start_echo(topic: str, qos: str | None, reduced: bool) -> tuple[subprocess.Popen | None,
                                                                     list[str], dict, str]:
    """Starts `ros2 topic echo` and reads its output in two threads.

    The threads keep the pipe from filling up: if nobody drains the pipe the child
    blocks on write and stops printing, and the message count becomes the count of
    how many fit in 64 KB.
    """
    argv = ["ros2", "topic", "echo", topic]
    if not reduced:
        # As few bytes as possible: of a message we only care that it
        # arrived, and on an image or point cloud topic the full echo
        # would cost more than the fault we are injecting.
        argv += ["--no-arr", "--no-str", "--truncate-length", "8"]
    if qos:
        argv += ["--qos-reliability", qos]
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    count = {"n": 0}
    errors: list[str] = []
    try:
        p = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             text=True, env=env, start_new_session=True)
    except OSError as e:
        errors.append(f"{type(e).__name__}: {e}")
        return None, errors, count, " ".join(argv)

    def _count() -> None:
        for line in p.stdout:
            if line.strip() == "---":
                count["n"] += 1

    def _errors() -> None:
        for line in p.stderr:
            if len(errors) < 20:
                errors.append(line.rstrip())

    for f in (_count, _errors):
        threading.Thread(target=f, daemon=True).start()
    return p, errors, count, " ".join(argv)


def count_messages(topic: str, seconds: float, qos: str | None = None,
                   reduced: bool = False) -> dict:
    """How many messages pass on a topic in a window, whatever their type.

    The "---" separators that `ros2 topic echo` prints between one message and
    the next are counted: it is the only count that does not require knowing the
    message type, and here we do not know the type because the target is a node
    of the stack chosen on paper.
    """
    p, errors, count, command = _start_echo(topic, qos, reduced)
    if p is None:
        return {"messaggi": 0, "hz": 0.0, "finestra_s": 0.0, "qos": qos,
                "ridotto": reduced, "comando": command,
                "errore": " ".join(errors)[:300] or None}
    t0 = time.monotonic()
    time.sleep(max(0.5, float(seconds)))
    dt = time.monotonic() - t0
    _shut_down(p)
    text = " ".join(errors)
    if not reduced and count["n"] == 0 and (
            "unrecognized arguments" in text or "invalid choice" in text
            or "no such option" in text):
        # ros2cli older than the trimming options: it is redone without them, and the
        # count stays valid because it is the same separator.
        return count_messages(topic, seconds, qos, reduced=True)
    return {"messaggi": count["n"], "hz": round(count["n"] / max(1e-6, dt), 3),
            "finestra_s": round(dt, 2), "qos": qos, "ridotto": reduced,
            "comando": command, "errore": text[:300] or None}


def check_managed_node(node: str, timeout: float = 15.0) -> dict:
    """BLOCKING PREFLIGHT of the lifecycle: is the target really managed?

    Better to fail here than to record an hour of nothing. A node that is not a
    LifecycleNode has no `deactivate`: the command would fail, the flow would not
    stop, and the recording would enter as a declared positive without any
    fault inside. The efficacy check would catch it anyway (and exit 3), but by
    then the session is already spent.
    The question is asked twice and in two different ways: `ros2 lifecycle nodes`,
    which is the list ros2cli itself builds, and the presence of the two services
    `get_state` and `change_state`, which are what makes a node managed. It is
    enough that one of the two says yes, because the list may not see a node in a
    non-standard namespace while the service is there all the same.
    """
    report: dict = {"nodo": node}
    listed = managed_nodes(timeout)
    report["in_elenco_lifecycle"] = node in listed
    report["nodi_gestiti_visti"] = listed[:20]
    _, services_out, _ = _ros2(["service", "list"], timeout)
    services = {r.strip() for r in services_out.splitlines()}
    report["servizio_get_state"] = f"{node}/get_state" in services
    report["servizio_change_state"] = f"{node}/change_state" in services
    report["gestito"] = bool(report["in_elenco_lifecycle"]
                             or (report["servizio_get_state"]
                                 and report["servizio_change_state"]))
    report["stato"] = lifecycle_state(node, timeout) if report["gestito"] else None
    report["topic_pubblicati"] = published_topics(node, timeout)
    report["topic_candidati"] = [t for t in report["topic_pubblicati"]
                                 if t not in SERVICE_TOPICS
                                 and not t.endswith("/transition_event")]
    return report


def _reactivate_lifecycle(node: str, wanted: str = ACTIVE, attempts: int = 3,
                          timeout: float = 15.0) -> list[str]:
    """Brings the node back to the state we found it in. Idempotent.

    Idempotent by necessity: the finally, the signal handler, the guardian and
    --ripristina-orfani call it, and all four may call it. Hence the state is
    READ before acting: `ros2 lifecycle set <node> activate` on an already active
    node fails (the transition is not available in that state), and that failure,
    in a restore, reads as a failed restore, that is it makes a run that went
    well exit 5.
    """
    actions: list[str] = []
    for attempt in range(1, max(1, attempts) + 1):
        state = lifecycle_state(node, timeout)
        if state == wanted:
            actions.append(f"ciclo di vita di {node}: {wanted}"
                           + ("" if attempt == 1 else f" (al tentativo {attempt})"))
            return actions
        if state is None:
            actions.append(f"ciclo di vita di {node}: stato non leggibile "
                           f"(tentativo {attempt})")
        transition = TRANSITION_FOR_STATE.get(wanted, "activate")
        rc, out, err = _ros2(["lifecycle", "set", node, transition], timeout)
        actions.append(f"ros2 lifecycle set {node} {transition} (rc={rc}) "
                       f"{(out.strip() or err.strip())[:120]}")
        time.sleep(0.5)
    actions.append(f"ciclo di vita di {node}: stato finale "
                   f"{lifecycle_state(node, timeout)}, voluto {wanted}")
    return actions


# ── Restore recipe and guardian ─────────────────────────────────────────────
#
# The recipe is the only state that survives the death of the degrader.
# It contains everything needed to put things back as they were, and nothing else:
# the finally block applies it, the signal handler applies it, and the guardian
# applies it if the parent is killed with SIGKILL, which is the only case in which
# the process cannot defend itself.


@dataclass
class Recipe:
    # The field names are the keys of the recipe JSON on disk (read back by the
    # guardian and by --ripristina-orfani): they stay as they are.
    pid: int = 0
    percorso: str = ""
    scadenza_ns: int = 0
    manda_cont: bool = False
    cgroup_origine: str | None = None
    cgroup_creato: str | None = None
    cgroup_a_thread: bool = False
    subtree_aggiunti: list[list[str]] = field(default_factory=list)
    nice_originale: dict[str, int] = field(default_factory=dict)
    sched_originale: dict[str, list[int]] = field(default_factory=dict)
    affinita_originale: list[int] | None = None
    concorrenti: list[int] = field(default_factory=list)
    tc_dev: str | None = None
    tc_qdisc_originale: str | None = None
    # Lifecycle: which managed node we deactivated and in which state we
    # found it. It lives in the recipe and not only in the Mechanism object
    # because the reactivation must also be possible for whoever does not have the
    # object: the guardian after a SIGKILL and --ripristina-orfani the next day.
    lifecycle_nodo: str | None = None
    lifecycle_stato_originale: str | None = None
    lifecycle_riattiva: bool = False

    def save(self) -> None:
        if not self.percorso:
            return
        p = Path(self.percorso)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.__dict__, indent=2))
        os.replace(tmp, p)


def _write(path: Path | str, text: str) -> bool:
    try:
        with open(path, "w") as f:
            f.write(text)
        return True
    except OSError:
        return False


def _cmd_tc(*argv: str) -> list[str]:
    """The `tc` command line, with `sudo -n` in front if we are not root.

    WHY. `tc` needs NET_ADMIN, which the recording user does not have:
    measured in the simulation container, `tc qdisc
    add dev lo root netem delay 1ms` as a user answers "RTNETLINK answers:
    Operation not permitted", and with `sudo -n` in front it passes. The preflight
    of run_block.sh:1392 already checks `sudo -n tc qdisc show`, that is it always
    expected sudo: it was the injection that did not use it, and this is why the
    message delay fell back on micro freezes EXITING WITH CODE
    ZERO, seven runs out of seven (strozzatura-rete-mai-iniettata).

    As root no sudo is added, because in a minimal container it may not be there.
    """
    return ["tc", *argv] if os.geteuid() == 0 else ["sudo", "-n", "tc", *argv]


def restore(data: dict) -> list[str]:
    """Applies the recipe. Idempotent and safe to repeat: it is meant to be
    called several times, by the finally, by the signal handler and by the guardian."""
    actions: list[str] = []
    pid = int(data.get("pid") or 0)

    for cpid in list(data.get("concorrenti") or []):
        try:
            os.kill(int(cpid), signal.SIGKILL)
            actions.append(f"concorrente {cpid} ucciso")
        except OSError:
            pass

    if data.get("tc_dev"):
        dev = data["tc_dev"]
        rc = subprocess.run(_cmd_tc("qdisc", "del", "dev", dev, "root"),
                            capture_output=True, text=True)
        actions.append(f"tc qdisc del dev {dev} root (rc={rc.returncode})")

    created = data.get("cgroup_creato")
    origin = data.get("cgroup_origine")
    if created:
        _write(Path(created) / "cpu.max", "max")
        _write(Path(created) / "memory.high", "max")
        dest = Path(CGROUP_ROOT / (origin or "/").lstrip("/"))
        # In a "threaded" subtree processes move by THREAD and cgroup.procs
        # stays empty: the tids have to be moved back, one by one.
        for listing in ("cgroup.threads", "cgroup.procs"):
            try:
                leftovers = (Path(created) / listing).read_text().split()
            except OSError:
                leftovers = []
            for p in leftovers:
                if _write(dest / listing, p):
                    actions.append(f"{listing[7:]} {p} riportato in {origin}")
        try:
            os.rmdir(created)
            actions.append(f"cgroup {created} rimosso")
        except OSError as e:
            actions.append(f"cgroup {created} NON rimosso: {e}")

    for root, ctrl in list(data.get("subtree_aggiunti") or []):
        if _write(Path(root) / "cgroup.subtree_control", f"-{ctrl}"):
            actions.append(f"subtree_control di {root}: tolto {ctrl}")

    for tid, value in (data.get("nice_originale") or {}).items():
        try:
            os.setpriority(os.PRIO_PROCESS, int(tid), int(value))
            actions.append(f"nice del tid {tid} riportato a {value}")
        except OSError:
            pass
    for tid, (policy, prio) in (data.get("sched_originale") or {}).items():
        flag = {0: "--other", 1: "--fifo", 2: "--rr", 3: "--batch", 5: "--idle"}.get(
            int(policy), "--other")
        subprocess.run(["chrt", flag, "-p", str(prio), str(tid)],
                       capture_output=True, text=True)
        actions.append(f"politica del tid {tid} riportata a {flag} prio {prio}")

    if data.get("affinita_originale") and pid:
        try:
            os.sched_setaffinity(pid, set(data["affinita_originale"]))
            actions.append(f"affinita' del pid {pid} riportata a "
                           f"{len(data['affinita_originale'])} core")
        except OSError:
            pass

    # SIGCONT goes LAST: a stopped process cannot be moved to another
    # cgroup nor reset, and leaving it stopped would be the worst damage.
    if data.get("manda_cont") and pid:
        try:
            os.kill(pid, signal.SIGCONT)
            actions.append(f"SIGCONT al pid {pid}")
        except OSError:
            pass

    # The lifecycle is put back LAST, after any SIGCONT: reactivating means
    # talking to the node and waiting for it to answer, and a stopped process
    # does not answer, so we would wait for the timeout for nothing.
    # A managed node left inactive is not a residue like a quota or a
    # nice: it is a piece of the stack that no longer answers, that is a real fault
    # left on the system, and for this reason the reactivation lives HERE, where the
    # signal handler, the guardian and --ripristina-orfani also apply it.
    if data.get("lifecycle_riattiva") and data.get("lifecycle_nodo"):
        actions += _reactivate_lifecycle(
            data["lifecycle_nodo"], data.get("lifecycle_stato_originale") or ACTIVE)
    return actions


def _guardian(path: Path, parent_pid: int) -> int:
    """Detached process that applies the recipe if the parent disappears.

    It is the only net that withstands a SIGKILL on the degrader, because that signal
    cannot be caught. The parent, when it finishes well, deletes the recipe: the guardian
    sees the file gone and exits without doing anything.
    """
    last: dict = {}
    while True:
        try:
            last = json.loads(path.read_text())
        except (OSError, ValueError):
            if not path.exists():
                return 0
        if not _alive(parent_pid):
            actions = restore(last)
            sys.stderr.write(f"[guardian] parent {parent_pid} gone, restoring: {actions}\n")
            try:
                path.unlink()
            except OSError:
                pass
            return 0
        deadline = int(last.get("scadenza_ns") or 0)
        if deadline and time.time_ns() > deadline:
            actions = restore(last)
            sys.stderr.write(f"[guardian] deadline passed, restoring automatically: {actions}\n")
            try:
                path.unlink()
            except OSError:
                pass
            return 0
        time.sleep(0.5)


def restore_orphans(state_dir: Path = STATE_DIR) -> list[dict]:
    """Applies all the recipes left on disk. To be used after an incident."""
    outcomes = []
    if not state_dir.exists():
        return outcomes
    for p in sorted(state_dir.glob("*.json")):
        try:
            data = json.loads(p.read_text())
        except (OSError, ValueError) as e:
            outcomes.append({"ricetta": str(p), "errore": str(e)})
            continue
        actions = restore(data)
        try:
            p.unlink()
        except OSError:
            pass
        outcomes.append({"ricetta": str(p), "azioni": actions})
    return outcomes


# ── Ramp ────────────────────────────────────────────────────────────────────


def ramp_intensity(elapsed_s: float, per_minute: float, initial: float = 0.0,
                   maximum: float = 100.0, fixed: float | None = None) -> float:
    """Intensity of the degradation in percentage points at the given time.

    The shape is the same as the cpu_creep dummy node: +N points per minute, that is +0.5 points
    per 10 s window with N=3, which is below the L1 band by construction.
    """
    if fixed is not None:
        return max(0.0, min(maximum, float(fixed)))
    return max(0.0, min(maximum, initial + per_minute * elapsed_s / 60.0))


# ── Mechanisms ──────────────────────────────────────────────────────────────


class Mechanism:
    """Common interface. The driver calls prepare, then update at every step, then stop."""

    name = "?"
    effective = "?"
    fallback = False
    fallback_reason: str | None = None

    def __init__(self, pid: int, recipe: Recipe, options: argparse.Namespace):
        self.pid = pid
        self.recipe = recipe
        self.o = options
        self.params: dict = {}
        self.journal: list = []
        self._frozen: dict | None = None

    def prepare(self, reference: dict) -> None: ...
    def update(self, intensity: float, elapsed_s: float) -> None: ...
    def stop(self) -> None: ...

    def _live_dummy_node(self) -> dict:
        """Internal measures of the mechanism, read from the system at this instant."""
        return {}

    def freeze_dummy_node(self) -> dict:
        """Snapshots the measures BEFORE taking the mechanism apart.

        It is needed because almost all of them live in the object we are about to take
        apart: the throttling counter lives in the cgroup that will be removed, the delayed
        packets live in the qdisc that will be deleted, the applied priority lives in the
        threads we are about to put back in place.
        Reading them after the restore always gave zero, that is it rejected as "does not
        bite" even an injection that went perfectly: it is exactly the error the efficacy
        check exists to prevent, in reverse.
        """
        self._frozen = self._live_dummy_node()
        return self._frozen

    def probe(self) -> dict:
        return self._frozen if self._frozen is not None else self._live_dummy_node()

    def bites(self, before: dict, during: dict) -> tuple[bool, str]: return False, "non valutato"



# --- (1) CPU starvation, preferred mode: quota on the control group ---------
#
# The mechanism class names (FameCgroup, FameConcorrenti, Congelamenti, ...) are
# kept: degrade() writes the class `__name__` into degrado.ripieghi_tentati of
# anomaly_log.json.


class FameCgroup(Mechanism):
    """cpu.max quota on a cgroup v2 created on purpose, with the target inside.

    It is the preferred mode because it is surgical: it hits that process and no other,
    the quota moves along the ramp without touching the rest of the machine, and cpu.stat
    says by itself how many times the target was throttled, that is it provides the proof
    of efficacy without having to infer it.
    """

    name = "fame_cpu"
    effective = "fame_cpu_cgroup"

    def prepare(self, reference: dict) -> None:
        if not (CGROUP_ROOT / "cgroup.controllers").exists():
            raise Fallback("cgroup v2 non montato in /sys/fs/cgroup")
        try:
            rel = ""
            for r in Path(f"/proc/{self.pid}/cgroup").read_text().splitlines():
                if r.startswith("0::"):
                    rel = r.split("::", 1)[1]
            if not rel:
                raise Fallback("il bersaglio non e' in un cgroup v2 (niente riga 0::)")
        except OSError as e:
            raise Fallback(f"cgroup del bersaglio illeggibile: {e}") from e

        origin = CGROUP_ROOT / rel.lstrip("/")
        parent = origin if rel == "/" else origin.parent
        new = parent / f"degradatore_{self.pid}"
        try:
            new.mkdir(exist_ok=True)
        except OSError as e:
            raise Fallback(f"non posso creare {new}: {e}") from e

        if not (new / "cpu.max").exists():
            # The cpu controller is not delegated to the children of this parent.
            # We try to switch it on, and if the kernel says no we fall back.
            if not _write(parent / "cgroup.subtree_control", "+cpu"):
                try:
                    new.rmdir()
                except OSError:
                    pass
                raise Fallback(f"cpu non delegabile in {parent} "
                               f"(subtree_control non scrivibile)")
            self.recipe.subtree_aggiunti.append([str(parent), "cpu"])
            if not (new / "cpu.max").exists():
                _write(parent / "cgroup.subtree_control", "-cpu")
                self.recipe.subtree_aggiunti.pop()
                try:
                    new.rmdir()
                except OSError:
                    pass
                raise Fallback(f"cpu.max assente in {new} anche dopo +cpu")

        self.recipe.cgroup_origine = rel
        self.recipe.cgroup_creato = str(new)
        self.recipe.save()

        # "threaded" subtree: it is the case of the simulation container, where the
        # namespace root is of type "domain threaded" and the children are born "domain
        # invalid". There cgroup.procs answers EOPNOTSUPP and the migration is done by
        # THREAD, which for CPU starvation is perfectly fine: cpu is a threaded
        # controller, and moving all the target's tids makes the quota apply to the whole
        # node. Without this branch the preferred mode always fell back on the competitors.
        kind = ""
        try:
            kind = (new / "cgroup.type").read_text().strip()
        except OSError:
            pass
        threaded = kind == "domain invalid"
        if threaded and not _write(new / "cgroup.type", "threaded"):
            raise Fallback(f"{new} e' 'domain invalid' e non accetta 'threaded'")
        self.recipe.cgroup_a_thread = threaded
        self.recipe.save()

        if threaded:
            tid = _tids_of(self.pid)
            moved = sum(_write(new / "cgroup.threads", str(t)) for t in tid)
            if moved == 0:
                raise Fallback(f"nessuno dei {len(tid)} thread del pid {self.pid} "
                               f"si sposta in {new}")
            if moved < len(tid):
                print(f"[degrader] warning: moved {moved} threads out of "
                      f"{len(tid)}: the quota applies only to those", file=sys.stderr)
            self.threads_moved = moved
        else:
            if not _write(new / "cgroup.procs", str(self.pid)):
                raise Fallback(f"non posso spostare il pid {self.pid} in {new}: "
                               f"cgroup.procs rifiuta la scrittura")
            self.threads_moved = len(_tids_of(self.pid))

        self.cg = new
        self.period_us = int(self.o.periodo_cgroup_us)
        base = self.o.fame_base_cpu_frac
        if base is None:
            base = max(float(self.o.quota_minima_frac), reference.get("cpu_pct", 0.0) / 100.0)
        self.base_frac = float(base)
        # The quota does not go below quota_minima_frac, which is an ABSOLUTE fraction of a
        # core: on a light target the floor is reached early and from there on the ramp
        # is flat even if the intensity keeps rising.
        # Measured in the container: base 5.79% of a core and floor at 2% give
        # saturation at 65% intensity, that is the last third of the ramp no longer
        # tightens. Whoever reads the log must know it, otherwise they attribute to the ramp a
        # shape it did not have.
        self.saturated_since_s: float | None = None
        sat = (100.0 * (1.0 - self.o.quota_minima_frac / self.base_frac)
               if self.base_frac > self.o.quota_minima_frac else 0.0)
        self.params = {
            "cgroup": str(new),
            "cgroup_origine": rel,
            "migrazione": "per thread" if threaded else "per processo",
            "thread_spostati": self.threads_moved,
            "periodo_us": self.period_us,
            "base_cpu_frazione_di_un_core": round(self.base_frac, 4),
            "quota_minima_frazione": self.o.quota_minima_frac,
            "intensita_di_saturazione_pct": round(sat, 1),
            "quota_al_minimo_da_s": None,
        }
        self.initial_throttled = self._nr_throttled()

    def _nr_throttled(self) -> int:
        try:
            for r in (self.cg / "cpu.stat").read_text().splitlines():
                if r.startswith("nr_throttled"):
                    return int(r.split()[1])
        except (OSError, AttributeError):
            pass
        return 0

    def update(self, intensity: float, elapsed_s: float) -> None:
        wanted = self.base_frac * (1.0 - intensity / 100.0)
        frac = max(self.o.quota_minima_frac, wanted)
        quota = max(1000, int(frac * self.period_us))
        _write(self.cg / "cpu.max", f"{quota} {self.period_us}")
        if wanted < self.o.quota_minima_frac and self.saturated_since_s is None:
            self.saturated_since_s = round(elapsed_s, 1)
            self.params["quota_al_minimo_da_s"] = self.saturated_since_s
        self.journal.append([round(elapsed_s, 1), round(intensity, 2), quota])

    def stop(self) -> None:
        _write(self.cg / "cpu.max", "max")

    def _live_dummy_node(self) -> dict:
        seconds = self.journal[-1][0] if self.journal else 0.0
        delta = self._nr_throttled() - self.initial_throttled
        return {"nr_throttled": self._nr_throttled(),
                "nr_throttled_delta": delta,
                "secondi_di_quota": round(seconds, 1),
                "strozzature_al_s": round(delta / max(1.0, seconds), 3)}

    def bites(self, before: dict, during: dict) -> tuple[bool, str]:
        # From the adversarial acceptance test: ONE throttling in cpu.stat is
        # not enough to declare "bites". Measured in the container on
        # /talker_vero, which uses 0.0% of a core: 3 throttlings in 40 s (0.075/s)
        # and CPU from 0.0% to 0.0% would give rc=0, that is an injection with no
        # effect at all would enter the dataset as a
        # positive to detect. It is the worst direction in which to be wrong, because
        # it inflates the false negatives of ALL detectors on a window in which
        # nothing happened, and in the paired comparison that inflation
        # falls entirely on the new arm, that is right on the number this
        # experiment exists to measure.
        # The two injections that really bit on the same bench did
        # 9.9/s and 10.0/s: a floor at 1.0/s separates them from 0.075/s by a factor
        # of ten on both sides.
        s = self.probe()
        delta = s["nr_throttled_delta"]
        rate = s["strozzature_al_s"]
        seconds = s["secondi_di_quota"]
        drop = before["cpu_pct"] - during["cpu_pct"]
        if before["cpu_pct"] > 1.0 and drop / before["cpu_pct"] >= 0.20:
            return True, (f"la CPU del bersaglio e' scesa da {before['cpu_pct']}% a "
                          f"{during['cpu_pct']}% ({delta} strozzature in cpu.stat)")
        if delta > 0 and rate >= self.o.strozzature_al_s_minime:
            return True, (f"cpu.stat: il bersaglio e' stato strozzato {delta} volte in "
                          f"{seconds:.0f}s, cioe' {rate}/s, sopra il fondo di "
                          f"{self.o.strozzature_al_s_minime}/s")
        if self.params.get("intensita_di_saturazione_pct") == 0.0:
            return False, (f"il bersaglio consuma "
                           f"{self.base_frac * 100:.2f}% di un core, cioe' non piu' del "
                           f"fondo assoluto della quota ({self.o.quota_minima_frac * 100:.0f}% "
                           f"di un core): la rampa non puo' stringere niente e "
                           f"l'intensita' di saturazione e' 0. Su un bersaglio cosi' "
                           f"leggero la fame di processore non e' applicabile")
        return False, (f"solo {delta} strozzature in {seconds:.0f}s ({rate}/s, sotto il "
                       f"fondo di {self.o.strozzature_al_s_minime}/s) e CPU da "
                       f"{before['cpu_pct']}% a {during['cpu_pct']}%: la quota non ha "
                       f"morso in modo misurabile")


# --- (1 bis) CPU starvation, fallback: competitors on the same cores ---------


class FameConcorrenti(Mechanism):
    """Processes competing on the same set of cores as the target.

    It is the fallback when the quota cannot be written.
    It has a limit that must be declared: on a machine with many cores the target simply
    moves elsewhere, so to make the competition bite the target's affinity is first
    RESTRICTED to a few cores (reversible, saved in the recipe) and the competitors are
    placed exactly there.
    With --niente-restrizione-affinita the restriction is not done, and on an idle machine
    the efficacy check will almost certainly say it did not bite.
    """

    name = "fame_cpu"
    effective = "fame_cpu_concorrenti"
    fallback = True

    def prepare(self, reference: dict) -> None:
        try:
            original = sorted(os.sched_getaffinity(self.pid))
        except OSError as e:
            raise RuntimeError(f"affinita' del pid {self.pid} illeggibile: {e}") from e
        core = original
        restricted = False
        if not self.o.niente_restrizione_affinita and len(original) > self.o.core_concorrenza:
            core = original[: self.o.core_concorrenza]
            self.recipe.affinita_originale = original
            self.recipe.save()
            os.sched_setaffinity(self.pid, set(core))
            restricted = True
        self.core = core
        self.duty_file = STATE_DIR / f"duty_{self.pid}.txt"
        self.duty_file.parent.mkdir(parents=True, exist_ok=True)
        self.duty_file.write_text("0.0")
        self.end_ns = time.time_ns() + int((self.o.durata_s + 30) * 1e9)
        self.competitors: list[subprocess.Popen] = []
        for c in core:
            p = subprocess.Popen(
                [sys.executable, os.path.abspath(__file__), "--concorrente",
                 "--core", str(c), "--file-duty", str(self.duty_file),
                 "--fine-ns", str(self.end_ns), "--pid-padre", str(os.getpid())],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            self.competitors.append(p)
            self.recipe.concorrenti.append(p.pid)
        self.recipe.save()
        self.params = {
            "core_del_bersaglio": original if len(original) <= 16 else
                                  f"{len(original)} core",
            "core_in_concorrenza": core,
            "affinita_ristretta": restricted,
            "n_concorrenti": len(self.competitors),
            "limite_dichiarato": (
                "la concorrenza morde solo sui core dove il bersaglio puo' girare: senza "
                "restrizione dell'affinita' su una macchina con molti core liberi il "
                "bersaglio si sposta e il degrado non avviene"),
        }

    def update(self, intensity: float, elapsed_s: float) -> None:
        duty = max(0.0, min(1.0, intensity / 100.0))
        try:
            self.duty_file.write_text(f"{duty:.4f}")
        except OSError:
            pass
        self.journal.append([round(elapsed_s, 1), round(intensity, 2), round(duty, 4)])

    def stop(self) -> None:
        for p in self.competitors:
            try:
                p.terminate()
            except OSError:
                pass
        for p in self.competitors:
            try:
                p.wait(timeout=3)
            except (subprocess.TimeoutExpired, OSError):
                try:
                    p.kill()
                except OSError:
                    pass
        if self.recipe.affinita_originale:
            try:
                os.sched_setaffinity(self.pid, set(self.recipe.affinita_originale))
            except OSError:
                pass
        try:
            self.duty_file.unlink()
        except OSError:
            pass

    def bites(self, before: dict, during: dict) -> tuple[bool, str]:
        drop = before["cpu_pct"] - during["cpu_pct"]
        if before["cpu_pct"] > 1.0 and drop / before["cpu_pct"] >= 0.20:
            return True, (f"la CPU del bersaglio e' scesa da {before['cpu_pct']}% a "
                          f"{during['cpu_pct']}%")
        pi = before["ctx_involontari_al_s"]
        if during["ctx_involontari_al_s"] >= max(5.0, pi * 1.5):
            return True, (f"i cambi di contesto involontari sono passati da {pi}/s a "
                          f"{during['ctx_involontari_al_s']}/s: il bersaglio viene "
                          f"tolto dal processore")
        return False, (f"CPU da {before['cpu_pct']}% a {during['cpu_pct']}% e involontari da "
                       f"{pi}/s a {during['ctx_involontari_al_s']}/s: la concorrenza non "
                       f"ha morso")


# --- (2) short freezes ------------------------------------------------------


class Congelamenti(Mechanism):
    """Bursts of SIGSTOP and SIGCONT: the node stays alive but disappears intermittently.

    The loop runs in a thread because the timings are hundreds of milliseconds,
    finer than the driver's step.
    The ramp lengthens the stop within the period: with intensity 100 the stop lasts
    the full stop_ms, with intensity 30 it lasts 30 per cent of it.
    """

    name = "congelamenti"
    effective = "congelamenti_sigstop"

    def prepare(self, reference: dict) -> None:
        self.stop_s = self.o.stop_ms / 1000.0
        self.period_s = max(self.o.periodo_ms / 1000.0, self.stop_s + 0.02)
        self.intensity = 0.0
        self.bursts = 0
        self.bursts_seen_stopped = 0
        self.stopped_time_s = 0.0
        self.max_stop_wait_s = 0.0
        self._stop_evt = threading.Event()
        self.recipe.manda_cont = True
        self.recipe.save()
        self.params = {"stop_ms": self.o.stop_ms, "periodo_ms": self.o.periodo_ms}
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()

    # How long to wait for the group-stop to reach all threads before
    # declaring that the target did not stop. See _really_stopped.
    STATE_T_WAIT_S = 0.20

    def _really_stopped(self) -> bool:
        """Is the target REALLY in state T? We wait, we do not guess.

        FIX FROM THE ADVERSARIAL ACCEPTANCE TEST, and it is a fix
        that saves a whole type of the campaign.

        /proc/<pid>/stat is not read once right after os.kill. On a
        single-threaded process, which is the synthetic bench of the
        mechanism, the group-stop finishes before the
        open() returns: 30 bursts out of 30 in state T, rc=0. On a REAL ROS
        NODE it does not. os.kill returns as soon as the signal is queued, while the
        group-stop has to reach all the threads of the group, and /proc/<pid>/stat
        is the state of the group leader: as long as a thread runs on another core the
        read still sees R or S.
        Measured today in the container on an rclpy node with 25 threads and a
        real downstream consumer: idle machine, 15 bursts out of 20; with six
        disturbers on the same two cores as the target, 10/20, 13/20, 13/20
        in three trials out of three. The efficacy criterion asks for 80%, so
        the injection exited with rc=3 "does not bite" and build_dataset (frozen,
        line 486) downgrades it: the recording does not even enter as a
        control. That is, congelamento_nodo_vero would have produced ZERO
        positives on a busy machine, which is the real condition of the
        campaign (seven dummy nodes on, the collector, the simulation), and the
        real target /move_group has 41 threads instead of 25.
        Meanwhile the stop was really there, and it is measured from the outside: CPU of the
        target from 19.9% to 5.6% and downstream consumer from 21 to 9.4 messages
        per second.

        So the criterion is not loosened, we stop measuring it too
        early: the state is watched until it is T, up to
        STATE_T_WAIT_S. If after 200 ms the group leader is not in T, then it is
        true that the SIGSTOP did not arrive where we believed, and it is right to
        reject. The worst wait observed ends up in the log
        (attesa_stato_T_max_s): if one day it came close to the limit, the
        limit would have to be raised and it would show in the log instead of in an
        unexplained rc=3.
        """
        deadline = time.monotonic() + self.STATE_T_WAIT_S
        t0 = time.monotonic()
        while True:
            fields = _stat_fields(self.pid)
            if fields is None:
                return False
            if fields[2] in ("T", "t"):
                self.max_stop_wait_s = max(self.max_stop_wait_s,
                                           time.monotonic() - t0)
                return True
            if time.monotonic() >= deadline:
                self.max_stop_wait_s = max(self.max_stop_wait_s,
                                           time.monotonic() - t0)
                return False
            time.sleep(0.002)

    def _loop(self) -> None:
        while not self._stop_evt.is_set():
            duration = self.stop_s * max(0.0, min(1.0, self.intensity / 100.0))
            if duration <= 0.001:
                self._stop_evt.wait(self.period_s)
                continue
            try:
                os.kill(self.pid, signal.SIGSTOP)
            except OSError:
                return
            self.bursts += 1
            if self._really_stopped():
                self.bursts_seen_stopped += 1
            self._stop_evt.wait(duration)
            try:
                os.kill(self.pid, signal.SIGCONT)
            except OSError:
                return
            self.stopped_time_s += duration
            self._stop_evt.wait(max(0.0, self.period_s - duration))

    def update(self, intensity: float, elapsed_s: float) -> None:
        self.intensity = intensity
        self.journal.append([round(elapsed_s, 1), round(intensity, 2)])

    def stop(self) -> None:
        self._stop_evt.set()
        self._th.join(timeout=5)
        try:
            os.kill(self.pid, signal.SIGCONT)
        except OSError:
            pass

    def _live_dummy_node(self) -> dict:
        return {"raffiche": self.bursts, "raffiche_con_stato_T": self.bursts_seen_stopped,
                "tempo_fermo_s": round(self.stopped_time_s, 2),
                "attesa_stato_T_max_s": round(self.max_stop_wait_s, 4),
                "attesa_stato_T_limite_s": self.STATE_T_WAIT_S}

    def bites(self, before: dict, during: dict) -> tuple[bool, str]:
        s = self.probe()
        if s["raffiche"] == 0:
            return False, "nessuna raffica eseguita"
        share = s["raffiche_con_stato_T"] / s["raffiche"]
        if share >= 0.8 and s["tempo_fermo_s"] >= 1.0:
            return True, (f"{s['raffiche_con_stato_T']} raffiche su {s['raffiche']} hanno "
                          f"trovato il bersaglio in stato T, per {s['tempo_fermo_s']}s "
                          f"complessivi di fermo "
                          f"(attesa peggiore del group-stop {s['attesa_stato_T_max_s']}s)")
        # SECOND PROOF, from the same place CPU starvation takes it from: the work
        # the target really did.
        # State T is the dummy node of the MECHANISM and can be wrong for a reason
        # of its own (see _really_stopped); the CPU drop is the proof that
        # the EFFECT was there, and it is the same measure, taken the same way,
        # that FameCgroup.bites uses as its first criterion. It is needed because the
        # wrong answer here is not neutral: rc=3 makes build_dataset discard the
        # recording, that is an hour of machine time thrown away on
        # a window in which the fault was there.
        drop = (before or {}).get("cpu_pct", 0.0) - (during or {}).get("cpu_pct", 0.0)
        if (before or {}).get("cpu_pct", 0.0) > 1.0 and drop / before["cpu_pct"] >= 0.20 \
                and s["tempo_fermo_s"] >= 1.0:
            return True, (f"solo {s['raffiche_con_stato_T']} raffiche su {s['raffiche']} "
                          f"hanno visto lo stato T, ma la CPU del bersaglio e' scesa da "
                          f"{before['cpu_pct']}% a {during['cpu_pct']}% con "
                          f"{s['tempo_fermo_s']}s di fermo: l'effetto c'e', la sonda dello "
                          f"stato T e' arrivata tardi")
        if s["tempo_fermo_s"] < 1.0:
            # The bursts arrive where they should, but the total stop is
            # too short to move a 10 s window: it is an injection
            # that does not bite because of the RECIPE, not of the mechanism, and the
            # log must say which of the two.
            return False, (f"{s['raffiche_con_stato_T']} raffiche su {s['raffiche']} hanno "
                           f"visto lo stato T, ma il fermo totale e' di soli "
                           f"{s['tempo_fermo_s']}s (serve almeno 1s) e la CPU e' passata da "
                           f"{(before or {}).get('cpu_pct')}% a "
                           f"{(during or {}).get('cpu_pct')}%: stop_ms e periodo_ms "
                           f"danno un ciclo troppo leggero")
        return False, (f"solo {s['raffiche_con_stato_T']} raffiche su {s['raffiche']} hanno "
                       f"visto lo stato T (attesa peggiore {s['attesa_stato_T_max_s']}s su "
                       f"{s['attesa_stato_T_limite_s']}s) e la CPU e' passata da "
                       f"{(before or {}).get('cpu_pct')}% a {(during or {}).get('cpu_pct')}%: "
                       f"i SIGSTOP non stanno arrivando dove crediamo")



# --- (3) memory pressure ----------------------------------------------------


class PressioneMemoria(Mechanism):
    """memory.high on the target's cgroup: the kernel keeps reclaiming its pages.

    It is the preferred mode because it hits only that process.
    The fallback, when the memory controller is not delegated, is an external allocator
    that puts the WHOLE machine under pressure: it is much less surgical and must be
    authorised by hand with --consenti-pressione-globale, because it dirties the metrics
    of every node and therefore the twin arm too.
    """

    name = "pressione_memoria"
    effective = "pressione_memoria_cgroup"

    def prepare(self, reference: dict) -> None:
        try:
            rel = ""
            for r in Path(f"/proc/{self.pid}/cgroup").read_text().splitlines():
                if r.startswith("0::"):
                    rel = r.split("::", 1)[1]
        except OSError as e:
            raise Fallback(f"cgroup del bersaglio illeggibile: {e}") from e
        if not rel:
            raise Fallback("il bersaglio non e' in un cgroup v2")

        origin = CGROUP_ROOT / rel.lstrip("/")
        parent = origin if rel == "/" else origin.parent
        new = parent / f"degradatore_mem_{self.pid}"
        try:
            new.mkdir(exist_ok=True)
        except OSError as e:
            raise Fallback(f"non posso creare {new}: {e}") from e
        if not (new / "memory.high").exists():
            if not _write(parent / "cgroup.subtree_control", "+memory"):
                try:
                    new.rmdir()
                except OSError:
                    pass
                raise Fallback(f"controllore memory non delegabile in {parent}: "
                               f"il kernel rifiuta +memory")
            self.recipe.subtree_aggiunti.append([str(parent), "memory"])
        self.recipe.cgroup_origine = rel
        self.recipe.cgroup_creato = str(new)
        self.recipe.save()
        if not _write(new / "cgroup.procs", str(self.pid)):
            raise Fallback(f"non posso spostare il pid {self.pid} in {new}")
        self.cg = new
        self.initial_rss_kb = _rss_kb(self.pid)
        self.initial_events = self._events()
        self.params = {"cgroup": str(new),
                       "rss_iniziale_mb": round(self.initial_rss_kb / 1024, 1),
                       "frazione_finale": self.o.frazione_memoria}

    def _events(self) -> int:
        try:
            for r in (self.cg / "memory.events").read_text().splitlines():
                if r.startswith("high "):
                    return int(r.split()[1])
        except (OSError, AttributeError):
            pass
        return 0

    def update(self, intensity: float, elapsed_s: float) -> None:
        # At intensity 0 the ceiling is the current RSS, at intensity 100 it is frazione_memoria
        # of the initial RSS: the squeeze grows with the ramp as in CPU starvation.
        f = 1.0 - (1.0 - self.o.frazione_memoria) * (intensity / 100.0)
        ceiling = max(16 * 1024 * 1024, int(self.initial_rss_kb * 1024 * f))
        _write(self.cg / "memory.high", str(ceiling))
        self.journal.append([round(elapsed_s, 1), round(intensity, 2), ceiling])

    def stop(self) -> None:
        _write(self.cg / "memory.high", "max")

    def _live_dummy_node(self) -> dict:
        return {"memory_events_high_delta": self._events() - self.initial_events}

    def bites(self, before: dict, during: dict) -> tuple[bool, str]:
        d = self.probe()["memory_events_high_delta"]
        if d > 0:
            return True, f"memory.events: {d} superamenti del tetto high"
        if during["majflt_al_s"] > max(0.5, before["majflt_al_s"] * 2):
            return True, (f"i page fault maggiori sono passati da {before['majflt_al_s']}/s "
                          f"a {during['majflt_al_s']}/s")
        return False, "nessun superamento di memory.high e nessun aumento dei page fault"


class PressioneMemoriaGlobale(Mechanism):
    """Declared fallback: memory pressure on the WHOLE machine.

    It is not node level and must not be used in a twin-arm campaign without knowing it:
    it dirties every node, and therefore the dummy node arm too.
    It exists because it is better than nothing when the memory controller is not
    delegated, but the limit is written in the log and a switch is needed to turn it on.
    """

    name = "pressione_memoria"
    effective = "pressione_memoria_globale"
    fallback = True

    def prepare(self, reference: dict) -> None:
        if not self.o.consenti_pressione_globale:
            raise RuntimeError(
                "memory.high non e' disponibile e il ripiego globale non e' autorizzato: "
                "passa --consenti-pressione-globale sapendo che mette in pressione TUTTA "
                "la macchina e quindi sporca anche il braccio gemello, oppure rinuncia a "
                "questo meccanismo su questo host")
        self.duty_file = STATE_DIR / f"mem_{self.pid}.txt"
        self.duty_file.parent.mkdir(parents=True, exist_ok=True)
        self.duty_file.write_text("0")
        self.proc = subprocess.Popen(
            [sys.executable, os.path.abspath(__file__), "--allocatore",
             "--file-duty", str(self.duty_file),
             "--fine-ns", str(time.time_ns() + int((self.o.durata_s + 30) * 1e9)),
             "--pid-padre", str(os.getpid())],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        self.recipe.concorrenti.append(self.proc.pid)
        self.recipe.save()
        self.initial_rss_kb = _rss_kb(self.pid)
        self.params = {
            "mb_massimi": self.o.memoria_globale_mb,
            "limite_dichiarato": ("pressione di sistema, non del solo nodo: ogni nodo della "
                                  "macchina ne risente e la localizzazione del guasto NON e' "
                                  "piu' garantita dal meccanismo"),
        }

    def update(self, intensity: float, elapsed_s: float) -> None:
        mb = int(self.o.memoria_globale_mb * intensity / 100.0)
        try:
            self.duty_file.write_text(str(mb))
        except OSError:
            pass
        self.journal.append([round(elapsed_s, 1), round(intensity, 2), mb])

    def stop(self) -> None:
        try:
            self.proc.terminate()
            self.proc.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            try:
                self.proc.kill()
            except OSError:
                pass
        try:
            self.duty_file.unlink()
        except OSError:
            pass

    def bites(self, before: dict, during: dict) -> tuple[bool, str]:
        if during["majflt_al_s"] > max(0.5, before["majflt_al_s"] * 2):
            return True, (f"page fault maggiori da {before['majflt_al_s']}/s a "
                          f"{during['majflt_al_s']}/s")
        drop = self.initial_rss_kb - during["rss_kb"]
        if self.initial_rss_kb > 0 and drop / self.initial_rss_kb >= 0.05:
            return True, (f"la memoria residente del bersaglio e' scesa di "
                          f"{drop // 1024} MB: il kernel gli sta recuperando pagine")
        return False, "nessun page fault maggiore e nessun calo della memoria residente"


# --- (4) priority demotion --------------------------------------------------


class Declassamento(Mechanism):
    """nice 19 and SCHED_IDLE on ALL the target's threads.

    On all threads and not only on the leader: in Linux niceness is per thread, and
    in a ROS node the work lives in the executor spins, which are almost never the main
    thread. Demoting only the pid would be an injection that does not bite.
    The demotion bites only if there is contention: with --con-concorrenza some
    competition on the target's cores is switched on too, otherwise on an idle machine
    the efficacy check will say nothing happened, and rightly so.
    """

    name = "declassamento_priorita"
    effective = "declassamento_nice_e_sched_idle"

    def prepare(self, reference: dict) -> None:
        self.child: FameConcorrenti | None = None
        for tid in _tids_of(self.pid):
            try:
                self.recipe.nice_originale[str(tid)] = os.getpriority(os.PRIO_PROCESS, tid)
            except OSError:
                continue
            r = subprocess.run(["chrt", "-p", str(tid)], capture_output=True, text=True)
            m = re.search(r"scheduling policy: SCHED_(\w+)", r.stdout)
            p = re.search(r"priority: (-?\d+)", r.stdout)
            code = {"OTHER": 0, "FIFO": 1, "RR": 2, "BATCH": 3, "IDLE": 5}.get(
                m.group(1) if m else "OTHER", 0)
            self.recipe.sched_originale[str(tid)] = [code, int(p.group(1)) if p else 0]
        self.recipe.save()
        applied = 0
        for tid in list(self.recipe.nice_originale):
            try:
                os.setpriority(os.PRIO_PROCESS, int(tid), self.o.nice_bersaglio)
                applied += 1
            except OSError:
                pass
            if self.o.sched_idle:
                subprocess.run(["chrt", "--idle", "-p", "0", tid],
                               capture_output=True, text=True)
        self.params = {"thread_declassati": applied,
                       "nice": self.o.nice_bersaglio,
                       "sched_idle": bool(self.o.sched_idle)}
        if self.o.con_concorrenza:
            self.child = FameConcorrenti(self.pid, self.recipe, self.o)
            self.child.prepare(reference)
            self.params["concorrenza"] = self.child.params
        self.nice_checked = self._nice_seen()

    def _nice_seen(self) -> list[int]:
        found = []
        for tid in _tids_of(self.pid):
            try:
                found.append(os.getpriority(os.PRIO_PROCESS, tid))
            except OSError:
                pass
        return found

    def update(self, intensity: float, elapsed_s: float) -> None:
        if self.child:
            self.child.update(intensity, elapsed_s)
        self.journal.append([round(elapsed_s, 1), round(intensity, 2)])

    def stop(self) -> None:
        if self.child:
            self.child.stop()

    def _live_dummy_node(self) -> dict:
        seen = self._nice_seen()
        return {"nice_applicato": seen[:8],
                "tutti_declassati": bool(seen) and all(v >= self.o.nice_bersaglio
                                                       for v in seen)}

    def bites(self, before: dict, during: dict) -> tuple[bool, str]:
        s = self.probe()
        if not s["tutti_declassati"]:
            return False, "il declassamento non risulta applicato a tutti i thread"
        drop = before["cpu_pct"] - during["cpu_pct"]
        if before["cpu_pct"] > 1.0 and drop / before["cpu_pct"] >= 0.20:
            return True, (f"CPU del bersaglio da {before['cpu_pct']}% a "
                          f"{during['cpu_pct']}% con priorita' declassata")
        pi = before["ctx_involontari_al_s"]
        if during["ctx_involontari_al_s"] >= max(5.0, pi * 1.5):
            return True, (f"cambi di contesto involontari da {pi}/s a "
                          f"{during['ctx_involontari_al_s']}/s")
        return False, ("priorita' declassata ma nessun effetto misurabile: senza contesa "
                       "il declassamento non morde, prova --con-concorrenza")


# --- (5) message delay ------------------------------------------------------


def process_udp_ports(pid: int) -> list[int]:
    """UDP ports opened by the process, read from its descriptors.

    It is needed to delay ONLY that node's traffic instead of the whole loopback:
    it is the difference between a node level injection and a system-wide hammering.
    """
    inodes = set()
    try:
        for fd in os.listdir(f"/proc/{pid}/fd"):
            try:
                b = os.readlink(f"/proc/{pid}/fd/{fd}")
            except OSError:
                continue
            if b.startswith("socket:["):
                inodes.add(b[8:-1])
    except OSError:
        return []
    ports = set()
    for tab in ("/proc/net/udp", "/proc/net/udp6"):
        try:
            rows = Path(tab).read_text().splitlines()[1:]
        except OSError:
            continue
        for r in rows:
            c = r.split()
            if len(c) > 9 and c[9] in inodes:
                ports.add(int(c[1].split(":")[1], 16))
    return sorted(ports)


class RitardoMessaggi(Mechanism):
    """netem on the target's UDP ports, to fabricate a correlation break.

    HOW.
    On the loopback a prio qdisc with one extra band is installed, netem with the delay
    is put on that band, and ONLY the traffic whose source or destination port is one of
    the target's UDP ports is diverted onto it.
    This way the delay hits that node's messages and not the whole DDS of the machine.

    THE LIMITS, which must be declared and not hidden.
    1. It works only if DDS really goes through the loopback. With a shared memory
       transport (iceoryx, or CycloneDDS with SHM on) the messages do not touch the network
       stack and this mechanism does NOT bite: the efficacy check notices it
       because netem's packet counter stays at zero, and the injection is
       declared failed instead of being passed off as successful.
    2. The ports are read once at start. A DDS participant that opens a new port
       halfway through the injection is not delayed.
    3. NET_ADMIN is needed. Without it, the fallback is micro freezes, which delay the
       PROCESSING of the messages instead of their transmission: it is a different thing
       and it is written in the log.
    """

    name = "ritardo_messaggi"
    effective = "ritardo_messaggi_netem_per_porta"

    def prepare(self, reference: dict) -> None:
        if subprocess.run(["which", "tc"], capture_output=True).returncode != 0:
            raise Fallback("tc non e' installato")
        self.dev = self.o.interfaccia
        self.ports = process_udp_ports(self.pid)
        if not self.ports:
            raise Fallback(f"il pid {self.pid} non ha porte UDP aperte: il suo DDS non passa "
                           f"dalla rete (probabile trasporto a memoria condivisa)")
        before = subprocess.run(_cmd_tc("qdisc", "show", "dev", self.dev),
                                capture_output=True, text=True).stdout.strip()
        self.recipe.tc_qdisc_originale = before

        def _tc(*argv: str) -> subprocess.CompletedProcess:
            return subprocess.run(_cmd_tc(*argv), capture_output=True, text=True)

        r = _tc("qdisc", "add", "dev", self.dev, "root", "handle", "1:", "prio", "bands", "4")
        if r.returncode != 0:
            raise Fallback(f"tc qdisc add fallito ({r.stderr.strip()}): "
                           f"serve NET_ADMIN, e dal 1 ottobre 2026 tc si chiama con "
                           f"sudo -n (vedi _cmd_tc). Provare a mano: "
                           f"sudo -n tc qdisc add dev {self.dev} root netem delay 1ms")
        self.recipe.tc_dev = self.dev
        self.recipe.save()
        r = _tc("qdisc", "add", "dev", self.dev, "parent", "1:4", "handle", "40:",
                "netem", *self._netem_args(self.o.ritardo_ms))
        if r.returncode != 0:
            raise Fallback(f"tc netem add fallito: {r.stderr.strip()}")
        filters = 0
        for port in self.ports[: self.o.max_porte]:
            for key in ("dport", "sport"):
                for proto, body in (("ip", "ip"), ("ipv6", "ip6")):
                    rr = _tc("filter", "add", "dev", self.dev, "protocol", proto,
                             "parent", "1:0", "prio", "1", "u32",
                             "match", body, key, str(port), "0xffff", "flowid", "1:4")
                    filters += int(rr.returncode == 0)
        self.params = {"interfaccia": self.dev, "porte_udp": self.ports[: self.o.max_porte],
                       "filtri_installati": filters,
                       "ritardo_ms": self.o.ritardo_ms,
                       "jitter_ms": self.o.ritardo_jitter_ms,
                       "perdita_pct": self.o.perdita_pct,
                       "forma": ("ritardo e perdita" if self.o.perdita_pct > 0
                                 else "solo ritardo"),
                       "qdisc_precedente": before}
        if self.o.perdita_pct <= 0:
            self.params["limite_dichiarato"] = (
                "SOLO ritardo, nessuna perdita: un ritardo costante SPOSTA i pacchetti, "
                "non li toglie, quindi non cambia un conteggio per finestra da 10 s se "
                "non per la frazione che scavalca il confine, cioe' meno dell'1 per "
                "cento con 50 ms. Misurato nel container il 2026-08-16: 2403 pacchetti "
                "ritardati e il consumatore a valle fermo a 20 msg/s esatti, invariato. "
                "Se questa iniezione deve fare da gemella di corr_broken_link, che "
                "toglie il 58 per cento dei messaggi (route_frac 0,42), serve "
                "--perdita-pct")
        self.initial_packets, self.initial_dropped = self._stat()

    def _netem_args(self, ms: float) -> list[str]:
        """The netem options, delay and loss together.

        They have to be built in a single place because `tc qdisc change` REPLACES the
        configuration: if the loss were set only in prepare(), the first update of the
        ramp would delete it without saying anything and the log would keep declaring
        it.
        """
        argv = ["delay", f"{ms:.1f}ms", f"{self.o.ritardo_jitter_ms}ms"]
        if self.o.perdita_pct > 0:
            argv += ["loss", f"{self.o.perdita_pct:.2f}%"]
        return argv

    def _stat(self) -> tuple[int, int]:
        """(packets that went through netem, packets dropped by netem)."""
        r = subprocess.run(_cmd_tc("-s", "qdisc", "show", "dev", self.dev),
                           capture_output=True, text=True)
        inside = False
        for line in r.stdout.splitlines():
            if line.startswith("qdisc netem 40:"):
                inside = True
                continue
            if inside:
                m = re.search(r"Sent \d+ bytes (\d+) pkt \(dropped (\d+)", line)
                if m:
                    return int(m.group(1)), int(m.group(2))
                m = re.search(r"Sent \d+ bytes (\d+) pkt", line)
                if m:
                    return int(m.group(1)), 0
                if line.startswith("qdisc"):
                    break
        return 0, 0

    def _packets(self) -> int:
        return self._stat()[0]

    def update(self, intensity: float, elapsed_s: float) -> None:
        ms = max(0.1, self.o.ritardo_ms * intensity / 100.0) if self.o.intensita_fissa is None \
            else self.o.ritardo_ms
        subprocess.run(_cmd_tc("qdisc", "change", "dev", self.dev, "parent", "1:4",
                        "handle", "40:", "netem", *self._netem_args(ms)),
                       capture_output=True, text=True)
        self.journal.append([round(elapsed_s, 1), round(intensity, 2), round(ms, 1),
                             self.o.perdita_pct])

    def stop(self) -> None:
        subprocess.run(_cmd_tc("qdisc", "del", "dev", self.dev, "root"),
                       capture_output=True, text=True)
        self.recipe.tc_dev = None
        self.recipe.save()

    def _live_dummy_node(self) -> dict:
        passed, dropped = self._stat()
        return {"pacchetti_ritardati": passed - self.initial_packets,
                "pacchetti_scartati": dropped - self.initial_dropped}

    def bites(self, before: dict, during: dict) -> tuple[bool, str]:
        s = self.probe()
        n, lost = s["pacchetti_ritardati"], s["pacchetti_scartati"]
        if n <= 0 and lost <= 0:
            return False, ("netem non ha visto passare nemmeno un pacchetto del bersaglio: "
                           "il suo DDS non usa il loopback (trasporto a memoria condivisa) e "
                           "questo meccanismo non morde su questo nodo")
        if self.o.perdita_pct > 0:
            if lost <= 0:
                return False, (f"netem ha visto {n} pacchetti del bersaglio ma non ne ha "
                               f"scartato nessuno, con perdita dichiarata al "
                               f"{self.o.perdita_pct}%: il filtro non sta prendendo il "
                               f"traffico che credevamo")
            return True, (f"netem ha scartato {lost} pacchetti del bersaglio su "
                          f"{n + lost} ({100.0 * lost / max(1, n + lost):.1f}%) e "
                          f"ritardato gli altri")
        return True, (f"netem ha ritardato {n} pacchetti del bersaglio (nessuna perdita: "
                      f"i pacchetti sono spostati, non tolti)")


class RitardoMicroCongelamenti(Congelamenti):
    """Declared fallback of the message delay, when netem is not available.

    Very short and very frequent micro stops: the node processes the messages late.
    THE LIMIT, and it is substantial: the PROCESSING is delayed, not the TRANSMISSION, and
    the middleware queue absorbs part of the delay.
    On top of that the stop also shows in the CPU and in the context switches, so it is not
    a clean correlation break like the netem one: it is something else, and whoever reads
    the log must be able to know it.
    """

    name = "ritardo_messaggi"
    effective = "ritardo_messaggi_micro_congelamenti"
    fallback = True

    def prepare(self, reference: dict) -> None:
        self.o.stop_ms = min(self.o.stop_ms, self.o.ritardo_ms)
        self.o.periodo_ms = max(self.o.stop_ms * 2, 100)
        super().prepare(reference)
        self.params["limite_dichiarato"] = (
            "ritarda la lavorazione dei messaggi, non la loro trasmissione: la coda del "
            "middleware ne assorbe una parte e il fermo si vede anche nella CPU, quindi "
            "non e' la stessa rottura di correlazione che produce netem")



# --- (6) lifecycle: the managed node is deactivated --------------------------


class CicloDiVita(Mechanism):
    """`ros2 lifecycle set <node> deactivate`: the flow stops, the machine does not.

    WHY IT IS THE MOST INTERESTING ONE IN THE CATALOGUE.
    All the other mechanisms in this file take away a RESOURCE (CPU quota,
    memory, priority, bandwidth) and the node's flow drops as a
    consequence. Here nobody is short of anything: cpu, resident memory and number
    of threads stay where they were, and cb_count and pub_count go to zero anyway,
    because a deactivated LifecycleNode stops running the managed callbacks
    while staying alive, matched and with the same pid.
    It is the exact complement of CPU starvation: same signature on the flow
    channels, OPPOSITE signature (that is, none) on the resource channels. A detector
    that tells them apart is not looking only at consumption; one that does not tell
    them apart has learned "the node consumes less" and not "the node stopped working".

    THE GROUND TRUTH HAS AN INDEPENDENT WITNESS.
    The node publishes every transition on `<node>/transition_event`, which is a
    channel that does not go through us: if the log says the node went from
    active to inactive, that message confirms it on its own, and the comparison
    between the two is the only ground-truth proof in this file that does not come
    from the degrader itself. The raw text of the messages is recorded.
    WARNING, and it is written in the log too: precisely for this reason
    `transition_event` IS A PERFECT ORACLE. It stays at zero for the whole clean
    phase and lights up exactly at the onset, so it serves to VERIFY the
    label and must NEVER enter the quantities fed to a
    detector, in any metric set. The channel on which detection
    must be measured is the node's work flow (cb_count, pub_count), which has a
    non-zero and oscillating baseline already before the onset because it is a real
    node of the stack that was working: its presence reveals nothing, it is its
    value that changes.

    THE PREFLIGHT IS BLOCKING, and it is four things.
      1. ros2cli reachable;
      2. the target really is a LifecycleNode (see check_managed_node);
      3. the target is `active`: from `inactive` or from `unconfigured` the
         `deactivate` transition does not exist and there would be nothing to stop;
      4. the witness topic REALLY publishes in the clean phase. If the baseline is zero
         a fault could not be told apart from a node that was already silent, and
         above all the channel would light up only on the label: it is the rule
         of oscillating baselines, and here it applies in preflight because the topic is
         also our efficacy criterion.
    A failing preflight makes the run exit 2 without touching anything, on purpose:
    finding out at minute sixty that the target was not managed costs a
    session, finding it out here costs ten seconds.

    THE RESTORE DOES NOT LIVE ONLY IN THE HAPPY PATH.
    The reactivation is written in the RECIPE (lifecycle_nodo, lifecycle_riattiva,
    lifecycle_stato_originale) before the deactivation command is even sent,
    so the finally block, the signal handler, the detached guardian after a SIGKILL
    on the degrader and --ripristina-orfani the next day all apply it. stop() does it
    anyway on its own, but it is not the only net: a managed node left inactive after
    the run is not a measurement residue like a quota or a nice, it is a piece of the
    stack that no longer answers, that is a real fault left on the system. For this
    reason _check_restore checks it again from the state read, and if it is not back
    to active the run exits 5, which means "to be looked at by hand, right away".
    """

    name = "ciclo_di_vita"
    effective = "ciclo_di_vita_disattivato"

    def prepare(self, reference: dict) -> None:
        self.node = self.o.nodo
        self.deactivated = False
        self.state_after: str | None = None
        self.state_wait_s: float | None = None
        self.over_limit = False
        self.command_duration_s: float | None = None
        self.rc_set: int | None = None
        self.set_reply = ""
        self.witness: subprocess.Popen | None = None
        self._motion_witness_lines: list[str] = []
        self._motion_witness_count = {"n": 0}
        self.topic_before: dict = {}
        self.topic_after: dict = {}
        t = float(self.o.ciclo_timeout_s)

        if subprocess.run(["which", "ros2"], capture_output=True).returncode != 0:
            raise RuntimeError(
                "ros2 non e' nel PATH: questo meccanismo passa dalla riga di comando di "
                "ros2cli e senza l'ambiente ROS sorgiato non si puo' nemmeno leggere lo "
                "stato del bersaglio, figurarsi cambiarlo")

        report = check_managed_node(self.node, t)
        if not report["gestito"]:
            raise RuntimeError(
                f"{self.node} NON e' un LifecycleNode: non compare in `ros2 lifecycle "
                f"nodes` e non espone i servizi get_state/change_state "
                f"(get_state={report['servizio_get_state']}, "
                f"change_state={report['servizio_change_state']}). "
                f"I nodi gestiti visti adesso sono {report['nodi_gestiti_visti'] or 'nessuno'}. "
                f"Su un nodo qualunque `deactivate` non esiste e la registrazione sarebbe "
                f"un'ora di niente con l'etichetta addosso")
        state = report["stato"]
        if state != ACTIVE:
            raise RuntimeError(
                f"{self.node} e' gestito ma si trova in stato '{state}', non in "
                f"'{ACTIVE}': la transizione deactivate non e' disponibile da li' e non "
                f"ci sarebbe nessun flusso da fermare. Va portato ad {ACTIVE} prima della "
                f"registrazione, non durante")

        topic = self.o.ciclo_topic
        if not topic:
            if not report["topic_candidati"]:
                raise RuntimeError(
                    f"{self.node} non pubblica nessun topic di lavoro "
                    f"(visti: {report['topic_pubblicati'] or 'nessuno'}; /rosout, "
                    f"/parameter_events e transition_event non contano): senza un topic "
                    f"testimone non si puo' dire se la disattivazione ha davvero fermato "
                    f"il flusso, e il criterio di efficacia si ridurrebbe allo stato "
                    f"dichiarato dal nodo stesso. Passa --ciclo-topic con un topic che "
                    f"questo nodo alimenta")
            topic = report["topic_candidati"][0]
        self.topic = topic

        base = count_messages(topic, self.o.ciclo_finestra_topic_s)
        if base["messaggi"] == 0:
            # Second attempt with BEST_EFFORT: echo starts as RELIABLE, and with a
            # best effort publisher the QoS is incompatible, so nothing arrives
            # for a reason that has nothing to do with the node. The QoS that
            # worked is kept and reused for the measure under degradation: two
            # counts with different QoS cannot be compared.
            base = count_messages(topic, self.o.ciclo_finestra_topic_s, qos="best_effort")
        if base["messaggi"] == 0:
            raise RuntimeError(
                f"il topic testimone {topic} non ha portato nemmeno un messaggio in "
                f"{base['finestra_s']}s di fase PULITA (provati RELIABLE e BEST_EFFORT; "
                f"errori: {base.get('errore') or 'nessuno'}). Una base a zero non serve a "
                f"niente due volte: non distingue il guasto da un nodo che gia' taceva, e "
                f"sarebbe un canale che si accende solo sull'etichetta")
        self.topic_before = base
        self.qos = base["qos"]

        # The recipe is written NOW, before any deactivation command. If the
        # degrader dies between this line and the deactivation, the restore finds
        # the node already active and does nothing (it is idempotent); if instead it
        # were written afterwards, there would be a window in which the node is
        # inactive and nobody knows it has to be switched back on.
        self.recipe.lifecycle_nodo = self.node
        self.recipe.lifecycle_stato_originale = state
        self.recipe.lifecycle_riattiva = True
        self.recipe.save()

        self.params = {
            "nodo_gestito": self.node,
            "stato_originale": state,
            "verifica_nodo_gestito": {k: report[k] for k in (
                "in_elenco_lifecycle", "servizio_get_state", "servizio_change_state",
                "topic_pubblicati")},
            "topic_testimone": topic,
            "topic_scelto_da": "--ciclo-topic" if self.o.ciclo_topic else "ros2 node info",
            "qos_echo": self.qos or "default (reliable)",
            "flusso_pulito": {"messaggi": base["messaggi"], "hz": base["hz"],
                              "finestra_s": base["finestra_s"]},
            "verita_a_terra_indipendente": f"{self.node}/transition_event",
            "oracolo_dichiarato": (
                f"{self.node}/transition_event sta a zero in tutta la fase pulita e si "
                f"accende esattamente sull'onset: e' verita' a terra, NON e' una "
                f"grandezza. Va usato per verificare l'etichetta e va tenuto fuori da "
                f"ogni insieme di metriche dato a un rilevatore. Il canale su cui il "
                f"guasto si misura e' il flusso del nodo (cb_count, pub_count), che ha "
                f"base non nulla e oscillante gia' prima dell'onset"),
            "firma_attesa": ("cb_count e pub_count a zero; cpu, rss e numero di thread "
                             "FERMI: nessuna risorsa del sistema operativo e' scarsa"),
            "nodi_ausiliari": (
                "contare i messaggi e ascoltare transition_event vuol dire accendere dei "
                "ros2cli, che nel grafo compaiono come /_ros2cli_<pid> e nascono uno in "
                "fase pulita e uno all'onset: sarebbero una presenza correlata "
                "all'etichetta. Non lo diventano perche' build_dataset li butta gia' per "
                "prefisso (DROP_NODE_PREFIXES contiene '/_ros2cli_'), e con "
                "--niente-testimone-transizioni si rinuncia al testimone insieme alla "
                "sola verita' a terra che non venga dal degradatore"),
        }

    # ---- deactivation and witness ---------------------------------------

    def _start_motion_witness(self) -> None:
        """Listens to `<node>/transition_event` from BEFORE the deactivation.

        Before and not after, otherwise the message of the transition we care
        about has already gone by: the topic is volatile and whoever arrives late does
        not see it. The pid ends up among the recipe's competitors, so if the
        degrader is killed abruptly the guardian closes it instead of
        leaving it hanging on the recording.
        """
        if self.o.niente_testimone_transizioni:
            return
        argv = ["ros2", "topic", "echo", f"{self.node}/transition_event"]
        env = dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"
        try:
            p = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                 text=True, env=env, start_new_session=True)
        except OSError as e:
            self._motion_witness_lines.append(f"testimone non avviato: {type(e).__name__}: {e}")
            return
        self.witness = p
        self.recipe.concorrenti.append(p.pid)
        self.recipe.save()

        def _read() -> None:
            for line in p.stdout:
                if line.strip() == "---":
                    self._motion_witness_count["n"] += 1
                elif len(self._motion_witness_lines) < 120:
                    self._motion_witness_lines.append(line.rstrip())

        threading.Thread(target=_read, daemon=True).start()
        # The time ros2cli takes to discover the publisher: without this
        # wait the subscription is born after the transition and the witness
        # reports zero events on a deactivation that really happened.
        time.sleep(max(0.0, float(self.o.ciclo_attesa_testimone_s)))

    def _close_motion_witness(self) -> None:
        p = self.witness
        if p is None:
            return
        # A moment before closing: the return transition has just been
        # commanded and the listener still has to receive and print it. Closing
        # right away would make the log miss exactly the half that proves the
        # RESTORE, that is the one that matters most on the robot.
        time.sleep(0.3)
        _shut_down(p)
        self.witness = None
        try:
            self.recipe.concorrenti.remove(p.pid)
            self.recipe.save()
        except ValueError:
            pass

    def _deactivate(self) -> None:
        self._start_motion_witness()
        t0 = time.monotonic()
        rc, out, err = _ros2(["lifecycle", "set", self.node, "deactivate"],
                             float(self.o.ciclo_timeout_s))
        t_set = time.monotonic()
        self.rc_set = rc
        self.set_reply = (out.strip() or err.strip())[:200]
        self.command_duration_s = round(t_set - t0, 3)

        # The two seconds are counted from WHEN THE COMMAND RETURNED, not from
        # when we launched it: starting a ros2cli alone costs one or two seconds
        # of discovery, and putting them in the count would mean measuring
        # the slowness of the tool and calling it the slowness of the node. It is the
        # same error that made the freezes fail on a real node
        # (see Congelamenti._really_stopped): we stopped looking
        # too early.
        # For the same reason one complete read is ALWAYS granted: the
        # deadline check comes AFTER the read, so even if the single
        # `ros2 lifecycle get` has already eaten the two seconds its answer
        # counts. If the state is inactive but the answer arrived past the
        # limit, the injection BITES and the log says so
        # (attesa_oltre_il_limite): the node really was deactivated, it is the
        # tool that answered late. The number is in the log on purpose:
        # if one day it rose systematically it would show there instead of
        # in an unexplained rc=3.
        deadline = t_set + float(self.o.ciclo_attesa_stato_s)
        while True:
            state = lifecycle_state(self.node, float(self.o.ciclo_timeout_s))
            now = time.monotonic()
            if state == INACTIVE:
                self.deactivated = True
                self.state_after = state
                self.state_wait_s = round(now - t_set, 3)
                self.over_limit = now > deadline
                break
            if now >= deadline:
                self.state_after = state
                self.state_wait_s = round(now - t_set, 3)
                self.over_limit = True
                break
            time.sleep(0.05)

        # The flow is measured RIGHT after the transition and with the same QoS
        # as the baseline: it is the other half of the criterion, and it must be taken
        # while the node is deactivated, not at the end of the injection when we have
        # already switched it back on.
        self.topic_after = count_messages(self.topic, self.o.ciclo_finestra_topic_s,
                                          qos=self.qos)

    def update(self, intensity: float, elapsed_s: float) -> None:
        # The deactivation happens at the driver's FIRST step and not in prepare():
        # prepare() runs before start_ns, and a flow already stopped before the
        # declared start would shift the onset with respect to the ground truth
        # written in the log.
        # There is no ramp and there cannot be one: a managed node is active or it
        # is not. The intensity is recorded anyway, to leave no holes in the
        # journal compared to the other mechanisms, but it commands nothing.
        if not self.deactivated and self.state_after is None:
            self._deactivate()
        self.journal.append([round(elapsed_s, 1), round(intensity, 2),
                             self.state_after or "?"])

    def stop(self) -> None:
        actions = _reactivate_lifecycle(
            self.node, self.recipe.lifecycle_stato_originale or ACTIVE,
            timeout=float(self.o.ciclo_timeout_s))
        self._close_motion_witness()
        # The witness is closed AFTER the reactivation on purpose: this way its
        # messages contain both transitions, the one at the onset and
        # the return one, and the log carries them to the reader.
        self.params["riattivazione"] = actions
        self.params["testimone_transizioni"] = {
            "topic": f"{self.node}/transition_event",
            "eventi": self._motion_witness_count["n"],
            "acceso": not self.o.niente_testimone_transizioni,
            "messaggi": self._motion_witness_lines[:120],
        }

    def _live_dummy_node(self) -> dict:
        return {
            "disattivato": self.deactivated,
            "stato_prima": self.recipe.lifecycle_stato_originale,
            "stato_dopo_il_comando": self.state_after,
            "stato_alla_lettura": lifecycle_state(self.node,
                                                  float(self.o.ciclo_timeout_s)),
            "rc_comando_set": self.rc_set,
            "risposta_comando_set": self.set_reply,
            "durata_comando_set_s": self.command_duration_s,
            "attesa_stato_s": self.state_wait_s,
            "attesa_stato_limite_s": self.o.ciclo_attesa_stato_s,
            "attesa_oltre_il_limite": self.over_limit,
            "topic": getattr(self, "topic", None),
            "topic_msg_prima": self.topic_before.get("messaggi", 0),
            "topic_msg_dopo": self.topic_after.get("messaggi", 0),
            "topic_hz_prima": self.topic_before.get("hz", 0.0),
            "topic_hz_dopo": self.topic_after.get("hz", 0.0),
            "topic_finestra_s": self.topic_before.get("finestra_s", 0.0),
            "eventi_transizione": self._motion_witness_count["n"],
        }

    def bites(self, before: dict, during: dict) -> tuple[bool, str]:
        """Bites only if the state changes AND the flow goes silent. Both together.

        The state alone is not enough, and it is the reason this criterion has
        two legs: a node can declare itself inactive and keep publishing from
        a thread of its own that does not go through the managed callbacks (a timer
        created by hand, a driver with its own loop). In that case the name says fault and
        the data do not contain it, which is the easiest way to ruin a
        campaign: better rc=3 and the run downgraded to a control.
        """
        s = self.probe()
        if not s["disattivato"]:
            return False, (
                f"{self.node} NON e' passato a {INACTIVE}: stato letto "
                f"'{s['stato_dopo_il_comando']}' dopo {s['attesa_stato_s']}s dal comando "
                f"(`ros2 lifecycle set deactivate` ha risposto rc={s['rc_comando_set']}: "
                f"{s['risposta_comando_set'] or 'niente'}). Nessuna transizione, nessun "
                f"guasto")
        hz_before = s["topic_hz_prima"]
        hz_after = s["topic_hz_dopo"]
        limit = float(self.o.ciclo_silenzio_frac)
        if hz_before <= 0:
            # The preflight rules it out; if we get here the baseline changed under
            # our feet between preflight and injection, and without a baseline no conclusion.
            return False, (f"il topic testimone {s['topic']} non pubblicava nemmeno prima "
                           f"della disattivazione: senza base non si puo' dire che taccia")
        if hz_after > hz_before * limit:
            return False, (
                f"lo stato e' passato a {INACTIVE} ma {s['topic']} continua a pubblicare: "
                f"{s['topic_msg_dopo']} messaggi in {s['topic_finestra_s']}s "
                f"({hz_after} Hz) contro {s['topic_msg_prima']} ({hz_before} Hz) di base, "
                f"cioe' il {100.0 * hz_after / hz_before:.0f}% del flusso pulito contro un "
                f"limite del {100.0 * limit:.0f}%. La disattivazione non ha fermato il "
                f"flusso: il nodo pubblica da un ciclo suo che non passa dalle callback "
                f"gestite, oppure il topic e' alimentato anche da un altro nodo")
        return True, (
            f"{self.node} da {s['stato_prima']} a {INACTIVE} in {s['attesa_stato_s']}s"
            + (f" (oltre il limite dichiarato di {s['attesa_stato_limite_s']}s, ma lo "
               f"stato letto e' {INACTIVE}: il ritardo e' dell'avvio di ros2cli)"
               if s["attesa_oltre_il_limite"] else "")
            + f" e {s['topic']} da {s['topic_msg_prima']} a {s['topic_msg_dopo']} messaggi "
              f"in {s['topic_finestra_s']}s ({hz_before} -> {hz_after} Hz); "
              f"{s['eventi_transizione']} eventi su transition_event; "
              f"risorse ferme come previsto: cpu {(before or {}).get('cpu_pct')}% -> "
              f"{(during or {}).get('cpu_pct')}%, rss "
              f"{(before or {}).get('rss_kb', 0) // 1024} -> "
              f"{(during or {}).get('rss_kb', 0) // 1024} MB, thread "
              f"{(before or {}).get('n_thread')} -> {(during or {}).get('n_thread')}")


class Sham(Mechanism):
    """THE SHAM RECORDING on a real node: everything but the fault.

    It is not a fallback and it is not a fault: it is the NEGATIVE CONTROL of the family
    of overt faults. The driver does exactly what it does in a real injection
    (finds the target, checks it is not forbidden, measures the clean
    reference, stays there for the drawn duration, measures again, restores) and
    does not touch the target even once.

    WHY IT IS NEEDED, and it is the reason a baseline is not enough. A baseline
    is a fixed 15 minutes long, has no degrader attached, has no target
    node and does not have the three draws. If L1 rings on an overt fault and does not
    ring on the baseline, what was measured also includes the difference between
    "long recording with a new cgroup, a guardian on and two efficacy
    measures" and "short recording with none of this". With the
    sham the difference between the two rows is ONE: the fault.

    THE EXIT CODE IS 3 ON PURPOSE. `bites` always says no, so the driver
    exits 3 and `build_dataset.anomaly_range_seconds` (FROZEN) refuses on its own to
    give it a ground truth: a sham can NEVER enter as a
    positive, not even if someone tomorrow treated it by mistake as an overt fault.
    The way to tell it apart from a real injection that did not bite is not the
    exit code but the log: `degrado.finta` is true and
    `degrado.meccanismo_effettivo` is "finta_nessun_meccanismo".
    """

    name = "finta"
    effective = "finta_nessun_meccanismo"

    def prepare(self, reference: dict) -> None:
        self.params = {
            "finta": True,
            "meccanismo_dichiarato": self.o.meccanismo,
            "nota": ("controllo negativo: il bersaglio non viene toccato, la "
                     "registrazione ha la stessa forma e la stessa "
                     "distribuzione di durate di un guasto franco"),
        }

    def bites(self, before: dict, during: dict) -> tuple[bool, str]:
        return False, ("iniezione finta dichiarata (--finta): nessun meccanismo "
                       "applicato, il bersaglio non e' stato toccato")


# ── Choice of the mechanism, with its fallback ──────────────────────────────

CHAIN = {
    "fame_cpu": [FameCgroup, FameConcorrenti],
    "congelamenti": [Congelamenti],
    "pressione_memoria": [PressioneMemoria, PressioneMemoriaGlobale],
    "declassamento_priorita": [Declassamento],
    "ritardo_messaggi": [RitardoMessaggi, RitardoMicroCongelamenti],
    # No fallback, and it is not an oversight: if the target is not a
    # LifecycleNode nothing resembling this fault exists, and falling back
    # on another mechanism would mean recording one thing under the name of
    # another. The preflight of CicloDiVita.prepare makes the run exit 2 without touching
    # anything.
    "ciclo_di_vita": [CicloDiVita],
}



# ── Driver ──────────────────────────────────────────────────────────────────


def _measure(pid: int, seconds: float) -> dict | None:
    a = snapshot(pid)
    if a is None:
        return None
    time.sleep(seconds)
    b = snapshot(pid)
    if b is None:
        return None
    return difference(a, b)


def degrade(o: argparse.Namespace) -> dict:
    """Runs a complete injection and returns the record to write into the log."""
    total_start = time.time_ns()
    node_map = Path(o.mappa_nodi) if o.mappa_nodi else None

    # The twin's plan is read BEFORE touching anything: if it cannot be
    # read, this recording will not be paired and the only reason it
    # exists is gone. It is not a reason not to inject, but it is a
    # reason to say it loudly now instead of leaving it to be inferred from the manifest.
    if o.protocollo_file and record_protocol(o).get("piano_gemella_illeggibile"):
        print(f"[degrader] WARNING: the twin's plan "
              f"({o.protocollo_file}) cannot be read. This run will NOT be paired: "
              f"protocollo.appaiata will stay false and the paired difference cannot "
              f"be computed on this pair.", file=sys.stderr)

    # The drawn target. It leaves as a RECORD with rc=2, like the safety
    # refusal below and for the same reason: without a record the run would
    # disappear without saying why. 2 is the code this file uses for every
    # configuration refusal (unreadable plan in the dry run, forbidden target,
    # unmanaged node), and the preflight of run_block.sh already reads it as
    # "the degrader REFUSES". The target is None as when the pid is missing: no
    # process has been touched.
    reason = diverging_target(o, record_protocol(o))
    if reason:
        print(f"[degrader] REFUSAL: {reason}", file=sys.stderr)
        return _record(o, 2, total_start, time.time_ns(), None, None,
                       {"errore": f"rifiuto di configurazione: {reason}",
                        "configurazione": {"rifiutato": True, "motivo": reason}})

    if o.pid:
        pid, match = int(o.pid), "pid_esplicito"
    else:
        pid, match = find_node_pid(o.nodo, node_map)
    # ── The PID is mandatory for ALL mechanisms EXCEPT ciclo_di_vita ──
    # WHY. The others act ON THE PROCESS (cgroup quota, SIGSTOP, nice,
    # memory.high): without a PID they have nothing to act on and the refusal is right.
    # `ciclo_di_vita` instead acts on the node's CONTRACT, via
    # `ros2 lifecycle set`, and does not need the PID to bite.
    #
    # And the case really happens, it is not theoretical: measured in the
    # simulation, the process `play_motion2_node` (pid 1568) hosts TWO nodes,
    # `/play_motion2_executor` and `/play_motion2_mgr`, and the search by name
    # finds neither because neither is named like the binary.
    # Refusing there would have thrown away the only P0 family of the catalogue on a case
    # that is the norm, not the exception.
    #
    # The price, and it must be DECLARED in the log: without a PID the target's cpu,
    # memory and threads cannot be measured, so it cannot be shown that they are
    # STILL while the flow goes to zero, which is precisely what tells this
    # fault apart from resource starvation. The fault bites anyway, but the proof that it
    # is a contract fault and not a resource one must be taken elsewhere (from the collector).
    #
    # The list of FORBIDDEN targets works on the NAME and stays in force anyway:
    # no safety protection is loosened by this exemption.
    if pid is None or not _alive(pid):
        if o.meccanismo != "ciclo_di_vita":
            return _record(o, 6, total_start, total_start, None, None,
                           {"errore": f"nessun processo trovato per il nodo {o.nodo}"})
        print(f"[degrader] no PID for {o.nodo}: ciclo_di_vita goes ahead "
              f"anyway (it acts on the contract, not on the process), but the check "
              f"that cpu/rss/threads stay still CANNOT be done and stays "
              f"declared in the log.", file=sys.stderr)
        pid, match = None, "senza_pid_ciclo_di_vita"

    # The safety refusal leaves here as a RECORD, not as an exception.
    # Same reason as the fix on the unexpected error halfway through
    # the injection: if this function exits without a log, run_block finds
    # no anomaly_log.json, build_dataset discards the run with "ground truth
    # missing" and nowhere is it written WHY the recording was not
    # injected. With rc=2 in the log, instead, the run enters as a sham control
    # (build_dataset line 486) and the reason for the refusal is in there. In the
    # normal path the preflight of run_block.sh catches it earlier, with the dry run,
    # and the type is not even recorded: this is for when the target changes under
    # our feet between the preflight and the injection.
    minimal_target = {"node_name": o.nodo, "process_name": o.nodo.split("/")[-1],
                      "pid": pid, "aggancio": match}
    try:
        report = check_target(o.nodo, pid,
                              conferma_robot_fisico=o.conferma_robot_fisico,
                              consenti_vietato=o.consenti_bersaglio_vietato)
    except SafetyRefusal as e:
        print(f"[degrader] SAFETY REFUSAL: {e}", file=sys.stderr)
        return _record(o, 2, total_start, time.time_ns(), minimal_target, None,
                       {"errore": f"rifiuto di sicurezza: {e}",
                        "sicurezza": {"rifiutato": True, "motivo": str(e)}})

    target = {
        "node_name": o.nodo,
        "process_name": o.nodo.split("/")[-1],
        "pid": pid,
        "aggancio": match,
        "comm": _comm(pid),
    }

    STATE_DIR.mkdir(parents=True, exist_ok=True)
    recipe = Recipe(
        pid=pid,
        percorso=str(STATE_DIR / f"ricetta_{pid}_{os.getpid()}.json"),
        scadenza_ns=time.time_ns() + int((o.durata_s + o.secondi_riferimento * 3 + 120) * 1e9),
    )
    recipe.save()

    guardian = None
    if not o.niente_guardiano:
        guardian = subprocess.Popen(
            [sys.executable, os.path.abspath(__file__), "--guardiano", recipe.percorso,
             "--pid-padre", str(os.getpid())],
            start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

    print(f"[degrader] target {o.nodo} -> pid {pid} (match {match}), "
          f"mechanism {o.meccanismo}, duration {o.durata_s}s", file=sys.stderr)

    reference = _measure(pid, o.secondi_riferimento) or {}
    print(f"[degrader] clean reference: {reference}", file=sys.stderr)

    mech: Mechanism | None = None
    fallbacks: list[str] = []
    # The sham recording skips the chain of mechanisms and tries none of
    # them: it is the negative control, and trying a mechanism only to then not
    # apply it would still leave a new cgroup or a new qdisc on the
    # machine, that is exactly the difference the sham exists to remove.
    for mech_class in ([Sham] if getattr(o, "finta", False) else CHAIN[o.meccanismo]):
        candidate = mech_class(pid, recipe, o)
        try:
            candidate.prepare(reference)
            mech = candidate
            break
        except Fallback as e:
            fallbacks.append(f"{mech_class.__name__}: {e}")
            print(f"[degrader] fallback, {mech_class.__name__} not available: {e}",
                  file=sys.stderr)
        except RuntimeError as e:
            fallbacks.append(f"{mech_class.__name__}: {e}")
    if mech is None:
        actions = restore(json.loads(Path(recipe.percorso).read_text()))
        _close(recipe, guardian)
        return _record(o, 2, total_start, time.time_ns(), target, None,
                       {"errore": "nessun modo disponibile per questo meccanismo",
                        "ripieghi_tentati": fallbacks, "ripristino": actions,
                        "sicurezza": report})

    start_ns = time.time_ns()
    end_ns = start_ns
    during: dict = {}
    code = 0
    efficacy_note = ""
    vanished = False
    unexpected_error = ""

    def _emergency(sig, _frame):
        raise KeyboardInterrupt(f"segnale {sig}")

    old_handlers = {}
    for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        try:
            old_handlers[s] = signal.signal(s, _emergency)
        except (OSError, ValueError):
            pass

    try:
        t_measure = o.durata_s * o.frazione_misura
        next_step = 0.0
        measured = False
        snapshot_a = None
        while True:
            elapsed = (time.time_ns() - start_ns) / 1e9
            if elapsed >= o.durata_s:
                break
            if not _alive(pid):
                vanished = True
                break
            if elapsed >= next_step:
                intensity = ramp_intensity(elapsed, o.rampa_per_minuto,
                                           o.intensita_iniziale, o.intensita_massima,
                                           o.intensita_fissa)
                mech.update(intensity, elapsed)
                next_step += o.passo_rampa_s
            if not measured and elapsed >= t_measure and snapshot_a is None:
                snapshot_a = snapshot(pid)
                t_a = elapsed
            if snapshot_a is not None and not measured and \
                    elapsed >= t_a + o.secondi_riferimento:
                b = snapshot(pid)
                if b is not None:
                    during = difference(snapshot_a, b)
                measured = True
                print(f"[degrader] under degradation: {during}", file=sys.stderr)
            time.sleep(min(0.2, o.passo_rampa_s))
        if not measured and _alive(pid):
            during = _measure(pid, min(o.secondi_riferimento, 3.0)) or {}
    except KeyboardInterrupt as e:
        print(f"[degrader] interruption ({e}): stopping everything and restoring", file=sys.stderr)
        code = 2
        unexpected_error = f"interruzione: {e}"
    except Exception as e:  # noqa: BLE001
        # An unexpected error here must NOT make the log disappear.
        # The window has already been degraded: if the exception left degrade() the
        # record would never be written and the run would be left with a degraded hole and
        # no ground truth, that is unusable and silently so on top of that.
        # The restore happens anyway in the finally below.
        print(f"[degrader] unexpected error ({type(e).__name__}: {e}): "
              f"stopping everything and restoring", file=sys.stderr)
        code = 2
        unexpected_error = f"{type(e).__name__}: {e}"
    finally:
        final_dummy_node = {}
        try:
            final_dummy_node = mech.freeze_dummy_node()
        except Exception:  # noqa: BLE001
            pass
        try:
            mech.stop()
        except Exception as e:  # noqa: BLE001
            print(f"[degrader] error while stopping the mechanism: {e}", file=sys.stderr)
        end_ns = time.time_ns()
        try:
            data = json.loads(Path(recipe.percorso).read_text())
        except (OSError, ValueError):
            data = recipe.__dict__
        actions = restore(data)
        for s, old in old_handlers.items():
            try:
                signal.signal(s, old)
            except (OSError, ValueError):
                pass
        _close(recipe, guardian)

    check = _check_restore(pid, recipe)
    if vanished:
        code = 4
    elif code == 0:
        if reference and during:
            ok, efficacy_note = mech.bites(reference, during)
        else:
            ok, efficacy_note = False, "misure di riferimento o di degrado mancanti"
        if not ok:
            code = 3
    if not check["tutto_a_posto"] and code in (0, 3):
        code = 5

    degradation = {
        "meccanismo": o.meccanismo,
        "meccanismo_effettivo": mech.effective,
        "ripiego": bool(mech.fallback),
        # The mark of the sham recording lives HERE and not in the exit
        # code: code 3 is shared with a real injection that did not
        # bite, and the two things must not be confused in any count.
        "finta": bool(getattr(o, "finta", False)),
        "ripieghi_tentati": fallbacks,
        **({"errore": unexpected_error} if unexpected_error else {}),
        "parametri": mech.params,
        "rampa": {
            "per_minuto": o.rampa_per_minuto,
            "intensita_iniziale": o.intensita_iniziale,
            "intensita_massima": o.intensita_massima,
            "intensita_fissa": o.intensita_fissa,
            "passo_s": o.passo_rampa_s,
            "punti": mech.journal,
        },
        "efficacia": {
            "esito": ("finta_dichiarata" if getattr(o, "finta", False) else
                      "morde" if code == 0 else
                      ("non_morde" if code == 3 else "non_valutata")),
            "criterio": efficacy_note,
            "prima": reference,
            "durante": during,
            "sonda_meccanismo": final_dummy_node,
            "secondi_riferimento": o.secondi_riferimento,
            "frazione_misura": o.frazione_misura,
        },
        "ripristino": {"azioni": actions, "verifica": check},
        "sicurezza": report,
        "ambiente": {
            "n_core": os.cpu_count(),
            "cgroup_v2": (CGROUP_ROOT / "cgroup.controllers").exists(),
            "guardiano_pid": guardian.pid if guardian else None,
        },
        "gemelli": {"braccio": o.braccio, "coppia": o.coppia},
    }
    return _record(o, code, start_ns, end_ns, target, mech, degradation)


def _close(recipe: Recipe, guardian) -> None:
    """Deletes the recipe (end signal for the guardian) and waits for it to exit."""
    try:
        Path(recipe.percorso).unlink()
    except OSError:
        pass
    if guardian is not None:
        try:
            guardian.wait(timeout=5)
        except subprocess.TimeoutExpired:
            guardian.terminate()


def _check_restore(pid: int, recipe: Recipe) -> dict:
    """Checks that the node was NOT left throttled. The real state is examined, not
    the list of actions: an action performed is not a proof."""
    outcome = {"tutto_a_posto": True, "note": []}
    if pid is None:
        # Only `ciclo_di_vita` gets here without a PID: it acts on the contract and not
        # on the process, so the checks that follow (state T/t, cgroup, nice)
        # have no subject. The restore that matters for this mechanism, the
        # node back to active, is verified by the mechanism itself, and its
        # note ends up in the log anyway. Before, we got here with pid None
        # and os.kill(None, 0) raised TypeError AFTER the restore had already
        # happened: the run came out failed even though it had gone well.
        outcome["note"].append(
            "nessun processo agganciato (ciclo_di_vita): i controlli di processo "
            "non si applicano, il ripristino dello stato lo verifica il meccanismo")
        return outcome
    if not _alive(pid):
        outcome["note"].append("il bersaglio non esiste piu': niente da ripristinare")
        return outcome
    fields = _stat_fields(pid)
    if fields and fields[2] in ("T", "t"):
        outcome["tutto_a_posto"] = False
        outcome["note"].append(f"il bersaglio e' ancora in stato {fields[2]} (fermo)")
    if recipe.cgroup_creato and Path(recipe.cgroup_creato).exists():
        outcome["tutto_a_posto"] = False
        outcome["note"].append(f"il cgroup {recipe.cgroup_creato} esiste ancora")
    for cpid in recipe.concorrenti:
        if _alive(cpid):
            outcome["tutto_a_posto"] = False
            outcome["note"].append(f"il concorrente {cpid} e' ancora vivo")
    if recipe.nice_originale:
        expected = {int(t): v for t, v in recipe.nice_originale.items()}
        for tid, v in expected.items():
            try:
                now = os.getpriority(os.PRIO_PROCESS, tid)
            except OSError:
                continue
            if now != v:
                outcome["tutto_a_posto"] = False
                outcome["note"].append(f"il tid {tid} ha nice {now}, doveva tornare a {v}")
                break
    if recipe.affinita_originale:
        try:
            if sorted(os.sched_getaffinity(pid)) != sorted(recipe.affinita_originale):
                outcome["tutto_a_posto"] = False
                outcome["note"].append("l'affinita' del bersaglio non e' quella di partenza")
        except OSError:
            pass
    if recipe.tc_dev:
        outcome["tutto_a_posto"] = False
        outcome["note"].append(f"la qdisc su {recipe.tc_dev} risulta ancora installata")
    if recipe.lifecycle_nodo:
        # The STATE read from the node is examined, not the list of actions: here more
        # than elsewhere an action performed is not a proof, because leaving a
        # managed node deactivated after the run is a real fault that stays on the
        # system. If it did not go back where it was the run exits 5, that is "to be
        # looked at by hand, right away".
        wanted = recipe.lifecycle_stato_originale or ACTIVE
        state = lifecycle_state(recipe.lifecycle_nodo)
        if state != wanted:
            outcome["tutto_a_posto"] = False
            outcome["note"].append(
                f"il nodo gestito {recipe.lifecycle_nodo} risulta in stato '{state}' e "
                f"doveva tornare in '{wanted}': e' un guasto lasciato addosso al sistema")
        else:
            outcome["note"].append(f"{recipe.lifecycle_nodo} di nuovo in '{wanted}'")
    if not outcome["note"]:
        outcome["note"].append("bersaglio vivo, nessun residuo")
    return outcome



# ── The "protocollo" field, that is the entry ticket into the dataset ───────
#
# It is not an ornament and it is not optional: build_dataset.py, which is FROZEN,
# decides two things by looking only at the presence of this key inside
# anomaly_log.json.
#
#   line 1124  the manifest's run is born with protocollo_anti_oracolo =
#              "protocollo" in a, and if it is there the whole plan is copied into the
#              manifest (line 1126). It is the only channel through which something
#              written here reaches whoever analyses.
#   line  970  protocollo_blocco[blocco] = ALL the runs of the block declare
#              "protocollo". ONE run without it is enough, and the whole block loses the
#              right to enter the honest P3 pool, baseline included.
#
# That is: a twin on a real node that did not write this key would not
# ruin itself, it would ruin the other seven recordings of the block,
# silently. Hence the field is ALWAYS there, even without --protocollo-file.
#
# What goes in and what does not. The three position draws (wait, duration, tail with
# their seeds and intervals) are the part the two twins SHARE, and it is
# the reason the comparison is paired: they are copied identically. The keys
# that describe the life of a dummy node (warm-up, baseline jitter,
# lead, self-shutdown ceiling) have NO referent here, because there is
# no dummy node: copying them would say something false about this recording and they
# are left out, with the reason written next to them in the field itself.
INHERITED_POSITION_KEYS = (
    "modo_posizione", "posizione_spenta_perche", "seme_posizione_master",
    "attesa_s", "durata_degrado_s", "coda_s",
    "durata_registrazione_prevista_s",
    "attesa_seme", "durata_seme", "coda_seme",
    "attesa_intervallo_s", "durata_intervallo_s", "coda_intervallo_s",
    # Where the wait written above comes from. In complete mode it is the
    # draw; in economic and fixed mode the wait contains a 0-200 jitter that
    # the injector draws from a seed of its own, so the plan's number is not
    # what the dummy node really slept and run_block replaces it with
    # the one read from the dummy node's log. Whoever reads the manifest must be able to
    # know which of the two they are looking at.
    "attesa_fonte",
    # The drawn target: present only when the catalogue declares
    # bersagli_ammessi for the type. They are copied because the manifest must
    # say who got sick and with which seed, and because verify_run.py compares
    # bersaglio_nodo with target.node_name. The last two are written by
    # run_block.sh only when BERSAGLIO_GEMELLE overrides the draw: then
    # bersaglio_nodo is the node hit and bersaglio_sorteggiato the one drawn.
    "bersaglio_nodo", "bersaglio_seme", "bersaglio_candidati",
    "bersaglio_sorteggiato", "bersaglio_deroga",
)

# The sentence lives in the data, not only in the report: it is the structural advantage
# of the new arm and whoever reads the manifest six months from now must find it there.
NO_PRESENCE_ORACLE = (
    "impossibile per costruzione: il bersaglio e' un nodo dello stack, vivo "
    "da prima dell'inizio della registrazione e ancora vivo dopo lo stop, "
    "quindi la sua presenza, la sua nascita e la sua morte non portano "
    "nessuna informazione sull'etichetta. Nel braccio a sonda lo stesso "
    "oracolo esiste ed e' costato il primo risultato ritirato (VUS-PR 1,0 "
    "dell'11/8): anticipo, jitter, sopravvivenza e i tre sorteggi di "
    "posizione esistono tutti per rimpicciolirlo. Qui non c'e' niente da "
    "rimpicciolire."
)


def diverging_target(o: argparse.Namespace, proto: dict) -> str | None:
    """The reason to refuse, if the plan has drawn another node.

    The injector makes the draw and writes it into the plan; --nodo is passed
    by run_block.sh. If the two do not coincide somebody has overridden the
    draw (BERSAGLIO_GEMELLE, a command line written by hand, the plan of
    another run) and the record would state a drawn target while the fault
    hits another one: it refuses before touching anything. The comparison
    ignores the leading slash, as _collector_map does. Without bersaglio_nodo
    in the plan there is nothing to compare and nothing is refused. The
    reason is written into the record as it is, in the language of the
    archive, like the safety refusals of this file.
    """
    expected = proto.get("bersaglio_nodo")
    if not expected:
        return None
    if "/" + str(expected).lstrip("/") == "/" + str(o.nodo).lstrip("/"):
        return None
    return (f"--nodo {o.nodo} diverge dal bersaglio sorteggiato nel piano "
            f"({expected}, seme {proto.get('bersaglio_seme')}, da "
            f"{o.protocollo_file}): o si lancia su {expected}, o si toglie "
            f"bersagli_ammessi dal catalogo e lo si scrive nel NOTE.md")


def record_protocol(o: argparse.Namespace) -> dict:
    """The "protocollo" field of the twin on a real node.

    With --protocollo-file it inherits the three draws from the plan of the dummy node
    twin, which is the only way for the two rows to differ by one thing
    only. Without the file a minimal plan remains, which says that the draws are not
    there and why: better an awkward declaration than a missing key.
    """
    proto: dict = {}
    origin = ""
    requested = bool(getattr(o, "protocollo_file", None))
    if requested:
        path = Path(o.protocollo_file)
        try:
            plan = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as e:
            proto["piano_gemella_illeggibile"] = f"{path}: {e}"
            plan = {}
        else:
            origin = str(path)
        for key in INHERITED_POSITION_KEYS:
            if key in plan:
                proto[key] = plan[key]
        # gemella_di only if this recording HAS a twin, that is if it
        # was given a pair. the plan does not only come from
        # a dummy node to pair with: the four overt faults on a real node
        # ask for the plan of THEMSELVES (the injector does the three draws
        # because it is the only place from which they can end up in the manifest, but the
        # type of the plan is the type of the run) and writing "gemella_di:
        # cpu_impulso_nodo_vero" there would say that the run is the twin of
        # itself. Where the plan comes from is already said by sorteggi_ereditati_da.
        if plan.get("tipo") and o.coppia:
            proto["gemella_di"] = plan["tipo"]
    if "modo_posizione" not in proto:
        proto["modo_posizione"] = "fisso"
        # From the adversarial acceptance test: the sentence tells a plan
        # that was passed and could not be read from no plan at all. A single
        # "no plan passed" would blame the wrong cause in the only case in
        # which something broke, and whoever read the manifest would look for a
        # missing option in run_block.sh instead of an unreadable file
        # next to the run.
        proto.setdefault(
            "posizione_spenta_perche",
            (f"il piano della gemella a sonda e' stato passato con "
             f"--protocollo-file ma NON si e' potuto leggere "
             f"({proto.get('piano_gemella_illeggibile')}): attesa, durata e "
             f"coda di questa registrazione NON sono appaiate a nessuna altra "
             f"run e il confronto a bracci gemelli non regge"
             if requested else
             "nessun piano della gemella a sonda passato con --protocollo-file: "
             "attesa, durata e coda di questa registrazione NON sono appaiate "
             "a nessuna altra run e il confronto a bracci gemelli non regge"))
    proto["braccio"] = o.braccio
    proto["coppia"] = o.coppia
    proto["sorteggi_ereditati_da"] = origin or None
    # The field that makes filterable in one line the only thing that matters to whoever
    # assembles the paired table: this row really has a twin with the
    # same three draws, or not.
    proto["appaiata"] = bool(origin) and bool(o.coppia)
    proto["chiavi_di_sonda_omesse"] = (
        "anticipo_s, node_baseline_s, baseline_jitter_*, baseline_totale_s e "
        "post_run_s descrivono la vita di una sonda e in questo braccio non "
        "hanno referente: il bersaglio e' un nodo dello stack, non nasce con "
        "la registrazione e non lo spegne nessuno")
    proto["attesa_dormita_da"] = (
        "run_block.sh, prima di lanciare il degradatore. Nel braccio a sonda "
        "l'attesa e' il riscaldamento della sonda e la dorme l'iniettore: la "
        "posizione dell'onset dentro la registrazione e' la stessa, cambia "
        "solo chi tiene il cronometro")
    proto["oracolo_di_presenza"] = NO_PRESENCE_ORACLE
    return proto


def _record(o: argparse.Namespace, code: int, start_ns: int, end_ns: int,
            target: dict | None, mech: Mechanism | None, degradation: dict) -> dict:
    """Record in the same format the pipeline already reads.

    The keys that build_dataset.anomaly_range_seconds and the labeller actually consume
    are anomaly_type, start_ns, end_ns, duration_seconds, return_code and
    target.process_name: they all sit at the top level and with the same name.
    The rest lives in "degrado", which old readers ignore without noticing.
    The exception is "protocollo", which old readers ignore but build_dataset
    looks at: see the comment above record_protocol.
    """
    anomaly_type = o.tipo_anomalia or f"nodo_vero_{o.meccanismo}"
    return {
        "anomaly_type": anomaly_type,
        "protocollo": record_protocol(o),
        "command": (f"degrada_nodo_vero --nodo {o.nodo} --meccanismo {o.meccanismo} "
                    f"--durata-s {o.durata_s}"
                    + (f" [{mech.effective}]" if mech else "")),
        "start_ns": start_ns,
        "end_ns": end_ns,
        "duration_seconds": (end_ns - start_ns) / 1e9,
        "start_iso": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(start_ns / 1e9)),
        "end_iso": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(end_ns / 1e9)),
        "target": target,
        "return_code": code,
        "stdout_tail": degradation.get("efficacia", {}).get("criterio", "")
                       or degradation.get("errore", ""),
        "stderr_tail": "" if code == 0 else json.dumps(
            {k: degradation.get(k) for k in ("errore", "ripieghi_tentati") if degradation.get(k)}),
        "degrado": degradation,
        "note": ("start_ns/end_ns delimitano SOLO il degrado. return_code diverso da zero "
                 "significa che il controllo di efficacia ha bocciato l'iniezione: a valle "
                 "build_dataset la tratta da sola come controllo sham, non come positivo."),
    }


def write_log(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"anomalies": [record]}, indent=2))


def inject(**kwargs) -> dict:
    """Programmatic entry point, same convention as the other injection modules."""
    o = _parser().parse_args([])
    for k, v in kwargs.items():
        setattr(o, k, v)
    record = degrade(o)
    if getattr(o, "log_file", None):
        write_log(Path(o.log_file), record)
    return record


# ── Helper processes (competitor, allocator, guardian) ──────────────────────


def _run_competitor(core: int, duty_file: Path, end_ns: int, parent_pid: int) -> int:
    """Burns a fraction of a core, read at every round from the duty cycle file.

    It switches itself off at the deadline or when the parent disappears: it is the third
    safety net, after the parent's finally and the guardian.
    """
    try:
        os.sched_setaffinity(0, {core})
    except OSError:
        pass
    slice_s = 0.05
    while time.time_ns() < end_ns and _alive(parent_pid):
        try:
            duty = float(duty_file.read_text().strip() or 0.0)
        except (OSError, ValueError):
            duty = 0.0
        duty = max(0.0, min(1.0, duty))
        if duty <= 0.0:
            time.sleep(slice_s)
            continue
        until = time.monotonic() + slice_s * duty
        while time.monotonic() < until:
            sum(i * i for i in range(2000))
        if duty < 1.0:
            time.sleep(slice_s * (1.0 - duty))
    return 0


def _run_allocator(duty_file: Path, end_ns: int, parent_pid: int) -> int:
    blocks: list[bytearray] = []
    mb = 0
    while time.time_ns() < end_ns and _alive(parent_pid):
        try:
            wanted = int(duty_file.read_text().strip() or 0)
        except (OSError, ValueError):
            wanted = 0
        while mb < wanted:
            try:
                b = bytearray(1024 * 1024)
                b[::4096] = b"x" * len(b[::4096])
                blocks.append(b)
                mb += 1
            except MemoryError:
                break
        while mb > wanted and blocks:
            blocks.pop()
            mb -= 1
        time.sleep(0.5)
    return 0



# ── CLI ─────────────────────────────────────────────────────────────────────
#
# Flag names, their argparse destinations (o.nodo, o.meccanismo, ...) and the
# mechanism names are the command-line interface used by robot/run_block.sh and
# by inject(**kwargs): they stay as they are.


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--nodo", default="/talker",
                   help="name of the ROS node to degrade, for example /move_group")
    p.add_argument("--pid", type=int, default=None,
                   help="bypasses the name resolution and uses this pid")
    p.add_argument("--mappa-nodi", default=None,
                   help="the collector's node_pid_map.json: it is the most reliable match")
    p.add_argument("--meccanismo", choices=MECHANISMS, default="fame_cpu")
    p.add_argument("--durata-s", type=float, default=300.0)
    p.add_argument("--tipo-anomalia", default=None,
                   help="name to write into anomaly_type (default nodo_vero_<meccanismo>)")
    p.add_argument("--log-file", default=None, help="where to write anomaly_log.json")

    g = p.add_argument_group("ramp")
    g.add_argument("--rampa-per-minuto", type=float, default=3.0,
                   help="percentage points per minute, like the cpu_creep dummy node")
    g.add_argument("--intensita-iniziale", type=float, default=0.0)
    g.add_argument("--intensita-massima", type=float, default=100.0)
    g.add_argument("--intensita-fissa", type=float, default=None,
                   help="no ramp: constant intensity")
    g.add_argument("--passo-rampa-s", type=float, default=10.0,
                   help="how often the ramp moves (10 s = one collector window)")

    g = p.add_argument_group("CPU starvation")
    g.add_argument("--periodo-cgroup-us", type=int, default=100000)
    g.add_argument("--quota-minima-frac", type=float, default=0.02)
    g.add_argument("--fame-base-cpu-frac", type=float, default=None,
                   help="fraction of a core the quota starts from (default: measured)")
    g.add_argument("--core-concorrenza", type=int, default=2,
                   help="how many cores to leave to the target in the competitors fallback")
    g.add_argument("--niente-restrizione-affinita", action="store_true")
    g.add_argument("--strozzature-al-s-minime", type=float, default=1.0,
                   help="floor of the efficacy check: below this rate of "
                        "throttlings per second the quota is declared NOT biting. "
                        "Without a floor one throttling in the whole injection was enough, and an "
                        "idle target passed for a positive (measured on 2026-08-16: "
                        "0.075/s on a node at 0.0%% CPU against 10/s of a real injection)")

    g = p.add_argument_group("freezes")
    g.add_argument("--stop-ms", type=float, default=200.0)
    g.add_argument("--periodo-ms", type=float, default=1000.0)

    g = p.add_argument_group("memory pressure")
    g.add_argument("--frazione-memoria", type=float, default=0.7,
                   help="memory.high ceiling at the end of the ramp, as a fraction of the initial RSS")
    g.add_argument("--consenti-pressione-globale", action="store_true")
    g.add_argument("--memoria-globale-mb", type=int, default=2000)

    g = p.add_argument_group("priority")
    g.add_argument("--nice-bersaglio", type=int, default=19)
    g.add_argument("--sched-idle", action=argparse.BooleanOptionalAction, default=True,
                   help="besides nice, puts the threads in SCHED_IDLE "
                        "(--no-sched-idle for nice only)")
    g.add_argument("--con-concorrenza", action="store_true",
                   help="also switches on competition on the cores: without contention the "
                        "demotion does not bite")

    g = p.add_argument_group("message delay")
    g.add_argument("--interfaccia", default="lo")
    g.add_argument("--ritardo-ms", type=float, default=50.0)
    g.add_argument("--ritardo-jitter-ms", type=float, default=10.0)
    g.add_argument("--perdita-pct", type=float, default=0.0,
                   help="percentage of the target's packets that netem DROPS, besides "
                        "delaying them. Needed for the twin of corr_broken_link: the dummy node "
                        "delays nothing, it ROUTES 42%% of the messages to the consumer "
                        "(route_frac) and throws away the rest, that is it removes 58%%. A constant "
                        "delay shifts the packets and does not change a count per "
                        "10 s window: measured in the container on 2026-08-16, 2403 "
                        "delayed packets and consumer steady at 20 msg/s, unchanged. "
                        "With --perdita-pct 58 the same consumer went down to 12 msg/s")
    g.add_argument("--max-porte", type=int, default=16)

    g = p.add_argument_group("lifecycle")
    g.add_argument("--ciclo-topic", default=None,
                   help="witness topic on which the node's silence is measured. Without "
                        "this option the first published topic read from "
                        "`ros2 node info` is taken, excluding /rosout, /parameter_events and "
                        "transition_event")
    g.add_argument("--ciclo-finestra-topic-s", type=float, default=4.0,
                   help="for how many seconds the witness topic's messages are counted, before "
                        "(clean phase) and right after the deactivation")
    g.add_argument("--ciclo-silenzio-frac", type=float, default=0.10,
                   help="the topic is declared silent if under degradation it carries less than this "
                        "fraction of the clean flow. Above it, the state says inactive but the "
                        "node publishes anyway and the injection did NOT bite")
    g.add_argument("--ciclo-attesa-stato-s", type=float, default=2.0,
                   help="within how long the state must turn out inactive, counted from when "
                        "the deactivation command returned. One complete read is always "
                        "granted: if the state is inactive but the answer "
                        "arrived late, the injection bites and the log marks "
                        "attesa_oltre_il_limite")
    g.add_argument("--ciclo-attesa-testimone-s", type=float, default=1.5,
                   help="how long to wait for the transition_event listener to have "
                        "discovered the publisher, before deactivating. Too little and the "
                        "witness does not see the transition we are about to cause")
    g.add_argument("--ciclo-timeout-s", type=float, default=15.0,
                   help="maximum time for every single ros2cli command")
    g.add_argument("--niente-testimone-transizioni", action="store_true",
                   help="does not listen to <node>/transition_event. To be used only if listening "
                        "disturbs: it is the only ground truth of this mechanism that "
                        "does not come from the degrader itself")

    g = p.add_argument_group("efficacy")
    g.add_argument("--secondi-riferimento", type=float, default=10.0)
    g.add_argument("--frazione-misura", type=float, default=0.7,
                   help="at which point of the degradation the effect is measured")

    g = p.add_argument_group("safety")
    g.add_argument("--conferma-robot-fisico", action="store_true")
    g.add_argument("--consenti-bersaglio-vietato", action="store_true")
    g.add_argument("--niente-guardiano", action="store_true")

    g = p.add_argument_group("twin arms")
    g.add_argument("--braccio", choices=["sonda", "nodo_vero"], default="nodo_vero")
    g.add_argument("--coppia", default=None,
                   help="identifier of the twin pair, for the paired analysis")
    g.add_argument("--protocollo-file", default=None,
                   help="the plan of the dummy node twin, as printed by "
                        "'anomaly_injector.py --piano-json'. The three "
                        "position draws (wait, duration, tail) with their seeds are inherited from here, "
                        "which is what makes the two rows paired. It ends up in the "
                        "'protocollo' field of the log, which build_dataset copies into the manifest.")

    g = p.add_argument_group("negative control")
    g.add_argument("--finta", action="store_true",
                   help="SHAM RECORDING: does everything (finds the target, the "
                        "safety checks, the two efficacy measures, the "
                        "drawn duration, the restore) and does NOT touch the "
                        "target. It always exits 3, so build_dataset cannot "
                        "give it a ground truth; in the log "
                        "degrado.finta is true.")

    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--ripristina-orfani", action="store_true")

    # Internal subprocesses: not to be called by hand.
    p.add_argument("--guardiano", default=None, help=argparse.SUPPRESS)
    p.add_argument("--concorrente", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--allocatore", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--core", type=int, default=0, help=argparse.SUPPRESS)
    p.add_argument("--file-duty", default=None, help=argparse.SUPPRESS)
    p.add_argument("--fine-ns", type=int, default=0, help=argparse.SUPPRESS)
    p.add_argument("--pid-padre", type=int, default=0, help=argparse.SUPPRESS)
    return p


def main(argv: list[str] | None = None) -> int:
    o = _parser().parse_args(argv)

    if o.guardiano:
        return _guardian(Path(o.guardiano), o.pid_padre)
    if o.concorrente:
        return _run_competitor(o.core, Path(o.file_duty), o.fine_ns, o.pid_padre)
    if o.allocatore:
        return _run_allocator(Path(o.file_duty), o.fine_ns, o.pid_padre)
    if o.ripristina_orfani:
        outcomes = restore_orphans()
        print(json.dumps(outcomes, indent=2))
        return 0

    # The dry run output is read by robot/run_block.sh: a refusal line must contain
    # "RIFIUTO" (grep -i) and the UDP line must match *"porte UDP"*NESSUNA* when the
    # target has no UDP port. Those words stay in Italian.
    if o.dry_run:
        pid, match = ((o.pid, "pid_esplicito") if o.pid
                      else find_node_pid(o.nodo, Path(o.mappa_nodi) if o.mappa_nodi
                                         else None))
        sim, clue = in_simulation()
        print("DRY RUN, nothing is touched")
        print(f"  node               {o.nodo}")
        print(f"  pid                {pid} (match {match})")
        print(f"  command line       {_cmdline(pid)[:120] if pid else '-'}")
        print(f"  environment        {'simulation' if sim else 'NOT simulation'}: {clue}")
        print(f"  mechanism          {o.meccanismo}, chain "
              + (f"{[c.__name__ for c in CHAIN[o.meccanismo]]}" if not o.finta else
                 "['Sham']  <-- SHAM RECORDING: the target is not "
                 "touched, it will exit 3 and will never be a positive"))
        end = ramp_intensity(o.durata_s, o.rampa_per_minuto, o.intensita_iniziale,
                             o.intensita_massima, o.intensita_fissa)
        print(f"  ramp               +{o.rampa_per_minuto}/min from {o.intensita_iniziale} "
              f"to {end:.1f} in {o.durata_s:.0f}s, step {o.passo_rampa_s}s")
        print(f"  efficacy           reference {o.secondi_riferimento}s before, measure at "
              f"{o.frazione_misura * 100:.0f}% of the degradation")
        proto = record_protocol(o)
        print(f"  twins              arm {o.braccio}, pair {o.coppia}, "
              f"twin of {proto.get('gemella_di', '-')}")
        print(f"  position           mode {proto['modo_posizione']}, wait "
              f"{proto.get('attesa_s', '-')}s, duration {proto.get('durata_degrado_s', '-')}s, "
              f"tail {proto.get('coda_s', '-')}s"
              + (f", target {proto['bersaglio_nodo']} (seed "
                 f"{proto.get('bersaglio_seme')}, among "
                 f"{len(proto.get('bersaglio_candidati') or [])})"
                 if proto.get("bersaglio_nodo") else "")
              + (f"  [{proto['posizione_spenta_perche']}]"
                 if proto.get("posizione_spenta_perche") else ""))
        # netem bites only if the target's DDS really goes through the loopback.
        # Knowing it HERE, in the preflight, is the difference between discarding the type before
        # the block and finding it out after the recording with an rc=3 and half an hour of
        # machine time thrown away: with a shared memory transport the ports are zero.
        if o.meccanismo == "ritardo_messaggi" and pid:
            ports = process_udp_ports(pid)
            print(f"  porte UDP          {ports[:o.max_porte] or 'NESSUNA'}"
                  + ("" if ports else "  <-- netem would not bite: shared memory "
                                      "transport, it would fall back on micro "
                                      "freezes, which are something else"))
            print(f"  delay shape        {o.ritardo_ms}ms +/- {o.ritardo_jitter_ms}ms, "
                  f"loss {o.perdita_pct}%"
                  + ("" if o.perdita_pct > 0 else
                     "  <-- delay ONLY: it shifts the packets, does not remove them, so "
                     "it does not change a count per 10 s window. As the twin of "
                     "corr_broken_link (route_frac 0.42, that is 58% fewer "
                     "messages) --perdita-pct 58 is needed"))
        # The lifecycle preflight lives HERE and not only inside prepare():
        # run_block.sh launches the dry run before the block, and knowing that the
        # target is not managed costs ten seconds now against a session
        # later. The clean flow is measured too, because a zero baseline is a
        # channel that would light up only on the label.
        if o.meccanismo == "ciclo_di_vita" and pid:
            # ros2cli first of all: without it, every following question comes back empty
            # and the dry run would say "it is not a LifecycleNode" blaming the
            # wrong cause, which is the error fixed for the unreadable twin
            # plan.
            if subprocess.run(["which", "ros2"], capture_output=True).returncode != 0:
                print("  RIFIUTO            ros2 is not in the PATH: without the ROS environment "
                      "sourced not even the target's state can be read. It does not "
                      "mean the node is not managed: it could not be asked")
                return 2
            v = check_managed_node(o.nodo, o.ciclo_timeout_s)
            print(f"  lifecycle          managed={v['gestito']} "
                  f"(list={v['in_elenco_lifecycle']}, get_state={v['servizio_get_state']}, "
                  f"change_state={v['servizio_change_state']}), state={v['stato']}")
            if not v["gestito"]:
                print(f"  RIFIUTO            {o.nodo} is not a LifecycleNode: "
                      f"`deactivate` does not exist on this node. Managed nodes seen: "
                      f"{v['nodi_gestiti_visti'] or 'none'}")
                return 2
            if v["stato"] != ACTIVE:
                print(f"  RIFIUTO            {o.nodo} is in state '{v['stato']}', not "
                      f"'{ACTIVE}': from there the deactivate transition is not available "
                      f"and there is no flow to stop")
                return 2
            topic = o.ciclo_topic or (v["topic_candidati"][0] if v["topic_candidati"]
                                      else None)
            if not topic:
                print(f"  RIFIUTO            {o.nodo} publishes no work topic "
                      f"({v['topic_pubblicati'] or 'none'}): without a witness topic the "
                      f"silence cannot be measured, pass --ciclo-topic")
                return 2
            base = count_messages(topic, o.ciclo_finestra_topic_s)
            if base["messaggi"] == 0:
                base = count_messages(topic, o.ciclo_finestra_topic_s, qos="best_effort")
            print(f"  witness topic      {topic}: {base['messaggi']} messages in "
                  f"{base['finestra_s']}s ({base['hz']} Hz, qos "
                  f"{base['qos'] or 'default'})")
            if base["messaggi"] == 0:
                print(f"  RIFIUTO            the witness topic {topic} carries nothing "
                      f"in the CLEAN phase: a zero baseline does not tell the fault from a "
                      f"node that was already silent and is a channel that lights up only "
                      f"on the label")
                return 2
            print(f"  ground truth       {o.nodo}/transition_event  <-- it is an ORACLE: "
                  f"it serves to verify the label, it must NEVER be given to a detector")

        if o.protocollo_file and proto.get("piano_gemella_illeggibile"):
            # The plan is there but cannot be read: the twin would be recorded
            # anyway, would exit 0 and would enter the dataset as a NON paired
            # positive. The only reason this recording exists is
            # the paired comparison, so the dry run must reject it
            # here, not leave it to be discovered later in the manifest.
            print(f"  RIFIUTO            unreadable twin plan: "
                  f"{proto['piano_gemella_illeggibile']}")
            return 2
        reason = diverging_target(o, proto)
        if reason:
            # Same code as the real launch, so the preflight rejects it.
            print(f"  RIFIUTO            {reason}")
            return 2
        if pid is None and o.meccanismo != "ciclo_di_vita":
            # Without a target it does not exit 0, not even in the dry run: a
            # dry run that reassured would start the block only to discover the
            # absence at the real launch, with the recording already open. Same code as the real
            # launch (6), so the preflight of run_block.sh can trust it.
            print("  RIFIUTO            no process found for this node")
            return 6
        if pid is None:
            print("  no PID             ciclo_di_vita goes ahead: it acts on the contract, "
                  "not on the process. The cpu/rss/threads-still check is not done.")
        if pid:
            # The checks are made with the REAL switches of the command line, not
            # with conferma_robot_fisico=True by default: a dry run that hides
            # the refusal that will come later is useless, or rather wrongly reassuring.
            # This way instead, on the physical robot and without --conferma-robot-fisico, the
            # dry run says BEFORE that the switch is missing.
            try:
                print(f"  checks             "
                      f"{check_target(o.nodo, pid, conferma_robot_fisico=o.conferma_robot_fisico, consenti_vietato=o.consenti_bersaglio_vietato)}")
            except SafetyRefusal as e:
                print(f"  RIFIUTO            {e}")
                return 2
        return 0

    try:
        record = degrade(o)
    except SafetyRefusal as e:
        print(f"[degrader] SAFETY REFUSAL: {e}", file=sys.stderr)
        return 2

    if o.log_file:
        write_log(Path(o.log_file), record)
        print(f"[degrader] log: {o.log_file}", file=sys.stderr)
    else:
        print(json.dumps(record, indent=2))

    # The outcome line is the first thing whoever runs the campaign reads: when no
    # mechanism started it must say WHY, not print three Nones in a row.
    d = record.get("degrado", {})
    if d.get("errore"):
        print(f"[degrader] outcome rc={record['return_code']}: {d['errore']}",
              file=sys.stderr)
        for r in d.get("ripieghi_tentati") or []:
            print(f"[degrader]   discarded mode: {r}", file=sys.stderr)
    else:
        print(f"[degrader] outcome rc={record['return_code']} "
              f"mechanism={d.get('meccanismo_effettivo')} "
              f"efficacy={d.get('efficacia', {}).get('esito')}: "
              f"{d.get('efficacia', {}).get('criterio')}", file=sys.stderr)
    return int(record["return_code"])


if __name__ == "__main__":
    sys.exit(main())
