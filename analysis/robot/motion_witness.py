#!/usr/bin/env python3
"""
motion_witness.py - says whether the robot really moves, by watching /joint_states.

##############################################################################
# WHY IT EXISTS
##############################################################################
Block 23 of campaign 2 on the TIAGo Pro was excluded by hand:
the emergency stop was released, the orchestrator published the commands to
the head and the gripper for an hour and a half and the robot did not move a
joint. No tool said so, because the orchestrator checks that the topics exist
in the graph (preflight, code 4) but not that the robot EXECUTES: a publish on
/head_controller/joint_trajectory succeeds even with the motors off.

This file is the motion witness: it subscribes to /joint_states, samples for a
declared time the positions of the joints the background commands and
measures the excursion (maximum minus minimum). If all the requested joints
move beyond the threshold the verdict is si_muove; if at least one stays still
it is fermo; if it cannot measure (no message, joint missing) it is errore,
which is NOT fermo: a robot not measured is not a still robot.

run_block.sh uses it (a) in the head baseline of the block, 60-90 s after the
background, to stop BEFORE burning a power-on; (b) in every run with a fault,
one measurement after the start of the background and one in the tail, in
<run>/movimento.json and in INDICE.tsv. The contract with run_block.sh is the
exit code plus the JSON, nothing else.

##############################################################################
# THE NODE IS NOT A NODE OF THE STACK
##############################################################################
It is called collector_testimone_movimento, with the prefix collector_ of the
collector's service nodes (collector_graph_snapshot, collector_osservatore_pub
in collector/src/ros2_collector/). The prefix matters twice:

  1. rclpy_tracing (tools/rclpy_tracing/rclpy_tracing.py, _node_entry) skips
     the nodes whose name starts with one of the skip_node_prefix, and the
     default like the Pro's flag file (~/.rclpy_tracing_on,
     skip_node_prefix=collector_,_ros2cli) contains collector_: the motion witness
     emits no tracepoint.
  2. identity_lane.py in the analysis package classifies /collector_* as
     "infrastructure" (birth expected by construction), so the appearance of
     the node in the graph halfway through a run is not a lifecycle event to
     triage.

The collector excludes no node by prefix (node_filter: all in config.yaml):
the motion witness appears in `ros2 node list` while it lives and the discovery tries
to give it a PID by looking for "collector_testimone_movimento" in the command
line of the processes (discovery._find_node_pid). It does not find it, because
the file is called motion_witness.py and the node name is not an argument: one
"Could not find PID" warning per cycle, as for the other nodes without a PID,
and no row in the CSV (rows are born from a PID or from a trace event, and here
there is neither). This is why the name of the NODE and that of the FILE must
stay different.

RCLPY_TRACING=0: the rclpy_tracing .pth runs when the interpreter starts,
before this file, and decides there whether to arm the finder. Exporting the
variable in main would be too late. That is why, if RCLPY_TRACING=0 is not
already in the environment, the script relaunches itself ONCE with the
variable set (os.execv, before any import of rclpy): this way the gate is
closed by construction and the prefix is the second belt, not the first.

##############################################################################
# THE THRESHOLDS, WHERE THEY COME FROM
##############################################################################
The background of the fault runs (anomaly_run_constant.yaml on the Pro,
anomaly_run_constant_tiago.yaml on the TIAGo) commands the head at +-0.4 rad
on the pan and +-0.25 rad on the tilt every 4 s, so expected excursions of 0.8
and 0.5 rad; the gripper between 0.010 and 0.060 m on the Pro (travel 0.07) and
between 0.010 and 0.040 m on the TIAGo (travel 0.045), expected excursions of
0.05 and 0.03 m every 6 s.

    THRESHOLD_RAD = 0.05   a tenth of the smallest expected excursion of the
                           head (0.5 rad on the tilt); the encoder noise with
                           the robot still is below a thousandth of a radian,
                           and in simulation it is zero to six decimals
                           (simulation container, 963 samples in
                           30 s with the robot still: excursion 0.000000 on all
                           three joints; with the background on 0.799891,
                           0.499932 and 0.030)
    THRESHOLD_M   = 0.01   a third of the smallest expected excursion of the
                           gripper (0.03 m on the TIAGo), a fifth of the Pro's

The prismatic joints are recognised by name (finger, gripper, torso_lift):
for them the threshold is in metres. Whoever wants another threshold for a
joint writes it next to the name:
--giunti head_1_joint:0.2,gripper_left_finger_joint:0.005

With 60 s of measurement the head does 15 cycles and the gripper 10: the
minimum sensible window is one full cycle plus the travel time, that is 7 s
for the head. Below 10 s the motion witness warns but measures anyway.

##############################################################################
# USAGE
##############################################################################
    python3 motion_witness.py --durata-s 60 \\
        --giunti head_1_joint,head_2_joint,gripper_left_finger_joint \\
        --soglia-rad 0.05 --out <run>/movimento.json
    python3 motion_witness.py --durata-s 30 --giunti head_1_joint \\
        --topic /joint_states --domain 38 --out /tmp/mov.json

Exit codes: 0 si_muove, 3 fermo, 2 errore (no message, joint missing from
/joint_states, rclpy not importable, interrupted). The JSON (its keys and
values, the "motivo" texts included, are kept as they always were):

    {"verdetto": "si_muove"|"fermo"|"errore", "motivo": "...",
     "nodo": "collector_testimone_movimento", "topic": "/joint_states",
     "durata_s": 60, "durata_effettiva_s": 60.1, "messaggi": 2987,
     "t_inizio": "...", "t_fine": "...", "t_inizio_ns": ..., "t_fine_ns": ...,
     "giunti": {"head_1_joint": {"min": -0.40, "max": 0.40,
                                 "escursione": 0.80, "campioni": 2987,
                                 "soglia": 0.05, "unita": "rad",
                                 "si_muove": true}, ...},
     "giunti_fermi": [], "giunti_assenti": [], "regola": "tutti"|"almeno_uno"}
"""

from __future__ import annotations

import os
import sys

# ── rclpy_tracing gate, BEFORE any import of rclpy (see the header) ──
# Only when run as a script: importing the module must not re-exec the
# interpreter.
if __name__ == "__main__" and os.environ.get("RCLPY_TRACING") != "0":
    os.environ["RCLPY_TRACING"] = "0"
    try:
        os.execv(sys.executable, [sys.executable] + sys.argv)
    except OSError:
        # Without the relaunch we go on anyway: the belt of the collector_
        # prefix inside rclpy_tracing remains, and it is declared in the JSON.
        os.environ["TESTIMONE_SENZA_RILANCIO"] = "1"

import argparse
import json
import signal
import time
from datetime import datetime, timezone
from pathlib import Path

VERSION = "1.0.0"
THRESHOLDS_DATE = "2026-09-16"
NODE_NAME = "collector_testimone_movimento"
DEFAULT_TOPIC = "/joint_states"
THRESHOLD_RAD = 0.05
THRESHOLD_M = 0.01
MIN_SENSIBLE_DURATION_S = 10.0
# Prismatic joints of the TIAGo (Pro and TIAGo): their excursion is in metres.
PRISMATIC_HINTS = ("finger", "gripper", "torso_lift")

RC_MOVES = 0
RC_ERROR = 2
RC_STILL = 3


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def is_prismatic(name: str) -> bool:
    n = name.lower()
    return any(k in n for k in PRISMATIC_HINTS)


def parse_joints(text: str, threshold_rad: float, threshold_m: float) -> dict:
    """"a,b:0.2,c" -> {a: threshold_a, b: 0.2, c: threshold_c}. Order kept."""
    out = {}
    for piece in (p.strip() for p in text.split(",")):
        if not piece:
            continue
        name, _, threshold = piece.partition(":")
        name = name.strip()
        if threshold.strip():
            out[name] = float(threshold)
        else:
            out[name] = threshold_m if is_prismatic(name) else threshold_rad
    return out


class Counter:
    """Minimum, maximum and number of samples per joint. Pure, without rclpy."""

    def __init__(self, joints: dict):
        self.thresholds = dict(joints)
        self.min = {g: None for g in joints}
        self.max = {g: None for g in joints}
        self.samples = {g: 0 for g in joints}
        self.messages = 0
        self.t_first_ns = None
        self.t_last_ns = None

    def update(self, names, positions):
        self.messages += 1
        now = time.time_ns()
        if self.t_first_ns is None:
            self.t_first_ns = now
        self.t_last_ns = now
        # /joint_states can arrive in several partial messages (one broadcaster
        # per group of joints): only what is in THIS message is looked at.
        for name, pos in zip(names, positions):
            if name not in self.thresholds:
                continue
            v = float(pos)
            if v != v:          # NaN: a joint without a reading is not a sample
                continue
            if self.min[name] is None or v < self.min[name]:
                self.min[name] = v
            if self.max[name] is None or v > self.max[name]:
                self.max[name] = v
            self.samples[name] += 1

    def outcome(self, rule: str) -> dict:
        joints = {}
        still, missing = [], []
        for name, threshold in self.thresholds.items():
            n = self.samples[name]
            if n == 0:
                missing.append(name)
                joints[name] = {"min": None, "max": None, "escursione": None,
                                "campioni": 0, "soglia": threshold,
                                "unita": "m" if is_prismatic(name) else "rad",
                                "si_muove": None}
                continue
            exc = self.max[name] - self.min[name]
            moves = exc >= threshold
            if not moves:
                still.append(name)
            joints[name] = {"min": round(self.min[name], 6),
                            "max": round(self.max[name], 6),
                            "escursione": round(exc, 6), "campioni": n,
                            "soglia": threshold,
                            "unita": "m" if is_prismatic(name) else "rad",
                            "si_muove": moves}
        if self.messages == 0:
            verdict, reason = "errore", "nessun messaggio ricevuto sul topic"
        elif missing:
            verdict = "errore"
            reason = ("giunti mai visti in %d messaggi: %s"
                      % (self.messages, ", ".join(missing)))
        else:
            moving = [g for g in self.thresholds if g not in still]
            if rule == "almeno_uno":
                ok = bool(moving)
            else:
                ok = not still
            if ok:
                verdict = "si_muove"
                reason = "escursione oltre soglia su " + ", ".join(
                    "%s (%.3f %s)" % (g, joints[g]["escursione"], joints[g]["unita"])
                    for g in moving)
            else:
                verdict = "fermo"
                reason = "escursione sotto soglia su " + ", ".join(
                    "%s (%.4f %s, soglia %.3f)" % (g, joints[g]["escursione"],
                                                   joints[g]["unita"], joints[g]["soglia"])
                    for g in still)
        return {"verdetto": verdict, "motivo": reason, "giunti": joints,
                "giunti_fermi": still, "giunti_assenti": missing,
                "messaggi": self.messages,
                "t_primo_msg_ns": self.t_first_ns, "t_ultimo_msg_ns": self.t_last_ns,
                "regola": rule}


def write(path, outcome):
    if not path:
        return
    p = Path(path)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(outcome, indent=2, ensure_ascii=False) + "\n")
    except OSError as exc:
        print("motion witness: cannot write %s: %s" % (p, exc), file=sys.stderr)


def exit_code(verdict: str) -> int:
    return {"si_muove": RC_MOVES, "fermo": RC_STILL}.get(verdict, RC_ERROR)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="motion_witness.py",
        description="Motion witness: measures the excursion of the joints on "
                    "/joint_states and says whether the robot really moves.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Exit codes: 0 si_muove, 3 fermo, 2 errore.")
    p.add_argument("--durata-s", type=float, default=60.0, dest="durata_s",
                   help="how long to sample, in seconds (default 60)")
    p.add_argument("--giunti", default="head_1_joint,head_2_joint",
                   help="joints to watch, comma separated, with an optional own "
                        "threshold name:threshold (default head_1_joint,head_2_joint)")
    p.add_argument("--soglia-rad", type=float, default=THRESHOLD_RAD, dest="soglia_rad",
                   help="minimum excursion to say that a revolute joint moves "
                        "(default %g rad, see the header)" % THRESHOLD_RAD)
    p.add_argument("--soglia-m", type=float, default=THRESHOLD_M, dest="soglia_m",
                   help="same for the prismatic joints, finger/gripper/torso_lift "
                        "(default %g m)" % THRESHOLD_M)
    p.add_argument("--topic", default=DEFAULT_TOPIC,
                   help="sensor_msgs/JointState topic (default %s)" % DEFAULT_TOPIC)
    p.add_argument("--domain", type=int, default=None,
                   help="ROS_DOMAIN_ID; if missing the environment's applies")
    p.add_argument("--basta-uno", action="store_true", dest="basta_uno",
                   help="si_muove if AT LEAST ONE joint moves (default: all)")
    p.add_argument("--out", default=None,
                   help="where to write the JSON (default: screen only)")
    p.add_argument("--silenzioso", action="store_true",
                   help="no progress line, only the verdict")
    args = p.parse_args(argv)

    rule = "almeno_uno" if args.basta_uno else "tutti"
    joints = parse_joints(args.giunti, args.soglia_rad, args.soglia_m)
    base = {
        "versione_testimone": VERSION, "data_soglie": THRESHOLDS_DATE,
        "nodo": NODE_NAME, "topic": args.topic, "durata_s": args.durata_s,
        "soglia_rad": args.soglia_rad, "soglia_m": args.soglia_m,
        # True if the rclpy_tracing .pth saw RCLPY_TRACING=0 at start-up
        # (variable already in the environment, or successful relaunch). False
        # only if os.execv failed: then the belt of the collector_ prefix remains.
        "rclpy_tracing_chiuso_all_avvio": os.environ.get("TESTIMONE_SENZA_RILANCIO") != "1",
        "t_inizio": now_iso(), "t_inizio_ns": time.time_ns(),
        "pid": os.getpid(),
    }
    if not joints:
        outcome = dict(base, verdetto="errore", motivo="nessun giunto richiesto",
                       giunti={}, giunti_fermi=[], giunti_assenti=[], messaggi=0,
                       regola=rule, t_fine=now_iso(), t_fine_ns=time.time_ns())
        write(args.out, outcome)
        print("motion witness: error, no joint requested", file=sys.stderr)
        return RC_ERROR
    if args.durata_s < MIN_SENSIBLE_DURATION_S and not args.silenzioso:
        print("motion witness: %.0f s are less than one full cycle of the background (head 4 s "
              "plus 3 s of travel): the measurement is worth little" % args.durata_s,
              file=sys.stderr)

    if args.domain is not None:
        # Before importing rclpy: rmw reads ROS_DOMAIN_ID when the context is initialised.
        os.environ["ROS_DOMAIN_ID"] = str(args.domain)
        base["domain"] = args.domain
    else:
        base["domain"] = os.environ.get("ROS_DOMAIN_ID")

    try:
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import (QoSProfile, ReliabilityPolicy, DurabilityPolicy,
                               HistoryPolicy)
        from sensor_msgs.msg import JointState
    except Exception as exc:                                    # noqa: BLE001
        outcome = dict(base, verdetto="errore",
                       motivo="rclpy o sensor_msgs non importabili: %s" % exc,
                       giunti={}, giunti_fermi=[], giunti_assenti=[], messaggi=0,
                       regola=rule, t_fine=now_iso(), t_fine_ns=time.time_ns())
        write(args.out, outcome)
        print("motion witness: error, %s" % outcome["motivo"], file=sys.stderr)
        return RC_ERROR

    # Direct proof, in the JSON, that the tracing module did not enter this
    # process: if the .pth had armed it, sys.modules would contain it.
    base["rclpy_tracing_nel_processo"] = "rclpy_tracing" in sys.modules

    counter = Counter(joints)
    interrupted = {"da": None}

    def on_signal(number, _frame):
        interrupted["da"] = number

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    node = None
    ctx = None
    executor = None
    try:
        # A context of its own, like the collector's observer (osservatore_pub.py):
        # and then the executor must be its own too, because rclpy.spin_once
        # uses the global one of the default context and fails with a node of
        # another context (tried in the simulation container).
        ctx = rclpy.Context()
        rclpy.init(context=ctx)
        node = rclpy.create_node(NODE_NAME, context=ctx)
        executor = SingleThreadedExecutor(context=ctx)
        executor.add_node(node)
        # Best effort and volatile: compatible with a reliable publisher (the
        # ros2_control joint_state_broadcaster) and never puts pressure on the
        # publisher. Depth 10 at 50-100 Hz and a spin every 0.2 s: some are lost,
        # that is accepted, the minimum and the maximum do not change.
        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                         durability=DurabilityPolicy.VOLATILE,
                         history=HistoryPolicy.KEEP_LAST, depth=10)
        node.create_subscription(
            JointState, args.topic,
            lambda m: counter.update(m.name, m.position), qos)

        t0 = time.monotonic()
        deadline = t0 + args.durata_s
        next_notice = t0 + 10.0
        while interrupted["da"] is None and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.2)
            if not args.silenzioso and time.monotonic() >= next_notice:
                next_notice += 10.0
                print("motion witness: %3.0f s, %d messages, %s" % (
                    time.monotonic() - t0, counter.messages,
                    " ".join("%s=%.3f" % (g, (counter.max[g] - counter.min[g]))
                             for g in joints if counter.samples[g])),
                      file=sys.stderr)
        effective_s = time.monotonic() - t0
    except Exception as exc:                                    # noqa: BLE001
        outcome = dict(base, verdetto="errore", motivo="rclpy: %s" % exc,
                       regola=rule, t_fine=now_iso(), t_fine_ns=time.time_ns())
        outcome.update({k: v for k, v in counter.outcome(rule).items()
                        if k not in ("verdetto", "motivo")})
        write(args.out, outcome)
        print("motion witness: error, %s" % outcome["motivo"], file=sys.stderr)
        return RC_ERROR
    finally:
        try:
            if executor is not None and node is not None:
                executor.remove_node(node)
            if executor is not None:
                executor.shutdown(timeout_sec=1.0)
            if node is not None:
                node.destroy_node()
            if ctx is not None and ctx.ok():
                rclpy.shutdown(context=ctx)
        except Exception:                                       # noqa: BLE001
            pass

    outcome = dict(base)
    outcome.update(counter.outcome(rule))
    outcome["durata_effettiva_s"] = round(effective_s, 2)
    outcome["t_fine"] = now_iso()
    outcome["t_fine_ns"] = time.time_ns()
    if interrupted["da"] is not None:
        # A cut measurement is not a measurement: whoever killed the motion witness
        # (SIGTERM of the block, Ctrl-C) must not read "fermo" from 3 seconds.
        outcome["interrotto_da_segnale"] = int(interrupted["da"])
        outcome["verdetto"] = "errore"
        outcome["motivo"] = "interrotto dal segnale %d dopo %.1f s (%s)" % (
            interrupted["da"], effective_s, outcome["motivo"])
    write(args.out, outcome)

    line = "motion witness: %s after %.1f s over %d messages: %s" % (
        outcome["verdetto"].upper(), effective_s, outcome["messaggi"], outcome["motivo"])
    print(line)
    return exit_code(outcome["verdetto"])


if __name__ == "__main__":
    sys.exit(main())
