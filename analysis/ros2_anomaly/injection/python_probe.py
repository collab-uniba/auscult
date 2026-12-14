#!/usr/bin/env python3
"""python_probe.py: an rclpy node that publishes at a declared rate, to prove
that the collector sees the Python nodes.

WHY IT EXISTS.
`ros2_tracing` instruments **rclcpp**. Python nodes use **rclpy**, which on
Humble has no tracepoints: for them the trace channel is SILENT upstream, and
not through our fault. For months the collector wrote **zero instead of "not
measured"** - 123,786 rows of fake zeros that all the downstream levels took
for real measurements. Since schema 2 those cells are EMPTY, and the chosen cure
is to observe **from the wire**: a collector node subscribes to the topics and
counts the publications, without touching the robot.

This dummy node serves to check that cure, and the check needs a GROUND TRUTH: the
dummy node knows how many times it published and writes it. The comparison between
its counter and the collector's `pub_count` is the measurement.

WHAT IS EXPECTED, and it must be written before measuring:
  pub_count  = present and EQUAL to the dummy node's counter (the observer counts from the wire)
  cb_count   = EMPTY, not zero  (rclpy is not instrumented: the channel is silent)
  cpu, rss, thread, ctx = present (they come from the operating system, not from the trace)
If `cb_count` came back ZERO instead of empty, the fix of schema 2 has
regressed and it is a serious defect: a fake zero passes for a measurement.

MODES.
  pulito        publishes at a constant rate with jitter. It is also the control.
  calo_ritmo    STEP: the publication rate drops by a declared fraction.
  creep_ritmo   SLOW DEGRADATION: the rate goes down slowly, below the per-window noise.
  scarta        breaks a CORRELATION: receives everything and republishes only a part,
                so cb and pub stop going together while each stays in its own
                band. It is the Python version of corr_publish_ratio.

RULE 4 OF THE PROTOCOL (oscillating base). The rate is never flat: it oscillates
with a triangular sweep in the CLEAN phase too. Without it, the channel would
light up exactly on the label and its shape alone would reveal when the fault
starts: a presence oracle, which has already cost a whole block.

CONSTRAINT 2 (downgrade). If the injection does not bite - the measured rate did
not really go down - the exit is **3**, never 0.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import signal
import sys
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from std_msgs.msg import Int64


def _rename(name: str) -> None:
    """Rename the process for the collector.

    setproctitle is NOT used, on purpose: it rewrites /proc/PID/cmdline, that
    is exactly where `pkill -f` of run_block.sh looks for the dummy nodes to stop.
    With setproctitle installed this dummy node would survive spegni_sonde
    silently. prctl changes only `comm` and leaves cmdline intact.
    """
    try:
        import ctypes
        ctypes.cdll.LoadLibrary("libc.so.6").prctl(15, name.encode()[:15], 0, 0, 0)
    except Exception:
        pass


class PythonDummyNode(Node):
    def __init__(self, p: argparse.Namespace):
        super().__init__(p.node_name.lstrip("/"))
        self.p = p
        self.rng = random.Random(p.seme)
        self.t0 = time.time()
        self.n_pub = 0            # the GROUND TRUTH: how many times I published
        self.n_received = 0
        self.n_dropped = 0
        self.onset_ns = 0
        self.end_ns = 0
        self._rate_history = []          # for the effectiveness check

        self.pub = self.create_publisher(Int64, p.topic_out, 10)
        if p.modo == "scarta":
            # The mode that breaks a correlation needs a real input: without
            # it, cb_count would stay at zero and there would be no pair to
            # break.
            self.create_subscription(Int64, p.topic_in, self._in, 10)

        # The timer ALWAYS runs fast and the decision to publish is taken
        # inside: so the rate can be changed without recreating the timer,
        # which would leave a visible hole at the exact moment of the change.
        self.dt = 1.0 / max(p.hz_base * 3.0, 1.0)
        self.credit = 0.0
        self.create_timer(self.dt, self._tick)

    # ── the rate, phase by phase ───────────────────────────────────────────
    def _hz(self, t: float) -> float:
        base = self.p.hz_base
        # Rule 4: triangular oscillation, ALWAYS, in the clean part too.
        period = max(self.p.osc_periodo_s, 1e-6)
        phase = (t % period) / period
        tri = 1.0 - abs(2.0 * phase - 1.0)          # 0..1..0
        base *= 1.0 + self.p.osc_frazione * (tri - 0.5) * 2.0

        if t < self.p.baseline_s or self.p.modo in ("pulito", "scarta"):
            return base
        td = t - self.p.baseline_s
        if td > self.p.degrade_s:
            return base
        if self.p.modo == "calo_ritmo":
            return base * (1.0 - self.p.frazione)
        if self.p.modo == "creep_ritmo":
            # It goes down slowly: the slope per 10 s window stays below the
            # noise of the oscillation, which is the point of the L3 anomaly.
            return base * (1.0 - self.p.frazione * (td / max(self.p.degrade_s, 1e-9)))
        return base

    def _in(self, _msg: Int64) -> None:
        self.n_received += 1

    def _tick(self) -> None:
        t = time.time() - self.t0
        hz = self._hz(t)
        # Remainder accumulator: with `int(hz*dt)` a rate below 1/dt would
        # truncate to zero and the dummy node would NEVER publish. It is the same
        # defect found in the C++ dummy node.
        self.credit += hz * self.dt
        while self.credit >= 1.0:
            self.credit -= 1.0
            if self.p.modo == "scarta" and t >= self.p.baseline_s:
                # Receives everything and republishes only a part: cb stays
                # normal, pub drops, and the RELATIONSHIP between the two
                # breaks without either leaving its own band.
                if self.rng.random() > self.p.frazione_tenuti:
                    self.n_dropped += 1
                    continue
            m = Int64(); m.data = self.n_pub
            self.pub.publish(m)
            self.n_pub += 1
        self._rate_history.append((t, hz))

    # ── effectiveness ──────────────────────────────────────────────────────
    def mean_rate(self, start: float, end: float) -> float:
        v = [h for (t, h) in self._rate_history if start <= t < end]
        return sum(v) / len(v) if v else 0.0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modo", choices=["pulito", "calo_ritmo", "creep_ritmo", "scarta"],
                    default="pulito")
    ap.add_argument("--node-name", default="py_probe")
    ap.add_argument("--topic-out", default=None)
    ap.add_argument("--topic-in", default="/py_probe_in")
    ap.add_argument("--hz-base", type=float, default=10.0)
    ap.add_argument("--frazione", type=float, default=0.5,
                    help="how much the rate drops (0.5 = half)")
    ap.add_argument("--frazione-tenuti", type=float, default=0.35,
                    help="scarta mode: share republished")
    ap.add_argument("--baseline-s", type=float, default=30.0)
    ap.add_argument("--degrade-s", type=float, default=60.0)
    ap.add_argument("--post-s", type=float, default=20.0)
    ap.add_argument("--osc-frazione", type=float, default=0.15)
    ap.add_argument("--osc-periodo-s", type=float, default=17.0)
    ap.add_argument("--seme", type=int, default=0)
    ap.add_argument("--log-file", default=None)
    ap.add_argument("--finta", action="store_true",
                    help="full protocol, NO degradation applied")
    a = ap.parse_args()
    if a.topic_out is None:
        a.topic_out = f"/{a.node_name.lstrip('/')}/out"
    if a.finta:
        a.modo = "pulito"
    # REFUSAL, not attempt: asking for a degradation of zero amplitude and
    # then declaring that it did not bite is a wasted recording. Better to
    # stop here, which costs nothing.
    if a.modo in ("calo_ritmo", "creep_ritmo") and a.frazione <= 0.0:
        print("--frazione must be > 0 with a mode that degrades", file=sys.stderr)
        return 2
    if a.modo == "scarta" and not (0.0 <= a.frazione_tenuti < 1.0):
        print("--frazione-tenuti must be in [0, 1)", file=sys.stderr)
        return 2

    _rename(a.node_name)
    rclpy.init()
    node = PythonDummyNode(a)

    interrupted = {"yes": False}

    def _stop(_s, _f):
        # Do NOT exit from here: a flag is raised, so the log is written anyway
        # and main() decides the exit code.
        interrupted["yes"] = True
    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    start_ns = time.time_ns()
    total = a.baseline_s + a.degrade_s + a.post_s
    while rclpy.ok() and not interrupted["yes"] and (time.time() - node.t0) < total:
        rclpy.spin_once(node, timeout_sec=0.05)
        if a.baseline_s <= (time.time() - node.t0) and node.onset_ns == 0:
            node.onset_ns = time.time_ns()
        if (time.time() - node.t0) >= a.baseline_s + a.degrade_s and node.end_ns == 0:
            node.end_ns = time.time_ns()
    end_ns = time.time_ns()

    r_base = node.mean_rate(0.0, a.baseline_s)
    r_deg = node.mean_rate(a.baseline_s, a.baseline_s + a.degrade_s)
    # The reasons below are written to the log and stay as they are.
    if a.modo in ("pulito",) or a.finta:
        bites, reason = True, "sonda pulita: non deve mordere"
    elif a.modo == "scarta":
        bites = node.n_dropped > 0
        reason = "" if bites else "nessun messaggio scartato"
    else:
        # It bit only if the rate REALLY went down by at least half of what was
        # declared: an injection that does not bite is not a positive.
        drop = (r_base - r_deg) / r_base if r_base > 0 else 0.0
        # TWO conditions, and the second is not redundant: without the absolute
        # minimum, with a small `frazione` the criterion becomes `drop >= ~0`,
        # which is true even when nothing happened. It is the same form of
        # defect of constraint 2 fixed elsewhere: a threshold that cancels
        # itself out.
        bites = drop >= max(0.05, a.frazione * 0.5)
        reason = "" if bites else (
            f"ritmo sceso da {r_base:.2f} a {r_deg:.2f} Hz, cioe' il "
            f"{100 * drop:.1f}%: sotto il minimo richiesto del "
            f"{100 * max(0.05, a.frazione * 0.5):.1f}%")

    stats = {
        "anomaly_type": f"py_{a.modo}",
        "process_name": a.node_name,
        "node_name": f"/{a.node_name.lstrip('/')}",
        "start_ns": start_ns, "end_ns": end_ns,
        "onset_ns": node.onset_ns, "fine_degrado_ns": node.end_ns,
        "meccanismo": "rclpy_ritmo_di_pubblicazione",
        "meccanismo_effettivo": "rclpy_ritmo_di_pubblicazione",
        "ripiego": None,
        "efficacia": "morde" if bites else "non_morde",
        "motivo_non_morso": reason,
        "finta": bool(a.finta),
        # THE GROUND TRUTH against which the wire observer is checked:
        "pubblicazioni_totali": node.n_pub,
        "ricevuti_totali": node.n_received,
        "scartati_totali": node.n_dropped,
        "hz_base_misurato": round(r_base, 3),
        "hz_degrado_misurato": round(r_deg, 3),
        "topic_out": a.topic_out,
        "interrotto_da_segnale": interrupted["yes"],
        "pid": os.getpid(),
    }
    if a.log_file:
        Path(a.log_file).write_text(json.dumps({"anomalies": [stats]}, indent=2))

    node.destroy_node()
    rclpy.shutdown()
    print(json.dumps(stats, indent=2))

    if interrupted["yes"]:
        return 3
    if not bites:
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
