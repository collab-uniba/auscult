#!/usr/bin/env python3
"""param_flood.py: LOGICAL contention on a real node, by querying its parameters.

WHY IT EXISTS.
The fault catalogue is made almost entirely of PHYSICAL scarcity: processor
share, memory, disk, network. A reviewer can object, rightly, that a detector
trained only on that learns to recognise a MACHINE under stress, not a NODE in
trouble. This injector is the only step of the catalogue that takes nothing
away from the operating system: the CPU is there, the memory is there, the
disk is free, and neither NET_ADMIN nor a writable cgroup is needed (that is
the two prerequisites that in the archive made seven runs out of seven fall
back). The target slows down because we are giving it ROS 2 WORK to do.

The mechanism is a declared property of rclcpp/rclpy, not a trick: the six
parameter services that every node exposes live in the DEFAULT callback group,
which is mutually exclusive. While the executor is serving a get_parameters it
cannot serve anything else of that group. An external client that calls
/<target>/get_parameters at K Hz keeps that executor busy and lengthens the
queue of all the other callbacks of the same group.

THE SIGNATURE, and it is the reason this entry is worth a session.
It is the only step of the catalogue with a POSITIVE sign on cb_count: the
target's callbacks RISE (it gets K more per second) and the mean time per
callback DROPS (the new ones are very short). All the other steps move
cb_count downwards. A detector tuned only on "less work than usual" sees
nothing here, and it is exactly the measurement we are missing.

WHERE THE BITE IS MEASURED, and why NOT on the target.
On the target the callback count rises by CONSTRUCTION: we are the ones
sending them. Counting them and calling that number "effectiveness" would be a
tautology, not a measurement. The damage, if any, shows DOWNSTREAM: whoever
receives from the target must receive LESS. So the effectiveness criterion is
the DROP of the downstream publication rate, measured live in here between a
reference window taken in the clean phase and a window taken in the middle of
the step. If the drop is not there, the exit code is 3 and build_dataset
downgrades the run on its own to a sham control instead of counting it among
the positives to detect.

THE PAIRED CONTROL, mandatory, not optional.
On its own this injector proves nothing, because a reviewer needs one
sentence: "the node slows down because there is DDS traffic around, not
because you are querying it". To separate the two explanations every run of
this type must be paired with a run of harmless_prober.py, which makes the
SAME traffic at the SAME cadence against a service that costs the target
nothing, and which measures the SAME downstream drop. The number that answers
the objection is the difference between the two drops, not the drop of this
arm alone.
The cadence of the two arms is the Cadence class below, which the prober
imports from this file: written twice, sooner or later it would diverge by a
default and the pairing would be worth nothing.

THE OSCILLATING BASE, and why we do not start from the step.
If the client were born at the onset, its mere PRESENCE - and the mere
presence of the service callbacks on the target - would be the label: it is
the oracle that cost the withdrawal of the first L2 result (VUS-PR 1.0 of 11
August). So the client lives before, during and after: a base at --base-hz
with jitter redrawn every second, then the step at --hz, then a tail that
returns to the base. The two tails cannot be short: check_protocol.py rejects
a dummy node that is born or dies less than 4 windows of 10 s from the onset or
from the end, and MIN_TAIL_S below is that constraint written as a number.

THE CONFOUNDER WE CANNOT REMOVE, and how we treat it.
We count the downstream rate with a subscription of THIS process, which during
the step is busier than during the base: part of the observed drop could be
OUR delay in spinning the executor, not damage to the target. We do not
remove it by pretending it is not there: we MEASURE it (the pump delay ends up
in the log, per phase, median and p95) and we CANCEL it in the pairing,
because the harmless prober does exactly the same client work and so carries
the same pump delay. If the drop were ours, it would appear identical in the
two arms.

WHAT THIS FILE CANNOT GUARANTEE, and must be tested on the bench.
That the service callbacks end up attributed to the TARGET and not to an
`unknown_*` that DROP_NODE_PREFIXES throws away: it already happened with
topic_spike. It is checked with a 60 s dry test on an instrumented C++ target,
looking at the graph.json of the block, BEFORE spending the session.

USAGE.
    # dry run: says what it would do, touches nothing
    python3 param_flood.py --bersaglio /move_group --dry-run

    # 60 s step at 50 Hz, with base and tail oscillating around 2 Hz
    python3 param_flood.py --bersaglio /move_group --hz 50 --durata-s 60 \
        --base-s 120 --post-s 60 --seme 4242 \
        --log-file /path/run/anomaly_log.json

    # sham recording: same cadence, step absent, always exits 3
    python3 param_flood.py --bersaglio /move_group --finta --seme 4242 \
        --log-file /path/run/anomaly_log.json

The paired arm is launched with the SAME seed and the SAME times:
    python3 harmless_prober.py --hz 50 --durata-s 60 --base-s 120 \
        --post-s 60 --seme 4242 --nomi-da /path/run/anomaly_log.json

EXIT CODES.
    0  the flood was delivered and the downstream consumer dropped: it bit
    2  wrong usage or safety refusal (nothing was touched)
    3  executed but did NOT bite, or --finta, or interrupted by a signal: in
       none of these cases is the run a positive. The three are told apart by
       degrado.efficacia.esito in the log, not by the code.
    4  the target stopped answering during the step: to be looked at by hand
       at once, because it is not the fault we wanted to inject
    6  the service /<target>/get_parameters does not exist or does not appear
       in time
"""

from __future__ import annotations

import argparse
import bisect
import json
import os
import random
import signal
import sys
import time
from pathlib import Path

# ── Safety caps ─────────────────────────────────────────────────────────────
#
# A flood without a cap is not an experiment, it is an accident: the target is
# a live node of the stack, and on a physical robot a saturated executor can
# mean a controller that does not answer. The caps are here and not in the
# yaml on purpose, because a cap that can be raised from a configuration file
# is not a cap.
CAP_HZ = 200.0            # requests per second, no further than this
CAP_IN_FLIGHT = 64        # unanswered requests beyond which we STOP
CAP_PARAMETERS = 32       # names per request: it is the size of the payload

# Minimum tail before and after the step. check_protocol.MIN_DIST_FINESTRE is
# 4 and the window is 10 s: below 40 s the birth or the death of the prober
# land on the onset and the anti-oracle check (a) rejects the run. The 50 s are
# those 40 plus the margin for the birth jitter and for the alignment of the
# windows, which is not aligned with anything.
MIN_TAIL_S = 50.0

# Step of the cannon. Shorter than this is useless (the executor does not
# notice), longer turns a K Hz stream into periodic bursts, which is another
# waveform and another signature.
STEP_S = 0.05

# Topics that are never "the downstream consumer": half the system publishes
# them and their rate says nothing about the target.
NON_DOWNSTREAM_TOPICS = ("/rosout", "/parameter_events", "/tf_static", "/clock")


# ── Cadence: the three phases, and this is the only place they are written ──
class Cadence:
    """Oscillating base, step, tail: the waveform of the prober.

    It is in a class, and not scattered inside the loop, for one reason only:
    the paired control (harmless_prober.py) IMPORTS it from here. As long as
    the cadence is a single object, the two arms differ by the service called
    and by nothing else, which is the only condition under which the
    difference between the two downstream drops means something.

    The birth jitter serves yet another purpose: without it, the prober would
    always be born exactly --base-s before the onset and that constant
    distance would be readable as a label by anyone looking at two runs.

    The phase names ("base", "gradino", "coda") are written to the log and
    stay as they are.
    """

    def __init__(self, base_s: float, base_hz: float, duration_s: float, hz: float,
                 post_s: float, jitter_base: float, jitter_step: float,
                 seed: int, birth_jitter_max_s: float = 30.0,
                 sham: bool = False) -> None:
        self.seed = int(seed)
        self.rng = random.Random(self.seed)
        # The birth draw is the FIRST use of the generator: so two arms with
        # the same seed have the same birth and the same jitter sequence, even
        # if one of the two is a sham.
        self.birth_jitter_s = self.rng.uniform(0.0, max(0.0, birth_jitter_max_s))
        self.base_s = float(base_s) + self.birth_jitter_s
        self.base_hz = float(base_hz)
        self.duration_s = float(duration_s)
        self.hz = float(hz)
        self.post_s = float(post_s)
        self.jitter_base = float(jitter_base)
        self.jitter_step = float(jitter_step)
        self.sham = bool(sham)

    def phases(self) -> list[tuple[str, float, float]]:
        """(name, duration in seconds, nominal rate) in execution order.

        In the sham the step is there as a TIME INTERVAL but not as a rate:
        the phase lasts the same and is logged the same, only the cannon keeps
        firing at the base cadence. It serves to produce a run that resembles
        a positive one in everything except the fault.
        """
        step_hz = self.base_hz if self.sham else self.hz
        return [("base", self.base_s, self.base_hz),
                ("gradino", self.duration_s, step_hz),
                ("coda", self.post_s, self.base_hz)]

    def effective_hz(self, phase: str, nominal_hz: float) -> float:
        """Rate of the next second, with the jitter of the phase.

        RULE 4 (oscillating bases): a channel that sits at zero in the clean
        part and lights up on the label IS the label. Here the channel moved
        by the fault is the count of the target's service callbacks, and the
        base keeps it on and VARIABLE before the onset too. The jitter on the
        step is smaller but not zero, because a perfectly flat plateau is as
        recognisable as a zero.
        """
        j = self.jitter_step if phase == "gradino" else self.jitter_base
        return max(0.0, nominal_hz * (1.0 + self.rng.uniform(-j, j)))

    def description(self) -> dict:
        """The cadence as it is written to the log (keys are on-disk names)."""
        return {
            "seme": self.seed,
            "jitter_nascita_s": round(self.birth_jitter_s, 3),
            "fasi": [{"nome": n, "durata_s": round(d, 3), "hz_nominale": h}
                     for n, d, h in self.phases()],
            "jitter_base": self.jitter_base,
            "jitter_gradino": self.jitter_step,
            "passo_s": STEP_S,
            "finta": self.sham,
        }


# ── Signals: a FLAG IS RAISED, we do not exit ───────────────────────────────
#
# Exiting inside the handler would skip the finally block, that is closing the
# client and writing the log: an interrupted run would disappear without
# leaving start_ns/end_ns and downstream there would be a recording without
# ground truth. The handler raises a flag, the loop sees it within one step.
_STOP = {"now": False, "signal": None}


def _flag(sig: int, _frame) -> None:
    _STOP["now"] = True
    _STOP["signal"] = int(sig)


def name_process(name: str) -> str:
    """Change ONLY the comm of the process, not its command line.

    Careful, it is a choice and not an oversight: setproctitle rewrites argv,
    that is /proc/PID/cmdline, and run_block.sh looks for the probers exactly
    there (PATTERN_SONDE, `pkill -f param_flood.py`). A prober that renames
    itself with setproctitle survives the shutdown at the end of the baseline
    and ends up inside the next injection without saying anything. prctl
    touches the comm - what htop and psutil.name() see - and leaves the
    cmdline alone, which is exactly what both need.
    """
    truncated = name[:15]
    try:
        import ctypes
        libc = ctypes.cdll.LoadLibrary("libc.so.6")
        libc.prctl(15, truncated.encode(), 0, 0, 0)
    except Exception:
        return ""
    return truncated


def resolve_type(text: str):
    """Import a ROS message type dynamically from 'pkg/msg/Type'."""
    import importlib
    parts = text.split("/")
    if len(parts) == 3:
        pkg, sub, msg = parts
    elif len(parts) == 2:
        pkg, msg = parts
        sub = "msg"
    else:
        raise ValueError(f"type cannot be interpreted: {text!r}")
    return getattr(importlib.import_module(f"{pkg}.{sub}"), msg)


class Downstream:
    """Count the arrivals of the topics that are candidates for downstream consumer.

    It keeps only the arrival times, which is all the effectiveness criterion
    needs: no deserialization beyond what DDS does anyway, no work in the
    callback. An expensive callback here would distort the measurement
    precisely when we are taking it.
    """

    def __init__(self) -> None:
        self.arrivals: dict[str, list[float]] = {}

    def register(self, topic: str) -> None:
        self.arrivals.setdefault(topic, [])

    def callback(self, topic: str):
        arrivals = self.arrivals.setdefault(topic, [])
        return lambda _msg: arrivals.append(time.monotonic())

    def rate(self, topic: str, start: float, end: float) -> float:
        if end <= start:
            return 0.0
        v = self.arrivals.get(topic) or []
        n = bisect.bisect_left(v, end) - bisect.bisect_left(v, start)
        return n / (end - start)


def _quantile(v: list[float], q: float) -> float:
    if not v:
        return 0.0
    s = sorted(v)
    i = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[i]


def _node_process(node_name: str, node_map: str | None) -> dict:
    """Who hosts the target, for the target field of the log.

    The culprit of this run is the TARGET, not the prober, so
    target.process_name - which the labeller really consumes - must be its
    process. real_node_degradation already knows how to do the search:
    importing it is better than rewriting it worse, and if that module cannot
    be imported the fallback is declared instead of writing an invented name.
    The "aggancio" texts are written to the log and stay as they are.
    """
    outcome: dict = {"node_name": node_name, "process_name": node_name.split("/")[-1],
                     "pid": None, "aggancio": "nessuno: solo nome del nodo"}
    try:
        from ros2_anomaly.injection.real_node_degradation import _comm, find_node_pid  # type: ignore
    except Exception as e:
        outcome["aggancio"] = f"degrada_nodo_vero non importabile: {e}"
        return outcome
    try:
        pid, hook = find_node_pid(
            node_name, Path(node_map) if node_map else None)
    except Exception as e:
        outcome["aggancio"] = f"ricerca fallita: {e}"
        return outcome
    if pid is not None:
        outcome["pid"] = int(pid)
        outcome["aggancio"] = hook or "?"
        comm = _comm(pid)
        if comm:
            outcome["process_name"] = comm
    return outcome


# ── The cannon ──────────────────────────────────────────────────────────────
class Cannon:
    """Send requests to a service with a cap on the requests in flight.

    The cap is the only reason this class exists. Without it, a target that
    slows down accumulates unresolved futures and the client keeps loading
    more: the dose is no longer the declared one, it grows on its own exactly
    when the target is worse, and the step becomes a ramp that nobody
    pre-registered. With the cap, the requests that do not fit are SKIPPED and
    counted: the delivered dose stays a known number. The keys of `counts` and
    `per_phase` are written to the log and stay as they are.
    """

    def __init__(self, node, client, builder, max_in_flight: int,
                 timeout_s: float) -> None:
        self.node = node
        self.client = client
        self.builder = builder
        self.max_in_flight = max(1, min(int(max_in_flight), CAP_IN_FLIGHT))
        self.timeout_s = float(timeout_s)
        self.in_flight: dict = {}
        self.remainder = 0.0
        self.counts = {"inviate": 0, "risposte": 0, "scadute": 0, "saltate": 0,
                       "errori": 0}
        self.per_phase: dict[str, dict[str, int]] = {}
        self.rtt_ms: dict[str, list[float]] = {}

    def _phase(self, phase: str) -> dict:
        return self.per_phase.setdefault(
            phase, {"inviate": 0, "risposte": 0, "scadute": 0, "saltate": 0})

    def fire(self, phase: str, how_many: int) -> None:
        f = self._phase(phase)
        for _ in range(how_many):
            if len(self.in_flight) >= self.max_in_flight:
                self.counts["saltate"] += 1
                f["saltate"] += 1
                continue
            try:
                fut = self.client.call_async(self.builder())
            except Exception:
                self.counts["errori"] += 1
                continue
            self.in_flight[fut] = (time.monotonic(), phase)
            self.counts["inviate"] += 1
            f["inviate"] += 1

    def collect(self) -> None:
        now = time.monotonic()
        for fut in [f for f in self.in_flight if f.done()]:
            sent, phase = self.in_flight.pop(fut)
            self.counts["risposte"] += 1
            self._phase(phase)["risposte"] += 1
            self.rtt_ms.setdefault(phase, []).append((now - sent) * 1000.0)
        for fut, (sent, phase) in list(self.in_flight.items()):
            if now - sent > self.timeout_s:
                self.in_flight.pop(fut, None)
                self.counts["scadute"] += 1
                self._phase(phase)["scadute"] += 1
                # Without this the client keeps the request pending forever and
                # the memory of the prober grows with the timeouts, that is
                # precisely when the target is in trouble.
                try:
                    self.client.remove_pending_request(fut)
                except Exception:
                    pass

    def close(self) -> None:
        for fut in list(self.in_flight):
            try:
                self.client.remove_pending_request(fut)
            except Exception:
                pass
        self.in_flight.clear()


def _pump(node, until: float, delays: list[float]) -> None:
    """Spin the executor until time `until`, measuring how long it stalls.

    The pump delay ends up in the log because it is the confounder of the
    downstream measurement: if it grows in the step, part of the observed drop
    could be ours. Measuring it does not remove it, but makes it arguable with
    a number instead of an impression.
    """
    import rclpy
    while True:
        now = time.monotonic()
        if now >= until:
            return
        rclpy.spin_once(node, timeout_sec=min(0.02, until - now))
        delays.append(time.monotonic() - now)


def run_cadence(node, cannon: "Cannon", cadence: Cadence, marks: dict,
                delays: dict, downstream: "Downstream", reference_seconds: float,
                forced_topic: str | None = None) -> tuple[str | None, str]:
    """Play the three phases and return (chosen downstream topic, interruption reason).

    It is the shared heart of the two arms: param_flood calls it against the
    target's service, harmless_prober.py against the service of its own
    server. If the loop were written twice, a different step or an
    accumulator reset in one place only would be enough for the two arms to
    make different traffic, and then the difference between their downstream
    drops would no longer measure the fault but the difference between the two
    loops. The interruption reason is written to the log and stays as it is.
    """
    topic = forced_topic
    for phase, duration, nominal_hz in cadence.phases():
        t0 = time.monotonic()
        marks[phase] = {"t0": t0, "ns0": time.time_ns(), "hz_nominale": nominal_hz}
        delays.setdefault(phase, [])
        last = t0
        last_draw = t0 - 1.0
        eff_hz = nominal_hz
        while True:
            now = time.monotonic()
            if now - t0 >= duration or _STOP["now"]:
                break
            if now - last_draw >= 1.0:
                eff_hz = cadence.effective_hz(phase, nominal_hz)
                last_draw = now
            dt = now - last
            last = now
            # REMAINDER ACCUMULATOR. int(hz*dt) with a low hz and a short step
            # truncates to zero every time and the base never starts: it is the
            # same defect that kept the `threads` mode at zero for weeks.
            cannon.remainder += eff_hz * dt
            how_many = int(cannon.remainder)
            cannon.remainder -= how_many
            cannon.fire(phase, how_many)
            _pump(node, min(time.monotonic() + STEP_S, t0 + duration), delays[phase])
            cannon.collect()
        marks[phase]["t1"] = time.monotonic()
        marks[phase]["ns1"] = time.time_ns()
        if phase == "base":
            # The reference topic is chosen at the END of the base, on the rate
            # really observed: a topic declared in the yaml and then silent
            # would give a zero reference and an unexplainable rc=3.
            topic = forced_topic or _choose_topic(downstream, marks["base"],
                                                  reference_seconds)
        if _STOP["now"]:
            return topic, f"interrotto dal segnale {_STOP['signal']}"
    return topic, ""


def _await_future(node, fut, timeout_s: float):
    import rclpy
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        if fut.done():
            return fut.result()
        rclpy.spin_once(node, timeout_sec=0.05)
    return None


def parameter_names(node, target: str, how_many: int, timeout_s: float
                    ) -> tuple[list[str], str]:
    """The names to ask for, taken ONCE from the target itself.

    Asking for real names is not pedantry: get_parameters with an empty list
    returns at once and costs the target nothing, so a flood with empty names
    would measure the cost of the DDS round trip and not that of the callback.
    And the names end up in the log because the harmless arm must be able to
    reuse them: same list, same message length, same traffic on the wire. The
    source texts are written to the log and stay as they are.
    """
    from rcl_interfaces.srv import ListParameters
    service = f"{target.rstrip('/')}/list_parameters"
    cli = node.create_client(ListParameters, service)
    source = "list_parameters del bersaglio"
    try:
        if not cli.wait_for_service(timeout_sec=timeout_s):
            return ["use_sim_time"], f"ripiego: {service} non risponde"
        req = ListParameters.Request()
        req.prefixes = []
        req.depth = 0  # 0 = recursive, that is all of them
        res = _await_future(node, cli.call_async(req), timeout_s)
        if res is None or not getattr(res.result, "names", None):
            return ["use_sim_time"], f"ripiego: {service} non ha dato nomi"
        names = sorted(res.result.names)[:max(1, min(int(how_many), CAP_PARAMETERS))]
        return list(names), source
    finally:
        try:
            node.destroy_client(cli)
        except Exception:
            pass


def target_topics(node, target: str, how_many: int) -> list[tuple[str, str]]:
    """The topics the TARGET publishes: they are the stream that reaches downstream.

    The drop is measured on the target's output and not on the cb_count of a
    consumer for a practical reason: the output can be observed live with a
    subscription, someone else's cb_count cannot. It is the same quantity seen
    one step earlier in the chain.
    """
    name = target.strip("/")
    namespace = "/"
    if "/" in name:
        pieces = name.split("/")
        name = pieces[-1]
        namespace = "/" + "/".join(pieces[:-1])
    try:
        pairs = node.get_publisher_names_and_types_by_node(name, namespace)
    except Exception:
        return []
    out = []
    for topic, types in pairs:
        if topic in NON_DOWNSTREAM_TOPICS or not types:
            continue
        out.append((topic, types[0]))
    return out[:max(1, int(how_many))]


# ── The injection ───────────────────────────────────────────────────────────
def flood(o: argparse.Namespace) -> dict:
    """Run base, step and tail, and return the record for the log."""
    import rclpy
    from rcl_interfaces.srv import GetParameters
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy

    hz = min(float(o.hz), CAP_HZ)
    cap_applied = hz < float(o.hz)
    cadence = Cadence(
        base_s=o.base_s, base_hz=o.base_hz, duration_s=o.durata_s, hz=hz,
        post_s=o.post_s, jitter_base=o.jitter_base, jitter_step=o.jitter_gradino,
        seed=o.seme, birth_jitter_max_s=o.jitter_nascita_max_s, sham=o.finta)

    comm = name_process(o.nome_nodo)
    rclpy.init(args=[])
    node = rclpy.create_node(o.nome_nodo)

    service = f"{o.bersaglio.rstrip('/')}/get_parameters"
    client = node.create_client(GetParameters, service)

    code = 0
    reason = ""
    delays: dict[str, list[float]] = {}
    marks: dict[str, dict] = {}
    downstream = Downstream()
    subscriptions: list = []
    downstream_topic: str | None = None
    cannon: Cannon | None = None
    names: list[str] = []
    names_source = ""
    start_ns = end_ns = time.time_ns()

    try:
        if not client.wait_for_service(timeout_sec=o.attesa_servizio_s):
            # Stopping HERE is the point: if it recorded anyway, the run would
            # enter the dataset as a positive with nothing inside. (The reason
            # is written to the log and stays as it is.)
            return _record(o, cadence, 6, start_ns, end_ns, None, {}, {},
                           f"{service} non e' comparso in {o.attesa_servizio_s}s",
                           names, names_source, cap_applied, comm)

        if o.parametri:
            # If the names come from outside nothing is asked of the target:
            # one more reconnaissance call is a small thing, but it is a call
            # the harmless arm does not make, and the two arms must differ by
            # the service called and by nothing else.
            names, names_source = list(o.parametri), "lista esplicita da riga di comando"
        else:
            names, names_source = parameter_names(node, o.bersaglio, o.n_parametri,
                                                  o.attesa_servizio_s)

        qos = QoSProfile(depth=o.profondita_valle,
                         history=HistoryPolicy.KEEP_LAST,
                         reliability=ReliabilityPolicy.BEST_EFFORT)
        # BEST_EFFORT is not a detail: with RELIABLE this subscription would
        # apply backpressure to a real publisher and would itself become a
        # fault, that is the measuring device would distort the measurement.
        candidates = ([(o.topic_valle, None)] if o.topic_valle
                      else target_topics(node, o.bersaglio, o.max_topic_valle))
        for topic, msg_type in candidates:
            if msg_type is None:
                found = dict((t, ti[0]) for t, ti in node.get_topic_names_and_types()
                             if ti)
                msg_type = found.get(topic)
                if msg_type is None:
                    continue
            try:
                subscriptions.append(node.create_subscription(
                    resolve_type(msg_type), topic, downstream.callback(topic), qos))
                downstream.register(topic)
            except Exception:
                continue

        def build():
            req = GetParameters.Request()
            req.names = list(names)
            return req

        cannon = Cannon(node, client, build, o.max_in_volo, o.timeout_richiesta_s)

        downstream_topic, reason = run_cadence(
            node, cannon, cadence, marks, delays, downstream,
            o.secondi_riferimento, o.topic_valle)
        if reason:
            code = 3

        # start_ns/end_ns delimit ONLY the step: base and tail exist to remove
        # the presence oracle, they are not the fault and must not be labelled
        # as such.
        if "gradino" in marks and "ns1" in marks["gradino"]:
            start_ns = marks["gradino"]["ns0"]
            end_ns = marks["gradino"]["ns1"]
        else:
            start_ns = marks.get("base", {}).get("ns0", start_ns)
            end_ns = time.time_ns()
    finally:
        # RESTORE: here there is no system state to put back - we do not touch
        # cgroups, priorities or network - but the client and the node are
        # closed explicitly anyway, because a ROS node left alive after the end
        # of the run is one more participant in the graph of the next block.
        if cannon is not None:
            cannon.close()
        for sub in subscriptions:
            try:
                node.destroy_subscription(sub)
            except Exception:
                pass
        try:
            node.destroy_client(client)
        except Exception:
            pass
        try:
            node.destroy_node()
        except Exception:
            pass
        try:
            rclpy.shutdown()
        except Exception:
            pass

    counts = cannon.counts if cannon else {}
    per_phase = cannon.per_phase if cannon else {}
    rtt = {f: {"mediana_ms": round(_quantile(v, 0.5), 3),
               "p95_ms": round(_quantile(v, 0.95), 3), "n": len(v)}
           for f, v in (cannon.rtt_ms if cannon else {}).items()}

    effective, note, measures = _evaluate(o, cadence, downstream, downstream_topic,
                                          marks, per_phase)
    if code == 0:
        g = per_phase.get("gradino", {})
        if g.get("inviate", 0) >= 10 and g.get("risposte", 0) == 0:
            # The target no longer answers: we may have bitten too hard, but it
            # is not the pre-registered fault and it must be looked at by hand.
            code, reason = 4, "nessuna risposta durante il gradino"
        elif o.finta:
            code, reason = 3, "registrazione finta: nessun gradino iniettato"
        elif not effective:
            code, reason = 3, note

    measures["ritardo_pompa"] = {
        f: {"mediana_ms": round(_quantile([x * 1000 for x in v], 0.5), 3),
            "p95_ms": round(_quantile([x * 1000 for x in v], 0.95), 3), "n": len(v)}
        for f, v in delays.items()}
    measures["rtt_per_fase"] = rtt
    return _record(o, cadence, code, start_ns, end_ns, cannon, counts, measures,
                   reason or note, names, names_source, cap_applied, comm)


def _choose_topic(downstream: Downstream, base_mark: dict, reference_seconds: float
                  ) -> str | None:
    """Among the candidates, the one with the highest rate in the clean window."""
    end = base_mark.get("t1", time.monotonic())
    start = max(base_mark.get("t0", 0.0), end - reference_seconds)
    best, best_rate = None, 0.0
    for topic in downstream.arrivals:
        t = downstream.rate(topic, start, end)
        if t > best_rate:
            best, best_rate = topic, t
    return best


def _evaluate(o: argparse.Namespace, cadence: Cadence, downstream: Downstream,
              topic: str | None, marks: dict, per_phase: dict
              ) -> tuple[bool, str, dict]:
    """The effectiveness check: drop of the downstream consumer, not of the target.

    The returned note becomes efficacia.criterio, stdout_tail and stderr_tail
    in the log, and the measure keys are written there too: both stay as they
    are.
    """
    measures: dict = {"topic_valle": topic}
    base = marks.get("base") or {}
    step = marks.get("gradino") or {}
    if not base.get("t1") or not step.get("t1"):
        return False, "fasi incomplete: il gradino non e' stato eseguito", measures

    ref_end = base["t1"]
    ref_start = max(base["t0"], ref_end - o.secondi_riferimento)
    # The measurement is taken in the MIDDLE of the step: the edges contain the
    # rise transient and the return one, which are not the regime we want to
    # weigh.
    edge = (1.0 - o.frazione_misura) / 2.0
    duration = step["t1"] - step["t0"]
    meas_start = step["t0"] + edge * duration
    meas_end = step["t1"] - edge * duration

    g = per_phase.get("gradino", {})
    expected = cadence.hz * cadence.duration_s
    delivered = g.get("inviate", 0) / expected if expected > 0 else 0.0
    measures["dose"] = {"inviate_gradino": g.get("inviate", 0),
                        "previste_gradino": round(expected, 1),
                        "frazione_erogata": round(delivered, 4),
                        "saltate_dal_tetto": g.get("saltate", 0)}

    if topic is None:
        return False, "nessun topic a valle osservabile: efficacia non misurabile", measures
    r_ref = downstream.rate(topic, ref_start, ref_end)
    r_meas = downstream.rate(topic, meas_start, meas_end)
    drop = (r_ref - r_meas) / r_ref if r_ref > 0 else 0.0
    measures["valle"] = {
        "topic": topic,
        "hz_riferimento": round(r_ref, 4),
        "hz_gradino": round(r_meas, 4),
        "calo_frazione": round(drop, 4),
        "finestra_riferimento_s": round(ref_end - ref_start, 2),
        "finestra_misura_s": round(meas_end - meas_start, 2),
        "calo_minimo_richiesto": o.calo_minimo,
    }
    if delivered < o.dose_minima:
        return False, (f"dose non erogata: {delivered:.0%} delle richieste previste "
                       f"(minimo {o.dose_minima:.0%}); il tetto ne ha saltate "
                       f"{g.get('saltate', 0)}"), measures
    if r_ref < o.tasso_minimo_riferimento:
        return False, (f"riferimento a valle troppo scarso: {r_ref:.2f} Hz su "
                       f"{topic} (minimo {o.tasso_minimo_riferimento} Hz): "
                       "il calo non e' misurabile"), measures
    ok = drop >= o.calo_minimo
    return ok, (f"{topic}: {r_ref:.2f} Hz nel riferimento, {r_meas:.2f} Hz nel "
                f"gradino, calo {drop:.1%} contro un minimo di "
                f"{o.calo_minimo:.0%}"), measures


def _record(o, cadence: Cadence, code: int, start_ns: int, end_ns: int,
            cannon, counts: dict, measures: dict, note: str, names: list[str],
            names_source: str, cap_applied: bool, comm: str) -> dict:
    """Record in the format the pipeline already reads.

    The keys that build_dataset.anomaly_range_seconds and the labeller really
    consume (anomaly_type, start_ns, end_ns, duration_seconds, return_code,
    target.process_name) are at the top level and with the same name;
    everything else is in "degrado", which old readers ignore. Keys and text
    values are on-disk content and stay as they are.
    """
    target = _node_process(o.bersaglio, o.mappa_nodi)
    degradation = {
        "meccanismo": "flood_servizio_parametri",
        # There is no fallback chain: either get_parameters is called or
        # nothing is done. The field is there anyway, with the same name as in
        # the other injectors, because the census of mechanisms reads THIS key
        # and an absent key becomes a lost row.
        "meccanismo_effettivo": ("finta_nessun_meccanismo" if o.finta
                                 else "client_get_parameters"),
        "ripiego": False,
        "ripieghi_tentati": [],
        "finta": bool(o.finta),
        "parametri": {
            "servizio": f"{o.bersaglio.rstrip('/')}/get_parameters",
            "hz_richiesto": o.hz,
            "hz_applicato": min(float(o.hz), CAP_HZ),
            "tetto_hz": CAP_HZ,
            "tetto_applicato": cap_applied,
            "max_in_volo": min(int(o.max_in_volo), CAP_IN_FLIGHT),
            "timeout_richiesta_s": o.timeout_richiesta_s,
            "nomi": names,
            "n_nomi": len(names),
            "fonte_nomi": names_source,
        },
        "cadenza": cadence.description(),
        "traffico": {**counts, "per_fase": (cannon.per_phase if cannon else {})},
        "efficacia": {
            "esito": ("finta_dichiarata" if o.finta else
                      "morde" if code == 0 else
                      "non_morde" if code == 3 else "non_valutata"),
            "criterio": note,
            "dove": ("calo del consumatore a valle, NON il cb_count del "
                     "bersaglio: quello sale per costruzione"),
            **measures,
        },
        "ripristino": {
            "necessario": False,
            "perche": ("nessuno stato del sistema viene modificato: niente "
                       "cgroup, niente priorita', niente rete. Restano solo il "
                       "client e il nodo, che il blocco finally chiude."),
        },
        "protocollo": {
            "base_oscillante": True,
            "seme": cadence.seed,
            "jitter_nascita_s": round(cadence.birth_jitter_s, 3),
            "coda_minima_s": MIN_TAIL_S,
            "controllo_appaiato": ("sondatore_innocuo.py con lo stesso seme e "
                                   "gli stessi tempi: obbligatorio, senza il "
                                   "confronto questo braccio non separa "
                                   "'interrogato' da 'traffico in giro'"),
        },
        "ambiente": {"pid": os.getpid(), "comm": comm, "python": sys.version.split()[0]},
    }
    fault_type = o.tipo_anomalia or "flood_servizio_parametri"
    return {
        "anomaly_type": fault_type,
        "command": (f"param_flood.py --bersaglio {o.bersaglio} --hz {o.hz} "
                    f"--durata-s {o.durata_s} --seme {o.seme}"
                    + (" --finta" if o.finta else "")),
        "start_ns": start_ns,
        "end_ns": end_ns,
        "duration_seconds": (end_ns - start_ns) / 1e9,
        "start_iso": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(start_ns / 1e9)),
        "end_iso": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(end_ns / 1e9)),
        "target": target,
        "return_code": code,
        "stdout_tail": note,
        "stderr_tail": "" if code == 0 else note,
        "degrado": degradation,
        "note": ("start_ns/end_ns delimitano SOLO il gradino; la base e la coda "
                 "del sondatore stanno fuori. return_code diverso da zero "
                 "significa che l'iniezione non e' un positivo."),
    }


def write_log(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"anomalies": [record]}, indent=2))


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bersaglio", default="/move_group",
                   help="name of the ROS node to query (it must be C++ and "
                        "instrumented, otherwise its callbacks are not visible)")
    p.add_argument("--nome-nodo", default="param_flood",
                   help="name of the prober node: its prefix must be in "
                        "PROBE_PREFIXES of build_dataset.py")
    p.add_argument("--hz", type=float, default=50.0,
                   help=f"rate of the step (hard cap {CAP_HZ:.0f} Hz)")
    p.add_argument("--durata-s", type=float, default=60.0, help="duration of the step")
    p.add_argument("--base-hz", type=float, default=2.0,
                   help="rate of the oscillating base, before and after the step")
    p.add_argument("--base-s", type=float, default=120.0,
                   help="duration of the base BEFORE the step (plus the jitter)")
    p.add_argument("--post-s", type=float, default=60.0,
                   help="duration of the tail AFTER the step")
    p.add_argument("--jitter-base", type=float, default=0.35,
                   help="relative amplitude of the jitter on the base")
    p.add_argument("--jitter-gradino", type=float, default=0.10,
                   help="relative amplitude of the jitter on the step")
    p.add_argument("--jitter-nascita-max-s", type=float, default=30.0)
    p.add_argument("--seme", type=int, default=0,
                   help="seed of the cadence: the paired harmless arm wants "
                        "THE SAME number")
    p.add_argument("--n-parametri", type=int, default=8,
                   help=f"how many names per request (cap {CAP_PARAMETERS})")
    p.add_argument("--parametri", nargs="*", default=None,
                   help="explicit names, instead of asking the target for them")
    p.add_argument("--max-in-volo", type=int, default=16,
                   help=f"cap on unanswered requests (max {CAP_IN_FLIGHT})")
    p.add_argument("--timeout-richiesta-s", type=float, default=5.0)
    p.add_argument("--attesa-servizio-s", type=float, default=15.0)
    p.add_argument("--topic-valle", default=None,
                   help="topic on which to measure the drop; if absent they are "
                        "chosen automatically among those published by the target")
    p.add_argument("--max-topic-valle", type=int, default=6)
    p.add_argument("--profondita-valle", type=int, default=50)
    p.add_argument("--secondi-riferimento", type=float, default=30.0)
    p.add_argument("--frazione-misura", type=float, default=0.6,
                   help="how much of the central part of the step enters the measurement")
    p.add_argument("--calo-minimo", type=float, default=0.20,
                   help="relative downstream drop below which it did NOT bite")
    p.add_argument("--tasso-minimo-riferimento", type=float, default=1.0,
                   help="minimum downstream Hz in the reference for a drop to be "
                        "measurable")
    p.add_argument("--dose-minima", type=float, default=0.80,
                   help="minimum fraction of the expected requests to deliver")
    p.add_argument("--finta", action="store_true",
                   help="sham recording: same cadence, no step, always exits 3 "
                        "and is never a positive")
    p.add_argument("--consenti-code-corte", action="store_true",
                   help="skip the anti-oracle gate on base and tail: to be used "
                        "only for tests, never for recording")
    p.add_argument("--mappa-nodi", default=None,
                   help="node->pid map of the collector, for the target field")
    p.add_argument("--tipo-anomalia", default=None)
    p.add_argument("--log-file", default=None)
    p.add_argument("--dry-run", action="store_true")
    return p


def _check(o: argparse.Namespace) -> str:
    """Usage gates. Return the reason for the refusal, or an empty string."""
    if o.hz <= 0 or o.durata_s <= 0:
        return "--hz and --durata-s must be positive"
    if o.base_hz <= 0:
        return ("--base-hz must be positive: a base at zero is a channel that "
                "is off in the clean part and lights up at the onset, that is "
                "an oracle (rule 4)")
    if not o.consenti_code_corte and (o.base_s < MIN_TAIL_S or o.post_s < MIN_TAIL_S):
        return (f"--base-s and --post-s must be at least {MIN_TAIL_S:.0f}s: "
                f"below that, the birth or the death of the prober falls less "
                f"than 4 windows from the onset and check_protocol.py rejects the run")
    if not 0.0 < o.frazione_misura <= 1.0:
        return "--frazione-misura must be in (0, 1]"
    return ""


def inject(**kwargs) -> dict:
    """Programmatic entry point, same convention as the other injection modules.

    The keyword names are the argparse destinations of the CLI flags.
    """
    o = _parser().parse_args([])
    for k, v in kwargs.items():
        setattr(o, k, v)
    return flood(o)


def main() -> int:
    o = _parser().parse_args()
    refusal = _check(o)
    if refusal:
        print(f"[param_flood] REFUSED: {refusal}", file=sys.stderr)
        return 2

    if o.dry_run:
        c = Cadence(o.base_s, o.base_hz, o.durata_s, min(o.hz, CAP_HZ), o.post_s,
                    o.jitter_base, o.jitter_gradino, o.seme, o.jitter_nascita_max_s,
                    o.finta)
        print("DRY RUN, nothing is touched")
        print(f"  target             {o.bersaglio}")
        print(f"  service            {o.bersaglio.rstrip('/')}/get_parameters")
        print(f"  prober node        {o.nome_nodo}")
        for name, duration, hz in c.phases():
            print(f"  phase {name:<8}     {duration:6.1f}s at {hz:6.2f} Hz nominal")
        print(f"  expected requests  {c.hz * c.duration_s:.0f} in the step, cap "
              f"{CAP_HZ:.0f} Hz and {min(o.max_in_volo, CAP_IN_FLIGHT)} in flight")
        print(f"  effectiveness      drop >= {o.calo_minimo:.0%} downstream, "
              f"reference {o.secondi_riferimento:.0f}s in the clean phase")
        print(f"  seed               {c.seed} (birth +{c.birth_jitter_s:.1f}s)")
        print("  pairing            harmless_prober.py --seme "
              f"{c.seed} --hz {c.hz} --durata-s {c.duration_s} "
              f"--base-s {o.base_s} --post-s {o.post_s}   <-- MANDATORY")
        if o.finta:
            print("  SHAM RECORDING: the step is not injected, "
                  "it will exit 3 and will never be a positive")
        return 0

    signal.signal(signal.SIGINT, _flag)
    signal.signal(signal.SIGTERM, _flag)

    try:
        record = flood(o)
    except Exception as e:  # noqa: BLE001 - an error here must not exit 0
        print(f"[param_flood] unexpected error: {e}", file=sys.stderr)
        return 2

    if o.log_file:
        write_log(Path(o.log_file), record)
        print(f"[param_flood] log: {o.log_file}", file=sys.stderr)
    else:
        print(json.dumps(record, indent=2))

    d = record.get("degrado", {})
    print(f"[param_flood] outcome rc={record['return_code']} "
          f"mechanism={d.get('meccanismo_effettivo')} "
          f"effectiveness={d.get('efficacia', {}).get('esito')}: "
          f"{d.get('efficacia', {}).get('criterio')}", file=sys.stderr)
    return int(record["return_code"])


if __name__ == "__main__":
    sys.exit(main())
