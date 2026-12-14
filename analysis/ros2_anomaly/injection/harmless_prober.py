#!/usr/bin/env python3
"""harmless_prober.py: the paired control of param_flood.py.

WHY IT EXISTS, and it is the only reason the parameter flood is worth a
session.
param_flood.py queries the target's /get_parameters at K Hz and measures that
less arrives downstream. On its own that number does not separate two
different explanations:

    (A) the node slows down because we are keeping ITS executor busy by
        querying it, which is the fault we want to inject;
    (B) the node slows down because there is one more client on the DDS
        domain, one more process on the machine and a few thousand more
        messages on the wire, that is because of the DISTURBANCE and not the
        querying.

A reviewer who says (B) is right until a paired arm is put in front of them,
and the campaign has already paid once the price of a result that could not be
defended. This file is that arm: it makes the SAME traffic, at the SAME
cadence, with the SAME parameter names and the same message type, against a
service that costs the target nothing. It measures the SAME downstream drop
with the SAME code. The number that answers (B) is the DIFFERENCE between the
drop of the flood arm and the drop of this arm; the drop of the flood alone is
not a result.

WHICH SERVICE IS "HARMLESS", and why not /rosout.
/rosout is a topic, not a service, and publishing on it is another load, not
the same one. Here the prober brings its own service along: it launches a
child (this same file, --modo servitore) that opens a real ROS 2 node,
`sondatore_innocuo_eco`, and every ROS 2 node already exposes on its own its
/<node>/get_parameters. The child declares the same parameter names as the
target, so the request on the wire is identical byte for byte, and serves it
with the same mutually exclusive default callback group. The work the flood
dumps on the target's executor is dumped here on the executor of a process of
OURS. Same traffic, same client, same serialization cost: only WHO pays the
bill changes.

The server is a separate process on purpose: if the service lived in the same
process as the client, the middleware could take a shortcut and the traffic
would no longer be the same. This way both arms are between two distinct
processes.

WHAT STAYS DIFFERENT, and is written in the log instead of hidden.
The REQUEST is identical; the RESPONSE is not, because the values of the
target's parameters are not ours and do not have the same size. With
--taglia-valore the length of the values gets closer, but it is a declared
approximation and ends up in degrado.limiti of the log. If the byte really
mattered, the way to know is to compare the two traffic totals that the two
logs report, not to trust this line.

The downstream subscriptions are also the same in the two arms, and that is
intended: they cost the target too (one more subscriber to serve), and the
only way for that cost to cancel out in the difference is for it to be
present in both arms.

WHEN TO LAUNCH IT.
Always, every time the flood runs, with the SAME seed and the SAME times: the
seed decides the birth jitter and the sequence of rates, so two arms with
different seeds are not paired, they are two arbitrary runs.

USAGE.
    # paired arm, times and seed taken from the flood log
    python3 harmless_prober.py --hz 50 --durata-s 60 --base-s 120 --post-s 60 \
        --seme 4242 --nomi-da /path/run_flood/anomaly_log.json \
        --log-file /path/run_harmless/anomaly_log.json

    # without the twin's log: names and topic declared by hand
    python3 harmless_prober.py --seme 4242 --parametri a b c \
        --topic-valle /joint_states --log-file .../anomaly_log.json

    # dry run
    python3 harmless_prober.py --seme 4242 --dry-run

EXIT CODES.
    0  never exits from a recording: a control is never a positive.
       Only --modo servitore uses it, which is an internal helper, and --dry-run.
    2  wrong usage, or the traffic was NOT delivered: a control that did not
       make the traffic is worse than no control, because the pairing seems to
       be there and is not.
    3  control executed. It is the normal exit, and it is non-zero on purpose:
       so build_dataset downgrades the run and no reader can count it among
       the positives. The log says degrado.finta = true and
       degrado.meccanismo_effettivo = "controllo_appaiato_nessun_guasto".
    6  the server's service did not appear: the arm does not exist
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

# The cadence, the cannon, the downstream counter and the measurement
# criterion are IMPORTED from the twin arm instead of being copied here. It is
# the same reason why both files exist: if the traffic of the two arms is not
# the same code object, sooner or later a default changes on one side only and
# the difference between the two drops stops measuring the fault.
from ros2_anomaly.injection import param_flood as pf  # noqa: E402

# ROS node names: their prefix is in PROBE_PREFIXES of build_dataset.py, so
# the values stay as they are.
CLIENT_NODE = "sondatore_innocuo"
ECHO_NODE = "sondatore_innocuo_eco"

# Margin beyond the planned duration after which the server shuts itself down.
# It is the safety net against the orphan: a ROS node left alive in the graph
# of a later block is a ghost participant that nobody looks for.
LIFE_MARGIN_S = 120.0


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


# ── The server: the node that pays the bill instead of the target ───────────
def server(o: argparse.Namespace) -> int:
    """Open a ROS 2 node and stay still serving its own get_parameters.

    No service has to be written: every ROS 2 node already exposes the six
    parameter services, in the default callback group, which is exactly the
    mutually exclusive group the flood puts pressure on in the target. Here
    the parameters declared with the same names are enough, because a
    get_parameters on an undeclared name costs less than one on a real name
    and the traffic would no longer be the same.
    """
    import rclpy

    pf.name_process(o.nome_eco)
    rclpy.init(args=[])
    node = rclpy.create_node(o.nome_eco)

    value = "x" * max(0, int(o.taglia_valore))
    declared, skipped = [], []
    for name in (o.parametri or []):
        try:
            node.declare_parameter(name, value)
            declared.append(name)
        except Exception as e:
            # use_sim_time is already declared by rclpy, and a name can be
            # rejected because of its form: it is skipped and named, instead
            # of dying and leaving the arm without a server.
            skipped.append(f"{name}: {e}")
    print(f"[server] node {o.nome_eco}, {len(declared)} parameters declared, "
          f"{len(skipped)} skipped", file=sys.stderr, flush=True)

    end = time.monotonic() + float(o.vita_max_s)
    try:
        while rclpy.ok() and not pf._STOP["now"] and time.monotonic() < end:
            # If the parent is dead, the server has nobody left to serve: it is
            # the third net, after the parent's terminate and the life cap.
            if o.pid_padre and not _alive(int(o.pid_padre)):
                break
            rclpy.spin_once(node, timeout_sec=0.2)
    finally:
        try:
            node.destroy_node()
        except Exception:
            pass
        try:
            rclpy.shutdown()
        except Exception:
            pass
    return 0


def _start_server(o: argparse.Namespace, names: list[str], life_s: float):
    """Launch the server as a child process of this same file.

    It must stay a separate process: inside the same process as the client the
    middleware can deliver without going through the transport, and the
    traffic of the harmless arm would no longer be that of the flood arm. The
    command line contains this file's name ('harmless_prober.py'), so
    PATTERN_SONDE of run_block.sh must list it to find it and stop it like all
    the other probers.
    """
    cmd = [sys.executable, str(Path(__file__).resolve()),
           "--modo", "servitore",
           "--nome-eco", o.nome_eco,
           "--taglia-valore", str(o.taglia_valore),
           "--pid-padre", str(os.getpid()),
           "--vita-max-s", f"{life_s:.1f}"]
    clean = [n for n in names if n and not n.startswith("-")]
    if clean:
        cmd += ["--parametri", *clean]
    return subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def _stop_server(child) -> dict:
    """Restore: the child does not outlive this process, in any case.

    The outcome keys and texts are written to the log and stay as they are.
    """
    outcome = {"pid": None, "spento": True, "come": "nessun figlio"}
    if child is None:
        return outcome
    outcome["pid"] = child.pid
    if child.poll() is not None:
        outcome["come"] = f"gia' uscito con {child.returncode}"
        return outcome
    child.terminate()
    try:
        child.wait(timeout=5)
        outcome["come"] = "SIGTERM"
        return outcome
    except subprocess.TimeoutExpired:
        pass
    child.kill()
    try:
        child.wait(timeout=5)
        outcome["come"] = "SIGKILL"
    except subprocess.TimeoutExpired:
        outcome["spento"] = False
        outcome["come"] = "NON spento: guardare a mano"
    return outcome


# ── Names and topic: inherited from the twin, not reinvented ────────────────
def _from_twin_log(path: str) -> tuple[list[str], str | None, str]:
    """Parameter names and downstream topic chosen by the flood arm.

    Inheriting them is the only way for the two arms to measure the same
    thing: the flood chooses the downstream topic live, on the observed rate,
    and a prober that measured another one would produce a number not
    comparable with the twin's, that is an apparent pairing. The source texts
    are written to the log and stay as they are.
    """
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        return [], None, f"registro gemello illeggibile ({path}): {e}"
    anomalies = data.get("anomalies") or []
    if not anomalies:
        return [], None, f"registro gemello senza anomalie: {path}"
    degradation = anomalies[0].get("degrado") or {}
    names = list((degradation.get("parametri") or {}).get("nomi") or [])
    topic = ((degradation.get("efficacia") or {}).get("valle") or {}).get("topic")
    return names, topic, f"ereditati dal registro gemello {path}"


def _names_and_topic(o: argparse.Namespace) -> tuple[list[str], str | None, str]:
    if o.parametri:
        return list(o.parametri), o.topic_valle, "lista esplicita da riga di comando"
    if o.nomi_da:
        names, topic, source = _from_twin_log(o.nomi_da)
        if names:
            return names, (o.topic_valle or topic), source
        # The twin is there but cannot be read: we go on with generated names
        # and SAY so, because a pairing with different names stays an
        # imperfect but declared pairing, while silence here cannot be
        # recovered any more.
        generated = [f"parametro_innocuo_{i:02d}" for i in range(o.n_parametri)]
        return generated, o.topic_valle, source + " -> nomi generati"
    generated = [f"parametro_innocuo_{i:02d}" for i in range(o.n_parametri)]
    return generated, o.topic_valle, "nomi generati: nessun gemello dichiarato"


# ── The harmless arm ────────────────────────────────────────────────────────
def control(o: argparse.Namespace) -> dict:
    """Run the harmless traffic and return the record for the log."""
    import rclpy
    from rcl_interfaces.srv import GetParameters
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy

    hz = min(float(o.hz), pf.CAP_HZ)
    cap_applied = hz < float(o.hz)
    cadence = pf.Cadence(
        base_s=o.base_s, base_hz=o.base_hz, duration_s=o.durata_s, hz=hz,
        post_s=o.post_s, jitter_base=o.jitter_base, jitter_step=o.jitter_gradino,
        seed=o.seme, birth_jitter_max_s=o.jitter_nascita_max_s, sham=False)

    names, requested_topic, names_source = _names_and_topic(o)
    life = sum(d for _, d, _ in cadence.phases()) + LIFE_MARGIN_S

    comm = pf.name_process(o.nome_nodo)
    child = _start_server(o, names, life)

    rclpy.init(args=[])
    node = rclpy.create_node(o.nome_nodo)
    service = f"/{o.nome_eco.lstrip('/')}/get_parameters"
    client = node.create_client(GetParameters, service)

    code = 3
    reason = ""
    marks: dict = {}
    delays: dict[str, list[float]] = {}
    downstream = pf.Downstream()
    subscriptions: list = []
    cannon = None
    downstream_topic = None
    start_ns = end_ns = time.time_ns()
    shutdown: dict = {}

    try:
        if not client.wait_for_service(timeout_sec=o.attesa_servizio_s):
            return _record(o, cadence, 6, start_ns, end_ns, None, {}, {},
                           f"{service} non e' comparso in {o.attesa_servizio_s}s: "
                           "il servitore non e' partito, il braccio non esiste",
                           names, names_source, cap_applied, comm, {}, child)

        qos = QoSProfile(depth=o.profondita_valle,
                         history=HistoryPolicy.KEEP_LAST,
                         reliability=ReliabilityPolicy.BEST_EFFORT)
        candidates: list[tuple[str, str | None]] = []
        if requested_topic:
            candidates = [(requested_topic, None)]
        elif o.bersaglio:
            # Querying the GRAPH costs the target nothing; the subscriptions
            # we open afterwards do, and that is exactly why they must be
            # there in both arms.
            candidates = pf.target_topics(node, o.bersaglio, o.max_topic_valle)
        known_types = dict((t, ti[0]) for t, ti in node.get_topic_names_and_types() if ti)
        for topic, msg_type in candidates:
            msg_type = msg_type or known_types.get(topic)
            if msg_type is None:
                continue
            try:
                subscriptions.append(node.create_subscription(
                    pf.resolve_type(msg_type), topic, downstream.callback(topic), qos))
                downstream.register(topic)
            except Exception:
                continue

        def build():
            req = GetParameters.Request()
            req.names = list(names)
            return req

        cannon = pf.Cannon(node, client, build, o.max_in_volo,
                           o.timeout_richiesta_s)
        downstream_topic, reason = pf.run_cadence(
            node, cannon, cadence, marks, delays, downstream,
            o.secondi_riferimento, requested_topic)

        # Here too start_ns/end_ns delimit ONLY the central phase. There is no
        # fault inside, and the record says so plainly: they are needed because
        # the paired analysis must be able to cut the two runs at the same
        # point of their cycle.
        if "gradino" in marks and "ns1" in marks["gradino"]:
            start_ns, end_ns = marks["gradino"]["ns0"], marks["gradino"]["ns1"]
        else:
            start_ns = marks.get("base", {}).get("ns0", start_ns)
            end_ns = time.time_ns()
    finally:
        if cannon is not None:
            cannon.close()
        for sub in subscriptions:
            try:
                node.destroy_subscription(sub)
            except Exception:
                pass
        for close in (lambda: node.destroy_client(client),
                      node.destroy_node, rclpy.shutdown):
            try:
                close()
            except Exception:
                pass
        shutdown = _stop_server(child)

    counts = cannon.counts if cannon else {}
    per_phase = cannon.per_phase if cannon else {}
    _, note, measures = pf._evaluate(o, cadence, downstream, downstream_topic, marks,
                                     per_phase)
    measures["ritardo_pompa"] = {
        f: {"mediana_ms": round(pf._quantile([x * 1000 for x in v], 0.5), 3),
            "p95_ms": round(pf._quantile([x * 1000 for x in v], 0.95), 3), "n": len(v)}
        for f, v in delays.items()}
    measures["rtt_per_fase"] = {
        f: {"mediana_ms": round(pf._quantile(v, 0.5), 3),
            "p95_ms": round(pf._quantile(v, 0.95), 3), "n": len(v)}
        for f, v in (cannon.rtt_ms if cannon else {}).items()}

    delivered = (measures.get("dose") or {}).get("frazione_erogata", 0.0)
    if reason:
        # Interrupted: the traffic is not complete, so the arm is not usable as
        # a control. Better to know it from the exit code than to discover it
        # by comparing two drops built on different durations.
        code = 2
    elif delivered < o.dose_minima:
        code = 2
        # The reason is written to the log and stays as it is.
        reason = (f"traffico NON erogato: {delivered:.0%} delle richieste previste "
                  f"(minimo {o.dose_minima:.0%}). Il controllo appaiato non vale, "
                  "e il flood gemello resta senza risposta all'obiezione del "
                  "disturbo generico")
    if not shutdown.get("spento", True):
        code = 2
        reason = (reason + " | " if reason else "") + shutdown.get("come", "")

    return _record(o, cadence, code, start_ns, end_ns, cannon, counts, measures,
                   reason or note, names, names_source, cap_applied, comm,
                   shutdown, child)


def _record(o, cadence: "pf.Cadence", code: int, start_ns: int, end_ns: int,
            cannon, counts: dict, measures: dict, note: str, names: list[str],
            names_source: str, cap_applied: bool, comm: str,
            shutdown: dict, child) -> dict:
    """Same format as the twin, with the control mark well in sight.

    Keys and text values are on-disk content and stay as they are.
    """
    degradation = {
        "meccanismo": "sondatore_innocuo",
        # The census of mechanisms reads THIS key: a control that declared
        # itself "client_get_parameters" like the flood would disappear among
        # the positives at the first count.
        "meccanismo_effettivo": "controllo_appaiato_nessun_guasto",
        "ripiego": False,
        "ripieghi_tentati": [],
        # finta=true and rc=3 say the same thing in two different places on
        # purpose: the exit code is enough for build_dataset, the field is
        # enough for whoever reads the log without knowing anything about the
        # codes.
        "finta": True,
        "parametri": {
            "servizio": f"/{o.nome_eco.lstrip('/')}/get_parameters",
            "hz_richiesto": o.hz,
            "hz_applicato": min(float(o.hz), pf.CAP_HZ),
            "tetto_hz": pf.CAP_HZ,
            "tetto_applicato": cap_applied,
            "max_in_volo": min(int(o.max_in_volo), pf.CAP_IN_FLIGHT),
            "timeout_richiesta_s": o.timeout_richiesta_s,
            "nomi": names,
            "n_nomi": len(names),
            "fonte_nomi": names_source,
            "taglia_valore": o.taglia_valore,
        },
        "cadenza": cadence.description(),
        "traffico": {**counts, "per_fase": (cannon.per_phase if cannon else {})},
        "efficacia": {
            # "esito" is neither morde nor non_morde: this arm does not try to
            # bite. The drop it measures serves only to be SUBTRACTED from the
            # twin's.
            "esito": "controllo_appaiato",
            "criterio": note,
            "dove": ("stesso calo a valle del gemello, misurato con lo stesso "
                     "codice: il risultato e' la differenza fra i due, non "
                     "questo numero da solo"),
            **measures,
        },
        "appaiamento": {
            "gemello": "param_flood.py",
            "coppia": o.coppia,
            "registro_gemello": o.nomi_da,
            "seme_condiviso": cadence.seed,
            "obbligatorio": True,
        },
        "servitore": {
            "nodo": o.nome_eco,
            "pid": (child.pid if child is not None else None),
            "spegnimento": shutdown,
        },
        "limiti": [
            "la RICHIESTA e' identica a quella del gemello (stessi nomi, stesso "
            "tipo di messaggio); la RISPOSTA no, perche' i valori dei parametri "
            "del bersaglio non sono i nostri: --taglia-valore ne avvicina la "
            "lunghezza, non la eguaglia",
            "il servitore e' un processo in piu' sulla macchina, quindi questo "
            "braccio costa un pelo piu' CPU di sistema del gemello; e' il "
            "prezzo di avere il servizio in un processo separato, che serve a "
            "non far accorciare la strada al middleware",
        ],
        "ripristino": {
            "necessario": True,
            "che_cosa": "il processo servitore",
            "esito": shutdown,
        },
        "protocollo": {
            "base_oscillante": True,
            "seme": cadence.seed,
            "jitter_nascita_s": round(cadence.birth_jitter_s, 3),
            "coda_minima_s": pf.MIN_TAIL_S,
        },
        "ambiente": {"pid": os.getpid(), "comm": comm, "python": sys.version.split()[0]},
    }
    fault_type = o.tipo_anomalia or "sondatore_innocuo"
    return {
        "anomaly_type": fault_type,
        "command": (f"sondatore_innocuo.py --hz {o.hz} --durata-s {o.durata_s} "
                    f"--seme {o.seme}"),
        "start_ns": start_ns,
        "end_ns": end_ns,
        "duration_seconds": (end_ns - start_ns) / 1e9,
        "start_iso": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(start_ns / 1e9)),
        "end_iso": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(end_ns / 1e9)),
        # The culprit does not exist: here no node is degraded, and writing the
        # twin's target inside target would make it a culprit for any reader
        # who does not open the degrado field.
        "target": {"node_name": None, "process_name": None,
                   "nota": "controllo appaiato: nessun bersaglio, nessun colpevole"},
        "return_code": code,
        "stdout_tail": note,
        "stderr_tail": "" if code == 3 else note,
        "degrado": degradation,
        "note": ("CONTROLLO APPAIATO del flood di parametri: stesso traffico, "
                 "stessa cadenza, servizio che al bersaglio non costa niente. "
                 "return_code 3 e' l'uscita normale e vuol dire che questa run "
                 "NON e' un positivo."),
    }


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modo", choices=("client", "servitore"), default="client",
                   help="servitore (server) is the internal helper, it is not launched by hand")
    p.add_argument("--nome-nodo", default=CLIENT_NODE)
    p.add_argument("--nome-eco", default=ECHO_NODE)
    p.add_argument("--bersaglio", default=None,
                   help="only to choose the same downstream topics as the twin; "
                        "its /get_parameters is NEVER called")
    # Cadence: the same names and the same defaults as the twin, because the
    # command line of the two arms is written by copying.
    p.add_argument("--hz", type=float, default=50.0)
    p.add_argument("--durata-s", type=float, default=60.0)
    p.add_argument("--base-hz", type=float, default=2.0)
    p.add_argument("--base-s", type=float, default=120.0)
    p.add_argument("--post-s", type=float, default=60.0)
    p.add_argument("--jitter-base", type=float, default=0.35)
    p.add_argument("--jitter-gradino", type=float, default=0.10)
    p.add_argument("--jitter-nascita-max-s", type=float, default=30.0)
    p.add_argument("--seme", type=int, default=0,
                   help="MUST be the same as the twin's, otherwise the two "
                        "arms are not paired")
    p.add_argument("--nomi-da", default=None,
                   help="anomaly_log.json of the twin: the parameter names and "
                        "the downstream topic already chosen come from there")
    p.add_argument("--parametri", nargs="*", default=None)
    p.add_argument("--n-parametri", type=int, default=8)
    p.add_argument("--taglia-valore", type=int, default=32,
                   help="length of the values declared on the server")
    p.add_argument("--max-in-volo", type=int, default=16)
    p.add_argument("--timeout-richiesta-s", type=float, default=5.0)
    p.add_argument("--attesa-servizio-s", type=float, default=15.0)
    p.add_argument("--topic-valle", default=None)
    p.add_argument("--max-topic-valle", type=int, default=6)
    p.add_argument("--profondita-valle", type=int, default=50)
    p.add_argument("--secondi-riferimento", type=float, default=30.0)
    p.add_argument("--frazione-misura", type=float, default=0.6)
    p.add_argument("--calo-minimo", type=float, default=0.20)
    p.add_argument("--tasso-minimo-riferimento", type=float, default=1.0)
    p.add_argument("--dose-minima", type=float, default=0.80)
    p.add_argument("--consenti-code-corte", action="store_true")
    p.add_argument("--coppia", default=None,
                   help="label of the flood/harmless pair, to find them again")
    p.add_argument("--tipo-anomalia", default=None)
    p.add_argument("--log-file", default=None)
    p.add_argument("--dry-run", action="store_true")
    # Only for --modo servitore.
    p.add_argument("--pid-padre", type=int, default=0, help=argparse.SUPPRESS)
    p.add_argument("--vita-max-s", type=float, default=600.0,
                   help=argparse.SUPPRESS)
    return p


def _check(o: argparse.Namespace) -> str:
    if o.hz <= 0 or o.durata_s <= 0:
        return "--hz and --durata-s must be positive"
    if o.base_hz <= 0:
        return ("--base-hz must be positive: the harmless arm must have the "
                "same oscillating base as the twin, otherwise the two are not "
                "comparable even in the clean phase")
    if not o.consenti_code_corte and (o.base_s < pf.MIN_TAIL_S
                                      or o.post_s < pf.MIN_TAIL_S):
        return (f"--base-s and --post-s must be at least {pf.MIN_TAIL_S:.0f}s, "
                "as in the twin")
    return ""


def inject(**kwargs) -> dict:
    """Programmatic entry point, same convention as the other injection modules.

    The keyword names are the argparse destinations of the CLI flags.
    """
    o = _parser().parse_args([])
    for k, v in kwargs.items():
        setattr(o, k, v)
    return control(o)


def main() -> int:
    o = _parser().parse_args()

    signal.signal(signal.SIGINT, pf._flag)
    signal.signal(signal.SIGTERM, pf._flag)

    if o.modo == "servitore":
        return server(o)

    refusal = _check(o)
    if refusal:
        print(f"[harmless_prober] REFUSED: {refusal}", file=sys.stderr)
        return 2

    if o.dry_run:
        c = pf.Cadence(o.base_s, o.base_hz, o.durata_s, min(o.hz, pf.CAP_HZ),
                       o.post_s, o.jitter_base, o.jitter_gradino, o.seme,
                       o.jitter_nascita_max_s, False)
        names, topic, source = _names_and_topic(o)
        print("DRY RUN, nothing is touched")
        print(f"  client node        {o.nome_nodo}")
        print(f"  server node        {o.nome_eco}  (child process)")
        print(f"  service called     /{o.nome_eco.lstrip('/')}/get_parameters "
              "<-- NOT the target")
        for name, duration, hz in c.phases():
            print(f"  phase {name:<8}     {duration:6.1f}s at {hz:6.2f} Hz nominal")
        print(f"  names              {len(names)} ({source})")
        print(f"  downstream topic   {topic or 'to be chosen live'}")
        print(f"  seed               {c.seed} (birth +{c.birth_jitter_s:.1f}s)")
        print("  expected exit      3: a control is never a positive")
        return 0

    try:
        record = control(o)
    except Exception as e:  # noqa: BLE001 - never exit 0 on an error
        print(f"[harmless_prober] unexpected error: {e}", file=sys.stderr)
        return 2

    if o.log_file:
        pf.write_log(Path(o.log_file), record)
        print(f"[harmless_prober] log: {o.log_file}", file=sys.stderr)
    else:
        print(json.dumps(record, indent=2))

    d = record.get("degrado", {})
    print(f"[harmless_prober] outcome rc={record['return_code']} "
          f"mechanism={d.get('meccanismo_effettivo')} "
          f"effectiveness={d.get('efficacia', {}).get('esito')}: "
          f"{d.get('efficacia', {}).get('criterio')}", file=sys.stderr)
    return int(record["return_code"])


if __name__ == "__main__":
    sys.exit(main())
