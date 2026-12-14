"""
anomaly_injector.py: typed anomaly injection for Phase 3.

Wraps stress-ng / tc / ros2 / signals into a uniform interface so
run_one.sh can fire a known anomaly type with one CLI flag instead
of hand-crafted shell commands.

Each injection blocks until the anomaly is done. Exception,
anti-oracle protocol: for the dummy node anomalies (the corr_* family and
cpu_creep) the dummy node process is left ALIVE at the end of the degradation and
run_block.sh stops it after the recording stops; this script returns as soon
as the dummy node's internal log is written. The dummy node warm-up also gets a random
jitter per run (seed in the log, --jitter-seed to reproduce it), so the birth
of the derived d30_* columns is never in phase with the fault onset. The
choices live in the targets yaml (node_baseline_seconds,
baseline_jitter_max_seconds, post_run_seconds).

Since (check of block 15, check (c) FAIL): --anticipo-s ADDS
seconds to the dummy node warm-up. run_block.sh launches this script RIGHT after
the recording starts, passing --anticipo-s equal to the clean seconds, so the
BIRTH of the dummy node coincides with the start of the recording and its presence
carries no information about the label, while the onset stays where it was
(lead + baseline + jitter after the start). Default 0 = behaviour identical to
before for any other caller.

ANTI-POSITION PROTOCOL. The jitter moves the onset but
NOT the position of the fault inside the recording, because the tail after the
fault was fixed at 120-130 s and the two shifts cancelled out: in the 30
honest runs the segment always ended 12 or 13 windows from the end and always
lasted 31 windows (standard deviation of the start fraction 0.0172). A score
that looks only at the clock got 0.6999 VUS-PR and an oracle that knows only
the typical shape of the labels got 1.0000. The measurement had an independent
check.

The remedy is THREE INDEPENDENT draws, each with its own seed written in the
manifest run by run, exactly as is already done for baseline_jitter_seed:

    attesa_s   wait, from the start of the recording to the onset (replaces
               node_baseline_seconds + jitter)
    durata_s   how long the degradation lasts (replaces duration_seconds)
    coda_s     tail, how long the recording goes on AFTER the fault:
               run_block.sh reads it from the plan and sleeps it instead of
               POST_MIN

The intervals live in the targets yaml (key protocollo_posizione, general plus
optional per-type overrides), not here: here there is only the mechanism.
Three declared modes, chosen with --modo-posizione:

    completo    all three draws
    economico   only the tail; wait and duration stay those
    fisso       no draw: the onset after the baseline and the jitter

THE DEFAULT IS completo, chosen on the measured menu (position oracle 0.687
against 0.874 for economico and 1.000 without the protocol). It is not
written in here: the targets yaml declares it, key
protocollo_posizione.modo_predefinito, and this script reads it. This way the
collection mode lives in ONE place only, the same that declares the intervals,
and changing it does not mean remembering four files. Without that key the
fallback is DEFAULT_POSITION_MODE below.

The mode used and the three seeds end up in the "protocollo" field of the log
and so in the manifest: a recording can be redone identically by passing the
same seeds.

REPEATABILITY IN ALL THREE MODES (repair). The adversarial
acceptance test measured that in economico and in fisso the wait ALSO depended
on the 0-200 jitter, which nobody seeded: three calls with the same
--seme-posizione gave 704.8 / 668.0 / 803.7 seconds of wait. In completo the
defect was not there because the jitter is off there. Now the jitter seed is
derived from the position master seed like the three draws (name "jitter"), so
ONE number governs all the randomness of the run and three calls with the same
seed give three identical plans in all three modes. --jitter-seed still wins,
for whoever wants to redo a single draw.

The script writes:

    - anomaly_log.json       structured record (type, command, start_ns,
                             end_ns, duration_seconds, target if any, plus
                             the optional "protocollo" field with seed and
                             jitter, and the optional
                             "sonda" field with the effectiveness verdict read
                             from the log of degrading_node_cpp: old readers
                             ignore both)

The log is consumed by ros2_anomaly.evaluation.labeller via --anomaly-log to
convert real start/end nanoseconds into window_id ranges automatically.

Supported types:

    cpu_burst_60s           1 minute of full-CPU load
    cpu_drift_5min          5 min ramp from 5% to ~80% load (in STEPS: L1 sees it)
    cpu_creep               ramp at +3%/min = +0.5 points per window: below the
                            L1 band by construction. It is the L3 anomaly.
    cpu_pulse_5s            5s of full-CPU load
    cpu_pulse_15s           15s of full-CPU load
    ram_exhaust_90s         90s of ~2GB allocation pressure
    io_disk_90s             90s of disk I/O thrashing
    network_throttle_60s    60s of artificial 100kbit/s on loopback
    kill_controller         deactivate a controller via lifecycle
    freeze_node_30s         SIGSTOP a process for 30s, then SIGCONT
    topic_spike             spam a ROS topic at 1kHz for 60s

Node-level types (Phase 5). These hit one node instead of the whole
host, so detecting them is not enough: the interesting question is
whether L1 points at the right node.

    hri_memory_leak         RAM grows 50 MB/s up to 2 GB in one process
    node_cpu_runaway        one process pins one core for 60s
    callback_slowdown       a subscriber sleeps 500ms inside its callback
    callback_correlation    pair (cb_p95_us, cb_mean_us): occasional stalls
    corr_publish_ratio      pair (pub_count, cb_count): dropped outputs
    corr_cpu_per_message    pair (cpu_pct_mean, cb_count): cost per message
    corr_thread_leak        pair (cpu_pct_mean, num_threads_mean): a pool that
                            accumulates idle workers
    corr_broken_link        pub of one node vs cb of another: broken link
      The five corr_* break a RELATIONSHIP while leaving every metric inside
      its L1 band: they are the only ones a univariate detector cannot see by
      construction.
    tf_publisher_drop       SIGSTOP a non-critical tf publisher for 30s
    topic_subscriber_storm  one node subscribes to 200+ topics at once

Usage:
    python3 ros2_anomaly/injection/anomaly_injector.py \\
        --type cpu_burst_60s \\
        --log-file /path/to/anomaly_log.json \\
        --targets-yaml configs/faults/tiago_pro.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shlex
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import yaml

from ros2_anomaly.config import REPO_ROOT

# The node-level injector scripts are siblings of this module; the shell script
# tf_publisher_drop.sh lives in robot/ of the repository checkout.
REALISTIC_DIR = Path(__file__).resolve().parent
TF_PUBLISHER_DROP_SH = REPO_ROOT / "robot" / "tf_publisher_drop.sh"


@dataclass
class AnomalyResult:
    anomaly_type: str
    command: str | None
    start_ns: int
    end_ns: int
    duration_seconds: float
    target: dict | None
    return_code: int
    stdout_tail: str
    stderr_tail: str
    # Anti-oracle protocol: warm-up with jitter and dummy node
    # survival. ADDITIONAL, optional field: the logs already collected do not
    # have it and no downstream reader requires it, so the schema stays
    # backward compatible (build_dataset and the labeller read only the keys
    # they know). The field names are written to anomaly_log.json by asdict.
    protocollo: dict | None = field(default=None)
    # Verdict of the C++ dummy node (problem P3 of the protocol
    # review). degrading_node_cpp writes into its own --log-file, besides
    # start_ns/end_ns, the "efficacia" field (morde / non_morde) with the
    # effective mechanism, the fallback, the reason it did not bite and the
    # measurements before/during (degrading_node.cpp, write_log). Copying only
    # start_ns, end_ns and pid would leave the verdict in a temporary file that
    # nobody archives; and with post_run_seconds > 0 the dummy node stays alive
    # after the degradation and its exit code (3 = did not bite) arrives AFTER
    # this process has already written the log, so not even that would be
    # visible. _run_degrading rereads the dummy node log and copies it here, with the path
    # read and the outcome of the read. ADDITIONAL, optional field like
    # "protocollo": None for the anomalies without a C++ dummy node and for old
    # logs, and no downstream reader requires it (verify_run.py, the labeller
    # and build_dataset read the keys by name).
    sonda: dict | None = field(default=None)


# ── Protocol jitter (anti-oracle) ─────────────────────────
#
# The dummy node was always born exactly node_baseline_seconds before the onset, so
# its d30_* columns were born EXACTLY at the onset: their mere presence was a
# perfect oracle (VUS-PR 1.0). A uniform jitter in
# [0, baseline_jitter_max_seconds] is added to the warm-up, drawn ONCE per
# injector process (that is once per run) from a reproducible seed that ends
# up in the log. The magnitudes live in the targets yaml, not here: here there
# is only the mechanism.
#
# "origine" says WHERE the seed comes from, and it serves to read
# a manifest without guessing: "esplicito" is --jitter-seed, "derivato dal
# seme master di posizione" is the repeatability repair below, "urandom" is
# neither and means that run will NOT be redone identically. The keys of this
# dict are read and reset by tests/data and the values end up in the manifest.
_JITTER: dict = {"seed": None, "u": None, "origine": "", "esplicito": False}

# Lead at the start of the recording. It holds for the whole
# injector process, like the jitter: main() sets it from --anticipo-s and it
# is ADDED to the warm-up of every dummy node of the run. Zero = no lead, that is
# the behaviour.
_LEAD: dict = {"s": 0.0}

# ── Twin arms ──────────────────────────────────────────
#
# In the same campaign the same fault is injected twice, once on the dummy node and
# once on a node of the stack (ros2_anomaly/injection/real_node_degradation.py),
# with the same protocol and the same three position draws: only one thing
# changes, who gets sick. The measurement that answers the objection "the sick
# one is always one of our dummy nodes" is the PAIRED difference between the two
# rows, and pairing them requires both to say in the manifest which arm they
# belong to and which pair they are part of.
#
# This process is always the DUMMY NODE arm: it is the only thing it can do. The
# value is written anyway, explicitly, instead of letting it be inferred from
# the absence of the other: a row without an arm label, six months from now,
# cannot be told apart from a row collected before the arms existed.
_TWINS: dict = {"braccio": "sonda", "coppia": None}


def _init_jitter(seed: int | None = None, origine: str = "",
                 esplicito: bool = False) -> None:
    # The parameter names `origine` and `esplicito` are kept: callers in
    # tests/data pass `esplicito=` by keyword. The origin strings stored below
    # end up in the manifest (baseline_jitter_seme_origine) and stay as they are.
    if seed is None:
        seed = int.from_bytes(os.urandom(4), "big")
        origine = origine or "urandom (nessun seme dato: run non ripetibile)"
    _JITTER["seed"] = int(seed)
    _JITTER["u"] = random.Random(int(seed)).random()
    _JITTER["origine"] = origine or "esplicito (--jitter-seed)"
    _JITTER["esplicito"] = bool(esplicito)
    print(f"[anomaly_injector] baseline jitter: seed={_JITTER['seed']} "
          f"u={_JITTER['u']:.6f} origin={_JITTER['origine']}",
          file=sys.stderr)


# ── Anti-position protocol ───────────────────────────────
#
# Three independent draws, one seed each. The state is per PROCESS, like the
# jitter: one injector process = one run, so the drawn values are the same
# wherever the plan is asked for within the run (for example corr_broken_link
# asks for the plan twice, once for the sink and once for the producer, and
# the two MUST coincide). The keys of this dict are read by tests/data and
# check_fault_position.py and stay as they are.
_POSITION: dict = {
    "modo": "completo",
    "seme_master": None,
    "semi": {},          # attesa / durata / coda -> seed
    "valori": {},        # attesa / durata / coda -> drawn seconds
    "intervalli": {},    # attesa / durata / coda -> (min, max)
    "attivo": False,     # False = no interval declared: fixed mode
    "motivo_spento": "",
    # The drawn target, empty when the type declares no bersagli_ammessi:
    # node, seed, candidates.
    "bersaglio": {},
}

# ── The minimum constraints, measured and not chosen by eye ──────────
#
# None of these three numbers is a preference: each is the point where an
# existing guarantee breaks. They are here, with their reason, because a draw
# interval lower than this produces data that the anti-oracle checker rejects,
# and the rejection would arrive when the campaign is over.
#
# MIN_WAIT_S = 400. Two guarantees fall before it.
#   (1) check_protocol.py check (a): the birth of the dummy node's d30_* columns
#       must be at least MIN_DIST_FINESTRE = 4 windows from the onset. The d30
#       are born 30 windows after the dummy node, that is 300 s after the start of
#       the recording: with a wait between 270 and 330 s the distance drops
#       below 4 and the run FAILS. With a wait below 260 s the d30 are born
#       INSIDE the labelled segment.
#   (2) build_dataset.py --min-pre-windows (default 12): below 120 s of wait
#       the run does not even produce P0 and disappears from the L2 lane.
#   400 s = 40 clean windows: the d30 are born 10 windows before the onset
#   and the P0 reference has 10 valid d30 observations. It is little (today
#   they are 36-54) but it is a declared WARNING of check_protocol for the
#   __pre references, not a FAIL: see the note in the SUMMARY.
MIN_WAIT_S = 400.0
# MIN_DURATION_S = 200. The degradation had been raised from 60 to 300 s
# because with 7 labelled windows no sequential method accumulates evidence
# (0 detections out of 25). 200 s = 20 windows. Below it,
# the reason why duration_seconds is 300 and not 60 breaks.
MIN_DURATION_S = 200.0
# MIN_OVERT_DURATION_S = 15. THE MINIMUM OF THE FAMILY OF OVERT FAULTS ON A
# REAL NODE, and it is not a loosening of the guarantee above: it
# is the recognition that that guarantee belongs to another family.
# The 200 s defend the SEQUENTIAL methods, that is L2 and L3, which accumulate
# nothing on 7 labelled windows. The four overt faults on a real node serve
# L1, which judges one window at a time and does not accumulate: for it a
# 200 s fault is not an overt fault, and the four machine-wide overt types
# these are taken from last 15, 30, 60 and 90 s.
# The minimum applies ONLY to the types that declare family: franco_nodo_vero
# in the targets yaml, and for all the others it stays 200: whoever lowers the
# duration of a dummy node keeps being stopped.
MIN_OVERT_DURATION_S = 15.0
OVERT_FAMILY = "franco_nodo_vero"
# MIN_TAIL_S = 60. check_protocol.py check (a) on the DEATH: the last window
# in which the dummy node appears must be at least 4 windows from the end of the
# segment. The dummy node lives until the recording stops, so the distance IS the
# tail in windows: below 40 s the run FAILS. 60 s = 6 windows, two of margin.
MIN_TAIL_S = 60.0
# The dummy node must SURVIVE the whole tail: post_run_seconds is the self-shutdown
# cap counted from the end of the degradation, so it must stay above the
# maximum tail with a margin. Without this check a long tail would make the
# dummy node die BEFORE the recording stops, and its death would carry information
# about the label again: it is exactly the oracle that post_run_seconds exists
# to remove.
SURVIVAL_MARGIN_S = 60.0

_DRAW_NAMES = ("attesa", "durata", "coda")

# The name of the target draw. It is NOT in _DRAW_NAMES, on purpose: that tuple
# decides which intervals are read from the yaml, which *_seme and
# *_intervallo_s keys end up in the plan and which minimums are checked. The
# target is not an interval, and its seed is derived by name like the others,
# so for the same master seed wait, duration and tail are identical with the
# bersagli_ammessi key and without it.
# A fixed seed label: see the note above _derived_seed.
TARGET_DRAW_NAME = "bersaglio"

POSITION_MODES = ("completo", "economico", "fisso")

# ── The DEFAULT mode ───────────────────────────────────────────
#
# completo, because it is the only one of the three recipes that moves the
# position oracle: 0.687 against 0.874 for economico and 0.883 for the middle
# one, with today's 1.000 as the starting point. It costs about 28 hours for 42
# recordings against the 20 of economico, and the choice to pay them was
# taken on the measured menu.
#
# This is the FALLBACK, not the declaration: the declaration lives in the
# targets yaml (protocollo_posizione.modo_predefinito) because that is where
# the intervals of the three draws already live, and a collection protocol
# described in two places sooner or later contradicts itself. It applies only
# to the yaml files that do not declare the key.
DEFAULT_POSITION_MODE = "completo"


def default_mode(targets: dict) -> str:
    """The mode declared by the catalogue, or the fallback if it declares none."""
    m = (targets.get("protocollo_posizione") or {}).get("modo_predefinito")
    if m is None:
        return DEFAULT_POSITION_MODE
    m = str(m).strip()
    if m not in POSITION_MODES:
        # No silent choice in place of whoever wrote the yaml: a typo here
        # would change the protocol of a whole campaign.
        raise ValueError(
            f"protocollo_posizione.modo_predefinito is '{m}' in the targets "
            f"yaml, and it is not one of the declared modes "
            f"({', '.join(POSITION_MODES)})")
    return m


# Fixed seed labels. The strings that enter the seeds of the draws are words
# of the archive and never change, whatever the identifiers around them are
# called: "attesa", "durata" and "coda" for the three position draws,
# "bersaglio" for the drawn target (TARGET_DRAW_NAME) and "jitter" for the
# baseline jitter. A different label moves every drawn position, and the
# plans of the recorded blocks could no longer be redone;
# tests/injection/test_seed_labels.py checks them against plans of the
# recording.
def _derived_seed(master: int, name: str) -> int:
    """Seed of one draw, derived from the master in a stable way.

    Derived and not drawn in sequence: so the three streams stay independent
    even if one day one is added or removed, and the seed of each can be
    passed on its own to redo a recording changing a single draw.
    """
    h = hashlib.sha256(f"{int(master)}:{name}".encode("utf-8")).digest()
    return int.from_bytes(h[:4], "big")


def position_intervals(targets: dict, fault_type: str) -> dict | None:
    """The intervals of the three draws for this type, from the targets yaml.

    General key `protocollo_posizione` at the top level of the yaml, plus
    optional overrides inside the type. The overrides are not a whim:
    cpu_creep needs a longer wait (the calibration of the L3 p-values wants at
    least 600 s of clean data) and a long ramp (it must leave the band on its
    own), so its intervals cannot be those of the corr_*.

    Returns None if the yaml does not declare them: in that case the position
    protocol is OFF and the behaviour is the one without position draws. It serves not to
    change silently the meaning of a targets yaml without this key.
    """
    general = (targets.get("protocollo_posizione") or {})
    if not general:
        return None
    local = ((targets.get(fault_type) or {}).get("protocollo_posizione") or {})
    out = {}
    for name in _DRAW_NAMES:
        v = local.get(f"{name}_s", general.get(f"{name}_s"))
        if v is None or len(v) != 2:
            return None
        out[name] = (float(v[0]), float(v[1]))
    # The tail of the economico mode is narrower than that of the completo
    # mode, and has its own key: in economico the tail is the only thing that
    # is drawn, so it can cost less without losing its effect (the check
    # measures U(120,900) at +6 minutes per recording, against the +17 of
    # the wide tail). If it is missing, economico uses the normal tail and
    # costs as much as completo minus the two draws.
    v = local.get("coda_economico_s", general.get("coda_economico_s"))
    if v is not None and len(v) == 2:
        out["coda_economico"] = (float(v[0]), float(v[1]))
    return out


# The keys are the fixed seed labels of the three draws (see _derived_seed).
DRAW_MINIMUMS = {"attesa": MIN_WAIT_S, "durata": MIN_DURATION_S,
                 "coda": MIN_TAIL_S}


def minimums_per_type(cfg: dict) -> dict:
    """The draw minimums valid for THIS type.

    Only one changes, and it is the duration: the family of overt faults on a
    real node declares `famiglia: franco_nodo_vero` and gets
    MIN_OVERT_DURATION_S instead of MIN_DURATION_S. The reason sits next to the
    two constants. Everything else is identical, including the minimum of the
    wait, which is not touched here: 400 s stay the floor for the overt faults
    too, and the overt faults declare a much higher one on their own (520 s, to
    fit SPOT into the 50 reference windows its fit requires).
    """
    m = dict(DRAW_MINIMUMS)
    if str((cfg or {}).get("famiglia", "")) == OVERT_FAMILY:
        m["durata"] = MIN_OVERT_DURATION_S
    return m


def check_intervals(inter: dict, post_run_s: float,
                    minimums: dict | None = None) -> list[str]:
    """The errors that make a draw interval unacceptable.

    The WHOLE interval is checked, not the average case: it is the point of
    the check. An extreme that breaks a guarantee breaks it in one run
    out of twenty, that is often enough to happen and rarely enough to notice
    it only when the campaign is over.

    `inter` contains ONLY the active draws: in economico mode wait and
    duration are not drawn and not checked.
    """
    minimums = minimums or DRAW_MINIMUMS
    err = []
    for name, (a, b) in inter.items():
        if a > b:
            err.append(f"{name}_s: inverted bounds ({a:.0f} > {b:.0f})")
            continue
        minimum = minimums[name]
        if a < minimum:
            err.append(
                f"{name}_s: the lower bound {a:.0f}s is below the minimum "
                f"{minimum:.0f}s (see the MIN_*_S constant for {name.upper()} in "
                f"anomaly_injector.py for the guarantee that breaks)")
    if "coda" in inter and post_run_s > 0:
        tail_max = inter["coda"][1]
        if tail_max > post_run_s - SURVIVAL_MARGIN_S:
            err.append(
                f"coda_s: the maximum tail {tail_max:.0f}s leaves no margin "
                f"for the survival of the dummy node (post_run_seconds="
                f"{post_run_s:.0f}s, required margin "
                f"{SURVIVAL_MARGIN_S:.0f}s): raise post_run_seconds in the "
                f"targets yaml or lower the maximum tail")
    return err


def draw_target(targets: dict, fault_type: str, master_seed: int) -> None:
    """The target node of the run, if the catalogue declares bersagli_ammessi.

    Without the key nothing happens: the target stays the `nodo` key of the
    catalogue, which run_block.sh reads, and the plan gets no new key. With the
    key the seed is that of every other draw, derived from the master seed by
    its name, and the list is sorted before the choice: the order in which the
    yaml lists the nodes must not change who gets sick.

    It raises ValueError on an empty list, on an empty name or on a repeated
    name: a node written twice would have twice the probability without
    anybody having decided it.
    """
    _POSITION["bersaglio"] = {}
    declared = (targets.get(fault_type) or {}).get("bersagli_ammessi")
    if declared is None:
        return
    if isinstance(declared, str) or not isinstance(declared, (list, tuple)):
        raise ValueError(f"{fault_type}.bersagli_ammessi must be a list of "
                         f"node names, not {type(declared).__name__}")
    names = [str(n).strip() for n in declared]
    if not names or any(not n for n in names):
        raise ValueError(f"{fault_type}.bersagli_ammessi is empty or has an empty name")
    if len(set(names)) != len(names):
        raise ValueError(f"{fault_type}.bersagli_ammessi repeats a node: "
                         f"{sorted(n for n in set(names) if names.count(n) > 1)}")
    candidates = sorted(names)
    s = int(_derived_seed(master_seed, TARGET_DRAW_NAME))
    node = random.Random(s).choice(candidates)
    _POSITION["bersaglio"] = {"nodo": node, "seme": s,
                              "candidati": candidates}
    print(f"[anomaly_injector] drawn target: {node} among "
          f"{len(candidates)} candidates (seed {s})", file=sys.stderr)


def init_position(mode: str, targets: dict, fault_type: str,
                  seme_master: int | None = None,
                  seeds: dict | None = None,
                  target_type: str | None = None) -> None:
    """Prepare (and check) the three draws for this run.

    It must be called once only, before any plan. It raises ValueError if an
    interval declared in the yaml breaks a guarantee: better not to start than
    to collect a run that the checker will reject later.

    The seed of the 0-200 jitter also goes through here: see the
    comment on the master seed below. The keyword `seme_master` keeps its name
    because callers (tests/data, check_fault_position.py) pass it by keyword.

    target_type is the type whose bersagli_ammessi decide who gets sick, when
    it differs from fault_type: it is the case of the twin, which asks for the
    plan of its dummy node (fault_type) but draws among the nodes of its own
    catalogue entry. Without it, it is fault_type.
    """
    _POSITION["modo"] = mode
    _POSITION["attivo"] = False
    _POSITION["semi"] = {}
    _POSITION["valori"] = {}
    _POSITION["intervalli"] = {}
    _POSITION["motivo_spento"] = ""

    # ── THE MASTER SEED IS RESOLVED BEFORE ANY EARLY EXIT ──
    # (repair of defect (2) of the adversarial acceptance test.)
    #
    # The master is drawn here, before all the "return"s of the cases where
    # the draws do not apply, because the master seed is not the seed of the
    # three draws: it is the seed OF
    # THE RUN, and in the economico and fisso modes the randomness of the run
    # is not over with the three draws, there is still the 0-200 jitter that
    # decides the wait. That jitter came from /dev/urandom, so three calls
    # with the same seed gave three different waits (measured by the
    # acceptance test: 704.8 / 668.0 / 803.7 s) and a recording could not be
    # redone identically. Repeatability is one of the things the paper
    # declares, so it is not a cosmetic detail.
    #
    # Now the master governs all the randomness of the run: the three draws by
    # derivation, and the jitter with the same mechanism and a name of its
    # own. The jitter thus stays INDEPENDENT of the three draws (different
    # names, different hashes) and in completo mode it still counts for
    # nothing, because it is off there.
    if seme_master is None:
        seme_master = int.from_bytes(os.urandom(4), "big")
    seme_master = int(seme_master)
    _POSITION["seme_master"] = seme_master
    if not _JITTER["esplicito"]:
        # --jitter-seed wins: whoever passes it wants to redo that single
        # draw and must not see it overwritten.
        # "jitter" is a fixed seed label (see _derived_seed).
        _init_jitter(_derived_seed(seme_master, "jitter"),
                     origine=f"derivato dal seme master di posizione "
                             f"{seme_master}")

    # The target is drawn BEFORE the early exits, for the same reason as the
    # jitter: it is not a position draw, it is who gets sick, and a run in fisso
    # or economico mode must hit the same node it would hit in completo mode
    # with the same master seed. For a twin the list is its own and the seed is
    # that of the pair, that is the seed of the dummy node it inherits: the pairing
    # stays intact and only the node changes.
    draw_target(targets, target_type or fault_type, seme_master)

    if mode == "fisso":
        _POSITION["motivo_spento"] = "--modo-posizione fisso"
        return
    inter = position_intervals(targets, fault_type)
    if inter is None:
        _POSITION["motivo_spento"] = (
            "il targets yaml non dichiara protocollo_posizione: "
            "comportamento del 2026-08-12")
        return
    type_cfg = targets.get(fault_type) or {}
    post_run_s = float(type_cfg.get("post_run_seconds", 0.0))
    # ── THE GATE, AND WHY IT IS NOT post_run_seconds ALONE ──
    #
    # The real question is not "does this type have a dummy node that must
    # survive", it is "will a value drawn here manage to reach the manifest".
    # If it does not, a recording collected with the draws would stay
    # indistinguishable from one collected without, and that would be worse
    # than not drawing. the two questions coincided, because the
    # only family with the "protocollo" field in its own anomaly_log.json was
    # the dummy node family, and post_run_seconds was the shortest way to recognise
    # it.
    #
    # they no longer coincide. The four overt faults on a real node
    # have no dummy node to keep alive (the target is a node of the stack, alive
    # before and after the recording, and that is their structural advantage)
    # but they do have the "protocollo" field in the log, because
    # real_node_degradation.py writes it for them, and build_dataset copies it
    # whole into the manifest. So the gate is explicit: either you declare
    # post_run_seconds, or you declare porta_il_protocollo_nel_log. A classic
    # type that declares neither stays out exactly as before.
    carries_protocol = bool(type_cfg.get("porta_il_protocollo_nel_log"))
    if post_run_s <= 0 and not carries_protocol:
        # The draws hold for the dummy node family, that is the types that declare
        # survival. For the others the tail cannot even be represented in the
        # manifest (they do not have the "protocollo" field) and turning it on
        # would change the meaning of protocollo_anti_oracolo in
        # build_dataset.py, which is frozen. The reason below is written to
        # the manifest (posizione_spenta_perche) and stays as it is.
        _POSITION["motivo_spento"] = (
            f"{fault_type} non dichiara ne' post_run_seconds ne' "
            f"porta_il_protocollo_nel_log: i sorteggi di posizione non "
            f"arriverebbero nel manifest e non si applicano")
        return
    if mode == "economico":
        # Only the tail. Wait and duration stay those: it is the
        # recipe for when machine time is not enough (the check
        # measures that the tail alone takes the stopwatch from 0.7235 to
        # 0.3162 and the tail oracle from 1.0000 to 0.6173, that is almost all
        # the gain for 6 more minutes of recording).
        inter = {"coda": inter.get("coda_economico", inter["coda"])}
    elif mode == "completo":
        inter.pop("coda_economico", None)
    else:
        raise ValueError(f"unknown position mode: {mode}")
    names = tuple(n for n in _DRAW_NAMES if n in inter)

    # post_run_s = 0 means "no dummy node to keep alive", and then the survival
    # check has no object: 0 is passed and check_intervals skips it on its
    # own. The tail is still bounded by the upper bound declared in the
    # catalogue, which is the only cap that makes sense here.
    err = check_intervals(inter, post_run_s, minimums_per_type(type_cfg))
    if err:
        raise ValueError("unacceptable draw intervals for "
                         f"{fault_type}:\n  - " + "\n  - ".join(err))

    seeds = seeds or {}
    for name in names:
        s = seeds.get(name)
        if s is None:
            # name is attesa, durata or coda: fixed seed labels (see _derived_seed)
            s = _derived_seed(seme_master, name)
        s = int(s)
        a, b = inter[name]
        _POSITION["semi"][name] = s
        _POSITION["intervalli"][name] = (a, b)
        # One Random per draw, not one for all: the three streams stay
        # independent and a single draw can be redone by changing a single
        # seed.
        _POSITION["valori"][name] = round(random.Random(s).uniform(a, b), 1)
    _POSITION["attivo"] = True
    print(f"[anomaly_injector] anti-position protocol: mode={mode} "
          f"master={_POSITION['seme_master']} "
          + " ".join(f"{n}={_POSITION['valori'][n]:.1f}s"
                     f"(seed {_POSITION['semi'][n]})" for n in names),
          file=sys.stderr)


def _probe_plan(cfg: dict) -> dict:
    """The time plan of the dummy node for this run, from the targets yaml.

    All times are in seconds of the clock of the machine that injects, that is
    the same one that records: no mixing of clocks. The keys and the text
    values of the plan are written to the log and the manifest, and run_block.sh
    reads them from --piano-json: they stay as they are.
    """
    if _JITTER["u"] is None:
        _init_jitter()
    base = float(cfg.get("node_baseline_seconds", 60))
    jmax = float(cfg.get("baseline_jitter_max_seconds", 0.0))
    jitter = round(_JITTER["u"] * jmax, 1)
    # The lead (--anticipo-s) is added to the warm-up: the dummy node
    # is born when the injector starts, that is at the start of the recording
    # when run_block is the caller, and the onset stays at
    # lead + base + jitter. With lead 0 the plan is the one without a lead.
    lead = float(_LEAD["s"])
    degradation = float(cfg.get("duration_seconds", 90))
    post_run = float(cfg.get("post_run_seconds", 0.0))
    plan = {
        "anticipo_s": lead,
        "node_baseline_s": base,
        "baseline_jitter_max_s": jmax,
        "baseline_jitter_seed": _JITTER["seed"],
        # Where that seed comes from. With "urandom" the run will
        # NOT be redone identically in the economico and fisso modes, and it
        # is something that whoever reads the manifest six months from now
        # must be able to know without rereading this file.
        "baseline_jitter_seme_origine": _JITTER["origine"],
        "baseline_jitter_s": jitter,
        "baseline_totale_s": lead + base + jitter,
        "post_run_s": post_run,
        # ── anti-position protocol ──
        # ALWAYS present, even with the protocol off: a reader of the manifest
        # must be able to tell with which protocol a recording was collected
        # without having to guess from the absence of a key.
        "modo_posizione": _POSITION["modo"] if _POSITION["attivo"]
        else "fisso",
        "posizione_spenta_perche": ("" if _POSITION["attivo"]
                                    else _POSITION["motivo_spento"]),
        # ALWAYS written, even with the draws off. Before, it
        # stayed None when the protocol was not active, and that made sense as
        # long as the master served only the three draws. From today the
        # master also seeds the 0-200 jitter, that is it governs the wait
        # PRECISELY in the two modes where the draws are off: hiding it there
        # would mean throwing away the only number with which that run can be
        # redone identically. Whether the draws are active or not is already
        # said by modo_posizione and posizione_spenta_perche.
        "seme_posizione_master": _POSITION["seme_master"],
        "durata_degrado_s": degradation,
        "attesa_s": lead + base + jitter,
        # This process does NOT sleep the tail: run_block.sh reads it from the
        # plan and sleeps it after the injector has returned. It is here
        # because the draw is here, and because it is from here that it ends
        # up in the manifest. With the protocol off it stays None: the tail is
        # decided by POST_MIN and is not a draw, and writing a number here
        # would say the opposite.
        "coda_s": None,
        "durata_registrazione_prevista_s": None,
        # ── twin arms ──
        "braccio": _TWINS["braccio"],
        "coppia": _TWINS["coppia"],
        # The counterpart of the sentence in the log of the twin on a real
        # node. Here the presence oracle EXISTS, and it is the reason for half
        # of this file: the dummy node is born and dies inside the recording, so
        # lead, jitter, survival and the three draws serve to shrink it. In
        # the real-node arm there is nothing to shrink, because the target is
        # alive before and after. Written here because the paired comparison
        # holds only if the two rows declare the same thing with the same
        # words (so the text stays as it is).
        "oracolo_di_presenza": (
            "possibile: la sonda nasce con la registrazione e la spegne "
            "run_block.sh dopo lo stop, quindi la sua vita copre un "
            "intervallo che puo' correlare con l'etichetta (VUS-PR 1,0 "
            "misurato l'11/8 prima dell'anticipo). Anticipo, jitter, "
            "sopravvivenza e i tre sorteggi di posizione esistono per "
            "rimpicciolirlo; verifica_protocollo.py lo misura run per run "
            "coi controlli (a) e (c)."),
    }
    for name in _DRAW_NAMES:
        plan[f"{name}_seme"] = _POSITION["semi"].get(name)
        inter = _POSITION["intervalli"].get(name)
        plan[f"{name}_intervallo_s"] = list(inter) if inter else None
    # The drawn target, ONLY if there is one: a catalogue without
    # bersagli_ammessi gets no new key in the plan. It sits before the exit
    # with the protocol off because the target does not depend on the three
    # position draws.
    b = _POSITION["bersaglio"]
    if b:
        plan["bersaglio_nodo"] = b["nodo"]
        plan["bersaglio_seme"] = b["seme"]
        plan["bersaglio_candidati"] = list(b["candidati"])
    if not _POSITION["attivo"]:
        return plan

    val = _POSITION["valori"]
    if "coda" in val:
        plan["coda_s"] = val["coda"]
    if "attesa" in val:
        # The drawn wait IS the time between the start of the recording and
        # the onset, that is exactly what baseline_totale_s means: the dummy node
        # is born with the recording and degrades after baseline_totale_s.
        # The 0-200 jitter is turned OFF, not added: it would be a
        # seven times narrower duplicate of the same draw, and adding it would
        # make the wait no longer uniform over the declared interval.
        plan["attesa_s"] = val["attesa"]
        plan["baseline_totale_s"] = val["attesa"]
        plan["baseline_jitter_s"] = 0.0
        plan["baseline_jitter_max_s"] = 0.0
        plan["jitter_spento_perche"] = (
            "l'attesa e' sorteggiata per intero (attesa_s): il jitter 0-200 "
            "sarebbe lo stesso sorteggio sette volte piu' stretto")
        # The lead does not enter the sum: the wait contains it.
        plan["anticipo_incluso_nell_attesa"] = True
    if "durata" in val:
        plan["durata_degrado_s"] = val["durata"]
    plan["durata_registrazione_prevista_s"] = (
        plan["baseline_totale_s"] + plan["durata_degrado_s"]
        + (plan["coda_s"] or 0.0))
    return plan


def _now_ns() -> int:
    return time.time_ns()


def _run_blocking(cmd: str, timeout_s: float | None = None) -> tuple[int, str, str]:
    """Run a shell command and return (rc, stdout_tail, stderr_tail)."""
    try:
        r = subprocess.run(
            cmd,
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        return (
            r.returncode,
            "\n".join(r.stdout.splitlines()[-10:]),
            "\n".join(r.stderr.splitlines()[-10:]),
        )
    except subprocess.TimeoutExpired as e:
        return -1, "", f"TIMEOUT after {timeout_s}s: {e}"
    except FileNotFoundError as e:
        return -127, "", f"command not found: {e}"


def _run_argv(argv: list[str], timeout_s: float | None = None) -> tuple[int, str, str]:
    """Like _run_blocking but WITHOUT a shell, so without an intermediate process.

    With shell=True Python launches /bin/sh -c "...", and sh is NOT replaced
    by the command: a parent of about 2 MB with a single thread stays around,
    and the real work is in a different PID. For stress-ng it does not matter,
    the load is system-wide. For node-level anomalies it is fatal: the
    collector associates the node name with the PID of the parent and samples
    the shell.

    Measured in simulation on /perception_logic: PID 3392 with
    1.73 MB, 1 thread and CPU 0.00 in all windows, while the real node ran in
    3393 with 32 callbacks. Three runs thrown away without any error.

    The error text goes into stderr_tail of anomaly_log.json and stays as it is.
    """
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s)
        return (
            r.returncode,
            "\n".join(r.stdout.splitlines()[-10:]),
            "\n".join(r.stderr.splitlines()[-10:]),
        )
    except subprocess.TimeoutExpired as e:
        return -1, "", f"TIMEOUT after {timeout_s}s: {e}"
    except (FileNotFoundError, PermissionError) as e:
        return -127, "", f"impossibile eseguire {argv[0]}: {e}"


# ── Anomaly handlers ────────────────────────────────────────────


def _inject_cpu_burst_60s(targets: dict) -> AnomalyResult:
    cmd = "stress-ng --cpu 4 --timeout 60"
    start = _now_ns()
    rc, out, err = _run_blocking(cmd, timeout_s=120)
    end = _now_ns()
    return AnomalyResult(
        "cpu_burst_60s", cmd, start, end, (end - start) / 1e9,
        None, rc, out, err,
    )


def _inject_cpu_pulse_5s(targets: dict) -> AnomalyResult:
    cmd = "stress-ng --cpu 4 --timeout 5"
    start = _now_ns()
    rc, out, err = _run_blocking(cmd, timeout_s=30)
    end = _now_ns()
    return AnomalyResult(
        "cpu_pulse_5s", cmd, start, end, (end - start) / 1e9,
        None, rc, out, err,
    )


def _inject_cpu_pulse_15s(targets: dict) -> AnomalyResult:
    cmd = "stress-ng --cpu 4 --timeout 15"
    start = _now_ns()
    rc, out, err = _run_blocking(cmd, timeout_s=60)
    end = _now_ns()
    return AnomalyResult(
        "cpu_pulse_15s", cmd, start, end, (end - start) / 1e9,
        None, rc, out, err,
    )


def _inject_cpu_drift_5min(targets: dict) -> AnomalyResult:
    """Simulate slow drift: ramp CPU load from 5% to ~80% across 5 min."""
    start = _now_ns()
    out_log: list[str] = []
    err_log: list[str] = []
    rc_overall = 0
    # 8 stages of 38s each → 304s ≈ 5 min. Load: 5, 15, 25, 35, 45, 55, 65, 80.
    loads = [5, 15, 25, 35, 45, 55, 65, 80]
    for load in loads:
        cmd = f"stress-ng --cpu 1 --cpu-load {load} --timeout 38"
        rc, o, e = _run_blocking(cmd, timeout_s=60)
        out_log.append(f"[load={load}] rc={rc}")
        if e:
            err_log.append(f"[load={load}] {e}")
        if rc != 0:
            rc_overall = rc
    end = _now_ns()
    return AnomalyResult(
        "cpu_drift_5min",
        " && ".join(f"stress-ng --cpu 1 --cpu-load {l} --timeout 38" for l in loads),
        start, end, (end - start) / 1e9,
        None, rc_overall, "\n".join(out_log), "\n".join(err_log),
    )


def _inject_ram_exhaust_90s(targets: dict) -> AnomalyResult:
    cmd = "stress-ng --vm 2 --vm-bytes 2G --timeout 90"
    start = _now_ns()
    rc, out, err = _run_blocking(cmd, timeout_s=180)
    end = _now_ns()
    return AnomalyResult(
        "ram_exhaust_90s", cmd, start, end, (end - start) / 1e9,
        None, rc, out, err,
    )


def _inject_io_disk_90s(targets: dict) -> AnomalyResult:
    cmd = "stress-ng --io 4 --hdd 2 --timeout 90"
    start = _now_ns()
    rc, out, err = _run_blocking(cmd, timeout_s=180)
    end = _now_ns()
    return AnomalyResult(
        "io_disk_90s", cmd, start, end, (end - start) / 1e9,
        None, rc, out, err,
    )


def _inject_network_throttle_60s(targets: dict) -> AnomalyResult:
    """Throttle loopback to 100kbit/s for 60s. Requires sudo for tc."""
    # -n is mandatory: without it, if the sudo permission has expired, sudo
    # opens a prompt on the terminal and stays there until the timeout kills
    # it. Ten seconds thrown away and an incomprehensible message. With -n it
    # fails at once and the reason is clear. The permission lasts 15 minutes:
    # this anomaly must be launched shortly after "sudo -v", not at the end of
    # a two-hour block. (The hint appended to stderr_tail below is written to
    # anomaly_log.json and stays as it is.)
    add_cmd = "sudo -n tc qdisc add dev lo root netem rate 100kbit"
    del_cmd = "sudo -n tc qdisc del dev lo root"
    start = _now_ns()
    rc, out, err = _run_blocking(add_cmd, timeout_s=10)
    if rc != 0:
        end = _now_ns()
        return AnomalyResult(
            "network_throttle_60s", add_cmd, start, end, (end - start) / 1e9,
            None, rc, out,
            err + " (tc add fallito: permesso di sudo scaduto o assente. "
                  "Rilancia 'sudo -v' e riprova subito, oppure usa "
                  "--only network_throttle_60s)",
        )
    time.sleep(60)
    rc2, out2, err2 = _run_blocking(del_cmd, timeout_s=10)
    end = _now_ns()
    return AnomalyResult(
        "network_throttle_60s",
        f"{add_cmd} ; sleep 60 ; {del_cmd}",
        start, end, (end - start) / 1e9,
        None,
        max(rc, rc2),
        out + "\n" + out2,
        err + "\n" + err2,
    )


def _inject_kill_controller(targets: dict) -> AnomalyResult:
    cfg = targets.get("kill_controller", {})
    name = cfg.get("controller_name", "head_controller")
    cm = cfg.get("controller_manager", "/controller_manager")
    settle = float(cfg.get("settle_seconds", 5))
    # Use ros2 control for proper deactivation.
    cmd = (
        f"ros2 control switch_controllers --deactivate {name} "
        f"--controller-manager {cm} --strict"
    )
    start = _now_ns()
    rc, out, err = _run_blocking(cmd, timeout_s=15)
    time.sleep(settle)  # Let the deactivation propagate to L1's traces.
    end = _now_ns()
    return AnomalyResult(
        "kill_controller", cmd, start, end, (end - start) / 1e9,
        {"controller_name": name, "controller_manager": cm},
        rc, out, err,
    )


def _inject_freeze_node_30s(targets: dict) -> AnomalyResult:
    cfg = targets.get("freeze_node_30s", {})
    match = cfg.get("process_match", "twist_marker")
    freeze_s = float(cfg.get("freeze_seconds", 30))

    rc_pgrep, out, err = _run_blocking(f"pgrep -f {shlex.quote(match)}")
    pid = (out.strip().splitlines() or [""])[0]
    if not pid.isdigit():
        end = _now_ns()
        return AnomalyResult(
            "freeze_node_30s", f"pgrep -f {match}", end, end, 0.0,
            {"process_match": match},
            -1, "", f"no PID found matching '{match}': {err}",
        )

    start = _now_ns()
    rc1, _, err1 = _run_blocking(f"kill -STOP {pid}", timeout_s=5)
    time.sleep(freeze_s)
    rc2, _, err2 = _run_blocking(f"kill -CONT {pid}", timeout_s=5)
    end = _now_ns()
    return AnomalyResult(
        "freeze_node_30s",
        f"kill -STOP {pid} ; sleep {freeze_s} ; kill -CONT {pid}",
        start, end, (end - start) / 1e9,
        {"process_match": match, "pid": int(pid)},
        max(rc1, rc2),
        f"PID={pid}",
        err1 + "\n" + err2,
    )


def _inject_topic_spike(targets: dict) -> AnomalyResult:
    cfg = targets.get("topic_spike", {})
    topic = cfg.get("topic", "/head_controller/joint_trajectory")
    msg_type = cfg.get("message_type", "trajectory_msgs/msg/JointTrajectory")
    rate = float(cfg.get("rate_hz", 1000.0))
    dur = float(cfg.get("duration_seconds", 60))
    payload = cfg.get("payload", "{}")
    cmd = (
        f"ros2 topic pub --rate {rate} {topic} {msg_type} {shlex.quote(payload)}"
    )
    start = _now_ns()
    # Run with timeout: the publish loops forever otherwise.
    rc, out, err = _run_blocking(cmd, timeout_s=dur + 5)
    end = _now_ns()
    # Timeout -> rc -1, but that's expected behavior here.
    return AnomalyResult(
        "topic_spike", cmd, start, end, (end - start) / 1e9,
        {"topic": topic, "rate_hz": rate, "duration_seconds": dur},
        0 if rc == -1 else rc,
        out, err,
    )


# ── Node-level handlers (Phase 5) ───────────────────────────────
#
# These run the sibling scripts of this package as separate processes
# rather than importing them. Two reasons, both practical: each script
# renames itself so the collector attributes the load to a plausible node
# name, and renaming *this* process would make the injector itself the
# culprit; and hri_memory_leak allocates 2 GB, which has no business
# living inside the process that has to survive to write the log.


def _run_realistic(
    name: str,
    argv: list[str],
    timeout_s: float,
    target: dict | None = None,
    keep_alive: bool = False,
) -> AnomalyResult:
    """Run a node-level injector and adopt the window it reports itself.

    With keep_alive=True (anti-oracle protocol) the process is NOT waited for
    until it dies: the wait is for the internal log to appear, which with the
    new binary is written at the end of the degradation while the dummy node stays
    alive in baseline behaviour. run_block.sh stops the dummy node AFTER the
    recording stops, so its death never coincides with the end of the label.
    With an old binary (without --post-s) the process exits on its own at the
    end of the degradation: the log appears anyway, but the survival is NOT
    there and it is reported in stderr_tail (whose texts are written to
    anomaly_log.json and stay as they are).
    """
    tmp_dir = Path(tempfile.mkdtemp(prefix="anomaly_injector_"))
    inner_log = tmp_dir / f"{name}.json"
    full = argv + [str(inner_log)] if name == "tf_publisher_drop" \
        else argv + ["--log-file", str(inner_log)]
    cmd = " ".join(shlex.quote(a) for a in full)

    start = _now_ns()
    if keep_alive:
        out_path = tmp_dir / f"{name}.out"
        try:
            with out_path.open("w") as fh:
                proc = subprocess.Popen(full, stdout=fh,
                                        stderr=subprocess.STDOUT)
        except (FileNotFoundError, PermissionError) as e:
            end = _now_ns()
            return AnomalyResult(
                name, cmd, start, end, 0.0, target, -127, "",
                f"impossibile eseguire {full[0]}: {e}")
        rc, err = 0, ""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if inner_log.is_file() and inner_log.stat().st_size > 0:
                break
            if proc.poll() is not None:
                break
            time.sleep(2.0)
        time.sleep(1.0)   # the file might be half written
        if proc.poll() is None:
            if inner_log.is_file():
                print(f"[anomaly_injector] dummy node {name} left ALIVE "
                      f"(pid {proc.pid}): run_block stops it after the "
                      f"recording stops", file=sys.stderr)
            else:
                # No log within the expected time: the run is broken, there
                # is no point leaving around a process that degrades.
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                rc, err = -1, f"nessun log interno entro {timeout_s:.0f}s: sonda spenta"
        else:
            rc = proc.returncode or 0
            if inner_log.is_file() and rc == 0:
                err = ("il processo e' USCITO alla fine del degrado: binario "
                       "senza --post-s, la sopravvivenza della sonda non c'e'. "
                       "Ricompila degrading_node_cpp.")
        try:
            lines = out_path.read_text().splitlines()
        except OSError:
            lines = []
        out = "\n".join(lines[-10:])
        end = _now_ns()
    else:
        rc, out, err = _run_argv(full, timeout_s=timeout_s)
        end = _now_ns()

    # The script timestamps the injection from the inside. That window is
    # the one the labeller needs: it excludes interpreter startup and, for
    # the ROS-based ones, node discovery, which is seconds. Using the
    # wrapper's timing would label clean windows as anomalous.
    inner: dict = {}
    if inner_log.is_file():
        try:
            inner = json.loads(inner_log.read_text())
            # degrading_node (py and cpp) nests under "anomalies", the
            # standalone scripts write the keys at the top level.
            if "anomalies" in inner:
                inner = (inner.get("anomalies") or [{}])[0]
        except json.JSONDecodeError as e:
            err = f"{err}\n(log interno illeggibile: {e})"
    if not inner:
        err = f"{err}\n(nessun log interno: finestra presa dal wrapper, meno precisa)"

    s = int(inner.get("start_ns") or start)
    e = int(inner.get("end_ns") or end)
    merged = dict(target or {})
    for k in ("process_name", "pid", "target_pid", "target_node",
              "peak_gb_allocated", "aborted_low_ram", "n_subscribed",
              "saturazione", "rilascio_ns"):
        if k in inner:
            merged[k] = inner[k]

    return AnomalyResult(
        name, cmd, s, e, (e - s) / 1e9,
        merged or None, rc, out, err,
    )


# ── degrading_node_cpp: the only way to the callback channels ──────────
#
# Measured in simulation, and before that in May: an injector
# written in Python is a real ROS node, it is discovered and its psutil
# metrics are there, but the ros2:callback_start / callback_end tracepoints
# are emitted by the rclcpp executor, not by rclpy. On /slow_processor the
# cb_* columns are identically empty, that is eight of the thirteen L1
# metrics are blind precisely on the culprit node. Worse: node_cpu_runaway and
# hri_memory_leak do not even create a node, so the collector does not see
# them at all and their CPU does not appear in any row.
#
# degrading_node_cpp is an rclcpp node, so its callbacks go through the
# executor and the tracepoints are real. It must be built once:
#
#   cd ~/ws && ln -s <repository>/analysis/robot/degrading_node_cpp src/
#   colcon build --packages-select degrading_node_cpp && . install/setup.bash
#
# If it is not available the Python script is the fallback, which is better
# than nothing but does not validate the localization.

_DEGRADING_CACHE: dict[str, str | None] = {}


def _degrading_bin() -> str | None:
    """Path of the executable, NOT the 'ros2 run' command.

    Measured in simulation: launching with 'ros2 run' the
    collector attributes the node name to the PID of the launcher, which is
    the ros2cli Python script, not to the process doing the work. In the CSV
    /hri_dialogue_node showed 1 thread, 1.82 MB and 0 callbacks, identical in
    all windows, while the real node ran in a different PID and was not
    sampled. Three runs out of three thrown away without anything reporting
    an error.
    """
    if "bin" not in _DEGRADING_CACHE:
        _DEGRADING_CACHE["bin"] = None
        rc, out, _ = _run_blocking(
            "ros2 pkg prefix degrading_node_cpp", timeout_s=20)
        if rc == 0 and out.strip():
            cand = Path(out.strip()) / "lib" / "degrading_node_cpp" / "degrading_node"
            if cand.is_file():
                _DEGRADING_CACHE["bin"] = str(cand)
    return _DEGRADING_CACHE["bin"]


def _has_degrading() -> bool:
    return _degrading_bin() is not None


# Keys of the dummy node log that are lifted to the top level of the "sonda" field
# (the others end up under "misure", verbatim). The names are those written by
# degrading_node.cpp, function write_log: efficacia and the three fields that
# explain it (constraint 2 of the protocol), the identity of the
# dummy node (process_name is the node name, pid its process) and the declared
# times. post_s is NOT in that log: the dummy node writes only baseline_s and
# degrade_s, so the tail is taken from the plan (post_run_s), that is from
# what was passed to it with --post-s.
_DUMMY_NODE_LIFTED_KEYS = (
    "efficacia", "motivo_non_morso", "meccanismo", "meccanismo_effettivo",
    "ripiego", "process_name", "pid", "baseline_s", "degrade_s",
    "start_ns", "end_ns", "anomaly_type",
)


def _dummy_node_log_path(command: str | None) -> Path | None:
    """The --log-file passed to the dummy node, taken from the command line.

    _run_realistic picks the file in a temporary folder of its own and does not
    return it; the command line it archives is however built with shlex.quote
    argument by argument, so shlex.split inverts it exactly. It is read from
    there instead of changing the signature of _run_realistic, which is the
    same as in the running campaign.
    """
    if not command:
        return None
    try:
        argv = shlex.split(command)
    except ValueError:
        return None
    for i, a in enumerate(argv[:-1]):
        if a == "--log-file":
            return Path(argv[i + 1])
    return None


def _read_dummy_node_log(path: Path | None, mode: str, node_name: str,
                    post_s: float) -> dict:
    """Read the JSON log of degrading_node_cpp and extract the verdict.

    The file can be written TWICE by the dummy node: at the end of the degradation
    (entra_in_coda -> write_log) and again when the process exits (main ->
    write_log), which with post_run_seconds > 0 happens after the recording
    stops, that is after this process has already returned. So the state that
    exists NOW is read, and the read instant and the mtime of the file are
    archived, so whoever rereads knows which of the two writes they hold. The
    verdict does not change between the two: valuta_efficacia decides once
    only (efficacia_valutata_), and the first call wins.

    Never an exception out of here: the field is an extra, and a broken log
    must not bring down a run that so far went well. The outcome of the read
    is in letto_ok and motivo. The keys and the "motivo" texts are written to
    anomaly_log.json and stay as they are.
    """
    outcome: dict = {
        "file_letto": str(path) if path else None,
        "letto_ok": False,
        "motivo": "",
        "letto_ns": _now_ns(),
        "file_mtime_ns": None,
        "mode": mode,
        "node_name": node_name,
        "post_s": float(post_s),
    }
    if path is None:
        outcome["motivo"] = "nessun --log-file nella riga di comando della sonda"
        return outcome
    if not path.is_file():
        outcome["motivo"] = "il registro della sonda non esiste: la sonda non e' " \
                            "arrivata a scriverlo (uscita prima del degrado, " \
                            "binario non trovato, o --degrade-s 0)"
        return outcome
    # The dummy node writes with an ofstream and closes at the end of write_log:
    # the window in which the file is half written is milliseconds, but
    # _run_realistic returns as soon as the file has size > 0. Three attempts
    # one second apart cover that case without lengthening the run when the
    # file is whole.
    data = None
    for attempt in range(3):
        try:
            text = path.read_text()
            data = json.loads(text)
            break
        except json.JSONDecodeError as e:
            outcome["motivo"] = f"registro illeggibile al tentativo {attempt + 1}: {e}"
            time.sleep(1.0)
        except OSError as e:
            outcome["motivo"] = f"registro non leggibile: {e}"
            return outcome
    if data is None:
        return outcome
    try:
        outcome["file_mtime_ns"] = int(path.stat().st_mtime_ns)
    except OSError:
        pass
    # degrading_node_cpp nests the record under "anomalies" (schema identical
    # to degrading_node.py); a bare record is tolerated too.
    rec = data
    if isinstance(data, dict) and "anomalies" in data:
        records = data.get("anomalies") or []
        rec = records[0] if records else {}
    if not isinstance(rec, dict) or not rec:
        outcome["motivo"] = "registro senza record: chiave anomalies vuota"
        return outcome
    for k in _DUMMY_NODE_LIFTED_KEYS:
        if k in rec and k != "process_name":
            outcome[k] = rec[k]
    # The node name is said by the dummy node (process_name, which here becomes
    # node_name); the one passed in argv is the declaration, and it holds only
    # if the log does not carry it.
    if "process_name" in rec:
        outcome["node_name"] = rec["process_name"]
    if "meccanismo" in rec:
        outcome["mode"] = rec["meccanismo"]
    outcome["misure"] = {k: v for k, v in rec.items()
                         if k not in _DUMMY_NODE_LIFTED_KEYS}
    if "efficacia" not in rec:
        # Old binary: the log is there but does not carry
        # the verdict. It is said, instead of leaving the field absent and
        # indistinguishable from a log never read.
        outcome["motivo"] = "registro senza campo efficacia: binario della " \
                            "sonda precedente al controllo di efficacia"
        outcome["letto_ok"] = False
        return outcome
    outcome["letto_ok"] = True
    return outcome


def _run_degrading(name: str, mode: str, cfg: dict,
                   extra: list[str] | None = None,
                   saturate: bool = False) -> AnomalyResult:
    """Run degrading_node_cpp and adopt the window of the degradation.

    With saturate=True (modes satura_cpu and satura_mem) the duration drawn by
    the plan is the RAMP of the regulator, and --degrade-s becomes the outer
    cap: ramp + hold + 120 s. The degradation ends when the regulator
    releases, and the label ends at the near death (end_ns of the dummy node log).
    """
    node_name = str(cfg.get("process_name") or f"degrading_{mode}")
    # The node must exist and be discovered BEFORE degrading, otherwise it has
    # no clean windows to compare with, and the discovery of the ROS graph,
    # which is not instantaneous, would fall inside the injection.
    #
    # Anti-oracle protocol: the per-run jitter is added to the warm-up
    # declared in the yaml (see _probe_plan), and if the yaml declares
    # post_run_seconds the dummy node survives the end of the degradation and is
    # stopped by run_block.sh after the recording stops. With the keys absent
    # from the yaml none of this applies.
    # The duration of the degradation comes from the PLAN, not directly
    # from the yaml: with the anti-position protocol it is drawn
    # (durata_degrado_s), and with the protocol off the plan carries the
    # duration_seconds of the yaml, so the value is the same as before.
    plan = _probe_plan(cfg)
    baseline = plan["baseline_totale_s"]
    degrade = plan["durata_degrado_s"]
    if saturate:
        extra = _saturation_args(cfg, degrade, "--satura-") + list(extra or [])
        degrade = degrade + float(cfg.get("tenuta_s", 60.0)) + 120.0
    argv = [_degrading_bin() or "degrading_node",
            "--mode", mode,
            "--node-name", node_name,
            "--baseline-s", str(baseline),
            "--degrade-s", str(degrade)] + list(extra or [])
    if plan["post_run_s"] > 0:
        argv += ["--post-s", str(plan["post_run_s"])]
    r = _run_realistic(name, argv, baseline + degrade + 90,
                       target={"process_name": node_name, "impl": "cpp"},
                       keep_alive=plan["post_run_s"] > 0)
    r.protocollo = plan
    # P3: the effectiveness verdict of the dummy node enters the
    # archived log. Only a read of a file already written: the window, the
    # exit code and everything else stay those of _run_realistic.
    r.sonda = _read_dummy_node_log(_dummy_node_log_path(r.command), mode,
                              node_name, plan["post_run_s"])
    if r.sonda.get("letto_ok"):
        print(f"[anomaly_injector] verdict of dummy node {name}: "
              f"efficacia={r.sonda.get('efficacia')} "
              f"meccanismo_effettivo={r.sonda.get('meccanismo_effettivo')} "
              f"ripiego={r.sonda.get('ripiego') or '-'}", file=sys.stderr)
    else:
        print(f"[anomaly_injector] verdict of dummy node {name} NOT read: "
              f"{r.sonda.get('motivo')}", file=sys.stderr)
    return r


def _saturation_args(cfg: dict, ramp_s: float, prefix: str) -> list[str]:
    """The caps of the saturation regulator, from the targets yaml.

    The same list for the dummy node (--satura-...) and for the shadow (--...): the
    ramp must be the same, only who carries the load changes.
    """
    return [f"{prefix}rampa-s", str(float(ramp_s)),
            f"{prefix}tetto-cpu", str(float(cfg.get("tetto_cpu", 0.85))),
            f"{prefix}pavimento-mem-mb", str(float(cfg.get("pavimento_mem_mb", 4096.0))),
            f"{prefix}swap-max-mb", str(float(cfg.get("swap_max_mb", 256.0))),
            f"{prefix}temp-max-c", str(float(cfg.get("temp_max_c", 88.0))),
            f"{prefix}tenuta-s", str(float(cfg.get("tenuta_s", 60.0)))] + (
        # Only when the catalogue declares it (the TIAGo and the simulation
        # do, for the CPU types; the TIAGo Pro does not): without the key the
        # regulator keeps its default, the reading of one second, and the
        # command line does not change.
        [f"{prefix}media-tetto-cpu-s", str(float(cfg["media_tetto_cpu_s"]))]
        if cfg.get("media_tetto_cpu_s") is not None else [])


def _inject_saturation(fault_type: str, targets: dict) -> AnomalyResult:
    """The machine towards near saturation.

    satura_cpu and satura_mem: the load lives INSIDE the /creep_probe dummy node,
    which the collector sees. satura_cpu_ombra and satura_mem_ombra: it is
    carried by satura_ombra, a process without ROS that the collector does not
    see; the effects on the machine metrics and on the other nodes remain. The
    regulator is the same (satura_regolatore.hpp), so the ramp is the same.
    """
    cfg = targets.get(fault_type, {}) or {}
    resource = "cpu" if "_cpu" in fault_type else "mem"
    if not _has_degrading():
        return AnomalyResult(
            anomaly_type=fault_type, command=None, start_ns=0, end_ns=0,
            duration_seconds=0.0, target=None, return_code=-1, stdout_tail="",
            stderr_tail="degrading_node_cpp non disponibile: la saturazione e' "
                        "un modo di quel pacchetto (sonda e satura_ombra)")
    if not fault_type.endswith("_ombra"):
        return _run_degrading(fault_type, f"satura_{resource}", cfg, saturate=True)
    shadow = Path(_degrading_bin()).with_name("satura_ombra")
    if not shadow.is_file():
        return AnomalyResult(
            anomaly_type=fault_type, command=None, start_ns=0, end_ns=0,
            duration_seconds=0.0, target=None, return_code=-1, stdout_tail="",
            stderr_tail=f"{shadow} assente: ricompila degrading_node_cpp")
    plan = _probe_plan(cfg)
    wait = plan["baseline_totale_s"]
    ramp = plan["durata_degrado_s"]
    argv = [str(shadow), "--risorsa", resource, "--attesa-s", str(wait),
            "--coda-s", "0"] + _saturation_args(cfg, ramp, "--")
    cap = wait + ramp + float(cfg.get("tenuta_s", 60.0)) + 180.0
    r = _run_realistic(fault_type, argv, cap,
                       target={"process_name": "satura_ombra", "impl": "fuori_da_ros"})
    r.protocollo = plan
    return r


def _inject_hri_memory_leak(targets: dict) -> AnomalyResult:
    cfg = targets.get("hri_memory_leak", {})
    dur = float(cfg.get("duration_seconds", 90))
    if _has_degrading():
        return _run_degrading(
            "hri_memory_leak", "mem", cfg,
            ["--target-mb", str(int(float(cfg.get("target_gb", 2.0)) * 1024)),
             "--growth-mb-per-s", str(int(cfg.get("growth_mb_per_s", 50))),
             "--min-free-mb", str(cfg.get("min_free_ram_mb", 200.0))])
    argv = [
        sys.executable, str(REALISTIC_DIR / "hri_memory_leak.py"),
        "--duration-s", str(int(dur)),
        "--target-gb", str(cfg.get("target_gb", 2.0)),
        "--growth-mb-per-s", str(int(cfg.get("growth_mb_per_s", 50))),
        "--process-name", str(cfg.get("process_name", "hri_dialogue_node")),
        "--min-free-ram-mb", str(cfg.get("min_free_ram_mb", 200.0)),
    ]
    return _run_realistic("hri_memory_leak", argv, dur + 90)


def _inject_node_cpu_runaway(targets: dict) -> AnomalyResult:
    cfg = targets.get("node_cpu_runaway", {})
    dur = float(cfg.get("duration_seconds", 60))
    if _has_degrading():
        return _run_degrading("node_cpu_runaway", "cpu", cfg)
    argv = [
        sys.executable, str(REALISTIC_DIR / "node_cpu_runaway.py"),
        "--duration-s", str(int(dur)),
        "--n-workers", str(int(cfg.get("n_workers", 1))),
        "--process-name", str(cfg.get("process_name", "perception_logic")),
    ]
    return _run_realistic("node_cpu_runaway", argv, dur + 60)


def _inject_cpu_creep(targets: dict) -> AnomalyResult:
    """The slow ramp: the fault that NO single window can see.

    Do not confuse it with cpu_drift_5min, which despite the name is not a
    creep: that one is a staircase of eight steps from 5% to 80% in five
    minutes, that is 15%/min with jumps of ten points between one step and
    the next, and L1 catches it at the first step. This one rises by
    ramp_pct_per_min per minute, which on 10 s windows makes +0.5 points per
    window: below the band of anyone who looks at one window at a time.

    It is the only anomaly designed for L3 and not for L2. The others ask "is
    this window anomalous?", which is answered by looking at the window. This
    one asks "has something been happening for a while?", which is answered
    only by accumulating evidence over time - which is exactly what the
    martingale of l3_evidence does, and which has never been put to the test.

    The result it produces is not "did it see it or not": it is HOW MANY
    MINUTES BEFORE L1. The ramp eventually leaves the band on its own, so L1
    ends up firing anyway; the value of the sequential level is all in the
    lead.
    """
    cfg = targets.get("cpu_creep", {})
    if not _has_degrading():
        return AnomalyResult(
            anomaly_type="cpu_creep", command=None,
            start_ns=0, end_ns=0, duration_seconds=0.0,
            target=None, return_code=-1, stdout_tail="",
            stderr_tail=
            "degrading_node_cpp non disponibile: il creep e' un modo di quel "
            "nodo, e stress-ng non sa salire cosi' piano")
    return _run_degrading(
        "cpu_creep", "ramp", cfg,
        ["--ramp-pct-per-min", str(float(cfg.get("pct_per_min", 3.0))),
         "--ramp-max-pct", str(float(cfg.get("max_pct", 60.0))),
         "--ramp-base-min", str(float(cfg.get("base_min", 5.0))),
         "--ramp-base-max", str(float(cfg.get("base_max", 25.0))),
         "--corr-period-s", str(float(cfg.get("base_period_s", 20.0)))])


def _inject_callback_correlation(targets: dict) -> AnomalyResult:
    """CORRELATION anomaly: it breaks the relationship between two metrics
    without taking either of them out of its own band.

    All the other anomalies of the catalogue move a level: a metric leaves its
    band and a univariate detector catches it. Not this one. The node changes
    the SHAPE of the distribution of callback durations while leaving its
    centre unchanged: 90% of the callbacks become a bit faster and 10% much
    slower, and the two effects compensate.

        cb_mean_us   24.7 -> 24.7   unchanged, inside the band
        cb_p95_us    30.7 -> 48.5   inside the band (the baseline reaches 47.6)
        p95 / mean   1.25 -> 1.96   <- the information is ALL here

    Measured in simulation: L1 stays silent on cb_mean_us,
    cb_p95_us, cb_count, cpu_pct_mean and rss_mb_mean, while the pair
    (mean, p95) ends up 32 standard deviations from its normal relationship
    p95 = 1.297*mean - 1.37.

    The real counterpart is a node that develops occasional stalls (contention
    on a lock, a slow branch, a cache-miss pattern): the mean latency stays in
    place and nobody notices, but one time in ten the wait doubles.

    Why it exists: it is the only anomaly where a univariate detector is blind
    BY CONSTRUCTION. It serves to answer the question L2 exists for, which the
    rest of the catalogue does not put to the test.

    Note on the baseline: it needs to be long (300 s by default) because the
    scale of the durations changes every corr_period_s and enough changes are
    needed for the marginals to be wide. With 60 s the bands would be narrow
    and the degradation would leave them, making L1 fire and defeating the
    experiment.

    It is the safest injection of the catalogue: the node talks to itself, it
    does not touch actuators nor allocate memory. It costs ~15% of a core for
    the busy wait, present both in baseline and in degradation.
    """
    cfg = targets.get("callback_correlation", {})
    if not _has_degrading():
        return AnomalyResult(
            anomaly_type="callback_correlation", command=None,
            start_ns=0, end_ns=0, duration_seconds=0.0,
            target=None, return_code=-1, stdout_tail="",
            stderr_tail=
            "degrading_node_cpp non disponibile: questa anomalia esiste solo "
            "in C++, perche' i tracepoint di callback li emette solo rclcpp")
    return _run_degrading(
        "callback_correlation", "corr", cfg,
        ["--heartbeat-hz", str(float(cfg.get("heartbeat_hz", 100))),
         "--corr-msgs-per-tick", str(int(cfg.get("msgs_per_tick", 10))),
         "--corr-slow-frac", str(float(cfg.get("slow_frac", 0.10))),
         "--corr-mean-us", str(float(cfg.get("mean_us", 24.0))),
         "--corr-p95-us", str(float(cfg.get("p95_us", 48.0))),
         "--corr-scale-min", str(float(cfg.get("scale_min_us", 18.0))),
         "--corr-scale-max", str(float(cfg.get("scale_max_us", 40.0))),
         "--corr-period-s", str(float(cfg.get("scale_period_s", 20.0)))])


# The four relatives of callback_correlation. Same principle: in baseline a
# common quantity is made to vary so that both metrics of the pair carve out
# a wide band, in degradation they are held at different points of that band
# - applied to different pairs. Together they cover all the source
# combinations: LTTng with LTTng, psutil with LTTng, psutil with psutil, and
# the edge between two distinct nodes.
def _corr_common(name: str, mode: str, targets: dict,
                 extra: list[str] | None = None) -> AnomalyResult:
    cfg = targets.get(name, {})
    if not _has_degrading():
        # NAMED arguments on purpose: the positional version put -1 in the
        # target field and the empty string in return_code, shifted by one.
        # With target=-1 the downstream code that does (target or {}).get(...)
        # calls .get on an integer and raises, so a single run without the
        # package built brought down the check of the whole block.
        return AnomalyResult(
            anomaly_type=name, command=None,
            start_ns=0, end_ns=0, duration_seconds=0.0,
            target=None, return_code=-1, stdout_tail="",
            stderr_tail=
            "degrading_node_cpp non disponibile: la famiglia corr_* esiste solo "
            "in C++, perche' i tracepoint di callback li emette solo rclcpp")
    argv = ["--heartbeat-hz", str(float(cfg.get("heartbeat_hz", 100))),
            "--corr-n-min", str(float(cfg.get("n_min", 5.0))),
            "--corr-n-max", str(float(cfg.get("n_max", 15.0))),
            "--corr-cb-us", str(float(cfg.get("cb_us", 20.0))),
            "--corr-period-s", str(float(cfg.get("scale_period_s", 20.0)))]
    if "n_degrade" in cfg:
        argv += ["--corr-n-degrade", str(float(cfg["n_degrade"]))]
    return _run_degrading(name, mode, cfg, argv + list(extra or []))


def _inject_corr_publish_ratio(targets: dict) -> AnomalyResult:
    """pub_count <-> cb_count. The node receives everything and publishes less.

    Real fault: a node that starts DROPPING its own outputs silently. A
    validity filter that starts rejecting because a sensor went out of
    calibration, an output queue that overflows, an error branch that returns
    early without publishing. The node does not crash, consumes the same CPU
    and receives the same traffic: simply, two messages out of three no longer
    go out. Downstream, work goes on with stale data without anything
    signalling it.

    Why it is invisible to L1: pub_count drops, but stays inside the band that
    the load variation carved for it. A day of low traffic has the same
    pub_count. Only the RATIO with cb_count is impossible.
    """
    cfg = targets.get("corr_publish_ratio", {})
    return _corr_common(
        "corr_publish_ratio", "corr_pub", targets,
        ["--corr-keep-frac", str(float(cfg.get("keep_frac", 0.35)))])


def _inject_corr_cpu_per_message(targets: dict) -> AnomalyResult:
    """cpu_pct_mean <-> cb_count. The CPU no longer follows the work done.

    Real fault: the COST PER MESSAGE explodes. A cache that stops working, a
    retry loop against a resource that does not answer, a quadratic path that
    kicks in when a buffer exceeds a threshold. The node processes fewer
    messages but each costs twice as much: the CPU stays high and the
    throughput drops, and neither value alone is anomalous.

    It is the pair that crosses the border between the two sources:
    cpu_pct_mean comes from psutil, cb_count from the LTTng tracepoints. A
    model that treats the two channels separately cannot see it.
    """
    cfg = targets.get("corr_cpu_per_message", {})
    return _corr_common(
        "corr_cpu_per_message", "corr_cpu", targets,
        ["--corr-work-us", str(float(cfg.get("work_us", 40.0))),
         "--corr-work-mult", str(float(cfg.get("work_mult", 2.1)))])


def _inject_corr_thread_leak(targets: dict) -> AnomalyResult:
    """cpu_pct_mean <-> num_threads_mean. The threads are there, the work is not.

    Real fault: a THREAD POOL THAT LEAKS WORKERS. std::async without join, a
    callback group that creates a thread per request, a pool that resizes up
    and never down. The threads pile up and stay idle: the count rises, the
    CPU does not. Normally the two go together, because the threads of a
    healthy pool are there to work.

    On a long-running system it is the fault that shows up after days, when
    the thread count has reached a limit and the creates start failing - by
    then it is too late and the cause is far back in time.

    It is the pair entirely inside psutil: no tracing information can help.

    It replaces the attempt on vol_ctx_per_s. That column does not work for
    this purpose: measured it sits at 18600/s and is dominated
    by the wait of the rclcpp executor, not by the load of the node. It stayed
    flat while the CPU varied, so in baseline no relationship was born to be
    broken - negative slope, residual at 6% of the scale, breakage at only 3.9
    deviations against the 5 required.
    """
    cfg = targets.get("corr_thread_leak", {})
    return _corr_common(
        "corr_thread_leak", "corr_thr", targets,
        ["--corr-work-us", str(float(cfg.get("work_us", 40.0))),
         "--corr-work-mult", str(float(cfg.get("work_mult", 2.1)))])


def _inject_corr_broken_link(targets: dict) -> AnomalyResult:
    """pub_count of one node <-> cb_count of ANOTHER. The link breaks.

    Real fault: the producer publishes and the consumer does not receive. An
    incompatible QoS after an update, a wrong remap, a DDS link that loses
    packets, a queue that drops under load. Looked at one at a time the two
    nodes are fine: the producer publishes as much as always, the consumer
    works at a pace it has already had. Only the fact that the two numbers no
    longer match says that the link is broken.

    It is the case that separates the global models from the per-node ones.
    maha_node, pca_node_fusion and kitnet_node model each node on its own and
    are blind to this by construction; pca_global, dense_ae and usad see the
    whole vector and in principle can catch it. It is the experiment that
    decides whether the per-node fusion costs something.
    """
    cfg = targets.get("corr_broken_link", {})
    node_name = str(cfg.get("process_name") or "corr_link")
    # The sink lives as long as the producer, survival included: if it died
    # at the end of the injection, the disappearance of ITS columns would be
    # an oracle identical to the producer's. Same jitter (the plan is per run,
    # not per process), same tail.
    plan = _probe_plan(cfg)
    dur = plan["durata_degrado_s"] + \
        plan["baseline_totale_s"] + plan["post_run_s"] + 120.0

    # The consumer is a SEPARATE PROCESS, started before the producer. It is
    # not born from fork(): LTTng-UST registers the application when the
    # library is loaded, and the child of a fork inherits a registration that
    # holds for the parent's PID. The result was a node visible to psutil and
    # SILENT to the tracepoints - measured on the robot,
    # /corr_link_sink with 271 windows and zero callbacks, not even ending up
    # in unknown_*: simply absent. In simulation instead it worked, and that
    # is the worst case: something that works only sometimes is not
    # discovered in time.
    binary = _degrading_bin()
    sink = None
    if binary:
        sink = subprocess.Popen(
            [binary, "--mode", "corr_sink", "--node-name", node_name,
             "--baseline-s", str(dur), "--degrade-s", "0",
             "--heartbeat-hz", str(float(cfg.get("heartbeat_hz", 100)))],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(3.0)   # it must exist and be discovered BEFORE the producer
    try:
        return _corr_common(
            "corr_broken_link", "corr_chain", targets,
            ["--corr-route-frac", str(float(cfg.get("route_frac", 0.42)))])
    finally:
        if sink is not None:
            if plan["post_run_s"] > 0 and sink.poll() is None:
                # Survival: the sink stays alive together with the producer.
                # run_block.sh stops it after the recording stops (pkill on
                # 'degrading_node '), or its internal cap does.
                print(f"[anomaly_injector] sink left ALIVE (pid {sink.pid}): "
                      f"run_block stops it after the recording stops",
                      file=sys.stderr)
            else:
                sink.terminate()
                try:
                    sink.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    sink.kill()


def _inject_callback_slowdown(targets: dict) -> AnomalyResult:
    cfg = targets.get("callback_slowdown", {})
    dur = float(cfg.get("duration_seconds", 60))
    topic = str(cfg.get("target_topic", "/joint_states"))
    if _has_degrading():
        # cb_slow is the ONLY way to move cb_mean_us / cb_p95_us: the node
        # slows its own callbacks down inside an rclcpp executor, which really
        # emits the tracepoints.
        return _run_degrading(
            "callback_slowdown", "cb_slow", cfg,
            ["--cb-slow-ms", str(int(cfg.get("slowdown_ms", 500)))])
    argv = [
        sys.executable, str(REALISTIC_DIR / "callback_slowdown.py"),
        "--duration-s", str(int(dur)),
        "--target-topic", topic,
        "--target-type", str(cfg.get("target_type", "sensor_msgs/msg/JointState")),
        "--slowdown-ms", str(int(cfg.get("slowdown_ms", 500))),
        "--process-name", str(cfg.get("process_name", "slow_processor")),
    ]
    return _run_realistic("callback_slowdown", argv, dur + 90,
                          target={"target_topic": topic})


def _inject_topic_subscriber_storm(targets: dict) -> AnomalyResult:
    cfg = targets.get("topic_subscriber_storm", {})
    dur = float(cfg.get("duration_seconds", 60))
    argv = [
        sys.executable, str(REALISTIC_DIR / "topic_subscriber_storm.py"),
        "--duration-s", str(int(dur)),
        "--max-subs", str(int(cfg.get("max_subs", 200))),
        "--process-name", str(cfg.get("process_name", "hungry_subscriber")),
    ]
    return _run_realistic("topic_subscriber_storm", argv, dur + 120)


def _inject_tf_publisher_drop(targets: dict) -> AnomalyResult:
    cfg = targets.get("tf_publisher_drop", {})
    node = str(cfg.get("target_node", "arm_left_kinematics_publisher"))
    freeze = float(cfg.get("freeze_seconds", 30))
    # Positional interface, and the script refuses critical publishers on
    # its own. Do not defeat that check from here.
    argv = ["bash", str(TF_PUBLISHER_DROP_SH),
            node, str(int(freeze))]
    r = _run_realistic("tf_publisher_drop", argv, freeze + 60,
                       target={"target_node": node})
    if r.return_code == 2:
        # Appended to stderr_tail, which is written to anomaly_log.json.
        r.stderr_tail += ("\nil target e' un publisher critico: cambia "
                          "tf_publisher_drop.target_node nel targets yaml")
    return r


HANDLERS: dict[str, Callable[[dict], AnomalyResult]] = {
    "cpu_burst_60s": _inject_cpu_burst_60s,
    "cpu_pulse_5s": _inject_cpu_pulse_5s,
    "cpu_pulse_15s": _inject_cpu_pulse_15s,
    "cpu_drift_5min": _inject_cpu_drift_5min,
    "ram_exhaust_90s": _inject_ram_exhaust_90s,
    "io_disk_90s": _inject_io_disk_90s,
    "network_throttle_60s": _inject_network_throttle_60s,
    "kill_controller": _inject_kill_controller,
    "freeze_node_30s": _inject_freeze_node_30s,
    "topic_spike": _inject_topic_spike,
    "hri_memory_leak": _inject_hri_memory_leak,
    "node_cpu_runaway": _inject_node_cpu_runaway,
    "callback_slowdown": _inject_callback_slowdown,
    "cpu_creep": _inject_cpu_creep,
    "callback_correlation": _inject_callback_correlation,
    "corr_publish_ratio": _inject_corr_publish_ratio,
    "corr_cpu_per_message": _inject_corr_cpu_per_message,
    "corr_thread_leak": _inject_corr_thread_leak,
    "corr_broken_link": _inject_corr_broken_link,
    "tf_publisher_drop": _inject_tf_publisher_drop,
    "topic_subscriber_storm": _inject_topic_subscriber_storm,
    "satura_cpu": lambda t: _inject_saturation("satura_cpu", t),
    "satura_mem": lambda t: _inject_saturation("satura_mem", t),
    "satura_cpu_ombra": lambda t: _inject_saturation("satura_cpu_ombra", t),
    "satura_mem_ombra": lambda t: _inject_saturation("satura_mem_ombra", t),
}

# Excluded from Phase 5 by the plan (sez. 4.3): on a real TIAGo they can
# leave the robot moving without feedback or inert in an unstable pose.
DANGEROUS = {"kill_controller", "freeze_node_30s"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3 anomaly injector")
    parser.add_argument(
        "--type", required=True, metavar="TYPE",
        help="Anomaly type to inject (blocks until done). With --piano-json "
             "the types this program does NOT inject but whose plan it can "
             "compute are accepted too, that is the four overt faults on a "
             "real node, injected by real_node_degradation.py: they must "
             "however be declared in the targets yaml. "
             f"Injectable types: {', '.join(sorted(HANDLERS))}.",
    )
    parser.add_argument(
        "--log-file", type=Path, default=None,
        help="JSON file to write the structured anomaly record into. "
             "Mandatory except with --piano-json and --dry-run, which do not "
             "inject anything.",
    )
    parser.add_argument(
        "--targets-yaml", type=Path, default=None,
        help="Path to the fault catalogue, e.g. configs/faults/tiago_pro.yaml "
             "(only needed for ROS-driven anomalies: kill_controller, "
             "freeze_node_30s, topic_spike).",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print the timeline of the run (warm-up, jitter, degradation, "
             "survival) without launching anything.",
    )
    parser.add_argument(
        "--jitter-seed", type=int, default=None,
        help="Seed of the baseline jitter (anti-oracle protocol). Without it, "
             "it is derived from the position master seed (2026-08-16: this is "
             "how a run is repeatable in economico and fisso too, where the "
             "wait depends on this jitter); without that either, a new one is "
             "generated and written in the log of the run.",
    )
    parser.add_argument(
        "--anticipo-s", type=float, default=0.0,
        help="Seconds ADDED to the warm-up of the dummy nodes (anti-oracle "
             "protocol, 2026-08-13). run_block.sh launches the injector at the "
             "start of the recording with --anticipo-s equal to the clean "
             "seconds: the dummy node is born with the recording and the onset "
             "stays where it was. Default 0 = behaviour identical to before.",
    )
    parser.add_argument(
        "--modo-posizione", choices=POSITION_MODES, default=None,
        help="Anti-position protocol (2026-08-16). completo: wait, duration "
             "and tail drawn. economico: only the tail, for when machine time "
             "is not enough. fisso: no draw, behaviour of 2026-08-12. "
             "Without this option the mode declared "
             "by the targets yaml applies "
             "(protocollo_posizione.modo_predefinito), and without that key "
             f"'{DEFAULT_POSITION_MODE}'. The mode used ends up in the "
             "manifest.",
    )
    parser.add_argument(
        "--seme-posizione", type=int, default=None,
        help="MASTER seed of the three position draws. Without it, a new one "
             "is generated and written in the log. The three child seeds "
             "derive from it in a stable way and are in the log too.",
    )
    for _n in ("attesa", "durata", "coda"):
        parser.add_argument(
            f"--seme-{_n}", type=int, default=None,
            help=f"Seed of the '{_n}' draw alone. It serves to redo a "
                 f"recording changing a single draw; without it, it derives "
                 f"from the master seed.",
        )
    parser.add_argument(
        "--piano-json", action="store_true",
        help="Print the plan of the run as JSON on stdout and exit, without "
             "launching anything and without touching the system. This is how "
             "run_block.sh knows how long the tail is BEFORE recording.",
    )
    parser.add_argument(
        "--coppia", default=None,
        help="Identifier of the twin pair (2026-08-16). The twin on a real "
             "node launched by real_node_degradation.py receives the same "
             "string: this is how the paired analysis finds the two rows. It "
             "ends up in the protocollo field of the log and from there in "
             "the manifest.",
    )
    parser.add_argument(
        "--bersagli-di", default=None, metavar="TYPE",
        help="The type whose bersagli_ammessi decide the target of the plan. "
             "It serves the twin on a real node, which asks for the plan of "
             "its dummy node with --type and the seed of the pair, but draws the "
             "node among those of its own catalogue entry. Without it, --type "
             "applies. A type without bersagli_ammessi draws nothing and the "
             "plan gets no target.",
    )
    parser.add_argument(
        "--allow-dangerous", action="store_true",
        help="Allow the two types excluded from Phase 5 "
             "(kill_controller, freeze_node_30s).",
    )
    args = parser.parse_args()
    _TWINS["coppia"] = args.coppia

    targets = {}
    if args.targets_yaml is not None:
        if args.targets_yaml.exists():
            with args.targets_yaml.open() as f:
                targets = yaml.safe_load(f) or {}
        else:
            print(f"warning: targets yaml not found: {args.targets_yaml}",
                  file=sys.stderr)

    # ── WHO CAN ASK FOR A PLAN AND WHO CAN BE INJECTED ──
    #
    # --type has no choices=HANDLERS, which would make argparse reject an
    # unknown name before any further step: that protection sits two lines
    # down and is split in two, because the four
    # overt faults on a real node are types whose PLAN this program can
    # compute (the three draws come from here, and from no other place can
    # they end up in the manifest) but that it CANNOT inject, because
    # real_node_degradation.py injects them, acting on a process from outside.
    #
    #   with --piano-json  it is enough for the type to be declared in the
    #                      targets yaml;
    #   without            it must be in HANDLERS, as before.
    #
    # This way a typo keeps stopping here in both cases, and the difference
    # between the two lists is written instead of implicit.
    if args.type not in HANDLERS:
        if not args.piano_json:
            print(f"refused: '{args.type}' is not a type this injector can "
                  f"inject. Injectable types: "
                  f"{', '.join(sorted(HANDLERS))}. The four overt faults on "
                  f"a real node are injected by real_node_degradation.py: "
                  f"here only their plan can be asked for, with --piano-json.",
                  file=sys.stderr)
            sys.exit(2)
        if args.type not in targets:
            # The word "refuso" (Italian for typo) is kept in the message:
            # tests/data/test_real_node_overt_faults.py looks for it.
            print(f"refused: '{args.type}' is not in HANDLERS and not declared "
                  f"in {args.targets_yaml} either: it is not a type, it is a "
                  f"typo (refuso). Without its entry in the catalogue the plan "
                  f"would use the generic intervals and nobody would notice.",
                  file=sys.stderr)
            sys.exit(2)

    if args.type in DANGEROUS and not args.allow_dangerous:
        print(
            f"refused: '{args.type}' is excluded from Phase 5 (plan sec. 4.3). "
            f"On a real TIAGo it can leave the robot moving without "
            f"feedback or inert in an unstable pose. If you know what you are "
            f"doing, --allow-dangerous.",
            file=sys.stderr,
        )
        sys.exit(3)

    if args.anticipo_s < 0:
        print("--anticipo-s cannot be negative", file=sys.stderr)
        sys.exit(2)
    _LEAD["s"] = float(args.anticipo_s)

    # The jitter is seeded HERE only if someone asked for it by name. Without
    # that, init_position seeds it by deriving it from the master seed: it is
    # the repeatability repair, and doing it here with urandom
    # would cancel it (the urandom seed would already have been used and
    # "esplicito" would stay false only in appearance).
    if args.jitter_seed is not None:
        _init_jitter(args.jitter_seed, esplicito=True)
    try:
        mode = args.modo_posizione or default_mode(targets)
        init_position(
            mode, targets, args.type,
            seme_master=args.seme_posizione,
            seeds={"attesa": args.seme_attesa, "durata": args.seme_durata,
                   "coda": args.seme_coda},
            target_type=args.bersagli_di)
    except ValueError as e:
        # No start: a run collected with an interval that breaks a guarantee
        # is a run the checker will reject when the campaign is over, that is
        # machine time thrown away without noticing.
        print(f"[anomaly_injector] {e}", file=sys.stderr)
        sys.exit(2)

    if args.piano_json:
        # Pure computation: no process launched, no file touched.
        cfg = targets.get(args.type, {}) or {}
        plan = _probe_plan(cfg)
        plan["tipo"] = args.type
        json.dump(plan, sys.stdout, indent=None, sort_keys=True)
        sys.stdout.write("\n")
        sys.exit(0)

    handler = HANDLERS[args.type]
    if args.dry_run:
        # For the dummy node family the timeline is the contract of the anti-oracle
        # protocol: it is printed in full, so the dry run shows jitter and
        # survival without touching the system.
        dummy_node_family = {
            "callback_correlation", "corr_publish_ratio",
            "corr_cpu_per_message", "corr_thread_leak", "corr_broken_link",
            "cpu_creep", "hri_memory_leak", "node_cpu_runaway",
            "callback_slowdown", "satura_cpu", "satura_mem",
            "satura_cpu_ombra", "satura_mem_ombra",
        }
        if args.type in dummy_node_family:
            cfg = targets.get(args.type, {}) or {}
            plan = _probe_plan(cfg)
            degrade = plan["durata_degrado_s"]
            t_on = plan["baseline_totale_s"]
            t_off = t_on + degrade
            print(f"DRY RUN: timeline of {args.type} (nothing is launched)")
            print(f"  position protocol: mode "
                  f"{plan['modo_posizione']}"
                  + (f" ({plan['posizione_spenta_perche']})"
                     if plan["posizione_spenta_perche"] else ""))
            if plan["modo_posizione"] != "fisso":
                for name in ("attesa", "durata", "coda"):
                    inter = plan.get(f"{name}_intervallo_s")
                    if not inter:
                        continue
                    val = (plan["attesa_s"] if name == "attesa" else
                           plan["durata_degrado_s"] if name == "durata" else
                           plan["coda_s"])
                    print(f"    {name:7s} {val:7.1f}s  from U({inter[0]:.0f},"
                          f"{inter[1]:.0f})  seed {plan[f'{name}_seme']}")
                print(f"    expected recording: "
                      f"{plan['durata_registrazione_prevista_s'] / 60:.1f} "
                      f"minutes")
            if plan["modo_posizione"] == "completo":
                print(f"  t+0s      dummy node start "
                      f"({cfg.get('process_name', 'degrading_node')}): "
                      f"born at the START OF THE RECORDING, the drawn wait "
                      f"IS the warm-up (0-200 jitter off)")
            elif plan["anticipo_s"] > 0:
                print(f"  t+0s      dummy node start "
                      f"({cfg.get('process_name', 'degrading_node')}): "
                      f"born at the START OF THE RECORDING (--anticipo-s)")
                print(f"  warm-up: lead {plan['anticipo_s']:.0f}s "
                      f"(the clean part of the run) + {plan['node_baseline_s']:.0f}s "
                      f"declared + jitter {plan['baseline_jitter_s']:.1f}s "
                      f"(seed {plan['baseline_jitter_seed']}, uniform "
                      f"0-{plan['baseline_jitter_max_s']:.0f}s)")
            else:
                print(f"  t+0s      dummy node start "
                      f"({cfg.get('process_name', 'degrading_node')})")
                print(f"  warm-up: {plan['node_baseline_s']:.0f}s declared "
                      f"+ jitter {plan['baseline_jitter_s']:.1f}s "
                      f"(seed {plan['baseline_jitter_seed']}, uniform "
                      f"0-{plan['baseline_jitter_max_s']:.0f}s)")
            print(f"  t+{t_on:.0f}s   degradation start (duration {degrade:.0f}s)")
            if plan["post_run_s"] > 0:
                print(f"  t+{t_off:.0f}s   degradation end: the dummy node STAYS ALIVE "
                      f"in baseline (cap {plan['post_run_s']:.0f}s), "
                      f"run_block stops it after the recording stops")
            else:
                print(f"  t+{t_off:.0f}s   degradation end and dummy node exit "
                      f"(post_run_seconds absent: old behaviour)")
            if plan["coda_s"] is not None:
                print(f"  t+{t_off + plan['coda_s']:.0f}s   recording "
                      f"stop: drawn tail "
                      f"{plan['coda_s']:.0f}s (slept by run_block.sh, not "
                      f"by this process)")
        else:
            print(f"DRY RUN: would invoke handler for {args.type}")
        sys.exit(0)

    if args.log_file is None:
        print("--log-file is mandatory when actually injecting",
              file=sys.stderr)
        sys.exit(2)

    print(f"[anomaly_injector] type={args.type} starting…", file=sys.stderr)
    result = handler(targets)
    print(
        f"[anomaly_injector] type={args.type} done in "
        f"{result.duration_seconds:.1f}s rc={result.return_code}",
        file=sys.stderr,
    )

    args.log_file.parent.mkdir(parents=True, exist_ok=True)
    with args.log_file.open("w") as f:
        json.dump({"anomalies": [asdict(result)]}, f, indent=2)
    print(f"[anomaly_injector] log: {args.log_file}", file=sys.stderr)

    # Exit non-zero if the inner command failed.
    #
    # Do NOT tolerate -1 here. -1 means "killed by the timeout", that is
    # failed. The only case where a timeout is the expected outcome is
    # topic_spike, where "ros2 topic pub" runs forever and stops only by
    # expiring: that handler normalizes its own -1 to zero by itself.
    # Tolerating it here too hid the real failures: on the
    # robot network_throttle_60s died after 10s because sudo asked for the
    # password, and the block recorded the run as "ok".
    sys.exit(0 if result.return_code == 0 else (result.return_code or 1))


if __name__ == "__main__":
    main()
