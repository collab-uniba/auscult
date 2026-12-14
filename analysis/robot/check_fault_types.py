#!/usr/bin/env python3
"""Says whether a TIPI line can be launched, BEFORE switching the robot on.

Born, after block 182 spent eight minutes of robot on a run
that the injector refused at the start: `freeze_node_30s` is in DANGEROUS of
anomaly_injector.py (plan sec. 4.3) and the refusal comes only when the
recording is already running, with the outcome written in the index as
`iniezione_fallita`.

It looks at three things, the three that did damage at least once:

  1. the type exists as injectable: either it is in HANDLERS of the injector
     (dummy node), or it has family `franco_nodo_vero` in the catalogue, or it is a
     twin with `gemella_di`. Otherwise it is a typo.
  2. the type is not in DANGEROUS, which the injector refuses without
     --allow-dangerous.
  3. the type has its three draws, that is `protocollo_posizione` in the
     catalogue, or it inherits them from the twin dummy node. Without them, the
     onset is always at the same point of the recording and the position
     oracle comes back: it is the defect that cost the first withdrawn result
.

And a fourth on the whole line: if there is a twin, its dummy node must be in the
same block, otherwise the draws are not paired and the twin-arm comparison,
which is the only reason for those runs, is not made.

Usage:
    python3 check_fault_types.py "congelamento_nodo_vero freeze_node_30s"
    python3 check_fault_types.py --catalogo configs/faults/tiago.yaml "cpu_creep creep_nodo_vero"
    python3 check_fault_types.py --tutti        # report card of the whole catalogue

Exits 0 if the line can be launched, 1 if not.
"""
from __future__ import annotations

import argparse
import os
import pathlib
import re
import sys

import yaml

# The repository checkout: REPO_DIR from the environment (as the shell scripts
# of robot/ export it), otherwise the parent of robot/. Only code and configs
# are read from it.
REPO_DIR = pathlib.Path(os.environ.get("REPO_DIR") or pathlib.Path(__file__).resolve().parents[1])
INJECTOR = REPO_DIR / "ros2_anomaly" / "injection" / "anomaly_injector.py"
CATALOGUE = REPO_DIR / "configs" / "faults" / "tiago_pro.yaml"
NOT_TYPES = {"protocollo_posizione", "scenario_per_run", "robot"}


def read_injector(path: pathlib.Path) -> tuple[set[str], set[str]]:
    """HANDLERS and DANGEROUS read from the source, not copied here."""
    src = path.read_text()
    m = re.search(r"^HANDLERS[^=]*=\s*\{(.*?)^\}", src, re.S | re.M)
    handlers = set(re.findall(r'"([a-z0-9_]+)":', m.group(1))) if m else set()
    d = re.search(r"^DANGEROUS\s*=\s*\{(.*?)\}", src, re.S | re.M)
    dangerous = set(re.findall(r'"([a-z0-9_]+)"', d.group(1))) if d else set()
    return handlers, dangerous


def judge(fault_type, cat, handlers, dangerous, catalogue_name=CATALOGUE.name):
    """(admitted, list of reasons) for a single type."""
    v = cat.get(fault_type)
    v = v if isinstance(v, dict) else {}
    reasons = []
    if fault_type not in cat:
        reasons.append(f"has no entry in {catalogue_name}: without it, the plan uses "
                       "the generic intervals and nobody notices")
    is_probe = fault_type in handlers
    is_overt = v.get("famiglia") == "franco_nodo_vero"
    twin = v.get("gemella_di")
    if not (is_probe or is_overt or twin):
        reasons.append("it is not injectable: neither in HANDLERS of the injector, "
                       "nor family franco_nodo_vero, nor twin of a dummy node")
    if fault_type in dangerous:
        reasons.append("it is in DANGEROUS of the injector (plan sec. 4.3): "
                       "refused without --allow-dangerous")
    if v.get("nodo") == "DA_SCEGLIERE":
        reasons.append("the target node in the catalogue is still DA_SCEGLIERE")
    if "protocollo_posizione" not in v and not twin:
        reasons.append("it has no protocollo_posizione: no draw of wait, length "
                       "and tail, so a fixed onset and a position oracle")
    return (not reasons), reasons


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("tipi", nargs="?", default="")
    ap.add_argument("--catalogo", default=str(CATALOGUE))
    ap.add_argument("--iniettore", default=str(INJECTOR))
    ap.add_argument("--tutti", action="store_true",
                    help="report card of all the entries of the catalogue")
    a = ap.parse_args()

    cat = yaml.safe_load(pathlib.Path(a.catalogo).read_text()) or {}
    handlers, dangerous = read_injector(pathlib.Path(a.iniettore))
    catalogue_name = pathlib.Path(a.catalogo).name

    if a.tutti:
        print(f"catalogue {catalogue_name}, "
              f"{len(handlers)} injectable dummy nodes, {len(dangerous)} forbidden\n")
        for fault_type in sorted(k for k, v in cat.items()
                                 if isinstance(v, dict) and k not in NOT_TYPES):
            ok, reasons = judge(fault_type, cat, handlers, dangerous, catalogue_name)
            print(f"  {'ok     ' if ok else 'NO     '}{fault_type}")
            for m in reasons:
                print(f"            {m}")
        return 0

    types = a.tipi.split()
    if not types:
        print("nothing to check: pass the types between quotes, "
              "as you put them in TIPI", file=sys.stderr)
        return 1

    problems = 0
    for fault_type in types:
        ok, reasons = judge(fault_type, cat, handlers, dangerous, catalogue_name)
        print(f"  {'ok  ' if ok else 'NO  '}{fault_type}")
        for m in reasons:
            print(f"        {m}")
        problems += 0 if ok else 1

    for fault_type in types:
        v = cat.get(fault_type) if isinstance(cat.get(fault_type), dict) else {}
        dummy_node = v.get("gemella_di")
        if dummy_node and dummy_node not in types:
            print(f"  NO  {fault_type} is the twin of {dummy_node}, which is not in this "
                  "line: the draws would not be paired and the preflight "
                  "rejects the twin (override GEMELLE_SPAIATE=1)")
            problems += 1

    print()
    print("line can be launched" if not problems
          else f"line can NOT be launched: {problems} problems")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
