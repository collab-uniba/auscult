#!/usr/bin/env python3
"""Remedy 5c: the Pro and TIAGo catalogues must declare the SAME values for the protocol keys of the two dummy nodes on an injected node (node_cpu_runaway, callback_slowdown) and the same general protocollo_posizione block.

The reason: the two files are read separately (anomaly_injector --targets-yaml, run_block.sh TARGETS) and a value changed in only one of them would produce two campaigns with different protocols without any error. It exits 0 if they agree, 1 if they differ, printing key by key. For information it also compares the types of the step block and of the creep block that share the draws.

Usage: python3 robot/compare_probe_catalogues.py [pro.yaml tiago.yaml]
"""
import os
import sys
from pathlib import Path

import yaml

# The catalogues live in configs/faults/ of the repository checkout: REPO_DIR
# from the environment, otherwise the parent of robot/.
REPO_DIR = Path(os.environ.get("REPO_DIR") or Path(__file__).resolve().parents[1])
FAULTS_DIR = REPO_DIR / "configs" / "faults"
PRO = Path(sys.argv[1]) if len(sys.argv) > 1 else FAULTS_DIR / "tiago_pro.yaml"
C_TIAGO = Path(sys.argv[2]) if len(sys.argv) > 2 else FAULTS_DIR / "tiago.yaml"
# The keys that govern the injector gate and the draws (anomaly_injector.py, init_posizione and intervalli_posizione).
KEYS = ("node_baseline_seconds", "baseline_jitter_max_seconds", "post_run_seconds",
        "porta_il_protocollo_nel_log", "protocollo_posizione", "duration_seconds")
DUMMY_NODES = ("node_cpu_runaway", "callback_slowdown")
OTHERS = ("finta_nodo_vero", "congelamento_nodo_vero", "cpu_impulso_nodo_vero",
          "cpu_creep", "creep_nodo_vero", "cpu_gradino_nodo_vero")


def main() -> int:
    p = yaml.safe_load(PRO.read_text()) or {}
    c = yaml.safe_load(C_TIAGO.read_text()) or {}
    rc = 0
    gp, gc = p.get("protocollo_posizione"), c.get("protocollo_posizione")
    print("general protocollo_posizione:", "same" if gp == gc else "DIFFERENT")
    if gp != gc:
        rc = 1
        print("  pro:", gp)
        print("  tiago:", gc)
    for t in DUMMY_NODES:
        for k in KEYS:
            a, b = (p.get(t) or {}).get(k), (c.get(t) or {}).get(k)
            if a != b:
                rc = 1
            print(f"{t:18s} {k:28s} {'same' if a == b else 'DIFFERENT':9s} pro={a} tiago={b}")
    for t in OTHERS:
        a = {k: (p.get(t) or {}).get(k) for k in KEYS}
        b = {k: (c.get(t) or {}).get(k) for k in KEYS}
        diff = {k: (a[k], b[k]) for k in KEYS if a[k] != b[k]}
        print(f"(info) {t:24s}", "same" if not diff else f"DIFFERENT {diff}")
    print("OUTCOME:", "in step" if rc == 0
          else "DIFFERENT: align the two catalogues before recording")
    return rc


if __name__ == "__main__":
    sys.exit(main())
