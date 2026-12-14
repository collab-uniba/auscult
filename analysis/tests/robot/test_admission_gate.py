"""Tests of robot/admission_gate.py on synthetic blocks.

Every block is built here, in a temporary folder, with the files the gate reads (INDICE.tsv, ponte/, the decoded
baseline and runs, memoria.json, coabitazione.json, the CTF streams); no recorded block is read. Every scenario makes
one criterion pass, fail or not apply, and the test checks the outcome of every criterion and the exit code.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from ros2_anomaly.config import REPO_ROOT

GATE = REPO_ROOT / "robot" / "admission_gate.py"

# node -> pid in the synthetic stack: /controller_manager hosts two more nodes, as ros2_control_node does.
NODES = {"/controller_manager": 100, "/joint_state_broadcaster": 100, "/head_controller": 100,
         "/twist_mux": 200, "/move_group": 300, "/robot_state_publisher": 400, "/hri_face_detect": 500,
         "/led_manager_node": 600, "/play_motion2_executor": 700, "/aux_node": 800}
POOLS = ["/eulero_db_client_impl_1a2b3c4d", "/eulero_db_client_impl_5e6f7a8b"]
RUNS = ["01_cpu_creep", "02_corr_broken_link"]
BASE_ENV = {"NOMINATI_MIN": "10", "CGROUP_ATTESI": "6"}
COLUMNS = ["window_id", "node_name", "pid", "cb_count", "pub_count", "take_count", "rss_mb_mean"]


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _rows(windows: int, cb: dict | None = None, rss: dict | None = None, extra: list | None = None,
          silent_after: dict | None = None) -> list[dict]:
    cb, rss, silent_after = cb or {}, rss or {}, silent_after or {}
    out = []
    for w in range(windows):
        for n, pid in NODES.items():
            c = cb.get(n, 10)
            if n in silent_after and w >= silent_after[n]:
                c = 0
            out.append({"window_id": w, "node_name": n, "pid": pid, "cb_count": c, "pub_count": 5,
                        "take_count": 3,
                        "rss_mb_mean": rss.get(n, 900.0 if n == "/twist_mux" else 120.0 if pid == 100 else 50.0)})
        for e in extra or []:
            out.append({"window_id": w, **e})
    return out


def build_block(root: Path, *, movimento=None, discarded=0, restart=None, nodes_after=None, lists=True,
                emptied=0, corrected=None, cm_rss=120.0, twist_rss=900.0, anon=None, memory=None, sentinel=None,
                run_cb=None, run_silent=None, ctf_small=None, base_silent=None, only_baseline=False,
                undecoded=None, no_baseline=False) -> Path:
    """A decoded block in root with the given defects; with no argument every criterion passes."""
    root.mkdir(parents=True, exist_ok=True)
    runs = [] if only_baseline else list(RUNS)
    folders = ["00_baseline"] + runs
    movimento = movimento or {}
    with (root / "INDICE.tsv").open("w") as fh:
        fh.write("# pila_nella_traccia=si testimone=si guardia_memoria=si\n")
        fh.write(f"# ponte: eventi_scartati={discarded} buffer=262144x4\n")
        fh.write("run\ttipo\tinizio\tdurata_s\tfinestre\tesito\tcartella\tmovimento\n")
        for i, f in enumerate(folders):
            fh.write(f"{i:02d}\t{f[3:]}\t2026-01-01T10:00:00\t600\t60\tok\t{f}\t{movimento.get(f, 'si')}\n")
    ponte = root / "ponte"
    ponte.mkdir()
    rj = {"eventi_scartati": discarded, "n_nodi_prima": len(NODES) + len(POOLS), "n_nodi_dopo": len(NODES) + len(POOLS),
          "tornati_tutti": True, "secondi_ponte_prima_della_baseline": 312,
          "cgroup_delegati": [f"/sys/fs/cgroup/path{i}" for i in range(6)]}
    rj.update(restart or {})
    (ponte / "riavvio.json").write_text(json.dumps(rj))
    if lists:
        before = list(NODES) + POOLS
        (ponte / "nodi_prima.txt").write_text("\n".join(before) + "\n")
        (ponte / "nodi_dopo.txt").write_text("\n".join(nodes_after if nodes_after is not None else before) + "\n")
    for f in folders:
        d = root / f
        d.mkdir(exist_ok=True)
        (d / "memoria.json").write_text(json.dumps({"verdetto": (memory or {}).get(f, "ok")}))
        (d / "coabitazione.json").write_text(json.dumps({"verdetto": (sentinel or {}).get(f, "QUIETA")}))
    if not no_baseline:
        s = root / "00_baseline" / "traces" / "session_1"
        s.mkdir(parents=True)
        (s / "ponte.json").write_text(json.dumps({"righe": {"righe_psutil_svuotate": emptied},
                                                  "nodi_corretti": corrected or {}}))
        (s / "node_pid_map.json").write_text(json.dumps({"nodi": {"/orchestrator_v2": [{"pid": 777}]}}))
        rss = {"/twist_mux": twist_rss}
        rss.update({n: cm_rss for n, p in NODES.items() if p == 100})
        _write_csv(s / "aggregated_000.csv", _rows(60, rss=rss, extra=anon, silent_after=base_silent))
    for f in runs:
        if f in (undecoded or []):
            continue
        s = root / f / "traces" / "session_1"
        cb = {n: 10 * (run_cb or {}).get(f, 1.0) for n in NODES}
        for n in (run_silent or {}).get(f, []):
            cb[n] = 0
        _write_csv(s / "aggregated_000.csv", _rows(20, cb=cb))
    for f in folders:
        s = root / f / "traces" / "session_1"
        if not s.is_dir():
            continue
        ctf = s / "ctf" / "ust" / "uid" / "1000" / "64-bit"
        ctf.mkdir(parents=True)
        for k in range(4):
            size = 1000 if (ctf_small or {}).get(f) == k else 4000
            (ctf / f"ros2channel_{k}").write_bytes(b"\0" * size)
    return root


# Scenario: (builder arguments, extra environment, expected outcome of every criterion, expected exit code).
# Criteria in the order the gate prints them.
ORDER = ["5", "2", "4a", "4b", "3a", "1", "3b", "6", "7", "8", "9", "10"]
ALL_PASS = {c: "PASS" for c in ORDER}


def _exp(**changes):
    e = dict(ALL_PASS)
    e.update({k.replace("c", "", 1): v for k, v in changes.items()})
    return e


ANON_TRACE = {"node_name": "unknown_555", "pid": 555, "cb_count": 4, "pub_count": 0, "take_count": 0,
              "rss_mb_mean": 30.0}
ANON_OURS = {"node_name": "unknown_777", "pid": 777, "cb_count": 4, "pub_count": 0, "take_count": 0,
             "rss_mb_mean": 30.0}
ANON_PSUTIL = {"node_name": "unknown_888", "pid": 888, "cb_count": 0, "pub_count": 0, "take_count": 0,
               "rss_mb_mean": 30.0}

SCENARIOS = {
    "all_pass": ({}, {}, ALL_PASS, 0),
    "anonymous_with_trace": ({"anon": [ANON_TRACE]}, {}, _exp(c1="NO-GO"), 1),
    "anonymous_ours_and_placeholder": ({"anon": [ANON_OURS, ANON_PSUTIL]}, {}, ALL_PASS, 0),
    "too_few_named": ({}, {"NOMINATI_MIN": "11"}, _exp(c1="NO-GO"), 1),
    "events_discarded": ({"discarded": 3}, {}, _exp(c2="NO-GO"), 1),
    "rows_emptied": ({"emptied": 5, "corrected": {"/amcl": 5}}, {}, _exp(c3a="NO-GO"), 1),
    "rows_emptied_declared": ({"emptied": 5, "corrected": {"/amcl": 5}}, {"NODI_RINATI_ATTESI": "/amcl"},
                              ALL_PASS, 0),
    "controller_without_psutil": ({"cm_rss": float("nan")}, {}, _exp(c3b="NO-GO"), 1),
    "node_not_back": ({"nodes_after": list(NODES)[:-1] + POOLS}, {}, _exp(c4a="NO-GO"), 1),
    "only_a_pool_shrinks": ({"nodes_after": list(NODES) + POOLS[:1]}, {}, ALL_PASS, 0),
    "raw_counts_without_lists": ({"lists": False, "restart": {"n_nodi_dopo": 11}}, {}, _exp(c4a="NO-GO"), 1),
    "cgroups_missing": ({"restart": {"cgroup_delegati": ["/a", "/b"]}}, {}, _exp(c4b="NO-GO"), 1),
    "cgroups_none_in_simulation": ({"restart": {"cgroup_delegati": []}}, {"CGROUP_ATTESI": "0"}, ALL_PASS, 0),
    "robot_still": ({"movimento": {"02_corr_broken_link": "no"}}, {}, _exp(c5="NO-GO"), 1),
    "rss_of_the_creation_session": ({"twist_rss": 1115.0}, {}, _exp(c6="NO-GO"), 1),
    "rss_reference_skipped": ({"twist_rss": 1115.0}, {"RIFERIMENTO_RSS": "0"}, ALL_PASS, 0),
    "memory_contaminated": ({"memory": {"01_cpu_creep": "contaminata"}}, {}, _exp(c7="NO-GO"), 1),
    "sentinel_contaminated": ({"sentinel": {"00_baseline": "CONTAMINATA"}}, {}, _exp(c7="NO-GO"), 1),
    "stack_halved": ({"run_cb": {"02_corr_broken_link": 0.5}}, {}, _exp(c8="NO-GO"), 1),
    "nodes_silent_in_a_run": ({"run_silent": {"01_cpu_creep": ["/move_group", "/aux_node"]}}, {},
                              _exp(c8="NO-GO"), 1),
    "silent_nodes_declared": ({"run_silent": {"01_cpu_creep": ["/move_group"]}},
                              {"NODI_MUTI_ATTESI": "/move_group", "TOLL_CB": "0.5"}, ALL_PASS, 0),
    # A declared run that is not decoded does NOT fail criterion 8: the detail says «not decoded» and the criterion
    # passes on the runs that are decoded. It is how the gate that admitted the blocks behaves, reproduced as it is.
    "run_not_decoded": ({"undecoded": ["02_corr_broken_link"]}, {}, ALL_PASS, 0),
    "baseline_only": ({"only_baseline": True}, {}, _exp(c8="NA"), 0),
    "stream_stopped": ({"ctf_small": {"01_cpu_creep": 2}}, {}, _exp(c9="NO-GO"), 1),
    "node_silent_in_baseline_warning": ({"base_silent": {"/led_manager_node": 12}}, {}, ALL_PASS, 0),
    "node_silent_in_baseline_rejects": ({"base_silent": {"/led_manager_node": 12}}, {"CRITERIO_10_BOCCIA": "1"},
                                        _exp(c10="NO-GO"), 1),
}


def outcomes(stdout: str) -> dict:
    """criterion -> PASS / NO-GO / NA, from the printed report (the first token of the name is the criterion)."""
    res = {}
    for line in stdout.splitlines():
        line = line.strip()
        if line.startswith("[") and "] " in line:
            label, rest = line[1:].split("] ", 1)
            res[rest.split(".", 1)[0]] = label
    return res


def run_gate(block: Path, env: dict, gate: Path = GATE) -> tuple[int, str]:
    r = subprocess.run([sys.executable, str(gate), str(block)], capture_output=True, text=True, timeout=120,
                       env={**os.environ, **BASE_ENV, **env})
    return r.returncode, r.stdout + r.stderr


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_scenario(tmp_path, name):
    kw, env, expected, rc_expected = SCENARIOS[name]
    block = build_block(tmp_path / "blocco", **kw)
    rc, out = run_gate(block, env)
    assert outcomes(out) == expected, out
    assert rc == rc_expected, out
    assert ("OUTCOME: GO" in out) is (rc_expected == 0), out


def test_baseline_not_decoded(tmp_path):
    block = build_block(tmp_path / "blocco", no_baseline=True)
    rc, out = run_gate(block, {})
    assert rc == 1
    res = outcomes(out)
    assert res["1/3/6"] == "NO-GO" and res["8"] == "NO-GO"


def test_usage(tmp_path):
    r = subprocess.run([sys.executable, str(GATE)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 2 and r.stdout.startswith("usage:")


def test_family_rule_is_the_one_of_run_block():
    spec = importlib.util.spec_from_file_location("admission_gate", GATE)
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    assert g._family("/eulero_db_client_impl_1a2b3c4d") == "/eulero_db_client_impl"
    assert g._family("/transform_listener_impl_5") == "/transform_listener_impl"
    assert g._family("/move_group") == "/move_group"
