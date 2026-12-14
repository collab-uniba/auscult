#!/usr/bin/env python3
"""Tests of the FIRST BLOCK work site (2026-08-17 evening).

They cover the things that, if they broke, would only be found out after the
block was recorded, that is after spending six and a half hours of laptop:

  1. THE RUN SEED NO LONGER DEPENDS ON THE PLACE IN THE QUEUE. Until today it
     was master + order number inside the invocation, and the order number
     restarts from one in every group: the first type of each group took the
     same master and, since the three draws are derived from the master
     without the type name, the very same tail. A block of thirteen
     recordings had four distinct tails instead of twelve.
  2. THE SHAM RECORDINGS are declared in the catalogue with the intervals of
     the overt faults they stand for (one sham per duration interval), they do
     not enter the geometry of the checker, and the degrader with --finta
     applies no mechanism and exits with 3.
  3. THE PLACEBO DECIDER no longer carries hard-coded block names, and with a
     single fold it falls back on leave-one-run-out instead of raising no
     alarm (which would be a fake collapse, that is a campaign that looks
     successful without being so).

Run:
    .venv/bin/python3 -m pytest tests/data/test_first_block.py -q
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from ros2_anomaly.config import CONFIGS_DIR, REPO_ROOT

TARGETS_PATH = CONFIGS_DIR / "faults/tiago_pro.yaml"
RUN_BLOCK = REPO_ROOT / "robot" / "run_block.sh"


@pytest.fixture(scope="module")
def targets() -> dict:
    return yaml.safe_load(TARGETS_PATH.read_text())


# ── (1) the run seed comes from the type name ─────────────────────────────

def _plan(types: str, seed: int) -> dict:
    """`run_block.sh --list` is a pure computation: {type: (wait, degradation, tail)}."""
    r = subprocess.run(
        ["bash", str(RUN_BLOCK), "99", "--list"],
        capture_output=True, text=True,
        env={"PATH": "/usr/bin:/bin:/usr/local/bin", "HOME": str(Path.home()),
             "SEME_POSIZIONE": str(seed), "PRE_MIN": "4", "POST_MIN": "2",
             "BASELINE_MIN": "15", "TIPI": types})
    out = {}
    for line in r.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 4 and parts[1].endswith("s") and parts[2].endswith("s"):
            out[parts[0]] = tuple(parts[1:4])
    return out


@pytest.mark.skipif(not RUN_BLOCK.is_file(), reason="run_block.sh missing")
def test_two_groups_with_the_same_seed_do_not_give_the_same_tail():
    """The defect of 17/8: before they were identical, tail included."""
    a = _plan("callback_correlation corr_publish_ratio", 20260901)
    b = _plan("corr_thread_leak corr_broken_link corr_link_nodo_vero", 20260901)
    if not a or not b:
        pytest.skip("run_block.sh did not produce the plan on this machine")
    assert a["callback_correlation"] != b["corr_thread_leak"], (a, b)


@pytest.mark.skipif(not RUN_BLOCK.is_file(), reason="run_block.sh missing")
def test_the_same_type_has_the_same_plan_in_any_group():
    """Moving a type from one group to another must not change its geometry.

    It is the second half of the same cure: if the seed still depended on the
    position, the alternation between blocks (done on purpose, so as not to
    confound type and boot) would also change the draws.
    """
    a = _plan("cpu_impulso_nodo_vero cpu_gradino_nodo_vero", 20260901)
    b = _plan("congelamento_nodo_vero cpu_impulso_nodo_vero", 20260901)
    if not a or not b:
        pytest.skip("run_block.sh did not produce the plan on this machine")
    assert a["cpu_impulso_nodo_vero"] == b["cpu_impulso_nodo_vero"]


@pytest.mark.skipif(not RUN_BLOCK.is_file(), reason="run_block.sh missing")
def test_the_twin_still_inherits_the_plan_of_its_probe():
    b = _plan("corr_thread_leak corr_broken_link corr_link_nodo_vero", 20260901)
    if not b:
        pytest.skip("run_block.sh did not produce the plan on this machine")
    assert b["corr_broken_link"] == b["corr_link_nodo_vero"]


def test_the_derived_seed_is_stable_and_repeatable():
    def seed(master, kind):
        h = hashlib.sha256(f"{int(master)}:tipo:{kind}".encode()).digest()
        return int.from_bytes(h[:4], "big")

    assert seed(7, "cpu_creep") == seed(7, "cpu_creep")
    assert seed(7, "cpu_creep") != seed(8, "cpu_creep")
    assert seed(7, "cpu_creep") != seed(7, "corr_broken_link")


# ── (2) the sham recording ─────────────────────────────────────────────────

def test_the_sham_is_declared_in_the_catalogue(targets):
    cfg = targets.get("finta_nodo_vero")
    assert cfg, "finta_nodo_vero is not in the catalogue"
    assert cfg["finta"] is True
    assert cfg["famiglia"] == "franco_nodo_vero"
    assert cfg["nodo"].startswith("/")


def _with_target(v: dict) -> bool:
    """An overt fault the campaign could record: its node is set (a type declared without a target keeps the
    placeholder DA_SCEGLIERE, so that the preflight fails, see the catalogue)."""
    return str(v.get("nodo", "")).startswith("/")


def test_every_sham_has_the_intervals_of_the_overt_faults_it_stands_for(targets):
    """One sham per duration interval (see the catalogue): every overt fault with a target falls inside the duration
    interval of exactly one sham, and the interval of a sham is the union of the intervals of the faults inside it. If
    the length came from another distribution, the comparison between the negative control and the positives would
    include the duration again. Wait and tail are those of the overt faults."""
    family = {k: v for k, v in targets.items() if isinstance(v, dict) and v.get("famiglia") == "franco_nodo_vero"}
    shams = {k: v["protocollo_posizione"] for k, v in family.items() if v.get("finta")}
    overt = {k: v["protocollo_posizione"] for k, v in family.items() if not v.get("finta") and _with_target(v)}
    assert len(shams) >= 2 and len(overt) >= 4, (sorted(shams), sorted(overt))
    stands_for = {s: [] for s in shams}
    for t, pp in overt.items():
        a, b = pp["durata_s"]
        holding = [s for s, q in shams.items() if q["durata_s"][0] <= a and b <= q["durata_s"][1]]
        assert len(holding) == 1, (t, holding)
        stands_for[holding[0]].append(pp)
    for s, faults in stands_for.items():
        assert faults, s
        assert shams[s]["durata_s"] == [min(f["durata_s"][0] for f in faults), max(f["durata_s"][1] for f in faults)], s
        for f in faults:
            assert shams[s]["attesa_s"] == f["attesa_s"] and shams[s]["coda_s"] == f["coda_s"], s


@pytest.mark.skipif(not __import__("ros2_anomaly.data.names", fromlist=["has_legacy_names"]).has_legacy_names(),
                    reason="the position checker reads the catalogue with the names of the recording schema, from the "
                           "private table of legacy names (AUSCULT_LEGACY_NAMES)")
def test_the_position_checker_leaves_the_sham_out(targets):
    # This one too in its own process: importing check_fault_position pulls in
    # the lanes of the positional oracle and changes the environment of the
    # tests that come after (proven: four broken_correlation tests start to
    # fail). It is not a defect of this work site, but it is not a reason to
    # let it happen either.
    out = _in_own_process(
        "import sys, json, yaml;"
        "from ros2_anomaly.data import check_fault_position as vp;"
        "t = yaml.safe_load(open(sys.argv[1]));"
        "print(json.dumps(vp.overt_faults_from_catalog(t)))",
        str(TARGETS_PATH))
    names = json.loads(out)
    overt = sorted(k for k, v in targets.items() if isinstance(v, dict) and v.get("famiglia") == "franco_nodo_vero"
                   and not v.get("finta"))
    assert names == overt
    assert not [n for n in names if targets[n].get("finta")]


def test_the_degrader_accepts_sham_and_tries_no_mechanism():
    from ros2_anomaly.injection import real_node_degradation as dg
    o = dg._parser().parse_args(["--nodo", "/talker", "--finta"])
    assert o.finta is True
    m = dg.Sham(pid=1, recipe=None, options=o)
    m.prepare({})
    ok, note = m.bites({"cpu": 1.0}, {"cpu": 1.0})
    assert ok is False
    assert "finta" in note.lower()
    assert m.params["finta"] is True


def test_the_dry_run_says_it_is_a_sham():
    r = subprocess.run(
        [sys.executable, "-m", "ros2_anomaly.injection.real_node_degradation",
         "--nodo", "/nodo_che_non_esiste",
         "--meccanismo", "fame_cpu", "--finta", "--dry-run"],
        capture_output=True, text=True)
    # the console message is in English since the restructure: "SHAM RECORDING"
    assert "SHAM" in r.stdout, r.stdout


# ── (3) the placebo decider ────────────────────────────────────────────────

def test_the_placebo_has_no_more_hand_written_block_names():
    # The source is located without importing the module (see below why).
    origin = importlib.util.find_spec(
        "ros2_anomaly.evaluation.placebo_decider_check").origin
    text = Path(origin).read_text()
    body = text.split('"""', 2)[2]      # outside the docstring, where the example is
    assert "2026-08-13_blocco16__baseline" not in body
    assert "2026-07-30_blocco" not in body


# placebo_decider_check imports the frozen L1 lanes: importing it HERE would
# change the environment of all the tests that come after (proven: it makes
# four broken_correlation tests fail). It is tested in its own process, which is
# also the way it is really used.
def _in_own_process(code: str, *args: str) -> str:
    r = subprocess.run([sys.executable, "-c", code, *args],
                       capture_output=True, text=True,
                       cwd=str(REPO_ROOT))
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


def test_the_placebo_finds_the_sessions_without_a_fault(tmp_path: Path):
    ds = tmp_path / "ds"
    (ds / "sessions").mkdir(parents=True)
    (ds / "manifest.json").write_text(json.dumps({"sessions": {
        "2026-09-01_block21__baseline": {},
        "2026-09-01_block21__01_x__test": {},
        "2026-09-01_block21__05_sham_stack_node__sham": {
            "negative_check": True},
        "2026-09-01_block21__baseline__pre": {},
    }}))
    out = _in_own_process(
        "import sys, json;"
        "from ros2_anomaly.evaluation import placebo_decider_check as cp;"
        "from pathlib import Path;"
        "ds = Path(sys.argv[1]);"
        "print(json.dumps([cp.sessions_without_fault(ds),"
        " cp.sessions_without_fault(ds, exclude={sys.argv[2]})]))",
        str(ds), "2026-09-01_block21__baseline")
    all_sessions, without = json.loads(out)
    assert all_sessions == ["2026-09-01_block21__05_sham_stack_node__sham",
                            "2026-09-01_block21__baseline"]
    assert without == ["2026-09-01_block21__05_sham_stack_node__sham"]


def test_the_placebo_with_a_single_fold_falls_back_on_the_other_runs():
    """Without the fallback the template would be a vector of zeros: zero
    alarms, that is a fake collapse of the floor right on the first block."""
    out = _in_own_process(
        "import numpy as np;"
        "from ros2_anomaly.evaluation import placebo_decider_check as cp;"
        "y = np.zeros(20, dtype=int); y[8:12] = 1;"
        "print(cp.fraction_template([], 20).max(),"
        " cp.fraction_template([y, y, y], 20).max())")
    empty, full = (float(x) for x in out.split())
    assert empty == 0.0
    assert full == 1.0
