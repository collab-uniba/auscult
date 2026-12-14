"""Tests of the drawn target of the overt faults on a real node.

A catalogue entry with bersagli_ammessi changes one thing only in a block, who
gets sick, and this file puts under test the three properties that the
recordings rely on, because if one broke the runs would measure something else
without anybody noticing:

  1. the SAME seed gives the SAME target, and the seed is the declared one:
     sha256("{seed of the run}:bersaglio"), then the choice over the sorted
     list. It is what makes the choice of the block seeds repeatable.
  2. wait, duration and tail (and their seeds) stay IDENTICAL with the
     bersagli_ammessi key and without it, in all three modes: the draw changes
     the target and nothing else.
  3. without the key the plan has no new key: the other catalogues keep their
     meaning.

Plus an end-to-end check: --list of robot/run_block.sh prints, for every overt
fault, the same target that the injector writes into the plan.

The twin of the correlation, corr_link_nodo_vero, also draws its target among
its own bersagli_ammessi, with the seed of the pair: section 6 shows that the
pairing with the dummy node stays intact and that the plan of the dummy node does not
change.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from ros2_anomaly.config import CONFIGS_DIR, REPO_ROOT
from ros2_anomaly.injection import anomaly_injector as ai
from ros2_anomaly.injection import real_node_degradation as deg

TARGETS_TIAGO = CONFIGS_DIR / "faults" / "tiago.yaml"
RUN_BLOCK = REPO_ROOT / "robot" / "run_block.sh"
# The TIAGo of a local file of the machines written for the tests: the real name stays outside the
# repository (robot/machine.example.env).
FAKE_TIAGO = "tiago_lab"
INJECTOR = Path(ai.__file__).resolve()
DEGRADER = Path(deg.__file__).resolve()

OVERT = ("congelamento_nodo_vero", "cpu_impulso_nodo_vero",
         "cpu_gradino_nodo_vero", "finta_nodo_vero")
MODES = ("completo", "economico", "fisso")
SEEDS = (1, 2001, 424242, 3_000_000_019)


def fake_machine_env(where: Path) -> Path:
    p = where / "robot.env"
    p.write_text(f"ROBOT_TIAGO={FAKE_TIAGO}\nROBOT_TIAGO_SHORT=tiagolab\n", encoding="utf-8")
    return p


@pytest.fixture(scope="module")
def targets() -> dict:
    return yaml.safe_load(TARGETS_TIAGO.read_text())


def without_key(targets: dict) -> dict:
    t = copy.deepcopy(targets)
    for fault_type in OVERT:
        t[fault_type].pop("bersagli_ammessi", None)
    return t


def plan(targets: dict, fault_type: str, mode: str, seed: int,
         targets_of: str | None = None) -> dict:
    """The plan of a run, as robot/run_block.sh asks for it with --piano-json
    (and --bersagli-di for the twin)."""
    ai._JITTER.update({"seed": None, "u": None, "origine": "",
                       "esplicito": False})
    ai.init_position(mode, targets, fault_type, seme_master=seed,
                     target_type=targets_of)
    ai._LEAD["s"] = 240.0
    return ai._probe_plan(targets.get(fault_type, {}) or {})


# ── 1. Repeatability and declared seed ──────────────────────────────────────
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("fault_type", OVERT)
def test_same_seed_same_target(targets, fault_type, seed):
    a = plan(targets, fault_type, "completo", seed)
    b = plan(targets, fault_type, "completo", seed)
    assert a["bersaglio_nodo"] == b["bersaglio_nodo"]
    assert a["bersaglio_seme"] == b["bersaglio_seme"]
    names = sorted(targets[fault_type]["bersagli_ammessi"])
    h = hashlib.sha256(f"{seed}:bersaglio".encode("utf-8")).digest()
    s = int.from_bytes(h[:4], "big")
    assert a["bersaglio_seme"] == s
    assert a["bersaglio_nodo"] == random.Random(s).choice(names)
    assert a["bersaglio_candidati"] == names


@pytest.mark.parametrize("mode", MODES)
def test_the_target_does_not_depend_on_the_mode(targets, mode):
    """The target is not a position draw: in fisso and economico the same node
    as in completo is hit."""
    for seed in SEEDS:
        assert plan(targets, "congelamento_nodo_vero", mode, seed)["bersaglio_nodo"] \
            == plan(targets, "congelamento_nodo_vero", "completo", seed)["bersaglio_nodo"]


def test_the_order_in_the_yaml_does_not_count(targets):
    t = copy.deepcopy(targets)
    t["congelamento_nodo_vero"]["bersagli_ammessi"].reverse()
    for seed in SEEDS:
        assert plan(t, "congelamento_nodo_vero", "completo", seed)["bersaglio_nodo"] \
            == plan(targets, "congelamento_nodo_vero", "completo", seed)["bersaglio_nodo"]


def test_different_seeds_give_different_targets(targets):
    """A draw stuck on one node would pass the repeatability test."""
    seen = {plan(targets, "congelamento_nodo_vero", "completo", s)["bersaglio_nodo"]
            for s in range(2001, 2061)}
    assert len(seen) == len(targets["congelamento_nodo_vero"]["bersagli_ammessi"])


# ── 2. Wait, duration and tail do not move ──────────────────────────────────
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("fault_type", OVERT)
def test_wait_duration_tail_identical_with_and_without_key(targets, fault_type, mode):
    new_keys = ("bersaglio_nodo", "bersaglio_seme", "bersaglio_candidati")
    for seed in SEEDS:
        with_key = plan(targets, fault_type, mode, seed)
        no_key = plan(without_key(targets), fault_type, mode, seed)
        assert {k: v for k, v in with_key.items() if k not in new_keys} == no_key, \
            (fault_type, mode, seed)


# ── 3. Without the key, nothing new ─────────────────────────────────────────
@pytest.mark.parametrize("fault_type", OVERT)
def test_without_key_nothing_new_in_the_plan(targets, fault_type):
    p = plan(without_key(targets), fault_type, "completo", 2001)
    assert not [k for k in p if k.startswith("bersaglio")]


def test_the_catalogue_of_the_tiago_pro_draws_nothing():
    t = yaml.safe_load((CONFIGS_DIR / "faults" / "tiago_pro.yaml").read_text())
    for fault_type in OVERT:
        if fault_type in t:
            assert "bersagli_ammessi" not in t[fault_type], fault_type
            assert "bersaglio_nodo" not in plan(t, fault_type, "completo", 2001)


@pytest.mark.parametrize("names", [[], ["/a", "/a"], ["/a", ""], "/a"])
def test_a_malformed_list_stops_the_plan(targets, names):
    t = copy.deepcopy(targets)
    t["congelamento_nodo_vero"]["bersagli_ammessi"] = names
    with pytest.raises(ValueError):
        plan(t, "congelamento_nodo_vero", "completo", 2001)


def test_the_lists_of_the_catalogue(targets):
    """6 nodes for freeze and sham, 3 for the CPU starvation, /move_group out
    of all of them."""
    six = {"/hri_face_body_matcher", "/hri_face_identification",
           "/led_manager_node", "/hri_engagement", "/hri_face_detect",
           "/hri_person_manager"}
    three = {"/led_manager_node", "/hri_engagement", "/hri_face_detect"}
    assert set(targets["congelamento_nodo_vero"]["bersagli_ammessi"]) == six
    assert set(targets["finta_nodo_vero"]["bersagli_ammessi"]) == six
    assert set(targets["cpu_impulso_nodo_vero"]["bersagli_ammessi"]) == three
    assert set(targets["cpu_gradino_nodo_vero"]["bersagli_ammessi"]) == three
    for fault_type in OVERT:
        assert targets[fault_type]["nodo"] == "/move_group", "nodo stays the fallback"


# ── 4. End to end: --list prints the target of the plan ─────────────────────
def test_run_block_prints_the_drawn_target(tmp_path: Path, targets):
    out = subprocess.run(
        ["bash", str(RUN_BLOCK), "901", "--list"],
        capture_output=True, text=True, timeout=300,
        env={**os.environ, "ROBOT": FAKE_TIAGO, "AUSCULT_ROBOT_ENV": str(fake_machine_env(tmp_path)), "SEME_POSIZIONE": "2001",
             "OUT_BASE": str(tmp_path), "TIPI": " ".join(OVERT)})
    assert out.returncode == 0, out.stdout + out.stderr
    printed = {}
    for line in out.stdout.splitlines():
        fields = line.split()
        if len(fields) > 2 and fields[1] in OVERT and "[real node" in line:
            printed[fields[1]] = line.split("[real node ", 1)[1].split()[0]
    assert set(printed) == set(OVERT), out.stdout
    for fault_type in OVERT:
        # the seed of the run is the one of seed_of_type in run_block.sh
        h = hashlib.sha256(f"2001:tipo:{fault_type}".encode()).digest()
        run_seed = int.from_bytes(h[:4], "big")
        assert printed[fault_type] == plan(targets, fault_type, "completo", run_seed)["bersaglio_nodo"]


# ── 5. verify_run.py: the culprit by pid, and the KO on the target ──────────
# verify_run.py is a robot-side script, not a module of the package: it is
# loaded from its file.
_SPEC = importlib.util.spec_from_file_location("verify_run", REPO_ROOT / "robot" / "verify_run.py")
vr = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(vr)


def _rows(nodes_pid: dict, windows: int = 40) -> list[dict]:
    return [{"window_id": str(w), "node_name": n, "pid": p, "cb_count": "10"}
            for w in range(windows) for n, p in nodes_pid.items()]


def test_the_culprit_is_the_process_not_the_substring():
    rows = _rows({"/hri_face_detect": "100", "/transform_listener_impl_ab": "100",
                  "/hri_face_detect_ombra": "200", "/hri_face_identification": "300"})
    rec = {"target": {"node_name": "/hri_face_detect", "process_name": "hri_face_detect",
                      "pid": 100}}
    pids, nodes, how = vr.culprit(rec, rows)
    assert (pids, how) == ({"100"}, "pid")
    assert nodes == {"/hri_face_detect", "/transform_listener_impl_ab"}
    # without pid: exact name or name followed by "_", then all the nodes of those pids
    rec["target"]["pid"] = None
    pids, nodes, how = vr.culprit(rec, rows)
    assert how == "name" and pids == {"100", "200"}
    assert "/hri_face_identification" not in nodes
    assert "/transform_listener_impl_ab" in nodes


def _fake_run(where: Path, hit: str, drawn: str | None) -> Path:
    sess = where / "traces" / "session_1"
    sess.mkdir(parents=True)
    (sess / "session_info.json").write_text(json.dumps(
        {"t0_ns": 10**12, "config": {"window_seconds": 10.0}}))
    rows = _rows({hit: "100", "/altro": "200"}, windows=60)
    with (sess / "aggregated_000.csv").open("w") as fh:
        fh.write("window_id,node_name,pid,cb_count\n")
        for r in rows:
            fh.write(f"{r['window_id']},{r['node_name']},{r['pid']},{r['cb_count']}\n")
    proto = {"braccio": "nodo_vero"}
    if drawn:
        proto["bersaglio_nodo"] = drawn
    (where / "anomaly_log.json").write_text(json.dumps({"anomalies": [{
        "anomaly_type": "congelamento_nodo_vero", "protocollo": proto,
        "start_ns": 10**12 + int(200e9), "end_ns": 10**12 + int(300e9), "duration_seconds": 100.0,
        "target": {"node_name": hit, "process_name": hit.lstrip("/"),
                   "pid": 100}}]}))
    return where


@pytest.mark.parametrize("drawn,ko", [("/hri_engagement", False),
                                      ("/analyzers", True), (None, False)])
def test_verify_run_rejects_a_target_other_than_the_draw(tmp_path, capsys, drawn, ko):
    vr.check_run(_fake_run(tmp_path, "/hri_engagement", drawn))
    out = capsys.readouterr().out
    assert ("the drawn target is" in out) is ko
    assert ("hit the drawn target" in out) is (drawn is not None and not ko)


# ── 6. The twin of the correlation with a drawn target ──────────────────────
# The twin inherits the seed of the dummy node, so wait, duration and tail are
# identical, and only the node changes, drawn among the 6 of its entry. The
# dummy node has no such key and its plan does not change, key by key.
TWIN, DUMMY_NODE = "corr_link_nodo_vero", "corr_broken_link"
SIX = ["/hri_face_body_matcher", "/hri_face_identification", "/led_manager_node",
       "/hri_engagement", "/hri_face_detect", "/hri_person_manager"]
NEW_KEYS = ("bersaglio_nodo", "bersaglio_seme", "bersaglio_candidati")


def twin_plan(targets: dict, mode: str, seed: int) -> dict:
    """The plan of the twin as run_block.sh asks for it: the dummy node's, with the
    seed of the pair, and the target from the entry of the twin."""
    return plan(targets, DUMMY_NODE, mode, seed, targets_of=TWIN)


def test_the_list_of_the_twin(targets):
    assert targets[TWIN]["gemella_di"] == DUMMY_NODE
    assert sorted(targets[TWIN]["bersagli_ammessi"]) == sorted(SIX)
    assert targets[TWIN]["nodo"] == "/move_group", "nodo stays the fallback"
    assert "bersagli_ammessi" not in targets[DUMMY_NODE]


@pytest.mark.parametrize("seed", SEEDS + (3001, 3002))
def test_the_twin_draws_from_its_own_list(targets, seed):
    a = twin_plan(targets, "completo", seed)
    b = twin_plan(targets, "completo", seed)
    assert a["bersaglio_nodo"] == b["bersaglio_nodo"] and a == b
    h = hashlib.sha256(f"{seed}:bersaglio".encode("utf-8")).digest()
    s = int.from_bytes(h[:4], "big")
    assert a["bersaglio_seme"] == s
    assert a["bersaglio_candidati"] == sorted(SIX)
    assert a["bersaglio_nodo"] == random.Random(s).choice(sorted(SIX))


def test_the_twin_covers_the_six_nodes(targets):
    """A draw stuck on one node would pass the repeatability test."""
    seen = {twin_plan(targets, "completo", s)["bersaglio_nodo"]
            for s in range(3001, 3061)}
    assert seen == set(SIX)


@pytest.mark.parametrize("mode", MODES)
def test_twin_and_dummy_node_have_the_same_position(targets, mode):
    for seed in SEEDS + (3001,):
        dummy_node = plan(targets, DUMMY_NODE, mode, seed)
        twin = twin_plan(targets, mode, seed)
        for k in ("attesa_s", "durata_degrado_s", "coda_s", "attesa_seme",
                  "durata_seme", "coda_seme", "seme_posizione_master"):
            assert twin.get(k) == dummy_node.get(k), (k, mode, seed)
        # and all the rest of the plan, without the three keys of the target
        assert {k: v for k, v in twin.items() if k not in NEW_KEYS} == dummy_node


@pytest.mark.parametrize("mode", MODES)
def test_the_plan_of_the_dummy_node_has_no_target(targets, mode):
    for seed in SEEDS + (3001,):
        p = plan(targets, DUMMY_NODE, mode, seed)
        assert not [k for k in p if k.startswith("bersaglio")], (mode, seed)


def test_twin_without_key_nothing_new(targets):
    t = copy.deepcopy(targets)
    t[TWIN].pop("bersagli_ammessi")
    for seed in SEEDS:
        assert twin_plan(t, "completo", seed) == plan(t, DUMMY_NODE, "completo", seed)


def test_the_twins_of_the_other_catalogues_draw_nothing():
    for name in ("tiago_pro.yaml", "simulation.yaml"):
        t = yaml.safe_load((CONFIGS_DIR / "faults" / name).read_text())
        for twin in ("corr_link_nodo_vero", "creep_nodo_vero"):
            assert "bersagli_ammessi" not in (t.get(twin) or {}), (name, twin)
            dummy_node = t[twin]["gemella_di"]
            assert plan(t, dummy_node, "completo", 2001, targets_of=twin) \
                == plan(t, dummy_node, "completo", 2001), (name, twin)


def _injector_cli(seed: int, *extra: str) -> dict:
    out = subprocess.run(
        [sys.executable, str(INJECTOR), "--type", DUMMY_NODE,
         "--targets-yaml", str(TARGETS_TIAGO), "--modo-posizione", "completo",
         "--seme-posizione", str(seed), "--anticipo-s", "240", *extra,
         "--piano-json"], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def test_the_command_line_of_the_injector(targets):
    """--bersagli-di from the command line, as run_block.sh passes it: the same
    plan as the function, and without the option the plan of the dummy node."""
    with_option = _injector_cli(3001, "--bersagli-di", TWIN)
    without_option = _injector_cli(3001)
    assert with_option["bersaglio_nodo"] == twin_plan(targets, "completo", 3001)["bersaglio_nodo"]
    assert not [k for k in without_option if k.startswith("bersaglio")]
    assert {k: v for k, v in with_option.items() if k not in NEW_KEYS} == without_option


def test_the_degrader_refuses_the_twin_on_another_node(tmp_path: Path):
    """The rc 2 check of the degrader holds for the twin too: with the plan of
    the pair in hand, --nodo /move_group is refused BEFORE looking for any
    process."""
    p = _injector_cli(3001, "--bersagli-di", TWIN)
    assert p["bersaglio_nodo"] != "/move_group"
    plan_file = tmp_path / "piano_gemella.json"
    plan_file.write_text(json.dumps(p))
    log = tmp_path / "anomaly_log.json"
    out = subprocess.run(
        [sys.executable, str(DEGRADER),
         "--nodo", "/move_group", "--meccanismo", "ritardo_messaggi", "--durata-s", "60",
         "--tipo-anomalia", DUMMY_NODE, "--braccio", "nodo_vero", "--coppia", "b950_corr_broken_link",
         "--protocollo-file", str(plan_file), "--log-file", str(log)],
        capture_output=True, text=True, timeout=120)
    assert out.returncode == 2, out.stdout + out.stderr
    assert "diverge dal bersaglio sorteggiato" in out.stderr
    rec = json.loads(log.read_text())["anomalies"][0]
    assert rec["return_code"] == 2 and rec["target"] is None
    assert rec["protocollo"]["bersaglio_nodo"] == p["bersaglio_nodo"]


def test_run_block_prints_the_target_of_the_twin(tmp_path: Path, targets):
    out = subprocess.run(
        ["bash", str(RUN_BLOCK), "950", "--list"],
        capture_output=True, text=True, timeout=300,
        env={**os.environ, "ROBOT": FAKE_TIAGO, "AUSCULT_ROBOT_ENV": str(fake_machine_env(tmp_path)), "SEME_POSIZIONE": "3001",
             "OUT_BASE": str(tmp_path), "TIPI": f"{DUMMY_NODE} {TWIN}",
             "ASSESTAMENTO_MIN": "22", "PILA_NELLA_TRACCIA": "1"})
    assert out.returncode == 0, out.stdout + out.stderr
    lines = {r.split()[1]: r for r in out.stdout.splitlines()
             if len(r.split()) > 2 and r.split()[0].rstrip(".").isdigit()}
    assert set(lines) == {DUMMY_NODE, TWIN}, out.stdout
    # same wait, degradation and tail to the tenth
    assert lines[DUMMY_NODE].split()[2:8] == lines[TWIN].split()[2:8]
    printed = lines[TWIN].split("[real node ", 1)[1].split()[0]
    # the seed of the twin is the dummy node's (seed_of_type in run_block.sh)
    h = hashlib.sha256(f"3001:tipo:{DUMMY_NODE}".encode()).digest()
    pair_seed = int.from_bytes(h[:4], "big")
    assert printed == twin_plan(targets, "completo", pair_seed)["bersaglio_nodo"]
    assert " drawn, twin of corr_broken_link]" in lines[TWIN]
    assert "[real node" not in lines[DUMMY_NODE]


# The functions of run_block.sh that inject_twin and the plan file need,
# extracted from the source: the real code is tested, not a copy.
FUNCTIONS = ("ok", "warn", "die", "is_twin", "list_overt_faults", "is_overt_real_node",
             "is_fake", "is_real_node", "twin_of", "twin_key",
             "twin_target", "override_beats_draw", "draw_label",
             "twin_args", "position_plan", "inject_twin")


def _extract(source: str) -> tuple[str, str]:
    """The functions, and apart the piece that writes piano_posizione.tsv, which
    is not a function and must run after the plan."""
    lines, out, inside = source.splitlines(), [], None
    for r in lines:
        if inside is None:
            for f in FUNCTIONS:
                if r.startswith(f + "()"):
                    if r.rstrip().endswith("}") and "{" in r:
                        out.append(r)
                    else:
                        inside = f
                        out.append(r)
                    break
        else:
            out.append(r)
            if r == "}":
                inside = None
    i = source.index('POSITION_PLAN_TSV="$BLOCK_DIR/piano_posizione.tsv"')
    j = source.index('} > "$POSITION_PLAN_TSV"', i) + len('} > "$POSITION_PLAN_TSV"')
    return "\n".join(out) + "\n", source[i:j] + "\n"


@pytest.mark.parametrize("override", ["", "/move_group"])
def test_inject_twin_writes_the_target_into_the_plan(tmp_path: Path, targets, override):
    """piano_gemella.json carries the drawn target (or the written override),
    the degrader receives the same --nodo, and piano_posizione.tsv writes it for
    the twin and not for the dummy node."""
    fake_dir = tmp_path / "fake"
    fake_dir.mkdir()
    fake = fake_dir / "fake_degrader.py"
    fake.write_text("import json, sys\nopen(sys.argv[0] + '.argv', 'w')"
                    ".write(json.dumps(sys.argv[1:]))\n")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    h = hashlib.sha256(f"3001:tipo:{DUMMY_NODE}".encode()).digest()
    seed = int.from_bytes(h[:4], "big")
    functions, write_tsv = _extract(RUN_BLOCK.read_text())
    script = f"""
set -u
REPO_DIR={REPO_ROOT}
INJECTOR={INJECTOR}
INJECTOR_MOD=ros2_anomaly.injection.anomaly_injector
TARGETS={TARGETS_TIAGO}
DEGRADER={fake}
DEGRADER_MOD=fake_degrader
export PYTHONPATH={fake_dir}
MODO_POSIZIONE=completo PRE_MIN=4 MARGINS_CACHE="" BLD="" NC="" GRN="" YEL="" RED=""
BERSAGLIO_GEMELLE="{override}"
BLOCK_DIR={tmp_path} TIPI="{DUMMY_NODE} {TWIN}" SEME_POSIZIONE=3001 ROBOT_ORIGIN=ambiente
ROBOT={FAKE_TIAGO} PILA_NELLA_TRACCIA=1
declare -A PLAN_WAIT PLAN_DURATION PLAN_TAIL PLAN_MODE PLAN_SEED
declare -A PLAN_PAIR PLAN_ARM PLAN_SEC PLAN_TARGET
{functions}
for t in $TIPI; do
  PLAN_SEED[$t]={seed}; PLAN_PAIR[$t]=b950_{DUMMY_NODE}
  bd=""; is_twin "$t" && bd="$t"
  row="$(position_plan {DUMMY_NODE} {seed} 240 "$bd")"
  PLAN_WAIT[$t]="$(printf '%s' "$row" | cut -f1)"
  PLAN_DURATION[$t]="$(printf '%s' "$row" | cut -f2)"
  PLAN_TAIL[$t]="$(printf '%s' "$row" | cut -f3)"
  PLAN_MODE[$t]="$(printf '%s' "$row" | cut -f4)"
  PLAN_TARGET[$t]="-"
  is_real_node "$t" && PLAN_TARGET[$t]="$(printf '%s' "$row" | cut -f5)"
  if is_real_node "$t"; then PLAN_ARM[$t]=nodo_vero; else PLAN_ARM[$t]=sonda; fi
done
inject_twin {TWIN} {run_dir}
{write_tsv}
"""
    out = subprocess.run(["bash", "-c", script], capture_output=True, text=True,
                         timeout=300)
    assert out.returncode == 0, out.stdout + out.stderr
    drawn = twin_plan(targets, "completo", seed)["bersaglio_nodo"]
    pg = json.loads((run_dir / "piano_gemella.json").read_text())
    argv = json.loads(Path(str(fake) + ".argv").read_text())
    node_passed = argv[argv.index("--nodo") + 1]
    if override:
        assert pg["bersaglio_nodo"] == override == node_passed
        assert pg["bersaglio_sorteggiato"] == drawn
        assert pg["bersaglio_deroga"] == f"BERSAGLIO_GEMELLE={override}"
        assert "overrides the drawn target" in out.stdout
    else:
        assert pg["bersaglio_nodo"] == drawn == node_passed
        assert pg["bersaglio_candidati"] == sorted(SIX)
        assert "bersaglio_deroga" not in pg
    assert argv[argv.index("--tipo-anomalia") + 1] == DUMMY_NODE
    # the plan of the twin is the dummy node's, plus the target
    dummy_node = plan(targets, DUMMY_NODE, "completo", seed)
    assert {k: v for k, v in pg.items()
            if k not in NEW_KEYS + ("bersaglio_sorteggiato", "bersaglio_deroga", "coppia",
                                    "attesa_fonte")} \
        == {**{k: v for k, v in dummy_node.items() if k != "coppia"}, "tipo": DUMMY_NODE}
    tsv = [r.split("\t") for r in (tmp_path / "piano_posizione.tsv").read_text().splitlines()
           if not r.startswith("#")]
    col = {r[0]: dict(zip(tsv[0], r)) for r in tsv[1:]}
    assert col[TWIN]["bersaglio"] == (override or drawn)
    assert col[DUMMY_NODE]["bersaglio"] == "-"
    for k in ("attesa_s", "durata_degrado_s", "coda_s", "seme_run"):
        assert col[TWIN][k] == col[DUMMY_NODE][k], k


# ── 7. verify_run.py on the run of the twin ──────────────────────────────────
def _twin_run(where: Path, hit: str, drawn: str | None) -> Path:
    """A run of the twin as the degrader writes it: anomaly_type of the dummy node,
    arm nodo_vero, and the delay on the take of the target alone."""
    sess = where / "traces" / "session_1"
    sess.mkdir(parents=True)
    (sess / "session_info.json").write_text(json.dumps(
        {"t0_ns": 10**12, "config": {"window_seconds": 10.0}}))
    nodes = {hit: "100", "/transform_listener_impl_cd": "100",
             "/move_group": "300", "/altro": "200"}
    with (sess / "aggregated_000.csv").open("w") as fh:
        fh.write("window_id,node_name,pid,cb_count,take_lat_p95_us\n")
        for w in range(60):
            for n, p in nodes.items():
                lat = 5000 if (p == "100" and 20 <= w <= 30) else 100
                fh.write(f"{w},{n},{p},10,{lat}\n")
    proto = {"braccio": "nodo_vero", "coppia": "b950_corr_broken_link"}
    if drawn:
        proto["bersaglio_nodo"] = drawn
    (where / "anomaly_log.json").write_text(json.dumps({"anomalies": [{
        "anomaly_type": DUMMY_NODE, "protocollo": proto,
        "start_ns": 10**12 + int(200e9), "end_ns": 10**12 + int(300e9),
        "duration_seconds": 100.0,
        "target": {"node_name": hit, "process_name": hit.lstrip("/"),
                   "pid": 100}}]}))
    return where


@pytest.mark.parametrize("hit,ko", [("/hri_engagement", False),
                                    ("/move_group", True)])
def test_verify_run_on_the_drawn_twin(tmp_path, capsys, hit, ko):
    """The run is recognised as a twin by its arm, the expected target is the
    one of the plan of the twin, and the ratio of the broken arc is measured on
    the process of the node hit, not on the pair of the dummy node."""
    outcome = vr.check_run(_twin_run(tmp_path, hit, "/hri_engagement"))
    out = capsys.readouterr().out
    assert "corr_broken_link on the real node -> corr_link_nodo_vero" in out
    assert ("the drawn target is '/hri_engagement'" in out) is ko
    assert ("hit the drawn target /hri_engagement" in out) is (not ko)
    assert f"target x50.0 on {hit}" in out or \
        "target x50.0 on /transform_listener_impl_cd" in out
    assert outcome is (not ko)
