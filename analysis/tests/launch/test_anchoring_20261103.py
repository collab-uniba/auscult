"""Tests of the fixes of 3 Nov after the dress rehearsal: the launch root in the registry, the anchored fold assignment
(perimeter_sha256 and assignment_sha256), the development block declared before being recorded (230 of the 238), the
code fingerprint for MLflow. Only SYNTHETIC worlds (blocks 900+) in temporary folders with PERIMETER_TEST_MODE=1: no CSV,
no real sealed boot. The attribution module is imported first and reads the configured launch perimeter
(config.BOOT_PERIMETER_FILE, config.LAUNCH_REGISTRY_FILE; frozen copies in configs/launch/).
"""
import json
from pathlib import Path

import pytest

from ros2_anomaly.evaluation import attribution  # noqa: F401  (reads the REAL perimeter at import: before any test environment)
from ros2_anomaly.orchestration.launch import fold_assignment as FA
from ros2_anomaly.orchestration.launch import perimeter as P

SIM, R238 = "simulation", "tiago"


def _perimeter(declared=True) -> dict:
    dev = [{"block": b, "boot": f"boot_{b}", "stratum": s}
           for b, s in ((901, "step"), (902, "broken_correlation"), (903, "slow_drift"), (904, "step"), (905, "long_clean"),
                        (906, "broken_correlation"))]
    if declared:
        dev.append({"block": 930, "boot": None, "stratum": "long_clean", "state": P.DECLARED})
    empty = {"sealed": [{"group": "test_mode", "state": "fixed", "blocks": [{"block": 990, "boot": "boot_990"}]}],
             "division_test": [], "reserved": [], "pilot": [], "outside_launch": [], "never_in_paper": []}
    return {"schema": P.SCHEMA, "machines": {SIM: dict(empty, development=dev)}, "removed_runs": {}}


def _dataset(folder: Path, blocks, boot=None) -> Path:
    folder.mkdir(parents=True)
    run, sess, folds = {}, {}, {}
    for b in blocks:
        k = f"2026-01-01_block{b}__01_callback_slowdown"
        run[k] = {"anomaly_type": "callback_slowdown", "test_session": k + "__test", "machine": SIM}
        sess[k + "__test"] = {"windows": 10, "machine": SIM}
        folds.setdefault((boot or {}).get(b, f"boot_{b}"), []).append(k)
    (folder / "manifest.json").write_text(json.dumps({"runs": run, "sessions": sess}))
    (folder / "folds.json").write_text(json.dumps(folds))
    return folder


ALL_BLOCKS = (901, 902, 903, 904, 905, 906)                        # the development blocks of the perimeter


def _root(base: Path, name: str, blocks=ALL_BLOCKS, boot=None) -> Path:
    r = base / name
    for n in P.LAUNCH_DATASETS:
        _dataset(r / n, blocks, boot)
    return r


@pytest.fixture
def world(tmp_path, monkeypatch):
    per = tmp_path / "perimeter.json"
    per.write_text(json.dumps(_perimeter()))
    reg = tmp_path / "registry.json"
    monkeypatch.setenv(P.ENV_TEST_MODE, "1")
    monkeypatch.setenv(P.ENV_PERIMETER, str(per))
    monkeypatch.setenv(P.ENV_REGISTRY, str(reg))
    P._CACHE.clear()
    P._PROCESS_FINGERPRINT.clear()
    a = _root(tmp_path, "root_a")
    P.create_registry(root=a)
    yield {"tmp": tmp_path, "per": per, "reg": reg, "a": a}
    P._CACHE.clear()
    P._PROCESS_FINGERPRINT.clear()


# ---------------------------------------------------------------- 1. the launch root
def test_active_root_and_superseded_entries(world):
    t, a = world["tmp"], world["a"]
    reg = P.read_registry()
    assert reg["launch_root"]["active"] == str(a) and P.launch_root() == a
    assert P.registry_dataset(a / "simulation")[0] is True
    b = _root(t, "root_b")
    P.redo_registry(".before_b", root=b)
    reg = P.read_registry()
    assert P.launch_root() == b and reg["launch_root"]["superseded"] == [str(a)]
    assert all(reg["dataset"][n]["folder"] == str(b / n) for n in P.LAUNCH_DATASETS)
    assert {reg["dataset"][f"root_a/{n}"]["state"] for n in P.LAUNCH_DATASETS} == {"superseded"}
    ok, reason = P.registry_dataset(a / "tiago")
    assert ok is False and "superseded" in reason
    assert P.registry_dataset(b / "tiago")[0] is True
    _dataset(a / "L_other", (901,))
    ok, reason = P.registry_dataset(a / "L_other")
    assert ok is False and "launch root" in reason
    assert {a, b, P.LAUNCH_ROOT_20261102} <= set(P.launch_roots())
    assert Path(str(world["reg"]) + ".before_b").is_file()


def test_incomplete_root_refused(world):
    c = world["tmp"] / "root_c"
    _dataset(c / "simulation", (901,))
    with pytest.raises(SystemExit, match="five launch datasets"):
        P.redo_registry(".before_c", root=c)


# ---------------------------------------------------------------- 3. the declared block
def test_declared_development_but_out_of_the_folds(world):
    assert P.role(SIM, 930) == "development"
    conv = P.for_fold_assignment()
    assert 930 not in {v["block"] for v in conv["machines"][SIM]["development"]}
    assert conv["pending"] == [{"machine": SIM, "block": 930, "stratum": "long_clean"}]
    assert P.read_registry()["perimeter"]["declared_not_recorded"] == conv["pending"]


def test_validation_of_the_declared_ones():
    d = _perimeter()
    P._validate(d)
    d["machines"][SIM]["development"][-1]["boot"] = "boot_930"
    with pytest.raises(SystemExit, match="declared_not_recorded"):
        P._validate(d)
    d = _perimeter(declared=False)
    d["machines"][SIM]["development"][0]["boot"] = None
    with pytest.raises(SystemExit, match="without a boot"):
        P._validate(d)


def test_dataset_with_the_declared_block_stops_the_registry(world):
    c = _root(world["tmp"], "root_c", blocks=ALL_BLOCKS + (930,))
    with pytest.raises(SystemExit, match="declared in the perimeter but without a boot"):
        P.redo_registry(".before_c", root=c)


def test_perimeter_of_another_root_stops_the_registry(world):
    d = json.loads(world["per"].read_text())
    d["machines"][SIM]["dataset_of_origin"] = str(world["tmp"] / "old_root" / "simulation")
    world["per"].write_text(json.dumps(d))
    P._CACHE.clear()
    with pytest.raises(SystemExit, match="another root"):
        P.redo_registry(".before_o")
    d["machines"][SIM]["dataset_of_origin"] = str(world["a"] / "simulation")
    world["per"].write_text(json.dumps(d))
    P.redo_registry(".before_o")


def test_discordant_boot_stops_the_registry(world):
    c = _root(world["tmp"], "root_c", boot={902: "boot_902_moved"})
    assert P.discordant_boots(c / "simulation") == [("2026-01-01_block902__01_callback_slowdown",
                                               "boot_902_moved", "boot_902")]
    with pytest.raises(SystemExit, match="boot different from"):
        P.redo_registry(".before_c", root=c)


# ---------------------------------------------------------------- 2. the anchored assignment
def test_assignment_carries_the_sha256_of_the_perimeter_and_is_fixed_once(world):
    out = world["tmp"] / "launch_fold_registry.json"
    doc = P.write_assignment(out)
    assert doc["perimeter_sha256"] == P.sha256() == P.sha256_file(world["per"])
    assert json.loads(out.read_text())["perimeter_sha256"] == P.sha256()
    assert Path(str(out) + ".input.json").is_file()
    with pytest.raises(SystemExit, match="without assignment_sha256"):
        P.check_assignment(doc)
    assert P.fix_assignment(out) == doc["content_sha256"]
    assert P.check_assignment(json.loads(out.read_text()))["assignment_sha256"] == doc["content_sha256"]
    with pytest.raises(SystemExit, match="already fixed"):
        P.fix_assignment(out)
    reg = json.loads(world["reg"].read_text())
    reg["assignment_sha256"] = "0" * 64
    world["reg"].write_text(json.dumps(reg))
    with pytest.raises(SystemExit, match="different from the one of the launch registry"):
        P.check_assignment(doc)


def test_assignment_of_another_perimeter_refused(world):
    out = world["tmp"] / "fold.json"
    doc = P.write_assignment(out)
    P.fix_assignment(out)
    P.redo_registry(".before_x")                                     # same perimeter: the assignment stays
    assert P.read_registry()["assignment_sha256"] == doc["content_sha256"]
    d = json.loads(world["per"].read_text())
    d["note"] = ["changed"]
    world["per"].write_text(json.dumps(d))
    P._CACHE.clear()
    with pytest.raises(SystemExit, match="in use"):
        P.check_assignment(doc)
    P.redo_registry(".before_y")                                     # new perimeter: the assignment is reset
    reg = P.read_registry()
    assert reg["assignment_sha256"] is None and reg["zeroed_assignment"]["assignment_sha256"]
    with pytest.raises(SystemExit, match="on the perimeter"):
        P.fix_assignment(out)
    fake = dict(doc, perimeter_sha256=P.sha256())                   # anchor rewritten by hand: the fingerprint does not match
    with pytest.raises(SystemExit, match="content_sha256"):
        P.check_assignment(fake)


def test_fix_refuses_an_assignment_that_does_not_come_from_the_rule(world):
    out = world["tmp"] / "fold.json"
    doc = P.write_assignment(out)
    other = json.loads(json.dumps(doc))
    m = other["machines"][SIM]["fold"]
    a, b = sorted(m)[:2]
    m[a], m[b] = m[b], m[a]
    other["content_sha256"] = FA.fingerprint(other)
    f = world["tmp"] / "other_fold.json"
    f.write_text(json.dumps(other))
    with pytest.raises(SystemExit, match="machines"):
        P.fix_assignment(f)


def test_fold_assignment_from_the_command_line_wants_the_anchor(world):
    t = world["tmp"]
    without = t / "without.json"
    without.write_text(json.dumps(P.for_fold_assignment()))
    with pytest.raises(SystemExit, match="without perimeter_sha256"):
        FA.main(["--perimeter", str(without), "--out", str(t / "o1.json")])
    wrong = t / "wrong.json"
    wrong.write_text(json.dumps(dict(P.assignment_input(), perimeter_sha256="f" * 64)))
    with pytest.raises(SystemExit, match="perimeter"):
        FA.main(["--perimeter", str(wrong), "--out", str(t / "o2.json")])
    changed = P.assignment_input()
    changed["machines"][SIM]["development"].pop()
    f = t / "changed.json"
    f.write_text(json.dumps(changed))
    with pytest.raises(SystemExit, match="conversion"):
        FA.main(["--perimeter", str(f), "--out", str(t / "o3.json")])
    correct = t / "correct.json"
    correct.write_text(json.dumps(P.assignment_input()))
    assert FA.main(["--perimeter", str(correct), "--out", str(t / "o4.json")]) == 0
    assert json.loads((t / "o4.json").read_text())["perimeter_sha256"] == P.sha256()


def test_cli_fold_and_fix(world, capsys):
    out = world["tmp"] / "fold_cli.json"
    assert P.main(["fold", "--out", str(out)]) == 0
    assert "fix-assignment" in capsys.readouterr().out
    assert P.main(["registry", "--fix-assignment", str(out)]) == 0
    assert P.read_registry()["assignment_sha256"] == json.loads(out.read_text())["content_sha256"]
    with pytest.raises(SystemExit):
        P.main(["registry", "--root", str(world["a"])])          # --root only with --create or --redo


def test_bench_stops_an_assignment_not_anchored(world, monkeypatch):
    from ros2_anomaly.bench import measurement_bench as B
    out = world["tmp"] / "bench_fold.json"
    P.write_assignment(out)
    monkeypatch.setenv("BENCH_ASSIGNMENT", str(out))
    B._ASSIGNMENT.clear()
    with pytest.raises(SystemExit, match="not anchored"):
        B.assignment()
    P.fix_assignment(out)
    B._ASSIGNMENT.clear()
    f, doc, idx, k = B.assignment()
    assert k == 5 and doc["perimeter_sha256"] == P.sha256()
    d = json.loads(world["per"].read_text())
    d["note"] = ["changed"]
    world["per"].write_text(json.dumps(d))
    P._CACHE.clear()
    with pytest.raises(SystemExit, match="not anchored"):
        B.assignment()
    B._ASSIGNMENT.clear()


# ---------------------------------------------------------------- 4. the code fingerprint
def test_single_descent_equal_to_rglob(tmp_path):
    outer = tmp_path / "orc"
    inner = outer / "waves" / "bench"
    for d in (outer / "a", inner / "b", outer / "__pycache__", inner / "__pycache__", outer / "x.before_1"):
        d.mkdir(parents=True)
    for f in ("a/x.py", "a/y.py.before_2", "waves/bench/b/z.py", "waves/bench/w.py", "__pycache__/c.py",
              "waves/bench/__pycache__/d.py", "x.before_1/e.py", "a-b.py", "a/n.txt"):
        (outer / f).write_text(f)
    other = tmp_path / "name_free"
    other.mkdir()
    (other / "q.py").write_text("q")
    got = P._recursive_py([outer, inner, other])
    for r in (outer, inner, other):
        expected = [f for f in sorted(r.rglob("*.py")) if "__pycache__" not in f.relative_to(r).parts]
        assert got[r] == expected, r


def test_fingerprint_for_mlflow(tmp_path, monkeypatch):
    (tmp_path / "o" / "b").mkdir(parents=True)
    (tmp_path / "o" / "x.py").write_text("1")
    (tmp_path / "o" / "b" / "y.py").write_text("2")
    (tmp_path / "o" / "b" / "y.py.before_20261103").write_text("3")
    (tmp_path / "o" / "b" / "z_before_20261103.py").write_text("4")
    (tmp_path / "o" / "tests").mkdir()
    (tmp_path / "o" / "tests" / "test_x.py").write_text("5")
    (tmp_path / "g").mkdir()
    monkeypatch.setattr(P, "_code_roots", lambda: {"orchestrator": tmp_path / "o", "bench": tmp_path / "o" / "b",
                                                   "name_free_N": tmp_path / "g"})
    monkeypatch.setenv(P.ENV_TEST_MODE, "1")
    monkeypatch.setenv(P.ENV_REGISTRY, str(tmp_path / "no_registry.json"))
    P._PROCESS_FINGERPRINT.clear()
    imp = P.code_fingerprint_mlflow()
    assert imp["code_fingerprint"] == P.code_fingerprint()["sha256"] and imp["n_code_file"] == 3
    assert imp["fingerprint_code_equal_to_registry"] == ""
    reg = {"code_fingerprint": {"state": "frozen", "sha256": imp["code_fingerprint"]}}
    assert P.code_fingerprint_matches_registry(imp["code_fingerprint"], reg) == {"fingerprint_code_equal_to_registry": "True"}
    reg["code_fingerprint"]["sha256"] = "0" * 64
    assert P.code_fingerprint_matches_registry(imp["code_fingerprint"], reg) == {"fingerprint_code_equal_to_registry": "False"}
    assert {"code_fingerprint", "as_code_fingerprint", "orchestrator_sha256", "bench_sha256",
            "name_free_sha256"} <= set(imp)
    (tmp_path / "o" / "x.py").write_text("changed")
    assert P.code_fingerprint_mlflow() == imp                       # once per process
    P._PROCESS_FINGERPRINT.clear()


def test_fix_selection_refuses_the_test_ones(world):
    for i, content in enumerate(({"whole_data": {}}, {"test_mode": True}, {"test_mode": None})):
        f = world["tmp"] / f"sel_{i}.json"
        f.write_text(json.dumps(content))
        with pytest.raises(SystemExit, match="test_mode"):
            P.fix_selection(f)
    f = world["tmp"] / "sel_vera.json"
    f.write_text(json.dumps({"test_mode": False, "whole_data": {}}))
    assert P.fix_selection(f) == P.sha256_file(f)
