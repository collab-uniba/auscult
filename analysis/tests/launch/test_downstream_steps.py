"""The downstream steps of the launch after the cells (orchestration/launch/downstream_steps.py): which steps, in which
order, with which dependencies, and the refusals."""
import hashlib
import json

import pytest

from ros2_anomaly.orchestration.launch import downstream_steps as D
from ros2_anomaly.orchestration.launch import plan as LP


def cell(i, phase, ds, depends=(), proto="P0", family="downstream", command=None):
    step = {"transfer_meter": "transfer"}.get(phase, phase)
    cmd = command or (["-m", LP.PLAN_MODULE, "downstream", step] + (["--ds", ds] if ds not in ("all", "transfer") else [])
                      + (["--protocol", proto] if proto != "P0" else []))
    return dict(id=i, family=family, dataset=ds, phase=phase, command=cmd, depends=list(depends), resource="cpu",
                cwd="/x", protocol=proto, output_npz=False)


def plan_doc(cells):
    core = dict(cells=[{k: c[k] for k in ("id", "command", "depends", "resource", "cwd")} for c in cells],
                code_fingerprint="f", registry_sha256="r", assignment_sha256="a", test_mode=True, uri="file:/x")
    sha = hashlib.sha256(json.dumps(core, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return dict(sha256=sha, cells=cells, code_fingerprint="f", registry_sha256="r", assignment_sha256="a",
                test_mode=True, uri="file:/x")


CELLS = [cell("d1|tiago|rings|r0|fa0-1-2", "rings", "tiago", family="d1", command=["-m", "x"]),
         cell("downstream|tiago|meter|r0", "meter", "tiago", ["d1|tiago|rings|r0|fa0-1-2"]),
         cell("downstream|tiago|metrics|r0", "metrics", "tiago", ["downstream|tiago|meter|r0"]),
         cell("downstream|tiago|meter|r0|P1", "meter", "tiago", [], proto="P1"),
         cell("downstream|transfer|transfer_meter|r0", "transfer_meter", "transfer"),
         cell("downstream|all|selection|r0", "selection", "all", ["downstream|tiago|meter|r0"]),
         cell("downstream|all|transfer_trace|r0", "transfer_trace", "all",
              ["downstream|tiago|meter|r0", "downstream|transfer|transfer_meter|r0"])]


def test_steps_in_the_order_of_the_plan_without_the_selections(tmp_path):
    steps = D.steps_of(plan_doc(CELLS), tmp_path)
    assert [s["id"] for s in steps] == ["downstream|tiago|meter|r0", "downstream|tiago|metrics|r0",
                                        "downstream|tiago|meter|r0|P1", "downstream|transfer|transfer_meter|r0",
                                        "downstream|all|transfer_trace|r0"]
    assert steps[0]["depends"] == []                      # the cells are finished by now: only downstream dependencies
    assert steps[-1]["depends"] == ["downstream|tiago|meter|r0", "downstream|transfer|transfer_meter|r0"]
    V = tmp_path / "downstream" / plan_doc(CELLS)["sha256"][:12]
    assert steps[0]["outputs"][0] == V / "meter" / "tiago" / "input_launch_meter.json"
    assert steps[2]["outputs"][0] == V / "meter" / "tiago__P1" / "input_launch_meter.json"
    assert [s["id"] for s in D.steps_of(plan_doc(CELLS), tmp_path, with_selections=True)][-2] == "downstream|all|selection|r0"


def test_refusals(tmp_path):
    bad = [dict(CELLS[1], command=["-m", "other", "downstream", "meter"])]
    with pytest.raises(SystemExit, match="unexpected downstream cell"):
        D.steps_of(plan_doc(bad), tmp_path)
    leaning = CELLS[:2] + [cell("downstream|all|selection|r0", "selection", "all", ["downstream|tiago|meter|r0"]),
                           cell("downstream|x|meter|r0", "meter", "x", ["downstream|all|selection|r0"])]
    with pytest.raises(SystemExit, match="left open"):
        D.steps_of(plan_doc(leaning), tmp_path)
    steps = D.steps_of(plan_doc(CELLS), tmp_path)
    with pytest.raises(SystemExit, match="unknown or repeated"):
        D.choose(steps, "downstream|nope|meter|r0")
    with pytest.raises(SystemExit, match="not named and has no outputs"):
        D.choose(steps, "downstream|tiago|metrics|r0")
    for f in steps[0]["outputs"]:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("x")
    assert [s["id"] for s in D.choose(steps, "downstream|tiago|metrics|r0")] == ["downstream|tiago|metrics|r0"]


def test_a_plan_touched_after_it_was_written_is_refused(tmp_path, monkeypatch):
    doc = plan_doc(CELLS)
    (tmp_path / "plans").mkdir()
    f = tmp_path / "plans" / "plan_x.json"
    f.write_text(json.dumps(doc))
    (tmp_path / "plans" / "active_plan.txt").write_text(str(f) + "\n")
    monkeypatch.delenv("LAUNCH_PLAN", raising=False)
    assert D.read_plan(tmp_path)[0]["sha256"] == doc["sha256"]
    doc["cells"][1]["command"] = doc["cells"][1]["command"] + ["--extra"]
    f.write_text(json.dumps(doc))
    with pytest.raises(SystemExit, match="touched after it was written"):
        D.read_plan(tmp_path)


def test_dry_run_lists_the_steps_and_skips_the_metrics_with_mlflow_off(tmp_path, monkeypatch, capsys):
    doc = plan_doc(CELLS)
    (tmp_path / "plans").mkdir()
    f = tmp_path / "plans" / "plan_x.json"
    f.write_text(json.dumps(doc))
    (tmp_path / "plans" / "active_plan.txt").write_text(str(f) + "\n")
    monkeypatch.delenv("LAUNCH_PLAN", raising=False)
    monkeypatch.delenv("LAUNCH_OUTPUT", raising=False)
    monkeypatch.setenv("MLFLOW_LAUNCH", "0")
    assert D.main(["--output", str(tmp_path), "--dry", "--datasets", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "the 1 metrics steps are skipped" in out and "4 downstream steps" in out
    assert "Slow Drift renumbering (check): 0 files" in out
