"""The checks before the selection (orchestration/launch/selection_checks.py) and the family A filter
(orchestration/launch/selection_filters.py), on small synthetic tables."""
import csv
import hashlib
import json

import pytest

from ros2_anomaly.orchestration.launch import selection_checks as C
from ros2_anomaly.orchestration.launch import selection_filters as F

KEYS = ["dataset", "configuration", "rule", "repetition", "machine", "schema", "outer_fold", "inner_fold", "point_value",
        "protocol"]


def write_tables(d, confs):
    d.mkdir(parents=True, exist_ok=True)
    pj, pr = d / "launch_meter_per_judgement.csv", d / "launch_meter_per_run.csv"
    with open(pj, "w", newline="") as h:
        w = csv.writer(h, lineterminator="\n")
        w.writerow(KEYS + ["cost_s", "error"])
        for c in confs:
            w.writerow(["tiago", c, "S", 0, "tiago", "outer", 0, -1, 1 / 3, "P0", 1.5, ""])
    with open(pr, "w", newline="") as h:
        w = csv.writer(h, lineterminator="\n")
        w.writerow(KEYS + ["run", "role", "fault_class"])
        for c in confs:
            for r in ("r1", "r2"):
                w.writerow(["tiago", c, "S", 0, "tiago", "outer", 0, -1, 1 / 3, "P0", r, "judged", "Step"])
    inp = d / "input_launch_meter.json"
    sha = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (pj, pr)}
    inp.write_text(json.dumps({"outputs": sha, "assignment": {"content_sha256": "c"}, "test_mode": True}))
    return pr, pj, inp


def test_the_family_a_filter_bites_and_writes_a_derived_input(tmp_path):
    pr, pj, inp = write_tables(tmp_path / "m", ["A5_max", "A7z_A3_top5@all_three", "D1_cusum_cpu"])
    out = tmp_path / "out"
    assert F.main(["--without-family-a", "--per-run", str(pr), "--per-judgement", str(pj), "--meter-inputs", str(inp),
                   "--out", str(out)]) == 0
    with open(out / "per_judgement_filtered.csv") as h:
        assert [r["configuration"] for r in csv.DictReader(h)] == ["D1_cusum_cpu"]
    rep = json.loads((out / "filter.json").read_text())
    assert rep["family_a"]["per_run"]["configurations_removed"] == ["A5_max", "A7z_A3_top5@all_three"]
    assert rep["family_a"]["per_run"]["rows_removed"] == 4
    derived = json.loads((out / "input_launch_meter_filtered.json").read_text())
    assert derived["test_mode"] is True and derived["assignment"] == {"content_sha256": "c"}
    assert derived["outputs"]["per_run_filtered.csv"] == hashlib.sha256((out / "per_run_filtered.csv").read_bytes()).hexdigest()


def test_a_filter_that_does_not_bite_writes_nothing(tmp_path):
    pr, pj, inp = write_tables(tmp_path / "m", ["D1_cusum_cpu", "zero"])
    out = tmp_path / "out"
    assert F.main(["--without-family-a", "--per-run", str(pr), "--per-judgement", str(pj), "--meter-inputs", str(inp),
                   "--out", str(out)]) == 1
    assert not out.exists() or not any(out.iterdir())


def test_only_tables_written_by_the_meter_are_filtered(tmp_path):
    pr, pj, inp = write_tables(tmp_path / "m", ["A5_max", "D1_cusum_cpu"])
    pr.write_text(pr.read_text() + "x\n")
    with pytest.raises(SystemExit, match="among the outputs of no given meter input"):
        F.main(["--without-family-a", "--per-run", str(pr), "--per-judgement", str(pj), "--meter-inputs", str(inp),
                "--out", str(tmp_path / "out")])


def test_the_checked_copies_empty_the_cost_mark_the_errors_and_drop_the_slow_drift_of_r6(tmp_path):
    pj, pr = tmp_path / "pj.csv", tmp_path / "pr.csv"
    pj.write_text("configuration,cost_s,error\nD1_cusum_cpu,2.5,\nM16x,1.0,meter error\n")
    pr.write_text("configuration,cost_s,fault_class\nR6banco_max_ins,3.0,Slow Drift\nR6banco_max_ins,3.0,Step\n")
    passes = [dict(dataset="tiago", per_judgement=str(pj), per_run=str(pr))]
    report = {}
    outputs = C.write_checked(passes, tmp_path, {"M16x": "selection_checks C1: missing"}, {"D1_cusum_cpu"},
                              {"R6banco_max_ins"}, report)
    assert sorted(outputs) == ["per_judgement_checked__tiago.csv", "per_run_checked__tiago.csv"]
    rows = list(csv.DictReader(open(tmp_path / "per_judgement_checked__tiago.csv")))
    assert rows[0]["cost_s"] == "" and rows[0]["calibration_in_sample"] == "True"
    assert rows[1]["error"] == "meter error; selection_checks C1: missing"
    assert [r["fault_class"] for r in csv.DictReader(open(tmp_path / "per_run_checked__tiago.csv"))] == ["Step"]
    assert report["copies"]["tiago"]["per_run_removed_slow_drift_r6"] == 1


def test_origin_of_a_score_file(tmp_path):
    plan = C.Plan.__new__(C.Plan)
    plan.by_folder = {"d1__tiago__rings__r0__fa0-1-2": "d1|tiago|rings|r0|fa0-1-2"}
    w = tmp_path / "orchestrator_waves" / "single_launch_orc_bc_tiago" / "outcomes" / "launch" / "sig" / "x.npz"
    assert C.origin(w, plan) == ("wave", tmp_path / "orchestrator_waves" / "single_launch_orc_bc_tiago",
                                 "single_launch_orc_bc_tiago", "sig")
    b = tmp_path / "npz" / "d1" / "tiago" / "d1__tiago__rings__r0__fa0-1-2" / "x.npz"
    assert C.origin(b, plan) == ("cell", "d1|tiago|rings|r0|fa0-1-2")
    with pytest.raises(SystemExit):
        C.origin(tmp_path / "elsewhere" / "x.npz", plan)


def test_a_floor_from_the_literature_that_wins_is_reported(tmp_path):
    doc = {"whole_data": {"Step": {"choice": "adaptive_window", "model": "adaptive_window"},
                          "Slow Drift": {"choice": "x", "model": "x"}},
           "nested": [{"outer_fold": 2, "fault_classes": {"Step": {"choice": "p", "model": "pca_whole_window"}}}],
           "only_robot": None}
    f = tmp_path / "sel.json"
    f.write_text(json.dumps(doc))
    win = C.check_floors(f)["win"]
    assert [(w["route"], w["where"], w["model"]) for w in win] == [("main", "whole data", "adaptive_window"),
                                                                   ("main", "outer fold 2", "pca_whole_window")]
