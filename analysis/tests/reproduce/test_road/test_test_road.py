"""Tests of the construction of the test road on a synthetic dataset: which runs are on the road (the sealed boots and
the division test from the perimeter, or a development fold in the shape of the held-out), the truth of a run from the
manifest and the shared attributor, the regime changes with the two rules, the recordings of a score file and of the
entry of the Slow Drift on the first reference protocol, and the extra runs of the moving reference with the seal."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ros2_anomaly.alarms import bench as B
from ros2_anomaly.alarms import moving_reference as MR
from ros2_anomaly.reproduce import test_road as TR

N = 90
NODES = ("/amcl", "/move_group")
FAULT = "2026-08-07_block7__02_node_cpu_runaway"
LONG = "2026-08-07_block7__long_clean"
DEV = "2026-08-01_block3__01_freeze_stack_node"
OTHER = "2026-08-02_block4__01_node_cpu_runaway"
SHAM = "2026-08-07_block7__03_sham_stack_node"


def _dataset(folder: Path, jump: bool = False) -> Path:
    """A per-machine dataset: block 7 of the sealed boot boot_9 (a fault run, a long clean run, a sham), blocks 3 and 4
    of two development boots; __test sessions with counts and the columns of the shared attributor."""
    runs = {FAULT: dict(anomaly_type="node_cpu_runaway", n_pre_windows=40, start_seconds=400.0, end_seconds=520.0,
                        target_name="move_group", target_is_stack_node=True, machine="tiago"),
            LONG: dict(anomaly_type="none", n_pre_windows=40, long_clean=True, machine="tiago"),
            SHAM: dict(anomaly_type="sham_stack_node", n_pre_windows=40, start_seconds=400.0, end_seconds=460.0, sham=True),
            DEV: dict(anomaly_type="freeze_stack_node", n_pre_windows=30, start_seconds=300.0, end_seconds=360.0,
                      target_name="amcl", target_is_stack_node=True, machine="tiago"),
            OTHER: dict(anomaly_type="node_cpu_runaway", n_pre_windows=30, start_seconds=300.0, end_seconds=360.0,
                        target_name="amcl", target_is_stack_node=True, machine="tiago")}
    for r, e in runs.items():
        e["test_session"] = f"{r}__test"
    folder.mkdir(parents=True)
    (folder / "manifest.json").write_text(json.dumps({"runs": runs}))
    (folder / "folds.json").write_text(json.dumps({"boot_9": [FAULT, LONG, SHAM], "boot_1": [DEV], "boot_2": [OTHER]}))
    for r in runs:
        s = folder / "sessions" / f"{r}__test"
        s.mkdir(parents=True)
        lines = ["window_id,node_name,pid,cpu_pct_mean,rss_mb_mean,global_cpu_pct,global_ram_avail_mb,global_ram_pct,cb_count,pub_count"]
        for w in range(N):
            cb = 200 if (jump and r == FAULT and w >= 60) else 20
            lines += [f"{w},/amcl,11,1.0,10.0,20.0,1000.0,50.0,20,20", f"{w},/move_group,22,2.0,10.0,20.0,1000.0,50.0,{cb},20",
                      f"{w},/move_group_private,22,2.0,10.0,20.0,1000.0,50.0,20,20"]
        (s / "aggregated_000.csv").write_text("\n".join(lines) + "\n")
    return folder


def _scores(path: Path, runs, P0: bool = False) -> Path:
    run, role, wid, s, M = [], [], [], [], []
    for r in runs:
        for w in range(N):
            run.append(r), role.append("judged"), wid.append(w), s.append(float(w % 9))
            M.append([float(w % 5), float(w % 7)])
        run.append(r), role.append("judged_baseline"), wid.append(0), s.append(99.0), M.append([0.0, 0.0])
    info = {"attribution": "node", "arm": "new_models"} if not P0 else {"arm": "slow_drift", "protocol": "P0", "holdout": True}
    arrays = dict(run=np.array(run), role=np.array(role), window_id=np.array(wid), score=np.array(s),
                  info=np.array(json.dumps(info)))
    if not P0:
        arrays.update(nodes=np.array(NODES), node_score=np.array(M, np.float32))
    np.savez(path, **arrays)
    return path


PERIMETER = {"machines": {"tiago": {"sealed": [{"boot": "boot_9", "block": 7}], "division_test": [{"boot": "boot_2", "block": 4}]}}}
ASSIGNMENT = {"forbidden": {"sealed": {"blocks": [7]}, "division_test": {"blocks": [4]}},
              "machines": {"tiago": {"fold": {"boot_1": 0, "boot_5": 0}, "blocks": {"boot_1": [3], "boot_5": [5]}}}}


@pytest.fixture
def folder(tmp_path):
    return _dataset(tmp_path / "tiago")


def test_the_held_out_runs_come_from_the_perimeter_without_the_shams(folder):
    kept, out = TR.held_out_runs(folder, "tiago", PERIMETER)
    assert kept == {FAULT: ("boot_9", "tiago", "S"), LONG: ("boot_9", "tiago", "S"), OTHER: ("boot_2", "tiago", "D")}
    assert out == {SHAM: "sham"}
    assert TR.held_out_runs(folder, "simulation", PERIMETER) == ({}, {})


def test_a_development_fold_plays_the_road_on_both_groups(folder):
    assert TR.development_runs(folder, "tiago", ASSIGNMENT) == {DEV: ("boot_1", "tiago", 0)}
    assert TR.trial_runs(folder, "tiago", ASSIGNMENT, 0) == {DEV: ("boot_1", "tiago", "S")}
    assert TR.trial_runs(folder, "tiago", ASSIGNMENT, 1) == {}


def test_the_truth_of_a_run(folder):
    t = TR.run_truth(FAULT, folder, "tiago", -1)
    assert (t.fault_class, t.run_type, t.long_clean, t.n_pre_windows, t.start_s, t.end_s, t.arm, t.fold) == \
        ("step", "node_cpu_runaway", False, 40, 400.0, 520.0, "stack_node", -1)
    assert t.culprit_process == ("/move_group", "/move_group_private")
    assert np.isnan(t.near_death_s) and t.saturation_right is None
    assert TR.truth_and_targets(FAULT, folder, "tiago", -1)[1] == {"injected_nodes": ["/move_group"], "first_window_id": 0}
    lc = TR.run_truth(LONG, folder, "tiago", -1)
    assert lc.long_clean and lc.fault_class is None and lc.arm is None
    with pytest.raises(ValueError):
        TR.run_truth(SHAM, folder, "tiago", -1)


def test_the_regime_changes_with_the_two_rules(tmp_path):
    folder = _dataset(tmp_path / "tiago", jump=True)
    C = TR.change_rows(folder, [FAULT, LONG])
    row = C.set_index("run").loc[FAULT]
    assert row.change_window_moving24 == 60 and row.change_window_launch == 60 and row.node_moving24 == "/move_group"
    assert C.set_index("run").loc[LONG].change_window_moving24 is None or np.isnan(C.set_index("run").loc[LONG].change_window_moving24)


def test_the_recordings_of_the_road(folder, tmp_path):
    runs = {FAULT: ("boot_9", "tiago", "S"), LONG: ("boot_9", "tiago", "S")}
    truth = {r: TR.run_truth(r, folder, "tiago", -1) for r in runs}
    f = _scores(tmp_path / "s.npz", [FAULT, LONG, DEV])
    rec, meta, missing = TR.road_recordings({"tiago": f}, truth, {FAULT: 50}, runs, B.moving_first_row(24))
    assert sorted(rec) == [FAULT, LONG] and not missing and meta["attribution"] == "node"
    r = rec[FAULT]
    assert r["window"][0] == 24 and len(r["window"]) == N - 24 and r["boot"] == "boot_9" and r["change_window"] == 50
    assert r["rebased"] and list(r["culprit_columns"]) == [False, True]
    doc = TR.road_document("c", "moving24", rec, meta, runs, {FAULT: 50, DEV: 3})
    assert doc["groups"] == {FAULT: "S", LONG: "S"} and doc["regime_changes"] == {FAULT: 50} and doc["machines"] == ["tiago"]


def test_the_entry_of_the_slow_drift_on_the_first_protocol(folder, tmp_path):
    runs = {FAULT: ("boot_9", "tiago", "S"), LONG: ("boot_9", "tiago", "D")}
    truth = {r: TR.run_truth(r, folder, "tiago", -1) for r in runs}
    out = tmp_path / "road"
    (out / "scores").mkdir(parents=True)
    m = TR.p0_road("time_to_exhaustion", _scores(tmp_path / "m2.npz", [FAULT], P0=True), truth, {}, runs, out)
    assert m["recordings"] == 1 and m["missing"] == {LONG: "no rows in the file of the entry"}
    doc = B.read_bench_file(out / "scores" / "time_to_exhaustion__P0.pkl")
    r = doc["recordings"][FAULT]
    assert r["window"][0] == 24 and r["node_scores"] is None and doc["meta"]["attribution"] == B.NO_ATTRIBUTION


def test_extra_runs_of_closed_blocks_need_the_seal(monkeypatch):
    from ros2_anomaly.orchestration.launch import perimeter
    assert MR._extra_runs({"b": ("boot_1", "tiago", "S"), "a": ["boot_2", "tiago", "D"]}) == \
        {"a": ["boot_2", "tiago", "D"], "b": ["boot_1", "tiago", "S"]}
    monkeypatch.delenv(perimeter.ENV_SEAL, raising=False)
    monkeypatch.setattr(perimeter, "numbers", lambda roles, allow_to_extract=False, doc=None: frozenset({7}))
    MR._check_seal({"extra_runs": {DEV: ["boot_1", "tiago", "S"]}})
    with pytest.raises(SystemExit):
        MR._check_seal({"extra_runs": {FAULT: ["boot_9", "tiago", "S"]}})
    monkeypatch.setenv(perimeter.ENV_SEAL, "/nowhere/seal.json")
    with pytest.raises(SystemExit):
        MR._check_seal({})
