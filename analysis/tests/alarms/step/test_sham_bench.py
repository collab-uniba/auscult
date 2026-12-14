"""Tests of the bench files of the sham runs on synthetic score files and sham datasets: which runs enter, the rows
after the moving reference, the interval, the fold and the boot of the launch, the culprit nodes, the rule of the
reference of 48 rows, the regime changes and the rebasing, and the reading of the outcome files."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ros2_anomaly.alarms import bench as B
from ros2_anomaly.alarms import sham_bench as SB

SHAM = "2026-08-07_block7__01_sham_stack_node"
FAULT = "2026-08-07_block7__02_node_cpu_runaway"
N = 80
NODES = ("/amcl", "/move_group")


def _scores(path: Path, runs: dict) -> Path:
    """A score file in the format of moving_reference.py: one row per window and run, two nodes."""
    run, role, wid, s, M = [], [], [], [], []
    for r, n in runs.items():
        for w in range(n):
            run.append(r), role.append("judged"), wid.append(w), s.append(float(w % 9))
            M.append([float(w % 5), float(w % 7) + (5.0 if 40 <= w < 46 else 0.0)])
    np.savez(path, run=np.array(run), role=np.array(role), window_id=np.array(wid), score=np.array(s),
             nodes=np.array(NODES), node_score=np.array(M, np.float32),
             info=np.array(json.dumps({"attribution": "node", "arm": "new_models"})))
    return path


def _dataset(folder: Path, cb_jump: bool = False) -> Path:
    """A sham dataset folder: the manifest with a sham and a fault run of one block, and the __test sessions."""
    runs = {SHAM: {"anomaly_type": SB.SHAM_TYPE, "n_pre_windows": 40, "start_seconds": 400.0, "end_seconds": 460.0,
                   "test_session": f"{SHAM}__test"},
            FAULT: {"anomaly_type": "node_cpu_runaway", "n_pre_windows": 30, "start_seconds": 300.0,
                    "end_seconds": 420.0, "test_session": f"{FAULT}__test"}}
    folder.mkdir(parents=True)
    (folder / "manifest.json").write_text(json.dumps({"runs": runs, "fold_of_run": {r: "boot_1" for r in runs}}))
    for r in runs:
        s = folder / "sessions" / f"{r}__test"
        s.mkdir(parents=True)
        lines = ["window_id,node_name,cb_count,pub_count"]
        for w in range(N):
            cb = 200 if (cb_jump and r == SHAM and w >= 30) else 20
            lines += [f"{w},/amcl,{cb},20", f"{w},/move_group,20,20"]
        (s / "aggregated_000.csv").write_text("\n".join(lines) + "\n")
    return folder


@pytest.fixture
def culprit(monkeypatch):
    monkeypatch.setattr(SB, "_culprit_process", lambda run, folder: ("/move_group",))


def _note():
    return dict(without_culprit=0, left_out_with_48=0, with_regime_change=0)


def test_only_the_shams_enter_with_the_rows_after_the_reference(tmp_path, culprit):
    folder = _dataset(tmp_path / "ds")
    f = _scores(tmp_path / "s.npz", {SHAM: N, FAULT: N})
    out = SB.sham_recordings(f, folder, "tiago", 24, {"boot_1": "boot_00"}, {("tiago", "boot_1"): 3}, {}, _note())
    assert [r["run"] for r in out] == [SHAM]
    r = out[0]
    assert r["window"].tolist() == list(range(24, N)) and r["window"].dtype == np.int32
    assert r["fold"] == 3 and r["boot"] == "boot_00" and r["arm"] == "sham" and r["fault_class"] == "step"
    assert r["label"] == "sham_tiago_block7" and r["repetition"] == 0 and r["n_pre_windows"] == 40
    assert type(r["role"]) is str and r["role"] == "judged"
    assert r["clean"].tolist() == [w + 1 <= 40 for w in range(24, N)]
    assert r["fault"].tolist() == [40 <= w < 46 for w in range(24, N)]
    assert r["nodes"] == list(NODES) and r["culprit_columns"].tolist() == [False, True]
    assert r["rank_raw"][16:22].tolist() == [1.0] * 6           # windows 40-45: the culprit scores highest
    assert r["change_window"] is None and not r["rebased"]


def test_a_sham_without_a_culprit_is_kept_with_no_culprit_node(tmp_path, monkeypatch):
    monkeypatch.setattr(SB, "_culprit_process", lambda run, folder: None)
    note = _note()
    out = SB.sham_recordings(_scores(tmp_path / "s.npz", {SHAM: N}), _dataset(tmp_path / "ds"), "tiago", 24,
                             {"boot_1": "boot_00"}, {("tiago", "boot_1"): 0}, {}, note)
    assert note["without_culprit"] == 1 and not out[0]["culprit_columns"].any() and np.isnan(out[0]["rank_raw"]).all()


def test_with_48_rows_a_sham_with_few_clean_rows_is_left_out(tmp_path, culprit):
    note = _note()
    out = SB.sham_recordings(_scores(tmp_path / "s.npz", {SHAM: N}), _dataset(tmp_path / "ds"), "tiago", 48,
                             {"boot_1": "boot_00"}, {("tiago", "boot_1"): 0}, {}, note)
    assert out == [] and note["left_out_with_48"] == 1


def test_regime_changes_and_the_rebasing(tmp_path, culprit):
    folder = _dataset(tmp_path / "ds", cb_jump=True)
    T = SB.regime_changes(folder)
    changes = B.regime_changes(T, T["run"])
    assert changes == {SHAM: 30} and T.set_index("run").loc[SHAM, "sham"]
    note = _note()
    r = SB.sham_recordings(_scores(tmp_path / "s.npz", {SHAM: N}), folder, "tiago", 24, {"boot_1": "boot_00"},
                           {("tiago", "boot_1"): 0}, changes, note)[0]
    assert note["with_regime_change"] == 1 and r["change_window"] == 30 and r["rebased"]
    after = r["window"] >= 30 + B.REBASE_GUARD_WINDOWS + B.REBASE_WINDOWS
    assert np.array_equal(r["score_raw"][~after], r["score_rebased"][~after])
    assert not np.array_equal(r["score_raw"][after], r["score_rebased"][after])


def test_the_score_files_come_from_the_outcomes(tmp_path):
    for ds in SB.SHAM_DATASETS:
        o = tmp_path / f"x__{ds}"
        o.mkdir()
        (o / "outcome.json").write_text(json.dumps({"dataset": ds, "models": {
            "m": {"configuration": "m#0123456789", "file": str(o / "m.npz")}}}))
    files = SB.score_files_of([tmp_path])
    assert sorted(files["m#0123456789"]) == sorted(SB.SHAM_DATASETS)
    assert SB.launch_folds()[("tiago", next(iter(json.loads(SB.LAUNCH_FOLD_ASSIGNMENT.read_text())["machines"]["tiago"]["fold"])))] in range(5)


def test_the_command_line_makes_the_folders_absolute(tmp_path, monkeypatch):
    seen = []

    class Seen(Exception):
        pass

    def regime_changes(folder, reference_windows):
        seen.append(folder)
        raise Seen

    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "boots.json").write_text("{}")
    monkeypatch.setattr(SB, "regime_changes", regime_changes)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(Seen):
        SB.main(["--scores", "scores", "--datasets", "shams", "--data", "data"])
    assert seen[0] == SB.dataset_folder(tmp_path.resolve() / "shams", SB.SHAM_DATASETS[0])
