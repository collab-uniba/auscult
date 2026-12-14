"""The independent review of 5 Nov 2026: the defects of the thinning, one by one."""
import json
import os
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from ros2_anomaly.orchestration.launch import thinning as TH


def npz(f, rows=40, nodes=12, seed=0):
    g = np.random.default_rng(seed)
    np.savez_compressed(f, run=np.array(["r"] * rows), window_id=np.arange(rows), score=np.arange(rows, dtype=float),
                        node_score=g.random((rows, nodes), dtype=np.float32), nodes=np.array([f"/n{i}" for i in range(nodes)]))
    return f


def test_lock_alive_dead_empty(tmp_path):
    lock = tmp_path / "l"
    assert TH.take_lock(lock) and not TH.take_lock(lock)
    p = subprocess.Popen(["true"])
    p.wait()
    lock.write_text(json.dumps(dict(pid=p.pid, host=os.uname().nodename)))
    assert TH.take_lock(lock), "the lock of a dead process is taken back"
    lock.write_text("")
    assert not TH.take_lock(lock), "empty and recent: it may be being written"
    os.utime(lock, (1, 1))
    assert TH.take_lock(lock)
    lock.write_text(json.dumps(dict(pid=1, host="another-machine")))
    assert not TH.take_lock(lock)


def test_pass_with_the_lock_touches_nothing(tmp_path):
    (tmp_path / "state").mkdir()
    TH.take_lock(tmp_path / "state" / "thin.lock")
    s = TH.thinning_pass(tmp_path, tmp_path / "not_needed.json", threshold_gb=1e9)
    assert s["done"] == 0 and "lock" in s["stop"]


def test_tmp_per_process_and_never_over_another(tmp_path):
    f = npz(tmp_path / "a.npz")
    other = tmp_path / "a.npz.999999.thin_tmp"
    other.write_bytes(b"of another process")
    r = TH.thin_file(f, tmp_path / "reg")
    assert r and other.read_bytes() == b"of another process"
    with np.load(f, allow_pickle=False) as z:
        assert "thinned" in z.files and "node_score" not in z.files


def test_truncated_row_does_not_swallow_the_next(tmp_path):
    reg = tmp_path / "reg"
    reg.write_text('{"tipo": "inizio", "fil')
    TH.write_row(reg, dict(type="done", file="x"))
    rr = TH.read_registry(reg)
    assert [r["type"] for r in rr] == ["truncate", "done"]


def test_vanished_file_is_reported_and_does_not_stop(tmp_path):
    reg = tmp_path / "reg"
    TH.write_row(reg, dict(type="start", file=str(tmp_path / "gone.npz"), sha256_before="a", sha256_after="b"))
    assert TH.reconcile(reg)["vanished"] == 1
    assert TH.reconcile(reg)["vanished"] == 0


def test_zero_columns_stays_as_it_is(tmp_path):
    f = tmp_path / "z.npz"
    np.savez_compressed(f, score=np.zeros(4), node_score=np.zeros((4, 0), np.float32), nodes=np.array([], dtype="U1"))
    before = TH.sha256_file(f)
    assert TH.thin_file(f, tmp_path / "reg") is None and TH.sha256_file(f) == before


def test_comparison_looks_at_the_first_five(tmp_path):
    from ros2_anomaly.orchestration.launch import regenerate_cell as RC
    o = npz(tmp_path / "o.npz")
    same, different = npz(tmp_path / "u.npz"), npz(tmp_path / "d.npz", seed=7)
    TH.thin_file(o, tmp_path / "reg")
    assert RC.compare_npz(o, same)["identical"] is True
    assert RC.compare_npz(o, different)["identical"] is False


def _run(uri, start, rid):
    return SimpleNamespace(info=SimpleNamespace(status="FINISHED", artifact_uri=uri, start_time=start, run_id=rid),
                           data=SimpleNamespace(tags={"signature": "F", "score_file": FILE["q"]}))


FILE = {}


def _store(tmp_path, name, sha):
    d = tmp_path / name / "artifacts"
    (d / "scores").mkdir(parents=True)
    (d / "scores" / "references.json").write_text(json.dumps([dict(path=FILE["q"], sha256=sha)]))
    return "file://" + str(d)


def test_redone_cell_takes_the_run_with_its_sha(tmp_path, monkeypatch):
    from ros2_anomaly.tracking import mlflow_tracking as TM
    f = npz(tmp_path / "c.npz")
    FILE["q"] = str(f.resolve())
    sha = TM.sha256_file(f)
    monkeypatch.setattr(TM, "client", lambda: SimpleNamespace(search_experiments=lambda: [SimpleNamespace(experiment_id="1")]))
    old, new = _run(_store(tmp_path, "v", "0" * 64), 1, "old"), _run(_store(tmp_path, "n", sha), 2, "new")
    assert TM.find_run(["F"], f, index={"F": [new, old]}).info.run_id == "new"
    same = _run(_store(tmp_path, "p", sha), 3, "same")
    assert TM.find_run(["F"], f, index={"F": [new, same]}).info.run_id == "same", "same bytes: the most recent"
    other = _run(_store(tmp_path, "a", "1" * 64), 4, "other")
    with pytest.raises(TM.RunNotFound):
        TM.find_run(["F"], f, index={"F": [old, other]})


def test_five_fold_cell_stops_on_the_thinned_file(tmp_path):
    from ros2_anomaly.orchestration.launch import meter as ML
    f = npz(tmp_path / "x.npz")
    TH.thin_file(f, tmp_path / "reg")
    with pytest.raises(SystemExit, match="thinned"):
        ML.FiveFoldCell(f)
