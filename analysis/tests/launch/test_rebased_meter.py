"""The meter with the scores rebased after a regime change (orchestration/launch/rebased_meter.py): the pieces, the
rebasing in memory and the merge of the pieces."""
import csv
import hashlib
import json

import numpy as np
import pytest

from ros2_anomaly.evaluation import attribution as ATT
from ros2_anomaly.evaluation import event_metrics as EM
from ros2_anomaly.orchestration.launch import rebased_meter as RB


def test_pieces_are_balanced_by_files_largest_first():
    entries = [dict(configuration=c, file=["f"] * n) for c, n in (("a", 1), ("b", 5), ("c", 3), ("d", 3), ("e", 2))]
    got = RB.pieces(entries, 2)
    assert [[e["configuration"] for e in p] for p in got] == [["b", "e"], ["c", "d", "a"]]
    assert RB.pieces(entries[:1], 3) == [[entries[0]]]


@pytest.fixture
def score_file(tmp_path):
    n = 80
    run = np.array(["r1"] * n + ["r1"] * 10 + ["r2"] * n)
    role = np.array(["judged"] * n + ["judged_baseline"] * 10 + ["judged"] * n)
    # the baseline rows of the block carry window ids after the change: only their role keeps them out of the rebasing
    w = np.concatenate([np.arange(n), np.arange(70, 80), np.arange(n)]).astype(np.int64)
    s = np.concatenate([np.arange(n) * 1.0, np.full(10, 7.0), np.arange(n) * 2.0])
    nm = np.stack([s, s + 1], axis=1)
    info = {"arm": "step", "dataset": "tiago"}
    f = tmp_path / "x.npz"
    np.savez_compressed(f, run=run, role=role, window_id=w, score=s, node_score=nm, nodes=np.array(["/a", "/b"]),
                        info=np.array(json.dumps(info)))
    return f, s


def test_the_window_score_is_rebased_after_the_change_on_the_rows_of_the_run(score_file, monkeypatch):
    f, s = score_file
    monkeypatch.setattr(EM, "read", EM.read)
    monkeypatch.setattr(ATT.Cell, "__init__", ATT.Cell.__init__)
    RB.install({"r1": 10})
    d, _ = EM.read(f)
    c = 10
    ref = s[:80][c + RB.GUARD:c + RB.GUARD + RB.NEW]
    exp = s[:80].copy()
    exp[c + RB.GUARD + RB.NEW:] -= np.median(ref)
    assert np.array_equal(d["score"][:80], exp)
    assert np.array_equal(d["score"][80:90], s[80:90])          # the baseline of the block is not touched
    assert np.array_equal(d["score"][90:], s[90:])              # a run without a change is not touched


def test_a_slow_drift_file_is_not_rebased(tmp_path, monkeypatch):
    f = tmp_path / "sd.npz"
    np.savez_compressed(f, run=np.array(["r1"] * 80), role=np.array(["judged"] * 80),
                        window_id=np.arange(80, dtype=np.int64), score=np.arange(80) * 1.0,
                        info=np.array(json.dumps({"arm": "slow_drift"})))
    monkeypatch.setattr(EM, "read", EM.read)
    monkeypatch.setattr(ATT.Cell, "__init__", ATT.Cell.__init__)
    RB.install({"r1": 10})
    assert np.array_equal(EM.read(f)[0]["score"], np.arange(80) * 1.0)


def test_read_changes(tmp_path):
    f = tmp_path / "c.csv"
    f.write_text("dataset,session,change_window\ntiago,r1,12\ntiago,r2,\ntiago,r3,nan\n")
    assert RB.read_changes(f) == {"r1": 12}


def write_piece(d, header, rows):
    d.mkdir(parents=True)
    for name in ("launch_meter_per_run.csv", "launch_meter_per_judgement.csv"):
        with open(d / name, "w", newline="") as h:
            w = csv.writer(h, lineterminator="\n")
            w.writerow(header)
            w.writerows(rows)
    (d / "input_launch_meter.json").write_text(json.dumps({"scores": {str(d): "s"}, "run_outside_perimeter": {},
                                                           "list": {}, "outputs": {}}))


def test_merge_joins_the_pieces_and_reorders_the_columns_of_a_piece(tmp_path):
    write_piece(tmp_path / "tiago" / "part_0", ["configuration", "catch", "sat_correct"], [["a", "1", ""]])
    write_piece(tmp_path / "tiago" / "part_1", ["configuration", "sat_correct", "catch"], [["b", "True", "0"]])
    listing = tmp_path / "list_tiago.json"
    listing.write_text("[]")
    doc = RB.merge(tmp_path / "tiago", "tiago", listing)
    rows = list(csv.reader(open(tmp_path / "tiago" / "joined" / "launch_meter_per_run.csv")))
    assert rows == [["configuration", "catch", "sat_correct"], ["a", "1", ""], ["b", "0", "True"]]
    assert doc["list"] == {"file": str(listing), "sha256": hashlib.sha256(b"[]").hexdigest()}
    assert sorted(doc["scores"]) == [str(tmp_path / "tiago" / "part_0"), str(tmp_path / "tiago" / "part_1")]
    assert doc["rebased"]["reordered"]["launch_meter_per_run.csv"] == [str(tmp_path / "tiago" / "part_1")]
    with pytest.raises(FileExistsError):
        RB.merge(tmp_path / "tiago", "tiago", listing)
