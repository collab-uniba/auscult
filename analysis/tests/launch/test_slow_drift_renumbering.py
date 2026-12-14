"""The renumbering of the window_id of the Slow Drift files of the lanes (orchestration/launch/slow_drift_renumbering.py),
on synthetic files and on a small launch output with one wave and the transfer lane."""
import json

import numpy as np
import pytest

from ros2_anomaly.orchestration.launch import slow_drift_renumbering as R

FW = {"2026-01-01_block001__01_creep": 2, "2026-01-01_block001__02_burst": 3, "2026-01-02_block002__01_creep": 0}


def sd_file(fw=FW, offset=30, shift_run=None, arm="slow_drift"):
    run, w = [], []
    for r, f in fw.items():
        for k in range(6):
            run.append(r if k % 2 else f"{r}/judged")
            w.append(f + offset + 3 * k + (1 if (r == shift_run and k == 0) else 0))
    n = len(run)
    nm = np.full((n, 2), np.nan)
    nm[::2, 1] = 1.5
    return {"info": np.array(json.dumps({"arm": arm, "model": "segment_null"})), "run": np.array(run),
            "window_id": np.array(w, dtype=np.int64), "score": np.arange(n) / 7.0, "node_score": nm,
            "nodes": np.array(["/a", "/b"])}


def write_manifest(d, fw=FW):
    d.mkdir(parents=True, exist_ok=True)
    (d / "manifest.json").write_text(json.dumps({"runs": {r: {"first_window_id": f} for r, f in fw.items()}}))


def test_renumber_moves_only_window_id_and_adds_the_key():
    data = sd_file()
    new, detail = R.renumber(data, FW, 30, {"sha256_before": "x"})
    assert detail == {"n_rows": 18, "n_runs": 3}
    bare = R.bare_runs(data)
    assert new["window_id"].tolist() == [w - FW[r] for w, r in zip(data["window_id"].tolist(), bare)]
    assert new["window_id"].dtype == data["window_id"].dtype
    for k in ("info", "run", "score", "node_score", "nodes"):
        assert new[k].tobytes() == data[k].tobytes()
    mark = json.loads(str(new[R.KEY]))
    assert mark == {"rule": R.RULE, "offset": 30, "sha256_before": "x", "first_window_id": dict(sorted(FW.items()))}
    assert R.check_renumbered(data, new, FW) is None
    assert R.check_already(new, FW) is None


def test_renumber_refuses_a_wrong_offset_a_run_outside_the_manifest_and_a_second_pass():
    assert R.renumber(sd_file(shift_run="2026-01-01_block001__02_burst"), FW)[0] is None
    assert "outside the manifest" in R.renumber(sd_file(), {k: v for k, v in FW.items() if "02_burst" not in k})[1]
    new, _ = R.renumber(sd_file(), FW)
    assert R.renumber(new, FW) == (None, "already renumbered")
    wrong = dict(FW)
    wrong["2026-01-02_block002__01_creep"] = 1
    assert R.check_already(new, wrong) is not None


def test_which_files_are_slow_drift(tmp_path):
    f = tmp_path / "x.npz"
    np.savez_compressed(f, **sd_file())
    assert R.must_be_renumbered(f) and R.still_raw(f)
    np.savez_compressed(f, **sd_file(arm="step"))
    assert not R.must_be_renumbered(f)
    mod = R.sd_models()[0]
    assert R.must_be_renumbered(tmp_path / mod / "tiago_on_simulation" / "g0" / "A0_cold" / "seed0" / "judged_sd.npz",
                                keys=set(), info=None)
    assert R.must_be_renumbered(tmp_path / mod / "source_tiago" / "seed0" / "source_sd.npz", keys=set(), info=None)
    assert not R.must_be_renumbered(tmp_path / "network_a" / "source_tiago" / "seed0" / "source_sd.npz",
                                    keys=set(), info=None)
    assert not R.must_be_renumbered(tmp_path / "w" / "sd_cell.npz", keys=set(), info=None)


@pytest.fixture
def launch_output(tmp_path):
    U = tmp_path / "launch"
    wave = U / "orchestrator_waves" / "single_launch_orc_sd_g2_tiago"
    files = []
    rows = []
    for i, (outcome, ds) in enumerate((("ok", "tiago"), ("failed", "tiago"), ("ok", "tiago_pro"))):
        f = wave / "outcomes" / "launch" / f"sig{i}" / "scores.npz"
        f.parent.mkdir(parents=True)
        np.savez_compressed(f, **sd_file())
        files.append(f)
        rows.append(json.dumps({"outcome": outcome, "dataset": ds, "score_file": str(f)}))
    (wave / "outcomes" / "launch_outcomes.jsonl").write_text("\n".join(rows) + "\n")
    step = U / "orchestrator_waves" / "single_launch_orc_step_tiago" / "outcomes"
    step.mkdir(parents=True)
    (step / "launch_outcomes.jsonl").write_text("")
    cell = U / "transfer" / R.sd_models()[0] / "tiago_on_simulation" / "g0" / "A1_recalibration" / "seed0"
    cell.mkdir(parents=True)
    (cell / "cell.json").write_text("{}")
    for n in ("judged_sd.npz", "calibration_sd.npz"):
        np.savez_compressed(cell / n, **{k: v for k, v in sd_file().items() if k != "info"})
    datasets = tmp_path / "datasets"
    for ds in ("tiago", "all_three"):
        write_manifest(datasets / ds)
    return U, datasets, files


def test_the_step_on_a_launch_output_and_its_gate(launch_output, capsys):
    U, datasets, files = launch_output
    found, problems = R.files_of(U)
    assert sorted(str(f.resolve().relative_to(U.resolve())) for f, _ in found) == sorted([
        "orchestrator_waves/single_launch_orc_sd_g2_tiago/outcomes/launch/sig0/scores.npz",
        f"transfer/{R.sd_models()[0]}/tiago_on_simulation/g0/A1_recalibration/seed0/judged_sd.npz",
        f"transfer/{R.sd_models()[0]}/tiago_on_simulation/g0/A1_recalibration/seed0/calibration_sd.npz"])
    assert problems == []
    assert R.run(U, datasets, check=True) == 1
    before = files[0].read_bytes()
    assert R.run(U, datasets) == 0
    assert files[0].read_bytes() != before and files[1].read_bytes() == before     # the failed row is not read
    assert R.run(U, datasets, check=True) == 0
    again = files[0].read_bytes()
    assert R.run(U, datasets) == 0 and files[0].read_bytes() == again            # a second pass changes nothing
    rows = [json.loads(x) for x in (U / "renumbering" / "renumbered.jsonl").read_text().splitlines()]
    assert [r["outcome"] for r in rows] == ["renumbered"] * 3 + ["already"] * 3
