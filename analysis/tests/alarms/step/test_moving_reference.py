"""The moving reference: block arithmetic, synthetic recordings, the model list, reading and merging score files.

The expected values of the block arithmetic were computed by the code that produced the numbers of the paper (the
reference rule of the Broken Correlation lane and the block loop of the bench wrapper), run on the same inputs: the
digest below is the sha256 of their canonical JSON."""
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ros2_anomaly.alarms import moving_reference as MR

EXPECTED_DIGEST = "d51fe3450abc114cfdff71b7413d0a6abc4a72e015b34afc3f4ac663ab7aa6a3"
LENGTHS = (25, 26, 36, 37, 48, 49, 50, 61, 81, 104, 135, 154, 206, 720)


def _canonical():
    out = dict(reference_of_row={str(w): list(MR.reference_of_row(w, 24)) for w in range(0, 200)}, blocks={})
    for cons in ("separate", "contiguous", "contiguous_tail"):
        for n in LENGTHS:
            rows = []
            for b in MR.blocks(n, 24):
                syn = MR.synthetic_rows(b, cons)
                rows.append(dict(s=b.start, e=b.end, ra=b.reference_start, rb=b.reference_end,
                                 rows=[int(x) for x in syn.rows], reference_rows=int(syn.reference_rows),
                                 idx=[int(x) for x in syn.scored], kept=syn.kept))
            out["blocks"][f"{cons}:{n}"] = rows
    return json.dumps(out, sort_keys=True)


def test_block_arithmetic_matches_the_code_of_the_numbers():
    assert hashlib.sha256(_canonical().encode()).hexdigest() == EXPECTED_DIGEST


def test_references_move_every_block_and_end_one_block_before():
    assert MR.reference_of_row(30) == (0, 24)
    assert MR.reference_of_row(47) == (0, 24)
    assert MR.reference_of_row(48) == (12, 36)
    assert MR.reference_of_row(60) == (24, 48)
    bl = MR.blocks(100)
    assert bl[0] == MR.Block(24, 36, 0, 24) and bl[1] == MR.Block(36, 48, 0, 24) and bl[2] == MR.Block(48, 60, 12, 36)
    assert bl[-1].end == 99                       # the last row of the test session is never judged
    judged = np.concatenate([np.arange(b.start, b.end) for b in bl])
    assert np.array_equal(judged, np.arange(24, 99))
    for b in bl:                                  # every row of a block is scored by the reference of the block
        assert all(MR.reference_of_row(w) == (b.reference_start, b.reference_end) for w in range(b.start, b.end))
        assert b.reference_end <= max(MR.REFERENCE_ROWS, b.start - MR.REFIT_ROWS)


def test_fixed_reference_keeps_the_first_reference():
    assert all((b.reference_start, b.reference_end) == (0, 35) for b in MR.blocks(81, 35, fixed=True))


def test_synthetic_rows_of_the_three_constructions():
    b = MR.Block(48, 60, 12, 36)
    s = MR.synthetic_rows(b, "separate")
    assert s.rows[0] == 11 and s.reference_rows == 25 and np.array_equal(s.rows[s.scored], np.arange(48, 60))
    c = MR.synthetic_rows(b, "contiguous")
    assert np.array_equal(c.rows, np.arange(11, 60)) and np.array_equal(c.rows[c.scored], np.arange(48, 60))
    t = MR.synthetic_rows(b, "contiguous_tail")
    assert t.kept == 12 and np.array_equal(t.rows[t.scored][-t.kept:], np.arange(48, 60))
    with pytest.raises(ValueError):
        MR.synthetic_rows(b, "other")


def test_the_list_of_the_adapted_models():
    specs = MR.load_specs()
    assert len(specs) == 68
    redone = MR.redone_specs()
    assert len(redone) == 52
    fam = pd.Series([s.family for s in redone]).value_counts().to_dict()
    assert fam == {"bench": 35, "lane_bc": 8, "lane_step": 6, "lane_mechanisms": 2, "lane_few_shot": 1}
    for s in specs.values():
        if s.status != "redone":
            assert s.reason
        if s.family == "bench" and s.status == "redone":
            assert s.construction in MR.CONSTRUCTIONS and s.name in s.script_models
            assert importlib.util.find_spec(s.script) is not None
    assert {s.name for s in redone if s.device == "gpu"} == {"dense_autoencoder", "usad"}
    assert specs["cusum_strong_pair_residual"].construction == "contiguous_tail"
    assert specs["pca_node_two_stage"].threads == 2


def test_node_union_fills_missing_nodes_with_nan():
    M, names = MR._node_union([(np.ones((2, 1)), ["/b"]), (np.full((1, 2), 2.0), ["/a", "/b"])])
    assert names == ["/a", "/b"]
    assert np.isnan(M[0, 0]) and np.isnan(M[1, 0]) and M[2, 0] == 2.0 and M[0, 1] == 1.0


def _score_file(path, runs, roles, windows, scores, nodes=None, M=None, info=None):
    K = MR.SCORE_FILE_KEYS
    d = {K["run"]: np.array(runs), K["role"]: np.array(roles), K["window_id"]: np.array(windows),
         K["score"]: np.array(scores, float), K["info"]: json.dumps(info or {"model": "x"})}
    if nodes is not None:
        d[K["nodes"]] = np.array(nodes, dtype=str)
        d[K["node_score"]] = np.asarray(M, np.float32)
    np.savez_compressed(path, **d)
    return path


def test_read_scores_orders_rows_and_skips_the_block_baseline(tmp_path):
    f = _score_file(tmp_path / "s.npz", ["r1", "r1", "r1", "r2"], ["judged", "judged", "pool_baseline", "judged"],
                    [5, 4, 4, 7], [0.5, 0.4, 9.0, 0.7], nodes=["/n"], M=[[1], [2], [3], [4]])
    out = MR.read_scores(f)
    assert sorted(out) == ["r1", "r2"]
    assert np.array_equal(out["r1"].window_id, [4, 5]) and np.array_equal(out["r1"].score, [0.4, 0.5])
    assert out["r1"].node_names == ("/n",) and np.array_equal(out["r1"].node_score[:, 0], [2, 1])


def test_read_scores_keeps_the_run_order_of_the_launch(tmp_path):
    from ros2_anomaly.data import name_order
    rank = name_order.ranks("runs")
    first, second = sorted(rank, key=rank.get)[:2]
    f = _score_file(tmp_path / "o.npz", ["zz_added", second, first], ["judged"] * 3, [1, 1, 1], [3.0, 2.0, 1.0])
    assert list(MR.read_scores(f)) == [first, second, "zz_added"]       # the table first, a run it lacks after


def test_lane_cells_come_from_the_scheduler_plan_step_of_the_launch_plan():
    cell = {"id": "orc_x|tiago|scheduler|r0", "command": ["-c", "export WAVES_ROOT=/w SCHEDULER_CARDS=1; /py -m "
            "ros2_anomaly.orchestration.scheduler plan --wave single_launch_orc_x_tiago --stage launch --mode oat "
            "--dataset tiago --models a b && /py -m ros2_anomaly.orchestration.scheduler resume --wave w"]}
    variables, step = MR._scheduler_plan_step(cell)
    assert variables == {"WAVES_ROOT": "/w", "SCHEDULER_CARDS": "1"}
    assert step.startswith("plan --wave single_launch_orc_x_tiago") and MR._plan_models(cell) == ["a", "b"]
    with pytest.raises(ValueError):
        MR._scheduler_plan_step({"id": "c", "command": ["-c", "/py -m ros2_anomaly.bench.s_E5_mixture"]})


def test_merge_of_the_cell_files(tmp_path):
    a = _score_file(tmp_path / "a.npz", ["r1"], ["judged"], [1], [1.0], nodes=["/b"], M=[[1]])
    b = _score_file(tmp_path / "b.npz", ["r2"], ["judged"], [1], [2.0], nodes=["/a"], M=[[2]])
    f = MR._merge_cell_files([a, b], tmp_path / "m" / "m.npz")
    out = MR.read_scores(f)
    assert out["r1"].node_names == ("/a", "/b") and np.isnan(out["r1"].node_score[0, 0])
    c = _score_file(tmp_path / "c.npz", ["r1"], ["judged"], [2], [3.0], nodes=["/a"], M=[[3]])
    with pytest.raises(SystemExit):
        MR._merge_cell_files([a, c], tmp_path / "m" / "n.npz")


def test_only_the_reading_of_the_reference_session_is_cut(tmp_path):
    (tmp_path / "ds" / "P0" / "r").mkdir(parents=True)
    (tmp_path / "ds" / "P0" / "r" / "meta.json").write_text(json.dumps(
        {"baseline_session": "sessions/r__pre", "input_session": "sessions/r__test"}))
    seen = {}

    def load_aggregated(path, allow):
        return pd.DataFrame({"window_id": np.arange(40)})

    def matrices(ds, run, allow):
        meta = json.loads((I.DATASETS_DIR / ds / "P0" / run / "meta.json").read_text())
        seen["pre"] = len(I.load_aggregated(I.DATASETS_DIR / ds / meta["baseline_session"], allow))
        seen["test"] = len(I.load_aggregated(I.DATASETS_DIR / ds / meta["input_session"], allow))
        return None, None, 0, 0

    I = SimpleNamespace(DATASETS_DIR=tmp_path, load_aggregated=load_aggregated, matrices=matrices)
    MR._reference_matrices(I, "ds", "r", None, 24)
    assert seen == {"pre": 24, "test": 40}
    assert I.load_aggregated is load_aggregated


def test_the_broken_correlation_lane_puts_every_window_back_with_its_own_reference(tmp_path, monkeypatch):
    from ros2_anomaly.detectors.broken_correlation import eval_harness as H
    from ros2_anomaly.orchestration import worker as L
    run_dir = tmp_path / "P0" / "r"
    run_dir.mkdir(parents=True)
    (run_dir / "meta.json").write_text(json.dumps({"baseline_session": "sessions/r__pre",
                                                   "input_session": "sessions/r__test"}))

    def reader(path, allow=None, renormalize_window_ids=True):
        return pd.DataFrame({"window_id": np.arange(1, 70)})         # the test without its first window

    def prep(run_dir, model_name, model_kwargs=None, repo_root=None, metric_allowlist=None):
        meta = json.loads((Path(run_dir) / "meta.json").read_text())
        ref = H.load_aggregated(Path(repo_root) / meta["baseline_session"], metric_allowlist)
        w = np.arange(1, 70)
        return {"scores": np.full(len(w), float(ref["window_id"].min())), "window_ids": w}

    def nodes(p):
        return {"nodes": ["/n"], "matrix": np.asarray(p["scores"], float)[:, None] + 0.5}

    monkeypatch.setattr(H, "load_aggregated", reader)
    monkeypatch.setattr(H, "_prepare_run", prep)
    monkeypatch.setattr(L, "_safe_node_scores", nodes)
    counts = dict(runs=0, calls=0, calls_without_table=0)
    restore = MR._install_bc(24, False, tmp_path, counts)
    try:
        out = H._prepare_run(run_dir, "m", repo_root=tmp_path)
        node_out = L._safe_node_scores(out)
    finally:
        restore()
    assert H._prepare_run is prep and L._safe_node_scores is nodes
    expected = [max(MR.reference_of_row(int(w))[0], 1) for w in out["window_ids"]]   # window 0 is not read
    assert np.array_equal(out["scores"], expected)
    assert np.array_equal(node_out["matrix"][:, 0], np.asarray(expected) + 0.5)
    assert counts["calls"] == len({MR.reference_of_row(int(w)) for w in range(1, 70)}) and counts["runs"] == 1


def test_the_mechanisms_lanes_keep_the_rows_of_the_block_of_each_reference():
    df_t = pd.DataFrame({"window_id": np.repeat(np.arange(100, 170), 2), "node_name": ["/a", "/b"] * 70})
    M7 = SimpleNamespace(w0_of=lambda df: 100)

    def with_support(df_r):
        rel0 = int(df_r["window_id"].min()) - 100
        tab = pd.DataFrame({"node_name": df_t["node_name"], "window_id": df_t["window_id"],
                            "score": float(rel0)})
        return tab, "ok", {}

    counts = dict(runs=0, calls=0, calls_without_table=0)
    tab, outcomes, _ = MR._moving_table(with_support, M7, df_t, 24, False, counts)
    rel = tab["window_id"].to_numpy() - 100
    assert np.array_equal(tab["score"].to_numpy(), [MR.reference_of_row(int(w))[0] for w in rel])
    assert list(tab["window_id"]) == sorted(tab["window_id"]) and len(tab) == len(df_t)
    assert set(outcomes) == {"ok"}
