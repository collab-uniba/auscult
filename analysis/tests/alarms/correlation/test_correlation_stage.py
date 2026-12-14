"""The Broken Correlation stage of the reproduction: fold sets, the recordings table and a full run of the command line on
a tiny synthetic launch dataset."""
import json
import pickle

import numpy as np
import pandas as pd
import pytest
from ros2_anomaly.reproduce import correlation as RC


def test_fold_sets_and_jobs():
    sets = RC.fold_sets()
    assert len(sets) == 15 and sets[:5] == [(0,), (1,), (2,), (3,), (4,)] and sets[5] == (0, 1)
    assert RC.fold_sets_of(2, True) == [(2,), (0, 2), (1, 2), (2, 3), (2, 4)] and RC.fold_sets_of(2, False) == [(2,)]
    jobs = RC.learned_pairs_jobs()
    assert len(jobs) == 75 and ("tiago", (3, 1)) in jobs and ("simulation", (4,)) in jobs


def test_recordings_table_is_checked(tmp_path):
    f = tmp_path / "r.csv"
    pd.DataFrame([dict(run="a", machine="tiago", fold=0, role="judged", long_clean=True, fault_start_s=None)]).to_csv(f, index=False)
    with pytest.raises(SystemExit):
        RC.read_recordings(f)
    pd.DataFrame([dict(run="a", machine="robot_x", fold=0, role="development", long_clean=True, fault_start_s=None)]).to_csv(f, index=False)
    with pytest.raises(SystemExit):
        RC.read_recordings(f)


def _write_dataset(root, data):
    """One launch dataset per machine with the sessions and graphs of the synthetic recordings."""
    rows = []
    for d in data:
        sess = root / d["machine"] / "sessions" / f"{d['run']}__test"
        sess.mkdir(parents=True)
        recs = []
        for i, w in enumerate(d["windows"]):
            for j, n in enumerate(d["nodes"]):
                recs.append(dict(window_id=1000 + int(w), node_name=n, **{m: float(d["values"][i, j, k]) for k, m in
                                                                           enumerate(("take_count", "pub_count", "cb_count",
                                                                                      "cpu_pct_mean", "num_threads_mean",
                                                                                      "cb_mean_us", "cb_p95_us",
                                                                                      "take_lat_p95_us"))}))
        pd.DataFrame(recs).to_csv(sess / "aggregated_000.csv", index=False)
        graph = dict(topics=[dict(name=t["name"], publisher=[dict(node=x) for x in t["publishers"]],
                                  subscriber=[dict(node=x) for x in t["subscribers"]]) for t in d["topics"]])
        (sess / "graph.json").write_text(json.dumps(graph))
        rows.append(dict(run=d["run"], machine=d["machine"], fold=d["fold"], role="development", long_clean=d["long_clean"],
                         fault_start_s=d["fault_start_s"]))
    pd.DataFrame(rows).to_csv(root / "recordings.csv", index=False)


def test_topic_graph_command_line_end_to_end(tmp_path, make_graph_recordings):
    data = make_graph_recordings(n_windows=60)
    for d in data:
        d["fold"] = d["fold"] + 2 * (d["machine"] == "simulation")
    _write_dataset(tmp_path, data)
    ds = ",".join(f"{m}={tmp_path / m}" for m in ("tiago", "tiago_pro", "simulation"))
    assert RC.main(["topic-graph", "--datasets", ds, "--recordings", str(tmp_path / "recordings.csv"),
                    "--out", str(tmp_path / "out"), "--processes", "1"]) == 0
    with open(tmp_path / "out/topic_graph/scores.pkl", "rb") as fh:
        scores = pickle.load(fh)
    with open(tmp_path / "out/frozen/topic_graph_relations.pkl", "rb") as fh:
        frozen = pickle.load(fh)
    assert len(scores["window_score"]) == 9 * 5 and all(k[1] in scores["nodes"] for k in scores["window_score"])
    assert any(np.isfinite(s).any() for s in scores["window_score"].values()) and len(frozen) > 0
    with pytest.raises(SystemExit):
        RC.main(["topic-graph", "--datasets", ds, "--recordings", str(tmp_path / "recordings.csv"),
                 "--out", str(tmp_path / "out")])


def test_rebase_after_a_regime_change_and_culprit_ranks():
    w = np.arange(100)
    s = np.where(w >= 50, 10.0, 1.0)
    M = np.stack([s, s / 2], 1)
    s2, M2, rebased = RC.rebase_after_change(w, s, M, 44)
    assert rebased and np.all(s2[w >= 80] == 0.0) and np.all(s2[w < 80] == s[w < 80]) and np.all(M2[80:, 1] == 0.0)
    s3, _, rebased3 = RC.rebase_after_change(w, s, M, None)
    assert not rebased3 and np.array_equal(s3, s)
    ranks = RC.culprit_ranks(np.array([[3.0, 1.0, 2.0], [1.0, np.nan, 5.0], [np.nan, 1.0, 1.0]]), np.array([True, False, False]))
    assert ranks.dtype == np.float32 and ranks[0] == 1 and ranks[1] == 2 and np.isnan(ranks[2])


def test_bench_record_takes_the_rows_of_the_template():
    template = dict(run="r", fold=0, window=np.array([2, 3, 5], np.int32), clean=np.array([True, True, False]))
    windows = np.array([0, 1, 2, 3, 4, 5])
    node = np.array([[1, np.nan], [1, np.nan], [2, np.nan], [3, np.nan], [4, 9], [5, np.nan]], np.float32)
    r = RC.bench_record(template, windows, ["/a", "/b"], np.arange(6.0), node, None, {"/a"})
    assert list(r["score_raw"]) == [2.0, 3.0, 5.0] and r["nodes"] == ["/a"] and r["node_scores"].shape == (3, 1)
    assert list(r["rank_raw"]) == [1, 1, 1] and r["window"] is not template["window"]
    with pytest.raises(ValueError):
        RC.bench_record(dict(template, window=np.array([2, 9])), windows, ["/a", "/b"], np.arange(6.0), node, None, set())
