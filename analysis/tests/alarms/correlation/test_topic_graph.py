"""Topic-graph relations: regression on synthetic recordings (expected digests computed by the code that produced the
published numbers) and the behaviour of the pieces."""
import numpy as np
import pytest
from ros2_anomaly.detectors.broken_correlation import topic_graph as TG

# expected digests, computed by the code that produced the published numbers on the same synthetic data
EXPECTED = {
    "k": {
        "first_window_score": 0.8975025124788307,
        "relations": [
            "b3f14b6b859a42c2cef89dcbaf5a3eb2afbcf176bdd4439c1749bdeb9f2b6f0d",
            138
        ],
        "scales": [
            "dfb30316a799039b2cc90922280f61ce480b207c3cac01c12814c0e4bde2c6f8",
            138
        ],
        "scores": "5c31007488c78fb0349383c2718e5ce3f7c566d7d0b5d5e03f0814c5d7ea2ee8"
    },
    "k0": {
        "first_window_score": 0.8572038704709944,
        "relations": [
            "a2d2fe804daee03c94532a12a0f9c0db4a5b3c588765bd39c3dec689c745e8d6",
            138
        ],
        "scales": [
            "0de76c14fca80553374c31228ec5298d6ccf06f7aa9971203cb4a89589cf5658",
            138
        ],
        "scores": "4e8717f76c08cefac84cebe11b078fc1d16c904817f5887e29100d52ee6b7fad"
    },
    "k02": {
        "first_window_score": 1.0235190280238486,
        "relations": [
            "d99ff73f93785ac102228c7a965aa6d6df6149bb9be42ee74f17e5add3b4e4d7",
            138
        ],
        "scales": [
            "e4e5c9f36e3353b95d92c1df6900d9f3f8b133d95a71a880ba317300c070f9b1",
            138
        ],
        "scores": "f7c06726090adb7e47dee28aac4e7f8c3c78b56c82dbb66aa92aca3095e61a00"
    }
}


def recordings(data):
    return [TG.Recording(d["run"], d["machine"], d["windows"], d["nodes"], d["values"], d["topics"], d["fold"],
                         TG.training_windows(d["windows"], d["long_clean"], d["fault_start_s"]), metrics=TG.METRICS)
            for d in sorted(data, key=lambda d: d["run"])]


def relations_arrays(par, n):
    keys = sorted(par.items())
    names = np.array([f"{m}|{c}|{a}|{v[n]}" for (m, c, a), v in keys])
    vals = np.array([[float(x) for x in v[:n]] for _, v in keys], np.float64).reshape(len(keys), n)
    return [names, vals]


def relations_digest(par, n, digest):
    names, vals = relations_arrays(par, n)
    return digest([names, vals]), len(names)


@pytest.mark.parametrize("excluded", [(), (0,), (0, 2)])
def test_regression_on_synthetic_recordings(graph_data, excluded, sha, reference):
    recs = recordings(graph_data)
    edges = {r.run: r.edges(True) for r in recs}
    table = TG.sample_table(TG.training_samples(recs, edges))
    relations = TG.fit_relations(table, excluded)
    scales = TG.moving_scales(recs, edges, relations, excluded)
    arrays = []
    for r in recs:
        M, s = TG.score(r, edges[r.run], relations, scales)
        assert M.dtype == np.float32 and s.dtype == np.float64 and M.shape == (len(r.windows), len(r.nodes))
        arrays += [s, M]
    key = "k" + "".join(str(x) for x in excluded)
    expected = EXPECTED[key]
    # bit for bit on the reference machine, within the tolerance elsewhere (tests/conftest.py, `reference`)
    for part, values, n in (("relations", relations, 4), ("scales", scales, 2)):
        names_and_values = relations_arrays(values, n)
        assert len(names_and_values[0]) == expected[part][1]
        reference.arrays(f"topic_graph_{key}_{part}", names_and_values, sha, expected[part][0])
    reference.arrays(f"topic_graph_{key}_scores", arrays, sha, expected["scores"])
    reference.values(f"topic_graph_{key}_first_window_score", float(arrays[0][40]), expected["first_window_score"])


def test_canonical_name_drops_long_suffixes_only():
    assert TG.canonical_name("/transform_listener_impl_55d9b16a4b60") == "/transform_listener_impl_*"
    assert TG.canonical_name("/node_1234567") == "/node_*"
    assert TG.canonical_name("/node_12345") == "/node_12345"
    assert TG.canonical_name("/amcl") == "/amcl"


def test_training_windows():
    w = np.arange(10)
    assert TG.training_windows(w, None, None).sum() == 0
    assert list(np.flatnonzero(TG.training_windows(w, True, None))) == list(range(3, 10))
    assert list(np.flatnonzero(TG.training_windows(w, False, 60.0))) == [3, 4, 5]


def test_adjacency_skips_excluded_and_crowded_topics(graph_data):
    r = recordings(graph_data)[0]
    U, F = r.adjacency()
    j = r.index
    assert U[j["/sink_a"], j["/src"]] and U[j["/sink_c"], j["/src"]] and not U[j["/src"], j["/sink_a"]]
    assert F[j["/sink_a"], j["/sink_b"]] and not F[j["/sink_a"], j["/sink_c"]]
    assert not U[:, j["/extra_55d9b16a4b60"]].any() and not r.in_graph[j["/extra_55d9b16a4b60"]]
    crowded = TG.Recording(r.run, r.machine, r.windows, r.nodes, r.values,
                           [dict(name="/all", publishers=list(r.nodes), subscribers=list(r.nodes))], 0, r.training, TG.METRICS)
    U2, F2 = crowded.adjacency()
    assert not U2.any() and F2.sum() == len(r.nodes) * (len(r.nodes) - 1)


def test_completion_links_the_node_missing_from_the_graph(graph_data):
    r = recordings(graph_data)[0]
    C = r.completion(r.metric("take_count"), r.metric("pub_count"))
    assert C[r.index["/extra_55d9b16a4b60"], r.index["/src"]]


def test_level_edge_has_no_slope_and_degenerate_edge_is_none():
    rng = np.random.default_rng(0)
    y = rng.normal(0, 1, 200)
    a, b, sc, q = TG.fit_relation(None, y, "S7")
    assert b == 0.0 and sc >= TG.SCALE_FLOOR["S7"] and q > 0
    assert TG.fit_relation(np.ones(100), np.ones(100), "S3") is None


def test_moving_reference_uses_only_past_windows():
    w = np.arange(100)
    lo, hi = TG.reference_rows(w)
    assert (hi <= w).all() and lo[50] == 14 and hi[50] == 38 and lo[10] == 0 and hi[10] == 10
    y = np.random.default_rng(1).normal(0, 1, (100, 2))
    res, _ = TG.moving_residual(w, y, None, np.zeros(2))
    y2 = y.copy()
    y2[71:] = 1e6
    res2, _ = TG.moving_residual(w, y2, None, np.zeros(2))
    assert np.array_equal(res[:71], res2[:71], equal_nan=True)
