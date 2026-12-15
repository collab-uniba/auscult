"""The variants of the two Broken Correlation detectors: the adopted variant gives the scores of the adopted detector,
every variant scores every recording, and the pieces that only the variants use behave as described."""
import numpy as np
import pytest
from ros2_anomaly.detectors.broken_correlation import learned_pairs as LP
from ros2_anomaly.detectors.broken_correlation import topic_graph as TG


# expected digests of the scores of every variant, computed by the code that produced the published numbers on the same
# synthetic data (topic graph: the model without fold 0 on every recording; pairs: without fold 0 on the recordings of fold 0)
EXPECTED = {
    "topic_graph_population": "5e96b37cf7814bf204965c0f5b1193d03008122989aedc4cc393d97cc23be1d0",
    "topic_graph_population_median6": "d91ef76a5866ef942ce50a82c962033ae1a05002e1402123a883c007219f3977",
    "topic_graph_moving_level": "4cb67f0c2ef67139b0d11b9f85ea0b7fc701f954e465e24717ceb99dc2819448",
    "topic_graph_links_only": "e5d3d9df19a190b690863288e574849b9076898b3d665bab6a7d1fff6e60cffd",
    "topic_graph_inside_nodes_only": "61bf3d7c799580e08aaced265e110eacd8e97423c8332c88895d05efcae1d89a",
    "topic_graph_population_completed": "ea44df9d9b9dc8f2f556dda25c55b66849fca33c0dd401b99f6f7ecc1f3f2645",
    "topic_graph_moving": "a88be03c1d043839d4682dc58fad9f04d8338dba09ab14980f5b3d6f4a2cdbbb",
    "topic_graph_relations": "4e8717f76c08cefac84cebe11b078fc1d16c904817f5887e29100d52ee6b7fad",
    "topic_graph_moving_median6": "f1bf134fb10f3f570c7f00dbac3adb4c3aee004fc5fb44ba9161617cd1ccce00",
    "topic_graph_population_start_screen": "5e96b37cf7814bf204965c0f5b1193d03008122989aedc4cc393d97cc23be1d0",
    "topic_graph_links_only_moving": "44dee05755c8a5e0a2eb168c196fec238c2e62a29f8723d873faa6a630067ccf",
    "topic_graph_links_only_moving_completed": "c0b2e9a5bf5b06d13063d8c642840333cbf61975165dd3c3125e16d12ac77837",
    "learned_column_pairs_population_tiago": "fc9e27756eac0b78096efc4cd0cab1e174d67ed2abd06c5d27509b62038a1339",
    "learned_column_pairs_population_no_memory_tiago": "cbda06b85f6a397ce028dbf4b5be5827892c85e692c5404facbc1e8ca774ef73",
    "learned_column_pairs_population_long_memory_tiago": "8d73ba3ce4c73f216599aba5e6469b2c5057702347d505e68ca7d44c70d865dc",
    "learned_column_pairs_start_centre_tiago": "9664c895883f0f0e60dde54efb81dfc812e0d009d171167cc2a5d6e29f596690",
    "learned_column_pairs_peer_prediction_tiago": "0a2a796d63d0aa25b3c04cdeed477f2b4834911ebc696ab1ef4f9bda7c67b6b5",
    "column_univariate_population_tiago": "e554d24cd3e087056f72da2f44047cd72ba5d50f9fd64e686089c3d26f656965",
    "column_univariate_start_centre_tiago": "326183bee792cf20df727aa65f458398fb90c5f34276699bfce48ee1daf4f848",
    "column_univariate_recent_centre_tiago": "c24374590c7825b15be0dec372a88a52eaf337a3c5f2cb6bc2bac25e2b46a695",
    "learned_column_pairs_population_simulation": "df3193e4979a438a67c5b63aa6e0b29e1f336a1d444c3fc13e5e46fe36c5768c",
    "learned_column_pairs_population_no_memory_simulation": "8ed92f17dbedb7fe4cede060bb0848da0e8092c1a40b25f28f2c60393b065696",
    "learned_column_pairs_population_long_memory_simulation": "8265e9a28c3248717f4b60149bcb04851e99ee39c4f7dc3df6c72ff77fdf0fb8",
    "learned_column_pairs_start_centre_simulation": "58e74aa9ddbb8275b1bd9cfd0f94b8218787796ee00f72ed8c12a148f9ce5dfa",
    "learned_column_pairs_peer_prediction_simulation": "d6d260c7cb777c0b70b61a3559a329497192e83c5c5862cb0e1dca3041f01975",
    "column_univariate_population_simulation": "05ed34d6b5ceea7dcfeeb7f7f3292a5e0c2f53074acd6ed60613be4c2affe115",
    "column_univariate_start_centre_simulation": "815d9a32643ed3ba79c9af8f25475060fba9b895a8918535e2f5b3ec5a340f72",
    "column_univariate_recent_centre_simulation": "bc2187a3b97a645cd8815a3b734535b74ca30ec4f51bf364fa6ec9cd32b38c23",
}


def graph_recordings(data):
    return [TG.Recording(d["run"], d["machine"], d["windows"], d["nodes"], d["values"], d["topics"], d["fold"],
                         TG.training_windows(d["windows"], d["long_clean"], d["fault_start_s"]), metrics=TG.METRICS)
            for d in sorted(data, key=lambda d: d["run"])]


def bit_equal(a, b):
    a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a.view(np.uint8), b.view(np.uint8))


@pytest.fixture
def fitted_graph(graph_data):
    recs = graph_recordings(graph_data)
    out = {}
    for completed in (False, True):
        edges = {r.run: r.edges(completed) for r in recs}
        table = TG.sample_table(TG.training_samples(recs, edges))
        relations = TG.fit_relations(table, (0,))
        out[completed] = (edges, relations, TG.moving_scales(recs, edges, relations, (0,)))
    return recs, out


def test_twelve_topic_graph_variants_with_the_adopted_one():
    assert len(TG.VARIANTS) == 12 and TG.VARIANTS[TG.ADOPTED] == TG.Variant()
    with pytest.raises(ValueError):
        TG.Variant(reference="elsewhere")


def test_the_adopted_topic_graph_variant_is_the_adopted_detector(fitted_graph):
    recs, fit = fitted_graph
    edges, relations, scales = fit[True]
    for r in recs:
        M, s = TG.score(r, edges[r.run], relations, scales)
        Mv, sv = TG.variant_score(r, edges[r.run], relations, scales, TG.VARIANTS[TG.ADOPTED])
        assert bit_equal(M, Mv) and bit_equal(s, sv)


@pytest.mark.parametrize("name", sorted(TG.VARIANTS))
def test_every_topic_graph_variant_scores_every_recording(fitted_graph, name):
    recs, fit = fitted_graph
    v = TG.VARIANTS[name]
    edges, relations, scales = fit[v.completed]
    for r in recs:
        M, s = TG.variant_score(r, edges[r.run], relations, scales, v)
        assert M.dtype == np.float32 and s.dtype == np.float64 and M.shape == (len(r.windows), len(r.nodes))
        assert np.isfinite(s[40:]).any()


def test_edge_subsets_score_no_more_than_all_edges(fitted_graph):
    recs, fit = fitted_graph
    edges, relations, scales = fit[False]
    r = recs[0]
    _, s_all = TG.variant_score(r, edges[r.run], relations, scales, TG.VARIANTS["topic_graph_population"])
    for name in ("topic_graph_links_only", "topic_graph_inside_nodes_only"):
        _, s = TG.variant_score(r, edges[r.run], relations, scales, TG.VARIANTS[name])
        ok = np.isfinite(s)
        assert np.all(s[ok] <= s_all[ok])


def test_edge_memory_is_a_causal_median():
    s = np.array([[1.0], [5.0], [3.0], [np.nan], [10.0]])
    m = TG.edge_memory(s, 3)
    assert m[:, 0].tolist() == [1.0, 3.0, 3.0, 4.0, 6.5]


def test_start_screen_drops_the_edges_high_at_the_start():
    w = np.arange(40)
    s = np.full((40, 2), 1.0)
    s[:, 1] = 4.0
    out = TG.start_screen(w, {"S1": s})["S1"]
    assert np.all(out[:, 0] == 1.0) and np.all(np.isnan(out[:, 1]))


def test_nine_learned_pairs_variants_with_the_adopted_one():
    assert len(LP.VARIANTS) == 9 and LP.VARIANTS[LP.ADOPTED] == LP.Variant()
    with pytest.raises(ValueError):
        LP.Variant(memory="forever")


@pytest.fixture
def fitted_pairs(cubes):
    machine_of = {r: c["machine"] for r, c in cubes.items()}
    fold = {r: c["fold"] for r, c in cubes.items()}
    training = [r for r in sorted(machine_of) if fold[r] != 0]
    to_score = sorted(r for r in machine_of if machine_of[r] == "tiago" and fold[r] == 0)
    useful = {s for r in to_score for s in cubes[r]["stable"].tolist()}
    evidences = sorted({v.evidence for v in LP.VARIANTS.values()})
    model = LP.LearnedPairs("tiago", evidences=evidences).fit(training, machine_of, cubes, nodes_to_score=useful)
    adopted = LP.LearnedPairs("tiago").fit(training, machine_of, cubes, nodes_to_score=useful)
    return cubes, to_score, model, adopted


def test_the_adopted_pairs_variant_is_the_adopted_detector(fitted_pairs):
    cubes, to_score, model, adopted = fitted_pairs
    for r in to_score:
        s, M = adopted.score(cubes[r])
        sv, Mv = model.variant_scores(cubes[r], [LP.ADOPTED])[LP.ADOPTED]
        assert bit_equal(np.asarray(s, np.float64), np.asarray(sv, np.float64)) and bit_equal(M, Mv)


def test_every_pairs_variant_scores_every_recording(fitted_pairs):
    cubes, to_score, model, _ = fitted_pairs
    for r in to_score:
        out = model.variant_scores(cubes[r], list(LP.VARIANTS))
        assert set(out) == set(LP.VARIANTS)
        for name, (s, M) in out.items():
            assert M.shape == (len(cubes[r]["windows"]), len(cubes[r]["names"])), name
            assert np.isfinite(s[30:]).any(), name


def test_calibrated_variants_have_node_percentiles_at_least_one(fitted_pairs):
    _, _, model, adopted = fitted_pairs
    assert set(model.node_quantiles) == set(LP.CALIBRATED)
    assert all(q >= LP.MIN_QUANTILE for v in model.node_quantiles.values() for q in v.values())
    assert not hasattr(adopted, "node_quantiles")


def test_a_variant_needs_its_evidence(fitted_pairs):
    cubes, to_score, _, adopted = fitted_pairs
    with pytest.raises(ValueError):
        adopted.variant_scores(cubes[to_score[0]], ["learned_column_pairs_population"])


def test_moving_mean_needs_half_of_the_rows():
    M = np.array([[1.0], [np.nan], [np.nan], [3.0]])
    out = LP.moving_mean(M, 2)
    assert out[0, 0] == 1.0 and np.isnan(out[2, 0]) and out[3, 0] == 3.0


def test_regression_of_the_topic_graph_variants(graph_data, sha, reference):
    recs = graph_recordings(graph_data)
    fit = {}
    for completed in (False, True):
        edges = {r.run: r.edges(completed) for r in recs}
        relations = TG.fit_relations(TG.sample_table(TG.training_samples(recs, edges)), (0,))
        fit[completed] = (edges, relations, TG.moving_scales(recs, edges, relations, (0,)))
    for name, v in TG.VARIANTS.items():
        edges, relations, scales = fit[v.completed]
        arrays = []
        for r in recs:
            M, s = TG.variant_score(r, edges[r.run], relations, scales, v)
            arrays += [s, M]
        reference.arrays(f"topic_graph_variant_{name}", arrays, sha, EXPECTED[name])


@pytest.mark.parametrize("machine", ["tiago", "simulation"])
def test_regression_of_the_learned_pairs_variants(cubes, machine, same_as_reference):
    machine_of = {r: c["machine"] for r, c in cubes.items()}
    fold = {r: c["fold"] for r, c in cubes.items()}
    training = [r for r in sorted(machine_of) if fold[r] != 0]
    to_score = sorted(r for r in machine_of if machine_of[r] == machine and fold[r] == 0)
    useful = {s for r in to_score for s in cubes[r]["stable"].tolist()}
    names = [n for n in LP.VARIANTS if n != LP.ADOPTED]
    model = LP.LearnedPairs(machine, evidences=sorted({LP.VARIANTS[n].evidence for n in names})).fit(
        training, machine_of, cubes, nodes_to_score=useful)
    arrays = {n: [] for n in names}
    for r in to_score:
        for n, (s, M) in model.variant_scores(cubes[r], names).items():
            arrays[n] += [np.asarray(s, np.float64), np.asarray(M, np.float32)]
    for n in names:
        same_as_reference(f"{n}_{machine}.variant", arrays[n], EXPECTED[f"{n}_{machine}"])
