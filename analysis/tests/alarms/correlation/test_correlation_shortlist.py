"""The shortlist of the Broken Correlation on synthetic data: the pool with the new units, the shortlist and its nested
numbers, the inner judgements with nothing of the judged fold, the rotated recordings and the shams. The parity of the
whole stage with the code that produced the numbers of the paper is checked outside the tests, on the development boots."""
import gzip
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("ros2_anomaly.evaluation.nested")

from ros2_anomaly.alarms.bench import BenchData, read_bench_file  # noqa: E402
from ros2_anomaly.evaluation.nested import UnitPool  # noqa: E402
from ros2_anomaly.reproduce import correlation as RC  # noqa: E402

STEP_DATA = Path(__file__).resolve().parents[1] / "step" / "data"


@pytest.fixture(scope="module")
def bench_folder(tmp_path_factory):
    d = tmp_path_factory.mktemp("bench")
    (d / "scores").mkdir()
    (d / "scores" / "synthetic__moving24.pkl").write_bytes(gzip.decompress((STEP_DATA / "synthetic__moving24.pkl.gz").read_bytes()))
    (d / "boots.json").write_bytes((STEP_DATA / "boots.json").read_bytes())
    return d


def synthetic_entry():
    import dataclasses
    return dataclasses.replace(RC.class_entry("synthetic", "synthetic", "K36"), fault_class="step")


def counts(rate, catch, seed):
    """Tensors of one unit: two faults per machine and fold, catches growing with the false-alarm rate of the point."""
    rng = np.random.default_rng(seed)
    G = np.full((3, 5), 2.0)
    E = np.tile(np.array([0.5, 1.0, 3.0, 18.0]) * rate, (3, 5, 1)) * rng.uniform(0.8, 1.2, (3, 5, 1))
    O = np.full((3, 5, 4), 3.0)
    P = np.minimum(G[..., None], np.tile(np.array([0.5, 0.8, 1.2, 1.8]) * catch, (3, 5, 1)) * rng.uniform(0.7, 1.0, (3, 5, 1)))
    return P, G, E, O


def launch_pool():
    models = [f"model_{i}" for i in range(7)] + ["name_free_a", "name_free_b", "adapted_x"]
    rows, P, G, E, O = [], [], [], [], []
    for i, m in enumerate(models):
        for rule in ("S", "K36"):
            rows.append(dict(model=m, configuration=m, rule=rule, role="candidate" if i != 6 else "check"))
            p, g, e, o = counts(1.0 + 0.1 * i, 1.0 - 0.07 * i + (0.05 if rule == "S" else 0.0), seed=10 * i + len(rule))
            P.append(p), G.append(g), E.append(e), O.append(o)
    units = pd.DataFrame(rows)
    pool = UnitPool(units, np.stack(P), np.stack(G), np.stack(E), np.stack(O), (units.role == "candidate").to_numpy(),
                    units.model.str.startswith("name_free_").to_numpy(), np.zeros(len(units), bool), np.zeros(len(units), bool))
    return pool


def new_units():
    out = []
    for m, rule, catch, proto in (("adapted_x", "K23", 1.3, RC.PROTOCOL_MOVING), ("topic_graph_relations", "K36", 1.4, RC.PROTOCOL_NEW),
                                  ("learned_column_pairs", "S", 0.2, RC.PROTOCOL_NEW)):
        P, G, E, O = counts(1.0, catch, seed=len(m))
        out.append(dict(model=m, configuration=m, rule=rule, protocol=proto, P=P, G=G, E=E, O=O, strict=m))
    return out


def test_the_pool_and_the_shortlist():
    base = launch_pool()
    pool = RC.class_pool(base, new_units(), {"adapted_x"})
    u = pool.units
    assert "adapted_x" in set(u.model[pool.new]) and not ((u.model == "adapted_x") & ~pool.new).any()
    assert set(u.role[u.model.isin(["topic_graph_relations", "learned_column_pairs"])]) == {"candidate"}
    res = RC.class_shortlist(pool)
    L = RC.shortlist_rows(pool, res)
    assert list(L.place) == [1, 2, 3, 4, 5, RC.WITHOUT_NAMES_PLACE] and L.model.iloc[5].startswith("name_free_")
    assert set(L.model.iloc[:2]) == {"adapted_x", "topic_graph_relations"}      # the new units compete with the launch ones
    assert "model_6" not in set(L.model) and "learned_column_pairs" not in set(L.model)   # a check is never in the list
    loose = RC.nested_loose(pool, res)
    assert list(loose)[:3] == ["mean_of_five_reported", "mean_of_five_nested_fixed_models", "mean_of_five_nested_choice_of_five"]
    assert abs(loose["mean_of_five_reported"] - L.area.iloc[:5].mean()) < 1e-12
    N = RC.nested_per_model_rows(pool, res)
    assert set(N.model) == set(pool.model_names) and set(N.protocol) >= {RC.PROTOCOL_LAUNCH, RC.PROTOCOL_NEW}
    K = RC.rankings(pool, res)
    assert list(K[K.kind == "with names"].model.iloc[:5]) == list(L.model.iloc[:5])


def test_without_inner_judgements_the_strict_choice_is_the_loose_one(tmp_path):
    new = new_units()
    pool = RC.class_pool(launch_pool(), new, {"adapted_x"})
    res = RC.class_shortlist(pool)
    (tmp_path / "strict").mkdir()
    doc, PM = RC.nested_strict(pool, new, tmp_path / "strict")
    assert doc["units_with_strict_inner_judgements"] == 0 and doc["units_in_the_pool"] == len(pool.units)
    assert [p["nested"] for p in doc["places"]] == [p["nested"] for p in res["places"]]
    assert list(PM.nested) == [res["per_model"][RC._model_of(pool, u)]["nested"] for u in res["sel"]]


def test_inner_judgements_leave_out_the_judged_fold(bench_folder):
    entry = synthetic_entry()
    R = RC.strict_inner_table(entry, bench_folder, "synthetic")
    data = BenchData(entry, bench_folder)
    assert set(R.k) == set(range(5)) and set(R.unit) == {"synthetic"}
    for k in range(5):
        training, judged = data.view(0, k)
        rk = R[R.k == k]
        assert not (rk.fold == k).any()
        assert sorted(rk.run) == sorted(r.run for r in training)
        assert not set(rk.run) & {r.run for r in judged}


def test_rotated_recordings_keep_the_truth(bench_folder):
    doc = read_bench_file(bench_folder / "scores" / "synthetic__moving24.pkl")
    seed_of = lambda run: sum(map(ord, run))  # noqa: E731
    a, b = RC.rotated_bench_file(doc, 1, seed_of), RC.rotated_bench_file(doc, 1, seed_of)
    for key, d in doc["recordings"].items():
        x = a["recordings"][key]
        for f in ("window", "t0", "t1", "clean", "fault"):
            assert np.array_equal(np.asarray(x[f]), np.asarray(d[f]))
        s0 = np.asarray(d["score_rebased"], float)
        s1 = np.asarray(x["score_rebased"], float)
        step = next(k for k in range(1, len(s0)) if np.array_equal(np.roll(s0, k), s1, equal_nan=True))
        assert np.array_equal(np.roll(np.asarray(d["node_scores"]), step, axis=0), np.asarray(x["node_scores"]), equal_nan=True)
        assert np.array_equal(np.asarray(b["recordings"][key]["score_rebased"]), s1, equal_nan=True)


def test_shams_at_the_points_and_the_short_reasons():
    rows = []
    for rep in (0, 1):
        for sham in ("a", "b"):
            for p in ("p1over6", "p1over3", "p1", "p6"):
                rows.append(dict(repetition=rep, sham=sham, point=p, alarm_inside=(p == "p6") or (p == "p1" and sham == "a" and rep == 1)))
    n, text = RC.shams_at_points(pd.DataFrame(rows))
    assert n == 2 and text == "0/0/1/2"
    assert RC.short_reason("name-free lane").startswith("name-free lane:") and RC.short_reason("x" * 90) == "x" * 80
    assert RC.sham_points(None) == "" and RC.sham_points(pd.DataFrame()) == RC.NO_SHAM
