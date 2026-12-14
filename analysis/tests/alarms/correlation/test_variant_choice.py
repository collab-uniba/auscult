"""The choice among the variants inside the folds, on the synthetic bench file of the Step tests: the judgement of the
judged fold is the judgement of the bench, the inner criteria come from the judgements without the judged fold, ties go
to the first variant and are also drawn, and the criteria count as written. The parity with the code that produced the
numbers of the paper is checked outside the tests, on the development boots."""
import gzip
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ros2_anomaly.alarms.bench import FixedThresholds, judge
from ros2_anomaly.evaluation.operating_points import NOMINAL_RATES, POINT_LABELS
from ros2_anomaly.reproduce import correlation as RC
from ros2_anomaly.reproduce import variant_choice as V

STEP_DATA = Path(__file__).resolve().parents[1] / "step" / "data"


@pytest.fixture(scope="module")
def bench_folder(tmp_path_factory):
    """Two variants: the synthetic scores, and the same scores with the node ranks of the second half of every recording
    pushed down (fewer catches with the right node)."""
    d = tmp_path_factory.mktemp("variants")
    (d / "scores").mkdir()
    doc = pickle.loads(gzip.decompress((STEP_DATA / "synthetic__moving24.pkl.gz").read_bytes()))
    (d / "scores" / "variant_a__moving24.pkl").write_bytes(pickle.dumps(dict(doc, configuration="variant_a"), protocol=4))
    worse = pickle.loads(pickle.dumps(doc))
    for r in worse["recordings"].values():
        if r.get("rank_rebased") is not None:
            rk = np.asarray(r["rank_rebased"], float).copy()
            rk[len(rk) // 2:] = 50
            r["rank_rebased"] = rk
    (d / "scores" / "variant_b__moving24.pkl").write_bytes(pickle.dumps(dict(worse, configuration="variant_b"), protocol=4))
    (d / "boots.json").write_bytes((STEP_DATA / "boots.json").read_bytes())
    return d


@pytest.fixture
def step_class(monkeypatch):
    monkeypatch.setattr(V, "FAULT_CLASS", "step")


def test_the_judged_fold_is_judged_as_the_bench_does(bench_folder, step_class):
    entry = V.variant_entry("variant_a", "K36")
    out = V.judge_variant(entry, bench_folder)
    R = judge(FixedThresholds, entry, bench_folder, repetitions=[0]).per_recording
    for k in range(5):
        mine = pd.DataFrame(out[k]["rows"])
        theirs = R[R.fold == k].reset_index(drop=True)
        assert list(mine.run) == list(theirs.run)
        for c in [f"episodes_{p}" for p in POINT_LABELS] + ["clean_hours"]:
            assert np.array_equal(mine[c].to_numpy(float), theirs[c].to_numpy(float))


def test_the_inner_criteria_leave_out_the_judged_fold(bench_folder, step_class):
    entry = V.variant_entry("variant_a", "K36")
    out = V.judge_variant(entry, bench_folder)
    inner = RC.strict_inner_table(entry, bench_folder, "variant_a")
    for k in range(5):
        Ri = inner[(inner.k == k) & (inner.repetition == 0)]
        assert not (Ri.fold == k).any()
        n = V.machine_numbers(Ri)
        assert out[k]["area"] == (n["area"] if np.isfinite(n["area"]) else 0.0)
        assert out[k]["clean_rate"] == V.clean_rate(Ri)


def test_machine_numbers_and_clean_rate_by_hand():
    rows = []
    for m in ("tiago", "tiago_pro"):
        for i in range(2):
            r = dict(machine=m, repetition=0, event=i == 0, clean_hours=1.0)
            for j, p in enumerate(POINT_LABELS):
                r[f"episodes_{p}"] = float(NOMINAL_RATES[j])
                r[f"right_node_{p}"] = i == 0
            rows.append(r)
    R = pd.DataFrame(rows)
    n = V.machine_numbers(R)
    # the nominal rate at every point, every fault caught: area 100; the realised episodes at 1/6 per hour (one third in
    # two hours) count as 0.5, a distance log(1.5) on one point of four, on both machines
    assert n["area_tiago"] == pytest.approx(100.0) and n["area"] == pytest.approx(100.0)
    assert n["right_node_p1_tiago"] == 1.0 and n["false_alarms_per_hour_p1_tiago"] == pytest.approx(1.0)
    assert V.clean_rate(R) == pytest.approx(-np.log(1.5) / 4, abs=1e-12)


def test_ties_go_to_the_first_variant_and_are_drawn():
    def unit(right, fold):
        return [dict(machine=m, repetition=0, fold=fold, event=True, clean_hours=1.0,
                     **{f"episodes_{p}": 0.0 for p in POINT_LABELS}, **{f"right_node_{p}": right for p in POINT_LABELS})
                for m in ("tiago", "tiago_pro", "simulation")]
    variants = [("first", "S"), ("second", "S")]
    results = {v: {k: dict(area=1.0, arithmetic_mean=1.0, clean_rate=0.0, rows=unit(v[0] == "first", k)) for k in range(5)} for v in variants}
    T, C = V.choose(variants, results)
    assert set(C.choice) == {"first:S"} and set(C.ties) == {2}
    t = T.set_index("criterion")
    assert t.loc["area", "area"] == 100.0
    # no false alarm: the area is the share of the faults caught with the right node, which is the share of the folds
    # where the first variant is drawn; over the 32 combinations, one half
    assert t.loc["area", "tie_combinations"] == 32 and t.loc["area", "area_ties_at_random"] == pytest.approx(50.0, abs=0.01)
    assert t.loc["alone second:S", "area"] == 0.0
    assert json.loads(C["values"].iloc[0]) == {"first:S": 1.0, "second:S": 1.0}


def test_the_stage_writes_its_two_tables(bench_folder, tmp_path, monkeypatch, step_class):
    monkeypatch.setitem(V.VARIANTS, "learned_column_pairs", (("variant_a", "K36"), ("variant_b", "K36")))
    assert V.main(["--data", str(bench_folder), "--model", "learned_column_pairs", "--out", str(tmp_path), "--processes", "2"]) == 0
    T = pd.read_csv(tmp_path / "learned_column_pairs.csv").set_index("criterion")
    C = pd.read_csv(tmp_path / "learned_column_pairs_choices.csv")
    assert list(T.index) == ["area", "arithmetic_mean", "clean_rate", "alone variant_a:K36", "alone variant_b:K36"]
    assert len(C) == 15 and set(C.criterion) == set(V.CRITERIA)
    assert T.loc["alone variant_a:K36", "area"] >= T.loc["alone variant_b:K36", "area"]
    with pytest.raises(SystemExit):
        V.main(["--data", str(bench_folder), "--model", "learned_column_pairs", "--out", str(tmp_path)])
