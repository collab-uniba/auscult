"""The bench: the judgement of an entry over the five folds and on the shams, against the expected outputs."""
import io

import pandas as pd
import pytest

from ros2_anomaly.alarms.bench import Entry, FixedThresholds, judge, judge_shams, read_bench_file
from ros2_anomaly.reproduce.step import CSV_FLOAT, from_file_columns



def entry(rule):
    return Entry(name=f"synthetic@moving24.{rule}", fault_class="step", configuration="synthetic", rule=rule, reference="moving24")


@pytest.mark.parametrize("rule", ["S", "K36", "CU"])
def test_judge_with_fixed_thresholds(bench_folder, expected, rule):
    res = judge(FixedThresholds, entry(rule), bench_folder)
    out = res.per_recording.to_csv(index=False, float_format=CSV_FLOAT)
    want = pd.read_csv(io.StringIO(expected(f"synthetic@moving24.{rule}__fixed_thresholds", "not_counted.csv")), dtype=str,
                       keep_default_na=False).drop(columns="procedure")
    want = from_file_columns(want).to_csv(index=False)
    got = pd.read_csv(io.StringIO(out), dtype=str, keep_default_na=False).to_csv(index=False)
    assert got == want
    assert set(res.per_machine.machine) == {"tiago", "tiago_pro", "simulation"}


def test_judge_shams_with_fixed_thresholds(bench_folder, expected):
    got = judge_shams(FixedThresholds, entry("K36"), bench_folder)
    want = pd.read_csv(io.StringIO(expected("synthetic@moving24.K36__fixed_thresholds", "shams.csv")))
    want = want[want.reading == "not_counted"].reset_index(drop=True)
    assert len(got) == len(want) == 3 * 4
    for c in ("entry", "repetition", "fold", "machine", "sham", "point", "alarm_inside", "culprit_right", "prologue_episodes",
              "prologue_hours"):
        assert list(got[c]) == list(want[c]), c


def test_bench_file_keys(bench_folder):
    doc = read_bench_file(bench_folder / "scores" / "synthetic__moving24.pkl")
    assert {"configuration", "reference", "repetitions", "machines", "meta", "recordings", "views", "regime_changes"} <= set(doc)
    rec = next(iter(doc["recordings"].values()))
    for k in ("run", "role", "machine", "fold", "boot", "window", "t0", "t1", "score_raw", "score_rebased", "clean", "fault",
              "nodes", "node_scores", "rank_rebased"):
        assert k in rec


def test_random_check(bench_folder):
    import zlib

    import numpy as np

    from ros2_anomaly.alarms.bench import random_check_recordings
    from ros2_anomaly.data import name_order

    doc = read_bench_file(bench_folder / "scores" / "synthetic__moving24.pkl")
    base = {d["run"]: d for d in doc["recordings"].values()}
    first = sorted(base)[0]
    seeds = {first: 12345}
    seed_of = lambda run: seeds[run] if run in seeds else zlib.crc32(run.encode())  # noqa: E731
    bench = random_check_recordings(base, seed_of=seed_of)
    again = random_check_recordings(base, seed_of=seed_of)
    detectors = random_check_recordings(base, seed_of=seed_of, form="as_the_detectors")
    assert set(bench) == {(s, r) for s in (0, 1, 2, 3) for r in base}
    for key, d in bench.items():
        t = base[key[1]]
        assert np.array_equal(d["score_raw"], again[key]["score_raw"])
        assert d["attribution"] == ("node" if t["node_scores"] is not None else "not_attributed")
        if t["node_scores"] is not None:
            assert np.array_equal(np.isfinite(d["node_scores"]), np.isfinite(t["node_scores"]))
            m = detectors[key]["node_scores"]
            best = np.where(np.isfinite(m), m, -np.inf).max(1)
            assert np.array_equal(detectors[key]["score_rebased"], np.where(np.isfinite(best), best, np.nan), equal_nan=True)
    rng = np.random.default_rng([20261126, 0, 0, 12345])
    assert np.array_equal(bench[(0, first)]["score_raw"], rng.standard_normal(len(base[first]["window"])))
    # by default: the seed of the public table for a run of the work, the CRC-32 of the name for any other run
    work_run, work_seed = sorted(name_order.run_seeds().items())[0]
    default = random_check_recordings({work_run: base[first], first: base[first]}, seeds=(0,))
    n = len(base[first]["window"])
    assert np.array_equal(default[(0, work_run)]["score_raw"], np.random.default_rng([20261126, 0, 0, work_seed]).standard_normal(n))
    assert np.array_equal(default[(0, first)]["score_raw"],
                          np.random.default_rng([20261126, 0, 0, zlib.crc32(first.encode())]).standard_normal(n))
