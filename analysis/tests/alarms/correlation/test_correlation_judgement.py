"""Frozen thresholds and measures at k of the correlation stage, on a tiny synthetic bench file. They need the
evaluation core (operating points, persistence, measures at k)."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("ros2_anomaly.evaluation.measures_at_k")
pytest.importorskip("ros2_anomaly.evaluation.operating_points")

from ros2_anomaly.reproduce import correlation as RC  # noqa: E402

POINTS = ("p1over6", "p1over3", "p1", "p6")


def bench(perfect=True, seed=3):
    """Five folds, one recording of each machine per fold with a fault of the class from window 150 to 180."""
    rng = np.random.default_rng(seed)
    recordings, views, rows = {}, {}, []
    for k in range(5):
        judged = []
        for m in ("tiago", "tiago_pro", "simulation"):
            run = f"{m}_{k}"
            w = np.arange(24, 240, dtype=np.int32)
            s = rng.normal(0, 1, len(w))
            fault = (w >= 150) & (w < 180)
            if perfect:
                s[fault] += 50
            t0, t1 = w * 10.0, (w + 1) * 10.0
            recordings[(k, run)] = dict(run=run, machine=m, fold=k, stride=1, window=w, t0=t0, t1=t1, score_rebased=s,
                                        long_clean=False, start_s=1500.0, end_s=1800.0, fault_class="broken_correlation",
                                        clean=t1 <= 1500.0)
            judged.append((k, run))
            rows.append(dict(repetition=0, run=run, event=True, **{f"caught_{p}": True for p in POINTS},
                             **{f"right_node_{p}": perfect for p in POINTS}))
        views[(0, k)] = dict(judged=judged, training=[])
    return dict(recordings=recordings, views=views), pd.DataFrame(rows)


def test_measures_at_k_of_a_perfect_and_of_a_blind_entry():
    b, j = bench(True)
    r = RC.entry_k_measures(b, j, "S", POINTS)
    assert r["transform"] == "S" and r["positives"] == 15 and r["right"] == 15 and r["AUF1_fold_valid"] == 5
    assert abs(r["AUF1_node"] - 100.0) < 1e-9 and abs(r["AUF1_fold_mean"] - 100.0) < 1e-9
    b, j = bench(False)
    r = RC.entry_k_measures(b, j, "CU", POINTS)
    assert r["transform"] in RC.K_TRANSFORMS and r["right"] == 0 and r["AUF1_node"] <= 0.0
    assert set(f"AUF1_raw_union_{t}" for t in RC.K_TRANSFORMS) <= set(r)


def test_frozen_thresholds_decrease_with_the_nominal_rate():
    b, _ = bench(True)
    th = RC.frozen_thresholds(b, "S")
    assert list(th) == ["tiago", "tiago_pro", "simulation"]
    for m, x in th.items():
        t = np.array(x["thresholds"])
        assert x["recordings"] == 5 and np.all(np.diff(t) <= 0) and np.isfinite(t[-1])
