"""Tests of the Theil-Sen cells outside the development boots (ros2_anomaly.reproduce.held_out_drift) on synthetic inputs."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ros2_anomaly.reproduce import held_out_drift as HD


def _recording(machine, run_type, n=40, start=200.0, near=500.0, clean_until=15):
    w = np.arange(1, n + 1)
    return dict(window=w, t1=(w + 1) * 10.0, clean=w <= clean_until, machine=machine, long_clean=False, run_type=run_type,
                start_s=start, near_death_s=near)


def test_objects_of_a_saturation_and_of_the_clean_rows():
    recs = {"a": _recording("tiago", "saturate_cpu"), "b": _recording("tiago", "cpu_creep")}
    x = np.arange(40, dtype=float)
    og = HD.objects(recs, lambda run: [(0, x)], {0: {"a"}})
    neg = og[og.is_fault == 0]
    assert list(neg.score) == [11.0, 11.0]                     # one block of 12 clean rows per run
    pos = og[og.is_fault == 1].iloc[0]
    # windows with 200 < t1 <= 500 - 600: none, so the positive is the lowest score
    assert pos.score == -1e300 and pos.true_positive == 1
    recs["a"]["near_death_s"] = 1000.0                          # t1 in (200, 400]: windows 20-39, the last 12 from 28
    og = HD.objects(recs, lambda run: [(0, x)], {})
    assert og[og.is_fault == 1].iloc[0].score == 38.0


def test_signed_and_measures_mean():
    assert HD.signed(-3.6) == "-4" and HD.signed(2.5) == "3"
    m = HD.mean_over_machines({"tiago": dict(AUF1_node=10.0, AUP_node=20.0, AUR_node=30.0, AUF1_order=1.0, AUP_order=1.0, AUR_order=1.0,
                                             positives=2.0, positives_right_node=1.0, negatives=5.0),
                               "simulation": dict(AUF1_node=float("nan"), AUP_node=float("nan"), AUR_node=float("nan"), AUF1_order=1.0,
                                                  AUP_order=1.0, AUR_order=1.0, positives=0.0, positives_right_node=0.0, negatives=4.0)})
    assert m["AUF1_node"] == 10.0 and m["machines_with_measure"] == 1 and m["negatives"] == 9.0
