"""Tests of the tables of the held-out sessions (ros2_anomaly.evaluation.held_out_tables) on synthetic judgements."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from ros2_anomaly.evaluation import held_out_tables as H
from ros2_anomaly.evaluation.area import MACHINES, harmonic_mean, log_area
from ros2_anomaly.evaluation.intervals import clopper_pearson
from ros2_anomaly.evaluation.operating_points import POINT_LABELS as POINTS


def _recording(machine, boot, run, event, hours, episodes, right=False, caught=False, delay=math.nan, repetition=0):
    row = dict(machine=machine, boot=boot, run=run, repetition=repetition, event=event, clean_hours=hours)
    for i, p in enumerate(POINTS):
        row[f"episodes_{p}"] = float(episodes[i])
        row[f"caught_{p}"] = caught if event else np.nan
        row[f"right_node_{p}"] = right if event else np.nan
        row[f"delay_{p}"] = delay if event else np.nan
    return row


def _table(shift=0, wrong=1):
    rows = []
    for m in MACHINES:
        for b in range(4):
            boot = f"boot_{b + 1}"
            rows.append(_recording(m, boot, f"{m}_{b}_clean", False, 1.0, (0, 0, 1 + shift, 3)))
            rows.append(_recording(m, boot, f"{m}_{b}_fault", True, 0.5, (0, 0, 0, 1), right=b >= wrong, caught=True, delay=10.0 * (b + 1)))
    return pd.DataFrame(rows)


def _groups():
    return {(m, f"boot_{b + 1}"): ("S" if b < 2 else "D") for m in MACHINES for b in range(4)}


def test_counts_areas_and_intervals_of_one_unit():
    T, PM, CF, boots, problems = H.tables([H.Unit("V1", "step", "entry", _table())], _groups(), resamples=200)
    assert problems == [] and CF.empty
    assert boots == {f"{g}_{m}": (2 if g != "union" else 4) for g in H.GROUPS for m in MACHINES}
    u = T[(T.id == "V1") & (T.group == "union")].iloc[0]
    assert u.faults == 12 and u.right_p1 == 9 and u.false_p1 == 12 and u.clean_hours == 18
    assert (u.cp_2_5, u.cp_97_5) == tuple(100 * x for x in clopper_pearson(9, 12))
    assert (u.garwood_2_5, u.garwood_97_5) == H.garwood(12, 18)
    # every machine: 4 false episodes in 6 clean hours at p1, 3 of 4 faults caught with the right node at every point
    a = log_area([0, 0, 4 / 6, 16 / 6], [0.75] * 4)
    assert u.area_tiago == pytest.approx(100 * a)
    assert u.area_machines_with_faults == pytest.approx(100 * harmonic_mean([a, a, a]))
    assert u.delay_median_s == 25.0 and u.delay_caught == 12
    s = T[(T.id == "V1") & (T.group == "S")].iloc[0]
    assert s.faults == 6 and s.right_p1 == 3                 # boot_1 is in S and its faults are caught on the wrong node
    assert len(PM) == 9 and set(PM.group) == set(H.GROUPS)


def test_garwood_of_the_held_out_tables():
    lo, hi = H.garwood(0, 2.0)
    assert lo == 0.0 and hi == pytest.approx(3.6888794541139363 / 2)
    lo, hi = H.garwood(3, 1.5)
    assert lo < 2 < hi


def test_the_entry_is_compared_with_the_rows_of_its_class_on_the_same_weights():
    v = H.Unit("V1", "step", "entry", _table())
    r = H.Unit("S1", "step", "simple", _table(shift=2, wrong=2))
    o = H.Unit("B1", "broken_correlation", "simple", _table())
    T, PM, CF, boots, problems = H.tables([v, r, o], _groups(), resamples=300)
    assert sorted(CF.row.unique()) == ["S1"] and sorted(CF.group) == sorted(H.GROUPS)
    c = CF[CF.group == "union"].iloc[0]
    assert c.difference > 0 and c.share_entry_above > 0.9 and c.ci_2_5 >= 0 and c.valid_resamples == 300
    assert (c.right_entry, c.right_row, c.faults) == (9, 6, 12) and c.diff_share_caught == 0.25
    # the same seed gives the same intervals
    T2, _, CF2, _, _ = H.tables([v, r, o], _groups(), resamples=300)
    pd.testing.assert_frame_equal(CF, CF2)
    # another seed changes them
    _, _, CF3, _, _ = H.tables([v, r, o], _groups(), resamples=300, seed=1)
    cols = ["ci_2_5", "ci_97_5", "share_entry_above", "diff_share_ci_2_5", "diff_share_ci_97_5"]
    assert not CF[cols].equals(CF3[cols])


def test_rows_of_boots_outside_the_road_are_dropped_and_reported():
    t = _table()
    t.loc[len(t)] = _recording("tiago", "boot_9", "x", False, 1.0, (0, 0, 5, 5))
    T, _, _, _, problems = H.tables([H.Unit("V1", "step", "entry", t)], _groups(), resamples=50)
    assert problems == ["V1: 1 rows of boots that are not on the road, dropped"]
    assert T[(T.group == "union")].false_p1.iloc[0] == 12


def test_a_machine_with_boots_and_no_fault_leaves_the_harmonic_over_all_machines_empty():
    t = _table()
    t = t[~((t.machine == "simulation") & t.event)]
    T, _, _, _, _ = H.tables([H.Unit("V1", "step", "entry", t)], _groups(), resamples=50)
    u = T[T.group == "union"].iloc[0]
    assert math.isnan(u.area) and not math.isnan(u.area_machines_with_faults)
    assert u.machines_with_faults == "tiago;tiago_pro"
