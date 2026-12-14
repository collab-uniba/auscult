"""Tests of the held-out sessions as one set (ros2_anomaly.reproduce.held_out_union) on synthetic inputs."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from ros2_anomaly.evaluation.area import MACHINES, harmonic_mean, log_area
from ros2_anomaly.evaluation.operating_points import POINT_LABELS as POINTS
from ros2_anomaly.reproduce import held_out_union as HU


def test_number_formats_of_the_paper():
    assert HU.r0(2.5) == 3 and HU.r0(2.4999) == 2 and HU.r0(-0.5) == 0
    assert HU.mk(float("nan")) == "--" and HU.mk(-0.2) == "0$^{\\ast}$" and HU.mk(83.5) == "84"
    assert HU.count_text(11.0) == "11" and HU.count_text(6.75) == "6.75"
    assert HU.num(3.0) == "3" and HU.num(0.5) == "0.5" and HU.num(2.125) == "2.12" and HU.num(8.55) == "8.55"


def test_sessions_of_the_union():
    boots = {f"{g}_{m}": n for g in ("S", "D", "union") for m, n in zip(MACHINES, (6, 6, 4) if g == "S" else ((2, 0, 2) if g == "D" else (8, 6, 6)))}
    m = dict((n, v) for n, v, _ in HU.sessions(boots))
    assert m == {"hpuSessionsPro": "6", "hpuSessionsTiago": "8", "hpuSessionsSim": "6", "hpuSessions": "20"}


def _catches():
    rows = []
    for i, (caught, rank, node, nodes) in enumerate([(True, 1, 1, 1), (True, 1, 2, 4), (True, 2, 1, 1), (False, None, None, 3), (True, 1, 1, 3)]):
        for p in POINTS:
            rows.append(dict(point=p, repetition=0, group="S" if i < 3 else "D", machine="tiago", caught=caught, culprit_rank=rank,
                             injected_node_rank=node, nodes_in_process=nodes, right_within_five=caught and rank is not None and rank <= 5,
                             injected_node_first=node == 1, live_nodes=10, live_culprits=nodes, random_within_five=0.5, random_node_first=0.1))
    return pd.DataFrame(rows)


def test_which_node_row_of_the_held_out_sessions():
    w = HU.which_node_row(_catches(), 5.0)
    assert w == dict(Faults="5", Caught="3", First="3", AloneCaught="1", AloneFirst="2", SharedCaught="2", SharedFirst="1")


def test_first_node_counts_by_set():
    c = HU.first_node_counts(_catches()).set_index(["set", "point"])
    both = c.loc[("both", "p1")]
    assert (both.caught, both.caught_any_node, both.k1_process, both.k1_node) == (4, 4, 3, 3)
    assert c.loc[("S", "p1")].k1_process == 2 and c.loc[("D", "p1")].k1_process == 1
    assert both.random_k1_process == pytest.approx(0.1 + 0.4 + 0.1 + 0.3)


def test_the_extended_entries_add_the_groups_point_by_point(tmp_path):
    class I:
        pass
    I.extended_catches = pd.DataFrame([dict(entry_number=7, group=g, machine=m, faults=2.0, **{f"right_{p}": 1.0 + (p == "p6") for p in POINTS})
                                       for g in ("S", "D") for m in MACHINES])
    I.extended_false = pd.DataFrame([dict(entry_number=7, group=g, machine=m, repetition=r, point=p, episodes=1.0 + r, hours=2.0)
                                     for g in ("S", "D") for m in MACHINES for r in (0, 1) for p in POINTS])
    I.k_extended = pd.DataFrame(columns=["entry_number", "group", "machine", "AUF1_node", "AUP_node", "AUR_node"])
    d = HU.extended_cells(I, 7, "U")
    assert d["faults"] == 12 and d["right"] == 6 and d["false"] == pytest.approx(3 * 3.0) and d["hours"] == 12
    a = 100 * log_area([0.75] * 4, [0.5, 0.5, 0.5, 1.0])
    assert d["areas"]["tiago"] == pytest.approx(a) and d["area"] == pytest.approx(harmonic_mean([a, a, a]))
    s = HU.extended_cells(I, 7, "S")
    assert s["faults"] == 6 and math.isnan(s["AUF1"])
    I.extended_false = pd.concat([I.extended_false, I.extended_false.iloc[:1]])
    with pytest.raises(ValueError):
        HU.extended_cells(I, 7, "U")


def test_the_tables_stage_from_a_specification(tmp_path):
    rows = []
    for m in MACHINES:
        for b in (1, 2):
            for proc in ("gate_and_scale", "fixed_thresholds"):
                r = dict(procedure=proc, entry="e1", machine=m, boot=f"boot_{b}", run=f"{m}_{b}", repetition=0, event=True, clean_hours=1.0)
                for p in POINTS:
                    r.update({f"false_episodes_{p}": 1.0, f"caught_{p}": True, f"right_node_{p}": b == 1, f"delay_{p}": 5.0})
                rows.append(r)
    f = tmp_path / "per_recording.csv.gz"
    pd.DataFrame(rows).to_csv(f, index=False)
    runs = {f"{m}_{b}": [f"boot_{b}", m, "S" if b == 1 else "D"] for m in MACHINES for b in (1, 2)}
    (tmp_path / "runs.json").write_text(__import__("json").dumps(runs))
    spec = {"units": [{"id": "step_1", "fault_class": "step", "role": "entry", "file": str(f), "where": {"procedure": "gate_and_scale"}},
                      {"id": "simple_step", "fault_class": "step", "role": "simple", "file": str(f), "where": {"procedure": "fixed_thresholds"}}]}
    (tmp_path / "units.json").write_text(__import__("json").dumps(spec))
    assert HU.main(["tables", "--runs", str(tmp_path / "runs.json"), "--units", str(tmp_path / "units.json"), "--out", str(tmp_path / "t")]) == 0
    T = pd.read_csv(tmp_path / "t/rows.csv")
    u = T[(T.id == "step_1") & (T.group == "union")].iloc[0]
    assert (u.faults, u.right_p1, u.false_p1) == (6, 3, 6)
    assert len(pd.read_csv(tmp_path / "t/comparisons.csv")) == 3
    with pytest.raises(ValueError):
        HU.read_units({"units": [dict(spec["units"][0], where={"procedure": "betting"})]})
    with pytest.raises(ValueError):
        HU.groups_of_road({"a": ["boot_1", "tiago", "S"], "b": ["boot_1", "tiago", "D"]})
