"""Tests of the pieces that read the outputs of the held-out road (simple rows, catches, units, extended counts,
measures at k) on synthetic inputs."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ros2_anomaly.evaluation.operating_points import POINT_LABELS as POINTS
from ros2_anomaly.reproduce import held_out_union as HU
from ros2_anomaly.reproduce import simple_rows as SR


def test_simple_rows_read_the_bench_files_of_the_road():
    assert [r.entry.key for r in SR.ROWS] == ["mahalanobis_node_plain__moving24", "mahalanobis_node_plain__moving24",
                                               "mahalanobis_node_plain__P0"]
    assert [(r.unit, r.fault_class, r.rule) for r in SR.ROWS] == [("simple_step", "step", "K36"),
                                                                  ("simple_correlation", "broken_correlation", "K36"),
                                                                  ("simple_drift", "slow_drift", "S")]


def test_road_views_judge_every_recording_once():
    doc = dict(recordings={"a": dict(run="a"), "b": dict(run="b"), (1, "c"): dict(run="c")}, meta={})
    v = HU.road_views(doc)
    assert v["views"][(0, 0)]["judged"] == ["a", "b"] and v["views"][(1, 0)]["judged"] == [(1, "c")]
    assert v["repetitions"] == [0, 1] and v["meta"]["attribution"] == "node"


def test_first_entries_and_their_bench_files():
    assert HU.bench_key(HU.STEP) == "ridge_cost_on_work_top5__moving24"
    assert HU.bench_key(HU.CORRELATION) == "topic_graph_relations__moving24"


def test_units_of_the_road(tmp_path):
    u = {x["id"]: x for x in HU.unit_specification(tmp_path, tmp_path / "simple")}
    assert sorted(u) == sorted(["step_1", "step_1_fixed", "step_1_not_counted", "step_2", "step_2_fixed", "step_2_not_counted", "step_3",
                                "step_3_fixed", "step_4", "step_5", "step_5_fixed", "correlation_1", "correlation_2", "correlation_4",
                                "correlation_5", "drift_1", "drift_1_fixed", "simple_step", "simple_correlation", "simple_drift"])
    assert u["step_1"]["where"] == {"entry": "01@moving24", "procedure": "gate_and_scale", "reading": "only_if_wrong", "shape": None}
    assert u["step_4"]["where"] == {"entry": "04@moving24", "procedure": "fixed_thresholds", "reading": "not_counted", "shape": None}
    assert u["step_2_not_counted"]["where"]["reading"] == "not_counted"
    assert u["correlation_1"]["where"] == {"entry": "topic_graph_relations@moving24"}
    assert u["correlation_5"]["where"] == {"entry": "pca_whole_window#936dfcc567@moving24"}
    assert u["drift_1"]["where"] == {"procedure": "betting"} and u["drift_1"]["bench"] is None
    assert u["simple_drift"]["bench"] == "mahalanobis_node_plain__P0" and u["simple_drift"]["rule"] == "S"


def _per_run(entry, rows):
    out = []
    for i, (group, machine, rep, cls, typ, catch, k1, a10, sat, attribution, arm) in enumerate(rows):
        for p in POINTS:
            out.append(dict(entry_number=entry, fold=group, machine=machine, repetition=rep, fault_class=cls, type=typ, point=p,
                            catch=catch, att_proc_K1=k1, A10=a10, sat_correct=sat, attribution=attribution, arm=arm, run=f"r{i}",
                            rule="K36", dataset="all_three", schema=f"test_{group}"))
    return pd.DataFrame(out)


def test_extended_catches_with_the_culprit_criterion():
    bc = _per_run("7", [("S", "tiago", 0, "Broken Correlation", "corr_broken_link", True, True, False, None, "node", "dummy_node"),
                        ("S", "tiago", 0, "Broken Correlation", "corr_thread_leak", True, False, False, None, "node", "stack_node"),
                        ("S", "tiago", 0, "Step", "freeze_stack_node", True, True, False, None, "node", "stack_node")])
    sd = _per_run("14 5", [("D", "simulation", 0, "Slow Drift", "saturate_cpu", False, True, True, False, "node", "saturation"),
                           ("D", "simulation", 1, "Slow Drift", "saturate_cpu", False, False, True, True, "not_attributed", "saturation"),
                           ("D", "simulation", 0, "Slow Drift", "cpu_creep", False, True, True, True, "node", "stack_node")])
    E = HU.extended_catches({HU.CORRELATION: bc, HU.DRIFT: sd})
    r7 = E[E.entry_number == 7].iloc[0]
    assert (r7.group, r7.machine, r7.faults, r7.right_p1) == ("S", "tiago", 2.0, 1.0)
    r14 = E[E.entry_number == 14].iloc[0]
    assert (r14.faults, r14.right_p1) == (1.0, 1.0)          # two repetitions: two saturations judged, both named


def test_extended_false_leaves_out_the_empty_rows():
    pj = pd.DataFrame([dict(entry_number="7", rule="K36", dataset="all_three", machine="tiago", schema="test_S", repetition=0, point=p,
                            ep=1.0, ore=2.0, n_run=3, n_long_cleans=0, error=np.nan) for p in POINTS]
                      + [dict(entry_number="7", rule="K36", dataset="all_three", machine="tiago_pro", schema="test_D", repetition=0, point=p,
                              ep=0.0, ore=0.0, n_run=0, n_long_cleans=0, error=np.nan) for p in POINTS]
                      + [dict(entry_number="7", rule="S", dataset="all_three", machine="tiago", schema="test_S", repetition=0, point=p,
                              ep=9.0, ore=2.0, n_run=3, n_long_cleans=0, error=np.nan) for p in POINTS])
    pr = pd.DataFrame(columns=["entry_number", "rule"] + HU.EXTENDED_KEYS)
    empty = pd.DataFrame(columns=pj.columns)
    F = HU.extended_false({HU.CORRELATION: pj, HU.DRIFT: empty}, {HU.CORRELATION: pr, HU.DRIFT: pr}, {7: "K36", 14: "S", 15: "CU", 16: "CU", 17: "CU"})
    assert len(F) == 4 and set(F.machine) == {"tiago"} and (F.episodes == 1.0).all() and (F.group == "S").all()


def test_measures_at_k_per_machine_and_their_mean():
    o = [dict(repetition=0, run="a", group="S", fold=0, machine="tiago", neg={t: np.array([0.1, 0.2]) for t in HU.K_TRANSFORMS},
              pos={t: 0.9 for t in HU.K_TRANSFORMS}),
         dict(repetition=0, run="b", group="S", fold=0, machine="tiago", neg={t: np.array([0.3]) for t in HU.K_TRANSFORMS}, pos=None),
         dict(repetition=0, run="c", group="D", fold=0, machine="simulation", neg={t: np.array([0.5]) for t in HU.K_TRANSFORMS},
              pos={t: 0.4 for t in HU.K_TRANSFORMS})]
    pm = HU.k_per_machine(o, {0: {"a"}}, "S")
    assert list(pm) == ["tiago", "simulation"]
    assert pm["tiago"]["AUF1_node"] == 100.0 and pm["tiago"]["positives_right_node"] == 1.0
    assert not np.isnan(pm["simulation"]["AUF1_node"]) and pm["simulation"]["positives_right_node"] == 0.0
    m = HU.k_mean_over_machines(pm)
    assert m["machines_with_measure"] == 2 and m["negatives"] == 4.0
    assert HU.k_transform("K23", o, {0: {"a"}}) == "K23" and HU.k_transform("CU", o, {0: {"a"}}) in HU.K_TRANSFORMS
