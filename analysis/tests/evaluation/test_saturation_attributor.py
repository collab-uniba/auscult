"""The criterion of the saturation attributor (evaluation/attribution.py).

sat_correct, the answer that the judgements of the saturations read, is right when the process the attributor ranks
first is the culprit process (sat_att_proc_K1), as the paper defines it; the culprit among the first five
(sat_att_node_K5) is written beside it and no longer decides. The pre-registered test of the randomly drawn targets keeps
its own top-five criterion (MAIN_K in rise and pilot_success).
"""
from __future__ import annotations

import inspect
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ros2_anomaly.evaluation import attribution as ATT

CORES = 10


def session(growth: dict, window_end: int = 40) -> pd.DataFrame:
    """A session CSV with one row per process and window: the machine CPU grows one point per window, the memory stays
    flat, and every process {pid: (node, CPU points per window)} grows at its own pace (cpu_pct_mean is per core)."""
    rows = []
    for w in range(window_end - ATT.SAT_WINDOWS - 4, window_end + 1):
        for pid, (node, pace) in growth.items():
            rows.append(dict(window_id=w, global_cpu_pct=20.0 + w, global_ram_avail_mb=4000.0, global_ram_pct=50.0,
                             pid=pid, node_name=node, cpu_pct_mean=5.0 + pace * CORES * w, rss_mb_mean=100.0))
    return pd.DataFrame(rows)


def culprit(*nodes, pid):
    return dict(process=set(nodes), names=set(nodes), pid=(pid,), arm="saturation", first_window_id=0)


def test_the_culprit_process_second_is_not_right():
    # the other process explains 60% of the growth, the culprit 30%: second among the processes and among the nodes
    d = session({1: ("/other", 0.6), 2: ("/planted", 0.3)})
    o = ATT.saturation_attributor(d, 40, CORES, ATT.KAPPA, culprit("/planted", pid=2))
    assert o["response_sat"] == "process" and o["first_node_sat"] == "/other"
    assert o["sat_rank_proc"] == 2 and o["node_rank_sat"] == 2
    assert o["sat_att_node_K5"] and o["sat_att_proc_K5"]          # among the first five, written beside
    assert not o["sat_att_proc_K1"]
    assert o["sat_correct"] is False                              # the first place decides


def test_the_culprit_process_first_is_right():
    d = session({1: ("/planted", 0.6), 2: ("/other", 0.3)})
    o = ATT.saturation_attributor(d, 40, CORES, ATT.KAPPA, culprit("/planted", pid=1))
    assert o["sat_rank_proc"] == 1 and o["sat_att_proc_K1"] and o["sat_correct"] is True


def test_sat_correct_is_the_first_place_of_the_process():
    assert ATT.SAT_CORRECT_K == 1 and ATT.SAT_CORRECT_K in ATT.KAPPA
    for pace in ((0.6, 0.3), (0.3, 0.6), (0.7, 0.05), (0.05, 0.7)):
        d = session({1: ("/other", pace[0]), 2: ("/planted", pace[1])})
        o = ATT.saturation_attributor(d, 40, CORES, ATT.KAPPA, culprit("/planted", pid=2))
        assert o["sat_correct"] == o["sat_att_proc_K1"]


def test_outside_the_graph_is_right_for_a_shadow_saturation():
    # no process explains half of the growth and most of it is unexplained: the answer is outside the graph
    d = session({1: ("/other", 0.2), 2: ("/planted", 0.1)})
    shadow = ATT.saturation_attributor(d, 40, CORES, ATT.KAPPA, ATT.OUT_OF_GRAPH)
    assert shadow["response_sat"] == ATT.OUT_OF_GRAPH and shadow["sat_correct"] is True
    planted = ATT.saturation_attributor(d, 40, CORES, ATT.KAPPA, culprit("/planted", pid=2))
    assert planted["sat_correct"] is False and not planted["sat_att_node_K5"]


@pytest.mark.parametrize("culprit_place, rise", [(3, False), (5, False), (6, True), (9, True)])
def test_the_pre_registered_rise_keeps_the_first_five(culprit_place, rise):
    # the rise of the randomly drawn targets: the culprit process not among the first five on the clean windows
    assert ATT.MAIN_K == 5
    nodes = [f"/n{i}" for i in range(10)]
    scores = np.arange(10, 0, -1, dtype=float)                    # /n0 first, /n9 last
    target = nodes[culprit_place - 1]
    fake = SimpleNamespace(nodes=nodes, clean_rows=lambda r, M: (M, "clean"))
    out = ATT.Cell.rise(fake, {}, np.tile(scores, (4, 1)), dict(names={target}, process={target}))
    assert out["clean_rank_proc"] == culprit_place and out["rise"] is rise


def test_the_pre_registered_success_keeps_the_first_five():
    # pilot_success: the culprit process among the first five at the alarm, and the rise
    source = inspect.getsource(ATT.Cell.evaluate)
    assert 'row["pilot_success"] = bool(np.isfinite(rp) and rp <= MAIN_K and row["rise"])' in source
