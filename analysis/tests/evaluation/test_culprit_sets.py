"""Tests of ros2_anomaly.evaluation.culprit_sets on synthetic telemetry.

Five runs: a freeze of a node of the stack whose process holds two more nodes, a broken link on a probe with two
companions, a shadow saturation, a run without telemetry and a long clean run. The expected sets come from the launch
code of the culprit sets run on the same telemetry written with the names of the launch.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ros2_anomaly.evaluation.culprit_sets import culprit_sets

DATA = Path(__file__).resolve().parent / "data"
META = {"2026-01-01_block900__01_freeze_stack_node": dict(run_type="freeze_stack_node", long_clean=False),
        "2026-01-01_block900__02_corr_broken_link": dict(run_type="corr_broken_link", long_clean=False),
        "2026-01-01_block900__03_saturate_cpu_shadow": dict(run_type="saturate_cpu_shadow", long_clean=False),
        "2026-01-01_block900__04_cpu_creep": dict(run_type="cpu_creep", long_clean=False),
        "2026-01-01_block900__long_clean": dict(run_type="none", long_clean=True)}
TARGETS = {"2026-01-01_block900__01_freeze_stack_node": "move_group", "2026-01-01_block900__02_corr_broken_link": "/probe_a",
           "2026-01-01_block900__03_saturate_cpu_shadow": "/x", "2026-01-01_block900__04_cpu_creep": "/talker"}


def telemetry(run: str):
    """Ten windows per run; in the freeze run /move_group shares its pid with two nodes in some windows."""
    rows = []
    if run.endswith("freeze_stack_node"):
        for w in range(3, 13):
            rows += [(w, "/move_group", 100), (w, "/robot_state", 200), (w, "/tf_listener_1", 100 if w % 2 else 300)]
            if w == 7:
                rows.append((w, "/move_group_private_1", 100))
    elif run.endswith("corr_broken_link"):
        for w in range(0, 10):
            rows += [(w, "/probe_a_1", 10), (w, "/probe_a_two", 11), (w, "/probe_ab", 12), (w, "/other", 10 if w < 5 else 13)]
    else:
        return None
    return pd.DataFrame(rows, columns=["window_id", "node_name", "pid"])


def test_the_sets_are_those_of_the_launch_code():
    got = culprit_sets(META, TARGETS, telemetry)
    expected = json.loads((DATA / "culprit_sets_expected.json").read_text())
    assert list(got) == list(expected) and all(list(got[r].items()) == list(expected[r].items()) for r in got)


def test_another_target_changes_the_set():
    t = dict(TARGETS, **{"2026-01-01_block900__01_freeze_stack_node": "/robot_state"})
    got = culprit_sets(META, t, telemetry)
    assert got["2026-01-01_block900__01_freeze_stack_node"]["process"] == ["/robot_state"]
