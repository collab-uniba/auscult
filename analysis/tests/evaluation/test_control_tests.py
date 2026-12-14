"""Tests of ros2_anomaly.evaluation.control_tests on the small synthetic extracts of test_verified_units.py.

The extracts stand for those of the second reference protocol (one table with the three classes). The expected areas
come from the launch code of that control test run on the same extracts with their launch names.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ros2_anomaly.evaluation.control_tests import FLOAT_FORMAT, judged_machines, second_protocol_areas, shortlist_entries
from ros2_anomaly.evaluation.launch_extracts import read_csv

DATA = Path(__file__).resolve().parent / "data"
ENTRIES = pd.DataFrame([("step", "1", "first_model", "first_model__a", "S"), ("step", "2", "first_model", "first_model__a@two_robots", "K23"),
                        ("step", "N", "second_model", "second_model__b", "K23"), ("broken_correlation", "1", "second_model", "second_model__b", "S"),
                        ("broken_correlation", "2", "first_model", "first_model__a@two_robots", "S"), ("slow_drift", "1", "first_model", "first_model__a", "K23"),
                        ("slow_drift", "2", "second_model", "second_model__b", "S")], columns=["fault_class", "place", "model", "configuration", "rule"])


def _areas(per_judgement=None):
    per_run = read_csv(DATA / "units_per_run.csv.gz", float_precision="round_trip")
    if per_judgement is None:
        per_judgement = read_csv(DATA / "units_per_judgement.csv.gz", float_precision="round_trip")
    order = json.loads((DATA / "units_order.json").read_text())["configurations"]
    return second_protocol_areas(per_run, per_judgement, ENTRIES, configuration_key={c: i for i, c in enumerate(order)}.__getitem__)


def test_the_areas_are_those_of_the_launch_code():
    assert _areas().to_csv(index=False, float_format=FLOAT_FORMAT) == (DATA / "second_protocol_expected.csv").read_text()


def test_more_false_episodes_change_the_areas():
    pj = read_csv(DATA / "units_per_judgement.csv.gz", float_precision="round_trip")
    mine = (pj.configuration == "first_model__a") & (pj.rule == "S")
    pj.loc[mine, "false_episodes"] += 50
    assert _areas(pj).to_csv(index=False, float_format=FLOAT_FORMAT) != (DATA / "second_protocol_expected.csv").read_text()


def test_a_two_robot_entry_is_judged_on_the_two_robots():
    assert judged_machines("x@two_robots") == ("tiago", "tiago_pro") and judged_machines("x") == ("tiago", "tiago_pro", "simulation")
    assert _areas().second_protocol_area_simulation[ENTRIES.configuration.str.endswith("@two_robots")].isna().all()


def test_the_entries_of_a_shortlist_document():
    doc = {"classes": {fc: {"entries": [dict(model="m", without_names=False, configuration="c", rule="S"),
                                        dict(model="n", without_names=True, configuration="d", rule="K36")]}
                       for fc in ("step", "broken_correlation", "slow_drift")}}
    e = shortlist_entries(doc)
    assert list(e.place) == ["1", "N"] * 3 and list(e.fault_class[:2]) == ["step", "step"]
