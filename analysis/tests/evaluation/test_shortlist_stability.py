"""Tests of ros2_anomaly.evaluation.shortlist_stability on the synthetic classes of test_nested_tables.py.

The expected stability comes from the launch code of the stability of the shortlist run on the same classes written
with the names of the launch (200 replicates).
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from ros2_anomaly.evaluation.nested import UnitPool
from ros2_anomaly.evaluation.nested_tables import FAULT_CLASSES
from ros2_anomaly.evaluation.shortlist_stability import same_five

DATA = Path(__file__).resolve().parent / "data"
_spec = importlib.util.spec_from_file_location("nested_tables_data", Path(__file__).resolve().parent / "test_nested_tables.py")
NT = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(NT)


def _stability(i, boot_key=None):
    t, units, all_units, _ = NT.synthetic_class(seed=11 + i)
    pool = UnitPool.from_tables(t, units, all_units, sort_key=NT.launch_rank)
    return same_five(pool, t, replicates=200, boot_key=boot_key)


def test_the_stability_is_that_of_the_launch_code():
    expected = json.loads((DATA / "same_five_expected.json").read_text())
    for i, fc in enumerate(FAULT_CLASSES):
        assert json.dumps(_stability(i)) == json.dumps(expected[fc]), fc


def test_the_order_of_the_boots_changes_the_draws_per_boot():
    expected = json.loads((DATA / "same_five_expected.json").read_text())
    got = _stability(0, boot_key=lambda b: -int(b.split("_")[1]))
    assert got["harmonic"]["per_boot"] != expected["step"]["harmonic"]["per_boot"]
    assert got["harmonic"]["per_fold"] == expected["step"]["harmonic"]["per_fold"]
