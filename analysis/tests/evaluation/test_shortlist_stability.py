"""Tests of ros2_anomaly.evaluation.shortlist_stability on the synthetic classes of test_nested_tables.py.

The expected stability comes from the launch code of the stability of the shortlist run on the same classes written
with the names of the launch (200 replicates).
"""
from __future__ import annotations

import importlib.util
import json
import math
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


REPLICATES = 200


def _differences(got, expected, path=""):
    """Where the stability differs from the expected one beyond what another processor can change: one replicate in
    REPLICATES for a share or a probability (two units whose areas are equal up to the last bits of the sum can swap
    places in a replicate), 1e-9 relative for the other numbers."""
    if isinstance(expected, dict):
        return [d for k in expected for d in _differences(got[k], expected[k], f"{path}/{k}")]
    if isinstance(expected, list):
        assert len(got) == len(expected), path
        return [d for i, (a, e) in enumerate(zip(got, expected)) for d in _differences(a, e, f"{path}[{i}]")]
    if isinstance(expected, float) and isinstance(got, (int, float)):
        share = path.rsplit("/", 1)[-1].startswith(("prob_", "share_"))
        ok = abs(got - expected) <= 1 / REPLICATES + 1e-12 if share else math.isclose(got, expected, rel_tol=1e-9, abs_tol=1e-9)
        return [] if ok else [f"{path}: {got} != {expected}"]
    return [] if got == expected else [f"{path}: {got!r} != {expected!r}"]


def test_the_stability_is_that_of_the_launch_code(reference):
    expected = json.loads((DATA / "same_five_expected.json").read_text())
    for i, fc in enumerate(FAULT_CLASSES):
        if reference.exact:      # bit for bit on the reference machine (tests/conftest.py, `reference`)
            assert json.dumps(_stability(i)) == json.dumps(expected[fc]), fc
        else:
            diff = _differences(_stability(i), expected[fc], fc)
            assert not diff, f"{diff[:5]} on {reference.where}"


def test_the_order_of_the_boots_changes_the_draws_per_boot():
    expected = json.loads((DATA / "same_five_expected.json").read_text())
    got = _stability(0, boot_key=lambda b: -int(b.split("_")[1]))
    assert got["harmonic"]["per_boot"] != expected["step"]["harmonic"]["per_boot"]
    assert got["harmonic"]["per_fold"] == expected["step"]["harmonic"]["per_fold"]
