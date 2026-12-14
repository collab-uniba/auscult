"""Tests of ros2_anomaly.evaluation.positional_control on synthetic objects.

Three classes, three units each (the positional control among them, one unit judged on the two robots only), three
boots per machine. The expected table comes from the launch code of the positional control run on the same objects
with launch names for units and boots that sort in the opposite order of the public ones, so both order keys matter.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ros2_anomaly.evaluation.area import MACHINES
from ros2_anomaly.evaluation.positional_control import positional_control_table

DATA = Path(__file__).resolve().parent / "data"
UNITS = [("alpha", "S"), ("beta@two_robots", "K36"), ("positional_oracle", "S")]
BOOTS = ["boot_c", "boot_b", "boot_a"]                  # in the order of the launch names


def unit_key(c, r):
    return [u for u, _ in UNITS][::-1].index(c)        # the launch names of the units sort in the opposite order


def boot_key(b):
    return BOOTS.index(b)


def synthetic_objects(seed: int = 21) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for fc, rebased in (("step", True), ("broken_correlation", True), ("slow_drift", False)):
        for conf, rule in UNITS:
            machines = MACHINES[:2] if conf.endswith("@two_robots") else MACHINES
            for rep in range(2):
                for m in machines:
                    for b in BOOTS:
                        for _ in range(6):
                            rows.append(dict(fault_class=fc, configuration=conf, rule=rule, repetition=rep, machine=m, boot=b, is_fault=False,
                                             true_positive=False, score=float(rng.normal()), rebased=rebased))
                        for _ in range(2):
                            rows.append(dict(fault_class=fc, configuration=conf, rule=rule, repetition=rep, machine=m, boot=b, is_fault=True,
                                             true_positive=bool(rng.random() < 0.6), score=float(rng.normal(1.0)), rebased=rebased))
                    rows[-1]["score"] = -np.inf
    return pd.DataFrame(rows)


def _table(**keys):
    o = synthetic_objects()
    return pd.concat([positional_control_table(o, fc, replicates=200, **keys) for fc in ("step", "broken_correlation", "slow_drift")], ignore_index=True)


def test_the_table_is_that_of_the_launch_code():
    assert _table(unit_key=unit_key, boot_key=boot_key).to_csv(index=False, float_format="%.6f") == (DATA / "positional_control_expected.csv").read_text()


def test_without_the_order_of_the_boots_the_draws_change():
    assert _table(unit_key=unit_key).to_csv(index=False, float_format="%.6f") != (DATA / "positional_control_expected.csv").read_text()
