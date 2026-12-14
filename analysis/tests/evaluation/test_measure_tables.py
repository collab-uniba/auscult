"""Tests of ros2_anomaly.evaluation.measure_tables on synthetic units and measures at k.

The data in tests/evaluation/data (measure_*) were made once for these tests: nine models with the four roles, one of
them without names, one fitted on the recording (the same areas on the robots with and without the training of the two
robots) and one with the same areas under every training and rule, so that ties are broken by name; their public names
sort in the opposite order of the names of the launch, whose order comes from measure_order.json. The expected tables
were computed on the same data with the names of the launch by the code that produced the numbers of the paper, and
translated to the public names; every comparison is on the text of the table.
"""
import gzip
import json
from pathlib import Path

import pytest

from ros2_anomaly.evaluation.launch_extracts import read_csv
from ros2_anomaly.evaluation.measure_tables import per_model_worst_machine, units_table

DATA = Path(__file__).resolve().parent / "data"
CLASSES = ("step", "broken_correlation", "slow_drift")


def _keys():
    order = json.loads((DATA / "measure_order.json").read_text())
    rule = {"K23": 0, "S": 1}
    return dict(model_key={m: i for i, m in enumerate(order["models"])}.__getitem__,
                configuration_key={c: i for i, c in enumerate(order["configurations"])}.__getitem__, rule_key=rule.__getitem__)


def _expected(name):
    return gzip.decompress((DATA / name).read_bytes()).decode()


@pytest.mark.parametrize("fault_class", CLASSES)
def test_units_and_per_model_tables(fault_class):
    keys = _keys()
    t = units_table(read_csv(DATA / f"measure_verified_units_{fault_class}.csv.gz"), read_csv(DATA / "measure_measures.csv.gz"),
                    fault_class, **keys)
    assert t.to_csv(index=False) == _expected(f"measure_units_expected_{fault_class}.csv.gz")
    pm, per_model = per_model_worst_machine(t, **keys)
    assert pm.to_csv(index=False) == _expected(f"measure_per_model_expected_{fault_class}.csv.gz")
    assert int(per_model["all"].sum()) == 2


def test_the_order_of_the_launch_matters():
    t = units_table(read_csv(DATA / "measure_verified_units_step.csv.gz"), read_csv(DATA / "measure_measures.csv.gz"), "step")
    assert t.to_csv(index=False) != _expected("measure_units_expected_step.csv.gz")
