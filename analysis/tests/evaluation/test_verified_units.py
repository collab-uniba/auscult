"""Tests of ros2_anomaly.evaluation.verified_units on small synthetic extracts of the launch.

The extracts in tests/evaluation/data (units_per_run.csv.gz, units_per_judgement.csv.gz) were made once for these
tests: three configurations of two models, one of them under the training of the two robots, two rules, two
repetitions, three machines with two folds, a run of each class per fold and a creep that the slow drift does not count.
Their public names sort in the opposite order of the names of the launch, so the order of the launch comes from
units_order.json. The expected tables were computed on the same extracts with the names of the launch by the code that
produced the numbers of the paper, and translated to the public names; every comparison is on the text of the table.
"""
import json
from pathlib import Path

import pytest

from ros2_anomaly.evaluation.launch_extracts import read_csv
from ros2_anomaly.evaluation.verified_units import FAULT_CLASSES, counted_runs, text_judgements, unit_tables

DATA = Path(__file__).resolve().parent / "data"


def _inputs():
    # the extracts were written from the pickles of the launch: read their numbers back exactly
    per_run = read_csv(DATA / "units_per_run.csv.gz", float_precision="round_trip")
    runs = counted_runs(per_run, per_run[per_run.fault_class == "slow_drift"].reset_index(drop=True))
    judgements = text_judgements(read_csv(DATA / "units_per_judgement.csv.gz", float_precision="round_trip"))
    order = json.loads((DATA / "units_order.json").read_text())["configurations"]
    return runs, judgements, {c: i for i, c in enumerate(order)}.__getitem__


@pytest.mark.parametrize("fault_class", FAULT_CLASSES)
def test_units_and_fold_areas(fault_class, reference):
    runs, judgements, key = _inputs()
    units, folds = unit_tables(runs, judgements, fault_class, configuration_key=key)
    # byte for byte on the reference machine, every number within the tolerance elsewhere (tests/conftest.py)
    for name, table in ((f"verified_units_expected_{fault_class}.csv", units), (f"area_per_fold_expected_{fault_class}.csv", folds)):
        reference.text(name, table.to_csv(index=False), (DATA / name).read_text())


def test_the_order_of_the_launch_matters():
    runs, judgements, _ = _inputs()
    units, _ = unit_tables(runs, judgements, "step")
    assert units.to_csv(index=False) != (DATA / "verified_units_expected_step.csv").read_text()
