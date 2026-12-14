"""The names of the operating point in the tables of the meter, in the selection and in the fixed selection.

The number of the operating point (false alarms per hour: 1/6, 1/3, 1, 6) is point_value; its label (p1over6,
p1over3, p1, p6) is point. The synthetic case of tests/launch/test_selection.py goes through the meter and the
selection, and the pilot reader checks a fixed selection by the number.
"""
import json

import numpy as np
import pytest

from ros2_anomaly.orchestration.launch import meter, pilot_reader, selection
from tests.launch import synthetic_launch as S
from tests.launch.test_selection import ROUTES, _meter

LABELS = {1 / 6: "p1over6", 1 / 3: "p1over3", 1.0: "p1", 6.0: "p6"}


@pytest.fixture(scope="module")
def meter_tables():
    return _meter(S.assignment())


def _check_point_columns(table):
    assert {"point_value", "point"} <= set(table.columns)
    assert "point_label" not in table.columns
    values = table.point_value.astype(float)
    assert values.map(lambda v: any(np.isclose(v, p) for p in meter.OPERATING_POINTS)).all()
    assert (table.point == values.map(meter.point_label)).all()
    assert set(table.point) <= set(LABELS.values())


def test_meter_tables_carry_the_value_and_the_label(meter_tables):
    per_run, per_judgement = meter_tables
    assert len(per_run) and len(per_judgement)
    _check_point_columns(per_run)
    _check_point_columns(per_judgement)
    assert {meter.point_label(p) for p in meter.OPERATING_POINTS} == set(LABELS.values())


def test_selection_document_has_the_value_and_the_label(meter_tables):
    per_run, per_judgement = meter_tables
    doc = selection.select(per_run, per_judgement, measure="catch", **ROUTES)
    assert np.isclose(doc["point_value"], selection.POINT_VALUE) and doc["point"] == LABELS[1 / 3]
    assert "point_name" not in doc


def test_pilot_reader_checks_the_value_of_the_fixed_selection(tmp_path):
    path = tmp_path / "fixed_selection.json"
    path.write_text(json.dumps(dict(point_value=1.0, point="p1", protocol="P1",
                                    whole_data={"Step": dict(choice="good|S", model="good")})))
    info = dict(model="good", protocol="P1")
    got = pilot_reader.check_selection(path, "step", "S", 1.0, info)
    assert got["point_value"] == 1.0
    with pytest.raises(SystemExit, match="--point-value 6.0 against 1.0"):
        pilot_reader.check_selection(path, "step", "S", 6.0, info)
