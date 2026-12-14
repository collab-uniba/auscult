"""The four operating points carry one name everywhere: p1over6, p1over3, p1 and p6, the names the stages write in
their per-recording files. A reader that used another spelling would stop on the files of the stages."""
import importlib
import re
from pathlib import Path

import pytest

import ros2_anomaly
from ros2_anomaly.evaluation.operating_points import POINT_LABELS

ROOT = Path(ros2_anomaly.__file__).parent
OLD_LABELS = re.compile(r"p1_[36](?![0-9])|p1su[36]")
READERS = ("ros2_anomaly.reports.measures_moving", "ros2_anomaly.reports.tables.development",
           "ros2_anomaly.reports.tables.sealed")


def test_no_old_point_label_in_the_code():
    found = [f"{p.relative_to(ROOT)}:{i}" for p in sorted(ROOT.rglob("*.py"))
             for i, line in enumerate(p.read_text().splitlines(), 1) if OLD_LABELS.search(line)]
    assert not found, found


@pytest.mark.parametrize("module", READERS)
def test_the_readers_use_the_points_of_the_stages(module):
    assert list(importlib.import_module(module).POINTS) == list(POINT_LABELS)
