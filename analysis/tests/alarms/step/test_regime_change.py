"""The rule of the regime changes on synthetic counts, against the expected rows."""
import gzip
import io
import json
from pathlib import Path

import pandas as pd
import pytest

from ros2_anomaly.alarms import regime_change as R

DATA = Path(__file__).resolve().parent / "data"
COUNTS = pd.read_csv(io.BytesIO(gzip.decompress((DATA / "synthetic_counts.csv.gz").read_bytes())))
EXPECTED = json.loads((DATA / "expected_regime_changes.json").read_text())


@pytest.mark.parametrize("want", EXPECTED, ids=[f"case{x['case']}" for x in EXPECTED])
def test_change_row(want):
    counts = COUNTS[COUNTS["case"] == want["case"]].drop(columns="case")
    run = dict(n_pre_windows=80, start_seconds=850.0 if want["case"] != 3 else 0, end_seconds=1100.0, anomaly_type="cpu_creep",
               long_clean=want["case"] == 3, target="/c")
    got = R.change_row(counts, f"case{want['case']}", run, R.REFERENCE_WINDOWS)
    for k, v in want.items():
        if k != "case":
            assert got[k] == v, k


def test_no_change_without_a_band_break():
    counts = pd.DataFrame(dict(window_id=list(range(100)) * 2, node_name=["/a"] * 100 + ["/b"] * 100,
                               cb_count=[50.0] * 200, pub_count=[20.0] * 200))
    change, n = R.first_change(counts, R.REFERENCE_WINDOWS)
    assert change is None and n == 100


def test_launch_reference():
    assert R.launch_reference_windows(80) == 48
    assert R.launch_reference_windows(81) == 49
