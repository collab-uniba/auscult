"""Tests of ros2_anomaly.evaluation.launch_extracts on a small synthetic per-run table of the launch.

The table in tests/evaluation/data/launch_per_run.csv was made once for these tests, with rows of the outer and inner
schemes, some rows of the inner scheme that hold the name of the outer scheme in another field, missing values and the
role null. The expected extract was computed on the same table with the names of the launch by the code that produced
the numbers of the paper, and translated to the public names.
"""
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ros2_anomaly.evaluation.launch_extracts import NA_VALUES, extract, outer_lines, read_csv

DATA = Path(__file__).resolve().parent / "data"


def _rows(d):
    out = []
    for r in d.astype(object).itertuples(index=False):
        out.append([None if isinstance(v, float) and v != v else (bool(v) if isinstance(v, (bool, np.bool_)) else v) for v in r])
    return out


def test_extract_of_the_outer_scheme():
    expected = json.loads((DATA / "launch_extract_expected.json").read_text())
    with outer_lines(DATA / "launch_per_run.csv") as stream:
        got, n = extract(stream, "per_run")
    assert n == expected["lines"]
    assert list(got.columns) == expected["columns"]
    assert [str(t) for t in got.dtypes] == expected["dtypes"]
    assert _rows(got) == expected["rows"]


def test_the_line_filter_keeps_the_header_and_the_lines_with_the_scheme():
    text = (DATA / "launch_per_run.csv").read_bytes().splitlines(keepends=True)
    with outer_lines(DATA / "launch_per_run.csv") as stream:
        kept = stream.read().splitlines(keepends=True)
    assert kept == [text[0]] + [line for line in text[1:] if b",outer," in line]


def test_the_class_filter():
    with outer_lines(DATA / "launch_per_run.csv") as stream:
        everything, _ = extract(stream, "per_run")
    with outer_lines(DATA / "launch_per_run.csv") as stream:
        drift, _ = extract(stream, "per_run", fault_class="slow_drift")
    assert (drift.fault_class == "slow_drift").all()
    assert len(drift) == int((everything.fault_class == "slow_drift").sum())


def test_types_follow_the_chunks():
    # a column empty in the first chunk is float there, and a mix of words and gaps in the next: together it is object
    table = "configuration,schema,right_process_k5\na,outer,\nb,outer,\nc,outer,True\nd,outer,\n"
    got, _ = extract(io.StringIO(table), "per_run", chunk_rows=2, columns=["configuration", "schema", "right_process_k5"])
    assert got.right_process_k5.dtype == object
    assert [type(v) for v in got.right_process_k5] == [float, float, bool, float]


def test_the_role_null_is_not_a_missing_value():
    d = read_csv(io.StringIO("role,x\nnull,\ncandidate,1\n"))
    assert d.role.tolist() == ["null", "candidate"] and np.isnan(d.x[0])
    assert set(NA_VALUES) == set(pd._libs.parsers.STR_NA_VALUES) - {"null"}
