"""Tests of JudgementTensors.from_judgements (ros2_anomaly.evaluation.area) on the synthetic extracts of the launch.

The inputs are the extracts of test_verified_units.py (units_per_run.csv.gz, units_per_judgement.csv.gz). The expected
tensors (tensors_expected_<class>.json.gz) were computed on the same extracts with the names of the launch by the code
that produced the numbers of the paper. The runs are given aliases that sort in the opposite order of the names of the
launch, so the run axis is right only with the sort key of the order of the launch.
"""
import base64
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ros2_anomaly.evaluation.area import JudgementTensors
from ros2_anomaly.evaluation.launch_extracts import read_csv

DATA = Path(__file__).resolve().parent / "data"
CLASSES = ("step", "broken_correlation", "slow_drift")


def _inputs():
    per_run = read_csv(DATA / "units_per_run.csv.gz", float_precision="round_trip")
    per_judgement = read_csv(DATA / "units_per_judgement.csv.gz", float_precision="round_trip")
    launch_order = sorted(per_run.run.unique())
    alias = {r: f"run_{len(launch_order) - i:02d}" for i, r in enumerate(launch_order)}        # reversed order
    per_run["run"] = per_run.run.map(alias)
    runs = per_run[["run", "machine", "outer_fold"]].drop_duplicates()
    meta = {x.run: dict(machine=x.machine, fold=int(x.outer_fold), long_clean=False) for x in runs.itertuples()}
    rank = {alias[r]: i for i, r in enumerate(launch_order)}
    return per_run, per_judgement, meta, rank, alias


def _expected(fault_class):
    """The expected arrays, stored as their raw bytes with dtype and shape (the repository keeps no .npz files)."""
    z = json.loads(gzip.decompress((DATA / f"tensors_expected_{fault_class}.json.gz").read_bytes()))
    out = {}
    for k, v in z.items():
        if "strings" in v:
            out[k] = np.array(v["strings"])
        else:
            out[k] = np.frombuffer(base64.b64decode(v["bytes"]), dtype=np.dtype(v["dtype"])).reshape(v["shape"])
    return out


def _units(fault_class):
    u = read_csv(DATA / f"verified_units_expected_{fault_class}.csv")
    return u[["configuration", "rule"]]


@pytest.mark.parametrize("fault_class", CLASSES)
def test_tensors_against_the_launch_code(fault_class):
    per_run, per_judgement, meta, rank, alias = _inputs()
    t, runs = JudgementTensors.from_judgements(per_run, per_judgement, _units(fault_class), meta, fault_class, run_key=rank.__getitem__)
    P, G = t.repetition_counts()
    got = dict(hits=t.hits, episodes=t.episodes, hours=t.hours, P=P, G=G, A=t.union_areas(P, G), run_machine=t.run_machine,
               run_fold=t.run_fold)
    expected = _expected(fault_class)
    for k, v in got.items():
        e = expected[k]
        assert v.dtype == e.dtype and v.shape == e.shape and np.array_equal(v.view(np.uint8), e.view(np.uint8)), k
    assert list(t.run_boot) == list(expected["run_boot"])
    assert list(t.run_names) == list(runs.run)
    assert [{v: k for k, v in alias.items()}[r] for r in t.run_names] == list(expected["run_names"])


def test_the_run_axis_follows_the_key():
    per_run, per_judgement, meta, rank, _ = _inputs()
    t, _ = JudgementTensors.from_judgements(per_run, per_judgement, _units("step"), meta, "step")
    expected = _expected("step")
    assert not np.array_equal(np.nan_to_num(t.hits, nan=-1), np.nan_to_num(expected["hits"], nan=-1))
