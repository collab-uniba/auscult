"""The macros that do not depend on the ordering of the detectors, on a synthetic judge stage."""

import gzip
import json

import pandas as pd
import pytest

from ros2_anomaly.reports import macros
from ros2_anomaly.reports.common import sha256_of


def _judge(tmp_path, other_rows=None):
    d = tmp_path / "judge"
    d.mkdir()
    runs = {"2000-01-01_block1__01_freeze_stack_node": dict(machine="tiago", fold=0, fault_class="step", run_type="freeze_stack_node", long_clean=False, n_prologue=90),
            "2000-01-01_block1__02_saturate_cpu": dict(machine="tiago", fold=0, fault_class="slow_drift", run_type="saturate_cpu", long_clean=False, n_prologue=90),
            "2000-01-02_block2__01_corr_broken_link": dict(machine="simulation", fold=1, fault_class="broken_correlation", run_type="corr_broken_link", long_clean=False, n_prologue=80),
            "2000-01-03_block3__01_cpu_creep": dict(machine="simulation", fold=1, fault_class="slow_drift", run_type="cpu_creep", long_clean=False, n_prologue=80),
            "2000-01-04_block4__long_clean": dict(machine="tiago", fold=0, fault_class=None, run_type="none", long_clean=True, n_prologue=86)}
    culprits = {r: dict(stack_node=i == 0, target="/move_group" if i == 0 else "/dummy") for i, r in enumerate(runs) if not runs[r]["long_clean"]}
    boots = {r: ("boot_1" if "block1" in r or "block2" in r else "boot_" + r.split("block")[1][0]) for r in runs}
    rows = [dict(entry="e@P0.S.step", repetition=0, machine=v["machine"], boot=boots[r], run=r, long_clean=v["long_clean"], clean_rows=667 if v["long_clean"] else 10,
                 clean_hours=667 / 360 if v["long_clean"] else 0.1) for r, v in runs.items()]
    rows += other_rows or []
    (d / "runs.json").write_text(json.dumps(runs))
    (d / "culprits.json").write_text(json.dumps(culprits))
    pd.DataFrame(rows).to_csv(d / "per_recording.csv.gz", index=False)
    for cls in ("step", "broken_correlation", "slow_drift"):
        pd.DataFrame(dict(model=["a", "b", "c"], role=["candidate", "candidate", "floor"], without_names=[True, False, False], faults_k=[3, 5, 9])).to_csv(d / f"per_model_{cls}.csv", index=False)
        with gzip.open(d / f"units_{cls}.csv.gz", "wt") as h:
            h.write("role\n" + "candidate\n" * 1234 + "floor\n")
    (d / "run_index.json").write_text(json.dumps({"fingerprints": {n: sha256_of(d / n) for n in macros.FILES}}))
    return tmp_path


def test_the_reference_of_the_first_protocol():
    assert [macros.reference_windows(n) for n in (86, 81, 78, 1)] == [52, 49, 47, 1]


def test_common_numbers(tmp_path):
    S, distance = macros.common_numbers(_judge(tmp_path))
    values = dict(m[len("\\newcommand{\\"):-1].split("}{") for m in S.macros)
    assert list(values) == sorted(values)
    assert values["numStepCand"] == "2" and values["numStepNameFree"] == "1" and values["numStepFaults"] == "5"
    assert values["numStepUnits"] == "1\\,234" and values["numStepBoots"] == "1" and values["numDriftBoots"] == "1" and values["numCorrBoots"] == "1"
    assert values["numRealNodeFaults"] == "1" and values["numRealNodeMoveGroup"] == "1" and values["numCorrFaultsAll"] == "1" and values["numCorrFaultsDummy"] == "1"
    assert distance.reference.tolist() == [52] and abs(distance.times.iloc[0] - (52 + 667) / 52) < 1e-12
    assert values["numLongTimesLow"] == values["numLongTimesHigh"] == "13.8"


def test_the_judged_windows_of_a_long_clean_recording_do_not_depend_on_the_entry(tmp_path):
    other = [dict(entry="f@P0.S.step", repetition=0, machine="tiago", boot="boot_4", run="2000-01-04_block4__long_clean", long_clean=True, clean_rows=668, clean_hours=668 / 360)]
    with pytest.raises(AssertionError):
        macros.common_numbers(_judge(tmp_path, other))
