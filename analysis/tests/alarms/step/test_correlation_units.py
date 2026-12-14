"""The units of the shortlist of the Broken Correlation: a configuration of the synthetic bench judged with the fixed
thresholds, one folder per entry. The synthetic bench has faults of the Step only, so the plumbing is checked on that
class; the judgement of the real units on the faults of the class is checked against the frozen one outside the tests."""
import dataclasses
import json

import pandas as pd

from ros2_anomaly.alarms.bench import FixedThresholds, judge
from ros2_anomaly.reproduce import correlation as CO


def test_judge_class_units(bench_folder, tmp_path):
    entry = CO.class_entry("synthetic", "synthetic", "K36")
    assert entry.name == "synthetic@moving24.K36.broken_correlation" and entry.fault_class == "broken_correlation"
    entry = dataclasses.replace(entry, fault_class="step")
    assert CO.judge_class_units([entry], bench_folder, tmp_path / "out", processes=1) == [entry.name]
    folder = tmp_path / "out" / entry.name
    R = pd.read_csv(folder / "per_recording.csv.gz")
    assert R.procedure.eq("fixed_thresholds").all() and "false_episodes_p1over6" in R and "episodes_p1over6" not in R
    want = judge(FixedThresholds, entry, bench_folder)
    assert len(R) == len(want.per_recording) and R.event.sum() == want.per_recording.event.sum()
    summary = json.loads((folder / "summary.json").read_text())
    assert summary["area"] == want.summary["area"] and summary["rule"] == "K36"
