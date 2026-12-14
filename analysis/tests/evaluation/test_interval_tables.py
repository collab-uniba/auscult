"""Tests of ros2_anomaly.evaluation.interval_tables on synthetic resampling outputs.

The expected tables come from the launch code that writes the tables of the intervals and of the comparisons, run on the
same inputs written with the names of the launch.
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ros2_anomaly.evaluation.interval_tables import comparison_table, interval_table

DATA = Path(__file__).resolve().parent / "data"
CLASSES = ("step", "broken_correlation", "slow_drift")
MODELS = [f"m{i}" for i in range(6)]


def synthetic_inputs(seed: int = 9):
    rng = np.random.default_rng(seed)
    long, pairs, summary, same = [], [], {}, {}
    for fc in CLASSES:
        for i, m in enumerate(MODELS):
            for scope in ("tiago", "worst", "harmonic"):
                for measure in ("area", "auf1_at_k_corrected"):
                    e = float(rng.uniform(0.2, 0.9))
                    long.append(dict(fault_class=fc, entry="shortlist", model=m, configuration=f"{m}@all_three" if i % 2 else m, rule="S", scope=scope,
                                     measure=measure, estimate=e, percentile_low=e - 0.1, percentile_high=min(1.0, e + 0.1), bca_low=e - 0.12,
                                     bca_high=min(1.0, e + 0.09), standard_error=float(rng.uniform(0.01, 0.1)), finite_replicates=2000 - i))
        for measure in ("area_worst_machine", "area_harmonic"):
            p = np.sort(rng.uniform(0, 1, 15))
            for (a, b), pb in zip(combinations(MODELS, 2), rng.uniform(0, 0.2, 15)):
                pairs.append(dict(fault_class=fc, measure=measure, a=a, b=b, difference=float(rng.normal(0, 0.1)), p_boot=float(pb), p_holm=float(min(1, pb * 3))))
        summary[f"{fc}|harmonic|area|prob_first_stays_first"] = float(rng.uniform())
        summary[f"{fc}|harmonic|area|prob_same_order"] = float(rng.uniform())
        same[fc] = {r: {k: {"share_same_five_models": float(rng.uniform()), "share_same_without_names": float(rng.uniform())} for k in ("per_fold", "per_boot")}
                    for r in ("harmonic", "worst")}
    return pd.DataFrame(long), pd.DataFrame(pairs), summary, same


def test_the_tables_are_those_of_the_launch_code():
    long, pairs, summary, same = synthetic_inputs()
    assert interval_table(long).to_csv(index=False, float_format="%.6f") == (DATA / "intervals_expected.csv").read_text()
    assert comparison_table(pairs, summary, same).to_csv(index=False, float_format="%.6g") == (DATA / "comparisons_expected.csv").read_text()


def test_a_class_needs_its_fifteen_pairs():
    long, pairs, summary, same = synthetic_inputs()
    with pytest.raises(AssertionError):
        comparison_table(pairs.drop(pairs.index[pairs.measure == "area_harmonic"][0]), summary, same)
