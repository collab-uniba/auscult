"""Tests of ros2_anomaly.evaluation.shortlist_resampling on a small synthetic launch.

Three classes with a shortlist of six units and one comparison row each, four boots per machine whose launch names sort
in the opposite order of the public ones. The expected tables come from the launch code of the resampling run on the
same inputs with the names of the launch (200 replicates).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ros2_anomaly.evaluation.area import MACHINES
from ros2_anomaly.evaluation.operating_points import POINT_LABELS
from ros2_anomaly.evaluation.shortlist_resampling import resample_shortlists

DATA = Path(__file__).resolve().parent / "data"
CLASSES = ("step", "broken_correlation", "slow_drift")
BOOTS = ["boot_d", "boot_c", "boot_b", "boot_a"]                 # in the order of the launch names
UNITS = [("shortlist", f"m{i}", f"m{i}" + ("@two_robots" if i == 4 else ""), "S" if i % 2 else "K36") for i in range(6)] + [("comparison: best floor", "f0", "f0", "S")]


def synthetic_launch(seed: int = 31):
    rng = np.random.default_rng(seed)
    units, per_run, episodes, objects = [], [], [], []
    for fc in CLASSES:
        for entry, model, conf, rule in UNITS:
            units.append(dict(fault_class=fc, entry=entry, model=model, configuration=conf, rule=rule,
                              training="two_robots" if conf.endswith("@two_robots") else "single_machine", transform="S"))
            q = rng.uniform(0.3, 0.9)
            for m in (MACHINES[:2] if conf.endswith("@two_robots") else MACHINES):
                for rep in range(2):
                    for b in BOOTS:
                        for j, p in enumerate(POINT_LABELS):
                            episodes.append(dict(fault_class=fc, configuration=conf, rule=rule, repetition=rep, machine=m, run=f"{m}_{b}_c", boot=b, point=p,
                                                 false_episodes=float(rng.poisson(0.5 + j)), hours=1.5))
                            for r in range(2):
                                caught = bool(rng.random() < q * (0.6 + 0.1 * j))
                                per_run.append(dict(configuration=conf, rule=rule, repetition=rep, machine=m, point=p, run=f"{m}_{b}_{r}", boot=b, fault_class=fc,
                                                    caught=caught, catch=caught or bool(rng.random() < 0.2), delay_s=float(rng.uniform(5, 60))))
                        for k in range(5):
                            objects.append(dict(fault_class=fc, configuration=conf, rule=rule, transform="S", repetition=rep, machine=m, boot=b, is_fault=False,
                                                true_positive=False, score=float(rng.normal()), rebased=False))
                        for r in range(2):
                            objects.append(dict(fault_class=fc, configuration=conf, rule=rule, transform="S", repetition=rep, machine=m, boot=b, is_fault=True,
                                                true_positive=bool(rng.random() < q), score=float(rng.normal(q * 2)), rebased=False))
    return pd.DataFrame(units), pd.DataFrame(per_run), pd.DataFrame(episodes), pd.DataFrame(objects)


def _outputs(boot_key):
    units, per_run, episodes, objects = synthetic_launch()
    long, pairs, summary = resample_shortlists(units, per_run, episodes, objects, boot_key=boot_key, replicates=200)
    return long.to_csv(index=False, float_format="%.6g"), pairs.to_csv(index=False, float_format="%.4g"), summary


def test_the_tables_are_those_of_the_launch_code():
    long, pairs, summary = _outputs(BOOTS.index)
    assert long == (DATA / "resampling_long_expected.csv").read_text()
    assert pairs == (DATA / "resampling_pairs_expected.csv").read_text()
    assert summary == json.loads((DATA / "resampling_summary_expected.json").read_text())


def test_without_the_order_of_the_boots_the_draws_change():
    long, _, _ = _outputs(None)
    assert long != (DATA / "resampling_long_expected.csv").read_text()
