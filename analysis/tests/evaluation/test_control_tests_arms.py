"""Tests of the control tests of ros2_anomaly.evaluation.control_tests on two synthetic arms of the judgement.

synthetic_arms builds the counted runs and the judgements of a small launch, as the launch judged them and with the
rebasing (some catches and some episodes differ), with dummy-node and real-node faults, saturations and shadows. The
expected tables come from the launch code of the tests without the rebasing, with the tail counted and by target, and
of the table that puts them side by side, run on the same arms written with the names of the launch.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ros2_anomaly.evaluation.area import MACHINES
from ros2_anomaly.evaluation.control_tests import (catches_by_target, catches_by_target_table, control_test_table,
                                                   rebasing_and_tail_areas)
from ros2_anomaly.evaluation.operating_points import POINT_LABELS

DATA = Path(__file__).resolve().parent / "data"
UNITS = [("c1", "m1", "S"), ("c1", "m1", "K36"), ("c2@two_robots", "m2", "S")]
ENTRIES = pd.DataFrame([("step", "1", "m1", "c1", "S", "single_machine"), ("step", "N", "m2", "c2@two_robots", "S", "two_robots"),
                        ("broken_correlation", "1", "m1", "c1", "K36", "single_machine"), ("slow_drift", "1", "m1", "c1", "S", "single_machine")],
                       columns=["fault_class", "place", "model", "configuration", "rule", "training"])
ENTRIES = ENTRIES.assign(reference_area_tiago=0.5, reference_area_tiago_pro=0.6, reference_area_simulation=0.7, reference_harmonic=0.59)
KINDS = [("step", "freeze_stack_node", "stack_node"), ("step", "cpu_step", "dummy_node"), ("broken_correlation", "corr_broken_link", "dummy_node"),
         ("broken_correlation", "corr_thread_leak", "stack_node"), ("slow_drift", "saturate_cpu", "saturation"), ("slow_drift", "saturate_mem_shadow", "shadow"),
         ("slow_drift", "cpu_creep", "saturation")]


def synthetic_arms(seed: int = 3):
    """(runs_launch, judgements_launch, runs_rebased, judgements_rebased) with public names."""
    rng = np.random.default_rng(seed)
    runs, judgements = [], []
    for conf, model, rule in UNITS:
        machines = MACHINES[:2] if conf.endswith("@two_robots") else MACHINES
        for rep in range(2):
            for m in machines:
                for k in range(5):
                    for p in POINT_LABELS:
                        e = float(rng.poisson(3)); h = 2.0 + k
                        judgements.append(dict(configuration=conf, repetition=rep, model=model, dataset="all_three", role="candidate", machine=m, schema="outer",
                                               outer_fold=k, rule=rule, point=p, false_episodes=e, hours=h, tail_episodes=float(rng.poisson(2)), tail_hours=0.5))
                    for j, (fc, rt, arm) in enumerate(KINDS):
                        for i in range(2):
                            caught = bool(rng.random() < 0.6)
                            for p in POINT_LABELS:
                                runs.append(dict(configuration=conf, rule=rule, repetition=rep, model=model, role="candidate", dataset="all_three", machine=m,
                                                 outer_fold=k, point=p, run=f"{m}_f{k}_{j}_{i}", fault_class=fc, run_type=rt,
                                                 caught=caught and p != "p1over6", counted=not rt.startswith("cpu_creep"), catch=caught,
                                                 delay_s=float(rng.uniform(5, 50)), vus_pr=float(rng.uniform(0, 1)), arm=arm))
    rl, jl = pd.DataFrame(runs), pd.DataFrame(judgements)
    rr, jr = rl.copy(), jl.copy()
    flip = rng.random(len(rr)) < 0.15
    rr.loc[flip, "caught"] = ~rr.loc[flip, "caught"]
    jr["false_episodes"] = jr["false_episodes"] + rng.poisson(1, len(jr))
    return rl, jl, rr, jr


def _tables():
    rl, jl, rr, jr = synthetic_arms()
    p12 = rebasing_and_tail_areas(rl, jl, rr, jr, ENTRIES)
    by = catches_by_target(rl, jl, rr, jr, ENTRIES)
    second = pd.read_csv(DATA / "control_tests_second_protocol.csv", dtype={"place": str})
    without_change = pd.read_csv(DATA / "control_tests_without_regime_change.csv")
    return (control_test_table(ENTRIES, p12, second, without_change).to_csv(index=False, float_format="%.6f"),
            catches_by_target_table(by).to_csv(index=False, float_format="%.4f"))


def test_the_tables_are_those_of_the_launch_code():
    tests, targets = _tables()
    assert tests == (DATA / "control_tests_expected.csv").read_text()
    assert targets == (DATA / "catches_by_target_expected.csv").read_text()


def test_the_rebasing_matters():
    rl, jl, rr, jr = synthetic_arms()
    a = rebasing_and_tail_areas(rl, jl, rr, jr, ENTRIES)
    b = rebasing_and_tail_areas(rl, jl, rl, jl, ENTRIES)
    assert not np.allclose(a["tail_counted_harmonic"], b["tail_counted_harmonic"])
