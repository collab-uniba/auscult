"""Tests of ros2_anomaly.evaluation.area on synthetic data.

The expected values were computed once by the code that produced the numbers of the paper, on the same synthetic data
built here with the same seed; every comparison is exact.
"""
import numpy as np
import pytest

from ros2_anomaly.evaluation.area import (JudgementTensors, fold_harmonic_mean_and_std, harmonic_mean, harmonic_rows,
                                          left_out_union_area, log_area, machine_areas)

NAN = float("nan")
EXPECTED = {'fold_robots': [[0.4415389819474846, NAN, 1],
                 [0.5578485626124261, 0.08181022181028208, 2],
                 [0.7549784517584174, 0.1963595256676128, 3],
                 [0.45664338490401946, 0.22953396099657367, 2]],
 'fold_three': [[0.29114155314007606, 0.2684617665030732, 3],
                [0.3488720479873574, 0.23821365425769261, 4],
                [0.39137916289134783, 0.2626897117127667, 4],
                [0.31322529124298054, 0.27313084504352086, 3]],
 'harmonic': [0.3333333333333333, 0.0, NAN],
 'harmonic_rows': [0.41379310344827586, 0.0, NAN],
 'left_out': [NAN, 0.338434242473665, 0.3973060836219442],
 'log_area_rows': [0.8485013270374432,
                   0.09484543620576291,
                   0.6586024028004731,
                   0.42300674918071135,
                   0.3594194790012569],
 'log_area_scalar': [0.8485013270374432,
                     0.09484543620576291,
                     0.6586024028004731,
                     0.42300674918071135,
                     0.3594194790012569],
 'machine_areas': [[NAN, 0.35153501081393634, 0.3930025066773426],
                   [0.31663483890858174, 0.5816140950719327, 0.3075211453418948],
                   [0.513334777491402, 0.47229186226600445, 0.3340472839111501],
                   [NAN, 0.4624089810121082, 0.28643229105845813]]}


def synthetic():
    rng = np.random.default_rng(20261127)
    x = 10 ** rng.uniform(-1.5, 1.2, (5, 4))
    y = rng.uniform(0, 1, (5, 4))
    x[1, 2] = np.nan
    y[3, 0] = np.nan
    hits = (rng.random((4, 10, 4, 2)) < 0.5).astype(np.float32)
    hits[rng.random((4, 10)) < 0.2] = np.nan
    episodes = rng.poisson(2, (4, 3, 5, 4, 2)).astype(float)
    hours = rng.uniform(1, 3, (4, 3, 5, 4, 2))
    episodes[:, 2, 4] = np.nan
    hours[:, 2, 4] = np.nan
    run_machine = rng.integers(0, 3, 10)
    run_fold = rng.integers(0, 5, 10)
    tensors = JudgementTensors(hits=hits, episodes=episodes, hours=hours, run_machine=run_machine, run_fold=run_fold,
                               run_boot=np.array([f"b{i}" for i in range(10)]))
    return x, y, tensors


EXACT = True     # set for every test by `_reference_mode` below


@pytest.fixture(autouse=True)
def _reference_mode(reference):
    """Bit for bit on the reference machine, within 1e-9 elsewhere (tests/conftest.py, `reference`)."""
    global EXACT
    EXACT = reference.exact


def same(a, b):
    if EXACT:
        np.testing.assert_array_equal(np.asarray(a, float), np.asarray(b, float))
    else:
        np.testing.assert_allclose(np.asarray(a, float), np.asarray(b, float), rtol=1e-9, atol=1e-9, equal_nan=True)


def test_log_area_rows_and_single_rows():
    x, y, _ = synthetic()
    same(log_area(x, y), EXPECTED["log_area_rows"])
    same([log_area(x[i], y[i]) for i in range(len(x))], EXPECTED["log_area_scalar"])


def test_log_area_by_hand():
    # one point at 1 per hour with half of the faults: the staircase is 0.5 from 1 to 6, on a log axis from 1/6 to 6
    assert log_area([1.0], [0.5]) == pytest.approx(0.25)
    assert log_area([7.0], [1.0]) == 0.0
    assert log_area([0.01], [1.0]) == pytest.approx(1.0)


def test_harmonic():
    same([harmonic_mean([0.5, 0.25, NAN]), harmonic_mean([0.5, 0.0]), harmonic_mean([NAN])], EXPECTED["harmonic"])
    same(harmonic_rows(np.array([[0.5, 0.25, 0.8], [0.5, 0.0, 0.1], [0.2, NAN, 0.3]])), EXPECTED["harmonic_rows"])


def test_machine_areas_folds_and_left_out():
    _, _, tensors = synthetic()
    P, G, E, O = tensors.counts()
    same(machine_areas(P, G, E, O), EXPECTED["machine_areas"])
    same([fold_harmonic_mean_and_std(P[u], G[u], E[u], O[u], (0, 1, 2)) for u in range(4)], EXPECTED["fold_three"])
    same([fold_harmonic_mean_and_std(P[u], G[u], E[u], O[u], (0, 1)) for u in range(4)], EXPECTED["fold_robots"])
    same(left_out_union_area(P, G, E, O, [0, 1, 2, 3, 0]), EXPECTED["left_out"])
