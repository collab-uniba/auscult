"""Tests of ros2_anomaly.evaluation.nested_tables on synthetic judgement tensors.

synthetic_class builds one fault class: candidates with and without names, floors, controls (the positional control
among them) and a null model, each in a single-machine and a two-robot configuration and two persistence rules, judged
on thirty runs of three machines and five folds. The expected tables come from the launch code of the nested area run on
the same class with launch names that sort in the opposite order of the public ones, so the order key of the pool
decides the ties; without it some choices move.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ros2_anomaly.evaluation.area import JudgementTensors
from ros2_anomaly.evaluation.launch_extracts import read_csv
from ros2_anomaly.evaluation.nested import UnitPool
from ros2_anomaly.evaluation.nested_tables import FAULT_CLASSES, POSITIONAL_CONTROL, class_tables, write_tables

DATA = Path(__file__).parent / "data"
RULES = ("K36", "S")
MODELS = ([(f"detector_{k:02d}", "candidate", False) for k in range(8)] + [(f"name_free_{k}", "candidate", True) for k in range(2)]
          + [("floor_a", "floor", False), ("floor_b", "floor", False), ("control_a", "control", False),
             (POSITIONAL_CONTROL, "control", False), ("null_model", "null", False)])
N_RUNS = 30
LAUNCH_ORDER = json.loads((DATA / "nested_order.json").read_text())


def synthetic_class(seed: int):
    """(tensors, units, all_units, per_model) of one synthetic class, with public names. Every unit has a quality that
    sets its share of catches; there are ties, because the catches are coarse and some units share their quality."""
    rng = np.random.default_rng(seed)
    rows = []
    for model, role, free in MODELS:
        for training, suffix in (("single_machine", ""), ("two_robots", "@two_robots")):
            for rule in RULES:
                rows.append(dict(configuration=model + suffix, rule=rule, model=model, role=role, without_names=free, training=training))
    units = pd.DataFrame(rows)
    U = len(units)
    run_machine = np.repeat(np.arange(3), N_RUNS // 3)
    run_fold = np.tile(np.repeat(np.arange(5), 2), 3)
    quality = rng.choice([0.2, 0.35, 0.5, 0.65, 0.8], size=U)
    two = units.training.eq("two_robots").to_numpy()
    hits = np.full((U, N_RUNS, 4, 4), np.nan, np.float32)
    episodes = np.full((U, 3, 5, 4, 4), np.nan)
    hours = np.full((U, 3, 5, 4, 4), np.nan)
    for u in range(U):
        for m in range(3 - int(two[u])):
            r = run_machine == m
            p = np.clip(quality[u] * (0.55 + 0.15 * np.arange(4)), 0, 1)
            hits[u, r] = (rng.random((r.sum(), 4, 4)) < p[None, :, None]).astype(np.float32)
            episodes[u, m] = rng.poisson(np.array([0.3, 0.8, 2.0, 7.0])[None, :, None] * (1.4 - quality[u]), (5, 4, 4))
            hours[u, m] = 3.0 + np.arange(5)[:, None, None] + np.zeros((5, 4, 4))
    # detector_03 judges exactly as detector_04: the tie between the two is broken by the order of the names
    a, b = units.index[units.model == "detector_03"], units.index[units.model == "detector_04"]
    hits[a], episodes[a], hours[a] = hits[b], episodes[b], hours[b]
    t = JudgementTensors(hits=hits, episodes=episodes, hours=hours, run_machine=run_machine, run_fold=run_fold,
                         run_boot=np.array([f"boot_{i:02d}" for i in range(N_RUNS)]))
    areas = rng.uniform(0.2, 0.9, (U, 3))
    areas[two, 2] = np.nan
    all_units = units.assign(area_tiago=areas[:, 0], area_tiago_pro=areas[:, 1], area_simulation=areas[:, 2],
                             area_mean=np.nanmean(areas, 1))
    # the per-model table: its order gives the comparison rows (non-candidates by a fixed score)
    per_model = pd.DataFrame([(m, r) for m, r, _ in MODELS], columns=["model", "role"]).iloc[::-1].reset_index(drop=True)
    return t, units[["configuration", "rule", "model", "role"]], all_units, per_model


def launch_rank(conf: str, rule: str) -> float:
    """The order of the launch names of the synthetic configurations (nested_order.json, public names in the order the
    launch code sorted their launch names), then the rule."""
    return LAUNCH_ORDER.index(conf) * 10 + RULES.index(rule)


def _tables(sort_key):
    rows = ([], [], [])
    for i, fc in enumerate(FAULT_CLASSES):
        t, units, all_units, per_model = synthetic_class(seed=11 + i)
        pool = UnitPool.from_tables(t, units, all_units, sort_key=sort_key)
        for acc, new in zip(rows, class_tables(pool, per_model, fc)):
            acc.extend(new)
    return rows


def _written(rows, tmp_path):
    write_tables(rows, tmp_path)
    return {f: (tmp_path / f).read_text() for f in ("nested.csv", "nested_per_class.csv", "nested_entries.csv")}


def test_the_tables_are_those_of_the_launch_code(tmp_path):
    got = _written(_tables(launch_rank), tmp_path)
    for f, text in got.items():
        assert text == (DATA / f"nested_expected_{f}").read_text(), f


def test_without_the_order_of_the_launch_a_choice_moves(tmp_path):
    got = _written(_tables(None), tmp_path)
    assert any(text != (DATA / f"nested_expected_{f}").read_text() for f, text in got.items())


def test_a_changed_catch_changes_the_tables(tmp_path):
    rows = ([], [], [])
    for i, fc in enumerate(FAULT_CLASSES):
        t, units, all_units, per_model = synthetic_class(seed=11 + i)
        if i == 0:                             # one run of the TIAGo judged otherwise by every unit of detector_04
            mine = units.model.eq("detector_04").to_numpy()
            t.hits[mine, 0] = 1.0 - t.hits[mine, 0]
        pool = UnitPool.from_tables(t, units, all_units, sort_key=launch_rank)
        for acc, new in zip(rows, class_tables(pool, per_model, fc)):
            acc.extend(new)
    got = _written(rows, tmp_path)
    assert got["nested.csv"] != (DATA / "nested_expected_nested.csv").read_text()


def test_expected_files_are_read_back_whole():
    d = read_csv(DATA / "nested_expected_nested.csv")
    assert set(d.machine_rule) == {"worst", "harmonic"} and set(d.fault_class) == set(FAULT_CLASSES)
