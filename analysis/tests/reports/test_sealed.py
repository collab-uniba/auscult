"""The tables of the closed boots on synthetic counts: the recomputations that check a run, and the order of the entries."""

import numpy as np
import pandas as pd
import pytest

from ros2_anomaly.evaluation.area import log_area
from ros2_anomaly.reports.common import clopper_pearson, garwood
from ros2_anomaly.reports.tables import sealed

RATES = (0.1, 0.4, 1.0, 5.0)


def _counts(entry, group, machine, faults, caught, false, hours=10.0, **keys):
    rows = []
    for p, rate, c, f in zip(sealed.POINTS, RATES, caught, false):
        low, high = clopper_pearson(c, faults) if faults else (np.nan, np.nan)
        g_low, g_high = garwood(f, hours)
        rows.append(dict(entry=entry, data_set=group, machine=machine, point=p, repetitions=1, faults=faults, caught_right_node=float(c),
                         cp_low=low, cp_high=high, caught_without_node=float(c), false_episodes=float(f), clean_hours=hours,
                         false_alarms_per_hour=rate, garwood_low=g_low, garwood_high=g_high, **keys))
    return rows


def _area(caught, faults):
    return float(log_area(np.array(RATES), np.array(caught) / faults))


def _judgements(counts, areas):
    J = object.__new__(sealed._Judgements)
    J.bc_counts, J.bc_areas = pd.DataFrame(counts), pd.DataFrame(areas)
    return J


def test_the_area_of_the_run_is_recomputed_from_the_counts():
    caught = (1, 2, 3, 4)
    counts = _counts("e@moving24", "S", "tiago", 4, caught, (0, 1, 2, 9)) + _counts("e@moving24", "S", "simulation", 2, (2, 2, 2, 2), (0, 0, 1, 3))
    a = dict(entry="e@moving24", data_set="S", area_tiago=_area(caught, 4), faults_tiago=4, area_simulation=_area((2, 2, 2, 2), 2), faults_simulation=2)
    a["area_harmonic"] = 2 / (1 / a["area_tiago"] + 1 / a["area_simulation"])
    out, harmonic, extra = _judgements(counts, [a]).correlation_block("e@moving24", "S")
    assert set(out) == {"tiago", "simulation"} and not extra and abs(harmonic - a["area_harmonic"]) < 1e-12
    counts[2]["caught_right_node"] += 1           # one catch more at the point of one false episode per hour
    with pytest.raises(AssertionError):
        _judgements(counts, [a]).correlation_block("e@moving24", "S")


def test_a_machine_without_faults_leaves_the_group_without_harmonic_mean():
    counts = _counts("e@moving24", "D", "tiago", 3, (1, 1, 2, 3), (0, 0, 1, 2)) + _counts("e@moving24", "D", "simulation", 0, (0, 0, 0, 0), (0, 1, 1, 2))
    a = dict(entry="e@moving24", data_set="D", area_tiago=_area((1, 1, 2, 3), 3), faults_tiago=3, area_simulation=np.nan, faults_simulation=0)
    a["area_harmonic"] = a["area_tiago"]
    out, harmonic, extra = _judgements(counts, [a]).correlation_block("e@moving24", "D")
    assert set(out) == {"tiago"} and set(extra) == {"simulation"} and harmonic is None


def test_the_garwood_interval_of_the_run_is_checked():
    counts = _counts("e@moving24", "S", "tiago", 2, (1, 1, 2, 2), (0, 0, 1, 1))
    a = dict(entry="e@moving24", data_set="S", area_tiago=_area((1, 1, 2, 2), 2), faults_tiago=2, area_harmonic=_area((1, 1, 2, 2), 2))
    counts[2]["false_episodes"] += 1
    with pytest.raises(AssertionError):
        _judgements(counts, [a]).correlation_block("e@moving24", "S")


def test_the_trees_come_after_the_entries_of_the_correlation_run():
    classes = {"step": ["s1", "s2", "s3", "s4", "s5", "s6"], "broken_correlation": ["b1", "b2", "b3", "trees", "b5", "b6"],
               "slow_drift": ["d1", "d2", "d3", "d4", "d5", "d6"]}
    rows = []
    for cls, models in classes.items():
        for k, m in enumerate(models):
            rows.append(dict(**{"class": cls}, place="N" if k == 5 else str(k + 1), model=m.upper(), config="c", model_id=m, fitted_on="run",
                             configuration=m, rule="K36", reference="first_reference_protocol" if m == "trees" or cls == "slow_drift" else "moving_reference_24_windows",
                             threshold="betting" if m == "d1" else ("gated" if cls == "step" else "fixed"), area_harmonic=50.0, area_tiago=50.0,
                             area_tiago_pro=50.0, area_simulation=50.0))
    J = object.__new__(sealed._Judgements)
    J.bc_entries = {f"{m}@moving24": m for m in ("b1", "b2", "b3", "b5", "b6")}
    J.launch = pd.DataFrame([dict(entry_number=7, fault_class="broken_correlation", configuration="trees", rule="K36")]
                            + [dict(entry_number=13 + k, fault_class="slow_drift", configuration=m, rule="K36") for k, m in enumerate(classes["slow_drift"])])
    entries = sealed._entries(J, pd.DataFrame(rows))
    assert [e["model_id"] for e in entries[6:12]] == ["b1", "b2", "b3", "b5", "b6", "trees"]
    assert entries[11]["launch_entry"] == 7 and entries[11]["key"] is None and entries[11]["i"] == 3
    assert [e["key"] for e in entries[:2]] == ["01@moving24", "02@moving24"] and entries[0]["procedure"] == "gated"
    assert [e["launch_entry"] for e in entries[12:]] == list(range(13, 19))


def test_cells_of_the_measures_at_k():
    assert sealed.k_text([-0.2, 12.5, 71.49]) == [r"0$^{\ast}$", "13", "71"]
    assert sealed.k_cells("na") == ["n.a."] * 3 and sealed.k_text(None) == ["--"] * 3
    assert sealed.cp_text(0, 0) == "--" and sealed.area_text(None) == "--" and sealed.area_text(0.875) == "88"
