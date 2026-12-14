"""The tables of development on synthetic judgements: cells, tensors from a per-recording table, the order of a class and
the shortlist it gives again."""

import numpy as np
import pandas as pd
import pytest

from ros2_anomaly.evaluation.area import log_area
from ros2_anomaly.reports.tables import development


def _recordings(rows):
    base = dict(procedure="fixed_thresholds", entry="e@moving24.K36", fault_class="step", reference="moving24", boot="boot_1", run="r", long_clean=False,
                clean_rows=0)
    out = []
    for r in rows:
        x = dict(base, **r)
        for p in development.POINTS:
            x.setdefault(f"false_episodes_{p}", 0.0)
            x.setdefault(f"right_node_{p}", False)
        out.append(x)
    return pd.DataFrame(out)


def test_fold_cells():
    assert development.fold_cell(float("nan"), 1.0) == "n.a."
    assert development.fold_cell(-3.0, 2.0) == r"0$^{\ast}$"
    assert development.fold_cell(99.97, 0.01) == r"100$^{\dagger}$"
    assert development.fold_cell(99.6, 0.4) == r"99.6 $\pm$ 0.4"
    assert development.fold_cell(42.5, float("nan")) == "43"
    assert development.fold_cell(0.2, 0.3) == "0"
    assert development.fold_cell(61.49, 7.5) == r"61 $\pm$ 8"


def test_tensors_and_areas_of_one_unit():
    R = _recordings([
        dict(repetition=0, fold=0, machine="tiago", event=True, clean_hours=1.0, right_node_p1=True, right_node_p6=True, false_episodes_p6=2.0),
        dict(repetition=0, fold=1, machine="tiago", event=True, clean_hours=1.0, right_node_p6=True, false_episodes_p1=1.0, false_episodes_p6=4.0),
        dict(repetition=0, fold=2, machine="tiago_pro", event=False, clean_hours=2.0),
        dict(repetition=0, fold=2, machine="tiago_pro", event=True, clean_hours=0.0, right_node_p1over6=True, right_node_p1over3=True, right_node_p1=True, right_node_p6=True),
    ])
    P, G, E, O = development.recording_tensors(R)
    assert G[0, 0] == G[0, 1] == G[1, 2] == 1 and G.sum() == 3
    assert P[0, :, 2].sum() == 1 and P[0, :, 3].sum() == 2 and O[1, 2, 0] == 2.0
    a = development.unit_areas(P, G, E, O)
    assert np.isnan(a[2])
    with np.errstate(all="ignore"):
        x = E.sum(1) / O.sum(1)
    assert a[0] == log_area(x[0], P[0].sum(0) / 2) and a[1] == 1.0
    counts = development.machine_counts(P, G, E, O)
    assert list(counts)[:3] == ["faults_tiago", "caught_right_node_p1over6_tiago", "false_alarms_per_hour_p1over6_tiago"]
    assert counts["false_alarms_per_hour_p6_tiago"] == 3.0 and counts["faults_simulation"] == 0.0


def test_two_repetitions_are_averaged():
    rows = [dict(repetition=k, fold=0, machine="simulation", event=True, clean_hours=1.0, right_node_p1=(k == 0)) for k in (0, 1)]
    P, G, E, O = development.recording_tensors(_recordings(rows))
    assert G[2, 0] == 1.0 and P[2, 0, 2] == 0.5 and O[2, 0, 2] == 1.0


def _row(model, area, mean, candidate=True, without_names=False, role="candidate", order=0, chain=1e9, rule="K36"):
    return dict(model=model, area=area, mean=mean, candidate=candidate, without_names=without_names, role=role, order=order, chain_place=chain, rule=rule)


def _class(rows, shortlist):
    D = object.__new__(development.Development)
    D.all = {"step": rows}
    D.shortlists = {"step": shortlist}
    return D


def test_the_order_gives_the_shortlist_again_and_ties_go_to_the_place_of_the_stage():
    rows = [_row("a", 0.9, 0.9, order=0), _row("b", 0.8, 0.8, order=1, chain=2), _row("c", 0.8, 0.8, order=2, chain=1), _row("d", 0.7, 0.7, order=3),
            _row("e", 0.6, 0.6, order=4), _row("f", 0.5, 0.5, order=5), _row("free", 0.4, 0.4, without_names=True, order=6),
            _row("floor", 0.3, 0.3, candidate=False, role="floor", order=7), _row("check", 0.2, 0.2, candidate=False, role="check", order=8),
            _row("positional_oracle", 0.0, 0.0, candidate=False, role="check", order=9)]
    D = _class(rows, [("a", "K36"), ("c", "K36"), ("b", "K36"), ("d", "K36"), ("e", "K36"), ("free", "K36")])
    ordered, comparison = D._order("step")
    assert [x["model"] for x in ordered[:3]] == ["a", "c", "b"]
    assert [x["in_list"] for x in ordered[:7]] == ["1", "2", "3", "4", "5", "", "N"]
    assert comparison == ["floor", "check", "positional_oracle"]


def test_a_shortlist_that_the_order_does_not_give_stops():
    rows = [_row(m, 1 - k / 10, 1 - k / 10, order=k) for k, m in enumerate("abcdef")] + [_row("free", 0.1, 0.1, without_names=True, order=6),
                                                                                        _row("floor", 0.1, 0.1, candidate=False, role="floor", order=7),
                                                                                        _row("check", 0.1, 0.1, candidate=False, role="check", order=8)]
    D = _class(rows, [("a", "K36"), ("b", "K36"), ("c", "K36"), ("d", "K36"), ("f", "K36"), ("free", "K36")])
    with pytest.raises(AssertionError):
        D._order("step")


def test_signed_text_and_counts():
    assert development._signed(-2.04) == "$-$2.0" and development._signed(3.26) == "3.3"
    assert development._count_text(14.0) == "14" and development._count_text(13.5) == "13.5"
