"""Tests of the reading of the pilot with drawn targets (ros2_anomaly.reproduce.pilot) on a synthetic judgement."""
from __future__ import annotations

import pandas as pd
import pytest

from ros2_anomaly.evaluation.operating_points import POINT_LABELS as POINTS
from ros2_anomaly.reproduce import pilot as PL

STEP_RUNS = [("P1", "01_freeze_stack_node", 4, 1, 1, True), ("P1", "02_cpu_impulse_stack_node", 1, 1, 1, True),
             ("P1", "03_cpu_step_stack_node", 2, 2, 3, False), ("P1", "04_sham_stack_node", 4, None, None, False),
             ("P2", "01_freeze_stack_node", 1, 1, 2, True), ("P2", "02_cpu_impulse_stack_node", 3, None, None, False),
             ("P2", "03_cpu_step_stack_node", 1, 1, 1, True), ("P3", "01_freeze_stack_node", 2, 1, 1, True),
             ("P3", "02_cpu_impulse_stack_node", 1, 1, 1, True), ("P3", "03_cpu_step_stack_node", 1, 1, 1, True)]
BC_RUNS = [("BC1", "01_corr_link_stack_node", 1, 1, 1, True), ("BC2", "01_corr_link_stack_node", 3, 1, 2, True),
           ("BC3", "01_corr_link_stack_node", 1, 2, 2, False), ("BC4", "01_corr_link_stack_node", 2, 1, 1, True),
           ("BC4", "02_corr_broken_link", 2, 1, 1, True)]


def _judgement():
    rows = []
    for cl, n, runs in ((PL.STEP, 1, STEP_RUNS), (PL.CORRELATION, 7, BC_RUNS), (PL.STEP, 2, STEP_RUNS), (PL.STEP, 3, STEP_RUNS),
                        (PL.STEP, 5, STEP_RUNS)):
        for proc, main in (("gate_and_scale", True), ("fixed_thresholds", False)):
            for p in POINTS:
                for b, folder, nodes, rank, node_rank, success in runs:
                    caught = rank is not None
                    rows.append(dict(entry_number=n, configuration=f"c{n}", fault_class=cl, procedure=proc, main=main, point=p,
                                     run=f"2026-11-02_block{b}__{folder}", block_label=b, target="/a_b", nodes_in_process=nodes,
                                     target_state="read", caught=caught, culprit_rank=rank, culprit_first=caught and rank == 1,
                                     culprit_within_five=caught, injected_node_rank=node_rank,
                                     injected_node_first=caught and node_rank == 1, live_nodes=10, live_culprits=nodes,
                                     random_within_five=0.5, random_node_first=0.1, clean_culprit_rank=5, rise=success,
                                     success=success, success_ties_against=success, cpu_culprit_within_five=False))
    return PL.prepare(pd.DataFrame(rows))


def test_types_come_from_the_folder_and_shams_and_probes_do_not_count():
    R = _judgement()
    assert PL.type_from_folder("2026-11-02_block228__03_cpu_step_stack_node") == "cpu_step_stack_node"
    assert not R[R.type == "sham_stack_node"].counted.any() and R[R.type == "sham_stack_node"].sham.all()
    assert not R[R.type == "corr_broken_link"].counted.any() and R[R.type == "corr_broken_link"].probe.all()


def test_the_criterion_counts_missing_and_unread_runs_as_failures():
    R = _judgement()
    cr = PL.criteria(R)
    assert cr[PL.STEP]["runs"] == 9 and cr[PL.STEP]["successes"] == 7 and cr[PL.STEP]["verdict"] == "generalizes"
    assert cr[PL.CORRELATION]["successes"] == 3
    R.loc[(R.block_label == "BC4") & (R.type == "corr_link_stack_node"), "target_state"] = "missing source"
    assert PL.criteria(R)[PL.CORRELATION]["successes"] == 2 and PL.criteria(R)[PL.CORRELATION]["verdict"] == "inconclusive"
    assert PL.verdict(2, PL.STEP) == "does not generalize" and PL.verdict(1, PL.CORRELATION) == "does not generalize"


def test_which_node_from_the_judgement_and_from_the_table_agree():
    R = _judgement()
    wn = PL.which_node(R)
    assert wn[PL.STEP] == dict(faults=9, caught=7, first=6, shared_caught=2, shared_first=2, alone_caught=5, alone_first=4)
    assert wn[PL.CORRELATION] == dict(faults=4, caught=3, first=2, shared_caught=2, shared_first=1, alone_caught=1, alone_first=1)
    assert PL.which_node_from_table(PL.table_tex(R)) == wn


def test_macros_of_the_pilot():
    m = {n: v for n, v, _ in PL.macros(_judgement())}
    assert m["anoveStepRuns"] == "9" and m["anoveStepSuccess"] == "7" and m["anoveStepInjFirst"] == "6" and m["anoveStepSham"] == "1"
    assert m["anoveCorrRuns"] == "4" and m["anoveCorrSuccess"] == "3"
    assert m["kpfStepPilotCaught"] == "7" and m["kpfCorrPilotCaught"] == "3"
    assert m["wnStepPilotAloneCaught"] == "5" and m["wnCorrPilotSharedFirst"] == "1"


def test_the_command_counts_from_the_table(tmp_path, capsys):
    R = _judgement()
    f = tmp_path / "t.tex"
    f.write_text(PL.table_tex(R))
    assert PL.main(["--table", str(f)]) == 0
    text = capsys.readouterr().out
    assert "\\newcommand{\\wnStepPilotFaults}{9}" in text and "\\newcommand{\\wnCorrPilotAloneFirst}{1}" in text
    j = tmp_path / "j.csv"
    R.drop(columns=["counted", "sham", "probe"]).to_csv(j, index=False)
    assert PL.main(["--judgement", str(j), "--out", str(tmp_path / "o")]) == 0
    assert (tmp_path / "o" / "numbers_pilot.tex").read_text().count("newcommand") == len(PL.macros(R))
