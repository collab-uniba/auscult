"""The cells of a row of Table V from a per-recording judgement (reproduce/table_row.py)."""
import pandas as pd
import pytest

from ros2_anomaly.reports.tables.development import recording_tensors, unit_areas
from ros2_anomaly.evaluation.area import harmonic_mean
from ros2_anomaly.reproduce import table_row as T

POINTS = ("p1over6", "p1over3", "p1", "p6")


def judgement(path, episodes_name="false_episodes_"):
    rows = []
    for m in ("tiago", "tiago_pro", "simulation"):
        for f in range(5):
            for k, event in enumerate((True, True, False)):
                caught = event and k == 0 or (event and f % 2 == 0)
                right = caught and k == 0
                r = dict(procedure="fixed_thresholds", entry="x", fault_class="step", reference="moving24", repetition=0,
                         fold=f, machine=m, boot=f"boot_{f}", run=f"{m}_{f}_{k}", long_clean=not event, event=event,
                         clean_rows=360, clean_hours=1.0)
                for j, p in enumerate(POINTS):
                    r.update({f"{episodes_name}{p}": float(j + (k == 2)), f"alarm_rows_{p}": j, f"caught_{p}": caught,
                              f"right_node_{p}": right, f"delay_{p}": 10.0 if caught else None})
                rows.append(r)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_the_cells_of_a_row(tmp_path):
    d = T.row("x", "step", judgement(tmp_path / "j.csv.gz"))
    # per machine and fold two faults: the first always detected and localized, the second detected on even folds;
    # at one false episode per hour (the third point) 2 + 2 + 3 false episodes in three clean hours
    assert d["detected"] == "24/30"
    assert d["localized"] == "15/30"
    assert d["false_per_hour"] == "2.33"
    a = unit_areas(*recording_tensors(T.file_table(tmp_path / "j.csv.gz")))
    assert d["area_harmonic_full"] == pytest.approx(harmonic_mean(a))


def test_the_names_of_the_false_episodes_do_not_matter(tmp_path):
    a = T.row("x", "step", judgement(tmp_path / "a.csv.gz"))
    b = T.row("x", "step", judgement(tmp_path / "b.csv.gz", episodes_name="episodes_"))
    assert {k: v for k, v in a.items() if k != "judgement"} == {k: v for k, v in b.items() if k != "judgement"}


def test_a_judgement_of_another_class_stops(tmp_path):
    with pytest.raises(SystemExit, match="not broken_correlation"):
        T.row("x", "broken_correlation", judgement(tmp_path / "j.csv.gz"))
