"""The five entries of each class in the main tables: placement, reduction of a table, names of the Slow Drift macros."""

import pandas as pd
import pytest

from ros2_anomaly.reports import five_best

AREAS = {"step": {"1": 90, "2": 80, "3": 70, "4": 60, "5": 50, "N": 40},
         "broken_correlation": {"1": 61, "2": 56, "3": 48, "4": 47, "5": 44, "N": 39},
         "slow_drift": {"1": 82, "2": 41, "3": 27, "4": 25, "5": 20, "N": 31}}


def shortlist(areas=AREAS):
    return pd.DataFrame([dict(place=p, area_harmonic=a, **{"class": c}) for c, v in areas.items() for p, a in v.items()])


def row(mark, place, text, first=False):
    lead = (f"\\cl{mark}~{place}" if first else f"\\phantom{{\\cl{mark}}}~{place}")
    return f"{lead} & {text} & 1 & 2 \\\\"


def six_table():
    rows = [r"\begin{tabular}{l l r r}", r"\toprule", r"\multicolumn{4}{@{}l}{\emph{step}} \\"]
    rows += [row("step", p, f"model {p}", p == "1") for p in ("1", "2", "3", "4", "5")]
    rows += [r"\addlinespace[2pt]", row("step", "N", "name free"), r"\midrule"]
    drift = []
    for p in ("1", "2", "3", "4", "5", "N"):
        drift += [row("drift", p, f"drift {p}", p == "1"), r" & second threshold & 3 & 4 \\", r"\addlinespace[1pt]"]
    rows += drift[:-1] + [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(rows) + "\n"


def test_placement_is_the_one_of_the_paper():
    where = five_best.placement(shortlist())
    assert [where[("step", p)] for p in five_best.PLACES] == ["1", "2", "3", "4", "5", None]
    assert [where[("drift", p)] for p in five_best.PLACES] == ["1", "2", "4", "5", None, "3"]


def test_another_order_of_the_areas_stops_the_generator():
    areas = {c: dict(v) for c, v in AREAS.items()}
    areas["step"]["1"], areas["step"]["2"] = 80, 90
    with pytest.raises(AssertionError):
        five_best.placement(shortlist(areas))


def test_main_table_drops_the_sixth_entry_and_renumbers_the_slow_drift():
    six = six_table()
    five = five_best.main_table(six, five_best.placement(shortlist()))
    assert "name free" not in five and r"\addlinespace[2pt]" not in five
    assert "drift 5" not in five
    order = [line.split(" & ")[1] for line in five.splitlines() if "drift" in line and "~" in line.split(" & ")[0]]
    assert order == ["drift 1", "drift 2", "drift N", "drift 3", "drift 4"]
    assert r"\phantom{\cldrift}~3 & drift N" in five and r"\phantom{\cldrift}~5 & drift 4" in five
    assert five.count("second threshold") == 5
    assert five_best.entries_by_class(five) == {"step": ["1", "2", "3", "4", "5"], "drift": ["1", "2", "3", "4", "5"]}


def test_a_table_with_only_the_sixth_entry_has_no_main_table():
    six = "\n".join([r"\toprule", row("step", "N", "name free", True), r"\bottomrule"]) + "\n"
    assert five_best.main_table(six, five_best.placement(shortlist())) is None


def test_slow_drift_macro_names_and_texts():
    assert five_best.drift_macro_name("nDriftNArea") == "nDriftThreeArea"
    assert five_best.drift_macro_name("cDriftFive") == "cDriftSix"
    assert five_best.drift_macro_name("cDriftNone") == "cDriftNone"
    assert five_best.drift_macro_name("cStepNArea") == "cStepNArea"
    assert five_best.drift_macros_in_text(r"\nDriftFourArea and 'nDriftThree'") == r"\nDriftFiveArea and 'nDriftFour'"


def test_supplementary_text_keeps_the_order_and_leaves_out_the_three_classes_table():
    text = five_best.supplementary_text({"tables/tab_sealed_lead_drift", "tables/tab_shortlist_dev", "tables/tab_sealed_by_machine"})
    inputs = [line for line in text.splitlines() if line.startswith(r"\input")]
    assert inputs == [r"\input{supplementary/tables/tab_shortlist_dev}", r"\input{supplementary/tables/tab_sealed_lead_drift}"]


# ---- the shortlists judged outside development
def test_the_committed_shortlist_reads_with_the_placement_of_the_paper():
    """The generators outside development read configs/alarms/shortlist_outside_development.csv by default: six entries
    per class, with the placement of the paper."""
    L = five_best.read_shortlist()
    assert list(L.groupby("class").size().sort_index().items()) == [("broken_correlation", 6), ("slow_drift", 6), ("step", 6)]
    five_best.placement(L)


def test_a_shortlist_with_the_class_names_of_the_development_generator_reads_the_same(tmp_path):
    L = pd.read_csv(five_best.OUTSIDE_DEVELOPMENT_SHORTLIST, dtype={"place": str})
    names = {v: k for k, v in five_best.CLASS_CODE.items()}
    L.assign(**{"class": L["class"].map(names)}).to_csv(tmp_path / "shortlist.csv", index=False)
    pd.testing.assert_frame_equal(five_best.read_shortlist(tmp_path / "shortlist.csv"), five_best.read_shortlist())
    L.assign(**{"class": "Steps"}).to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(ValueError, match="unknown classes"):
        five_best.read_shortlist(tmp_path / "bad.csv")
