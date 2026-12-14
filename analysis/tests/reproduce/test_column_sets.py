"""The comparison of the column sets: numbers, intervals, macros and table on synthetic per-recording judgements."""
import numpy as np
import pandas as pd
import pytest

from ros2_anomaly.evaluation.episodes import to_file_columns
from ros2_anomaly.evaluation.operating_points import POINT_LABELS
from ros2_anomaly.reproduce import column_sets as C

MACHINES = ("tiago", "tiago_pro", "simulation")


def _table(seed: int, repetitions=(0,)) -> pd.DataFrame:
    """Two boots per machine and fold-pair, a fault run and a clean run per boot."""
    rng = np.random.default_rng(seed)
    rows = []
    for r in repetitions:
        for mi, m in enumerate(MACHINES):
            for b in range(5):
                boot = f"boot_{mi}{b}"
                for kind in ("fault", "clean"):
                    event = kind == "fault"
                    row = dict(repetition=r, fold=b, machine=m, boot=boot, run=f"{boot}__{kind}", long_clean=False,
                               event=event, clean_rows=60, clean_hours=1 / 6)
                    for j, p in enumerate(POINT_LABELS):
                        row[f"episodes_{p}"] = int(rng.integers(0, 2 + j))
                        row[f"right_node_{p}"] = bool(rng.random() < 0.3 + 0.2 * j) if event else np.nan
                    rows.append(row)
    return pd.DataFrame(rows)


def _set_folder(root, label, seed_step, seed_corr):
    f = root / label
    (f / "tables").mkdir(parents=True)
    rows = []
    for cl, entry, seed in (("step", "mahalanobis_node_ledoit_wolf", seed_step), ("step", "mahalanobis_node_plain", seed_step + 1),
                            ("broken_correlation", "pca_whole_window", seed_corr)):
        for unit, s in (("K23", seed), ("K36", seed + 100)):
            to_file_columns(_table(s)).to_csv(f / "tables" / f"{cl}__{entry}__{unit}.csv.gz", index=False)
        # the Mahalanobis baseline of the step reports the unit of Table V, the frozen rule with the fixed thresholds
        u, j = ("K36 (fixed_thresholds)", "K36") if (cl, entry) == ("step", "mahalanobis_node_plain") else ("K23", "K23")
        rows.append(dict(fault_class=cl, entry=entry, value="reported", fold=-1, unit=u, judgement=f"tables/{cl}__{entry}__{j}.csv.gz"))
        for k in range(5):
            u = "K36" if k == 2 else "K23"
            rows.append(dict(fault_class=cl, entry=entry, value="nested", fold=k, unit=u, judgement=f"tables/{cl}__{entry}__{u}.csv.gz"))
    pd.DataFrame(rows).to_csv(f / "choices.csv", index=False)
    return f


def test_a_set_equal_to_s0_differs_by_zero(tmp_path):
    _set_folder(tmp_path, "S0", 1, 7)
    _set_folder(tmp_path, "S4", 1, 7)
    N, D = C.numbers(C.entry_rows(tmp_path, ["S0", "S4"]), resamples=200, seed=3)
    assert len(N) == 12 and len(D) == 6
    assert (D.difference == 0).all() and (D.low == 0).all() and (D.high == 0).all() and (D.outcome == "level").all()
    assert (D.share_positive == 0).all()
    macros, table = C.report(N, D)
    m = {x["name"]: x["value"] for x in macros}
    assert m["\\kccNumPairs"] == "3" and m["\\kccNumLevel"] == "3" and m["\\kccNumBelow"] == "0" and m["\\kccNumAbove"] == "0"
    assert m["\\kccColsThirteen"] == "13" and m["\\kccColsFifteen"] == "15"
    assert m["\\kccStepMahaFifteenNestDiff"] == "0.0"
    assert table.startswith("\\begin{tabularx}") and table.rstrip().endswith("\\end{tabularx}")
    assert table.count("\\\\") == 2 + 6          # two header rows and two sets for three entries
    assert "\\addlinespace[2pt]" in table and "\\midrule\n\\clcorr" not in table


def test_the_numbers_of_a_table_by_hand(tmp_path):
    _set_folder(tmp_path, "S0", 1, 7)
    N, _ = C.numbers(C.entry_rows(tmp_path, ["S0"]), resamples=50, seed=3)
    T = _table(1)
    p = list(POINT_LABELS).index("p1")
    r = N[(N.entry == "mahalanobis_node_ledoit_wolf") & (N.value == "reported")].iloc[0]
    assert r.faults == T.event.sum()
    assert r.caught_p1 == T.loc[T.event, f"right_node_{POINT_LABELS[p]}"].astype(bool).sum()
    assert r.false_per_hour_p1 == pytest.approx(T[f"episodes_{POINT_LABELS[p]}"].sum() / T.clean_hours.sum())
    assert r.area_low <= r.area_harmonic <= r.area_high or np.isnan(r.area_low)


def test_a_nested_choice_takes_fold_k_from_the_unit_of_k(tmp_path):
    f = _set_folder(tmp_path, "S0", 1, 7)
    rows = C.entry_rows(tmp_path, ["S0"])
    rn = rows[0]["Rn"]
    k36 = C.read_table(f / "tables" / "step__mahalanobis_node_ledoit_wolf__K36.csv.gz")
    assert rn[rn.fold == 2].reset_index(drop=True).equals(k36[k36.fold == 2].reset_index(drop=True))
    assert rows[0]["units_in_folds"] == "K23;K23;K36;K23;K23"


def test_choices_without_a_fold_are_refused(tmp_path):
    f = _set_folder(tmp_path, "S0", 1, 7)
    c = pd.read_csv(f / "choices.csv")
    c[~((c.value == "nested") & (c.fold == 4) & (c.entry == "pca_whole_window"))].to_csv(f / "choices.csv", index=False)
    with pytest.raises(ValueError):
        C.read_choices(f)


def test_with_13_columns_the_step_baseline_reports_the_unit_of_table_iv(tmp_path):
    assert C.frozen_unit() == "K36 (fixed_thresholds)"
    for label in ("S0", "S4"):
        f = _set_folder(tmp_path, label, 1, 7)
        c = pd.read_csv(f / "choices.csv")
        at = (c.entry == "mahalanobis_node_plain") & (c.value == "reported")
        c.loc[at, "unit"], c.loc[at, "judgement"] = "K23 (fixed_thresholds)", "tables/step__mahalanobis_node_plain__K23.csv.gz"
        c.to_csv(f / "choices.csv", index=False)
    assert C.entry_rows(tmp_path, ["S4"])[1]["unit"] == "K23 (fixed_thresholds)"      # a wider set chooses in the set
    with pytest.raises(ValueError):
        C.entry_rows(tmp_path, ["S0"])


def test_the_rebuild_writes_macros_table_and_sources(tmp_path):
    sets = tmp_path / "sets"
    _set_folder(sets, "S0", 1, 7)
    _set_folder(sets, "S1", 2, 8)
    pd.DataFrame([dict(entry="gradient_boosted_trees", nested=0.042882)]).to_csv(sets / "S0" / "table_iv_nested.csv", index=False)
    assert C.main(["rebuild", "--sets", str(sets), "--out", str(tmp_path / "out"), "--resamples", "200"]) == 0
    tex = (tmp_path / "out" / "report" / "numbers_column_sets.tex").read_text()
    assert "\\newcommand{\\kccCorrTreesThirteenNestTabIV}{4}" in tex
    assert "\\newcommand{\\kccStepMahaTwentyNestDiffLo}{" in tex
    src = pd.read_csv(tmp_path / "out" / "report" / "macro_sources.csv")
    assert list(src.columns) == ["name", "value", "meaning", "source"] and src.name.is_unique
    with pytest.raises(ValueError):
        C.labels_in(tmp_path / "out")


def test_signs_and_counts_as_the_tables_print_them():
    assert C.signed(-1.25, 1) == "$-$1.2" and C.signed(3.0, 0) == "3" and C.signed(-0.04, 1) == "$-$0.0"
    assert C.count(23.25) == "23.25" and C.count(24.0) == "24" and C.count(22.5) == "22.5"
