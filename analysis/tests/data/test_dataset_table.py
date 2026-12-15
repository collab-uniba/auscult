"""ros2_anomaly.data.dataset_table: Table III from the block and run tables of the deposit, on a synthetic deposit."""

from pathlib import Path

from ros2_anomaly.data import dataset_table as DT

BLOCKS = ("machine\tblock\tdate\tfolder\tboot\trole\thours_usable\n"
          "tiago\t1\t2026-09-01\ttiago/2026-09-01_block1\tboot_a\tdevelopment\t2.0\n"
          "tiago\t2\t2026-09-01\ttiago/2026-09-01_block2\tboot_a\tdevelopment\t1.5\n"
          "tiago\t3\t2026-09-02\ttiago/2026-09-02_block3\tboot_b\theld_out\t1.0\n"
          "tiago\t4\t2026-09-03\ttiago/2026-09-03_block4\t-\tpilot\t3.0\n"
          "simulation\t5\t2026-09-04\tsimulation/2026-09-04_block5\tboot_c\tdevelopment\t0.25\n")
RUNS = ("machine\tblock\tboot\trole\trun\tfamily\tkept_by_analysis\n"
        "tiago\t1\tboot_a\tdevelopment\t01\tabrupt\tyes\n"
        "tiago\t1\tboot_a\tdevelopment\t02\tsham\tyes\n"
        "tiago\t2\tboot_a\tdevelopment\t01\tsaturation\tno\n"
        "tiago\t3\tboot_b\theld_out\t01\tcorrelation\tyes\n"
        "tiago\t4\t-\tpilot\t01\tabrupt\tyes\n"
        "simulation\t5\tboot_c\tdevelopment\t01\tclean\tyes\n")


def test_table_iii_counts_sessions_kept_runs_and_usable_hours(tmp_path: Path):
    (tmp_path / "blocks.tsv").write_text(BLOCKS)
    (tmp_path / "runs.tsv").write_text(RUNS)
    t = DT.table_iii(tmp_path)
    assert t["sessions"] == {"tiago": 2, "tiago_pro": 0, "simulation": 1}
    assert t["held_out"] == {"tiago": 1, "tiago_pro": 0, "simulation": 0}
    assert t["families"][("tiago", "abrupt")] == 1          # the pilot run is not part of the dataset
    assert t["families"][("tiago", "saturation")] == 0      # a run the analysis does not keep
    assert t["families"][("tiago", "sham")] == 1
    assert t["families"][("simulation", "clean")] == 1
    assert abs(t["hours"]["tiago"] - 4.5) < 1e-9


def test_main_prints_the_table(tmp_path: Path, capsys):
    (tmp_path / "blocks.tsv").write_text(BLOCKS)
    (tmp_path / "runs.tsv").write_text(RUNS)
    assert DT.main([str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "Sessions" in out and "Fault-free runs" in out
    assert "sessions 3, usable hours 4.8, injected faults 2, held-out sessions 1" in out


def test_main_on_a_folder_without_the_tables_says_what_is_missing(tmp_path: Path, capsys):
    assert DT.main([str(tmp_path)]) == 2
    err = capsys.readouterr().err
    assert "no blocks.tsv and no runs.tsv" in err and "REPRODUCE.md" in err
