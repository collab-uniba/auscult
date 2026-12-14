"""The development runs of the bench files rebuilt from the deposit come in the order of the manifest of each dataset,
machine by machine, as in the bench files of the launch (the long clean runs, which the builder adds last, last)."""
import json

from ros2_anomaly.reproduce import development_bench as DB


def dataset(root, machine, runs, folds):
    folder = root / machine
    folder.mkdir(parents=True)
    (folder / "manifest.json").write_text(json.dumps({"runs": {r: {"machine": machine} for r in runs}}))
    (folder / "folds.json").write_text(json.dumps(folds))


def test_the_runs_come_in_the_order_of_the_manifest(tmp_path):
    dataset(tmp_path, "tiago", ["2026-09-28_block143__01_cpu_creep", "2026-09-23_block141__long_clean"],
            {"boot_2": ["2026-09-28_block143__01_cpu_creep"], "boot_1": ["2026-09-23_block141__long_clean"]})
    dataset(tmp_path, "simulation", ["2026-09-19_block120__02_freeze_stack_node"],
            {"boot_3": ["2026-09-19_block120__02_freeze_stack_node"]})
    assignment = {"forbidden": {"sealed": {"blocks": [999]}},
                  "machines": {"tiago": {"fold": {"boot_1": 0, "boot_2": 1}, "blocks": {"boot_1": [141], "boot_2": [143]}},
                               "simulation": {"fold": {"boot_3": 4}, "blocks": {"boot_3": [120]}}}}
    runs = DB.development_runs(tmp_path, assignment)
    assert list(runs) == ["2026-09-28_block143__01_cpu_creep", "2026-09-23_block141__long_clean",
                          "2026-09-19_block120__02_freeze_stack_node"]
    assert runs["2026-09-23_block141__long_clean"] == ("boot_1", "tiago", 0)
    assert DB.boot_labels(runs) == {"boot_1": "boot_00", "boot_2": "boot_01", "boot_3": "boot_02"}
