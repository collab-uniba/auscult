"""The training curve of a Slow Drift model skips the entry that deep_tcn appends as a whole list."""
import json

from ros2_anomaly.orchestration.worker import write_training_curve


def test_curve_skips_the_appended_history_list(tmp_path):
    history = [(0, 1.0, 0.5), (1, 0.75, None)]
    history = history + [list(history)]
    f = tmp_path / "curve.jsonl"
    write_training_curve(f, history, "l3_tcn_ae_s0")
    rows = [json.loads(x) for x in f.read_text().splitlines()]
    assert rows == [dict(name="l3_tcn_ae_s0", step=0, loss=1.0, val=0.5),
                    dict(name="l3_tcn_ae_s0", step=1, loss=0.75, val=None)]


def test_curve_appends_to_an_existing_file(tmp_path):
    f = tmp_path / "curve.jsonl"
    write_training_curve(f, [(0, 2.0, 1.0)], "a")
    write_training_curve(f, [(3, 1.5, 0.5)], "b")
    assert [json.loads(x)["name"] for x in f.read_text().splitlines()] == ["a", "b"]
