"""The identity lane: every name it writes is public, and its input goes through the reader of the deposit."""

import pandas as pd
import pytest

from ros2_anomaly.data import identity_lane as lane
from ros2_anomaly.data import names


@pytest.fixture(autouse=True)
def public_names_only(monkeypatch):
    monkeypatch.delenv(names.LEGACY_ENV, raising=False)
    names.clear_cache()
    yield
    names.clear_cache()


def _frame(windows=60):
    rows = []

    def node(name, pid, first, last, zombie=()):
        for w in range(first, last + 1):
            rows.append(dict(window_id=w, node_name=name, pid=0 if w in zombie else pid, cb_count=5, rss_mb_mean=10.0))

    for i in range(10):
        node(f"/n{i}", 100 + i, 0, windows - 1)
    node("/talker", 500, 0, 20)
    node("unknown_500", -1, 22, windows - 1)
    node("/zombie_node", 600, 0, windows - 1, zombie=range(20, 26))
    node("/creep_probe", 700, 10, windows - 1)
    node("unknown_700", -1, 30, windows - 1)
    node("/_ros2cli_42", 800, 15, 18)
    node("unknown_9999", -1, 40, windows - 1)
    node("/collector_graph_snapshot", 900, 5, windows - 1)
    for i in range(5):
        node(f"/m{i}", 950 + i, 45, windows - 1)
    return pd.DataFrame(rows)


def test_every_event_type_and_every_written_name_is_public():
    events, counts = lane.analyse_run(_frame(), "2026-01-01_block900__01_saturate_mem")
    assert {e["type"] for e in events} == {"MASS_EVENT", "RESPAWN", "BIRTH", "DEATH", "ZOMBIE", "STITCH"}
    vocab = names.public_names("output_key")
    for c in lane.EVENT_COLUMNS + list(counts):
        assert c in vocab, c
    for e in events:
        assert set(e) == set(lane.EVENT_COLUMNS)
        assert e["type"] in vocab and e["severity"] in vocab, e
        for part in e["node_class"].split(":"):
            assert part in vocab, e
    assert "events_<run>.csv" in vocab and "summary.csv" in vocab


def test_the_classes_and_severities_of_the_nodes():
    events, _ = lane.analyse_run(_frame(), "r")
    births = {e["node"]: (e["node_class"], e["severity"]) for e in events if e["type"] == "BIRTH"}
    assert births["/creep_probe"] == ("dummy_node", "expected")
    assert births["/_ros2cli_42"] == ("ephemeral", "expected")
    assert births["/collector_graph_snapshot"] == ("infrastructure", "expected")
    assert births["unknown_700"] == ("continuation:dummy_node", "expected")
    assert births["unknown_9999"] == ("unknown", "to_triage")
    respawn = [e for e in events if e["type"] == "RESPAWN"]
    assert [(e["node"], e["first_window"], e["last_window"]) for e in respawn] == [("/talker", 20, 22)]


def test_the_run_label_of_a_deposit_run_and_of_a_dataset_session(tmp_path):
    run = tmp_path / "tiago" / "2026-01-01_block900" / "01_saturate_mem" / "traces" / "session_1"
    run.mkdir(parents=True)
    assert lane.run_label(run / "aggregated_000.csv") == "2026-01-01_block900__01_saturate_mem"
    session = tmp_path / "sessions" / "2026-01-01_block900__01_saturate_mem__test"
    session.mkdir(parents=True)
    assert lane.run_label(session / "aggregated_000.csv") == session.name


def test_an_unknown_name_stops_the_reading(tmp_path):
    run = tmp_path / "tiago" / "2026-01-01_block900" / "01_not_a_run_type" / "traces" / "session_1"
    run.mkdir(parents=True)
    with pytest.raises(names.UnknownName):
        lane.run_label(run / "aggregated_000.csv")
    good = tmp_path / "good.csv"
    good.write_text("window_id,node_name,pid,cb_count,rss_mb_mean\n0,/a,1,1,1.0\n")
    assert list(lane.load_run(good).columns) == ["window_id", "node_name", "pid", "cb_count", "rss_mb_mean"]
    bad = tmp_path / "bad.csv"
    bad.write_text("window_id,node_name,pid,cb_count,rss_mb_mean,not_a_column\n0,/a,1,1,1.0,0\n")
    with pytest.raises(names.UnknownName):
        lane.load_run(bad)
