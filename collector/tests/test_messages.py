"""What a new recording writes about its clock, and what the screen shows: generic and in English since 2.2.0, while
the names that the recorded sessions carry (the key `clock_sorgente`, the values of `trace_disabled_reason`) stay."""

import json

import pytest

from ros2_collector import __version__
from ros2_collector import cli
from ros2_collector.state import CLOCK_SOURCE


ITALIAN_WORDS = ("orologio", "macchina", "robot", "server", "ore", "indietro")


def test_clock_source_is_generic_english():
    text = CLOCK_SOURCE.lower()
    assert "clock_realtime" in text
    assert not any(w in text.split() for w in ITALIAN_WORDS)
    assert "two hours" not in text


def test_sidecars_keep_the_key_of_schema_2(tmp_path):
    from ros2_collector.config import load_config
    from ros2_collector.state import SharedState
    state = SharedState(load_config(None, {}))
    state.write_node_pid_map(tmp_path)
    state.write_tombstones(tmp_path)
    for name in ("node_pid_map.json", "tombstones.json"):
        doc = json.loads((tmp_path / name).read_text())
        assert doc["schema_version"] == 2
        assert doc["clock_sorgente"] == CLOCK_SOURCE


def test_trace_off_reason_is_shown_in_english():
    assert cli.shown_reason("opzione --no-trace") == "--no-trace"
    assert cli.shown_reason("trace.enabled=false nel config") == "trace.enabled=false in the configuration"
    assert cli.shown_reason("a reason of the user") == "a reason of the user"


def test_version_names_the_command(capsys, monkeypatch):
    monkeypatch.setattr("sys.argv", ["anything", "--version"])
    with pytest.raises(SystemExit):
        cli.parse_args()
    assert capsys.readouterr().out.strip() == f"ros2-collector {__version__}"
