"""Tests of the session cap on a synthetic recording whose clock profile is known by construction: 981 windows of
10 s, 3.8 GHz for the first 20 minutes, 3.7 GHz up to minute 120 and 3.6 GHz after, with isolated readings above
and below the level, several rows (nodes) per window carrying the same machine reading."""

from __future__ import annotations

import csv
import json

import pytest

from ros2_anomaly.instrument import session_cap


def clock_of(window: int) -> float:
    level = 3.8 if window <= 120 else (3.7 if window <= 720 else 3.6)
    if window % 97 == 0:
        return round(level + 0.2, 1)
    if window % 89 == 0:
        return round(level - 0.4, 1)
    return level


def write_recording(path, windows=range(1, 982), nodes=("/a", "/b", "/c"), mixed=None):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["window_start", "window_id", "node_name", "global_cpu_pct", "cpu_freq_ghz"])
        for i in windows:
            for n in nodes:
                value = clock_of(i)
                if mixed is not None and i == mixed and n == nodes[-1]:
                    value = 0
                w.writerow([f"t{i}", i, n, 10.0, value])
    return path


def test_profile_of_the_recording(tmp_path):
    s = session_cap.summary(session_cap.read_clock([write_recording(tmp_path / "rec.csv")]))
    assert (s["n_windows"], s["first_window"], s["last_window"], s["contiguous"]) == (981, 1, 981, True)
    assert s["duration_min"] == 163.5
    assert (s["start_median_ghz"], s["end_median_ghz"]) == (3.8, 3.6)
    assert [b["median_ghz"] for b in s["blocks"]] == [3.8, 3.7, 3.7, 3.7, 3.7, 3.7, 3.6, 3.6, 3.6]
    assert [b["windows"] for b in s["blocks"]] == [120] * 8 + [21]
    assert s["end_level_first_block_start_min"] == 120.0
    assert (s["min_ghz"], s["max_ghz"]) == (3.2, 4.0)


def test_parts_of_one_recording(tmp_path):
    a = write_recording(tmp_path / "a.csv", windows=range(1, 500))
    b = write_recording(tmp_path / "b.csv", windows=range(500, 982))
    whole = session_cap.summary(session_cap.read_clock([write_recording(tmp_path / "rec.csv")]))
    assert session_cap.summary(session_cap.read_clock([a, b])) == whole


def test_rows_without_a_reading_are_left_out(tmp_path):
    counts = {}
    clock = session_cap.read_clock([write_recording(tmp_path / "rec.csv", mixed=7)], counts=counts)
    assert clock[7] == clock_of(7) and counts == {"rows_read": 2943, "rows_without_reading": 1}
    whole = session_cap.summary(session_cap.read_clock([write_recording(tmp_path / "all.csv")]))
    assert session_cap.summary(clock) == whole


def test_a_window_with_two_readings_stops_the_reading(tmp_path):
    path = write_recording(tmp_path / "rec.csv", mixed=7)
    text = path.read_text().splitlines()
    i = next(k for k, line in enumerate(text) if line.startswith("t7,7,/c,"))
    text[i] = "t7,7,/c,10.0,3.1"
    path.write_text("\n".join(text) + "\n")
    with pytest.raises(session_cap.MixedClock, match="window 7"):
        session_cap.read_clock([path])


def test_gaps_are_reported(tmp_path):
    windows = [w for w in range(1, 982) if w != 400]
    s = session_cap.summary(session_cap.read_clock([write_recording(tmp_path / "rec.csv", windows=windows)]))
    assert s["contiguous"] is False and s["n_windows"] == 980
    assert "with gaps" in session_cap.report(s)


def test_an_empty_cell_is_left_out_like_a_zero(tmp_path):
    path = write_recording(tmp_path / "rec.csv", mixed=7)
    text = path.read_text().replace("t9,9,/b,10.0,3.8\n", "t9,9,/b,10.0,\n")
    path.write_text(text)
    counts = {}
    clock = session_cap.read_clock([path], counts=counts)
    assert counts["rows_without_reading"] == 2 and clock[9] == 3.8


def test_command_line(tmp_path, capsys):
    rec = write_recording(tmp_path / "rec.csv")
    assert session_cap.main([str(rec), "--json", str(tmp_path / "cap.json")]) == 0
    assert "163.5 minutes" in capsys.readouterr().out
    assert json.loads((tmp_path / "cap.json").read_text())["end_median_ghz"] == 3.6


def test_command_line_reports_the_rows_left_out(tmp_path, capsys):
    rec = write_recording(tmp_path / "rec.csv", mixed=7)
    assert session_cap.main([str(rec), "--json", str(tmp_path / "cap.json")]) == 0
    assert "rows read 2943; rows without a reading of the clock (empty or zero, the unattributed rows) left out 1" in capsys.readouterr().out
    js = json.loads((tmp_path / "cap.json").read_text())
    assert (js["rows_read"], js["rows_without_reading"]) == (2943, 1)
