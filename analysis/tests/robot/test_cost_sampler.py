"""Tests of robot/cost_sampler.py with a fake psutil, a fake clock and a fake date.

The sampler measures the live machine, so here everything it reads is fake and constant: the classification of the
processes (instrument, background, rest), the exclusion of itself, the names of the file, of the columns and of the
first comment line (the names of the archive, which the deposit translates), and the values of one row.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest

from ros2_anomaly.config import REPO_ROOT

SAMPLER = REPO_ROOT / "robot" / "cost_sampler.py"
MIB = 1048576.0


class _Clock:
    def __init__(self):
        self.t = 0.0

    def monotonic(self):
        return self.t

    def sleep(self, s):
        self.t += max(0.0, float(s))


def _fake_psutil(own_pid: int, clock: _Clock):
    ps = types.ModuleType("psutil")

    class NoSuchProcess(Exception):
        pass

    class AccessDenied(Exception):
        pass

    class Proc:
        def __init__(self, pid, cmd, cpu, rss_mb, deny=False, gone=False):
            self.pid, self._cmd, self._cpu, self._rss, self._deny, self._gone = pid, cmd, cpu, rss_mb, deny, gone

        def cmdline(self):
            if self._deny:
                raise AccessDenied()
            return self._cmd

        def name(self):
            return "unnamed"

        def cpu_percent(self, interval=None):
            if self._gone:
                raise NoSuchProcess()
            return self._cpu

        def memory_info(self):
            return types.SimpleNamespace(rss=self._rss * MIB)

    procs = [
        Proc(own_pid, ["python3", "anything"], 50.0, 99.0),                       # itself, by pid
        Proc(11, ["python3", "/repo/robot/cost_sampler.py", "--out", "x"], 50.0, 99.0),  # another sampler
        Proc(12, ["python3", "-m", "ros2_collector", "--disk"], 4.0, 300.0),      # instrument
        Proc(13, ["lttng-sessiond", "--daemonize"], 1.0, 40.0),                   # instrument
        Proc(14, ["python3", "/repo/ros2/baseline_orchestrator/orchestrator_v2.py"], 2.0, 80.0),  # background
        Proc(15, ["/opt/ros/humble/lib/move_group/move_group"], 9.0, 450.0),      # rest
        Proc(16, [], 0.5, 5.0),                                                   # rest, by name
        Proc(17, ["secret"], 7.0, 7.0, deny=True),                               # cmdline refused: skipped
        Proc(18, ["python3", "short_lived.py"], 7.0, 7.0, gone=True),            # vanished: skipped
    ]
    ps.NoSuchProcess, ps.AccessDenied = NoSuchProcess, AccessDenied
    ps.process_iter = lambda attrs=None: iter(list(procs))
    ps.cpu_percent = lambda interval=None: 37.5
    ps.cpu_count = lambda logical=True: 16
    ps.disk_io_counters = lambda: types.SimpleNamespace(write_bytes=int(clock.t * 2 * MIB))
    ps.virtual_memory = lambda: types.SimpleNamespace(total=31709.0 * MIB, used=9000.0 * MIB,
                                                      available=22000.0 * MIB, shared=612.0 * MIB)
    return ps


class _Now:
    def __init__(self, t):
        self.t = t

    def isoformat(self):
        return f"T+{self.t:.0f}"


@pytest.fixture()
def run_sampler(monkeypatch, tmp_path):
    def run(seconds=3):
        clock = _Clock()
        import os
        monkeypatch.setitem(sys.modules, "psutil", _fake_psutil(os.getpid(), clock))
        spec = importlib.util.spec_from_file_location("cost_sampler_under_test", SAMPLER)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        monkeypatch.setattr(mod, "time", types.SimpleNamespace(monotonic=clock.monotonic, sleep=clock.sleep))
        monkeypatch.setattr(mod, "datetime", types.SimpleNamespace(now=lambda tz=None: _Now(clock.t)))
        out = tmp_path / "campione_02_acceso.tsv"
        monkeypatch.setattr(sys, "argv", [str(SAMPLER), "--out", str(out), "--etichetta", "02_acceso",
                                          "--secondi", str(seconds), "--periodo", "1.0"])
        mod.main()
        return out.read_text().splitlines()
    return run


def test_names_of_the_archive(run_sampler):
    lines = run_sampler()
    assert lines[0] == "# etichetta=02_acceso inizio=T+1 periodo_s=1.0 n_cpu=16 mem_totale_mb=31709.0"
    assert lines[1].split("\t") == [
        "t_iso", "cpu_tot_pct", "cpu_strumento_pct", "cpu_sfondo_pct", "cpu_resto_pct",
        "rss_strumento_mb", "rss_resto_mb", "scritti_mb", "mem_usata_mb", "mem_disponib_mb",
        "mem_condivisa_mb", "n_proc"]


def test_one_row_per_second_with_the_classification(run_sampler):
    lines = run_sampler(seconds=3)
    rows = [r.split("\t") for r in lines[2:]]
    assert len(rows) == 3
    # instrument: collector 4.0 + lttng-sessiond 1.0; background: the orchestrator 2.0;
    # rest: move_group 9.0 + the process without a command line 0.5. The sampler itself (by pid and by
    # file name), the refused command line and the vanished process are not counted.
    first = rows[0]
    assert first == ["T+1", "37.5", "5.0", "2.0", "9.5", "340.0", "455.0", "2.0",
                     "9000.0", "22000.0", "612.0", "5"]
    # bytes written: cumulative since the start of the sampler (the priming round, one second before the first
    # row), 2 MiB per second of the fake disk
    assert [r[7] for r in rows] == ["2.0", "4.0", "6.0"]
    assert [r[0] for r in rows] == ["T+1", "T+2", "T+3"]
