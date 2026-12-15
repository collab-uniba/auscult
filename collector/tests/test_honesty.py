"""Tests of output schema 2 (the `onesta` section of the configuration).

They cover, without ROS 2 and without a robot:
  - NA versus zero: callback fields empty when the channel never measured, zeros when the channel is alive;
  - schema 1 unchanged: with schema 2 off the row is the schema 1 row;
  - conditional and declared substring match;
  - shared PIDs declared (`psutil_condiviso`) instead of copied silently;
  - tombstones (tombstones.json) and name -> PID map with time validity;
  - generation counter at the rebirth of the nodes;
  - graph.json with a fake rclpy (mock) and behaviour without rclpy.

Run with: PYTHONPATH=src python3 -m pytest tests/test_honesty.py -v
"""

import copy
import json
import types

from ros2_collector.config import (AGG_COLUMNS, AGG_COLUMNS_V2,
                                   DEFAULT_CONFIG, load_config)
from ros2_collector.discovery import _find_node_pid
from ros2_collector.state import SharedState
from ros2_collector.window_flusher import WindowFlusher


class ListWriter:
    """Collects the rows instead of writing them to a file."""

    def __init__(self):
        self.rows = []

    def write_row(self, row):
        self.rows.append(row)

    def write_rows(self, rows):
        self.rows.extend(rows)


def honest_config():
    c = copy.deepcopy(DEFAULT_CONFIG)
    c["onesta"]["enabled"] = True
    return c


def flush_first_window(state):
    flusher = WindowFlusher(state, ListWriter(), None)
    flusher._flush_window(0)
    return {r["node_name"]: r for r in flusher.agg_writer.rows}


# ═══════════════════════════════════════════════════════════
# Config: normalisation and columns
# ═══════════════════════════════════════════════════════════

class TestHonestyConfig:
    def test_default_is_on(self):
        """Output schema 2 is the default since 2.2.0, as in every recorded session; schema 1 needs onesta: false."""
        config = load_config(None, {})
        assert config["onesta"]["enabled"] is True
        assert load_config(None, {"onesta": False})["onesta"]["enabled"] is False

    def test_plain_boolean_normalised(self):
        config = load_config(None, {"onesta": True})
        assert config["onesta"]["enabled"] is True
        assert "generation_gap_seconds" in config["onesta"]

    def test_v2_columns_extend_the_old_ones_at_the_end(self):
        # Backward compatibility: same columns, same order, two at the end.
        assert AGG_COLUMNS_V2[:len(AGG_COLUMNS)] == AGG_COLUMNS
        assert AGG_COLUMNS_V2[-2:] == ["attribution_source", "generation"]


# ═══════════════════════════════════════════════════════════
# NA versus zero
# ═══════════════════════════════════════════════════════════

class TestNaVersusZero:
    def setup_method(self):
        self.state = SharedState(honest_config())
        self.state.node_pid_map = {"/alive": 100, "/ghost": 200}

    def test_channel_never_measured_comes_out_na(self):
        # /ghost has only psutil samples: it is an rclpy node without tracepoints. Its callback fields must be empty, not fake zeros.
        self.state.windows[0]["/ghost"].cpu_samples.append(2.0)
        rows = flush_first_window(self.state)
        r = rows["/ghost"]
        for field in ("cb_count", "cb_mean_us", "cb_p95_us",
                      "cb_cpu_time_us", "cb_cpu_share", "pub_count"):
            assert r[field] == "", field
        assert r["attribution_source"].startswith("cb=assente|")

    def test_live_channel_with_events_comes_out_numeric(self):
        self.state.nodes_cb_measured.add("/alive")
        nwd = self.state.windows[0]["/alive"]
        nwd.cb_count = 3
        nwd.cb_durations_us.extend([10.0, 20.0, 30.0])
        nwd.cpu_samples.append(1.0)
        rows = flush_first_window(self.state)
        r = rows["/alive"]
        assert r["cb_count"] == 3
        assert r["cb_mean_us"] == 20.0
        assert r["attribution_source"].startswith("cb=lttng_ust|")

    def test_live_channel_silent_window_measured_zero(self):
        # The node measured in the session but in this window it has no callbacks: the count 0 is a measurement, the duration statistics over zero samples are not.
        self.state.nodes_cb_measured.add("/alive")
        self.state.windows[0]["/alive"].cpu_samples.append(1.0)
        rows = flush_first_window(self.state)
        r = rows["/alive"]
        assert r["cb_count"] == 0
        assert r["cb_mean_us"] == ""
        assert r["cb_p99_us"] == ""
        assert r["cb_cpu_time_us"] == 0.0

    def test_missing_psutil_comes_out_na(self):
        self.state.nodes_cb_measured.add("/alive")
        nwd = self.state.windows[0]["/alive"]
        nwd.cb_count = 1
        nwd.cb_durations_us.append(5.0)
        rows = flush_first_window(self.state)
        r = rows["/alive"]
        assert r["cpu_pct_mean"] == ""
        assert r["rss_mb_mean"] == ""
        assert r["attribution_source"].endswith("|sys=assente")

    def test_inactive_gpu_comes_out_na(self):
        self.state.windows[0]["/ghost"].cpu_samples.append(2.0)
        rows = flush_first_window(self.state)
        assert rows["/ghost"]["gpu_util_pct"] == ""


# ═══════════════════════════════════════════════════════════
# Schema 1 unchanged
# ═══════════════════════════════════════════════════════════

class TestSchema1Unchanged:
    def test_honesty_off_row_is_schema_1(self):
        state = SharedState(load_config(None, {"onesta": False}))
        state.node_pid_map = {"/ghost": 200}
        state.windows[0]["/ghost"].cpu_samples.append(2.0)
        rows = flush_first_window(state)
        r = rows["/ghost"]
        # The zeros of schema 1 stay zeros, no new column.
        assert r["cb_count"] == 0
        assert r["cb_mean_us"] == 0.0
        assert r["pub_count"] == 0
        assert "attribution_source" not in r
        assert "generation" not in r
        assert set(r.keys()) == set(AGG_COLUMNS)


# ═══════════════════════════════════════════════════════════
# Conditional substring match
# ═══════════════════════════════════════════════════════════

class FakeProc:
    def __init__(self, pid, cmdline, name=""):
        self.info = {"pid": pid, "cmdline": cmdline, "name": name}


class TestConditionalSubstring:
    def test_exact_match_beats_substring(self):
        procs = [
            FakeProc(10, ["/usr/bin/wrapper", "--serve", "amcl"], "wrapper"),
            FakeProc(20, ["/opt/ros/bin/amcl"], "amcl"),
        ]
        pid, match = _find_node_pid("/amcl", procs=procs)
        assert pid == 20
        assert match == "esatto"

    def test_ros_args_beats_substring(self):
        procs = [
            FakeProc(10, ["/usr/bin/wrapper", "--serve", "amcl"], "wrapper"),
            FakeProc(30, ["component_container", "--ros-args", "-r",
                          "__node:=amcl"], "component_c"),
        ]
        pid, match = _find_node_pid("/amcl", procs=procs)
        assert pid == 30
        assert match == "ros_args"

    def test_substring_only_when_nothing_better(self):
        # The /controller_manager case: no process with an exact match, the wrapper wins by substring and declares it.
        procs = [
            FakeProc(10, ["/usr/bin/controller_manager_wrapper"], "wrapper"),
        ]
        pid, match = _find_node_pid("/controller_manager", procs=procs)
        assert pid == 10
        assert match == "sottostringa"

    def test_no_match(self):
        pid, match = _find_node_pid("/missing", procs=[])
        assert pid is None and match is None

    def test_substring_declared_in_attribution_source(self):
        state = SharedState(honest_config())
        state.register_node_mapping("/controller_manager", 10, "discovery_cli",
                                    match_kind="sottostringa")
        state.windows[0]["/controller_manager"].cpu_samples.append(1.0)
        rows = flush_first_window(state)
        attr = rows["/controller_manager"]["attribution_source"]
        assert attr.endswith("sys=psutil_diretto_sottostringa")


# ═══════════════════════════════════════════════════════════
# Declared shared PIDs
# ═══════════════════════════════════════════════════════════

class TestSharedPids:
    def test_sharing_declared_on_every_row(self):
        state = SharedState(honest_config())
        state.register_node_mapping("/head_controller", 100, "tracepoint_init")
        state.register_node_mapping("/torso_controller", 100, "tracepoint_init")
        for node in ("/head_controller", "/torso_controller"):
            state.windows[0][node].cpu_samples.append(3.0)
        rows = flush_first_window(state)
        for node in ("/head_controller", "/torso_controller"):
            assert rows[node]["attribution_source"].endswith(
                "sys=psutil_condiviso")

    def test_exclusive_pid_stays_direct(self):
        state = SharedState(honest_config())
        state.register_node_mapping("/amcl", 100, "tracepoint_init")
        state.windows[0]["/amcl"].cpu_samples.append(3.0)
        rows = flush_first_window(state)
        assert rows["/amcl"]["attribution_source"].endswith(
            "sys=psutil_diretto")


# ═══════════════════════════════════════════════════════════
# Tombstones and name -> PID map with time validity
# ═══════════════════════════════════════════════════════════

class TestTombstonesAndHistory:
    def test_history_opens_and_closes_the_entries(self):
        state = SharedState(honest_config())
        state.register_node_mapping("/n", 100, "tracepoint_init", ts_ns=1000)
        state.dead_pids.add(100)
        state.register_node_mapping("/n", 200, "discovery_cli",
                                    match_kind="esatto", ts_ns=2000)
        history = state.node_pid_history["/n"]
        assert len(history) == 2
        assert history[0]["pid"] == 100
        assert history[0]["fino_a_quando_ns"] == 2000
        assert history[1]["pid"] == 200
        assert history[1]["fino_a_quando_ns"] is None
        assert history[1]["fonte"] == "discovery_cli"

    def test_same_pid_does_not_duplicate_the_history(self):
        state = SharedState(honest_config())
        state.register_node_mapping("/n", 100, "tracepoint_init")
        state.register_node_mapping("/n", 100, "tracepoint_init")
        assert len(state.node_pid_history["/n"]) == 1

    def test_tombstone_with_last_window_and_pid(self):
        state = SharedState(honest_config())
        state.register_node_mapping("/n", 100, "tracepoint_init", ts_ns=1000)
        state.node_last_window["/n"] = 42
        affected = state.mark_pid_death(100, ts_ns=5000)
        assert affected == ["/n"]
        tombstone = state.tombstones[0]
        assert tombstone["nodo"] == "/n"
        assert tombstone["pid"] == 100
        assert tombstone["ultima_finestra_vista"] == 42
        assert tombstone["quando_ns"] == 5000
        # The death also closes the history entry.
        assert state.node_pid_history["/n"][-1]["fino_a_quando_ns"] == 5000

    def test_json_files_written(self, tmp_path):
        state = SharedState(honest_config())
        state.register_node_mapping("/n", 100, "tracepoint_init", ts_ns=1000)
        state.mark_pid_death(100, ts_ns=5000)
        state.write_tombstones(tmp_path)
        state.write_node_pid_map(tmp_path)
        tombstones = json.loads((tmp_path / "tombstones.json").read_text())
        pid_map = json.loads((tmp_path / "node_pid_map.json").read_text())
        assert tombstones["schema_version"] == 2
        assert "clock_sorgente" in tombstones
        assert tombstones["lapidi"][0]["nodo"] == "/n"
        assert "clock_sorgente" in pid_map
        assert pid_map["nodi"]["/n"][0]["pid"] == 100


# ═══════════════════════════════════════════════════════════
# Generation counter
# ═══════════════════════════════════════════════════════════

class TestGeneration:
    def test_rebirth_on_dead_pid_ticks(self):
        state = SharedState(honest_config())
        state.register_node_mapping("/n", 100, "tracepoint_init", ts_ns=1000)
        state.dead_pids.add(100)
        state.register_node_mapping("/n", 200, "discovery_cli",
                                    match_kind="esatto", ts_ns=2000)
        assert len(state.generation_bumps) == 1

    def test_wave_of_rebirths_counts_one(self):
        # A restart of pal_startup brings back dozens of nodes in a few seconds: within generation_gap_seconds the tick is unique.
        state = SharedState(honest_config())
        for i, node in enumerate(("/a", "/b", "/c")):
            state.register_node_mapping(node, 100 + i, "tracepoint_init",
                                        ts_ns=1000)
            state.dead_pids.add(100 + i)
        for i, node in enumerate(("/a", "/b", "/c")):
            state.register_node_mapping(node, 200 + i, "discovery_cli",
                                        match_kind="esatto",
                                        ts_ns=2000 + i)
        assert len(state.generation_bumps) == 1

    def test_generation_for_window(self):
        state = SharedState(honest_config())
        # Tick at the end of window 3: the windows up to 2 are generation 1, from 3 on generation 2.
        state.generation_bumps = [state.window_end_ns(3) - 1]
        assert state.generation_for_window(2) == 1
        assert state.generation_for_window(3) == 2
        assert state.generation_for_window(10) == 2

    def test_generation_column_in_the_row(self):
        state = SharedState(honest_config())
        state.node_pid_map = {"/n": 100}
        state.windows[0]["/n"].cpu_samples.append(1.0)
        rows = flush_first_window(state)
        assert rows["/n"]["generation"] == 1


# ═══════════════════════════════════════════════════════════
# graph.json
# ═══════════════════════════════════════════════════════════

def _fake_rclpy():
    fake = types.ModuleType("rclpy")

    class FakeNode:
        def get_topic_names_and_types(self):
            return [("/scan", ["sensor_msgs/msg/LaserScan"])]

        def get_publishers_info_by_topic(self, topic):
            return [types.SimpleNamespace(
                node_name="lidar", node_namespace="/",
                topic_type="sensor_msgs/msg/LaserScan")]

        def get_subscriptions_info_by_topic(self, topic):
            return [types.SimpleNamespace(
                node_name="slam", node_namespace="/nav",
                topic_type="sensor_msgs/msg/LaserScan")]

        def destroy_node(self):
            pass

    fake.init = lambda *a, **k: None
    fake.shutdown = lambda *a, **k: None
    fake.create_node = lambda name: FakeNode()
    return fake


class TestGraphSnapshot:
    def test_with_mocked_rclpy_writes_the_graph(self, tmp_path, monkeypatch):
        import sys
        monkeypatch.setitem(sys.modules, "rclpy", _fake_rclpy())
        from ros2_collector.graph_snapshot import take_graph_snapshot
        path = tmp_path / "graph.json"
        assert take_graph_snapshot(path, wait_s=0.0) is True
        graph = json.loads(path.read_text())
        assert graph["schema_version"] == 2
        assert "clock_sorgente" in graph
        assert graph["n_topics"] == 1
        topic = graph["topics"][0]
        assert topic["nome"] == "/scan"
        assert topic["publisher"][0]["nodo"] == "/lidar"
        assert topic["subscriber"][0]["nodo"] == "/nav/slam"

    def test_without_rclpy_says_so_and_goes_on(self, tmp_path):
        # On this machine rclpy does not exist: the return value must be False without exceptions and without a file.
        from ros2_collector.graph_snapshot import take_graph_snapshot
        path = tmp_path / "graph.json"
        assert take_graph_snapshot(path, wait_s=0.0) is False
        assert not path.exists()


# ═══════════════════════════════════════════════════════════
# Merge in postprocess (schema v2)
# ═══════════════════════════════════════════════════════════

class TestMergePostprocess:
    def _robot_row(self, wid, node):
        # Row written by the robot in disk mode with honest mode: cb all NA.
        r = {c: "" for c in AGG_COLUMNS_V2}
        r.update({"window_id": str(wid), "node_name": node, "pid": "7",
                  "cpu_pct_mean": "1.5",
                  "attribution_source": "cb=assente|sys=psutil_diretto",
                  "generation": "1"})
        return r

    def test_cb_from_the_trace_sys_from_the_robot(self):
        from ros2_collector.postprocess import _merge
        by_key = {("0", "/n"): self._robot_row(0, "/n"),
                  ("1", "/n"): self._robot_row(1, "/n")}
        order = list(by_key)
        trace_rows = [{"window_id": 0, "node_name": "/n", "pid": 7,
                       "cb_count": 5, "cb_mean_us": 12.0, "cb_std_us": 0.0,
                       "cb_min_us": 1.0, "cb_max_us": 20.0, "cb_p95_us": 19.0,
                       "cb_p99_us": 20.0, "pub_count": 2,
                       "cb_cpu_time_us": 60.0, "cb_cpu_share": 1.0,
                       "attribution_source": "cb=lttng_ust|sys=assente"}]
        _merge(by_key, order, trace_rows, AGG_COLUMNS_V2, honesty=True)
        r0 = by_key[("0", "/n")]
        assert r0["cb_count"] == 5
        # cb declared by the trace, sys stays the one measured by the robot.
        assert r0["attribution_source"] == "cb=lttng_ust|sys=psutil_diretto"
        assert r0["cpu_pct_mean"] == "1.5"

    def test_silent_window_of_live_node_becomes_measured_zero(self):
        from ros2_collector.postprocess import _merge
        by_key = {("0", "/n"): self._robot_row(0, "/n"),
                  ("1", "/n"): self._robot_row(1, "/n"),
                  ("1", "/ghost"): self._robot_row(1, "/ghost")}
        order = list(by_key)
        trace_rows = [{"window_id": 0, "node_name": "/n", "pid": 7,
                       "cb_count": 5, "pub_count": 0,
                       "cb_cpu_time_us": 60.0, "cb_cpu_share": 1.0,
                       "cb_mean_us": 12.0, "cb_std_us": 0.0, "cb_min_us": 1.0,
                       "cb_max_us": 20.0, "cb_p95_us": 19.0, "cb_p99_us": 20.0,
                       "attribution_source": "cb=lttng_ust|sys=assente"}]
        _merge(by_key, order, trace_rows, AGG_COLUMNS_V2, honesty=True)
        # /n has a live channel: window 1 without events is a measured zero.
        r1 = by_key[("1", "/n")]
        assert r1["cb_count"] == 0
        assert r1["attribution_source"].startswith("cb=lttng_ust|")
        # /fantasma never emitted: it stays NA with cb=assente.
        rf = by_key[("1", "/ghost")]
        assert rf["cb_count"] == ""
        assert rf["attribution_source"].startswith("cb=assente|")


class TestSessionSchema:
    """The postprocess reads the schema of a session from the configuration in its session_info.json, and says so when it falls back to schema 1."""

    def test_schema_2_with_onesta(self, caplog):
        from ros2_collector.postprocess import session_schema_2
        assert session_schema_2({"onesta": {"enabled": True}}) is True
        assert session_schema_2({"onesta": True}) is True
        assert session_schema_2({"onesta": {"enabled": False}}) is False
        assert not [r for r in caplog.records if r.levelname == "WARNING"]

    def test_missing_section_warns(self, caplog):
        from ros2_collector.postprocess import session_schema_2
        assert session_schema_2({"window_seconds": 10}) is False
        assert "no `onesta` section" in caplog.text

    def test_deposit_names_warn(self, caplog):
        from ros2_collector.postprocess import session_schema_2
        assert session_schema_2({"honesty": {"enabled": True}}) is False
        assert "names of the data deposit" in caplog.text
        assert "`honesty` instead of `onesta`" in caplog.text

    def test_deposit_column_names(self):
        from ros2_collector.postprocess import deposit_column_names
        assert deposit_column_names({"majflt_al_s": "0", "minflt_al_s": "1"}) == []
        assert deposit_column_names({"majflt_per_s": "0", "minflt_per_s": "1"}) == \
            ["majflt_per_s", "minflt_per_s"]
