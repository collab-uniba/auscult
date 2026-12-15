"""Unit tests for ros2_collector core modules.

Run with: python3 -m pytest tests/ -v
"""

from pathlib import Path

import pytest

from ros2_collector.config import (DEFAULT_CONFIG, AGG_COLUMNS, AGG_COLUMNS_V2,
                                   RAW_COLUMNS, load_config)
from ros2_collector.models import NodeWindowData, GlobalMetricsSample, PidSample
from ros2_collector.state import SharedState
from ros2_collector.stats import percentile, safe_mean, safe_std, safe_min, safe_max, ns_to_iso


SCHEMA_2_COLUMNS = [
    "window_start", "window_end", "window_id", "node_name", "pid",
    "cb_count", "cb_mean_us", "cb_std_us", "cb_min_us", "cb_max_us", "cb_p95_us", "cb_p99_us", "pub_count",
    "take_count", "take_lat_mean_us", "take_lat_p95_us", "take_lat_max_us",
    "cb_cpu_time_us", "cb_cpu_share",
    "cpu_pct_mean", "cpu_pct_max", "rss_mb_mean", "rss_mb_max", "vms_mb_mean", "num_threads_mean",
    "io_read_kbs", "io_write_kbs", "vol_ctx_per_s", "invol_ctx_per_s", "majflt_al_s", "minflt_al_s",
    "global_cpu_pct", "global_ram_pct", "global_ram_avail_mb", "load_avg_1m", "load_avg_5m", "cpu_freq_ghz",
    "gpu_util_pct", "gpu_mem_used_mb", "gpu_mem_total_mb", "gpu_temp_c",
    "attribution_source", "generation",
]


# ═══════════════════════════════════════════════════════════
# config.py
# ═══════════════════════════════════════════════════════════

class TestConfig:
    def test_default_config_has_required_keys(self):
        required = ["session_name", "save_mode", "window_seconds",
                     "grace_period_seconds", "tracepoints", "system_metrics", "lttng"]
        for key in required:
            assert key in DEFAULT_CONFIG, f"Missing key: {key}"

    def test_agg_columns_count(self):
        # Schema 1: the first 41 columns of schema 2, in the same order.
        assert len(AGG_COLUMNS) == 41
        assert AGG_COLUMNS == SCHEMA_2_COLUMNS[:41]

    def test_schema_2_has_the_43_columns_in_order(self):
        # The columns of the paper's table of the 43 columns, in the order of the CSV header; the two page-fault
        # columns carry the names the collector writes (majflt_per_s and minflt_per_s in the paper and in the deposit).
        assert len(AGG_COLUMNS_V2) == 43
        assert AGG_COLUMNS_V2 == SCHEMA_2_COLUMNS
        assert len(set(AGG_COLUMNS_V2)) == 43

    def test_documentation_lists_the_43_columns_in_order(self):
        # docs/collector/DOCUMENTATION.md documents every column in one table, one row per column, in the order of the header.
        doc = Path(__file__).resolve().parents[2] / "docs" / "collector" / "DOCUMENTATION.md"
        text = doc.read_text(encoding="utf-8")
        section = text.split("\n## 2. The 43 columns\n", 1)[1].split("\n## ", 1)[0]
        documented = [line.split("`")[1] for line in section.splitlines()
                      if line.startswith("| `")]
        assert documented == AGG_COLUMNS_V2

    def test_raw_columns_count(self):
        assert len(RAW_COLUMNS) == 8

    def test_load_config_defaults(self):
        """The packaged defaults are the configuration of the recorded data (since 2.2.0)."""
        config = load_config(None, {})
        assert config["window_seconds"] == 10
        assert config["save_mode"] == "aggregated"
        assert config["capture_mode"] == "disk"
        assert config["rolling_minutes"] == 0
        assert config["onesta"]["enabled"] is True
        assert len(config["tracepoints"]) == 12 and "ros2:rmw_take" in config["tracepoints"]

    def test_defaults_match_the_shipped_config(self):
        """Without config.yaml the collector records as with it: every value the shipped file sets is the default."""
        shipped = Path(__file__).resolve().parents[1] / "config.yaml"
        with_file = load_config(str(shipped), {})
        without = load_config(None, {})
        for key in ("session_name", "save_mode", "capture_mode", "trace_backend", "output_dir", "window_seconds",
                    "grace_period_seconds", "stream_stall_seconds", "drain_timeout_seconds", "rolling_minutes",
                    "node_filter", "trace", "tracepoints", "system_metrics", "lttng"):
            assert without[key] == with_file[key], key
        for key in ("enabled", "graph_snapshot", "graph_wait_seconds", "generation_gap_seconds"):
            assert without["onesta"][key] == with_file["onesta"][key], key

    def test_load_config_cli_override(self):
        config = load_config(None, {"window_seconds": 10})
        assert config["window_seconds"] == 10

    def test_load_config_invalid_save_mode(self):
        with pytest.raises(AssertionError):
            load_config(None, {"save_mode": "invalid"})


# ═══════════════════════════════════════════════════════════
# stats.py
# ═══════════════════════════════════════════════════════════

class TestStats:
    def test_safe_mean_normal(self):
        assert safe_mean([1, 2, 3]) == 2.0

    def test_safe_mean_empty(self):
        assert safe_mean([]) == 0.0

    def test_safe_std_normal(self):
        result = safe_std([2, 4, 4, 4, 5, 5, 7, 9])
        assert abs(result - 2.138) < 0.01  # sample std ≈ 2.138

    def test_safe_std_single(self):
        assert safe_std([42]) == 0.0

    def test_safe_std_empty(self):
        assert safe_std([]) == 0.0

    def test_safe_min_max(self):
        assert safe_min([3, 1, 2]) == 1
        assert safe_max([3, 1, 2]) == 3
        assert safe_min([]) == 0.0
        assert safe_max([]) == 0.0

    def test_percentile_median(self):
        assert percentile([1, 2, 3, 4, 5], 50) == 3.0

    def test_percentile_p95(self):
        data = list(range(1, 101))  # 1..100
        p95 = percentile(data, 95)
        assert 95 <= p95 <= 96

    def test_percentile_empty(self):
        assert percentile([], 50) == 0.0

    def test_ns_to_iso(self):
        # 2024-01-01 00:00:00 UTC = 1704067200 seconds
        result = ns_to_iso(1704067200_000_000_000)
        assert "2024-01-01" in result
        assert "+00:00" in result


# ═══════════════════════════════════════════════════════════
# models.py
# ═══════════════════════════════════════════════════════════

class TestModels:
    def test_node_window_data_defaults(self):
        nwd = NodeWindowData()
        assert nwd.cb_count == 0
        assert nwd.pub_count == 0
        assert nwd.cb_durations_us == []
        assert nwd.cpu_samples == []

    def test_node_window_data_isolation(self):
        """Two NodeWindowData instances must not share lists."""
        a = NodeWindowData()
        b = NodeWindowData()
        a.cb_durations_us.append(42.0)
        assert b.cb_durations_us == []

    def test_pid_sample_defaults(self):
        s = PidSample()
        assert s.cpu_percent == 0.0
        assert s.io_read_rate_kbs is None

    def test_global_sample_defaults(self):
        g = GlobalMetricsSample()
        assert g.gpu_util_pct == 0.0


# ═══════════════════════════════════════════════════════════
# state.py: windowing arithmetic
# ═══════════════════════════════════════════════════════════

class TestState:
    def setup_method(self):
        # 5 s windows, the arithmetic of the tests below (the default is 10 s)
        self.state = SharedState({**DEFAULT_CONFIG, "window_seconds": 5})

    def test_window_id_at_start(self):
        """Timestamp at T0 → window 0."""
        assert self.state.window_id(self.state.t0) == 0

    def test_window_id_within_first_window(self):
        """T0 + 2s → still window 0 (5s windows)."""
        ts = self.state.t0 + 2_000_000_000
        assert self.state.window_id(ts) == 0

    def test_window_id_second_window(self):
        """T0 + 7s → window 1."""
        ts = self.state.t0 + 7_000_000_000
        assert self.state.window_id(ts) == 1

    def test_window_id_exact_boundary(self):
        """T0 + 5s → window 1 (boundaries are [start, end))."""
        ts = self.state.t0 + 5_000_000_000
        assert self.state.window_id(ts) == 1

    def test_window_id_large_offset(self):
        """T0 + 25s → window 5."""
        ts = self.state.t0 + 25_000_000_000
        assert self.state.window_id(ts) == 5

    def test_window_start_end_consistency(self):
        """Window end == next window start."""
        for wid in range(10):
            assert self.state.window_end_ns(wid) == self.state.window_start_ns(wid + 1)

    def test_window_duration(self):
        """Each window is exactly window_seconds long."""
        for wid in range(10):
            duration_ns = self.state.window_end_ns(wid) - self.state.window_start_ns(wid)
            assert duration_ns == 5_000_000_000

    def test_should_track_node_all(self):
        assert self.state.should_track_node("/any_node") is True

    def test_should_track_node_whitelist(self):
        config = {**DEFAULT_CONFIG, "node_filter": "whitelist",
                  "node_whitelist": ["/amcl"]}
        state = SharedState(config)
        assert state.should_track_node("/amcl") is True
        assert state.should_track_node("/gazebo") is False

    def test_get_node_for_event_unknown(self):
        assert self.state.get_node_for_event(9999) == "unknown_9999"

    def test_get_node_for_event_pid(self):
        self.state.pid_node_map[1234] = "/test_node"
        assert self.state.get_node_for_event(1234) == "/test_node"

    def test_get_node_for_event_callback_priority(self):
        """Callback-level mapping takes priority over PID-level."""
        self.state.pid_node_map[1234] = "/node_a"
        self.state.callback_node_map[5678] = "/node_b"
        assert self.state.get_node_for_event(1234, 5678) == "/node_b"
