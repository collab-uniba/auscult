"""Tests of the publication observer (publication_observer.py).

They cover, without ROS 2 and without a robot (fake rclpy, synthetic streams):
  - selection of the topics from the graph: targets, exclusions, cap on the number;
  - correct per-window count on a synthetic stream, aligned to the grid of the collector;
  - unique versus ambiguous attribution;
  - self-protection cap that fires: subscription dropped and declared;
  - observer end to end with a fake rclpy: header, counts, self-monitoring;
  - without rclpy: it says so and does not start;
  - merge in the postprocess: an rclpy row takes the observed pub, a C++ row stays trace, ambiguous and partial do not enter;
  - backward compatibility: v2 without an observer identical to before (two fields), columns unchanged, off by default.

Run with: PYTHONPATH=src python3 -m pytest tests/test_publication_observer.py -v
"""

import copy
import json
import sys
import types

from ros2_collector.config import AGG_COLUMNS, AGG_COLUMNS_V2, DEFAULT_CONFIG, \
    load_config
from ros2_collector.publication_observer import (ObservationCounter,
                                                 OBSERVER_NODE_NAME,
                                                 PublicationObserver,
                                                 start_observer,
                                                 count_rows, select_topics)
from ros2_collector.state import SharedState

NS = 1_000_000_000


# ═══════════════════════════════════════════════════════════
# Synthetic graph and fake rclpy
# ═══════════════════════════════════════════════════════════

def _entry(name, types_, publishers):
    return {"nome": name, "tipi": types_,
            "publisher": [{"nodo": p, "tipo": types_[0]} for p in publishers],
            "subscriber": None}


GRAPH = [
    _entry("/talker_py/data", ["std_msgs/msg/String"], ["/talker_py"]),
    _entry("/common", ["std_msgs/msg/String"], ["/talker_py", "/another"]),
    _entry("/cpp/scan", ["sensor_msgs/msg/LaserScan"], ["/cpp_node"]),
]


def _fake_rclpy(registry):
    """A fake rclpy with node, qos and executor, in the style of test_honesty."""
    fake = types.ModuleType("rclpy")

    class FakeSub:
        def __init__(self, topic):
            self.topic = topic

    class FakeNode:
        def __init__(self):
            self.callbacks = {}
            self.destroyed = []

        def get_topic_names_and_types(self):
            return [(v["nome"], v["tipi"]) for v in registry["graph"]]

        def get_publishers_info_by_topic(self, topic):
            for v in registry["graph"]:
                if v["nome"] == topic:
                    return [types.SimpleNamespace(
                        node_name=p["nodo"].strip("/"), node_namespace="/",
                        topic_type=p["tipo"]) for p in v["publisher"]]
            return []

        def get_subscriptions_info_by_topic(self, topic):
            return []

        def create_subscription(self, cls, topic, callback, qos,
                                raw=False):
            assert raw is True, "the observer must subscribe raw"
            self.callbacks[topic] = callback
            return FakeSub(topic)

        def destroy_subscription(self, sub):
            self.destroyed.append(sub.topic)

        def destroy_node(self):
            pass

    node = FakeNode()
    registry["node"] = node

    class FakeContext:
        pass

    fake.Context = FakeContext
    fake.init = lambda *a, **k: None
    fake.shutdown = lambda *a, **k: None
    fake.create_node = lambda name, **k: node

    qos_mod = types.ModuleType("rclpy.qos")

    class QoSProfile:
        def __init__(self, **kw):
            self.kw = kw

    class _Policy:
        BEST_EFFORT = 1
        VOLATILE = 1
        KEEP_LAST = 1

    qos_mod.QoSProfile = QoSProfile
    qos_mod.ReliabilityPolicy = _Policy
    qos_mod.DurabilityPolicy = _Policy
    qos_mod.HistoryPolicy = _Policy
    fake.qos = qos_mod

    exec_mod = types.ModuleType("rclpy.executors")

    class SingleThreadedExecutor:
        def __init__(self, **kw):
            pass

        def add_node(self, n):
            pass

        def spin_once(self, timeout_sec=None):
            pass

        def shutdown(self):
            pass

    exec_mod.SingleThreadedExecutor = SingleThreadedExecutor
    fake.executors = exec_mod
    return fake


def _fake_rosidl():
    package = types.ModuleType("rosidl_runtime_py")
    utilities = types.ModuleType("rosidl_runtime_py.utilities")
    utilities.get_message = lambda type_name: object
    package.utilities = utilities
    return package, utilities


def _install_fakes(monkeypatch, registry):
    fake = _fake_rclpy(registry)
    package, utilities = _fake_rosidl()
    monkeypatch.setitem(sys.modules, "rclpy", fake)
    monkeypatch.setitem(sys.modules, "rclpy.qos", fake.qos)
    monkeypatch.setitem(sys.modules, "rclpy.executors", fake.executors)
    monkeypatch.setitem(sys.modules, "rosidl_runtime_py", package)
    monkeypatch.setitem(sys.modules, "rosidl_runtime_py.utilities", utilities)
    return fake


def _state(window_seconds=10):
    config = copy.deepcopy(DEFAULT_CONFIG)
    config["onesta"]["enabled"] = True
    config["window_seconds"] = window_seconds
    state = SharedState(config)
    state.t0 = 0
    return state


def _observer(state, tmp_path, clock, **cfg):
    base = {"enabled": True, "nodi_bersaglio": ["/talker_py"],
            "attesa_grafo_s": 0}
    base.update(cfg)
    return PublicationObserver(state, tmp_path, base,
                               clock=lambda: clock["ns"])


# ═══════════════════════════════════════════════════════════
# Selection of the topics from the graph
# ═══════════════════════════════════════════════════════════

class TestSelection:
    def test_target_selects_only_its_topics(self):
        chosen, dropped = select_topics(GRAPH, ["/talker_py"], [], 40)
        names = [s["topic"] for s in chosen]
        assert names == ["/common", "/talker_py/data"]
        assert dropped == []

    def test_unique_versus_ambiguous_attribution(self):
        chosen, _ = select_topics(GRAPH, ["/talker_py"], [], 40)
        per_topic = {s["topic"]: s for s in chosen}
        unique = per_topic["/talker_py/data"]
        assert unique["attribuzione"] == "univoca"
        assert unique["publisher"] == "/talker_py"
        ambiguous = per_topic["/common"]
        assert ambiguous["attribuzione"] == "ambigua"
        assert ambiguous["publisher"] is None
        assert ambiguous["n_publisher"] == 2

    def test_exclusion_by_topic(self):
        chosen, _ = select_topics(GRAPH, ["/talker_py"], ["/common"], 40)
        assert [s["topic"] for s in chosen] == ["/talker_py/data"]

    def test_exclusion_by_publisher(self):
        chosen, _ = select_topics(GRAPH, ["/*"], ["/cpp_node"], 40)
        assert "/cpp/scan" not in [s["topic"] for s in chosen]

    def test_topic_number_cap_drops_and_declares(self):
        chosen, dropped = select_topics(GRAPH, ["/talker_py"], [], 1)
        assert len(chosen) == 1
        assert dropped == ["/talker_py/data"]

    def test_fnmatch_pattern(self):
        chosen, _ = select_topics(GRAPH, ["/cpp_*"], [], 40)
        assert [s["topic"] for s in chosen] == ["/cpp/scan"]


# ═══════════════════════════════════════════════════════════
# Per-window count on a synthetic stream
# ═══════════════════════════════════════════════════════════

class TestCounter:
    def test_count_aligned_to_the_grid(self):
        # t0=0, 10 s windows: messages at 1..5 s in window 0, at 12 and 13 s in window 1.
        c = ObservationCounter(0, 10 * NS, 0)
        for s in (1, 2, 3, 4, 5):
            assert c.count("/t", s * NS) is True
        for s in (12, 13):
            assert c.count("/t", s * NS) is True
        assert c.counts[0]["/t"] == 5
        assert c.counts[1]["/t"] == 2
        assert c.total_counted == 7

    def test_closed_windows_and_extraction(self):
        c = ObservationCounter(0, 10 * NS, 0)
        c.count("/t", 1 * NS)
        c.count("/t", 12 * NS)
        assert c.closed_windows(15 * NS) == [0]
        assert c.closed_windows(25 * NS) == [0, 1]
        extracted = c.pop_window(0)
        assert extracted["/t"] == 1
        assert 0 not in c.counts

    def test_self_protection_cap_fires(self):
        # Cap of 5 messages per window: the sixth makes the topic drop.
        c = ObservationCounter(0, 10 * NS, 5)
        for i in range(5):
            assert c.count("/t", (1 + i) * NS) is True
        assert c.count("/t", 6 * NS) is False
        assert c.dropped["/t"] == 0
        # After the cut nothing is counted any more.
        assert c.count("/t", 7 * NS) is False

    def test_count_rows_measured_zero_and_partials(self):
        selection = [{"topic": "/t", "publisher": "/n",
                      "attribuzione": "univoca", "n_publisher": 1}]
        # Starting window (start_wid=0): partial.
        rows = count_rows(0, selection, {"/t": 3}, {}, 0)
        assert rows[0]["parziale"] is True
        # Full window: measured zero, without flag.
        rows = count_rows(1, selection, {}, {}, 0)
        assert rows[0]["conteggio"] == 0
        assert "parziale" not in rows[0]
        # Window of the cut: tetto_superato and parziale.
        rows = count_rows(2, selection, {"/t": 99}, {"/t": 2}, 0)
        assert rows[0]["tetto_superato"] is True
        assert rows[0]["parziale"] is True
        # After the cut: no rows, it is not measured any more.
        assert count_rows(3, selection, {}, {"/t": 2}, 0) == []


# ═══════════════════════════════════════════════════════════
# Observer with a fake rclpy
# ═══════════════════════════════════════════════════════════

class TestObserverWithFakeRclpy:
    def test_prepare_count_flush(self, tmp_path, monkeypatch):
        registry = {"graph": GRAPH}
        _install_fakes(monkeypatch, registry)
        state = _state()
        clock = {"ns": 1 * NS}
        obs = _observer(state, tmp_path, clock, max_rate_hz=100)
        assert obs._prepare() is True

        node = registry["node"]
        assert "/talker_py/data" in node.callbacks
        assert "/common" in node.callbacks

        cb = node.callbacks["/talker_py/data"]
        for _ in range(5):
            cb(b"raw bytes never deserialised")
        clock["ns"] = 12 * NS
        for _ in range(3):
            cb(b"x")
        clock["ns"] = 21 * NS          # window 2: 0 and 1 are closed
        obs._flush_windows()
        obs._close()

        rows = [json.loads(r) for r in
                (tmp_path / "osservatore.jsonl").read_text().splitlines()]
        header = rows[0]
        assert header["tipo"] == "testata"
        assert header["nodo_osservatore"] == OBSERVER_NODE_NAME
        assert header["window_seconds"] == 10.0
        assert "clock_sorgente" in header

        counts = {(r["window_id"], r["topic"]): r
                  for r in rows if r["tipo"] == "conteggio"}
        r0 = counts[(0, "/talker_py/data")]
        assert r0["conteggio"] == 5
        assert r0["publisher"] == "/talker_py"
        assert r0["attribuzione"] == "univoca"
        assert r0["parziale"] is True      # started halfway through window 0
        r1 = counts[(1, "/talker_py/data")]
        assert r1["conteggio"] == 3
        assert "parziale" not in r1
        # Ambiguous topic: count at topic level, publisher not invented.
        r1c = counts[(1, "/common")]
        assert r1c["conteggio"] == 0
        assert r1c["attribuzione"] == "ambigua"
        assert r1c["publisher"] is None
        # Window 2, truncated by the close, is declared partial.
        r2 = counts[(2, "/talker_py/data")]
        assert r2["parziale"] is True

        auto = [r for r in rows if r["tipo"] == "autocontrollo"]
        assert auto, "the self-monitoring line is missing"
        assert auto[0]["msg_contati"] == 8
        assert auto[0]["finestre"] == [0, 1]
        assert "cpu_thread_s" in auto[0]
        assert "msg_al_secondo" in auto[0]

    def test_cap_drops_the_subscription(self, tmp_path, monkeypatch):
        registry = {"graph": GRAPH}
        _install_fakes(monkeypatch, registry)
        state = _state()
        clock = {"ns": 1 * NS}
        # Cap 0.5 Hz * 10 s = 5 messages per window.
        obs = _observer(state, tmp_path, clock, max_rate_hz=0.5,
                        esclusioni=["/common"])
        assert obs._prepare() is True
        cb = registry["node"].callbacks["/talker_py/data"]
        for _ in range(6):
            cb(b"x")
        assert "/talker_py/data" in obs._to_drop
        obs._drop_saturated()
        assert registry["node"].destroyed == ["/talker_py/data"]
        assert "/talker_py/data" not in obs._sub_by_topic
        clock["ns"] = 15 * NS
        obs._flush_windows()
        obs._close()
        rows = [json.loads(r) for r in
                (tmp_path / "osservatore.jsonl").read_text().splitlines()]
        r0 = [r for r in rows if r["tipo"] == "conteggio"
              and r["window_id"] == 0][0]
        assert r0["tetto_superato"] is True
        assert r0["parziale"] is True
        auto = [r for r in rows if r["tipo"] == "autocontrollo"][0]
        assert auto["topic_mollati"] == ["/talker_py/data"]

    def test_silent_window_writes_measured_zero(self, tmp_path,
                                                monkeypatch):
        # A talker that publishes in windows 0 and 3 and is silent in 1 and 2: the windows of TOTAL silence must come out anyway, with a measured zero on every live subscription. It is exactly the signal of violated regularity that Slow Drift needs: a hole would be NA and the silence of the node would become invisible.
        registry = {"graph": GRAPH}
        _install_fakes(monkeypatch, registry)
        state = _state()
        clock = {"ns": 1 * NS}
        obs = _observer(state, tmp_path, clock, max_rate_hz=100,
                        esclusioni=["/common"])
        assert obs._prepare() is True
        cb = registry["node"].callbacks["/talker_py/data"]
        cb(b"x")                       # window 0
        clock["ns"] = 35 * NS
        cb(b"x")                       # window 3
        clock["ns"] = 45 * NS          # window 4: 0..3 are closed
        obs._flush_windows()
        obs._close()
        rows = [json.loads(r) for r in
                (tmp_path / "osservatore.jsonl").read_text().splitlines()]
        counts = {(r["window_id"], r["topic"]): r
                  for r in rows if r["tipo"] == "conteggio"}
        wids = sorted(w for w, _ in counts)
        assert wids == [0, 1, 2, 3, 4]
        for w in (1, 2):
            r = counts[(w, "/talker_py/data")]
            assert r["conteggio"] == 0
            assert "parziale" not in r     # measured zero, full window

    def test_without_targets_does_not_start(self, tmp_path, monkeypatch):
        registry = {"graph": GRAPH}
        _install_fakes(monkeypatch, registry)
        state = _state()
        clock = {"ns": 1 * NS}
        obs = _observer(state, tmp_path, clock, nodi_bersaglio=[])
        assert obs._prepare() is False
        assert not (tmp_path / "osservatore.jsonl").exists()

    def test_without_rclpy_says_so_and_does_not_start(self, tmp_path):
        # On this machine rclpy does not exist: start_observer must return None without exceptions and without a file.
        state = _state()
        result = start_observer(state, tmp_path, {"enabled": True})
        assert result is None
        assert not (tmp_path / "osservatore.jsonl").exists()


# ═══════════════════════════════════════════════════════════
# Merge in the postprocess
# ═══════════════════════════════════════════════════════════

def _v2_row(wid, node, attr, pub_count=""):
    r = {c: "" for c in AGG_COLUMNS_V2}
    r.update({"window_id": str(wid), "node_name": node, "pid": "7",
              "pub_count": pub_count, "cpu_pct_mean": "1.5",
              "attribution_source": attr, "generation": "1"})
    return r


def _write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


class TestPostprocessMerge:
    def test_rclpy_row_takes_observed_pub_cpp_row_stays_trace(
            self, tmp_path):
        from ros2_collector.postprocess import (merge_observer,
                                                read_observations)
        jsonl = tmp_path / "osservatore.jsonl"
        _write_jsonl(jsonl, [
            {"tipo": "testata", "nodo_osservatore": OBSERVER_NODE_NAME},
            {"tipo": "conteggio", "window_id": 3, "topic": "/talker_py/data",
             "conteggio": 50, "publisher": "/talker_py",
             "attribuzione": "univoca", "n_publisher": 1},
            {"tipo": "conteggio", "window_id": 3, "topic": "/talker_py/another",
             "conteggio": 7, "publisher": "/talker_py",
             "attribuzione": "univoca", "n_publisher": 1},
            {"tipo": "autocontrollo", "finestre": [3], "msg_contati": 57},
        ])
        per_node = read_observations(jsonl)
        # Two unique topics of the same node add up.
        assert per_node[("3", "/talker_py")] == 57

        by_key = {
            ("3", "/talker_py"): _v2_row(
                3, "/talker_py", "cb=assente|sys=psutil_diretto"),
            ("3", "/cpp_node"): _v2_row(
                3, "/cpp_node", "cb=lttng_ust|sys=psutil_diretto",
                pub_count=12),
        }
        filled = merge_observer(by_key, per_node)
        assert filled == 1
        r_py = by_key[("3", "/talker_py")]
        assert r_py["pub_count"] == 57
        assert r_py["attribution_source"] == \
            "cb=assente|pub=osservato|sys=psutil_diretto"
        # The C++ row is not touched: the trace always wins.
        r_cpp = by_key[("3", "/cpp_node")]
        assert r_cpp["pub_count"] == 12
        assert r_cpp["attribution_source"] == \
            "cb=lttng_ust|pub=lttng_ust|sys=psutil_diretto"

    def test_ambiguous_and_partial_do_not_enter(self, tmp_path):
        from ros2_collector.postprocess import (merge_observer,
                                                read_observations)
        jsonl = tmp_path / "osservatore.jsonl"
        _write_jsonl(jsonl, [
            {"tipo": "conteggio", "window_id": 1, "topic": "/common",
             "conteggio": 9, "publisher": None, "attribuzione": "ambigua",
             "n_publisher": 2},
            {"tipo": "conteggio", "window_id": 2, "topic": "/t",
             "conteggio": 4, "publisher": "/n", "attribuzione": "univoca",
             "n_publisher": 1, "parziale": True},
            # A partial topic invalidates the whole (window, node) pair even if another topic of the same node is full.
            {"tipo": "conteggio", "window_id": 2, "topic": "/t2",
             "conteggio": 8, "publisher": "/n", "attribuzione": "univoca",
             "n_publisher": 1},
        ])
        per_node = read_observations(jsonl)
        assert per_node == {}

        by_key = {("1", "/x"): _v2_row(1, "/x",
                                       "cb=assente|sys=psutil_diretto")}
        merge_observer(by_key, per_node)
        r = by_key[("1", "/x")]
        assert r["pub_count"] == ""
        assert r["attribution_source"] == \
            "cb=assente|pub=assente|sys=psutil_diretto"

    def test_observed_zero_enters_the_merge(self, tmp_path):
        # The zero measured from the wire (full window, no message) must fill pub_count=0 with pub=osservato: it is the measurement of silence.
        from ros2_collector.postprocess import (merge_observer,
                                                read_observations)
        jsonl = tmp_path / "osservatore.jsonl"
        _write_jsonl(jsonl, [
            {"tipo": "conteggio", "window_id": 5, "topic": "/talker_py/data",
             "conteggio": 0, "publisher": "/talker_py",
             "attribuzione": "univoca", "n_publisher": 1},
        ])
        per_node = read_observations(jsonl)
        assert per_node == {("5", "/talker_py"): 0}
        by_key = {("5", "/talker_py"): _v2_row(
            5, "/talker_py", "cb=assente|sys=psutil_diretto")}
        assert merge_observer(by_key, per_node) == 1
        r = by_key[("5", "/talker_py")]
        assert r["pub_count"] == 0
        assert r["attribution_source"] == \
            "cb=assente|pub=osservato|sys=psutil_diretto"

    def test_cut_by_cap_invalidates_also_the_later_windows(self,
                                                           tmp_path):
        # Node with two unique topics: /b is dropped by the cap in window 2. From there on the sum of the node would be truncated (only /a): the windows from the cut onwards must NOT enter.
        from ros2_collector.postprocess import read_observations
        jsonl = tmp_path / "osservatore.jsonl"
        _write_jsonl(jsonl, [
            {"tipo": "conteggio", "window_id": 1, "topic": "/a",
             "conteggio": 10, "publisher": "/n", "attribuzione": "univoca",
             "n_publisher": 1},
            {"tipo": "conteggio", "window_id": 1, "topic": "/b",
             "conteggio": 40, "publisher": "/n", "attribuzione": "univoca",
             "n_publisher": 1},
            {"tipo": "conteggio", "window_id": 2, "topic": "/a",
             "conteggio": 10, "publisher": "/n", "attribuzione": "univoca",
             "n_publisher": 1},
            {"tipo": "conteggio", "window_id": 2, "topic": "/b",
             "conteggio": 99, "publisher": "/n", "attribuzione": "univoca",
             "n_publisher": 1, "parziale": True, "tetto_superato": True},
            {"tipo": "conteggio", "window_id": 3, "topic": "/a",
             "conteggio": 10, "publisher": "/n", "attribuzione": "univoca",
             "n_publisher": 1},
            {"tipo": "conteggio", "window_id": 4, "topic": "/a",
             "conteggio": 10, "publisher": "/n", "attribuzione": "univoca",
             "n_publisher": 1},
        ])
        per_node = read_observations(jsonl)
        # Before the cut the measurement is full; from the cut on nothing.
        assert per_node == {("1", "/n"): 50}

    def test_trace_zero_stays_trace(self, tmp_path):
        # pub_count 0 measured by the trace must not be overwritten: the measured zero is a measurement and the trace always wins.
        from ros2_collector.postprocess import merge_observer
        by_key = {("1", "/n"): _v2_row(
            1, "/n", "cb=lttng_ust|sys=psutil_diretto", pub_count=0)}
        filled = merge_observer(by_key, {("1", "/n"): 999})
        assert filled == 0
        r = by_key[("1", "/n")]
        assert r["pub_count"] == 0
        assert r["attribution_source"] == \
            "cb=lttng_ust|pub=lttng_ust|sys=psutil_diretto"

    def test_merge_idempotent_on_rerun(self, tmp_path):
        # A rerun of the postprocess reads rows already with three fields: the existing pub=osservato must neither degrade nor duplicate.
        from ros2_collector.postprocess import merge_observer
        by_key = {("3", "/talker_py"): _v2_row(
            3, "/talker_py", "cb=assente|pub=osservato|sys=psutil_diretto",
            pub_count=57)}
        merge_observer(by_key, {("3", "/talker_py"): 57})
        assert by_key[("3", "/talker_py")]["attribution_source"] == \
            "cb=assente|pub=osservato|sys=psutil_diretto"


# ═══════════════════════════════════════════════════════════
# Backward compatibility
# ═══════════════════════════════════════════════════════════

class TestBackwardCompatibility:
    def test_observer_off_by_default(self):
        config = load_config(None, {})
        assert config["onesta"]["osservatore"]["enabled"] is False

    def test_honesty_boolean_brings_the_observer_defaults(self):
        config = load_config(None, {"onesta": True})
        assert config["onesta"]["osservatore"]["enabled"] is False
        assert config["onesta"]["osservatore"]["max_rate_hz"] == 50.0

    def test_v2_columns_unchanged(self):
        # The observer adds no columns: pub_count already exists and the provenance is inside attribution_source.
        assert AGG_COLUMNS_V2 == AGG_COLUMNS + ["attribution_source",
                                                "generation"]

    def test_v2_without_observer_stays_at_two_fields(self):
        # The merge from the trace, without osservatore.jsonl, must not produce the third field pub=: identical to before.
        from ros2_collector.postprocess import _merge
        by_key = {("0", "/n"): _v2_row(0, "/n",
                                       "cb=assente|sys=psutil_diretto")}
        order = list(by_key)
        trace_rows = [{"window_id": 0, "node_name": "/n", "pid": 7,
                       "cb_count": 5, "pub_count": 2, "cb_mean_us": 12.0,
                       "cb_std_us": 0.0, "cb_min_us": 1.0, "cb_max_us": 20.0,
                       "cb_p95_us": 19.0, "cb_p99_us": 20.0,
                       "cb_cpu_time_us": 60.0, "cb_cpu_share": 1.0,
                       "attribution_source": "cb=lttng_ust|sys=assente"}]
        _merge(by_key, order, trace_rows, AGG_COLUMNS_V2, honesty=True)
        assert "pub=" not in by_key[("0", "/n")]["attribution_source"]
