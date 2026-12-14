"""Publication observer, experimental: pub_count from the wire for the nodes without a trace.

WHY IT EXISTS. A node whose interpreter does not load tools/rclpy_tracing emits no callback events, and its callback columns stay empty in schema 2. Its publications can still be observed from the wire: this node subscribes to the topics of the target nodes and counts the messages, without touching other people's nodes. It is off by default, and no recorded session of the dataset used it.

HOW IT WORKS, and the constraints it respects:
  - during recording it only counts (counter increments) and writes one light line per window and topic in `osservatore.jsonl`. The merge with the aggregated CSVs happens in the postprocess.
  - RAW subscriptions (raw=True): the bytes arrive serialised and are NOT deserialised. QoS best effort, volatile, small depth: never pressure on the publishers.
  - Honest attribution: the count is per topic. It is attributed to ONE node only if in the graph that topic has ONE publisher only; with several publishers the count stays at topic level and the line declares "ambigua".
  - Self-protection: if a topic exceeds the cap of messages per window (max_rate_hz * window_seconds) the subscription is dropped and declared, instead of saturating the CPU.
  - Self-monitoring: the observer measures itself (CPU of its own thread and messages counted per second) and writes it in its own file, so the overhead is read instead of estimated.
  - It is a ROS node too, with a declared name (OBSERVER_NODE_NAME): the whitelists of the expected nodes must be able to recognise it.

If rclpy is missing it says so and does not start, like graph_snapshot: the collection goes on.
"""

import fnmatch
import json
import logging
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

from .state import CLOCK_SOURCE

log = logging.getLogger("ros2_collector")

# Declared name of the observer node. It must be recognised by the whitelists of the expected nodes and by the lifecycle lane in analysis/ of this repository. The value is a ROS node name seen in the data and stays unchanged.
OBSERVER_NODE_NAME = "collector_osservatore_pub"


# ═══════════════════════════════════════════════════════════════════════════
# Pure parts, without rclpy: testable with fixtures
# ═══════════════════════════════════════════════════════════════════════════

def _matches(name: str, patterns) -> bool:
    """True if the name matches at least one pattern (fnmatch style)."""
    return any(fnmatch.fnmatchcase(name, p) for p in patterns)


def select_topics(topics, targets, exclusions, max_topics):
    """Choose the topics to observe starting from the graph.

    Args:
        topics: list of entries like those of graph_snapshot.read_graph_from_node (dictionaries with "nome", "tipi", "publisher": [{"nodo", "tipo"}]).
        targets: fnmatch patterns on the names of the publisher nodes to cover.
        exclusions: fnmatch patterns that exclude topics (by topic name) or publishers (an excluded publisher does not count as a target).
        max_topics: cap on the number of observed topics; beyond it, topics are dropped and declared, in deterministic alphabetical order.

    Returns:
        (chosen, dropped_by_cap). Every chosen entry already carries the attribution: "univoca" with the publisher if in the graph the topic has ONE publisher only, otherwise "ambigua" with publisher None and n_publisher declared. No invented divisions.
    """
    chosen, dropped_cap = [], []
    for entry in sorted(topics, key=lambda v: v["nome"]):
        name = entry["nome"]
        if _matches(name, exclusions):
            continue
        pubs = [p["nodo"] for p in (entry.get("publisher") or [])]
        valid_pubs = [p for p in pubs if not _matches(p, exclusions)]
        if not any(_matches(p, targets) for p in valid_pubs):
            continue
        unique = len(pubs) == 1
        choice = {
            "topic": name,
            "tipi": list(entry.get("tipi") or []),
            "publisher": pubs[0] if unique else None,
            "attribuzione": "univoca" if unique else "ambigua",
            "n_publisher": len(pubs),
        }
        if len(chosen) < int(max_topics):
            chosen.append(choice)
        else:
            dropped_cap.append(name)
    return chosen, dropped_cap


class ObservationCounter:
    """Count per topic and per window, aligned to the grid of the collector.

    Same arithmetic as SharedState.window_id: wid = (ts - t0) // window_ns, so the windows of the observer coincide with those of the CSVs. The work per message is one Counter increment and one comparison with the cap: POSTPROCESS=0 respected.
    """

    def __init__(self, t0_ns: int, window_ns: int,
                 max_msgs_per_window: int = 0):
        self.t0_ns = int(t0_ns)
        self.window_ns = int(window_ns)
        self.cap = int(max_msgs_per_window or 0)
        self.counts = defaultdict(Counter)     # wid -> Counter(topic)
        self.dropped = {}                      # topic -> wid of the cut
        self.total_counted = 0

    def window_id(self, ts_ns: int) -> int:
        return (int(ts_ns) - self.t0_ns) // self.window_ns

    def count(self, topic: str, ts_ns: int) -> bool:
        """Count one message. False if the topic broke through the cap: the caller must drop the subscription (self-protection)."""
        if topic in self.dropped:
            return False
        wid = self.window_id(ts_ns)
        window = self.counts[wid]
        window[topic] += 1
        self.total_counted += 1
        if self.cap and window[topic] > self.cap:
            self.dropped[topic] = wid
            return False
        return True

    def closed_windows(self, ts_ns: int):
        """The windows already entirely elapsed with respect to ts_ns."""
        current = self.window_id(ts_ns)
        return sorted(w for w in self.counts if w < current)

    def pop_window(self, wid: int) -> Counter:
        """Remove and return the counts of a window (frees the memory)."""
        return self.counts.pop(wid, Counter())


def count_rows(wid, selection, counts, dropped, start_wid,
               incomplete=False):
    """The jsonl lines of a window: one per observed topic.

    The zero is written only for the topics with a live subscription: it is a measured zero (no message on the wire). A dropped topic has its last line in the window of the cut, marked `tetto_superato` and `parziale`; after that, no lines: it is not measured any more. Also partial are the window in which the observer started halfway and the one truncated by the stop.
    """
    rows = []
    for s in selection:
        topic = s["topic"]
        cut_wid = dropped.get(topic)
        if cut_wid is not None and wid > cut_wid:
            continue
        row = {
            "tipo": "conteggio",
            "window_id": int(wid),
            "topic": topic,
            "conteggio": int(counts.get(topic, 0)),
            "publisher": s["publisher"],
            "attribuzione": s["attribuzione"],
            "n_publisher": s["n_publisher"],
        }
        if incomplete or wid == start_wid or cut_wid == wid:
            row["parziale"] = True
        if cut_wid == wid:
            row["tetto_superato"] = True
        rows.append(row)
    return rows


def _message_class(type_name: str):
    """Message class from a 'package/msg/Type' string, or None.

    It serves only to create the subscription: with raw=True the bytes are never deserialised, so the class is a requirement of the API, not a cost per message.
    """
    try:
        from rosidl_runtime_py.utilities import get_message
        return get_message(type_name)
    except Exception:                                   # noqa: BLE001
        pass
    try:
        package, _, name = type_name.split("/")
        module = __import__(f"{package}.msg", fromlist=[name])
        return getattr(module, name)
    except Exception:                                   # noqa: BLE001
        return None


# ═══════════════════════════════════════════════════════════════════════════
# The observer node (thread)
# ═══════════════════════════════════════════════════════════════════════════

class PublicationObserver(threading.Thread):
    """Thread that hosts the rclpy observer node.

    It starts after the graph snapshot and stops by itself when state.shutdown fires (the stop of the recording). It writes osservatore.jsonl in the session folder. The methods _prepare / _flush_windows / _close are separate from run() so that they can be tested synchronously with a fake rclpy, without starting the thread.
    """

    def __init__(self, state, output_dir, cfg, clock=time.time_ns):
        super().__init__(name="PublicationObserver", daemon=True)
        self.state = state
        self.cfg = cfg or {}
        self.clock = clock
        self.window_s = float(state.config["window_seconds"])
        self.window_ns = int(self.window_s * 1_000_000_000)
        self.path = Path(output_dir) / "osservatore.jsonl"
        self.counter = None
        self.selection = []
        self.start_wid = None
        # Next window to write: the windows are flushed in sequence starting from this one, including those WITHOUT messages. A window of total silence is a measured zero on every live subscription, exactly the regularity signal Slow Drift needs: skipping it would leave NA precisely when the node stops publishing.
        self._next_wid = None
        self._sub_by_topic = {}
        self._to_drop = set()
        self._file = None
        self._ctx = None
        self._node = None
        self._executor = None
        self._prev_thread_cpu = 0.0
        self._prev_wall_ns = None

    # ── Startup ──

    def _prepare(self) -> bool:
        """rclpy init, graph reading, selection, subscriptions, header.

        Returns False (declaring it in the log) if rclpy is missing, if there are no targets in the config or if the init fails: the collection goes on.
        """
        try:
            import rclpy
        except ImportError:
            log.warning("rclpy not available: the publication observer "
                        "does not start. The collection goes on "
                        "without observed pub_count.")
            return False

        targets = list(self.cfg.get("nodi_bersaglio") or [])
        if not targets:
            log.warning("observer enabled but onesta.osservatore.nodi_bersaglio "
                        "is empty: nothing to observe, the observer does not start.")
            return False

        try:
            # Dedicated context: the graph snapshot has already opened and closed the default rclpy context, and a second init on the same context is not guaranteed on every distro.
            try:
                self._ctx = rclpy.Context()
                rclpy.init(context=self._ctx)
            except Exception:                           # noqa: BLE001
                self._ctx = None
                rclpy.init()
            self._node = rclpy.create_node(OBSERVER_NODE_NAME,
                                           context=self._ctx)
        except Exception as e:                          # noqa: BLE001
            log.warning("observer: rclpy init failed (%s), it does not start. "
                        "The collection goes on.", e)
            return False

        wait = float(self.cfg.get("attesa_grafo_s", 2.0))
        if wait > 0:
            time.sleep(wait)

        # Reuse of the graph snapshot logic: same graph reading, same shape of the entries.
        from .graph_snapshot import read_graph_from_node
        topics = read_graph_from_node(self._node)

        max_topics = int(self.cfg.get("max_topics", 40))
        self.selection, dropped_cap = select_topics(
            topics, targets, list(self.cfg.get("esclusioni") or []),
            max_topics)

        msg_cap = int(float(self.cfg.get("max_rate_hz", 50.0))
                      * self.window_s)
        self.counter = ObservationCounter(
            self.state.t0, self.window_ns, msg_cap)

        qos = self._observer_qos()
        active, dropped_type = [], []
        for s in self.selection:
            cls = _message_class(s["tipi"][0]) if s["tipi"] else None
            if cls is None:
                dropped_type.append(s["topic"])
                continue
            try:
                sub = self._node.create_subscription(
                    cls, s["topic"], self._make_callback(s["topic"]),
                    qos, raw=True)
            except Exception as e:                      # noqa: BLE001
                log.warning("observer: subscription to %s failed (%s), "
                            "topic dropped and declared.", s["topic"], e)
                dropped_type.append(s["topic"])
                continue
            self._sub_by_topic[s["topic"]] = sub
            active.append(s)
        self.selection = active

        try:
            from rclpy.executors import SingleThreadedExecutor
            self._executor = (SingleThreadedExecutor(context=self._ctx)
                              if self._ctx else SingleThreadedExecutor())
            self._executor.add_node(self._node)
        except Exception as e:                          # noqa: BLE001
            self._executor = None
            log.warning("observer: rclpy executor not available (%s): "
                        "no message will arrive.", e)

        now = self.clock()
        self.start_wid = self.counter.window_id(now)
        self._next_wid = self.start_wid
        self._prev_wall_ns = now
        self._prev_thread_cpu = time.thread_time()

        self._file = open(self.path, "w")
        self._write({
            "tipo": "testata",
            "schema_version": 2,
            "nodo_osservatore": OBSERVER_NODE_NAME,
            "clock_sorgente": CLOCK_SOURCE,
            "t0_ns": self.state.t0,
            "window_seconds": self.window_s,
            "wid_inizio": self.start_wid,
            "qos": "best_effort_volatile_keep_last",
            "qos_depth": int(self.cfg.get("qos_depth", 5)),
            "tetto_msg_per_finestra": msg_cap,
            "max_topics": max_topics,
            "topic_osservati": [
                {"topic": s["topic"], "publisher": s["publisher"],
                 "attribuzione": s["attribuzione"],
                 "n_publisher": s["n_publisher"]} for s in self.selection],
            "topic_scartati_tetto_numero": dropped_cap,
            "topic_scartati_tipo_non_importabile": dropped_type,
        })
        self._file.flush()
        log.info("observer %s: %d topics observed (%d dropped by the number "
                 "cap, %d because the type cannot be imported), cap %d msgs per "
                 "%.0fs window", OBSERVER_NODE_NAME,
                 len(self.selection), len(dropped_cap),
                 len(dropped_type), msg_cap, self.window_s)
        return True

    def _observer_qos(self):
        """QoS best effort, volatile, keep last with a small depth: the observer must never put pressure on the publishers."""
        depth = int(self.cfg.get("qos_depth", 5))
        try:
            from rclpy.qos import (DurabilityPolicy, HistoryPolicy,
                                   QoSProfile, ReliabilityPolicy)
            return QoSProfile(
                depth=depth,
                reliability=ReliabilityPolicy.BEST_EFFORT,
                durability=DurabilityPolicy.VOLATILE,
                history=HistoryPolicy.KEEP_LAST)
        except Exception:                               # noqa: BLE001
            # Only if the qos module is missing (fake rclpy in the tests): the bare depth uses the defaults of the middleware.
            return depth

    # ── Counting (called by the middleware, must stay light) ──

    def _make_callback(self, topic: str):
        def _on_message(_msg):
            # raw=True: _msg is the serialised bytes, never deserialised.
            if not self.counter.count(topic, self.clock()):
                self._to_drop.add(topic)
        return _on_message

    # ── Lifecycle ──

    def run(self):
        try:
            ready = self._prepare()
        except Exception as e:                          # noqa: BLE001
            log.warning("observer did not start (%s): the collection "
                        "goes on.", e)
            ready = False
        if not ready:
            self._close()
            return
        try:
            while not self.state.shutdown.is_set():
                self._spin(0.2)
                self._drop_saturated()
                self._flush_windows()
        except Exception as e:                          # noqa: BLE001
            log.warning("observer stopped by an error (%s): the collection "
                        "goes on without it.", e)
        finally:
            self._close()

    def _spin(self, timeout_s: float):
        if self._executor is not None:
            self._executor.spin_once(timeout_sec=timeout_s)
        else:
            time.sleep(timeout_s)

    def _drop_saturated(self):
        """Destroy the subscriptions of the topics beyond the cap.

        Outside the callback on purpose: destroying a subscription from inside its own callback is not safe in rclpy.
        """
        while self._to_drop:
            topic = self._to_drop.pop()
            sub = self._sub_by_topic.pop(topic, None)
            if sub is not None:
                try:
                    self._node.destroy_subscription(sub)
                except Exception:                       # noqa: BLE001
                    pass
            log.warning("observer: %s beyond the cap in window %s, "
                        "subscription dropped and declared in the jsonl.",
                        topic, self.counter.dropped.get(topic))

    def _flush_windows(self, final=False):
        """Write the closed windows: one line per topic plus the self-monitoring.

        With final=True (stop of the recording) it also writes the current truncated window, marked partial.
        """
        if self.counter is None or self._file is None:
            return
        now = self.clock()
        current = self.counter.window_id(now)
        # All the windows elapsed since the next one to write, INCLUDING those without messages: total silence on a live subscription is a measured zero, not a hole.
        closed = list(range(self._next_wid, current))
        truncated = set()
        if final and self.selection and current >= self._next_wid:
            closed.append(current)
            truncated.add(current)
        if not closed:
            return
        self._next_wid = max(closed) + 1

        msg_batch = 0
        for wid in closed:
            counts = self.counter.pop_window(wid)
            msg_batch += sum(counts.values())
            for row in count_rows(wid, self.selection, counts,
                                  self.counter.dropped,
                                  self.start_wid,
                                  incomplete=wid in truncated):
                self._write(row)

        # Self-monitoring: CPU of the observer thread and messages per second since the last flush. It is read, not estimated. The work of the DDS threads of the middleware is not included: declared in the documentation of the pilot.
        cpu_now = time.thread_time()
        wall_s = max((now - self._prev_wall_ns) / 1e9, 1e-9)
        cpu_s = cpu_now - self._prev_thread_cpu
        self._write({
            "tipo": "autocontrollo",
            "finestre": [int(w) for w in closed],
            "msg_contati": int(msg_batch),
            "msg_al_secondo": round(msg_batch / wall_s, 2),
            "cpu_thread_s": round(cpu_s, 4),
            "cpu_pct_stimata": round(100.0 * cpu_s / wall_s, 2),
            "secondi_parete": round(wall_s, 2),
            "topic_attivi": len(self._sub_by_topic),
            "topic_mollati": sorted(self.counter.dropped),
        })
        self._file.flush()
        self._prev_thread_cpu = cpu_now
        self._prev_wall_ns = now

    def _close(self):
        try:
            if self._file is not None:
                self._flush_windows(final=True)
        except Exception:                               # noqa: BLE001
            pass
        for sub in list(self._sub_by_topic.values()):
            try:
                self._node.destroy_subscription(sub)
            except Exception:                           # noqa: BLE001
                pass
        self._sub_by_topic.clear()
        try:
            if self._executor is not None:
                self._executor.shutdown()
        except Exception:                               # noqa: BLE001
            pass
        try:
            if self._node is not None:
                self._node.destroy_node()
        except Exception:                               # noqa: BLE001
            pass
        try:
            if self._node is not None:
                import rclpy
                if self._ctx is not None:
                    rclpy.shutdown(context=self._ctx)
                else:
                    rclpy.shutdown()
        except Exception:                               # noqa: BLE001
            pass
        self._node = None
        if self._file is not None:
            try:
                self._file.close()
            except Exception:                           # noqa: BLE001
                pass
            self._file = None

    def _write(self, row: dict):
        self._file.write(json.dumps(row) + "\n")


def start_observer(state, output_dir, cfg):
    """Create and start the observer thread; None if rclpy is missing.

    The rclpy check is done here, before starting the thread, to say so at once in the log as graph_snapshot does.
    """
    try:
        import rclpy                                    # noqa: F401
    except ImportError:
        log.warning("rclpy not available: the publication observer "
                    "does not start. The collection goes on without observed "
                    "pub_count.")
        return None
    thread = PublicationObserver(state, output_dir, cfg)
    thread.start()
    return thread
