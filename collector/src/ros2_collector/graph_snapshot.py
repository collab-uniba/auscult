"""Snapshot of the ROS graph at the start of the recording (graph.json).

WHY IT EXISTS. The *_init tracepoints fire when the nodes are built, that is before tracing starts: on a robot started at boot the ROS graph is in NO trace (2 publishers in 12 million events on a TIAGo Pro). This snapshot uses DDS discovery, which is alive at any moment, and saves who publishes what in a graph.json next to the other session files.

The cost is one-off at startup: creation of an rclpy node, a few seconds of waiting for the discovery, two calls per topic, writing of a JSON. No work at recording time.

If rclpy is not available the collector says so and goes on: the graph is useful, not vital.
"""

import json
import logging
import time
from pathlib import Path

# Same clock declaration as the other JSON sidecars (state.CLOCK_SOURCE).
from .state import CLOCK_SOURCE

log = logging.getLogger("ros2_collector")


def _endpoint_info(info) -> dict:
    """Reduce an rclpy TopicEndpointInfo to a serialisable dictionary."""
    ns = getattr(info, "node_namespace", "") or ""
    name = getattr(info, "node_name", "") or ""
    if ns in ("", "/"):
        full = f"/{name}"
    else:
        full = f"{ns}/{name}"
    return {
        "nodo": full,
        "tipo": str(getattr(info, "topic_type", "")),
    }


def read_graph_from_node(node) -> list:
    """Read the ROS graph from a live rclpy node: one entry per topic.

    Extracted from take_graph_snapshot to be reused by the publication observer (publication_observer.py), which needs the same reading on its own node. The shape of the entries is that of graph.json:
    {"nome", "tipi", "publisher": [{"nodo", "tipo"}], "subscriber": ...}.
    """
    entries = []
    for topic_name, types in node.get_topic_names_and_types():
        entry = {
            "nome": topic_name,
            "tipi": list(types),
            "publisher": [
                _endpoint_info(i)
                for i in node.get_publishers_info_by_topic(topic_name)
            ],
        }
        # The subscribers too, where this rclpy exposes the call: if it does not, the field is null.
        try:
            entry["subscriber"] = [
                _endpoint_info(i)
                for i in node.get_subscriptions_info_by_topic(topic_name)
            ]
        except AttributeError:
            entry["subscriber"] = None
        entries.append(entry)
    return entries


def take_graph_snapshot(output_path, wait_s: float = 2.0) -> bool:
    """Write graph.json: topics, types, publishers (and subscribers if exposed).

    Args:
        output_path: path of the graph.json to write.
        wait_s: seconds granted to DDS discovery after the creation of the node. Declared in the config (onesta.graph_wait_seconds).

    Returns:
        True if the file was written, False if rclpy is missing or something went wrong. In both cases the collection goes on.
    """
    try:
        import rclpy
    except ImportError:
        log.warning("rclpy not available: graph.json not written. "
                    "The graph is useful but not vital, the collection goes on.")
        return False

    node = None
    try:
        rclpy.init()
        node = rclpy.create_node("collector_graph_snapshot")
        if wait_s > 0:
            time.sleep(wait_s)

        entries = read_graph_from_node(node)

        graph = {
            "schema_version": 2,
            "clock_sorgente": CLOCK_SOURCE,
            "quando_ns": time.time_ns(),
            "attesa_discovery_s": wait_s,
            "n_topics": len(entries),
            "topics": entries,
        }
        path = Path(output_path)
        with open(path, "w") as f:
            json.dump(graph, f, indent=2)
        log.info("graph.json written: %d topics captured in %s",
                 len(entries), path)
        return True
    except Exception as e:                                  # noqa: BLE001
        # Whatever happens here must not prevent the recording.
        log.warning("graph snapshot failed (%s): the collection "
                    "goes on without graph.json", e)
        return False
    finally:
        try:
            if node is not None:
                node.destroy_node()
            rclpy.shutdown()
        except Exception:                                   # noqa: BLE001
            pass


def main(argv=None) -> int:
    """Entry point for the snapshot in a SUBPROCESS.

    The collector does not call take_graph_snapshot in-process: opening and closing the default rclpy context inside its process breaks the discovery via ros2cli that comes after. From here:
        python3 -m ros2_collector.graph_snapshot <path> [wait_s]
    Exits 0 if graph.json was written, 1 otherwise.
    """
    import argparse

    ap = argparse.ArgumentParser(description="Write graph.json and exit")
    ap.add_argument("path")
    ap.add_argument("wait", nargs="?", type=float, default=2.0)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="graph_snapshot %(levelname)s %(message)s")
    return 0 if take_graph_snapshot(a.path, wait_s=a.wait) else 1


if __name__ == "__main__":
    raise SystemExit(main())
