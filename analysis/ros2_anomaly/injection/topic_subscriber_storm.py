"""
topic_subscriber_storm.py: fault injection, a node that subscribes to a huge number of topics.

Simulated scenario:
    A buggy node (for example a badly written debug_observer, or a dynamic
    config listener that enumerates the whole name space) subscribes
    DYNAMICALLY to all available topics. This causes DDS back-pressure: the
    publishers must serialize for every new subscriber, the message queues
    grow, other nodes see higher latencies.

Strategy: spawn a Python node that enumerates `get_topic_names_and_types()`,
dynamically imports the msg type of each topic and creates a subscription.

Differences from `topic_spike` (synthetic, Phase 3):
    - topic_spike publishes a single specific topic at 1000 Hz.
    - topic_subscriber_storm subscribes to (at most) all topics
      -> DDS back-pressure, it hits all publishers.
    - The detector must see the "hungry_subscriber" node with a very high
      cb_count and the other nodes with cb_mean_us rising from back-pressure.

CLI example:
    python3 topic_subscriber_storm.py
    python3 topic_subscriber_storm.py --duration-s 60
    python3 topic_subscriber_storm.py --max-subs 100 --process-name debug_observer

Safety:
- Maximum number of subscriptions capped (default 200, max 500). On small
  systems this avoids exhausting the DDS resources.
- Topics whose type cannot be imported are skipped (no crash on custom types
  that cannot be resolved).
- Cleanup: destroy_node + rclpy.shutdown() at the end.

Output: the cb_count of the "hungry_subscriber" node rises to O(thousands)/sec.
"""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import os
import signal
import sys
import time
from pathlib import Path

logger = logging.getLogger("topic_subscriber_storm")

MAX_SUBS_HARD_CAP = 500


def _set_process_name(name: str) -> None:
    try:
        import setproctitle
        setproctitle.setproctitle(name)
        return
    except ImportError:
        pass
    try:
        import ctypes
        libc = ctypes.cdll.LoadLibrary("libc.so.6")
        libc.prctl(15, name.encode()[:15], 0, 0, 0)
    except Exception as e:
        logger.warning("Could not rename process: %s", e)


def _resolve_msg_type(type_str: str):
    """Import a ROS message type dynamically."""
    parts = type_str.split("/")
    if len(parts) == 3:
        pkg, sub, msg = parts
    elif len(parts) == 2:
        pkg, msg = parts
        sub = "msg"
    else:
        raise ValueError(f"Cannot parse type {type_str!r}")
    module = importlib.import_module(f"{pkg}.{sub}")
    return getattr(module, msg)


def inject(
    duration_s: int = 60,
    max_subs: int = 200,
    process_name: str = "hungry_subscriber",
    log_file: str | Path | None = None,
) -> dict:
    """
    Inject a subscriber storm: the process subscribes to up to max_subs topics.

    Args:
        duration_s: total duration.
        max_subs: maximum number of subscriptions (capped at 500).
        process_name: name the process is renamed to.
        log_file: optional.

    Returns:
        dict with statistics.
    """
    _set_process_name(process_name)

    if max_subs > MAX_SUBS_HARD_CAP:
        logger.warning(
            "Capping max_subs to %d (was %d)", MAX_SUBS_HARD_CAP, max_subs,
        )
        max_subs = MAX_SUBS_HARD_CAP

    try:
        import rclpy
        from rclpy.node import Node
    except ImportError as e:
        logger.error("rclpy not available: %s. Are you sourcing the ROS env?", e)
        sys.exit(1)

    class _StormNode(Node):
        def __init__(self) -> None:
            super().__init__(process_name)
            self.subs: list = []
            self.msg_count = 0
            self.failed_subs = 0
            self._populate_subscriptions()

        def _populate_subscriptions(self) -> None:
            # Wait briefly so the discovery has caught up
            time.sleep(2.0)
            topic_list = self.get_topic_names_and_types()
            logger.info(
                "[storm] Discovery found %d topics, will subscribe to up to %d",
                len(topic_list), max_subs,
            )
            for topic_name, types in topic_list:
                if len(self.subs) >= max_subs:
                    break
                if not types:
                    continue
                # Pick first type (most topics have a single type)
                type_str = types[0]
                try:
                    msg_type = _resolve_msg_type(type_str)
                    sub = self.create_subscription(
                        msg_type, topic_name, self._counter_callback, 10,
                    )
                    self.subs.append((topic_name, type_str, sub))
                except Exception as e:
                    self.failed_subs += 1
                    self.get_logger().debug(
                        f"Skip {topic_name} ({type_str}): {e}",
                    )
            logger.info(
                "[storm] Subscribed to %d topics (failed: %d)",
                len(self.subs), self.failed_subs,
            )

        def _counter_callback(self, _msg) -> None:
            # Count only, no-op (we do not want to amplify the load)
            self.msg_count += 1

    start_ns = time.time_ns()

    rclpy.init(args=[])
    node = _StormNode()

    interrupted = False

    def _cleanup_handler(sig: int, _frame) -> None:
        # No shutdown inside the handler. Calling destroy_node() and
        # rclpy.shutdown() here, while the main thread runs spin_once, made
        # the process exit with RuntimeError "Context must be initialized
        # before it can be shutdown" and code 1, WITHOUT writing the log:
        # measured three times out of three. A flag is raised
        # and the shutdown happens in the main thread, as in hri_memory_leak.
        nonlocal interrupted
        logger.info("Received signal %d, cleaning up...", sig)
        interrupted = True

    signal.signal(signal.SIGINT, _cleanup_handler)
    signal.signal(signal.SIGTERM, _cleanup_handler)

    logger.info(
        "[topic_subscriber_storm] Starting: process=%s, duration=%ds, "
        "max_subs=%d, pid=%d",
        process_name, duration_s, max_subs, os.getpid(),
    )

    end = time.time() + duration_s
    last_log = time.time()
    try:
        while time.time() < end and rclpy.ok() and not interrupted:
            rclpy.spin_once(node, timeout_sec=0.1)
            now = time.time()
            if now - last_log >= 10.0:
                logger.info(
                    "[storm] t=%4.0fs msg_count=%d (across %d subs)",
                    now - (start_ns / 1e9), node.msg_count, len(node.subs),
                )
                last_log = now
    finally:
        end_ns = time.time_ns()
        n_subs = len(node.subs)
        msg_count = node.msg_count
        failed_subs = node.failed_subs
        node.destroy_node()
        rclpy.shutdown()
        logger.info(
            "[topic_subscriber_storm] Done: elapsed=%.1fs, msgs=%d, subs=%d (failed=%d)",
            (end_ns - start_ns) / 1e9, msg_count, n_subs, failed_subs,
        )

    stats = {
        "anomaly_type": "topic_subscriber_storm",
        "process_name": process_name,
        "start_ns": start_ns,
        "end_ns": end_ns,
        "duration_s": (end_ns - start_ns) / 1e9,
        "n_subscriptions": n_subs,
        "n_failed_subs": failed_subs,
        "total_msgs_received": msg_count,
        "msgs_per_second": msg_count / max(1.0, (end_ns - start_ns) / 1e9),
        "pid": os.getpid(),
        "interrotto_da_segnale": interrupted,
    }
    if log_file:
        Path(log_file).write_text(json.dumps(stats, indent=2))
        logger.info("[topic_subscriber_storm] Stats written to %s", log_file)
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--duration-s", type=int, default=60)
    parser.add_argument("--max-subs", type=int, default=200,
                        help=f"Max number of subscriptions (cap {MAX_SUBS_HARD_CAP})")
    parser.add_argument("--process-name", default="hungry_subscriber")
    parser.add_argument("--log-file", default=None)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    stats = inject(
        duration_s=args.duration_s,
        max_subs=args.max_subs,
        process_name=args.process_name,
        log_file=args.log_file,
    )

    # EFFECTIVENESS CHECK, added.
    #
    # Without this it would ALWAYS exit 0. Verified: with
    # --max-subs 0 zero subscriptions are opened, zero messages arrive, and
    # the run enters the positives anyway.
    #
    # The criterion has two legs, because this dummy node can fail in two different
    # ways: not opening the subscriptions, or opening them on silent topics.
    if stats.get("interrotto_da_segnale"):
        logger.error("[topic_subscriber_storm] exit 3: injection INTERRUPTED "
                     "by a signal, it is not a positive")
        stats["efficacia"] = "interrotta"
        if args.log_file:
            Path(args.log_file).write_text(json.dumps(stats, indent=2))
        return 3

    n_subs = int(stats.get("n_subscriptions", 0) or 0)
    n_msg = int(stats.get("total_msgs_received", 0) or 0)
    if n_subs < 10 or n_msg < 100:
        logger.error(
            "[topic_subscriber_storm] DID NOT BITE: %d subscriptions "
            "(at least 10) and %d messages (at least 100). Typical causes: "
            "--max-subs too low, no topic available, senders stopped, "
            "or duration too short.", n_subs, n_msg)
        stats["efficacia"] = "non_morde"
        # The value is written to the log as it always was (on-disk content).
        stats["motivo_non_morso"] = f"{n_subs} sottoscrizioni, {n_msg} messaggi"
        if args.log_file:
            Path(args.log_file).write_text(json.dumps(stats, indent=2))
        return 3

    stats["efficacia"] = "morde"
    if args.log_file:
        Path(args.log_file).write_text(json.dumps(stats, indent=2))
    logger.info("[topic_subscriber_storm] bit: %d subscriptions, "
                "%d messages", n_subs, n_msg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
