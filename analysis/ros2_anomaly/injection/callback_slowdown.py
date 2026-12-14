"""
callback_slowdown.py: fault injection, ROS callbacks that become slow.

Simulated scenario:
    A developer introduces blocking I/O into a node's callback (for example
    a synchronous cv2.imread, a call to an HTTP microservice, a disk write
    without async). A callback of 1 ms takes 500 ms.
    The node keeps existing and receives messages, but processes them slowly.

Strategy: spawn a "shadow" Python ROS node that:
    1. Subscribes to an existing topic.
    2. Does an artificial time.sleep() in the callback.
    3. Republishes the message (so as not to break the downstream pipeline).

The collector sees:
    - cb_mean_us of "slow_processor" jump to 500000 us (500 ms).
    - the node's cb_count collapse (because each callback takes 500 ms instead of 1 ms).
    - Possibly DDS backpressure on the subscribers.

Differences from other anomalies:
    - cpu_pulse_15s: global system stress (4 workers x 15 s).
    - callback_slowdown: only ONE node has a high cb_mean_us. The detector must
      localize that specific node.

CLI example:
    python3 callback_slowdown.py
    python3 callback_slowdown.py --duration-s 60 --slowdown-ms 500
    python3 callback_slowdown.py --target-topic /joint_states --slowdown-ms 200

Safety:
- slowdown_ms capped at 5000 (5 seconds) to avoid extreme backpressure.
- The shadow node is a SUBSCRIBER. It does not alter the target publisher directly.
- Cleanup: rclpy.shutdown() at the end.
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

logger = logging.getLogger("callback_slowdown")

# Safety cap
MAX_SLOWDOWN_MS = 5000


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
    """
    Import a ROS message type dynamically from its string name.
    Examples:
        "sensor_msgs/msg/JointState" -> sensor_msgs.msg.JointState
        "std_msgs/msg/String"        -> std_msgs.msg.String
    """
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
    target_topic: str = "/joint_states",
    target_type: str = "sensor_msgs/msg/JointState",
    slowdown_ms: int = 500,
    process_name: str = "slow_processor",
    log_file: str | Path | None = None,
) -> dict:
    """
    Inject a callback slowdown: a "slow_processor" node listens to target_topic
    and processes with an artificial sleep.

    Args:
        duration_s: total duration.
        target_topic: topic to listen to (must exist in the system).
        target_type: message type (format pkg/sub/Msg).
        slowdown_ms: artificial delay per callback (capped at 5000).
        process_name: name the process is renamed to.
        log_file: optional.

    Returns:
        dict with statistics.
    """
    _set_process_name(process_name)

    if slowdown_ms > MAX_SLOWDOWN_MS:
        logger.warning(
            "Capping slowdown_ms to %d (was %d)",
            MAX_SLOWDOWN_MS, slowdown_ms,
        )
        slowdown_ms = MAX_SLOWDOWN_MS

    try:
        import rclpy
        from rclpy.node import Node
    except ImportError as e:
        logger.error("rclpy not available: %s. Are you sourcing the ROS env?", e)
        sys.exit(1)

    msg_type = _resolve_msg_type(target_type)

    class _SlowProcessor(Node):
        def __init__(self) -> None:
            super().__init__(process_name)
            self.declare_parameter("slowdown_ms", slowdown_ms)
            self.subscription = self.create_subscription(
                msg_type, target_topic, self._slow_callback, 10,
            )
            self.publisher = self.create_publisher(
                msg_type, f"{target_topic}_processed", 10,
            )
            self.callback_count = 0
            self.get_logger().info(
                f"[callback_slowdown] subscribed to {target_topic} "
                f"({target_type}), slowdown={slowdown_ms}ms",
            )

        def _slow_callback(self, msg) -> None:
            time.sleep(slowdown_ms / 1000.0)
            self.callback_count += 1
            try:
                self.publisher.publish(msg)
            except Exception as e:
                self.get_logger().warning(f"Republish failed: {e}")

    start_ns = time.time_ns()

    rclpy.init(args=[])
    node = _SlowProcessor()

    interrupted = False

    def _cleanup_handler(sig: int, _frame) -> None:
        # Nothing is closed from here. Calling destroy_node() and
        # rclpy.shutdown() INSIDE the handler, while the main thread is in
        # spin_once, HANGS the process in futex_do_wait: measured three times
        # out of three, still alive after five minutes, killed
        # only with SIGKILL.
        #
        # The consequence was not operational but on the data: `spegni_sonde`
        # in run_block.sh uses `pkill -f`, that is SIGTERM, so this dummy node
        # survived it, `conta_sonde` found it alive and it ended up INSIDE THE
        # NEXT RECORDING. Contamination between recordings, which no sentinel
        # sees.
        #
        # Correct pattern, the same as hri_memory_leak and python_probe: here
        # only a flag is raised, the loop reads it, the shutdown happens in the
        # main thread and the finally block writes the log anyway.
        nonlocal interrupted
        logger.info("Received signal %d, cleaning up...", sig)
        interrupted = True

    signal.signal(signal.SIGINT, _cleanup_handler)
    signal.signal(signal.SIGTERM, _cleanup_handler)

    logger.info(
        "[callback_slowdown] Starting: process=%s, duration=%ds, "
        "target_topic=%s, slowdown=%dms, pid=%d",
        process_name, duration_s, target_topic, slowdown_ms, os.getpid(),
    )

    end = time.time() + duration_s
    try:
        while time.time() < end and rclpy.ok() and not interrupted:
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        end_ns = time.time_ns()
        callback_count = getattr(node, "callback_count", 0)
        node.destroy_node()
        rclpy.shutdown()
        logger.info(
            "[callback_slowdown] Done: elapsed=%.1fs, callbacks_processed=%d",
            (end_ns - start_ns) / 1e9, callback_count,
        )

    stats = {
        "anomaly_type": "callback_slowdown",
        "process_name": process_name,
        "start_ns": start_ns,
        "end_ns": end_ns,
        "duration_s": (end_ns - start_ns) / 1e9,
        "target_topic": target_topic,
        "target_type": target_type,
        "slowdown_ms": slowdown_ms,
        "callback_count": callback_count,
        "pid": os.getpid(),
        "interrotto_da_segnale": interrupted,
    }
    if log_file:
        Path(log_file).write_text(json.dumps(stats, indent=2))
        logger.info("[callback_slowdown] Stats written to %s", log_file)
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--duration-s", type=int, default=60)
    parser.add_argument("--target-topic", default="/joint_states")
    parser.add_argument("--target-type", default="sensor_msgs/msg/JointState",
                        help="ROS message type, format pkg/sub/Msg")
    parser.add_argument("--slowdown-ms", type=int, default=500,
                        help=f"Artificial delay in ms (cap {MAX_SLOWDOWN_MS})")
    parser.add_argument("--process-name", default="slow_processor")
    parser.add_argument("--log-file", default=None)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    stats = inject(
        duration_s=args.duration_s,
        target_topic=args.target_topic,
        target_type=args.target_type,
        slowdown_ms=args.slowdown_ms,
        process_name=args.process_name,
        log_file=args.log_file,
    )

    # EFFECTIVENESS CHECK, added.
    #
    # Without this the dummy node would ALWAYS exit 0. Verified: with a
    # non-existent topic, with a wrong message type, and with --duration-s 0,
    # the callback count stays 0 and the exit code 0, so the run enters the
    # positives without having slowed anything down. It is the same defect as
    # node_cpu_runaway and topic_subscriber_storm, and the consequence is that
    # every past run of these mechanisms is an UNVERIFIED positive.
    #
    # The criterion: if the dummy node really intercepted the stream, the number of
    # slowed callbacks must approach the theoretical maximum, that is one every
    # slowdown_ms for the whole duration. Half of it is required, to leave room
    # for the topic discovery transient and for the real rate of the sender,
    # which can be lower than the cap.
    # Interrupted by a signal: the ground-truth window is truncated, so it is
    # not a positive. Same convention as hri_memory_leak, node_cpu_runaway and
    # topic_subscriber_storm.
    if stats.get("interrotto_da_segnale"):
        logger.error("[callback_slowdown] exit 3: injection INTERRUPTED by "
                     "a signal, it is not a positive")
        stats["efficacia"] = "interrotta"
        if args.log_file:
            Path(args.log_file).write_text(json.dumps(stats, indent=2))
        return 3

    n = int(stats.get("callback_count", 0) or 0)
    duration = float(stats.get("duration_s", 0.0) or 0.0)
    expected = (duration * 1000.0 / max(1, args.slowdown_ms)) * 0.5
    if n < expected:
        logger.error(
            "[callback_slowdown] DID NOT BITE: %d slowed callbacks against "
            "at least %.0f expected (duration %.1f s, delay %d ms). "
            "Typical causes: non-existent topic, wrong message type, "
            "sender stopped, or duration too short.",
            n, expected, duration, args.slowdown_ms,
        )
        stats["efficacia"] = "non_morde"
        # The value is written to the log as it always was (on-disk content).
        stats["motivo_non_morso"] = (
            f"{n} callback contro {expected:.0f} attese"
        )
        if args.log_file:
            Path(args.log_file).write_text(json.dumps(stats, indent=2))
        return 3

    stats["efficacia"] = "morde"
    if args.log_file:
        Path(args.log_file).write_text(json.dumps(stats, indent=2))
    logger.info("[callback_slowdown] bit: %d slowed callbacks "
                "(threshold %.0f)", n, expected)
    return 0


if __name__ == "__main__":
    sys.exit(main())
