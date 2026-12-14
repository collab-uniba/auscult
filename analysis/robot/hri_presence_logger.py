#!/usr/bin/env python3
"""Records who the robot sees, while it collects.

WHY IT EXISTS
-------------
Session C has two regimes, hri_watch and hri_track, and the difference between
them is not the level of a metric but the CORRELATION between perception load
and head motion. That correlation exists only if somebody is in front of the
robot: with an empty room the face detector runs idle and the HRI regime
becomes almost indistinguishable from an idle one.

So we need to know, window by window, whether a person was in frame. It is a
label the data do not give: no column of the CSV says "at 10:23 somebody came
in". Noting it by hand over an hour of session is imprecise and gets
forgotten, which is why the robot writes it.

WHAT IT PRODUCES
----------------
A JSONL file, one line per event, with timestamps in nanoseconds aligned to the
same clock as the collector (time.time_ns), so directly convertible into
window_id:

    window_id = (t_ns - t0_ns) // (window_seconds * 1e9)

where t0_ns is in the session_info.json of the session.

    {"t_ns": ..., "iso": "...", "event": "start|change|heartbeat|stop",
     "faces": 1, "bodies": 1, "persons": 1, "voices": 0}

The TRANSITIONS are written (when a count changes) plus a periodic
heartbeat, so the file stays small but no interval stays uncovered.

At the end it adds a summary: how long with at least one face, how many
transitions, and the list of the presence intervals.

USAGE
-----
    python3 hri_presence_logger.py --out <run_dir>/hri_presence.jsonl

    python3 hri_presence_logger.py --check 10
        Does not record: watches for 10 seconds and prints what it sees. It
        serves to check that PAL's HRI modules are really on BEFORE committing
        an hour of robot.

NOTES
-----
The message types are not hard-wired: they are read from the ROS graph and
imported at runtime. So it works both with hri_msgs/msg/IdsList and with
whatever else PAL uses in the future, and it does not need hri_msgs installed
to start.
"""

import argparse
import json
import signal
import sys
import time
from datetime import datetime, timezone

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from rosidl_runtime_py.utilities import get_message

# The four ros4hri streams that say "somebody is there". The first is the one
# that really matters for the perception load: without a face the detector
# works on the image anyway, but has nothing to track.
TOPICS = {
    "faces": "/humans/faces/tracked",
    "bodies": "/humans/bodies/tracked",
    "persons": "/humans/persons/tracked",
    "voices": "/humans/voices/tracked",
}


def _now():
    t = time.time_ns()
    return t, datetime.fromtimestamp(t / 1e9, timezone.utc).isoformat()


def _count(msg):
    """How many entities the message reports.

    ros4hri uses hri_msgs/msg/IdsList, which has an `ids` field. If one day the
    type changes, we still try to count something sensible instead of failing.
    """
    for attr in ("ids", "data", "names"):
        v = getattr(msg, attr, None)
        if v is not None:
            try:
                return len(v)
            except TypeError:
                pass
    return 0


class PresenceLogger(Node):

    def __init__(self, out_path, heartbeat_s, check_only):
        super().__init__("hri_presence_logger")
        self.out_path = out_path
        self.heartbeat_s = heartbeat_s
        self.check_only = check_only

        self.counts = {k: 0 for k in TOPICS}
        self.subs = {}
        self.missing = []
        self.records = []
        self._last_written = None
        self._last_heartbeat = time.monotonic()

        # Intervals in which at least one face was in frame, for the summary.
        self._present_since = None
        self.intervals = []

        self._subscribe_all()

        t_ns, iso = _now()
        self._emit("start", t_ns, iso, force=True)
        self.create_timer(0.5, self._tick)
        # ROS graph discovery is not instantaneous: with 180 nodes it takes a
        # few seconds, and a node just created sees an empty graph at first.
        # Without this, it would conclude "the topics do not exist" while
        # `ros2 topic list` lists them all. It also retries later, so it
        # attaches to modules switched on with the session already started.
        self.create_timer(2.0, self._retry_subscribe)

    # ── Subscriptions ──

    def _qos_for(self, topic):
        """Adopts the QoS of the publisher, instead of imposing one.

        If the publisher is best_effort and the subscriber reliable, the
        profiles are incompatible and NO message arrives: no error, no warning,
        only silence. It is the easiest way to conclude "it sees nobody" when in
        fact it never attached.
        """
        info = self.get_publishers_info_by_topic(topic)
        if not info:
            return QoSProfile(depth=5, history=HistoryPolicy.KEEP_LAST,
                              reliability=ReliabilityPolicy.BEST_EFFORT,
                              durability=DurabilityPolicy.VOLATILE), "no publisher"
        q = info[0].qos_profile
        return QoSProfile(depth=5, history=HistoryPolicy.KEEP_LAST,
                          reliability=q.reliability,
                          durability=q.durability), \
            f"{q.reliability.name.lower()}/{q.durability.name.lower()}"

    def _subscribe_all(self):
        """Attaches to the topics that really exist, without hard-wiring the types."""
        graph = dict(self.get_topic_names_and_types())

        for key, topic in TOPICS.items():
            types = graph.get(topic)
            if not types:
                self.missing.append(topic)
                continue
            try:
                msg_cls = get_message(types[0])
            except Exception as e:                      # noqa: BLE001
                self.get_logger().warn(f"type not importable for {topic}: {e}")
                self.missing.append(topic)
                continue
            qos, descr = self._qos_for(topic)
            npub = len(self.get_publishers_info_by_topic(topic))
            self.subs[key] = self.create_subscription(
                msg_cls, topic, self._make_cb(key), qos)
            self.get_logger().info(
                f"listening on {topic} ({types[0]}, {npub} publishers, QoS {descr})")
            if npub == 0:
                self.get_logger().warn(
                    f"{topic} exists in the graph but NOBODY publishes on it: "
                    "the module is started but produces no data")

        if self.missing:
            self.get_logger().info(
                "not in the graph yet: " + ", ".join(self.missing) +
                " (retrying every 2s, ROS discovery is not instantaneous)")

    def _retry_subscribe(self):
        """Retries attaching to the topics still missing."""
        if not self.missing:
            return
        graph = dict(self.get_topic_names_and_types())
        for key, topic in TOPICS.items():
            if key in self.subs or topic not in graph:
                continue
            try:
                msg_cls = get_message(graph[topic][0])
            except Exception:                           # noqa: BLE001
                continue
            qos, descr = self._qos_for(topic)
            self.subs[key] = self.create_subscription(
                msg_cls, topic, self._make_cb(key), qos)
            self.missing = [t for t in self.missing if t != topic]
            self.get_logger().info(
                f"appeared after start-up: {topic} (QoS {descr})")

    def _make_cb(self, key):
        def cb(msg):
            self.counts[key] = _count(msg)
        return cb

    # ── Recording ──

    def _tick(self):
        t_ns, iso = _now()
        snapshot = tuple(self.counts[k] for k in TOPICS)

        if snapshot != self._last_written:
            self._emit("change", t_ns, iso)
            self._track_presence(t_ns)
        elif time.monotonic() - self._last_heartbeat >= self.heartbeat_s:
            self._emit("heartbeat", t_ns, iso)

    def _emit(self, event, t_ns, iso, force=False):
        rec = {"t_ns": t_ns, "iso": iso, "event": event}
        rec.update({k: self.counts[k] for k in TOPICS})
        self.records.append(rec)
        self._last_written = tuple(self.counts[k] for k in TOPICS)
        self._last_heartbeat = time.monotonic()

        if self.check_only or force or event == "change":
            n = " ".join(f"{k}={self.counts[k]}" for k in TOPICS)
            self.get_logger().info(f"[{event}] {n}")

    def _track_presence(self, t_ns):
        """Keeps track of the intervals with at least one face."""
        present = self.counts["faces"] > 0
        if present and self._present_since is None:
            self._present_since = t_ns
        elif not present and self._present_since is not None:
            self.intervals.append((self._present_since, t_ns))
            self._present_since = None

    # ── Closing ──

    def finish(self):
        t_ns, iso = _now()
        self._emit("stop", t_ns, iso, force=True)
        if self._present_since is not None:
            self.intervals.append((self._present_since, t_ns))
            self._present_since = None

        t0 = self.records[0]["t_ns"]
        total_s = (t_ns - t0) / 1e9
        seen_s = sum((b - a) for a, b in self.intervals) / 1e9
        changes = sum(1 for r in self.records if r["event"] == "change")

        summary = {
            "t_ns": t_ns, "iso": iso, "event": "summary",
            "duration_s": round(total_s, 1),
            "with_face_s": round(seen_s, 1),
            "with_face_pct": round(100.0 * seen_s / total_s, 1) if total_s else 0,
            "transitions": changes,
            "intervals_with_face": [
                {"from_ns": a, "to_ns": b, "seconds": round((b - a) / 1e9, 1)}
                for a, b in self.intervals],
            "missing_topics": self.missing,
            "subscribed_topics": sorted(TOPICS[k] for k in self.subs),
        }
        self.records.append(summary)

        if self.out_path:
            with open(self.out_path, "w") as fh:
                for r in self.records:
                    fh.write(json.dumps(r) + "\n")

        self.get_logger().info(
            f"duration {summary['duration_s']}s, with a face "
            f"{summary['with_face_s']}s ({summary['with_face_pct']}%), "
            f"{changes} transitions")
        if summary["with_face_pct"] < 5 and not self.check_only:
            self.get_logger().warn(
                "almost no face detected for the whole session: the HRI regime "
                "is in fact an idle with the camera on. Write it in the lab "
                "notebook, otherwise the numbers cannot be explained.")
        if self.out_path:
            self.get_logger().info(f"written to {self.out_path}")
        return summary


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", default=None,
                   help="JSONL file to write (without it, it only prints)")
    p.add_argument("--heartbeat", type=float, default=30.0,
                   help="seconds between two heartbeats when nothing changes")
    p.add_argument("--check", type=float, default=0.0,
                   help="watches for N seconds and ends, without recording")
    args, ros_args = p.parse_known_args()

    rclpy.init(args=ros_args)
    node = PresenceLogger(args.out, args.heartbeat, args.check > 0)

    stop = {"now": False}

    def _sig(_signum, _frame):
        stop["now"] = True

    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)

    deadline = time.monotonic() + args.check if args.check > 0 else None
    try:
        while rclpy.ok() and not stop["now"]:
            rclpy.spin_once(node, timeout_sec=0.2)
            if deadline and time.monotonic() >= deadline:
                break
    finally:
        summary = node.finish()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    if args.check > 0:
        ok = summary["with_face_pct"] > 0
        print()
        print("CHECK:", "faces detected, the HRI modules work" if ok
              else "NO face detected")
        if not ok and summary.get("missing_topics"):
            print("  - topics that never appeared:", ", ".join(summary["missing_topics"]))
        if not ok:
            print("  - are the modules on?")
            print("      pal module list | grep -E 'hri|rgbd'")
            print("  - does the camera REALLY publish? (the QoS of the images is")
            print("    best_effort: without the flag 'ros2 topic hz' stays silent)")
            print("      ros2 topic info /head_front_camera/color/image_raw")
            print("      ros2 topic hz /head_front_camera/color/image_raw \\")
            print("          --qos-reliability best_effort")
            print("  - does the detector receive images?")
            print("      ros2 topic info -v /humans/faces/tracked")
            print("  - are you in the field of view? frontal, 1.5-2 m, face at the")
            print("    height of the camera. In hri_watch the head looks straight.")
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
