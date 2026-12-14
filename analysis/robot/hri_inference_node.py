#!/usr/bin/env python3
"""hri_inference_node.py: HRI load with live inference on the camera frames.

What it is for. Session C must produce a realistic and heavy operating regime:
a human-robot interaction module that runs continuously, consumes CPU and RAM,
and runs inference on every frame. On the physical TIAGo Pro PAL's ros4hri
stack already exists (/hri_face_detect, /hri_emotion_recognizer,
/hri_engagement, /hri_person_manager and others, seen in the traces of
). In simulation that stack is not there: this node replaces it with
an equivalent and controlled load, so session C can be recorded in both
environments.

What it really does:
  * subscribes to the camera image topic (default /head_front_camera/color/image_raw);
  * for every frame let through by the rate limiter it runs a real inference;
  * publishes the result, so the node also has publish activity;
  * keeps in RAM a cache of recent frames, to have a realistic and stable RSS
    instead of a null one.

Inference backends, in order of preference:
  haar    face detection with OpenCV's Haar cascade. It is real inference, with
          a cost that depends on the content of the frame.
  conv    deterministic fallback: separable convolutions in numpy with a
          comparable cost. It is needed when the cascade is not available (in
          Gazebo the scene is often empty and the cascade costs little: conv
          gives a more stable and reproducible load).
  both    runs both.

IMPORTANT for the analysis. This node is written in rclpy, so it does NOT emit
the LTTng callback tracepoints: its cb_* columns will stay at zero even with
tracing on. It is measured on the May data (the Python nodes of the repo have 0
callbacks over 5021 rows, while /move_group, which is C++, has 18.8 million).
The load of this node shows therefore on cpu_pct_mean, rss_mb_mean,
num_threads_mean and vol_ctx_per_s, which is anyway what session C needs. The
rclcpp version that also feeds the callback channel is hri_inference_cpp, which
embeds the same inference (hri_inference_backend.py).

Example:
    source /opt/ros/humble/setup.bash
    python3 hri_inference_node.py --node-name hri_perception \\
        --topic /head_front_camera/color/image_raw \\
        --rate-hz 10 --backend both --duration-s 3600 \\
        --log-file /tmp/hri_activity.json
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

try:
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSPresetProfiles
    from sensor_msgs.msg import Image
    from std_msgs.msg import String
except ImportError:  # pragma: no cover
    print("rclpy not available: source the ROS 2 environment", file=sys.stderr)
    raise

_STOP = False


def _sig(_signum, _frame):
    global _STOP
    _STOP = True


def _find_cascade() -> str | None:
    """Finds the Haar cascade file without depending on cv2.data."""
    candidates = []
    try:
        import cv2
        data_dir = getattr(getattr(cv2, "data", None), "haarcascades", None)
        if data_dir:
            candidates.append(os.path.join(data_dir, "haarcascade_frontalface_default.xml"))
    except Exception:  # noqa: BLE001
        pass
    candidates += [
        "/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml",
        "/usr/share/opencv/haarcascades/haarcascade_frontalface_default.xml",
    ]
    for c in candidates:
        if c and Path(c).is_file():
            return c
    return None


class HriInferenceNode(Node):
    def __init__(self, args):
        super().__init__(args.node_name)
        self.args = args
        self.t0 = time.time()
        self.frames_seen = 0
        self.frames_processed = 0
        self.detections = 0
        self.infer_us: deque[float] = deque(maxlen=500)
        self.cache: deque[np.ndarray] = deque(maxlen=args.cache_frames)
        self._last_proc = 0.0
        self._min_period = 1.0 / max(args.rate_hz, 0.01)

        self.cascade = None
        self.backend = args.backend
        if self.backend in ("haar", "both"):
            path = _find_cascade()
            if path:
                import cv2
                self.cascade = cv2.CascadeClassifier(path)
                if self.cascade.empty():
                    self.cascade = None
            if self.cascade is None:
                self.get_logger().warning(
                    "Haar cascade not found: switching to the 'conv' backend")
                self.backend = "conv"

        # Separable kernels for the conv backend: predictable and repeatable cost.
        self._kx = np.array([1, 4, 6, 4, 1], dtype=np.float32) / 16.0

        self.result_pub = self.create_publisher(String, "~/result", 10)
        self.sub = self.create_subscription(
            Image, args.topic, self.on_image,
            QoSPresetProfiles.SENSOR_DATA.value)
        self.stats_timer = self.create_timer(10.0, self.on_stats)

        self.get_logger().info(
            f"topic={args.topic} backend={self.backend} rate={args.rate_hz:.1f}Hz "
            f"cache={args.cache_frames} frames duration={args.duration_s:.0f}s")

    # -- inference ----------------------------------------------------------

    def _to_gray(self, msg: Image) -> np.ndarray | None:
        """Converts the message to grey scale without depending on cv_bridge."""
        h, w, enc = msg.height, msg.width, msg.encoding.lower()
        buf = np.frombuffer(msg.data, dtype=np.uint8)
        try:
            if enc in ("rgb8", "bgr8"):
                img = buf.reshape(h, w, 3)
                return (0.299 * img[:, :, 2] + 0.587 * img[:, :, 1]
                        + 0.114 * img[:, :, 0]).astype(np.uint8)
            if enc in ("rgba8", "bgra8"):
                img = buf.reshape(h, w, 4)
                return (0.299 * img[:, :, 2] + 0.587 * img[:, :, 1]
                        + 0.114 * img[:, :, 0]).astype(np.uint8)
            if enc == "mono8":
                return buf.reshape(h, w)
        except ValueError:
            return None
        return None

    def _infer_haar(self, gray: np.ndarray) -> int:
        faces = self.cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=4, minSize=(30, 30))
        return len(faces)

    def _infer_conv(self, gray: np.ndarray) -> int:
        """Pyramid of separable convolutions: stable and deterministic load."""
        x = gray.astype(np.float32)
        peaks = 0
        for _ in range(self.args.conv_levels):
            x = np.apply_along_axis(lambda r: np.convolve(r, self._kx, "same"), 1, x)
            x = np.apply_along_axis(lambda c: np.convolve(c, self._kx, "same"), 0, x)
            gy, gx = np.gradient(x)
            mag = np.hypot(gx, gy)
            peaks += int((mag > mag.mean() + 3.0 * mag.std()).sum())
            x = x[::2, ::2]
            if min(x.shape) < 8:
                break
        return peaks

    def on_image(self, msg: Image) -> None:
        self.frames_seen += 1
        now = time.time()
        if now - self._last_proc < self._min_period:
            return  # rate limiter: not every frame is processed
        self._last_proc = now

        gray = self._to_gray(msg)
        if gray is None:
            return

        t_start = time.perf_counter()
        found = 0
        if self.backend in ("haar", "both") and self.cascade is not None:
            found += self._infer_haar(gray)
        if self.backend in ("conv", "both"):
            found += self._infer_conv(gray)
        self.infer_us.append((time.perf_counter() - t_start) * 1e6)

        self.frames_processed += 1
        self.detections += found
        self.cache.append(gray)  # realistic RSS

        out = String()
        out.data = json.dumps({"frame": self.frames_processed, "found": found})
        self.result_pub.publish(out)

    # -- diagnostics --------------------------------------------------------

    def on_stats(self) -> None:
        el = time.time() - self.t0
        med = float(np.median(self.infer_us)) if self.infer_us else 0.0
        hz = self.frames_processed / el if el > 0 else 0.0
        self.get_logger().info(
            f"t={el:.0f}s seen={self.frames_seen} processed={self.frames_processed} "
            f"({hz:.1f} Hz) median_inference={med:.0f}us cache={len(self.cache)}")
        if self.args.duration_s > 0 and el >= self.args.duration_s:
            global _STOP
            _STOP = True

    def summary(self) -> dict:
        el = time.time() - self.t0
        return {
            "schema": "hri-inference-activity-v1",
            "node_name": self.args.node_name,
            "pid": os.getpid(),
            "topic": self.args.topic,
            "backend": self.backend,
            "start_ns": int(self.t0 * 1e9),
            "end_ns": time.time_ns(),
            "duration_s": round(el, 1),
            "frames_seen": self.frames_seen,
            "frames_processed": self.frames_processed,
            "effective_hz": round(self.frames_processed / el, 2) if el > 0 else 0.0,
            "detections_total": self.detections,
            "inference_us_median": round(float(np.median(self.infer_us)), 1)
            if self.infer_us else 0.0,
            "inference_us_p95": round(float(np.percentile(self.infer_us, 95)), 1)
            if self.infer_us else 0.0,
            # The "note" value is written into hri_activity.json and kept as it was.
            "note": "nodo rclpy: le colonne cb_* restano a zero per costruzione",
        }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="HRI load with live inference.")
    p.add_argument("--node-name", default="hri_perception")
    p.add_argument("--topic", default="/head_front_camera/color/image_raw")
    p.add_argument("--rate-hz", type=float, default=10.0,
                   help="frames processed per second (the rest are discarded)")
    p.add_argument("--backend", choices=["haar", "conv", "both"], default="both")
    p.add_argument("--conv-levels", type=int, default=3,
                   help="levels of the pyramid in the conv backend: raises the cost")
    p.add_argument("--cache-frames", type=int, default=60,
                   help="frames kept in RAM, for a realistic RSS")
    p.add_argument("--duration-s", type=float, default=0.0,
                   help="0 = until Ctrl+C")
    p.add_argument("--log-file", type=Path, default=None)
    args, _ = p.parse_known_args(argv)

    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)

    rclpy.init()
    node = HriInferenceNode(args)
    try:
        while rclpy.ok() and not _STOP:
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        s = node.summary()
        node.get_logger().info(
            f"END: {s['frames_processed']} frames processed out of {s['frames_seen']} "
            f"seen, {s['effective_hz']:.2f} Hz, median inference "
            f"{s['inference_us_median']:.0f} us")
        if args.log_file:
            args.log_file.parent.mkdir(parents=True, exist_ok=True)
            args.log_file.write_text(json.dumps(s, indent=2), encoding="utf-8")
            node.get_logger().info(f"log written to {args.log_file}")
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
