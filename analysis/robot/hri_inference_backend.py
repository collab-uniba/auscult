"""hri_inference_backend.py: the HRI inference, without ROS.

Pure module: no import of rclpy, no dependency on the middleware. It serves to
keep ONE single implementation of the inference, used by two different nodes:

  * ``hri_inference_node.py``          rclpy node, handy and portable
  * ``hri_inference_cpp``              rclcpp node that EMBEDS this module

Why two nodes. The LTTng tracepoints ``ros2:callback_start`` and
``ros2:callback_end`` are emitted by the rclcpp executor, in C++. An rclpy
node does not produce them: measured on the May data, the Python nodes of the
repo have 0 callbacks over 5021 rows, while ``/move_group``, which is C++, has
18.8 million. So with the Python node the HRI regime shows only on
cpu/rss/threads/ctx, while with the C++ node it also shows on ``cb_count``,
``cb_mean_us``, ``cb_p95_us``, ``cb_p99_us``, that is on the channel that is
the specifically ROS part of the contribution.

The inference logic however is identical: it lives here, and the C++ node
calls it through the embedded Python interpreter. So there are no two versions
that diverge.

Contract used by the C++ side (simple on purpose, only elementary types; these
names are looked up by the C++ node and must not change):

    engine = create(backend="both", conv_levels=3)
    n      = engine.infer(buf, height, width, encoding)   # buf: bytes-like
    stats  = engine.stats()                               # dict of scalars

``infer`` returns an integer: the number of detections. It raises only normal
Python exceptions, which the C++ side turns into a warning log without
aborting.
"""

from __future__ import annotations

import os
import time
from collections import deque
from pathlib import Path

import numpy as np

# Separable binomial kernel: predictable cost, no external dependency.
_KERNEL = np.array([1, 4, 6, 4, 1], dtype=np.float32) / 16.0


def find_cascade() -> str | None:
    """Path of the Haar cascade, without depending on ``cv2.data``."""
    candidates: list[str] = []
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


def to_gray(buf, height: int, width: int, encoding: str) -> np.ndarray | None:
    """Converts the raw buffer of the Image message to grey scale.

    It accepts any bytes-like object, so it works both with ``msg.data`` of
    rclpy and with the memoryview passed by the C++ side, without useless
    copies.
    """
    enc = (encoding or "").lower()
    arr = np.frombuffer(buf, dtype=np.uint8)
    try:
        if enc in ("rgb8", "bgr8"):
            img = arr.reshape(height, width, 3)
        elif enc in ("rgba8", "bgra8"):
            img = arr.reshape(height, width, 4)
        elif enc == "mono8":
            return arr.reshape(height, width)
        else:
            return None
    except ValueError:
        return None
    # ITU-R BT.601 coefficients. The channel order does not change the cost and
    # in grey scale the rgb/bgr difference is irrelevant for the load.
    return (0.299 * img[:, :, 2] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 0]).astype(np.uint8)


class InferenceEngine:
    """Inference engine. One instance per node."""

    def __init__(self, backend: str = "both", conv_levels: int = 3):
        self.requested_backend = backend
        self.conv_levels = max(1, int(conv_levels))
        self.cascade = None
        self.backend = backend

        if backend in ("haar", "both"):
            path = find_cascade()
            if path:
                try:
                    import cv2
                    c = cv2.CascadeClassifier(path)
                    self.cascade = None if c.empty() else c
                except Exception:  # noqa: BLE001
                    self.cascade = None
            if self.cascade is None:
                # Declared degradation: a deterministic load is better than nothing.
                self.backend = "conv"

        self.frames = 0
        self.detections = 0
        self.errors = 0
        self.infer_us: deque[float] = deque(maxlen=500)

    # -- inference ---------------------------------------------------------

    def _haar(self, gray: np.ndarray) -> int:
        faces = self.cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=4, minSize=(30, 30))
        return len(faces)

    def _conv(self, gray: np.ndarray) -> int:
        """Pyramid of separable convolutions with a threshold on the gradients.

        Cost dominated by width x height x conv_levels: stable and repeatable,
        which is what is needed for an operating regime comparable across
        different sessions.
        """
        x = gray.astype(np.float32)
        peaks = 0
        for _ in range(self.conv_levels):
            x = np.apply_along_axis(lambda r: np.convolve(r, _KERNEL, "same"), 1, x)
            x = np.apply_along_axis(lambda c: np.convolve(c, _KERNEL, "same"), 0, x)
            gy, gx = np.gradient(x)
            mag = np.hypot(gx, gy)
            peaks += int((mag > mag.mean() + 3.0 * mag.std()).sum())
            x = x[::2, ::2]
            if min(x.shape) < 8:
                break
        return peaks

    def infer(self, buf, height: int, width: int, encoding: str) -> int:
        """Processes a frame. Returns the number of detections, 0 if unusable."""
        gray = to_gray(buf, int(height), int(width), encoding)
        if gray is None:
            self.errors += 1
            return 0
        t0 = time.perf_counter()
        found = 0
        if self.backend in ("haar", "both") and self.cascade is not None:
            found += self._haar(gray)
        if self.backend in ("conv", "both"):
            found += self._conv(gray)
        self.infer_us.append((time.perf_counter() - t0) * 1e6)
        self.frames += 1
        self.detections += found
        return int(found)

    # -- diagnostics -------------------------------------------------------

    def stats(self) -> dict:
        med = float(np.median(self.infer_us)) if self.infer_us else 0.0
        p95 = float(np.percentile(self.infer_us, 95)) if self.infer_us else 0.0
        return {
            "backend_requested": self.requested_backend,
            "backend_effective": self.backend,
            "conv_levels": self.conv_levels,
            "frames_processed": self.frames,
            "detections_total": self.detections,
            "decode_errors": self.errors,
            "inference_us_median": round(med, 1),
            "inference_us_p95": round(p95, 1),
        }


def create(backend: str = "both", conv_levels: int = 3) -> InferenceEngine:
    """Entry point used by the C++ side."""
    return InferenceEngine(backend=backend, conv_levels=int(conv_levels))
