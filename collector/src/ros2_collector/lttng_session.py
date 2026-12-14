"""
LTTng session lifecycle management.

Manages the creation, configuration, and teardown of an LTTng live
tracing session. The session captures UST (userspace) tracepoints
from ROS 2 nodes via shared memory ring buffers and streams them
to babeltrace2 through lttng-relayd.

Session setup sequence (9 lttng CLI commands):
    1. Ensure lttng-relayd is running (TCP relay for live streaming)
    2. Destroy any stale session with the same name
    3. Create a new live session (--live=100000 → flush every 100ms)
    4. Create a userspace channel with ring buffer config
    5. Enable the specified tracepoints on the channel
    6. Add vpid context (CRITICAL: without this, events have no PID)
    7. Add vtid context (thread ID for scheduling analysis)
    8. Add procname context (process name for debugging)
    9. Start tracing

Prerequisites:
    - lttng-tools installed (lttng CLI)
    - lttng-sessiond running as the current user (NOT root)
    - No conflicting root sessiond (sudo systemctl disable lttng-sessiond)
    - User in the 'tracing' group
    - ~/.lttng/ directory clean (no stale sockets)
"""

import logging
import socket
import subprocess
import time
from typing import Optional

log = logging.getLogger("ros2_collector")


class LTTngSession:
    """Manages an LTTng live tracing session."""

    def __init__(self, config: dict):
        self.config = config
        self.session_name = config["session_name"]
        self.lttng_cfg = config["lttng"]
        self._relayd_started = False
        self._destroyed = False
        self.ctf_dir: Optional[str] = None

    def setup(self, ctf_dir: Optional[str] = None):
        """Create and start the LTTng session.

        Args:
            ctf_dir: if given, the session records raw CTF to this directory
                instead of streaming live. Used by capture_mode "disk": no
                relayd, no viewer, nothing analyses the events during the run.

        Raises:
            RuntimeError: If any lttng command fails.
        """
        log.info("Setting up LTTng session '%s'...", self.session_name)

        self._run_lttng(["destroy", self.session_name], check=False)

        if ctf_dir:
            # Disk mode. Only lttng-consumerd runs, in C, one thread per core;
            # the expensive part (decoding every event in Python) happens
            # afterwards and in parallel. See capture_mode in config.py.
            self.ctf_dir = ctf_dir
            self._run_lttng(["create", self.session_name, "--output", ctf_dir])
            log.info("LTTng writing raw CTF to %s (no live analysis)", ctf_dir)
        else:
            self._ensure_relayd()
            self._run_lttng([
                "create", self.session_name,
                f"--live={self.lttng_cfg['live_timer_us']}",
            ])

        # Create channel with ring buffer config
        self._run_lttng([
            "enable-channel", "-u", "ros2channel",
            "-s", self.session_name,
            f"--subbuf-size={self.lttng_cfg['subbuf_size_bytes']}",
            f"--num-subbuf={self.lttng_cfg['num_subbuf']}",
            "--overwrite",  # Ring buffer: overwrite oldest if full
        ])

        # Enable tracepoints
        tp_list = ",".join(self.config["tracepoints"])
        self._run_lttng([
            "enable-event", "-u",
            "-c", "ros2channel",
            "-s", self.session_name,
            tp_list,
        ])

        # Add context fields: CRITICAL for PID/TID extraction
        # Without vpid, every event arrives with PID=0.
        for ctx_field in ["vpid", "vtid", "procname"]:
            self._run_lttng([
                "add-context", "-u",
                "-c", "ros2channel",
                "-s", self.session_name,
                "-t", ctx_field,
            ])

        self._run_lttng(["start", self.session_name])
        log.info("LTTng session '%s' started with tracepoints: %s",
                 self.session_name, tp_list)

    def stop_tracing(self):
        """End the session so the live reader can finish (idempotent).

        Call this BEFORE draining the trace consumer, never after.

        `lttng stop` flushes the per-CPU buffers to the relay, but on its own
        it is not enough: the session stays alive, so babeltrace keeps waiting
        for data that will never come and the drain burns its whole timeout
        (measured: 302s of the 300s budget). `lttng destroy` is what makes the
        relay hand over the remaining data and then close the stream, so the
        consumer reaches StopIteration and stops on its own.

        The other order loses data: destroying the session after cutting the consumer off throws away everything it has not read yet, on a long session the last 62 windows, about 10 minutes with zero callbacks.
        """
        if self._destroyed:
            return
        log.info("Ending LTTng session '%s': flushing buffers to the relay "
                 "and closing the live stream...", self.session_name)
        self._run_lttng(["stop", self.session_name], check=False)
        self._run_lttng(["destroy", self.session_name], check=False)
        self._destroyed = True

    def teardown(self):
        """Stop and destroy the LTTng session (idempotent)."""
        if self._destroyed:
            return
        log.info("Tearing down LTTng session '%s'...", self.session_name)
        self._run_lttng(["stop", self.session_name], check=False)
        self._run_lttng(["destroy", self.session_name], check=False)
        self._destroyed = True
        log.info("LTTng session destroyed.")

    def get_live_url(self) -> str:
        """Return the babeltrace2 live source URL.

        Format: net://localhost:{port}/host/{hostname}/{session_name}
        """
        hostname = socket.gethostname()
        port = self.lttng_cfg["relay_port"]
        return f"net://localhost:{port}/host/{hostname}/{self.session_name}"

    # ── Private helpers ──

    def _ensure_relayd(self):
        """Start lttng-relayd if not already running."""
        try:
            result = subprocess.run(
                ["pgrep", "-x", "lttng-relayd"],
                capture_output=True, text=True
            )
            if result.returncode == 0:
                pid = result.stdout.strip().split()[0]
                log.info("lttng-relayd already running (PID %s)", pid)
                return
        except FileNotFoundError:
            pass

        log.info("Starting lttng-relayd...")
        try:
            subprocess.Popen(
                ["lttng-relayd", "-d",
                 f"--control-port={self.lttng_cfg['relay_port']}"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            self._relayd_started = True
            time.sleep(3)
            log.info("lttng-relayd started on port %d",
                     self.lttng_cfg["relay_port"])
        except FileNotFoundError:
            raise RuntimeError(
                "lttng-relayd not found. Install: sudo apt install lttng-tools"
            )

    def _run_lttng(self, args: list, check: bool = True):
        """Execute an lttng CLI command.

        Args:
            args: Arguments to pass after 'lttng' (e.g. ["create", "test"]).
            check: If True, raise RuntimeError on non-zero exit code.
        """
        cmd = ["lttng"] + args
        log.debug("Running: %s", " ".join(cmd))
        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=30
            )
            if check and result.returncode != 0:
                raise RuntimeError(
                    f"lttng command failed: {' '.join(cmd)}\n"
                    f"stderr: {result.stderr.strip()}"
                )
            return result
        except FileNotFoundError:
            raise RuntimeError(
                "lttng CLI not found. Install: sudo apt install lttng-tools"
            )
        except subprocess.TimeoutExpired:
            # An lttng command that does not answer within the timeout almost always means a stuck sessiond, left behind by an earlier forced kill ('lttng create --live' can then block for more than 30 s). RuntimeError and not a bare traceback: the caller declares it and the closing of the run fails the session instead of letting it die in silence.
            raise RuntimeError(
                f"lttng command blocked for more than 30 s: {' '.join(cmd)}. "
                "LTTng daemons probably stuck after an earlier kill. "
                "To recover: stop lttng-sessiond and lttng-relayd (pkill, then "
                "pkill -9 if they do not exit), restart them and the ROS "
                "nodes, or restart the container."
            )
