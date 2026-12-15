"""
ROS 2 Runtime Collector
=======================
Records what every node of a running ROS 2 stack does from the LTTng tracepoints of ROS 2 and from the counters of the operating system, and writes one CSV row per node per time window.

Architecture:
    Three threads run in parallel and communicate through SharedState:

    Thread 1 (TraceConsumer)
        In live mode, reads the LTTng live stream through babeltrace2 and attributes callback, publication and take events to nodes. In disk mode (the mode used on robots) nothing decodes the trace during the run: ros2_collector.postprocess does it afterwards, in parallel.

    Thread 2 (SystemMetricsCollector)
        Samples psutil every sample_interval_ms. Each PID is sampled once per cycle (CPU, memory, threads, disk I/O, context switches, page faults) and the sample is copied to every node of that process. Also samples the machine (CPU, memory, load, CPU frequency, GPU).

    Thread 3 (WindowFlusher)
        Closes a window once the trace has moved past it (the wall clock in disk mode), computes the statistics and cb_cpu_share, and writes one CSV row per node.

Windowing:
    Time is divided into fixed windows of window_seconds (10 in the shipped config.yaml). Each window is identified by

        window_id = floor((timestamp - T0) / window_seconds)

    where T0 is the collector's start time, saved as t0_ns in session_info.json. All writers use the same formula, so a data point with timestamp T always lands in the same window regardless of which thread or which later pass processes it.

    A window is written when the trace watermark has passed window_end + grace_period_seconds (30 s in config.yaml), or when the stream has not advanced for stream_stall_seconds.
"""

__version__ = "2.2.0"

from .config import DEFAULT_CONFIG, AGG_COLUMNS, AGG_COLUMNS_V2, RAW_COLUMNS
from .state import SharedState

# AGG_COLUMNS are the 41 columns of output schema 1; AGG_COLUMNS_V2 the 43 of output schema 2, the schema of the
# recorded sessions and of the packaged defaults.
__all__ = ["__version__", "DEFAULT_CONFIG", "AGG_COLUMNS", "AGG_COLUMNS_V2", "RAW_COLUMNS", "SharedState"]
