"""
Data models for ros2_collector.

These dataclasses hold the raw samples accumulated during a time window.
At flush time, they are aggregated into statistics (mean, p95, max) and
written as a single CSV row.

Data flow:
    TraceConsumer → NodeWindowData.cb_durations_us, cb_count, pub_count
    SystemMetricsCollector → NodeWindowData.cpu_samples, rss_samples, ...
    SystemMetricsCollector → GlobalMetricsSample (one per sample cycle)
    WindowFlusher reads both, computes stats, writes CSV, frees memory.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class NodeWindowData:
    """Accumulated raw data for one node in one time window.

    Both Thread 1 (TraceConsumer) and Thread 2 (SystemMetricsCollector) write
    into these fields under the SharedState lock. Thread 3 (WindowFlusher)
    reads them at flush time and computes aggregated statistics.

    Trace fields (written by TraceConsumer):
        cb_durations_us: List of individual callback durations in microseconds.
            Each entry is one completed callback (end_time - start_time).
            Used to compute mean, std, min, max, p95, p99, and cb_cpu_time_us.
        cb_count: Total callbacks completed. Equal to len(cb_durations_us).
        pub_count: Total publish events from this node.

    System fields (written by SystemMetricsCollector):
        Each list gets one sample per collection cycle (default 1/s).
        With 10 s windows, expect about 10 samples per list.
        The WindowFlusher computes mean (and max where applicable).
    """
    # --- Trace data ---
    cb_durations_us: list = field(default_factory=list)
    cb_count: int = 0
    pub_count: int = 0

    # --- Message take from the middleware (ros2:rmw_take) ---
    # take_lat_us: take delay of every message taken, in microseconds, computed as (instant of the take) - (source_timestamp written by the sender). It is a quantity DIFFERENT from cb_mean_us: that one says how long the callback ran, this one says how long the message waited to arrive. A CPU-starved node can have callbacks of normal duration and a take delay that grows, which the callback columns do not show.
    # take_count: messages actually taken (taken=1). Empty takes (taken=0) enter NEITHER here NOR the latency: they are executor spins without a message, not deliveries.
    #
    # On 4,000 consecutive takes in simulation: min 49.9 us, median 229.7, p95 439.4, max 1085.5, and ZERO negative delays, which shows that source_timestamp and the trace clock share the epoch and the subtraction makes sense.
    take_lat_us: list = field(default_factory=list)
    take_count: int = 0

    # --- Trace data, native path ---
    # With trace_backend=native the durations do not arrive one at a time but in blocks already aggregated by the C++ aggregator. Keeping them as ndarrays of uint32 in nanoseconds avoids building a hundred thousand float objects per window, which is exactly the cost the native path exists to remove.
    #
    # Sum, minimum and maximum arrive EXACT from the C++ and stay exact even when the samples are truncated so as not to blow the memory: cb_count and cb_cpu_time_us are the columns localisation rests on and must never degrade. Only standard deviation and percentiles rely on the samples.
    cb_ns_arrays: list = field(default_factory=list)
    cb_sum_ns: int = 0
    cb_min_ns: int = 2 ** 32 - 1
    cb_max_ns: int = 0

    # --- System metrics samples ---
    cpu_samples: list = field(default_factory=list)           # CPU% per cycle
    rss_samples: list = field(default_factory=list)           # RSS in MB
    vms_samples: list = field(default_factory=list)           # VMS in MB
    threads_samples: list = field(default_factory=list)       # Thread count
    io_read_rate_samples: list = field(default_factory=list)  # KB/s
    io_write_rate_samples: list = field(default_factory=list) # KB/s
    vol_ctx_rate_samples: list = field(default_factory=list)  # Voluntary ctx sw /s
    invol_ctx_rate_samples: list = field(default_factory=list) # Involuntary ctx sw /s
    majflt_rate_samples: list = field(default_factory=list)   # Major page faults /s
    minflt_rate_samples: list = field(default_factory=list)   # Minor page faults /s


@dataclass
class GlobalMetricsSample:
    """One sample of system-wide metrics (not per-process).

    Collected once per cycle by SystemMetricsCollector._sample_global().
    These values are identical for all nodes in the same window: they describe the overall system state, not individual processes.
    Useful as context for anomaly detection: if all nodes slow down
    simultaneously and global_cpu_pct is 100%, the problem is system-wide.
    """
    cpu_pct: float = 0.0            # Total CPU% across all cores
    ram_pct: float = 0.0            # RAM usage percentage
    ram_avail_mb: float = 0.0       # Available RAM in MB
    load_1m: float = 0.0            # 1-minute load average
    load_5m: float = 0.0            # 5-minute load average
    cpu_freq_ghz: float = 0.0      # Current CPU frequency
    gpu_util_pct: float = 0.0       # GPU utilization % (0 if no GPU)
    gpu_mem_used_mb: float = 0.0    # GPU memory used in MB
    gpu_mem_total_mb: float = 0.0   # GPU memory total in MB
    gpu_temp_c: float = 0.0         # GPU temperature in Celsius


@dataclass
class PidSample:
    """Result of sampling one Linux process (PID) exactly once per cycle.

    WHY THIS EXISTS:
    Multiple nodes can share the same PID (e.g., 18 nodes inside the Gazebo
    process, or component nodes loaded as plugins). System metrics are
    per-process, not per-node. This dataclass ensures each PID is sampled
    ONCE per cycle, and the identical result is distributed to all nodes.

    This design solves three bugs from the single-file version:
    1. cpu_percent() is delta-based: calling it N times for the same PID
       returns a valid delta only on the first call (~0% on subsequent calls).
    2. memory_info() called N times returns slightly different values.
    3. Cumulative counters (io_counters, ctx_switches) share a prev_time
       that was updated by the first metric, making dt≈0 for the second.

    Fields with None mean "not available this cycle" (warm-up or AccessDenied).
    """
    cpu_percent: float = 0.0
    rss_mb: float = 0.0
    vms_mb: float = 0.0
    num_threads: int = 0
    io_read_rate_kbs: Optional[float] = None
    io_write_rate_kbs: Optional[float] = None
    vol_ctx_rate: Optional[float] = None
    invol_ctx_rate: Optional[float] = None
    # The page faults. WHY: they are the channel through which memory PRESSURE is observed, which is a different thing from a leak. Under memory.high the kernel does not deny memory, it RECLAIMS it: rss can even DROP while the process slows down, and none of the other metrics shows it.
    majflt_rate: Optional[float] = None
    minflt_rate: Optional[float] = None
