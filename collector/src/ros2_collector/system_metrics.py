"""
Thread 2: System metrics collector.

Periodically samples per-process and global system metrics via psutil.

Key design: PID-once sampling
    Multiple ROS 2 nodes can share the same Linux PID (component nodes,
    controller plugins inside Gazebo). System metrics are per-process,
    not per-node. This thread samples each unique PID exactly ONCE per
    cycle and distributes the identical PidSample to all nodes in that
    process.

    This solves three bugs:
    1. cpu_percent() is delta-based → calling it N times per PID gives
       valid result only on the 1st call (subsequent calls get dt≈0 → ~0%).
    2. memory_info() called N times returns slightly different values.
    3. Cumulative counters (I/O, ctx_switches) share prev_time, which was
       updated by the first metric making dt≈0 for the second.

Warm-up:
    New PIDs need a warm-up cycle: cpu_percent() needs a prior call to
    establish a baseline, and cumulative counters need initial values.
    The first cycle returns None (no data) and records baselines.

Which PIDs:
    The PIDs come from state.node_pid_map and nothing else. The discovery fills it with the nodes matched BY NAME and, to reach a process hosting nodes whose names differ from its executable (ros2_control_node with 37 nodes on a TIAGo Pro), also with the processes registered with the tracer ('lttng list -u') and those of the cgroup of the stack, as "unknown_<pid>" placeholders (discovery.discover_traced_processes, config `system_metrics.psutil_tutti_i_tracciati`). Here a placeholder is a name like any other and its PID is sampled once per cycle. The name matches the one the trace consumer gives to the events of that PID, so psutil and trace are in the same row.

GPU metrics:
    If gpu_metrics=true in config AND pynvml is installed, collects
    GPU utilization, memory, and temperature from the first NVIDIA GPU.
    Install: pip3 install nvidia-ml-py
"""

import glob
import logging
import os
import statistics
import threading
import time
from typing import Optional

import psutil

from .models import NodeWindowData, GlobalMetricsSample, PidSample
from .state import SharedState, is_placeholder

log = logging.getLogger("ros2_collector")

# Optional GPU support
try:
    import pynvml
    HAS_PYNVML = True
except ImportError:
    pynvml = None
    HAS_PYNVML = False


# ── CPU frequency: three sources, one declared ──
#
# WHY. On the TIAGo Pro, read through psutil, cpu_freq_ghz is between 1.891 and 1.900 in every window of every run: it is the base frequency of the processor, not the current one, while another reading of the same machine moves from 3.80 down to 3.60 GHz under load. psutil.cpu_freq().current on Linux reads the MEAN of scaling_cur_freq over the cores when the cpufreq folder exists in sysfs and /proc/cpuinfo otherwise, and what a real-time kernel exposes there depends on the machine. Therefore:
#   - the reading is explicit, file by file, with the MEDIAN of the cores (a core in turbo or a parked one does not move the median, it moves the mean);
#   - the source is chosen with `system_metrics.cpu_freq_fonte` ("auto" | "sysfs" | "cpuinfo" | "psutil"), so if on a machine sysfs is constant and cpuinfo moves, one line of config changes and not the code;
#   - the source used is written in the log ONCE and in session_info.json;
#   - at startup the three readings are logged side by side: it is the number that says, at the first recording on the robot, which source is alive.
# Unit and column unchanged: GHz, three decimals, cpu_freq_ghz.

CPU_SYS_ROOT = "/sys/devices/system/cpu"


def _read_khz(paths: list) -> list:
    """The integer values (kHz) of the readable files among those given."""
    values = []
    for f in paths:
        try:
            with open(f) as fh:
                values.append(int(fh.read().strip()))
        except (OSError, ValueError):
            continue
    return values


def cpu_freq_sysfs_ghz(root: str = CPU_SYS_ROOT) -> Optional[float]:
    """Median of scaling_cur_freq over the cores, in GHz, or None if sysfs is missing.

    First cpufreq/policy*/scaling_cur_freq (one file per policy, recent kernels), then cpu*/cpufreq/scaling_cur_freq (one file per core, old kernels): they are the same two paths psutil tries, in the same order. kHz -> GHz: / 1e6.
    """
    per_policy = sorted(glob.glob(f"{root}/cpufreq/policy*/scaling_cur_freq"))
    values = _read_khz(per_policy)
    if not values:
        per_core = sorted(glob.glob(f"{root}/cpu[0-9]*/cpufreq/scaling_cur_freq"))
        values = _read_khz(per_core)
    if not values:
        return None
    return round(statistics.median(values) / 1e6, 3)


def cpu_freq_cpuinfo_ghz(path: str = "/proc/cpuinfo") -> Optional[float]:
    """Median of the "cpu MHz" lines of /proc/cpuinfo, in GHz, or None.

    On x86 the kernel writes there the EFFECTIVE frequency (APERF/MPERF ratio) when it can compute it, otherwise the TSC calibration frequency, which is a constant: in that case this source is alive but says nothing, and the startup diagnostics show it (three identical readings).
    """
    values = []
    try:
        with open(path) as fh:
            for line in fh:
                if line.startswith("cpu MHz"):
                    try:
                        values.append(float(line.split(":", 1)[1]))
                    except (IndexError, ValueError):
                        continue
    except OSError:
        return None
    if not values:
        return None
    return round(statistics.median(values) / 1000.0, 3)


def cpu_freq_psutil_ghz() -> Optional[float]:
    """psutil.cpu_freq().current in GHz (the usual reading), or None."""
    try:
        freq = psutil.cpu_freq()
    except Exception:                       # noqa: BLE001
        return None
    if not freq or not freq.current:
        return None
    return round(freq.current / 1000.0, 3)


def read_cpu_freq_ghz(source: str = "auto") -> tuple:
    """(frequency in GHz or None, name of the source used).

    source: "auto" tries sysfs and then psutil (the usual reading) and stops at the first that answers; "sysfs", "cpuinfo" and "psutil" force that single source and if it does not answer the column stays unmeasured (None -> empty cell in schema 2, not a fake zero).

    Why "auto" does NOT go through cpuinfo: on the TIAGo Pro sysfs cpufreq is not readable (cpu_governor None in the provenance files), so "auto" would fall on cpuinfo, which here takes the MEDIAN of the "cpu MHz" lines, while psutil takes the MEAN: on a processor with 16 performance threads at a nominal 2.1 GHz and 8 efficiency cores at 1.5 the mean is 1.900 and the median 2.100. The column would change value on the same robot by pure aggregation, and whoever reads the CSVs would take it for a change of machine. With "auto" = sysfs if present, otherwise psutil, the recordings of one machine stay comparable; cpuinfo stays available as an explicit source.
    """
    order = {
        "auto": ("sysfs", "psutil"),
        "sysfs": ("sysfs",),
        "cpuinfo": ("cpuinfo",),
        "psutil": ("psutil",),
    }.get(source, ("sysfs", "psutil"))
    readers = {
        "sysfs": cpu_freq_sysfs_ghz,
        "cpuinfo": cpu_freq_cpuinfo_ghz,
        "psutil": cpu_freq_psutil_ghz,
    }
    for name in order:
        value = readers[name]()
        if value is not None:
            return value, name
    return None, "assente"


def cpu_freq_diagnostics() -> dict:
    """The three readings side by side, for the startup log."""
    return {
        "sysfs": cpu_freq_sysfs_ghz(),
        "cpuinfo": cpu_freq_cpuinfo_ghz(),
        "psutil": cpu_freq_psutil_ghz(),
    }


class SystemMetricsCollector(threading.Thread):
    """Samples system metrics and distributes them to node windows."""

    def __init__(self, state: SharedState):
        super().__init__(name="SystemMetrics", daemon=True)
        self.state = state
        self.interval = state.config["system_metrics"]["sample_interval_ms"] / 1000.0
        self.per_pid_metrics = state.config["system_metrics"]["per_pid"]
        self.global_metrics = state.config["system_metrics"]["global"]

        # GPU initialization
        self.gpu_enabled = (
            state.config["system_metrics"].get("gpu_metrics", False) and HAS_PYNVML
        )
        self._gpu_handle = None
        if self.gpu_enabled:
            try:
                pynvml.nvmlInit()
                self._gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                log.info("GPU metrics enabled")
            except Exception as e:
                log.warning("GPU metrics disabled: %s", e)
                self.gpu_enabled = False

        # Declared in the state: with schema 2 the gpu_* columns of a machine without a GPU come out NA instead of zeros that look like measurements.
        state.gpu_active = self.gpu_enabled

        # CPU frequency: source chosen by the config, readings side by side in the log only once (see the comment above read_cpu_freq_ghz).
        self.cpu_freq_source_cfg = str(
            state.config["system_metrics"].get("cpu_freq_fonte", "auto") or "auto")
        self._cpu_freq_source_logged = False
        if "cpu_freq_ghz" in self.global_metrics:
            d = cpu_freq_diagnostics()
            log.info("cpu_freq at startup: sysfs=%s cpuinfo=%s psutil=%s GHz "
                     "(configured source: %s)", d["sysfs"], d["cpuinfo"],
                     d["psutil"], self.cpu_freq_source_cfg)
            state.cpu_freq_diagnostics = d

        # Count of the sampled PIDs and of the placeholders among them, logged when it changes: it says whether the traced processes without a name are being sampled.
        self._pid_count_logged = (-1, -1)

        # Warm up global CPU (first call always returns 0)
        psutil.cpu_percent()

    def run(self):
        log.info("SystemMetricsCollector started (interval: %.1fs)", self.interval)

        while not self.state.shutdown.wait(timeout=self.interval):
            try:
                self._sample()
            except Exception as e:
                log.error("SystemMetrics error: %s", e, exc_info=True)

        log.info("SystemMetricsCollector stopped.")

    # ── Main sampling cycle ──

    def _sample(self):
        """One complete sampling cycle.

        1. Build reverse map: PID → [node_names]
        2. Sample each unique PID once → PidSample
        3. Distribute PidSample to all nodes in that PID
        4. Sample global system metrics
        """
        now_ns = time.time_ns()
        now_s = now_ns / 1e9

        with self.state.lock:
            wid = self.state.window_id(now_ns)

            # Step 1: PID → nodes (skip dead PIDs, PID 0, filtered nodes).
            # The "unknown_<pid>" placeholders of the traced processes without a name (discovery.discover_traced_processes) are in node_pid_map like the others and arrive here with no special treatment: their row comes out with only the psutil columns (plus the events the trace attributes to the same name), and the postprocess with --ponte copies them onto the nodes of the creation session with that vpid.
            pid_to_nodes: dict[int, list[str]] = {}
            n_placeholders = 0
            for node_name, pid in list(self.state.node_pid_map.items()):
                if pid <= 0 or pid in self.state.dead_pids:
                    continue
                if not self.state.should_track_node(node_name):
                    continue
                pid_to_nodes.setdefault(pid, []).append(node_name)
                if is_placeholder(node_name):
                    n_placeholders += 1
            count = (len(pid_to_nodes), n_placeholders)
            if count != self._pid_count_logged:
                self._pid_count_logged = count
                log.info("psutil: %d PIDs sampled, of which %d placeholders "
                         "of traced processes without a name", *count)

            # Step 2+3: Sample each PID once, distribute to nodes
            for pid, node_names in pid_to_nodes.items():
                sample = self._sample_pid_once(pid, now_s)
                if sample is None:
                    continue
                for node_name in node_names:
                    nwd = self.state.window_bucket(wid, node_name)
                    if nwd is None:
                        continue
                    self._apply_sample_to_node(nwd, sample)

            # Step 4: Global metrics
            self._sample_global(wid)

    # ── Per-PID sampling ──

    def _sample_pid_once(self, pid: int, now_s: float) -> Optional[PidSample]:
        """Sample all metrics for one PID in a single shot.

        Returns PidSample, or None if PID is warming up or dead.
        """
        proc = self.state.pid_processes.get(pid)
        if proc is None:
            return self._warmup_new_pid(pid, now_s)

        sample = PidSample()

        try:
            if "cpu_percent" in self.per_pid_metrics:
                sample.cpu_percent = proc.cpu_percent()

            mem = proc.memory_info()
            if "rss_mb" in self.per_pid_metrics:
                sample.rss_mb = mem.rss / (1024 * 1024)
            if "vms_mb" in self.per_pid_metrics:
                sample.vms_mb = mem.vms / (1024 * 1024)

            if "num_threads" in self.per_pid_metrics:
                sample.num_threads = proc.num_threads()

            # Compute delta time ONCE for all rate calculations
            prev_time = self.state.pid_last_sample_time.get(pid, now_s)
            dt = now_s - prev_time
            prev = self.state.pid_cumulative.get(pid, {})

            if "io_counters" in self.per_pid_metrics:
                self._compute_io_rates(proc, pid, sample, prev, dt)

            if "ctx_switches" in self.per_pid_metrics:
                self._compute_ctx_rates(proc, pid, sample, prev, dt)

            # The page faults are read from /proc/PID/stat and not from psutil: psutil does not expose them on Linux. They are CUMULATIVE counters, so they are turned into a rate like io and ctx, with the same dt.
            if "page_faults" in self.per_pid_metrics:
                self._compute_flt_rates(pid, sample, prev, dt)

            # Update timestamp AFTER all rate computations
            self.state.pid_last_sample_time[pid] = now_s

        except psutil.NoSuchProcess:
            self._mark_dead_pid(pid)
            return None
        except psutil.AccessDenied as e:
            log.debug("AccessDenied for PID %d: %s", pid, e)

        return sample

    # ── Warm-up ──

    def _warmup_new_pid(self, pid: int, now_s: float) -> Optional[PidSample]:
        """Initialize a new PID: create Process, establish baselines.

        Returns None (skip this cycle). Next cycle will return valid data.
        """
        try:
            proc = psutil.Process(pid)
            self.state.pid_processes[pid] = proc
        except psutil.NoSuchProcess:
            self._mark_dead_pid(pid)
            return None

        # Warm-up cpu_percent (first call always returns 0.0)
        try:
            proc.cpu_percent()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

        # Initialize cumulative counter baselines
        if pid not in self.state.pid_cumulative:
            self.state.pid_cumulative[pid] = {}

        try:
            io = proc.io_counters()
            self.state.pid_cumulative[pid]["io_read_bytes"] = io.read_bytes
            self.state.pid_cumulative[pid]["io_write_bytes"] = io.write_bytes
        except (psutil.AccessDenied, AttributeError, psutil.NoSuchProcess):
            pass

        try:
            ctx = proc.num_ctx_switches()
            self.state.pid_cumulative[pid]["vol_ctx"] = ctx.voluntary
            self.state.pid_cumulative[pid]["invol_ctx"] = ctx.involuntary
        except (psutil.AccessDenied, AttributeError, psutil.NoSuchProcess):
            pass

        self.state.pid_last_sample_time[pid] = now_s
        log.debug("Started monitoring PID %d (warm-up cycle)", pid)
        return None

    # ── Rate computation ──

    def _compute_io_rates(self, proc, pid: int, sample: PidSample,
                          prev: dict, dt: float):
        """Compute I/O read/write rates from cumulative counters."""
        try:
            io = proc.io_counters()
        except (psutil.AccessDenied, AttributeError):
            return

        if dt > 0 and "io_read_bytes" in prev:
            sample.io_read_rate_kbs = max(
                0.0, (io.read_bytes - prev["io_read_bytes"]) / dt / 1024)
            sample.io_write_rate_kbs = max(
                0.0, (io.write_bytes - prev["io_write_bytes"]) / dt / 1024)

        if pid not in self.state.pid_cumulative:
            self.state.pid_cumulative[pid] = {}
        self.state.pid_cumulative[pid]["io_read_bytes"] = io.read_bytes
        self.state.pid_cumulative[pid]["io_write_bytes"] = io.write_bytes

    def _compute_ctx_rates(self, proc, pid: int, sample: PidSample,
                           prev: dict, dt: float):
        """Compute context switch rates from cumulative counters."""
        try:
            ctx = proc.num_ctx_switches()
        except (psutil.AccessDenied, AttributeError):
            return

        if dt > 0 and "vol_ctx" in prev:
            sample.vol_ctx_rate = max(
                0.0, (ctx.voluntary - prev["vol_ctx"]) / dt)
            sample.invol_ctx_rate = max(
                0.0, (ctx.involuntary - prev["invol_ctx"]) / dt)

        if pid not in self.state.pid_cumulative:
            self.state.pid_cumulative[pid] = {}
        self.state.pid_cumulative[pid]["vol_ctx"] = ctx.voluntary
        self.state.pid_cumulative[pid]["invol_ctx"] = ctx.involuntary

    # ── Apply sample to node ──

    @staticmethod
    def _apply_sample_to_node(nwd: NodeWindowData, sample: PidSample):
        """Copy PidSample values into a node's window accumulator.

        Called for EVERY node sharing the sampled PID. All nodes get
        identical values, which is correct because system metrics are per-process.
        """
        nwd.cpu_samples.append(sample.cpu_percent)
        nwd.rss_samples.append(sample.rss_mb)
        nwd.vms_samples.append(sample.vms_mb)
        nwd.threads_samples.append(sample.num_threads)

        if sample.io_read_rate_kbs is not None:
            nwd.io_read_rate_samples.append(sample.io_read_rate_kbs)
        if sample.io_write_rate_kbs is not None:
            nwd.io_write_rate_samples.append(sample.io_write_rate_kbs)
        if sample.vol_ctx_rate is not None:
            nwd.vol_ctx_rate_samples.append(sample.vol_ctx_rate)
        if sample.invol_ctx_rate is not None:
            nwd.invol_ctx_rate_samples.append(sample.invol_ctx_rate)
        if sample.majflt_rate is not None:
            nwd.majflt_rate_samples.append(sample.majflt_rate)
        if sample.minflt_rate is not None:
            nwd.minflt_rate_samples.append(sample.minflt_rate)

    # ── Page faults ──

    @staticmethod
    def _read_flt(pid: int):
        """Cumulative (minflt, majflt) from /proc/PID/stat, or None.

        The fields are the 10th and the 12th (counting from 1). The parsing starts from rindex(')') because the command name is in parentheses and CAN CONTAIN SPACES: splitting the whole line would break the index on every process with a space in its name, that is silently and only on some nodes.
        """
        try:
            with open(f"/proc/{pid}/stat") as fh:
                line = fh.read()
            fields = line[line.rindex(")") + 2:].split()
            # after the parenthesis the first field is the 3rd: minflt is the 10th, majflt the 12th
            return int(fields[10 - 3]), int(fields[12 - 3])
        except (OSError, ValueError, IndexError):
            return None

    def _compute_flt_rates(self, pid: int, sample: PidSample,
                           prev: dict, dt: float):
        read = self._read_flt(pid)
        if read is None:
            return
        minflt, majflt = read
        if dt > 0 and "minflt" in prev:
            # max(0, ...) as for the other counters: a recycled PID can make the counter go back, and a negative rate is worse than a missing rate because it passes the checks.
            sample.minflt_rate = max(0.0, (minflt - prev["minflt"]) / dt)
            sample.majflt_rate = max(0.0, (majflt - prev["majflt"]) / dt)
        self.state.pid_cumulative.setdefault(pid, {})
        self.state.pid_cumulative[pid]["minflt"] = minflt
        self.state.pid_cumulative[pid]["majflt"] = majflt

    # ── Global metrics ──

    def _sample_global(self, wid: int):
        """Sample system-wide metrics (CPU, RAM, load, GPU)."""
        sample = GlobalMetricsSample()

        if "cpu_percent_total" in self.global_metrics:
            sample.cpu_pct = psutil.cpu_percent()

        if "ram_used_percent" in self.global_metrics:
            vm = psutil.virtual_memory()
            sample.ram_pct = vm.percent
            sample.ram_avail_mb = vm.available / (1024 * 1024)

        if "load_average" in self.global_metrics:
            load = os.getloadavg()
            sample.load_1m = load[0]
            sample.load_5m = load[1]

        if "cpu_freq_ghz" in self.global_metrics:
            # The reading goes through read_cpu_freq_ghz with the configured source (see the comment above it). Unit GHz, three decimals in the flusher.
            value, source = read_cpu_freq_ghz(self.cpu_freq_source_cfg)
            if not self._cpu_freq_source_logged:
                self._cpu_freq_source_logged = True
                self.state.cpu_freq_source = source
                if value is None:
                    log.warning("cpu_freq_ghz: no source answers "
                                "(configured: %s): the column comes out empty "
                                "in schema 2 and 0.0 in schema 1",
                                self.cpu_freq_source_cfg)
                else:
                    log.info("cpu_freq_ghz read from %s (first reading %.3f "
                             "GHz)", source, value)
            if value is not None:
                sample.cpu_freq_ghz = value

        if self.gpu_enabled:
            try:
                util = pynvml.nvmlDeviceGetUtilizationRates(self._gpu_handle)
                sample.gpu_util_pct = util.gpu
                mem = pynvml.nvmlDeviceGetMemoryInfo(self._gpu_handle)
                sample.gpu_mem_used_mb = mem.used / (1024 * 1024)
                sample.gpu_mem_total_mb = mem.total / (1024 * 1024)
                sample.gpu_temp_c = pynvml.nvmlDeviceGetTemperature(
                    self._gpu_handle, pynvml.NVML_TEMPERATURE_GPU)
            except Exception:
                pass

        self.state.global_samples[wid].append(sample)

    # ── PID death ──

    def _mark_dead_pid(self, pid: int):
        """Mark PID as dead, write tombstones, and log all affected nodes."""
        if pid in self.state.dead_pids:
            return
        self.state.dead_pids.add(pid)

        # Tombstones: closes the name -> PID history and records the last window seen and the pid of every node that disappeared. Bookkeeping in memory plus the rewrite of a small file, only when a process dies: a rare event, negligible cost even while recording.
        affected = self.state.mark_pid_death(pid)
        if affected and self.state.honesty_enabled and self.state.output_dir:
            try:
                self.state.write_tombstones(self.state.output_dir)
            except OSError as e:
                log.warning("tombstones.json not writable: %s", e)

        if affected:
            warning = (f"PID {pid} dead, {len(affected)} nodes affected: "
                       + ", ".join(affected[:5])
                       + (f" +{len(affected)-5} more" if len(affected) > 5 else ""))
        else:
            warning = f"PID {pid}: Process not found"

        self.state.stats["warnings"].append(warning)
        log.warning(warning)
