# ROS 2 Runtime Collector: technical documentation

This document describes what the collector writes and how it computes it. Every statement refers to the code in `src/ros2_collector/` and to the shipped `config.yaml`, which is the configuration of every session of the dataset (DOI [10.5281/zenodo.25203650](https://doi.org/10.5281/zenodo.25203650), version 2.0.0).

## 1. Overview

The collector fuses two sources into one row per node per window.

The first source is the LTTng tracing built into ROS 2: the `tracetools` package puts userspace tracepoints in `rclcpp`, `rcl` and `rmw`, and every ROS 2 process emits events when a callback starts and ends, when a message is published or taken, and when a node, a subscription, a publisher or a timer is created. Python nodes emit the callback events only when their interpreter loads `tools/rclpy_tracing`, because `rclpy` never enters `rclcpp`.

The second source is `/proc`, read through psutil and directly: for each process hosting ROS 2 nodes, processor use, memory, threads, disk I/O, context switches and page faults; for the machine, processor and memory use, load, CPU frequency and, where a reader exists, the GPU.

Both sources are aggregated into fixed windows of `window_seconds` (10 in `config.yaml`). Each row holds, for one node in one window, the statistics of its callbacks, publications and takes and the counters of its process and of the machine.

There are two capture modes. In `live` mode babeltrace2 reads the LTTng live stream while the session runs and the CSV is complete at the end. In `disk` mode, the mode of every recording of the dataset, LTTng writes the raw trace to disk and nothing decodes it during the session, so that decoding does not compete for processor time with the stack it measures: the collector writes the process and machine columns as the session runs, and `python3 -m ros2_collector.postprocess` fills the trace columns afterwards, in parallel, on another machine (section 8).

## 2. The 43 columns

The table lists the 43 columns of output schema 2 in the order of the CSV header. Schema 1 has the first 41, in the same order, and writes a zero where schema 2 leaves the cell empty (section 4). Layer says where the column is measured: `rclcpp`, `rcl` and `rmw` are the three ROS layers of the tracepoints, OS is the operating system read through `/proc`.

| column | unit | layer | meaning |
|---|---|---|---|
| `window_start` | ISO 8601, UTC | | start of the window, `t0_ns + window_id * window_seconds` |
| `window_end` | ISO 8601, UTC | | end of the window (exclusive) |
| `window_id` | integer | | index of the window, counted from zero at `t0_ns`, the start of the collector (section 10) |
| `node_name` | | | full ROS 2 node name, or `unknown_<pid>` for a traced process without a node name (section 9) |
| `pid` | | | Linux process that hosted the node in this window |
| `cb_count` | count | rclcpp | callbacks of the node that ended in the window |
| `cb_mean_us` | µs | rclcpp | mean callback duration |
| `cb_std_us` | µs | rclcpp | sample standard deviation of the callback durations (0 with fewer than two) |
| `cb_min_us` | µs | rclcpp | shortest callback |
| `cb_max_us` | µs | rclcpp | longest callback |
| `cb_p95_us` | µs | rclcpp | 95th percentile of the callback durations, linear interpolation |
| `cb_p99_us` | µs | rclcpp | 99th percentile of the callback durations, linear interpolation |
| `pub_count` | count | rcl | messages published by the node (`ros2:rcl_publish`) |
| `take_count` | count | rmw | messages taken by the node from the middleware (`ros2:rmw_take` with `taken=1`); calls that found the queue empty are not counted, and a take without a sender timestamp is counted and has no delay |
| `take_lat_mean_us` | µs | rmw | mean take delay: the moment of the take minus the timestamp the sender wrote into the message, so transport plus the wait in the reader's queue; it is the message age of ROS 2 topic statistics, measured at the take |
| `take_lat_p95_us` | µs | rmw | 95th percentile of the take delay |
| `take_lat_max_us` | µs | rmw | largest take delay |
| `cb_cpu_time_us` | µs | rclcpp | wall-clock time the node spent inside its callbacks, the sum of their durations; not processor time: a callback that is preempted lasts longer without consuming more |
| `cb_cpu_share` | 0 to 1 | rclcpp | `cb_cpu_time_us` of the node divided by the same sum over every node of its process in the window; 0 when the process has no callback time |
| `cpu_pct_mean` | % of one logical CPU | OS, process | mean processor use of the process (above 100 for a process that runs several threads at once) |
| `cpu_pct_max` | % of one logical CPU | OS, process | highest sample of the window |
| `rss_mb_mean` | MiB | OS, process | mean resident memory; the tracer maps its ring buffers into every traced process, so it includes a constant offset |
| `rss_mb_max` | MiB | OS, process | highest resident memory sample |
| `vms_mb_mean` | MiB | OS, process | mean virtual memory |
| `num_threads_mean` | count | OS, process | mean number of threads |
| `io_read_kbs` | KiB/s | OS, process | disk read rate (`/proc/<pid>/io`) |
| `io_write_kbs` | KiB/s | OS, process | disk write rate |
| `vol_ctx_per_s` | 1/s | OS, process | voluntary context switches per second of the main thread of the process: psutil reads them from `/proc/<pid>/status`, which does not count the other threads |
| `invol_ctx_per_s` | 1/s | OS, process | involuntary context switches per second of the main thread of the process, read in the same way |
| `majflt_al_s` | 1/s | OS, process | major page faults per second, from `/proc/<pid>/stat`, because psutil does not expose them on Linux; called `majflt_per_s` in the paper and in the data deposit |
| `minflt_al_s` | 1/s | OS, process | minor page faults per second; called `minflt_per_s` in the paper and in the data deposit |
| `global_cpu_pct` | % | OS, machine | processor use of the whole machine |
| `global_ram_pct` | % | OS, machine | memory use of the machine |
| `global_ram_avail_mb` | MiB | OS, machine | available memory (free plus reclaimable) |
| `load_avg_1m` | | OS, machine | one-minute load average |
| `load_avg_5m` | | OS, machine | five-minute load average |
| `cpu_freq_ghz` | GHz | OS, machine | processor frequency, from the source of `system_metrics.cpu_freq_fonte` (section 6) |
| `gpu_util_pct` | % | OS, machine | GPU utilisation, through the NVIDIA management library |
| `gpu_mem_used_mb` | MiB | OS, machine | GPU memory in use |
| `gpu_mem_total_mb` | MiB | OS, machine | total GPU memory |
| `gpu_temp_c` | °C | OS, machine | GPU temperature |
| `attribution_source` | | | where the numbers of the row came from, `cb=<source>\|sys=<source>` (section 3) |
| `generation` | integer | | starts at 1 and increases when the nodes of the session are restarted under new process identifiers (section 3) |

Granularity. The trace columns (`cb_*`, `pub_count`, `take_*`) belong to the node. The process columns (`cpu_pct_mean` to `minflt_al_s`) are sampled once per process and copied identical onto every node the process hosts: inside one process only the trace columns tell one node from another. The machine columns (`global_*`, `load_avg_*`, `cpu_freq_ghz`, `gpu_*`) are identical on every row of a window.

Sampling and rounding. The process and machine columns are means (or maxima) of samples taken every `sample_interval_ms` (1000 ms), so about ten per window. Values are rounded when the row is written: two decimals, except `num_threads_mean`, `global_ram_avail_mb` and the GPU columns (one), `cpu_freq_ghz` (three) and `cb_cpu_share` (four).

GPU columns. Every session of the dataset ran with `gpu_metrics: true` on machines without a GPU reader, so the four GPU columns are defined on every row and empty on all of them (zero in schema 1).

The raw event CSV, written only with `save_mode` raw or both, has 8 columns: `timestamp_ns`, `timestamp_iso`, `event_type`, `node_name`, `pid`, `tid`, `cpu_id`, `details` (the event fields as JSON).

## 3. Declared provenance: attribution_source and generation

`attribution_source` declares, for each half of the row, how its numbers were obtained: `cb=<source>|sys=<source>`. The tokens are written as the collector names them; the data deposit and the paper use the English names in the last column of the table.

| token | meaning | name in the deposit |
|---|---|---|
| `cb=lttng_ust` | the node emitted callback or publication events in the session (with the postprocess, anywhere in the session; in live mode, before the window was written): its trace numbers, zero included, are measurements | `cb=lttng_ust` |
| `cb=assente` | no callback or publication event was ever seen from this node: the callback fields and `pub_count` are empty; the take columns are governed separately and can be present (below) | `cb=absent` |
| `sys=psutil_diretto` | the row on which the collector sampled the process during the run, under the only node name its discovery had matched to that process; it does not say that the process hosts this node alone (below) | `sys=psutil_exclusive` |
| `sys=psutil_condiviso` | the discovery matched several node names to the process: the row carries the metrics of the process, identical on every name that shares it | `sys=psutil_shared` |
| `sys=assente` | no process sample in this window | `sys=absent` |
| suffix `_sottostringa` | the link from the node name to the process came from a substring of the command line, used only when no exact match existed | `_substring` |
| suffix `_tracciato` | the row is an `unknown_<pid>` placeholder of a traced process without a node name, sampled by its process identifier (section 9) | `_traced` |
| suffix `_ponte` | the postprocess took the process of this row from the creation session: its process columns come from the row of the process that the tracepoints give to the node in that window (copied or, for a row the discovery did not write, created), or were emptied (`sys=assente_ponte`); `psutil_diretto_ponte` when one name is on that process, `psutil_condiviso_ponte` when several are | `_creation_session` |

The label `sys=psutil_diretto` is decided during the run, from the names the collector had matched to the process at that moment (in disk mode, those of the discovery). The postprocess can then bind other names to the same process through the creation session: their rows carry copies of the same values, marked `psutil_condiviso_ponte`, while the sampled row keeps `psutil_diretto`. So `psutil_diretto` marks the row on which the process was sampled, not a process with one node. To know whether a node shares its process, count the names per (`window_id`, `pid`).

The `cb` flag covers callbacks and publications together, so a row marked `cb=lttng_ust` on the strength of its publications can still have empty callback fields. The take columns are governed separately, by whether the node ever took a message in the session, and can be present on a row marked `cb=assente`. With the experimental publication observer (section 8) a third field appears, `cb=...|pub=...|sys=...`, with `pub=lttng_ust`, `pub=osservato` (count read from the wire) or `pub=assente`; no session of the dataset has it.

`generation` starts at 1 and increases by one when nodes that died are reborn under new process identifiers during the session, at most once every `onesta.generation_gap_seconds` (60 s), so that a restart of the whole stack counts once. Rows written before and after a restart stay distinguishable without splitting the session. The generation of a window is one plus the number of restarts that happened before its end.

## 4. Schema 1 and schema 2

`onesta.enabled` in `config.yaml` selects the output schema, and `session_info.json` declares it in `schema_version`. Every session of the dataset is schema 2. The postprocess reads the schema from the `onesta` section of the configuration that `session_info.json` holds: a session without it is read as schema 1, with a warning. A session in the format of the data deposit, which names that section `honesty` and the two page-fault columns `majflt_per_s` and `minflt_per_s`, is read as schema 1 as well and loses its schema 2 columns, with a warning that says so: give it back the names of the collector (section 11) before decoding it again.

Schema 1 has 41 columns and writes 0 wherever nothing was measured, so an unmeasured channel and a measured zero are the same number.

Schema 2 adds `attribution_source` and `generation` at the end and keeps the two apart: an empty cell means that the channel was not observable for that node in that window, a zero that the measurement was taken and returned zero. The difference matters to a detector: stored as zeros, the empty callback columns of a Python node whose callbacks are not traced would teach it that the node runs no callbacks, and any callback the node later ran would look like a degradation. Concretely: the callback fields are empty for a node that never emitted a callback event in the session, and for a node that did, the count of a silent window is 0 while its duration statistics are empty; `pub_count` is empty for a node that never published; the take fields follow the same two levels, and the take delays are empty when no taken message carried a sender timestamp; each process field is empty when that field had no sample in the window (warm-up of a new process, permission denied); the machine fields are empty when the window has no machine sample, and `cpu_freq_ghz` when no frequency source answered; the GPU fields are empty when no GPU is read. Schema 2 also writes `node_pid_map.json` and `tombstones.json` (section 5).

## 5. What a session writes

Each session creates `traces/session_<YYYYMMDD>_<HHMMSS>/` under `output_dir`, with the date and time of the start in UTC:

| file | written by | content |
|---|---|---|
| `aggregated_000.csv` | the collector, then the postprocess | one row per (window, node); in disk mode the trace columns are filled by the postprocess |
| `aggregated_000.csv.psutil_only` | the postprocess | the file as the collector wrote it, kept untouched: every later postprocess reads it instead of the aggregate, so it is repeatable |
| `raw_events_000.csv` | the collector, live mode | one row per event, only with `save_mode` raw or both |
| `session_info.json` | the collector | version, schema version, description, timing, the full configuration as it really was, `t0_ns`, clock offset, nodes discovered with their PID, dead PIDs, counters, warnings, the source of `cpu_freq_ghz` |
| `graph.json` | the collector, at startup | the ROS graph from DDS discovery: every topic with its types, publishers and subscribers (section 9) |
| `node_pid_map.json` | the collector, schema 2 | the history of the node name to PID map, with validity times |
| `tombstones.json` | the collector, schema 2 | one record per node whose process died, with the last window it was seen in |
| `ctf/` | LTTng, disk mode | the raw trace of the run |
| `ponte.json` | the postprocess, with `--ponte` | what the creation session resolved and what it could not (section 8) |
| `processi_senza_nodo.csv` | the postprocess, schema 2 | the rows of traced processes that belong to no node, moved out of the aggregate (section 8) |
| `osservatore.jsonl` | the publication observer | counts read from the wire, only when the observer is on |

With `rolling_minutes` above zero the CSVs rotate (`aggregated_001.csv`, ...); every session of the dataset used 0, one file.

## 6. Configuration

Three layers, in decreasing priority: command-line arguments, the YAML file given with `--config` (default `config.yaml` in the current folder), the packaged defaults in `config.py`. The shipped `config.yaml` is the configuration of every recorded session, and `session_info.json` copies the configuration a session really used under `config`.

Since version 2.2.0 the packaged defaults are the values of the shipped `config.yaml`: `window_seconds` 10, `capture_mode` disk, `save_mode` aggregated, `rolling_minutes` 0, `onesta.enabled` true (output schema 2), the twelve tracepoints of the file with `rcl_publish` and `rmw_take`, `gpu_metrics` true; a test checks that the two agree. Up to version 2.1.2 the defaults were another configuration (5 s windows, live mode, output schema 1, four tracepoints without `rmw_take`), used by no recorded session. Live mode and output schema 1 remain available through the file (`capture_mode: live`, `onesta: false`). To read a session, read its parameters from `session_info.json`, never from the defaults: the postprocess does so, and a recorded session is decoded the same way whatever the defaults are. A start that finds no configuration file says so with a warning.

| key | `config.yaml` | meaning |
|---|---|---|
| `session_name` | `ros2_monitoring` | name of the LTTng session (an existing session with this name is destroyed first) |
| `save_mode` | `aggregated` | `aggregated`, `raw` or `both` |
| `capture_mode` | `disk` | `disk` or `live` (section 1) |
| `trace_backend`, `trace_agg_path` | `python`, empty | live mode only: the Python consumer or the experimental C++ aggregator of `native/` |
| `output_dir` | `./traces` | parent folder of the sessions |
| `window_seconds` | 10 | window length |
| `grace_period_seconds` | 30 | margin in trace time past the end of a window before it is written (section 10) |
| `stream_stall_seconds` | 120 | wall-clock seconds without progress of the trace before the pending windows are written |
| `drain_timeout_seconds` | 900 | seconds granted at the end for the live consumer to read what is still buffered |
| `rolling_minutes` | 0 | CSV rotation, 0 = one file |
| `node_filter`, `node_whitelist` | `all` | `whitelist` keeps only the listed nodes |
| `discovery` | absent | hosted nodes and their declared hosts (section 9) |
| `trace.enabled`, `trace.motivo` | true, empty | the trace switch (also `--no-trace`) and the free-text reason written when it is off |
| `tracepoints` | twelve | the tracepoints enabled in the session (section 7) |
| `onesta.enabled` | true | output schema 2 |
| `onesta.graph_snapshot`, `graph_wait_seconds` | true, 2.0 | the snapshot of the graph at startup and the wait for DDS discovery |
| `onesta.generation_gap_seconds` | 60 | minimum gap between two increments of `generation` |
| `onesta.osservatore` | absent | the experimental publication observer, off |
| `system_metrics.sample_interval_ms` | 1000 | sampling period of the process and machine counters |
| `system_metrics.per_pid`, `global` | all | which process and machine metrics are sampled; `page_faults` and `cpu_freq_ghz` must be listed, or their columns stay empty |
| `system_metrics.cpu_freq_fonte` | `auto` | source of `cpu_freq_ghz`: `auto` reads sysfs (median of `scaling_cur_freq` over the cores) and, if sysfs has no cpufreq folder, psutil (mean over the cores); `sysfs`, `cpuinfo` and `psutil` force one source |
| `system_metrics.psutil_tutti_i_tracciati` | true | sample also the traced processes that no node name covers (section 9) |
| `system_metrics.psutil_extra_cgroup`, `psutil_extra_cgroup_solo_strumentati` | empty, true | a `cgroup.procs` file as a second source of processes, and whether to keep only those with the tracer mapped |
| `system_metrics.gpu_metrics` | true | read the GPU through pynvml when available |
| `lttng.subbuf_size_bytes`, `num_subbuf` | 4194304, 8 | ring buffer of 32 MB per CPU |
| `lttng.relay_port`, `live_timer_us` | 5344, 100000 | live mode: relay port and flush period |

The source of `cpu_freq_ghz` is declared in `session_info.json` (`cpu_freq_fonte`), with the three readings side by side at startup (`cpu_freq_diagnostica_avvio`). In the dataset it is sysfs on the TIAGo and in simulation; on the TIAGo Pro sysfs offers no cpufreq, the source is psutil, and the column holds a constant of about 1.9 GHz, the base frequency, which is not a measurement.

## 7. Tracepoints and session

`LTTngSession` (in `lttng_session.py`) destroys any session with the same name, creates the session (`--output <session>/ctf` in disk mode, `--live` in live mode), creates the userspace channel `ros2channel` with the configured sub-buffers in `--overwrite` mode, enables the tracepoints, adds the `vpid`, `vtid` and `procname` contexts (without `vpid` every event would have PID 0) and starts it. The channel overwrites its oldest buffer instead of blocking the traced processes, so a row does not say what was lost: the guards of the robot scripts (`analysis/robot/`) compare each per-CPU stream of a run with the median of the streams of that run, and a stream below half of that median fails the check.

The twelve tracepoints of `config.yaml` and what the collector does with them:

| tracepoint | use |
|---|---|
| `ros2:callback_start`, `ros2:callback_end` | duration of a callback, paired by process and callback handle |
| `ros2:rcl_publish` | one publication, attributed through its publisher handle (`ros2:rclcpp_publish` is used only if `rcl_publish` never appears) |
| `ros2:rmw_take` | one take, with the sender's timestamp |
| `ros2:rcl_node_init` | a node and its process, and the node handle |
| `ros2:rcl_subscription_init`, `ros2:rclcpp_subscription_init`, `ros2:rclcpp_subscription_callback_added` | subscription to node and topic, the link between the `rcl` and `rclcpp` handles, the callback handle, and the middleware handle that `rmw_take` carries |
| `ros2:rcl_publisher_init` | publisher to node and topic |
| `ros2:rcl_timer_init`, `ros2:rclcpp_timer_link_node`, `ros2:rclcpp_timer_callback_added` | timer to node and callback handle |

The collector also handles `ros2:rcl_service_init` and `ros2:rclcpp_service_callback_added` (service callbacks to their node) when a session enables them.

## 8. Disk mode and the postprocess

In disk mode the robot runs only `lttng-consumerd`, which writes the trace without interpreting it; the collector samples the counters and writes rows with empty trace columns. Afterwards, on any machine with the trace:

    python3 -m ros2_collector.postprocess <session folder> --jobs N --ponte <creation session folder>

The postprocess reads `session_info.json` (`t0_ns`, the configuration and the nodes discovered during the run), measures the offset between trace and wall clock from the first event, and reads the rows the collector wrote (from `aggregated_*.csv.psutil_only` when it exists).

The creation session. On a robot the nodes are born at boot, before any trace, so the events that bind a node to its process and a callback to its node are not in the trace of a run. The creation session is a tracing session with only those events (`BRIDGE_EVENTS` in `trace_consumer.py`: the eight creation and linking tracepoints of section 7, from `rcl_node_init` to `rclcpp_timer_callback_added`, and the two of the services), opened before the ROS 2 stack is restarted inside it and kept open while the runs of the block are recorded. [`CREATION_SESSION.md`](CREATION_SESSION.md) gives the procedure as commands; the robot scripts (`analysis/robot/run_block.sh`, with `PILA_NELLA_TRACCIA=1`) run it. With `--ponte` the postprocess reads it first, into the attribution maps only (no windows: its events precede `t0_ns`), then the trace of the run. The process identifiers from the tracepoints win over those the discovery matched through `/proc`: a row written during the run with another process identifier is corrected, and its process columns, which measured another process, are copied from the row of the right process in the same window or emptied (suffix `_ponte`). A node reborn during the block keeps, window by window, the process that was valid at that window. One exception, for a process reborn without its own `rcl_node_init` (its registration with the tracer arrived after the event): when, in a window, the process of the last `rcl_node_init` of the node has no sampled row, so it is dead, and the discovery found the process of the row after that init, the row keeps the process of the discovery and its columns, and is counted in `righe_ponte_stantio`. The time the discovery writes in `node_pid_map.json` is the time of the scan, not the birth of the process, so it never decides alone: a process found by a substring of its command line after the init, while the process of the init is alive and sampled, is corrected like any other. The report goes to `ponte.json`: events read and applied, entries loaded, the nodes and their processes, ambiguous processes, handle collisions between processes, rows corrected, copied, emptied, filled and left, and the routes by which callbacks and takes were attributed.

The parallel pass. A short sequential pass over the first `--seed-seconds` (15) of the run builds the maps, then the trace is cut into one slice per worker on window boundaries, and each worker decodes its slice and returns finished rows. A callback whose start and end fall in two slices is lost; the log reports how many (a few per boundary). Since the slices depend on `--jobs`, two decodings with different `--jobs` can differ by those few callbacks; with the same `--jobs` the output is identical.

Around the merge, in schema 2: before it, the `unknown_<pid>` rows of processes that the tracepoints explain pass to the names of those processes, window by window; then a node that emitted events somewhere in the session has its windows without events written as measured zeros; the `unknown_<pid>` rows of traced processes that never have a trace event and that no tracepoint explains (launch processes, for example) leave the aggregate for `processi_senza_nodo.csv`; and rows without machine columns take them from the other rows of their window.

The postprocess rewrites `aggregated_000.csv` (one file, sorted by window and node name), keeps the robot's file as `.psutil_only`, and can be run again on the same session: it always starts from the `.psutil_only` copy.

The experimental parts. The C++ aggregator in `native/` decodes 1,379,720 events per second in live mode against 40,411 for the Python path on the same recorded trace, with the same numbers in output, but it does not handle `ros2:rmw_take`, so with it the take columns stay empty; no session of the dataset used it. The publication observer (`publication_observer.py`, `onesta.osservatore`) counts from the wire the messages of the topics of chosen nodes; it is off by default and no session of the dataset used it.

## 9. Attribution of events and samples to nodes

A process can host many nodes, and every trace event carries only the process identifier and handles. The collector resolves a callback to a node in this order:

1. the callback handle, through the maps built from the creation and linking events (subscriptions, timers, services);
2. the topic, for a topic under `/<name>_controller/` or `/<name>_broadcaster/`, whose node is `/<name>_controller` or `/<name>_broadcaster`;
3. the process, when it hosts a single node name;
4. the node the process registered first, when it hosts several;
5. `unknown_<pid>`.

The route is counted (`attribuzione_via` in `ponte.json` and in `session_info.json`). A take resolves through the middleware handle of its subscription, which only `rcl_subscription_init` links to the node, and otherwise by the same steps. A publication resolves through its publisher handle. A limit to know: the collector applies the creation events in the order they arrive, and `rclcpp` emits `rclcpp_timer_callback_added` before `rclcpp_timer_link_node`, so the timers a C++ node creates do not resolve through their handle and fall back to the process; the timers of Python nodes traced by `tools/rclpy_tracing` resolve, because that module emits the link first.

The process of a node comes from `rcl_node_init` when the trace has it, and otherwise from the discovery: every 20 s the collector runs `ros2 node list` and looks for each name among the command lines of the processes, preferring an executable or process name equal to the node name, then a `__node:=<name>` argument, then (only if nothing better exists) a substring of the command line, declared with `_sottostringa`. With `system_metrics.psutil_tutti_i_tracciati` it also registers every process that `lttng list -u` lists (and, if configured, every process of `psutil_extra_cgroup` with the tracer mapped) that no node name covers, as `unknown_<pid>`: the same name the trace gives to the events of that process, so its counters and its events land in the same row. A node that the tracing never binds to a process and that the discovery cannot match leaves no row.

The `discovery` section of `config.yaml` declares the nodes that live inside another process (`ospiti`: host process to patterns of hosted nodes) and the helpers that cannot be attributed (`ospitati_ignoti`); a hosted node inherits the process of its host, declared as `ospitato:<host>` in `node_pid_map.json`. No session of the dataset declared the section.

`graph.json` is written at startup by a separate process (`python3 -m ros2_collector.graph_snapshot`) that creates an `rclpy` node, waits `graph_wait_seconds` for DDS discovery and saves every topic with its types, publishers and subscribers. It is the only record of the graph, because the creation events of the nodes predate the trace.

## 10. Windows and clocks

`t0_ns` is the wall-clock time at which the collector started, saved in `session_info.json`. Every writer computes the window of a timestamp in the same way, `window_id = floor((timestamp_ns - t0_ns) / (window_seconds * 1e9))`, so rows from the counters, from the live consumer and from a later postprocess align. A window is written once and sealed: an event that arrives for a window already written is dropped and counted (`late_events_after_flush` in `session_info.json`).

In live mode a window is written once the trace watermark (the latest event timestamp) passes its end by `grace_period_seconds`, never by the wall clock, because babeltrace delivers live events minutes behind real time at high rates; if the watermark does not advance for `stream_stall_seconds`, the pending windows are written. In disk mode nothing decodes the trace during the run, and the wall clock closes the windows of the counters.

The first rows of a session can have `window_id` 1, 2 or 3 instead of 0, as on the robots, because the first discovery and the warm-up of the sampler take that long: align rows with timestamps through `window_id`, never through the row position.

The JSON sidecars (`graph.json`, `node_pid_map.json`, `tombstones.json`, `osservatore.jsonl`) declare their clock in `clock_sorgente`: the clock of the machine that runs the collector, which on a robot can differ from that of the analysis machine.

## 11. Names written to disk

Output schema 2 writes some names that are Italian words. They are part of the format: the recorded sessions carry them, the postprocess reads them back, and the robot scripts in `analysis/robot/` use some of them. The data deposit translates them when the data are exported, and its README and `remapping.json` give its names. Their meaning:

| name | where | meaning |
|---|---|---|
| `majflt_al_s`, `minflt_al_s` | columns | major and minor page faults per second |
| `assente`, `psutil_diretto`, `psutil_condiviso`, `_sottostringa`, `_tracciato`, `_ponte`, `osservato` | `attribution_source` | absent, exclusive (the row on which the process was sampled), shared, substring, traced, from the creation session, observed (section 3) |
| `--ponte` | postprocess option | the trace of the creation session |
| `ponte.json` | file | the report of the creation session |
| `processi_senza_nodo.csv` | file | traced processes without a node |
| `osservatore.jsonl` | file | the counts of the publication observer |
| `onesta` | `config.yaml` section | output schema 2 |
| `motivo` | `trace` key | reason for a session without trace |
| `cpu_freq_fonte` | `system_metrics` key, `session_info.json` key | source of `cpu_freq_ghz` |
| `cpu_freq_diagnostica_avvio` | `session_info.json` key | the three frequency readings at startup |
| `psutil_tutti_i_tracciati`, `psutil_extra_cgroup_solo_strumentati` | `system_metrics` keys | sample all traced processes; keep only the instrumented processes of the cgroup |
| `ospiti`, `ospitati_ignoti`, `riepilogo_ogni_cicli` | `discovery` keys | hosts and their hosted nodes, unattributable helpers, cycles between two summaries |
| `osservatore`, `nodi_bersaglio`, `esclusioni`, `attesa_grafo_s` | `onesta` keys | the observer, its target nodes, exclusions, wait for the graph |
| `attribuzione_via`, `attribuzione_pid` | `session_info.json` and `ponte.json` keys | routes of the attribution; summary of the process attribution |
| `nodi`, `da_quando_ns`, `fino_a_quando_ns`, `fonte`, `sostituito_da` | `node_pid_map.json` keys | nodes, valid from, valid until, source, replaced by |
| `tracepoint_init`, `discovery_cli`, `processo_tracciato` | `fonte` values | from `rcl_node_init`, from the discovery, a traced process without a name |
| `tracepoint`, `esatto`, `ros_args`, `sottostringa`, `ospitato:<host>`, `lttng_list`, `cgroup` | `match` values | how the name was bound to the process |
| `pid_ambiguo` | route | the process hosts several names and the first registered one was taken |
| `lapidi`, `nodo`, `ultima_finestra_vista`, `quando_ns` | `tombstones.json` keys | tombstones, node, last window seen, when |
| `clock_sorgente` | JSON sidecars | the clock of the timestamps, a sentence that no reader parses: in the recorded sessions an Italian sentence about the clocks of the robots of the study; from version 2.2.0, `CLOCK_REALTIME of the machine that runs the collector; it can differ from the clock of other machines` |
| `nome`, `tipi`, `nodo`, `tipo`, `attesa_discovery_s` | `graph.json` keys | topic name, types, node, type, wait for DDS discovery |
| `righe_*`, `eventi_letti`, `eventi_applicati`, `voci_caricate`, `nodi_dal_ponte`, `pid_ambigui`, `manici`, `storia_pid`, `nodi_rinati`, `nodi_corretti` and the other keys | `ponte.json` | counts of rows and events, maps loaded, nodes from the creation session, ambiguous processes, handles, process history, reborn and corrected nodes |
| `opzione --no-trace`, `trace.enabled=false nel config` | `trace_disabled_reason` in `session_info.json` | the trace was off by the option, or by the configuration |

## 12. Known limits

- The process columns are per process: nodes composed into one process carry identical values, and no detector that reads them can name an entity smaller than the process.
- A Python node has callback columns only when its interpreter loads `tools/rclpy_tracing`; without it the node reports publications and takes and nothing about its callbacks.
- On a stack already running when tracing starts the creation events are missing: without the creation session, takes are attributed to the process, the nodes of shared processes do not appear by name, and a node that the discovery matched to the wrong process through a substring of a command line keeps the process columns of that process.
- The timers a C++ node creates do not resolve through their handle (section 9).
- The trace channel overwrites its oldest buffer when it cannot keep up, and a row does not say what was lost.
- In live mode the Python consumer decodes about 23,000 events per second: above that it falls behind and, with the overwriting channel, loses events. Use disk mode on robots.
- `rss_mb` includes the tracer's ring buffers mapped into every traced process, a constant offset: compare it only within one machine.
- How much tracing delays the callbacks of the nodes, in callback latency and its jitter, is not measured; the cost that is measured is in the README, under "Cost of the instrument".
- With `lttng-sessiond` limited to 1024 file descriptors, beyond about a hundred processes the applications stop registering without any visible error: raise `ulimit -n` (see `TRACING_SETUP_TIAGO.md`).
