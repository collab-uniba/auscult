# Details of the collector

This page gathers the properties of the collector that matter when the rows of the deposit are read: what an empty cell means, how rows from different sources line up, what the trace can lose, why resident memory carries an offset, which Python callbacks are covered and what the take delay measures. The reference for each of them is the documentation of the collector, mainly [its README](https://github.com/collab-uniba/auscult/blob/v1.0.4/collector/README.md) and [its documentation](../collector/DOCUMENTATION.md); the sections below say where. The cost of the collector is on its own page, [Cost of the instrument and length of a session](instrument.md).

## Empty cell and zero

An empty cell means that a column could not be measured for a node in that window, and a zero that it was measured and found zero. Every session of the deposit is in output schema 2, which keeps the two apart. The distinction matters for Python nodes in particular: a Python node whose callbacks are not traced has empty callback columns, and storing them as zeros would teach a detector that the node runs no callbacks, so that any callback it later ran would look like a degradation. Inside one node the two levels differ too: a node that emitted callback events somewhere in the session has a callback count of 0 in a silent window and empty duration statistics there, while a node that never emitted one has every callback column empty. The rules for every column are in section 4 of the documentation of the collector.

## Windows and the alignment of rows

A row holds columns from two sources, the trace and the counters of the operating system, written at different moments. They align because every writer computes the window of a timestamp in the same way, as the number of whole intervals elapsed since the collector started:

    window_id = floor((timestamp_ns - t0_ns) / (window_seconds * 1e9))

with `t0_ns` and `window_seconds` (10) in `session_info.json` of each session. Every session of the deposit was recorded in disk mode: while the session runs, the collector writes the process and machine columns and stores the raw trace, and the trace columns are filled in a later pass, on another machine, so that decoding does not compete for processor time with the ROS 2 stack it measures. Decoding live would also fall behind: the Python consumer of the collector keeps up with about 23,000 events per second, fewer than the 38,000 a TIAGo Pro emits, and with the overwriting channel described below a consumer that falls behind loses events. Rows are aligned with timestamps through `window_id`, never through their position, because the first rows of a robot session can start at window 1, 2 or 3. Section 10 of the documentation of the collector gives the clocks, and section 8 the later pass.

## Trace events that can be lost, and the stream check

The trace channel runs in overwrite mode: when it cannot keep up, it overwrites its oldest buffer instead of blocking the traced processes, so tracing never stalls the stack, and a row does not say what was lost. Lost events would lower every count of the windows they belong to. A validity check therefore compares the streams of each recording with one another: at the end of every run each per-CPU stream of the trace is compared with the median of the streams of that run, and a stream below half of that median fails the check, which marks the run and fails the admission of its block. The reading of every run is in `ctf_streams.json` of its folder in the deposit (number of streams, median, smallest stream, threshold 0.5, verdict), and the comment line `streams:` of each block `index.tsv` summarizes it for the block. The check is criterion 9 of the admission of a block and a guard of every recording ([Admission criteria and guards](admission_and_guards.md)). The channel is described in section 7 of the documentation of the collector.

## Resident memory carries a constant offset

The tracer maps its ring buffers into every traced process, so the resident memory of a process (`rss_mb_mean`, `rss_mb_max`) includes a constant offset that does not belong to the process. Resident memory therefore compares only within one machine, where the offset is the same; across machines, or between a traced and an untraced recording, it does not. The same mapping is why the cost of the instrument is read on the memory of the system and not on a sum of resident memory ([Cost of the instrument](instrument.md)).

## Python nodes

In ROS 2 Humble, the release of every recording of the deposit, the Python client library `rclpy` has no callback tracepoints. The tracepoints sit in different layers of the ROS 2 stack. Publication and take are traced in the C layers, `rcl` and `rmw`, which `rclpy` calls; callback start and end are traced in the C++ client library `rclcpp`, which `rclpy` never enters. On its own, a Python node therefore reports what it published and took, but not how long its callbacks ran. The tracepoints live in a C library that every ROS 2 process loads, Python processes included, so the module `rclpy_tracing` of the collector closes the gap from outside: it wraps the executor of `rclpy` and emits around each callback the same events that `rclcpp` emits around its own, and the collector reads them unchanged. The data were recorded with version 1.0.0 of the module.

What the module does not cover:

- a node whose interpreter does not load the module, because it runs with `-s`, `-I` or `PYTHONNOUSERSITE`, as another user or with another `HOME`, or started before the module and its flag file were in place: its callback columns are empty, and it still reports publications and takes;
- a callback that runs outside the executor, or under an executor that redefines the methods the module wraps: it is missing from the callback columns of its node;
- a node started before the trace session: its creation events are not in the trace, so its callbacks are given to its process, as for a C++ node in the same case; in the recordings the stack restarts inside the creation session, so its nodes start while the trace runs;
- as in `rclcpp`, actions and service clients, and also guard conditions, the other waitables and timers without a callback, such as the one behind a `Rate`;
- the node of a service callback: the callback is traced, but, as for `rclcpp`, the collector gives it to the process rather than to the node.

Callback durations are wall-clock time, so a coroutine callback includes the time it spends suspended. The details are in [the README of the module](https://github.com/collab-uniba/auscult/blob/v1.0.4/collector/tools/rclpy_tracing/README.md), under Limits.

## The take delay

Callback duration measures the work that a node does after it receives a message, not how long the message waited before. The tracepoint `ros2:rmw_take` fires when a process takes a message from the middleware and carries the timestamp that the sender wrote into it. The moment of the take minus that timestamp is the take delay, the message age of ROS 2 topic statistics measured at the take: transport plus the wait in the queue of the reader. The collector records it per node and window as `take_lat_mean_us`, `take_lat_p95_us` and `take_lat_max_us`. `take_count` counts the takes that returned a message; a take without a sender timestamp is counted and has no delay. Section 2 of the documentation of the collector defines the four take columns.
