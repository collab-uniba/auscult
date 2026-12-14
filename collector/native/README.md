# ros2_trace_agg: the trace aggregator in C++ (experimental)

It decodes the LTTng live stream and hands the Python collector one row per window and per group, instead of every single event. It is experimental: no session of the dataset used it, and it does not handle `ros2:rmw_take`, so with it the four take columns stay empty. The recordings use `capture_mode: disk`, where nothing decodes during the session and this aggregator plays no part.

## Why it exists

The Python `TraceConsumer` crosses the C-Python boundary once per event: it creates an object for the message, one for the event, reads the fields through the `bt2` bindings, takes a lock and updates some dictionaries. On the same recorded trace:

| | events per second |
|---|---|
| Python path, one core | 40,411 |
| `ros2_trace_agg`, one core | 1,379,720 |

That is 34 times as many. A simulation container emits about 58,000 events per second on the ROS tracepoints alone, so in live mode the Python path cannot keep up, and the lag does not stay lag: the LTTng channel runs in `--overwrite`, so when the ring fills up the oldest events are overwritten and the CSV shows counts lower than the truth without anything signalling it.

## How the work is divided

The C++ does only the hot path:

- pairs `callback_start` with `callback_end` by `(vpid, callback_handle)`;
- measures the duration and puts it in the bucket of the window of the end;
- counts the publications by `(vpid, publisher_handle)`.

It does not resolve the node names. That logic stays in Python, in a single copy: the initialisation events are forwarded as they are and go through the same handlers of `TraceConsumer`, so the maps are built in the same way, and the groups are resolved with the same functions. On a robot trace 215,329 callbacks per window reduce to 265 distinct groups.

## Build

```bash
sudo apt install libbabeltrace2-dev cmake
cmake -S native -B native/build && cmake --build native/build
```

The outputs are `native/build/ros2_trace_agg` and `native/build/test_aggregator`, the test of the aggregation core, which needs no trace.

## Use

From the collector, in live mode, in `config.yaml`:

```yaml
capture_mode: live
trace_backend: native
```

If the binary is missing, the collector falls back on the Python path and says so as an error. By hand, on a recorded trace:

```bash
native/build/ros2_trace_agg --ctf /path/session_<ts>/ctf --t0-ns <t0> --window-ns 10000000000
```

`--t0-ns` and `--window-ns` must be the same as those of the collector (`t0_ns` and `window_seconds` in `session_info.json`): with two different origins the windows of the trace and those of the counters do not overlap.

## Check that the numbers are the same

```bash
python3 native/tools/compare.py /path/session_<ts> --binary native/build/ros2_trace_agg
```

It takes a recorded session for which the Python path wrote its CSV, redoes the work with the aggregator from the same trace bytes and compares column by column. On four recorded sessions, three of a simulation and one of a robot, 7,839 (window, node) pairs over eight columns, the maximum difference is zero, percentiles and standard deviation included. The only keys that appear on one side only are those of the first and the last window, which the live collector had not had time to write.

## What it costs

On a robot trace, 48.7 million events in 38.7 seconds with 159 MB of peak memory: at the event rate of that robot, about 5% of one core.

## What the code guards against

- One stream per CPU: `ctf.fs` creates one port per CPU, and reading only one of them would end without errors with a fraction of the events. The streams go through `flt.utils.muxer`, and the program stops if not all the ports are connected.
- Time going back: without the muxer the start and end of a callback could come from different CPUs and give plausible but meaningless durations. A counter checks that the timestamps never decrease (`out_of_order` in the log).
- Callbacks never closed: a `callback_end` that never arrives would keep its entry alive forever, memory that grows over a long session. A sweeper removes them, and the test checks it.
- The end of the stream: on `SIGTERM` the open windows are delivered before exiting, so the last rows are not left with zero callbacks next to full process columns.
- Initialisation events are not rare on a robot (about 1,500 per second): `rcl_timer_init`, whose Python handler does nothing, is not forwarded, and identical records are deduplicated (on a robot trace, 904,003 records out of 1,258,156 do not cross the pipe).

Before using it for a recording: run a simulation session with `trace_backend: native` next to a Python twin and compare them, check `out_of_order=0` and a low `blocked_ms` in the log, and check that the open windows do not grow.
