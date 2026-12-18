# Auscult collector

The observer of Auscult. It records what every node of a running ROS 2 stack does, and writes one CSV row per node per ten-second window with 43 columns. It needs no change to the code of the nodes: C++ nodes are observed through the tracepoints that ROS 2 already carries, and Python nodes get their callback events from a module of ours loaded into their interpreter (`tools/rclpy_tracing`).

Two sources are fused into each row: the LTTng tracepoints of ROS 2, which say what the executor ran and what crossed the middleware, and `/proc`, which says what the operating system charged to the process.

The data recorded with this collector for the paper "Runtime Monitoring of Gray Failures in ROS 2-Based Robotic Systems" are deposited on Zenodo, version 2.0.0 at [10.5281/zenodo.25203650](https://doi.org/10.5281/zenodo.25203650), under CC BY 4.0. The files of the deposit are restricted until the paper is accepted, while the record and its metadata are public: reviewers obtain access through the access link provided with the submission, or on request to the corresponding author. The analysis code is in [`../analysis/`](../analysis/README.md) of this repository, which also holds the robot scripts that run this collector (`analysis/robot/`). The documentation of the collector is in [`../docs/collector/`](../docs/collector/DOCUMENTATION.md), part of the documentation site of the repository. Version 2.1.0 of the collector is the code that decoded the deposit, translated into English ("Which code recorded the data", below); version 2.1.1 corrects one of its rules, which on the TIAGo left two nodes with the process columns of another process ("Known issues"); 2.1.2 is the code of 2.1.1 with its documentation moved into the site of the repository; this version, 2.2.0, makes the packaged defaults the configuration of the recorded sessions and writes a generic, English statement of the clock into the JSON files of new sessions. Neither change touches how a recorded session is read or decoded.

## What a row holds

| group | columns |
|---|---|
| row | `window_start` `window_end` `window_id` `node_name` `pid` |
| node, `rclcpp` | `cb_count` `cb_mean_us` `cb_std_us` `cb_min_us` `cb_max_us` `cb_p95_us` `cb_p99_us` `cb_cpu_time_us` `cb_cpu_share` |
| node, `rcl` | `pub_count` |
| node, `rmw` | `take_count` `take_lat_mean_us` `take_lat_p95_us` `take_lat_max_us` |
| process, operating system | `cpu_pct_mean` `cpu_pct_max` `rss_mb_mean` `rss_mb_max` `vms_mb_mean` `num_threads_mean` `io_read_kbs` `io_write_kbs` `vol_ctx_per_s` `invol_ctx_per_s` `majflt_al_s` `minflt_al_s` |
| machine, operating system | `global_cpu_pct` `global_ram_pct` `global_ram_avail_mb` `load_avg_1m` `load_avg_5m` `cpu_freq_ghz` `gpu_util_pct` `gpu_mem_used_mb` `gpu_mem_total_mb` `gpu_temp_c` |
| declared | `attribution_source` `generation` |

[`docs/collector/DOCUMENTATION.md`](../docs/collector/DOCUMENTATION.md) gives the unit and the meaning of each column. Five things to read before using them:

- An empty cell means that the channel was not observable for that node in that window, a zero that the measurement was taken and returned zero (output schema 2, the format of every recorded session).
- `take_count` counts the messages taken from the middleware, the takes that returned a message (`ros2:rmw_take` with `taken=1`); calls that found the queue empty are not counted, and a take without a sender timestamp is counted and has no delay. The take delay is the moment of the take minus the timestamp the sender wrote into the message.
- `cb_cpu_time_us` is wall-clock time inside the callbacks, not processor time, and `cb_cpu_share` is the share of that time among the nodes of one process.
- The process columns are per process, copied identical onto every node the process hosts; the machine columns are identical on every row of a window. The four GPU columns are empty when no NVIDIA GPU is read, as on every machine of the dataset.
- `sys=psutil_diretto` in `attribution_source` (`sys=psutil_exclusive` in the deposit) marks the row on which the process was sampled during the run, not a process that hosts one node: the creation session can put other names on the same process, and their rows carry copies of its values. To know whether a node shares its process, count the names per window and `pid`.

`attribution_source` declares how each half of the row was obtained, and `generation` counts the restarts of the stack inside a session. The columns `majflt_al_s` and `minflt_al_s` are the major and minor page faults per second, which the paper and the deposit call `majflt_per_s` and `minflt_per_s`.

## Requirements

Ubuntu 22.04 with ROS 2 Humble, `tracetools` built with tracing enabled (on PAL robots it is not: see [`docs/collector/TRACING_SETUP_TIAGO.md`](../docs/collector/TRACING_SETUP_TIAGO.md)), LTTng and babeltrace2:

    sudo apt install lttng-tools liblttng-ust-dev babeltrace2 python3-bt2

Check that `tracetools` emits events: with ROS 2 sourced, `ros2 run tracetools status` must print `Tracing enabled`, and, while a ROS 2 application runs and `lttng-sessiond` is up, `python3 -m ros2_collector --list-tracepoints` (from `src/`, or from the environment below) lists the `ros2:*` tracepoints. `ros2 run tracetools status` looks at the library only: a session daemon that cannot register the applications still gives `Tracing enabled` and then records no event ([`TRACING_SETUP_TIAGO.md`](../docs/collector/TRACING_SETUP_TIAGO.md) shows the symptom), which is why the second check is needed too.

### Install: two ways, and which one fits where

- **On a machine of yours, as a tool.** A virtual environment that sees the system packages, because the `bt2` bindings come from `python3-bt2` and are not on PyPI:

      cd collector
      python3 -m venv --system-site-packages .venv
      .venv/bin/pip install -e .

  `psutil` and `pyyaml` come with the package. Optional: `.venv/bin/pip install -e ".[gpu]"` for the GPU columns, `".[native]"` for the experimental C++ aggregator. If `pip` stops while building the package on a conflict over `typing-extensions` with the system packages (it happened in the robot image of the study), skip the install and run the collector from the source folder: `PYTHONPATH=src python3 -m ros2_collector ...`.
- **On a robot, with the scripts of the study** (`analysis/robot/`). Nothing is installed: the scripts put `collector/src` on `PYTHONPATH` themselves, and run `python3 -m ros2_collector` with the system interpreter ([the robot procedure](../docs/analysis/robot_procedure.md)).

The commands below use `.venv/bin/python`, the first way; with the second, write `PYTHONPATH=src python3` instead.

`lttng-sessiond` must run as the user of the nodes, with a high file-descriptor limit (`ulimit -n 65536`): with the default limit, beyond about a hundred processes the applications stop registering and nothing says so.

## Tests

The unit tests need no ROS 2, no LTTng and no `bt2`, only Python 3.10 or later. From this folder:

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest
```

The 195 tests pass in under a second, on Python 3.10 and 3.12. `make lint` runs ruff with the rules of `pyproject.toml`.

## Record

Run from this folder, `collector/`, with the shipped `config.yaml`, the configuration of every recorded session. Since version 2.2.0 the packaged defaults hold the same values, so a start without the file records in the same format; the file is the place to change them ([`docs/collector/DOCUMENTATION.md`](../docs/collector/DOCUMENTATION.md), section 6).

    ulimit -n 65536
    lttng-sessiond --daemonize
    # on a robot: open the creation session and restart the stack inside it (docs/collector/CREATION_SESSION.md, steps 1 and 2)
    .venv/bin/python -m ros2_collector --config config.yaml --description "idle baseline"

On a robot the runs of a session are recorded after the stack has been restarted inside a creation session, and each run is decoded with it (next section): without it the rows come out in another form than those of the deposit. Stop with Ctrl+C. The session lands in `traces/session_<YYYYMMDD>_<HHMMSS>/`, named after the start in UTC. `--dry-run` prints the resolved configuration, `--list-tracepoints` the ROS 2 tracepoints that LTTng sees, and `--no-trace` records the system columns only, with no LTTng session (the off arm of a cost measurement).

With `capture_mode: disk`, the mode of the robots, nothing decodes the trace during the session: the collector writes the process and machine columns and the raw trace in `ctf/`, and the trace columns are filled afterwards, on another machine:

    .venv/bin/python -m ros2_collector.postprocess traces/session_<...> --jobs 24 --ponte <creation session folder>

The postprocess rewrites `aggregated_000.csv` and keeps the file written during the session as `aggregated_000.csv.psutil_only`, which every later run reads, so it can be repeated. It decodes in parallel: 296 million events in about 10 minutes on 24 cores. In `live` mode babeltrace2 decodes during the session: the Python consumer keeps up with about 23,000 events per second, fewer than the 38,000 a TIAGo Pro emits; the experimental C++ aggregator in `native/` decodes 1,379,720 events per second where the Python path decodes 40,411 on the same recorded trace, but it does not fill the take columns.

## The creation session

On a robot the nodes are born when the operating system starts, before any tracing, so the events that bind a node to its process and a callback to its node are not in the trace of a run: callbacks of nodes that share a process cannot be told apart, and takes can only be attributed to the process. The creation session recovers them. Before the runs of a block, open an LTTng session that enables only the creation and linking events (`BRIDGE_EVENTS` in `src/ros2_collector/trace_consumer.py`), restart the ROS 2 stack inside it, and keep it open while the runs are recorded; then give its trace to the postprocess with `--ponte`. The postprocess reads it first, and the process identifiers from the tracepoints correct those the discovery matched through `/proc`; what it resolved and what it could not goes to `ponte.json`. [`docs/collector/CREATION_SESSION.md`](../docs/collector/CREATION_SESSION.md) gives the procedure as commands, step by step; the robot scripts in `analysis/robot/` (`run_block.sh`, with `PILA_NELLA_TRACCIA=1`) run it.

## Rebuilding rows from a trace

The repository holds no recorded trace. The data deposit holds the traces of the creation sessions, one per block, but not those of the runs, which take 4.5 to 26 GB per block and are available from the corresponding author. To rebuild the rows of a session you need its folder as the collector wrote it, with `ctf/` (the raw trace of the run), `aggregated_000.csv` as written during the session or its `.psutil_only` copy, `session_info.json` and `node_pid_map.json`, and the trace of the creation session of its session; then run the postprocess as in "Record". The deposit gives English names to the keys of the JSON files, to two columns and to the tokens of `attribution_source`: a session in that form must get back the names of the collector first ([`docs/collector/DOCUMENTATION.md`](../docs/collector/DOCUMENTATION.md), section 11), and the postprocess warns when it finds them.

Only a whole session decoded with its creation session gives the rows of the deposit. The postprocess works on the session as a whole: the first seconds of the run build the maps of the nodes, a node that emitted events anywhere in the session has measured zeros in its silent windows, and the traced processes that never emit an event leave the aggregate. A piece cut from a trace therefore gives other rows than the same windows of the whole session. Two decodings with a different `--jobs` can differ by the few callbacks that straddle the boundary of two slices (section 8 of the documentation), and the number of slices used for the deposit is not recorded, so a decoding can differ from the deposit by those callbacks; with version 2.1.1 the rows of the two nodes of "Known issues" differ as well.

## What a session writes

    aggregated_000.csv              one row per (window, node), 43 columns
    aggregated_000.csv.psutil_only  the file as written during the session, kept by the postprocess
    session_info.json               the configuration as it really was, t0_ns, the nodes discovered, warnings
    graph.json                      who publishes and subscribes what, from DDS discovery at startup
    node_pid_map.json               the node name to PID map, with validity times
    tombstones.json                 the nodes that died during the session
    ponte.json                      the report of the creation session (postprocess with --ponte)
    processi_senza_nodo.csv         traced processes that belong to no node, moved out of the aggregate
    ctf/                            the raw LTTng trace, in disk mode

Some names written by the collector are Italian words: `ponte.json`, `processi_senza_nodo.csv`, the `--ponte` option, the `onesta` section and other keys of `config.yaml`, keys of the JSON files, the two page-fault columns and the tokens of `attribution_source`. They are part of output schema 2, which the recorded sessions and the robot scripts use, and the data deposit translates them at export. [`docs/collector/DOCUMENTATION.md`](../docs/collector/DOCUMENTATION.md), section 11, gives the meaning of each one.

## Cost of the instrument

Observing costs 6.4% of the processor time of the TIAGo, about one of the sixteen logical CPUs of its eight cores, in disk mode with `config.yaml`. The figure is a contrast on three sessions of that machine, each with four twelve-minute cells, off, on, on and off, under the same background load (in the off cells the collector does not run, and an external sampler measures the machine in all four), so that a drift along the session cancels; it moves by 0.43 percentage points between the three sessions. Nearly half of it falls in the processes of the instrument and nearly half inside the processes of the ROS stack, where the tracepoints run. On the two sessions whose sampler recorded system memory, observing costs about 760 MiB, 5% of the machine's memory, three quarters of it the tracer's ring buffers, which the sampler reads on the shared memory of the system. How much tracing delays the callbacks of the nodes, in callback latency and its jitter, is not measured. On the TIAGo Pro the contrast was taken with the vendor's metrics daemon running, whose own memory growth would be charged to the instrument, so no figure is given for it. The samples are in the data deposit, and the design, the command and the expected values are in [the cost of the instrument](../docs/analysis/instrument.md), in the documentation of the analysis.

## What this instrument cannot see

| limit | consequence |
|---|---|
| a process can host many nodes | the process columns are identical on its nodes; only the trace columns tell them apart |
| `rclpy` emits no callback events | a Python node has callback columns only when its interpreter loads `tools/rclpy_tracing`; otherwise it reports publications and takes only |
| the creation events fire at startup | on a stack already running when tracing starts they are missing; the creation session recovers them |
| `rclcpp` links a timer to its node after attaching its callback | the timers a C++ node creates are attributed to its process, not to the node |
| the trace channel overwrites its oldest buffer | a decoder that falls behind loses events without a mark in the row; the robot scripts in `analysis/robot/` compare each per-CPU stream of a run with the median of the streams of that run, and a stream below half of it fails the check |
| the tracer maps its ring buffers into every traced process | `rss_mb` carries a constant offset and compares only within one machine |
| psutil reads the context switches of a process from `/proc/<pid>/status`, which counts those of its main thread only | `vol_ctx_per_s` and `invol_ctx_per_s` miss the switches of every other thread, such as the threads of a multithreaded executor, and can stay at zero while the node is busy; the data deposit holds the values as recorded |

A node that the tracing never binds to a process and that the discovery cannot match leaves no row at all.

## Known issues

**Two nodes of the TIAGo in the data deposit.** In the TIAGo recordings of the data deposit ([10.5281/zenodo.25203650](https://doi.org/10.5281/zenodo.25203650), version 2.0.0), every row of `/controller_manager` and `/laser` that has process columns carries those of an idle launcher process, not of the process that runs the node: about 3 and 5 MiB resident, one and two threads, no processor time in any window. The discovery matched each name to that launcher through a substring of its command line, and the postprocess kept the match against the creation session, because it took the time at which the discovery found the launcher for the birth of the process. Version 2.1.1 corrects that rule. The rows are marked `sys=psutil_exclusive_substring` (`psutil_diretto_sottostringa` in the names of the collector) and carry the `pid` of the launcher; their trace columns (callbacks, publications, takes) are right, because the trace binds them. The TIAGo Pro and the simulation are not affected. The files of the deposit are unchanged.

To use the process columns of these two nodes, take them from their true processes, which the creation session of each block names. The `rcl_node_init` of each node gives its process in `vpid`:

    babeltrace2 <block>/creation_session/ctf | grep 'ros2:rcl_node_init' | grep -E 'node_name = "(controller_manager|laser)"'

In the same window, the row with that `pid` carries the columns of the process: in the deposit it is the row of `/rt_device_manager` for `/controller_manager`, both in the `ros2_control_node` process, and that of `/laser_container` for `/laser`, both in the container of the laser. In the windows of those two processes `cb_cpu_share` does not sum to 1 over the rows with their `pid`, because the rows of the two nodes carry another one. Decoding a TIAGo session again with version 2.1.1 and its creation session moves the two nodes to their processes, with `sys=psutil_condiviso_ponte` (`psutil_shared_creation_session` in the deposit): on a 15-minute baseline of the TIAGo the 182 rows of the two nodes take the `pid` and the process columns of their processes, the sums of `cb_cpu_share` come back to 1, and nothing else in the output changes.

**Two descriptions in the data deposit.** The README of the deposit and its `attribution_source_map.json` describe `sys=psutil_exclusive` as "the process hosts this node name alone" and `cb=absent` as "no trace event was ever seen from this node". The first token marks the row on which the process was sampled during the run, and other names can share that process (section 3 of the documentation): count the names per window and `pid`. The second means that no callback or publication event was seen from the node; its take columns are governed separately and can be filled.

## Which code recorded the data

The recordings of the dataset ran version 2.0.0 of this collector, in disk mode with the shipped `config.yaml`, and version 1.0.0 of `tools/rclpy_tracing` (md5 `8e2e87fb48f123dcf517a849a1c2c8be`). The version string stayed 2.0.0 while the code changed, so it does not identify the code. `session_info.json` records in `git_commit` the commit of the folder the collector was started from: 290e98b on the TIAGo Pro, 453b914 in simulation, and `not_a_git_repo` on the TIAGo, whose copy was not a git checkout. On every machine the copy carried changes that are not in that commit (`git_dirty` in the provenance files), so the field names an ancestor of the code that ran, not the code itself. The code as distributed to the machines at the end of the recordings, of which the copy sent to the TIAGo for its last blocks is a copy file for file, is not part of this repository; the authors keep it and make it available on request.

Version 2.1.0 is the same code translated into English: identifiers, comments and messages are in English, the module of the publication observer is renamed `publication_observer.py`, and an unused `--output-format` option is removed, while the names written to disk stay those of schema 2. The behaviour is the same: on a reference session of the TIAGo, with its creation session, the postprocess of 2.1.0 gives byte for byte the same output as the code distributed to the machines at the end of the recordings. `tools/rclpy_tracing` is version 2.0.0, the same module in English: it emits the same events with the same fields and reads the same flag file, but its file is not the one that recorded the data, its `--check` keys changed, and its two scripts are `install_in_home.sh` and `verify_robot.sh` (see its README).

Version 2.1.1 corrects the rule of the postprocess described in "Known issues", warns when a session would be read in another format or the collector would start without its configuration file, and completes the documentation. Version 2.1.2 is the code of 2.1.1: its documentation moved into the site of the repository, and the two messages that name it follow it. This version, 2.2.0, makes the packaged defaults the configuration of the recorded sessions, writes a generic English statement of the clock into the JSON files of new sessions, shows the reasons of a session without trace in English on the screen and in the log, names itself `ros2-collector` in `--version`, and exports `AGG_COLUMNS_V2`; the postprocess decodes a recorded session as 2.1.2 does. The [changelog of the repository](../CHANGELOG.md) lists the changes of every version. Versions 2.1.0 and 2.1.1 were released in an earlier repository of the collector, now kept by the authors; this repository starts from 2.1.2. On the reference session of the TIAGo, with its creation session and the same `--jobs`, the output of 2.1.1 differs from that of 2.1.0 only in the 182 rows of `/controller_manager` and `/laser`, which move to their processes, and in the counters of `ponte.json` that count them.

## Project organisation

```
collector/
├── config.yaml                    the configuration of the recorded sessions
├── pyproject.toml                 package metadata, the ros2-collector entry point
├── Makefile                       environment, lint and test targets
├── src/ros2_collector/
│   ├── __main__.py                python -m ros2_collector
│   ├── cli.py                     entry point, argument parsing, main loop
│   ├── config.py                  defaults, column list, YAML loading and validation
│   ├── state.py                   shared state, window arithmetic, name resolution, generation counter, placeholders
│   ├── trace_consumer.py          LTTng consumption through babeltrace2, events of the creation session
│   ├── system_metrics.py          psutil sampling, machine metrics, CPU frequency sources, GPU through pynvml
│   ├── window_flusher.py          aggregation, cb_cpu_share, schema 2 (empty versus zero, attribution_source), CSV rows
│   ├── postprocess.py             offline decoding of a disk session, parallel, with the creation session (--ponte)
│   ├── graph_snapshot.py          the ROS graph from DDS discovery at startup (graph.json)
│   ├── discovery.py               node discovery through the ros2 CLI and /proc, traced processes without a name
│   ├── lttng_session.py           LTTng session lifecycle
│   ├── session_info.py            session metadata, dependency checks
│   ├── writers.py                 CSV writer with rotation
│   ├── models.py                  per-window accumulators and samples
│   ├── stats.py                   mean, standard deviation, percentiles, timestamps
│   ├── native_consumer.py         live consumer reading the C++ aggregator, experimental
│   └── publication_observer.py    publication counts read off the wire, experimental, off
├── native/                        ros2_trace_agg, the C++ aggregator for live mode, experimental, with its own README
├── tools/rclpy_tracing/           callback tracepoints for Python nodes, with its own README
└── tests/                         unit tests, no ROS 2 needed (make test)
```

The documentation is in `docs/collector/` at the root of the repository, part of its documentation site:

- [`DOCUMENTATION.md`](../docs/collector/DOCUMENTATION.md): the 43 columns, the formats and how they are computed;
- [`CREATION_SESSION.md`](../docs/collector/CREATION_SESSION.md): the creation session, step by step;
- [`TRACING_SETUP_TIAGO.md`](../docs/collector/TRACING_SETUP_TIAGO.md): enabling tracing on a TIAGo Pro, step by step, and how to undo it;
- [`SIM_VS_REAL.md`](../docs/collector/SIM_VS_REAL.md): what differs between the simulation and the robot.

The changelog, the citation, the contribution rules and the license are those of the repository, at its root.

## Citation and license

Cite the paper and the repository at the tag of the version you used, `v1.0.4` for this one ([`CITATION.cff`](../CITATION.cff)); the data deposit has its own DOI, above. The code is released under the MIT license ([`LICENSE`](../LICENSE)).
