# rclpy_tracing

On ROS 2 Humble a Python node reports what it published and took, and nothing about how long its callbacks ran. Publication and take are traced in the C layers (`rcl` and `rmw`), which `rclpy` calls; callback start and end are traced in the C++ client library `rclcpp`, which `rclpy` never enters. This module closes the gap from outside `rclpy`. It wraps the `rclpy` executor and calls, around each callback, the same two C functions that `rclcpp` calls around its own (`ros_trace_callback_start` and `ros_trace_callback_end` in `libtracetools`), so the events have the same names and the same fields. When a subscription, a timer or a service is created it also emits the `rclcpp` events that bind the callback to its node. The collector reads these events exactly as it reads those of `rclcpp` and fills the `cb_*` columns of Python nodes with no change of its own.

The module is a single file that uses only the standard library. It changes nothing in `/opt/ros`, in launch files or in the code of the nodes, and it needs no root: it sits in the user site of the user that runs the nodes, and a `.pth` file loads it when each interpreter starts.

## Files

| file | what it is |
|---|---|
| `rclpy_tracing.py` | the module |
| `rclpy_tracing.pth` | one line that imports the module and calls `install()` when the gate is open |
| `install_in_home.sh` | installs, switches on, switches off, removes and checks the module in the user site of whoever runs it |
| `verify_robot.sh` | read-only checks to run as the robot user before installing anything |

## How it works

The `.pth` line runs when the interpreter starts, because `site.py` executes the lines of a `.pth` that begin with `import`; if the line fails, Python prints the error and goes on. The line calls `install()` only when the gate is open: the flag file `~/.rclpy_tracing_on` exists or `RCLPY_TRACING=1`, and `RCLPY_TRACING=0` always closes it. `install()` reads the switches and puts a finder on `sys.meta_path` that waits for `rclpy.node` and `rclpy.executors`, and does nothing else: a Python process that never imports `rclpy` loads no `ctypes`, starts no thread and, with `log=0`, writes nothing.

When `rclpy.node` is imported, the module wraps `Node.create_subscription`, `create_timer` and `create_service`, and also `create_publisher` when `reemit` is on. On return each wrapper reads the handle of the new entity (`entity.handle.pointer`, the same handle that `rcl` has just written in its `rcl_*_init` event), creates one token for the entity and emits the `rclcpp` link events with the token as the `callback` field. The token is a `ctypes.c_void_p` whose value is its own address: unique among live objects, stable, never null, and kept alive by the entity.

When `rclpy.executors` is imported, the module wraps two levels. `Executor._execute_subscription`, `_execute_timer` and `_execute_service` know the entity and leave its token in a thread-local; `rclpy.executors.await_or_execute` wraps exactly the user call, with `callback_start` before it and `callback_end` in a `finally` after it (for a service, before the response is sent). There is no suspension point between the two levels, so the thread-local is safe. Whatever carries no token (a `Rate`, a guard condition, a waitable, an action, a skipped node, an entity created before the module was loaded) goes straight to the original code and emits nothing.

The events come from `ctypes.PyDLL("libtracetools.so", RTLD_NOW | RTLD_NOLOAD)`, which opens the copy of `libtracetools` that `librcl` has already mapped into the process: the same `ros2` provider and the same `ros_trace_*` functions that the `TRACEPOINT` macro of `rclcpp` calls. If that library is not mapped, or was built without tracing (`ros_trace_compile_status()` returns false), nothing is wrapped.

At its first error the module disarms itself: it puts back every original it replaced and writes one line to stderr, once per process. A child created by `fork` without `exec` after the patch disarms itself silently; a child forked before any import of `rclpy` has its own process identifier and traces on its own.

## Events emitted

The trace session adds the `vpid`, `vtid` and `procname` contexts, as for every other event.

| when | events, in order, with their fields |
|---|---|
| a subscription is created | `rclcpp_subscription_init {subscription_handle, subscription}`, `rclcpp_subscription_callback_added {subscription, callback}`, `rclcpp_callback_register {callback, symbol}` |
| a timer with a callback is created | `rclcpp_timer_link_node {timer_handle, node_handle}`, `rclcpp_timer_callback_added {timer_handle, callback}`, `rclcpp_callback_register {callback, symbol}` |
| a service is created, including the parameter services of every node | `rclcpp_service_callback_added {service_handle, callback}`, `rclcpp_callback_register {callback, symbol}` |
| a callback runs | `callback_start {callback, is_intra_process}` right before the user call, `callback_end {callback}` right after it |
| at most once every `reemit` seconds, before a callback starts, when on | `rcl_node_init` for every node, then `rcl_publisher_init` for every publisher, `rcl_subscription_init` and the subscription events above for every subscription, and the timer and service events above |

`subscription_handle`, `timer_handle`, `service_handle` and `node_handle` are the real `rcl` handles, `subscription` is the `id()` of the Python subscription object, `callback` is the token and `symbol` is the `module.qualname` of the callback (only with `symbol=1`). The `rcl` and `rmw` events of Python nodes (`rcl_subscription_init`, `rcl_timer_init`, `rcl_publish`, `rmw_take` and the others) keep coming from those libraries as before. The module emits nothing for clients, guard conditions and waitables, and never emits `rclcpp_publish`, `rclcpp_take` or `rclcpp_executor_*`.

## Installing and switching on

As the user that runs the nodes, without root:

```bash
bash tools/rclpy_tracing/install_in_home.sh --install   # copies rclpy_tracing.py and rclpy_tracing.pth into the user site
bash tools/rclpy_tracing/install_in_home.sh --on        # writes the flag file with the default switches
# restart the Python nodes: a running interpreter does not read the site again
bash tools/rclpy_tracing/install_in_home.sh --check     # runs python3 -m rclpy_tracing --check
```

`--install` finds the user site with `site.getusersitepackages()` and creates it if it is missing; it refuses, with exit code 2, if the site holds a `usercustomize.py` or a `.pth` that imports another tracing hook (`rclpy_tracing_hook` or `auscult_rclpy_trace`), which would trace the same callbacks twice. `--on k=v ...` writes the given lines instead of the default ones. `--off` removes the flag file, so the next start of each interpreter is inert, and `--uninstall` removes the two files from the site. `RCLPY_TRACING=0` switches off a single process even when the flag file is there. The patches live only in the memory of each process, so switching on or off takes effect when the nodes restart.

On a robot, run `verify_robot.sh` as the robot user before installing. It writes nothing and checks that (a) the user site is enabled and in `sys.path`; (b) every Python process with `librcl` mapped runs as the expected user (`EXPECTED_USER`, by default the one running the script), without `-s` or `-I`, with the same `HOME` and without `PYTHONNOUSERSITE`; (c) each of those processes maps `libtracetools` once, built with tracing; (d) the site has no `usercustomize.py` and no `.pth` of another tracing hook; (e) `HOME` is writable; (f) `rclpy` is 3.3.16 and Python is 3.10. It also lists (g) the live `python3` processes. Its exit code is the number of failures among (a) and (b), the two checks without which the `.pth` cannot reach the nodes.

The collector starts `rclpy` nodes of its own (the graph snapshot and the publication observer), which must not be traced: export `RCLPY_TRACING=0` in its environment. The default `skip_node_prefix` (`collector_,_ros2cli`) is a second defence, and it also skips the nodes that the `ros2` command line creates.

## Switches

The flag file holds `key=value` lines, with `#` for comments; invalid values are ignored.

| key | values | default | effect |
|---|---|---|---|
| `slots` | `1`, `lazy` | `1` | `1` gives one token per entity, as `rclcpp` does; `lazy` gives one token per run in flight, so concurrent runs of the same callback do not overwrite each other in the collector |
| `reemit` | seconds, `0` for off | `0` | emits the creation and link events again every so many seconds, for nodes created before the trace session (see Limits) |
| `log` | `0`, `1` | `0` | `1` writes one log per process in `~/.rclpy_tracing/log/<pid>.txt`; keep it off outside short checks, because every `python3` of the user writes a file |
| `symbol` | `0`, `1` | `1` | emits `rclcpp_callback_register` with the name of the callback |
| `skip_node_prefix` | prefixes separated by commas | `collector_,_ros2cli` | nodes whose name starts with one of them are not traced |

`RCLPY_TRACING_<KEY>` (for example `RCLPY_TRACING_SLOTS=lazy`) overrides the file for one process. `RCLPY_TRACING=1` opens the gate without the flag file, `RCLPY_TRACING=0` closes it, and `RCLPY_TRACING_DEBUG=1` copies the log to stderr.

## Checking

`python3 -m rclpy_tracing --check` prints a JSON object with these keys.

| key | meaning |
|---|---|
| `ENABLE_USER_SITE`, `user_site`, `user_site_in_sys_path` | whether the interpreter reads the user site, and where the site is |
| `config` | the switches read from the flag file and the environment, `null` when the gate is closed |
| `imported_by_pth` | whether the `.pth` imported the module in this interpreter |
| `state` | when `rclpy` can be imported: the state of the module after importing `rclpy.node` and `rclpy.executors` |
| `rclpy` | when `rclpy` cannot be imported: the error |

`state`, which `rclpy_tracing.state()` also returns inside a process, holds `version`, `installed`, `config`, `library` (`ready`, `reason`, `executable_maps`, `path`, `compile_status`), `patch` (the wrapped modules), `disarmed` (`null`, or the reason), `counters`, `node_registry` (nodes kept for `reemit`), `node_wrapped`, `executor_wrapped`, `await_or_execute_wrapped` and `rclpy_version`. The counters are the entities registered per kind (`sub`, `timer`, `srv`, `pub`), `timer_without_callback`, `skipped_nodes`, `slot_extra` (tokens added by `slots=lazy`), `reemits` and `passthrough`, which this version never increments. The module is ready when `imported_by_pth`, `state.library.ready`, `state.node_wrapped` and `state.executor_wrapped` are all true.

`python3 -m rclpy_tracing --pid N` describes a live process: its command line (`cmdline`, and `flag_s_or_I` when it has `-s` or `-I`), the `HOME`, `PYTHONNOUSERSITE`, `PYTHONPATH` and `RCLPY_TRACING` variables of its environment (`environ`), the executable mappings of `libtracetools` (`libtracetools_executable_maps`) and its `uid`. A file it cannot read gives `cmdline_error` or `environ_error`.

## Limits

Four limits, each followed by its details.

- A node whose interpreter does not load the module stays uncovered. That happens when the interpreter runs with `-s`, `-I` or `PYTHONNOUSERSITE`, as another user or with another `HOME`, or started before the module files and the flag file were in place, because a running interpreter does not read the site again.
- A callback that runs outside the executor stays uncovered: only what passes through `Executor._execute_subscription`, `_execute_timer` and `_execute_service` is traced, so an executor that redefines those methods is not covered either.
- A node started before the trace is attributed by process, like its C++ counterparts, because its creation events are not in the trace. `reemit` emits them again periodically; it is off by default because it gives Python nodes something that C++ nodes do not have.
- Actions and service clients are not traced, as in `rclcpp`. Neither are guard conditions, the other waitables and timers created without a callback, such as the one behind a `Rate`.

Other behaviour worth knowing:

- Service callbacks are traced, and the collector attributes them by process, as it does for `rclcpp`.
- Durations are wall-clock time. A coroutine callback includes the time it spends suspended, and on a `MultiThreadedExecutor` its end can come from another thread; the collector pairs start and end by process and callback, not by thread.
- With a `ReentrantCallbackGroup` on a `MultiThreadedExecutor` and `slots=1`, overlapping runs of the same callback share one token and overwrite each other in the collector, as in `rclcpp`; `slots=lazy` avoids that.
- `PyDLL` holds the GIL while a tracepoint runs. The trace channel of the collector overwrites its oldest buffer instead of blocking, so the call never waits; if a channel were ever made blocking, `PyDLL` should become `CDLL` in `_library()`.

## Deviations from rclcpp

1. Timers: the module emits `rclcpp_timer_link_node` before `rclcpp_timer_callback_added`, while `rclcpp` emits them the other way round. The collector applies the creation events in the order they arrive, so Python timers resolve to their node through their own handle, while the timers that a C++ node creates at startup fall back to the process (README of the collector, "What this instrument cannot see").
2. `callback_end` is emitted in a `finally`, so also when the callback raises, where `rclcpp` emits no end. The exception passes through unchanged.
3. A coroutine closed without finishing (`GeneratorExit`, when the executor shuts down or the coroutine is collected) emits no `callback_end`, as in `rclcpp`.
4. `is_intra_process` is always 0.
5. With `slots=lazy` one entity can have several `*_callback_added` events, and `rclcpp_callback_register` is emitted only for its first token.
6. With `reemit` on, `rcl_*_init` events are emitted again from Python, which never happens for C++ nodes.

## Compatibility

The module was written against `rclpy` 3.3.16 (ROS 2 Humble) on Python 3.10. In that version it wraps `Node.create_subscription`, `create_timer`, `create_service` and `create_publisher` (lines 1323, 1487, 1443 and 1249 of `rclpy/node.py`), the coroutine methods `Executor._execute_subscription`, `_execute_timer` and `_execute_service`, and the coroutine `rclpy.executors.await_or_execute`. If one of the three methods is missing or is not a coroutine with three parameters, or `await_or_execute` is not a coroutine, the module disarms itself and puts back whatever it had already wrapped. With another version of `rclpy`, read those functions again before relying on the module.

## Provenance

The recordings of the dataset ran version 1.0.0 of this module, a file the authors keep (md5 `8e2e87fb48f123dcf517a849a1c2c8be`), whose identifiers, log messages and `--check` keys are in Italian. Version 2.0.0 is the same code in English: it emits the same events with the same fields and reads the same flag file, switches and variables; only its internal names, its messages and the keys of `--check` and `state()` changed.
