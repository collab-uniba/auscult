# The creation session, step by step

On a robot the ROS 2 nodes are born at boot, before any tracing, so the events that bind a node to its process and a subscription, a timer or a service to its node are not in the trace of a run. Without them the takes are attributed to the process, the nodes that share a process do not appear by name, and a node that the discovery matched to the wrong process through a substring of a command line is never corrected. The creation session recovers those events: an LTTng session with only the creation and linking events, opened before the stack is restarted and kept open while the runs of the session are recorded. The postprocess reads it first, with `--ponte`, and then the trace of each run (`DOCUMENTATION.md`, section 8).

Every block of the data deposit was recorded this way, by `analysis/robot/run_block.sh` of this repository with `PILA_NELLA_TRACCIA=1`, which opens the creation session, restarts the stack inside it, waits for the nodes, records the runs and closes it at the end; its page [Recording a block](../analysis/recording_a_block.md) lists the variables for each machine. That script is the one to use on a robot. This page gives the same procedure as commands, for a stack that is not run by that script.

## What is needed

- `lttng-sessiond` running as the user of the nodes, started with `ulimit -n 65536` in the same shell (README, "Requirements").
- The stack built with tracing enabled (`TRACING_SETUP_TIAGO.md` for the PAL robots).
- A command that restarts every ROS 2 node of the stack. On a PAL robot it is `sudo systemctl restart pal_startup`; in the simulation container it is `bash analysis/robot/restart_sim_pro.sh` (or `restart_sim_tiago.sh`).
- `babeltrace2`, to check the trace at the end.

## 1. Open the creation session, before the restart

One creation session per session. Its name must differ from `session_name` in `config.yaml` (`ros2_monitoring`), because the collector destroys a session with its own name when it starts, and only that one.

```bash
BLOCK_DIR=$HOME/blocks/block_01                 # one folder per session
CS=creation_session_block_01
mkdir -p "$BLOCK_DIR/creation_session"
lttng create "$CS" --output "$BLOCK_DIR/creation_session/ctf"
lttng enable-channel -u creation_session_channel -s "$CS" --buffers-uid \
    --subbuf-size=262144 --num-subbuf=4
lttng enable-event -u -c creation_session_channel -s "$CS" \
    ros2:rcl_node_init,ros2:rcl_subscription_init,ros2:rclcpp_subscription_init,ros2:rclcpp_subscription_callback_added,ros2:rcl_publisher_init,ros2:rcl_timer_init,ros2:rclcpp_timer_link_node,ros2:rclcpp_timer_callback_added,ros2:rcl_service_init,ros2:rclcpp_service_callback_added
for ctx in vpid vtid procname; do
    lttng add-context -u -c creation_session_channel -s "$CS" -t "$ctx"
done
lttng start "$CS"
```

The ten events are `BRIDGE_EVENTS` of `src/ros2_collector/trace_consumer.py`, the only ones the postprocess reads from this trace. Callbacks, publications and takes are not enabled: they belong to the trace of each run, and here they would cost about 200 MB per minute for the whole session. The `vpid` context is what binds a node to its process; without it every event has process 0.

The channel is in discard mode (no `--overwrite`): if it fills, the new events are dropped and counted, never overwritten in silence. The buffers are per user and small, 256 KiB times 4 per CPU, because the tracer maps them into every traced process and they add to its resident memory; the measured flow of the creation events is about 75 kB/s, and the burst of a restart fits in them.

## 2. Restart the stack inside it

```bash
sudo systemctl restart pal_startup              # or the restart command of your stack
```

Every node is born again while the creation session records, and emits its `rcl_node_init` and the creation events of its subscriptions, publishers, timers and services. Wait until `ros2 node list` gives the number of nodes it gave before the restart and stays there for half a minute; on a TIAGo Pro every `rcl_node_init` falls in the first minute after the restart. The blocks of the deposit then waited for the stack to settle before the first run: five minutes on the robots, twenty-two in simulation and in the saturation blocks of the TIAGo.

Check that the applications registered with the session daemon:

```bash
lttng list -u | grep -c 'PID:'                  # about the number of processes of the stack, not 2
lttng list -u | grep -c 'ros2:rcl_node_init'    # above zero
```

If the counts are near zero, the session daemon ran out of file descriptors or the stack is not instrumented: do not record (`TRACING_SETUP_TIAGO.md`, first section).

## 3. Record the runs

Each run is an ordinary session of the collector, from the root of this repository, while the creation session stays open:

```bash
python3 -m ros2_collector --config config.yaml --output-dir "$BLOCK_DIR/run_01/traces" --description "run 01"
```

Stop each run with Ctrl+C. Keep the stack running between the runs. The creation session follows a node reborn while it is open, window by window, and the blocks of the deposit restarted the stack once per session, inside it; a stack restarted after the creation session is closed needs a new one.

## 4. Close the creation session, after the last run

```bash
lttng list "$CS" | grep -i 'discarded'          # 0 expected
lttng stop "$CS"
lttng destroy "$CS"
babeltrace2 "$BLOCK_DIR/creation_session/ctf" | grep -c 'ros2:rcl_node_init'
```

The discarded events must be zero: above zero the channel was too small for the machine, and the nodes born at that moment can be missing from the name to process map. The last count is the number of nodes born inside the creation session: it must be in the order of the nodes of the stack, not a handful.

## 5. Decode each run with it

On any machine with the traces:

```bash
python3 -m ros2_collector.postprocess "$BLOCK_DIR/run_01/traces/session_<...>" --jobs 24 --ponte "$BLOCK_DIR/creation_session/ctf"
```

`--ponte` takes the `ctf` folder of the creation session or the folder that holds it; not a folder that also holds the traces of the runs, because every trace below it would be read as part of the creation session. The postprocess writes `ponte.json` next to the aggregate: `nodi_dal_ponte` lists every node with the process the creation session gives it, `discovery_diversa` the nodes whose process the discovery matched differently, and `righe` how many rows were corrected, copied, emptied or left as they were.

The deposit names its creation sessions `auscult_creation_session_block<N>` and their channel `creation_session_channel`, and keeps each trace in `creation_session/ctf/` of its block. The names do not matter to the postprocess.
