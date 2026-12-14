# Recording and ground truth

This page gives the details of how the sessions of the dataset were recorded and how their runs are labeled: the three systems, the nodes the trace does not reach, the background scenario, the settling of the stack, the length of a session, the sessions that depart from the usual composition, the labels, what leaves out a whole session and what only a run, how strongly the faults act and how far each one reaches, and the degradations the machines show on their own. The fault types and their timing are on [The fault catalogue](fault_catalogue.md); the procedure on the robot is on [Recording a block](recording_a_block.md); the criteria that admit a session and the guards that watch it are on [Admission criteria and guards](admission_and_guards.md). Unless a paragraph says otherwise, the counts below are those of the deposit, and the measures on the data are on the development sessions.

## The three systems

The recordings come from two robots by PAL Robotics, the TIAGo Pro and the TIAGo, and from the TIAGo Pro simulated in Gazebo. All three run the same ROS 2 release over the same middleware, and the same collector configuration: version 2.0.0 in disk mode, windows of 10 s, twelve tracepoints, a trace channel of eight sub-buffers of 4 MiB, and one sample of the process counters per second.

| | TIAGo Pro | TIAGo | Simulation |
|---|---|---|---|
| ROS 2 release | Humble | Humble | Humble |
| middleware | Cyclone DDS (`rmw_cyclonedds_cpp`) | Cyclone DDS (`rmw_cyclonedds_cpp`) | Cyclone DDS (`rmw_cyclonedds_cpp`) |
| machine | the robot's computer | the robot's computer | a Docker container on a separate Linux host |
| cores | 16 | 8 | 14 |
| logical CPUs | 24 | 16 | 20 |
| memory seen by the kernel | 31.1 GiB | 15.0 GiB | 31.0 GiB |
| kernel | `6.6-rt12-pal`, real-time | `6.6-rt12-pal`, real-time | `7.0.0-31-generic` or `7.0.0-38-generic`, the host's |
| simulator | none | none | Ignition Gazebo 6.16.0 (Fortress), started as `ign gazebo` |
| nodes in the graph once the stack has restarted | 179 or 180 | 172 to 174 | 30 |

Every value but the last row is in `provenance_pre.json`, which every recording of the deposit carries: `ros.distro`, `ros.rmw`, `host.virtualization`, `host.cpu_cores_physical`, `host.cpu_cores_logical`, `host.ram_total_gb` (`MemTotal` of `/proc/meminfo`, in GiB), `host.kernel`, `simulator.flavour`, `simulator.version` and `simulator.cmdline`. The `compatibility_fingerprint` of `blocks.tsv`, a hash over host name, processor model, logical CPUs, memory, virtualization, simulator and its version, ROS distribution and middleware, is the same in every block of a machine, so those fields do not change from one session to the next; the cores and the kernel, which the hash leaves out, are read on the development sessions. The collector configuration is in `session_info.json`. The last row is `graph_nodes_after_restart` of `nodes_without_rows.tsv`, counted as the stack lists its nodes once it has restarted inside the creation session; on the TIAGo Pro and in simulation one name is listed twice and counts twice.

## Nodes the trace does not reach

Once the stack has restarted, the graph lists 179 or 180 nodes on the TIAGo Pro, 172 to 174 on the TIAGo and 30 in simulation. In simulation every node of the graph carries a row in every window. On the robots some nodes of the graph carry no row in any window of the 15-minute baseline: between 6 and 23 per session on the TIAGo and between 8 and 22 on the TIAGo Pro, and 16 to 23 in most sessions. They are of three kinds:

- the clients and executors of the vendor's data layer (`/eulero_db_client_impl_<address>` and `/eulero_executor_impl_<address>`), up to nine per session; in a few sessions all of them carry rows;
- nodes of the navigation stack: on the TIAGo four to six (the behavior-tree nodes of the navigators, `/navigate_to_waypoint`, `/navigate_to_zone`), on the TIAGo Pro six to ten (the same, with `/controller_server`, `/planner_server` and the two costmaps);
- a few others: `/rosapi_params`, `/moveit_simple_controller_manager`, a private node of the head controller, and on the TIAGo `/aux_node`, `/io_can`, `/io_ser`, `/arm_gravity_compensation_controller` and `/emergency_stop_controller`.

A degradation confined to one of these nodes is outside what the recordings can show. `nodes_without_rows.tsv` at the root of the deposit lists them for every session, one line per block, with the size of the graph; [Reading the deposit](deposit.md) describes its columns.

## The background scenario

During a recording the base of the robot is never commanded. A background scenario moves the head every 4 s and a gripper every 6 s, on every system (`ros2/baseline_orchestrator/scenarios/anomaly_run_constant.yaml`, and `anomaly_run_constant_tiago.yaml` on the TIAGo). In the two-hour clean recordings of the TIAGo Pro and of the simulation the same scenario pauses for 90 s every 30 minutes (`anomaly_run_constant_long_clean.yaml`), because the head pan of the TIAGo Pro stops answering after a long stretch of continuous trajectories; the pauses are phases named `rest_<n>` in `activity.json`, and the windows that fall in them leave the reference. The two-hour clean recordings of the TIAGo use the continuous scenario.

## Sessions, settling and the cap

A session is the interval between two start-ups of the operating system. It restarts the robot's stack inside the creation session, waits for the stack to settle, records a clean baseline of 15 minutes, and then takes the runs back to back.

The stack settles for five minutes on the robots and for twenty-two in simulation (`ASSESTAMENTO_MIN` of `robot/run_block.sh`). In simulation the callback durations of the controllers and of `/move_group` rise four to eight times about nineteen minutes after the simulator starts, and stay there for hours, while counts and the processor of the machine do not change; the robots show no such change. With five minutes of settling the baseline would hold both regimes and the runs only the second, so the simulation settles until the change is over. Some robot sessions settled for twenty-two minutes too: the saturation sessions of the TIAGo (among the development sessions, blocks 212 to 215) and its second two-hour clean recording (block 230). The README of the deposit gives the settling per machine and type of block.

One session in simulation restarts the stack twice: blocks 153 and 154 belong to one session, and `blocks.tsv` gives them the same `boot`.

A session lasts at most 168 minutes, and `robot/run_block.sh` refuses to start a block whose plan does not fit. The cap comes from a drop of the processor clock that an idle recording of the TIAGo Pro showed by its 120th minute; the recording, the command that reads it and its result are on [Cost of the instrument and length of a session](instrument.md#length-of-a-session).

## One family per session

A fault session holds one family of injection and one to four fault runs; a clean session holds a two-hour recording and one fault-free run. In `runs.tsv` the column `family` gives the family of every run (`abrupt`, `creep`, `correlation`, `saturation`, `sham`, `clean`), and a fault-free run belongs to the abrupt and the clean families. Among the 77 sessions of the dataset these sessions depart from the rule:

- TIAGo blocks 168 (held out) and 170: a broken link and a message delay, from the correlation family, with a creep on the planted node;
- TIAGo Pro block 190: a CPU impulse with a thread leak; its CPU impulse is left out as a paired run;
- TIAGo Pro block 193: a callback sleep with a CPU step;
- TIAGo Pro block 186: a CPU step with a fault-free run;
- TIAGo Pro block 182 (held out): a freeze followed by a freeze outside the catalogue, which the injector refused (`freeze_node_30s`, outcome `injection_refused`).

The seven sessions of the TIAGo with randomly drawn targets, outside the dataset, each hold a freeze, a CPU impulse, a CPU step and a fault-free run (blocks 222, 228, 229) or correlation faults (blocks 233 to 236).

## Validity checks on a saturation run

The checks on resident memory and on processes outside the graph, the memory guard and the cohabitation sentinel, are not read on a saturation run, which is built to trigger them; on such a run the sentinel judges only the windows before the onset. [Admission criteria and guards](admission_and_guards.md) lists every criterion and guard. Whether a run recorded after a saturation begins in the state the saturation left is measured on [Recovery after a saturation](recovery_after_saturation.md).

## Labels

The label of a run is the interval during which the injector acted, from `start_ns` to `end_ns` of its `anomaly_log.json`. A window is positive when the interval covers at least half of it, and clean when the interval does not touch it and it falls before the onset. The windows grazed by the fault count as neither, and the recovery tail after the fault is set apart and reported on its own. A window's position is read from `window_id` and `t0_ns`, never from the order of the rows ([Details of the collector](collector_details.md#windows-and-the-alignment-of-rows)).

The first and the last window of every recording are dropped, since a window shorter than ten seconds yields counts and means that look abnormal whatever happened in it. The rule is point 1 of the contract of the evaluation (`ros2_anomaly/orchestration/worker.py`), applied after the windows of a recording are renumbered.

### Saturation limits and labels

In a saturation run the label ends where the ramp stops, when processor use or available memory reaches its limit (`near_death_ns` in `target.saturation` of the log, which is also `end_ns`); the load is then held for 60 s and released (`release_ns`). The limits depend on the machine:

| | TIAGo Pro | TIAGo | Simulation |
|---|---|---|---|
| processor use | 85% | 85% | 55% |
| available memory | 4096 MB | 2048 MB | 4096 MB |
| fall of available memory, median of the development runs | 11.2 MB/s | 3.7 MB/s | 13.3 MB/s |

The fault column of a saturation run in the catalogue, 1500 to 2100 s, is the time given to the ramp (`degradation_duration_s` in `protocol`). On the development runs the label is shorter by 407 to 604 s on the processor saturations of the TIAGo and by 104 to 175 s on those of the TIAGo Pro, which reach 85% early; on the memory saturations and on the processor saturations of the simulation it ends within a few seconds of the time given, from 61 s before to 2 s after. A saturation that stops for another reason (`reason` other than `ceiling`, for example the temperature), or that touches its limit only with a spike while the processor use at the end of the ramp stays below it, has not reached its limit, and its run is left out; `robot/verify_run.py` makes the check.

## A whole session or one run

What is left out depends on how far the problem reaches. The criteria are fixed before a session is recorded and listed, with the guards, on [Admission criteria and guards](admission_and_guards.md); this section says which of them leave out the whole session and which only a run.

A problem that concerns the whole session leaves out the whole session, which is then not in the deposit. The stack restart is the clearest case: if a node of the graph does not come back after the stack restarts inside the creation session, the stack the baseline would describe is not the stack the runs meet, and the session fails criterion 4a of the block gate (`robot/admission_gate.py`); only the clients of the vendor's data layer, a pool whose size varies from one start to the next, are left out of that count. On the robots the partial-stack guard of `robot/run_block.sh` stops the session even earlier, before its baseline, when fewer than seven of those clients came back. The other session-wide cases are a creation session that lost trace events (criterion 2, below), a stack that changes in the middle of the session, which the stack guard sees when the rate of the trace in a clean stretch of a run moves by more than 30% from the same rate on the baseline and then stops the session, and the criteria read on every run of the session: the memory guard and the cohabitation sentinel (criterion 7), the clean prefix of every run against the baseline (criterion 8) and the per-CPU trace streams (criterion 9). A failure in any run fails the admission of the whole session, because it says the stack or the trace was not whole while the session ran.

A problem confined to one run leaves out that run only, and the run stays in the deposit with its reason: a fault that did not act, for example a saturation that stopped before its limit or a message delay whose injector fell back to freezes, a run spoiled by a cause outside the injection, such as an emergency stop before the onset, and a development run that shares its draws with a held-out run. The list is under [Runs left out](#runs-left-out). Whether a fault acted is read from the injection log, `degradation.activation` or `dummy_node.activation` and `effective_mechanism` in `anomaly_log.json`, and for a saturation by `robot/verify_run.py` ([Saturation limits and labels](#saturation-limits-and-labels)).

### Lost trace events

The trace can lose events in two ways, and both leave out the whole session. While its buffers are full the tracer discards events and counts them; the creation session, which records the events that bind nodes to processes, must have discarded none (criterion 2), and the comment line `# creation_session: discarded_events=` of each block's `index.tsv` gives the count. The trace channel of a recording instead overwrites its oldest buffer, so no counter reports the loss; there a per-CPU stream of the trace that ends shorter than half the median of the streams of its run fails criterion 9. That check, and why the channel overwrites, are on [Details of the collector](collector_details.md#trace-events-that-can-be-lost-and-the-stream-check).

## Runs left out

Every injection is checked on its target or on the machine, and a run whose fault did not act is left out rather than relabeled; so is a run whose injector fell back to another mechanism, and a run spoiled by a cause outside the injection. Left-out runs stay in the deposit, and `runs.tsv` gives each one its reason in `reason_not_kept`:

| reason | runs |
|---|---|
| same type and seed as a run of a held-out session, hence the same draws | 7: TIAGo 157/01, 157/02, 157/03; TIAGo Pro 183/01, 184/01, 190/01, 194/01 |
| the saturation did not reach its ceiling | 3: simulation 210/01, 211/02, 218/01 |
| the injector fell back to another mechanism | 2: the message delays TIAGo 163/03 and TIAGo Pro 180/01, which stopped the target in short freezes because the queueing discipline could not be installed |
| the emergency stop was pressed before the onset | 1: TIAGo Pro 197/03 |
| the trace of the run was never decoded into its aggregate | 1: simulation 227/01, a fault-free run, deposited without its aggregate |
| the injector refused the run as unsafe | 1: TIAGo Pro 182/02, outside the catalogue |

## How strongly the faults act

On the development sessions, 104 of the 113 injected faults clearly move at least one series the detectors read, on the faulty node or, for an out-of-graph saturation, on the machine: the series separates the fault windows from the clean ones with an effect size (Cliff's delta) of at least 0.8 in absolute value, a robust z of at least 3, and at least half of the fault windows outside the band. The other nine change too little: the six creeps on the planted node of the two robots, four on the TIAGo and two on the TIAGo Pro, the two callback stalls of the TIAGo (blocks 156 and 167) and one CPU per message in simulation (block 152).

A fixed band finds fewer than half of them. Take the band of the step detector, the median of the reference windows before the onset plus or minus 1.5 median absolute deviations, on each of the thirteen columns of the faulty node, or on the five machine columns (`global_cpu_pct`, `global_ram_pct`, `global_ram_avail_mb`, `load_avg_1m`, `load_avg_5m`) for an out-of-graph saturation, and call the fault separated when, on one column, at least half of the fault windows fall outside the band and at most a tenth of the judged clean windows do. Even knowing which node is faulty, the band separates 49 of the 113 development faults: 25 of the 39 steps, 19 of the 46 slow drifts and 5 of the 28 broken correlations. The reference windows are the clean windows before the onset up to 60% of them, and the judged clean windows the rest. `band_counts` in `ros2_anomaly/reproduce/supplementary.py` computes the counts (`python -m ros2_anomaly.reproduce.supplementary band`, see `REPRODUCE.md`).

ROS 2 itself flags none of these faults. In the 163 fault runs of the dataset that the analysis keeps, 113 in development and 50 held out, no process of the stack dies or restarts: every node keeps its process identifier through the fault, the collector records no process of the stack as dead, every row of a node alive before the fault keeps its process sample, and wherever another run of the same session follows (100 of these runs) its graph snapshot lists every node listed before the fault. No node that published in every clean window goes a whole 10 s window of the fault without publishing, and neither does the process of the faulty node (the process, because `/move_group` counts its publications on a private node of its process), even where a fault window carries as little as 38% of its clean median of publications. The freeze comes closest: it stops its target for 950 ms of every second, so the target falls silent many times, each time for less than a second. Here a node counts as publishing in a window when its `pub_count` is above zero, which counts every topic of the node together and is taken where a message is published, before a message delay holds it back or drops it. Whether a deadline or liveliness event of the middleware would have fired cannot be told: the deposit holds neither the QoS settings of the stacks nor their QoS events, which the collector does not trace.

## Confinement

Each fault is meant to degrade its target and nothing else, so that the question of which node degrades has one answer. Three kinds of fault reach further. A saturation takes processor time or memory from the whole machine, so every node suffers, and the answer is the process that consumes. A processor quota acts on the whole process of its target, and `/move_group` shares its process with three further rows on the robots (a private node and two transform listeners) and four in simulation (with `/moveit_simple_controller_manager`), all with the same process columns. A message delay also slows the nodes that exchange messages with its target, since `netem` acts on the target's UDP ports, outside the node: in the development run of the TIAGo that delays `/target_detector_server` (block 161, run 03), fifteen of the sixty nodes in other processes that take messages received them 5.9 to 8.6 ms after they were sent during the fault, as a median of `take_lat_mean_us` over the fault windows, against 0.1 to 0.4 ms before the onset; four other nodes already took their messages 6 to 10.5 ms late before the onset and stayed there. On the four development message delays aimed at `/move_group`, two on the TIAGo and two in simulation, no node in another process sees its median take delay rise by more than 1.9 times.

Otherwise the faults stay local. Call a node affected when, on one of the thirteen columns, at least half of its fault windows leave the band and at most a tenth of its clean windows do. Besides the faulty node, a median of 1.3% of the nodes are affected on the TIAGo, 2.2% on the TIAGo Pro and 3.3% in simulation. Yet the faulty node is not always the node that moves most. Ranking the nodes by how much more often they leave the band during the fault than before it, the largest gap over the thirteen columns, the faulty node comes first in 17 of 36 development runs on the TIAGo, 11 of 21 on the TIAGo Pro and 23 of 41 in simulation, 51 of 98 in all, counting the runs whose faulty node is in the graph (the out-of-graph saturations have none).

## The creep reads as a step

The creep is labeled slow drift, the class of its injection type, but it reads as a step. On `/move_group` the callback count leaves its band, the median of the clean windows plus or minus 1.5 median absolute deviations, in the first window after the onset, in every development creep. On the planted node, whose publication count is 100 per window outside the fault, the node writes a log line once a minute while its ramp runs, which the middleware publishes, so one window in six of the fault carries five publications more, from the first minute after the onset. The slow-drift detectors are therefore chosen on the saturation runs alone, and the alarms on the creep runs are reported beside them.

## The machine degrades on its own

On the TIAGo Pro the power-board node `/pb27_publisher_node` publishes at most twice per window, from the first window of the session, in 25 of 26 sessions: every development session in the deposit shows it in every recording. Those sessions carry no onset to label and are kept. In the one other session the node changed regime in the middle of a saturation run, and that session is left out of the dataset and is not in the deposit.

On the first two-hour clean recording of the TIAGo (block 141) the person-perception nodes (`/hri_person_manager`, `/hri_face_identification`, `/hri_face_body_matcher`, `/hri_listener`, `/emotion_hri_listener`) settle, about thirty minutes in, at five to six times the callback rate they had at the start, and stay there to the end. The rule that marks such a change and re-centres the scores after it is in [Alarm methods](alarm_methods.md#the-regime-changes-ros2_anomalyalarmsregime_changepy).
