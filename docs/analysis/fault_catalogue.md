# The fault catalogue

This page gives the catalogue of injected faults behind the dataset: the three classes, the five families of sessions, every fault type with its parameters and the ranges from which its timing is drawn, the targets, and how the draws are seeded and paired. Table II of the paper is a summary of it. The values come from the catalogue files `configs/faults/tiago.yaml`, `configs/faults/tiago_pro.yaml` and `configs/faults/simulation.yaml`, from the injectors in `ros2_anomaly/injection/` and from the planted node in `robot/degrading_node_cpp/`; every run of the deposit records what it actually used in its `anomaly_log.json`, and every block its plan in `position_plan.tsv`. How a recording is made, how a run is labeled and which runs are left out are on [Recording and ground truth](recording_and_ground_truth.md).

## Three classes

A class names the shape a degradation leaves in the rows of a node, whatever fault causes it. In a step, one quantity leaves the band it held while the node was healthy and stays out for some windows. In a broken correlation, quantities that moved together stop doing so while each stays inside its band. In a slow drift, a quantity slides so slowly that the change within one window cannot be told from noise, and only the trend over many windows shows it.

A change is slow when its increment per 10 s window stays within the reference dispersion of the series, that is within the spread the series shows on its clean reference windows.

The classes match terms of two neighbouring fields. In fault diagnosis, a step is an abrupt fault and a slow drift an incipient fault. In time series analysis, a step is a level shift and a broken correlation a correlation anomaly.

## Five families of sessions

Every fault session records faults of one family.

- **Abrupt**: short faults that change a node at once: freeze, CPU impulse, busy loop and callback sleep, with a fault-free run.
- **Creep**: longer faults on the processor quota of a node: the CPU step and the creep.
- **Correlation**: faults that break a relation between two quantities: message delay, callback stall, publication ratio, CPU per message, thread leak and broken link.
- **Saturation**: ramps that drive the processor or the memory of the whole machine to a limit.
- **Clean**: a two-hour recording with no fault, followed by one fault-free run.

The sessions that depart from this rule are listed on [Recording and ground truth](recording_and_ground_truth.md#one-family-per-session).

## The catalogue

Each run draws its wait before the fault, the length of the fault and the clean tail after it, uniformly within the ranges below, in seconds. The run type is the name used in `runs.tsv` and in the run folders of the deposit; the catalogue key is the entry of `configs/faults/<machine>.yaml`, the same on the three machines.

| Family | Fault type | Run type | Catalogue key | Class | Target | Wait (s) | Fault (s) | Tail (s) |
|---|---|---|---|---|---|---|---|---|
| abrupt | Freeze | `freeze_stack_node` | `congelamento_nodo_vero` | step | `/move_group` | 520-1500 | 20-60 | 60-1500 |
| abrupt | CPU impulse | `cpu_impulse_stack_node` | `cpu_impulso_nodo_vero` | step | `/move_group` | 520-1500 | 15-40 | 60-1500 |
| abrupt | Busy loop | `node_cpu_runaway` | `node_cpu_runaway` | step | planted node `/perception_logic` | 400-800 | 200-360 | 60-500 |
| abrupt | Callback sleep | `callback_slowdown` | `callback_slowdown` | step | planted node `/slow_processor` | 400-800 | 200-360 | 60-500 |
| abrupt, clean | Fault-free | `sham_stack_node` | `finta_nodo_vero` | none | `/move_group` | 520-1500 | 15-90 | 60-1500 |
| creep | CPU step | `cpu_step_stack_node` | `cpu_gradino_nodo_vero` | step | `/move_group` | 520-1500 | 50-90 | 60-1500 |
| creep | Creep | `creep_stack_node` | `creep_nodo_vero` | slow drift (reads as a step) | `/move_group` | 600-1500 | 900-1500 | 60-3000 |
| creep | Creep | `cpu_creep` | `cpu_creep` | slow drift (reads as a step) | planted node `/creep_probe` | 600-1500 | 900-1500 | 60-3000 |
| correlation | Message delay | `corr_link_stack_node` | `corr_link_nodo_vero` | broken correlation | `/move_group` | 600-2400 | 200-600 | 60-1500 |
| correlation | Callback stall | `callback_correlation` | `callback_correlation` | broken correlation | planted node `/corr_probe` | 600-2400 | 200-600 | 60-1500 |
| correlation | Publication ratio | `corr_publish_ratio` | `corr_publish_ratio` | broken correlation | planted node `/corr_pubratio` | 600-2400 | 200-600 | 60-1500 |
| correlation | CPU per message | `corr_cpu_per_message` | `corr_cpu_per_message` | broken correlation | planted node `/corr_cpumsg` | 600-2400 | 200-600 | 60-1500 |
| correlation | Thread leak | `corr_thread_leak` | `corr_thread_leak` | broken correlation | planted node `/corr_thrleak` | 600-2400 | 200-600 | 60-1500 |
| correlation | Broken link | `corr_broken_link` | `corr_broken_link` | broken correlation | planted nodes `/corr_link` and `/corr_link_sink` | 600-2400 | 200-600 | 60-1500 |
| saturation | CPU saturation, in the graph | `saturate_cpu` | `satura_cpu` | slow drift | planted node `/creep_probe` | 600-900 | 1500-2100 | 300 |
| saturation | Memory saturation, in the graph | `saturate_mem` | `satura_mem` | slow drift | planted node `/creep_probe` | 600-900 | 1500-2100 | 300 |
| saturation | CPU saturation, out of the graph | `saturate_cpu_shadow` | `satura_cpu_ombra` | slow drift | process `saturate_shadow` | 600-900 | 1500-2100 | 300 |
| saturation | Memory saturation, out of the graph | `saturate_mem_shadow` | `satura_mem_ombra` | slow drift | process `saturate_shadow` | 600-900 | 1500-2100 | 300 |
| clean | Two-hour recording | `baseline` of 7200 s | none | none | none | 7200 s, clean | | |

The tail of a saturation run is fixed at 300 s. Its fault column is the time given to the ramp, not the length of the label: the label ends when the ramp reaches its limit, which on the processor saturations of the two robots happens 100 to 600 s before the time given runs out, and on the other saturations within a few seconds of it (see [Saturation limits and labels](recording_and_ground_truth.md#saturation-limits-and-labels)).

The message delay and the creep on `/move_group` are twins of a fault on a planted node (key `gemella_di` in the catalogue): the message delay inherits the plan of the broken link, the creep on `/move_group` that of the creep on the planted node, so they have the same ranges.

## What is injected

**Freeze.** The target is stopped for 950 ms of every period of 1000 ms by the operating system's stop and continue signals (`SIGSTOP`, `SIGCONT`), for the whole length of the fault. The injection log counts the bursts that found the target stopped (`degradation.activation`).

**CPU impulse.** All threads of the target's process are moved into a control group of their own (cgroup v2), whose processor quota (`cpu.max`) is set to 2% of one core with a period of 100 ms. The quota is applied at full strength from the onset, so the process runs at 2% of a core for the whole fault. The log records the processor use of the target before the onset (`base_cpu_fraction_of_a_core`) and the floor (`minimum_quota_fraction`, 0.02).

**Busy loop.** One thread of the planted node computes without pause for the length of the fault, using processor time and doing no useful work.

**Callback sleep.** Every callback of the planted node sleeps before it returns. Outside the fault the sleep is a base that sweeps slowly between 2 and 8 ms, so the channel is never silent; during the fault 500 ms are added, with a ceiling of 500 ms in all, so every callback lasts about half a second (the log gives the mean sleep, about 5 ms outside the fault and 499 ms during it).

**Fault-free.** Nothing is injected. The run is planned, timed and logged like a fault on `/move_group` (declared mechanism: processor quota), with a fault interval in its log, and its outcome is `sham_ok`. It is the negative control: whatever a detector reports on it is a false alarm. One fault-free run, in TIAGo block 230, was declared on `/hri_engagement` instead of `/move_group`.

**CPU step.** The same quota as the CPU impulse, 2% of one core, held for longer.

**Creep on `/move_group`.** The same control group, but the quota starts at the processor use the target had before the onset and falls by 1% of that value every minute (`rampa_per_minuto` 1.0), in steps of 10 s. Its floor is 2% of a core; no creep of the development sessions reaches it, because a creep lasts at most 25 minutes and `/move_group` rests at 3.2 to 4.8% of a core on the robots and 13.2 to 13.7% in simulation.

**Creep on the planted node.** One thread of the planted node works for a share of every 100 ms. Outside the fault that share sweeps between 5 and 25% of a core; during the fault a drift of one percentage point per minute is added to it, up to at most 60%.

**Message delay.** The Linux network emulator (`netem`) delays the UDP packets of the target's process by 50 ms, with 10 ms of jitter, and drops 58% of them. It is installed on the loopback interface with filters on the UDP ports the target's process holds open, in both directions, so it reaches the messages the target sends and receives and, through them, the nodes it talks to (see [Confinement](recording_and_ground_truth.md#confinement)). The injector checks that the filters took effect; if the queueing discipline cannot be installed it falls back to short freezes of the target, and such a run is left out.

**Callback stall.** Outside the fault the callbacks of the planted node last a time drawn around a scale that sweeps between 18 and 40 µs with a period of 20 s, so mean and 95th percentile move together. During the fault one callback in ten lasts 48 µs and the others about 21 µs, so that the mean stays at 24 µs while the 95th percentile rises to 48 µs.

**Publication ratio.** The planted node receives a message stream whose rate sweeps between 5 and 15 messages per tick of 10 ms and republishes every message it receives; during the fault it republishes 35% of them.

**CPU per message.** A worker thread of the planted node does one cycle of work per message, 40 µs each. During the fault the node holds its message rate near the bottom of its range (15% of the way from 5 to 15 messages per tick) and every cycle lasts 2.1 times as long, so its processor time rises while its message count falls.

**Thread leak.** The planted node keeps a pool of threads whose size follows its message rate between 5 and 15, every thread working at the same pace, so processor time is proportional to the number of threads. During the fault the pool holds at 85% of its range, about 14 threads, and each thread does 2.1 times less work, so the thread count rises while processor time falls.

**Broken link.** Two planted nodes run as separate processes: the producer `/corr_link` and its consumer `/corr_link_sink`, started first. Outside the fault the producer sends every message to the consumer. During the fault it holds its rate at 85% of its range and sends only 42% of its messages to the consumer, the rest to another topic, so its own publication count does not change while the consumer's callbacks fall. It is the only fault whose effect crosses from one node to another by design.

**CPU saturation.** A closed-loop regulator raises the processor load of the whole machine from its level at the onset towards a limit, along a ramp of the drawn length; at the limit the load is held for 60 s and then released. The limit is processor use of 85% on the two robots and 55% in simulation.

**Memory saturation.** The same regulator takes memory from what is available at the onset until available memory falls to a limit, holds it for 60 s and releases it. The limit is 4096 MB of available memory on the TIAGo Pro and in simulation and 2048 MB on the TIAGo. Free memory falls at a median of about 11 MB/s on the TIAGo Pro, 3.7 MB/s on the TIAGo and 13 MB/s in simulation, since the ramp starts from about 22.6, 7.8 and 26.3 GB available.

In the in-graph form of a saturation the load runs inside the planted node `/creep_probe`, so the faulty node has rows of its own. In the out-of-graph form the same regulator runs in `saturate_shadow`, an ordinary process that is not a ROS 2 node (`robot/degrading_node_cpp/src/satura_ombra.cpp`), so the faulty process has no node and the data record only its effect on the machine and on the other nodes. A watchman stops the load at hard limits of the machine ([Admission criteria and guards](admission_and_guards.md)).

## Targets

Every fault on a node of the robot's stack targets `/move_group`, the MoveIt planning node, which is alive in every recording and hosts C++ callbacks that the trace sees. The exceptions are two message delays on the TIAGo, which target `/target_detector_server`: run 03 of development block 161 and run 02 of held-out block 166. A third message delay aimed at that node, run 03 of held-out block 163, is left out, because its injector fell back to short freezes ([Runs left out](recording_and_ground_truth.md#runs-left-out)). The other runs target a planted node.

The planted node is one C++ program, `degrading_node` (`robot/degrading_node_cpp/src/degrading_node.cpp`), that runs under a node name of its own for each mode: `/perception_logic` for the busy loop, `/slow_processor` for the callback sleep, `/creep_probe` for the creep and the in-graph saturations, `/corr_probe` for the callback stall, `/corr_pubratio`, `/corr_cpumsg` and `/corr_thrleak` for the publication ratio, the CPU per message and the thread leak, `/corr_link` and `/corr_link_sink` for the broken link. Because it is a C++ node, its callbacks pass through the `rclcpp` executor and reach the callback columns. It is started with the recording and kept alive after the fault until the recording stops, and its channels have a non-zero base that varies in every phase, so neither its presence nor a channel switching on marks the fault. The deposit and the injection logs call it the planted node (`dummy_node`).

## Timing and seeds

A fault run has a clean wait before the onset, the fault, and a clean tail after the fault is lifted. All three are drawn for every run, because a fault that always fell at the same point of a recording would be found by a clock alone. The lower ends of the ranges leave enough clean windows before the onset to fit a reference, and enough fault windows for a detector that accumulates evidence; the upper ends keep a session under its cap of 168 minutes.

Every draw comes from a seed written in the injection log, and the seeds of a block follow from one number, the master seed of the block (`block_master_seed` in the header of `position_plan.tsv`):

- the seed of a run is the first four bytes, read as a big-endian integer, of the SHA-256 of the string `<block seed>:tipo:<catalogue key>`;
- the seed of each draw is the same function of `<run seed>:attesa`, `<run seed>:durata` and `<run seed>:coda`, for the wait, the fault and the tail;
- the value is Python's `random.Random(seed).uniform(low, high)`, rounded to 0.1 s.

`position_plan.tsv` gives, for every run, the run seed and the drawn wait, fault and tail; `anomaly_log.json` gives under `protocol` the run seed (`master_position_seed`), the three draw seeds, the three ranges and the three values. On the development sessions, every plan line matches the log of its run to within one second. In the four simulation blocks 120 to 123 there is no plan file and the seeds are only in the logs. One plan line has no recording: the callback sleep planned in TIAGo block 151, whose block ended after its busy loop.

The block seed is not itself drawn. Outside the saturation family, candidate seeds are played through the plan of the block, `robot/run_block.sh <block> --list`, and the one that gives the shortest session under the cap is taken; the recorded durations are therefore the short part of the catalogue rather than a uniform sample of it. The saturation sessions take the block seeds 1, 2, 3 and onwards, in the same order on every machine.

## Paired runs

Two runs that share their draws share their onset, the length of their fault and their tail; they are paired runs. Some are paired on purpose. Within a session, a fault on a planted node and its counterpart on `/move_group` are paired, so that the two targets can be compared on the same timing: the creep on the planted node with the creep on `/move_group`, and the broken link with the message delay; the column `pair` of `position_plan.tsv` names them, for example `b143_cpu_creep`. Across machines, the saturation sessions with the same block seed are paired run by run, which pairs one saturation session of every system. Other runs are paired by chance, since the seed of a session is offered again to later sessions and to the other machines.

A detector that learned where faults fall in the development runs would find the fault of a paired held-out run by its position alone. Every development run with the same type and seed as a run of a held-out session is therefore left out: seven runs, three of which are all the fault runs of TIAGo session 157, whose baseline is kept. `runs.tsv` lists them with the reason "same type and seed as a run of a held-out session". The same holds across machines in the final retraining: the development saturation sessions 221 and 223 of the simulation share their draws, run by run, with held-out saturation sessions of the two robots, so their saturation runs are left out of the training material of every detector fitted on more than one machine or transferred from the simulation, while their clean baselines are kept.
