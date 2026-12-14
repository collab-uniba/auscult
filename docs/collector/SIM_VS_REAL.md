# Simulation and robot: what differs for the collector

The dataset was recorded on three systems with the same collector configuration: a TIAGo Pro, a TIAGo of the previous generation, and the TIAGo Pro in simulation under Ignition Gazebo, all on ROS 2 Humble over Cyclone DDS. This document lists what changes for the collector between the simulation and the robots. How events and samples are attributed to nodes is in [`DOCUMENTATION.md`](DOCUMENTATION.md), section 9.

## The graph and the processes

Once the stack has restarted, `ros2 node list` gives 179 or 180 nodes on the TIAGo Pro, 172 to 174 on the TIAGo and 30 in simulation. On the TIAGo Pro and in simulation one name is listed twice, so the distinct names are one fewer, 178 or 179 and 29: the count of `graph_nodes` in `nodes_without_rows.tsv` of the data deposit. On the robots the trace reaches fewer nodes than the graph lists: in the baseline of a block, between 6 and 23 nodes of the TIAGo and between 8 and 22 of the TIAGo Pro carry no row in any window, among them clients and executors of the vendor's data layer and part of its navigation (`nodes_without_rows.tsv` names them for every block); in simulation every node of the graph carries a row in every window.

On both kinds of system a process can host many nodes. On the TIAGo Pro `ros2_control_node` hosts the controllers, 37 nodes in one process, and a vendor manager hosts 23 more; in simulation the Gazebo process hosts the controllers through its ros2_control plugin. The process columns of those nodes are identical, by construction, and only their callback columns tell them apart. Because their process name is not a node name, the discovery by name finds none of them: the collector samples such processes as `unknown_<pid>` (`system_metrics.psutil_tutti_i_tracciati`), and the postprocess with the creation session gives their samples to their nodes.

The update loop of a ros2_control controller is called by the controller manager, from its real-time loop on the robot and from the physics step of the simulator, and never passes through an executor: it emits no `callback_start` or `callback_end` on either system. The callbacks of the controllers' subscriptions and services do pass through the executor, and are traced.

## The creation session

On the robots the stack starts at boot, before any tracing, so its creation events are missing from the trace of a run unless the stack is restarted inside the creation session ([`CREATION_SESSION.md`](CREATION_SESSION.md)). Every block of the dataset, on every system, restarts the stack inside one.

## Machine and environment

| | robots | simulation container |
|---|---|---|
| file descriptors of `lttng-sessiond` | more than a hundred registered applications: `ulimit -n 65536` before starting it, otherwise registration stops silently | a few dozen applications: the default limit is enough |
| `/dev/shm` | half of the memory, enough | the Docker default is 64 MB; the ring buffers need `subbuf_size_bytes * num_subbuf * cores` (1 GB on 32 cores): start the container with `--shm-size=2g` |
| cgroup of the stack | on the TIAGo Pro `pal_startup.service` (`/sys/fs/cgroup/system.slice/pal_startup.service/cgroup.procs`), usable as `psutil_extra_cgroup`; no session of the dataset used it | none |
| source of `cpu_freq_ghz` | sysfs on the TIAGo; psutil on the TIAGo Pro, where sysfs has no cpufreq and the column is a constant base frequency | sysfs |
| clock | the robot's clock, which can differ from that of the analysis machine: the JSON sidecars declare it (`clock_sorgente`) | the host's clock |
| tracing library | `tracetools` of the system is built without tracing and must be replaced or overlaid ([`TRACING_SETUP_TIAGO.md`](TRACING_SETUP_TIAGO.md)) | the same, inside the image |

## Tracetools of the PAL images

The `tracetools` builds of the PAL alum-25.01 images differ from the upstream Humble schema in three ways, and the collector handles all three.

1. `ros2:rclcpp_publish` carries only the `message` pointer, without `publisher_handle`, so a publication could only be attributed to the process. `config.yaml` enables `ros2:rcl_publish`, which carries both, and the collector uses `rclcpp_publish` only in a session where `rcl_publish` never appears, so a publication is never counted twice.
2. `ros2:rclcpp_subscription_callback_added` names its subscription field `subscription` instead of `subscription_handle`. The collector accepts both.
3. A subscription has two pointers: the `rcl` handle in `rcl_subscription_init` and the `rclcpp` pointer in `rclcpp_subscription_callback_added`. `config.yaml` enables `ros2:rclcpp_subscription_init`, which carries both, so the callback of a subscription is linked to its node.

## Comparing the systems

Rows from different systems are not comparable column by column: the graphs, the processes that host the nodes, the machines and their load differ. Every recording carries in its provenance a compatibility fingerprint over host, processor, cores, memory, virtualisation, simulator, ROS distribution, middleware and window length (written by the robot scripts in `analysis/robot/`); compare recordings only within one fingerprint.
