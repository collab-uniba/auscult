# Node-level fault injection for Phase 5

This page documents the stand-alone injectors of `ros2_anomaly/injection/` and how to call them. The fault catalogue recorded in the dataset of the paper, with the parameters, the ranges of the draws and the targets of every fault type, is on [The fault catalogue](fault_catalogue.md).

The injectors live in `ros2_anomaly/injection/` (formerly `experiments/realistic_anomalies/`); the shell injector `tf_publisher_drop.sh` lives in `robot/`.

5 realistic anomalies that simulate operational faults of specific ROS packages, in contrast with the 10 synthetic anomalies of Phase 3 (`anomaly_injector.py`) that use stress-ng / tc / kill on the whole system.

**Key difference**:

| Aspect | Synthetic (Phase 3) | Realistic (Phase 5) |
|---------|----------------------|------------------------|
| Scope | System (the whole robot) | Single ROS node |
| Tool | stress-ng, tc, kill, ros2 topic pub | Python shadow process or ROS node |
| Impact | 50+ series spike at the same time | 5-10 series of the target node |
| Detection challenge | "See the spike" (trivial) | "Localise the node" (hard) |
| Paper story | "Detector detects system spikes" | "Detector localises the faulty node" |

---

## The 5 anomalies

| # | Name | File | What it simulates | Strategy |
|---|------|------|-------------|-----------|
| 1 | `hri_memory_leak` | `ros2_anomaly/injection/hri_memory_leak.py` | Memory leak in an HRI module (dialogue manager): RAM grows 50 MB/s up to 2 GB | Python shadow process renamed `hri_dialogue_node`, allocates progressively |
| 2 | `node_cpu_runaway` | `ros2_anomaly/injection/node_cpu_runaway.py` | A specific node in a busy loop: 1 core saturated for 60s | Shadow process renamed `perception_logic`, busy loop |
| 3 | `callback_slowdown` | `ros2_anomaly/injection/callback_slowdown.py` | ROS callbacks become 10× slower (blocking I/O introduced): 500ms per callback | Shadow ROS node that subscribes to a topic with a sleep in the callback |
| 4 | `tf_publisher_drop` | `robot/tf_publisher_drop.sh` | A non-critical tf publisher stopped for 30s: downstream nodes see stale data | kill -STOP / -CONT on an existing PID |
| 5 | `topic_subscriber_storm` | `ros2_anomaly/injection/topic_subscriber_storm.py` | A node subscribes dynamically to 200+ topics: DDS back-pressure | Shadow ROS node that subscribes to all topics |

---

## Programmatic use

### Import everything through the factory

```python
from ros2_anomaly.injection import inject, list_anomalies

print(list_anomalies())
# ['callback_slowdown', 'hri_memory_leak', 'node_cpu_runaway',
#  'topic_subscriber_storm', 'tf_publisher_drop (shell)']

# Inject a specific anomaly
stats = inject("hri_memory_leak", duration_s=90, target_gb=2.0)
print(stats["peak_gb_allocated"])
```

### Import single modules

```python
from ros2_anomaly.injection import hri_memory_leak

stats = hri_memory_leak.inject(
    duration_s=90, target_gb=2.0, growth_mb_per_s=50,
    process_name="hri_dialogue_node",
    log_file="/tmp/anomaly_log.json",
)
```

### `tf_publisher_drop` (shell, not Python)

```python
import subprocess
result = subprocess.run([
    "robot/tf_publisher_drop.sh",
    "arm_left_kinematics_publisher",
    "30",                              # seconds
    "/tmp/tf_drop.json",               # log file (optional)
])
```

---

## CLI use

Every script can be invoked directly:

```bash
# HRI memory leak
python3 ros2_anomaly/injection/hri_memory_leak.py \
    --duration-s 90 --target-gb 2.0 --growth-mb-per-s 50 \
    --process-name hri_dialogue_node \
    --log-file /tmp/hri_log.json

# CPU runaway
python3 ros2_anomaly/injection/node_cpu_runaway.py \
    --duration-s 60 --n-workers 1 \
    --process-name perception_logic

# Callback slowdown
python3 ros2_anomaly/injection/callback_slowdown.py \
    --duration-s 60 --slowdown-ms 500 \
    --target-topic /joint_states \
    --target-type sensor_msgs/msg/JointState

# tf publisher drop
bash robot/tf_publisher_drop.sh \
    arm_left_kinematics_publisher 30

# subscriber storm
python3 ros2_anomaly/injection/topic_subscriber_storm.py \
    --duration-s 60 --max-subs 200
```

## Integrated use with `anomaly_injector.py`

The Phase 3 master injector (`ros2_anomaly/injection/anomaly_injector.py`) has been extended to support the 5 node-level anomalies as well:

```bash
python3 ros2_anomaly/injection/anomaly_injector.py \
    --type hri_memory_leak \
    --log-file /tmp/anomaly.json \
    --targets-yaml configs/faults/tiago_pro.yaml
```

The parameters (process_name, duration_s, and so on) are loaded from `configs/faults/tiago_pro.yaml` (a dedicated section for each of the 5).

---

## Safety

### Built-in hard caps

| Anomaly | Cap | Rationale |
|----------|-----|-----------|
| `hri_memory_leak` | `target_gb` (default 2.0), abort if free RAM < `min_free_ram_mb` (default 200 MB) | Avoids a kernel OOM kill |
| `node_cpu_runaway` | `n_workers` capped at `n_cores - 1` | Leaves at least 1 core free for the system |
| `callback_slowdown` | `slowdown_ms` capped at 5000 (5 seconds) | Avoids extreme DDS backpressure |
| `tf_publisher_drop` | Hardcoded list of **critical publishers** (base_link, robot_state_publisher, and so on) → the script refuses to stop them | The robot does not end up in an unstable state |
| `topic_subscriber_storm` | `max_subs` capped at 500 | Avoids exhausting DDS resources |

### Automatic cleanup

All scripts trap SIGINT / SIGTERM (Python: signal handler, bash: `trap`):
- They release resources (RAM, worker processes, ROS nodes)
- `tf_publisher_drop.sh` guarantees SIGCONT to the target process even if interrupted

### Pre-Phase 5 tests

The tests in `tests/injection/test_realistic_anomalies.py` check that:
- The factory works (list, rejects unknown)
- hri_memory_leak completes a short run + aborts early on low RAM
- node_cpu_runaway completes a short run + caps n_workers
- tf_publisher_drop refuses critical publishers + missing targets
- All modules can be imported

10 green tests.

---

## Python dependency prerequisites

```bash
pip install setproctitle
```

(If missing, automatic fallback via libc `prctl()`: it works but is limited to 16 chars for `comm`.)

For `callback_slowdown` and `topic_subscriber_storm`: `rclpy` (ROS 2 Humble) is required.

For `tf_publisher_drop.sh`: bash, `pgrep`, `kill`, `bc`. No Python dependency.

---

## Methodological differences for the paper

### Phase 3 (synthetic): the limit of the benchmark

> "Detector detects CPU/RAM system spikes" (trivial, any detector does it).

The 10 anomalies use stress-ng / tc / kill, which affect the whole system. The signal is massive: 50-100 series spike at the same time. Detection is easy for any ensemble. It does not discriminate specific node contributions.

### Phase 5 (realistic): the real story

> "Detector localises the faulty node even when the impact is confined to 5-10 series out of 261 monitored."

The 5 node-level anomalies affect ONE process only. The signal is concentrated. The detector must **not only detect**, but also **identify which node** is causing the problem. This is the added value of our per-(series, window) `gating.csv` compared with the SotA methods, which produce only scalar flags.

### Updated paper story

> *"On a real TIAGo Pro robot, we evaluate node-level fault injection scenarios that mimic realistic operational failures: progressive memory leaks in the human-robot-interaction module, CPU runaway in perception logic, blocking I/O in callback handlers, transform publisher freezes, and topic subscription storms. Beyond detecting that 'something is wrong' (Phase 3 simulation result), the per-(node, metric) gating output of L1 enables localization of the offending node in N of 5 fault types (PA-F1 ≥ 0.7), even when the impact is confined to fewer than 10 affected series out of 261 monitored."*

---

## Related files

- `experiments/PHASE5_PLAN.md` (not published; the authors keep it): complete operational plan of Phase 5
- `ros2_anomaly/injection/anomaly_injector.py`: master injector (extends to the 5 new ones)
- `configs/faults/tiago_pro.yaml`: target config for the 5 anomalies
- `experiments/riunione/MEETING_RECAP_pre_phase5_1.md` (not published; the authors keep it): recap of the whole project

---

**Last update**: 2026-05-05.
