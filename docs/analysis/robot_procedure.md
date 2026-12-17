# Data collection procedure: from an empty container to sessions A, B, C, D, E

This page is the simulation procedure of July 2026. The current procedure is [Recording a block](recording_a_block.md).

Complete procedure, verified in the field on a simulated TIAGo Pro with Ignition Gazebo Fortress. Every command in here was actually run.

It covers two environments:

* **simulation**, where the container has to be prepared (no tracing, no collector);
* **physical robot**, which has to be prepared too: do not assume tracing is active, and there is a system limit to raise that you never hit in simulation. All of it is in section 8.

---

## 0. The line that decides everything

Your container start script **must** have `--shm-size=2g`.

```bash
opts=(
    --network host
    --name "$NAME" --rm -it
    --shm-size=2g                 # <-- WITHOUT THIS YOU RECORD NOTHING USEFUL
    -e LOCAL_USER_ID="$(id -u)" -e LOCAL_GROUP_ID="$(id -g)" -e LOCAL_GROUP_NAME="$(id -gn)"
    -e IGN_PARTITION="tiago-pro-gz-$$"
    -e ROS_LOCALHOST_ONLY=1
)
```

**Why.** LTTng allocates one ring buffer **per core**. With the collector configuration (4 MB x 8 = 32 MB per core), a 32-core machine needs 1 GB, while the Docker default for `/dev/shm` is 64 MB. The allocation fails **without any error**: the session is created, every `lttng` command answers ok, the applications register, but only the `metadata` file is written and no data stream at all.

Bisection done in the field, with a minimal UST application in C:

| flag | events captured |
|---|---|
| none (original script) | **0** |
| `--security-opt seccomp=unconfined` | **0** |
| `--ipc=host --shm-size=2g` | 158 |
| **`--shm-size=2g` alone** | **158** |

It is not seccomp, it is not ipc, it is not the capabilities. Only the shm. It is also why it seemed to work on the laptop: fewer cores, less memory needed.

Check inside the container, before anything else:

```bash
df -h /dev/shm      # must say 2.0G, not 64M
```

---

## 0.1 The other line that decides everything: always `-u user`

**Always** enter the container like this:

```bash
docker exec -it -u user tiago-pro-gz bash
```

Without `-u user` you enter as **root**, and root leaves files around that then block `user`.

**The concrete case.** A single launch as root is enough to leave `/tmp/ros2-control-controller-spawner.lock` owned by root. On the next launch as `user`, every spawner dies like this:

```
PermissionError: [Errno 13] Permission denied: '/tmp/ros2-control-controller-spawner.lock'
UnboundLocalError: local variable 'node' referenced before assignment
```

and in cascade `play_motion2` says `There are no active JointTrajectory controllers available`, `tuck_arm` fails, and no controller is loaded. It looks as if "Gazebo wants root". It does not: it is a file with the wrong owner.

**The second case, more insidious.** The socket a UST application registers to depends on **who launches the application**, not on who launches the sessiond:

| who launches the process | socket looked for |
|---|---|
| `user` | `/home/<user>/.lttng/lttng-ust-sock-8` |
| `root` | `/var/run/lttng/lttng-ust-sock-8` |

If the sessiond runs as root but you launch the simulation as `user`, the socket the nodes look for does not exist, nobody registers, and you end up with an active LTTng session and **zero events delivered, without a single error message**. This is also why `ls ~/.lttng/lttng-ust-sock-8` as root says "No such file": root's socket is elsewhere, it is not a fault.

Rule: **sessiond, relayd, simulation, collector and injection nodes all run as the same user**, and that user is `user`.

If you entered as root by mistake, clean up before going back to `user`:

```bash
docker exec -u root tiago-pro-gz bash -c \
    'rm -rf /root/.lttng /var/run/lttng /tmp/ros2-control-controller-spawner.lock'
```

Check that there is only one sessiond and that it is yours:

```bash
ps -o pid,user,cmd -C lttng-sessiond    # a single line, user 'user'
```

---

## 1. Preparing the container (once)

Skip this section on the physical robot, where `deployed_ws` already does everything.

### 1.1 Tracing stack

The PAL image has neither LTTng nor babeltrace2.

```bash
sudo apt-get update -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
    lttng-tools liblttng-ust-dev babeltrace2 python3-bt2
```

### 1.2 Rebuilding tracetools with tracing enabled

The image ships `tracetools` built **without** tracing. This is the cause of the 37 sessions of July 2026 with `total_events_processed = 0`.

```bash
mkdir -p ~/tracing_ws/src && cd ~/tracing_ws/src
git clone -q --depth 1 -b humble https://github.com/ros2/ros2_tracing.git

cd ~/tracing_ws && source /opt/ros/humble/setup.bash
colcon build --packages-select tracetools tracetools_trace tracetools_launch \
    --cmake-args -DTRACETOOLS_TRACING_ENABLED=ON
```

> The command in `TRACING_SETUP_TIAGO.md` had `--allow-overriding` **after** `--cmake-args`: everything that follows `--cmake-args` goes to CMake, which answers `Unknown argument` and the build fails. The flag is unnecessary anyway, so it is not here.

Check that the build really found LTTng, otherwise you get a library that says "enabled" but does not trace:

```bash
grep -r TRACETOOLS_LTTNG_ENABLED ~/tracing_ws/install/tracetools/include/
#   must print:  #define TRACETOOLS_LTTNG_ENABLED
ldd ~/tracing_ws/install/tracetools/lib/libtracetools.so | grep lttng
#   liblttng-ust.so.1 and friends must appear
```

### 1.3 Replacing the system library

Sourcing the overlay is not enough: `ign gazebo`, which hosts `gz_ros2_control` and therefore **all the controllers**, loads the system library through a path that does not inherit `LD_LIBRARY_PATH`. Verified by reading `/proc/<pid>/maps`.

```bash
sudo cp -a /opt/ros/humble/lib/libtracetools.so /opt/ros/humble/lib/libtracetools.so.orig
sudo cp -a ~/tracing_ws/install/tracetools/lib/libtracetools.so /opt/ros/humble/lib/libtracetools.so

source /opt/ros/humble/setup.bash && ros2 run tracetools status
#   MUST say: Tracing enabled
```

To go back: `sudo cp -a /opt/ros/humble/lib/libtracetools.so.orig /opt/ros/humble/lib/libtracetools.so`

### 1.4 Bringing the repositories into the container

The container has its own filesystem: what you see in your home **does not exist inside** unless it is mounted. First look at what is already there, **outside** the container:

```bash
docker inspect tiago-pro-gz --format '{{range .Mounts}}{{.Source}} -> {{.Destination}}{{"\n"}}{{end}}'
```

**Case A, there is already a mount.** On the laptop used for the simulation the `exchange` folder is mounted, so the repository is already there and nothing needs copying. These are the paths of its two parts:

```bash
export REPO_DIR=/home/<user>/exchange/no_ros2_code/auscult/analysis
export COLLECTOR_DIR=/home/<user>/exchange/no_ros2_code/auscult/collector
```

Cross-check that the copy is the version you mean to run:

```bash
git -C $REPO_DIR describe --tags        # v1.0.3, or a later version
```

The mount has a practical advantage: the traces the collector writes land directly on the host, without `docker cp`.

**Case B, no mount.** Copy the repository inside. From your PC, **outside** the container, replacing the source path with yours:

```bash
cd ~/Documents   # on the desktop; on the laptop it is ~/exchange/no_ros2_code
tar --exclude='.git' --exclude='traces' --exclude='*.zip' --exclude='aws' --exclude='.venv' \
    -cf - auscult | docker exec -i -u user tiago-pro-gz tar -C /home/user -xf -
```

```bash
export REPO_DIR=/home/<user>/auscult/analysis
export COLLECTOR_DIR=/home/<user>/auscult/collector
```

If the source folder has a name other than `auscult`, rename it on the fly while copying by adding `--transform='s|^old_name|auscult|'`.

Here the collector is not installed: the scripts put `collector/src` on `PYTHONPATH` themselves and run it with the system `python3`. Installing it with pip into the system Python of this image failed on a conflict of its build backend over `typing-extensions`, and is not needed. [`collector/README.md`](https://github.com/collab-uniba/auscult/blob/v1.0.3/collector/README.md#install-two-ways-and-which-one-fits-where) gives the two ways to run the collector and which one fits where. The analysis code that the scripts start on the robot (the injectors) needs the packages of `analysis/robot/requirements-robot.txt` in that `python3`; on Ubuntu 22.04 they come from apt, as that file says.

**Set them once and for all.** You open several shells in the container, and retyping the `source` and `export` lines every time is the same as forgetting them. Inside the container, as `user`, with the two paths of your case (here case A):

```bash
cat >> ~/.bashrc <<'EOF'
source /opt/ros/humble/setup.bash
source /opt/tiago_pro_gz_ws/install/setup.bash
[ -f ~/inj_ws/install/setup.bash ] && source ~/inj_ws/install/setup.bash
export REPO_DIR=/home/<user>/exchange/no_ros2_code/auscult/analysis
export COLLECTOR_DIR=/home/<user>/exchange/no_ros2_code/auscult/collector
EOF
```

### 1.5 Building the two C++ packages

```bash
mkdir -p ~/inj_ws/src && cd ~/inj_ws/src
cp -r $REPO_DIR/robot/degrading_node_cpp .
cp -r $REPO_DIR/robot/hri_inference_cpp .
cd ~/inj_ws && source /opt/ros/humble/setup.bash
colcon build --packages-select degrading_node_cpp hri_inference_cpp
```

Build **as `user`**. If you do it as root it ends up in `/root/inj_ws`, which `user` cannot see, and then `source ~/inj_ws/install/setup.bash` finds nothing without telling you. Check:

```bash
ls ~/inj_ws/install/     # degrading_node_cpp and hri_inference_cpp must be there
```

**Why C++.** The tracepoints `ros2:callback_start` and `ros2:callback_end` are emitted by the rclcpp executor. An rclpy node does not go through it. Measured with the same workload:

| column | Python node | C++ node |
|---|---|---|
| `cb_count` | 0/7 rows | 7/7 |
| `cb_mean_us` | 0/7 | 7/7 |
| `cb_p95_us` | 0/7 | 7/7 |
| `cb_cpu_share` | 0/7 | 7/7 |
| `pub_count` | 7/7 | 7/7 |
| `cpu_pct_mean`, `rss_mb_mean`, `num_threads_mean` | 7/7 | 7/7 |

The C++ is only the shell. **Inference stays in Python**, in `robot/hri_inference_backend.py`, which is the file to change if you want to change the model. The C++ imports it and calls it, and must not be touched.

### 1.6 Freezing the prepared container (important)

The start script uses `--rm`: when you stop the container it disappears, and all of section 1 would have to be redone every time. That is a quarter of an hour at every restart.

After finishing steps 1.1 to 1.5, **from your PC, outside the container**:

```bash
docker commit tiago-pro-gz tiago-pro-gz-prepared:latest
docker images tiago-pro-gz-prepared     # check that it is there
```

From then on, change the image in your start script:

```bash
IMAGE="tiago-pro-gz-prepared:latest"    # instead of tiago-pro-gz-sim:alum-25.01
```

The container restarts already prepared: LTTng installed, tracetools with tracing, repositories and C++ packages built. Commit again only when you change something in the code.

If you prefer not to freeze anything, the alternative is to remove `--rm` from the script and reuse the same container with `docker start -ai tiago-pro-gz`.

---

## 2. Starting up, in the right order

All the terminals in this section are opened with `docker exec -it -u user tiago-pro-gz bash`. Never root, for the reasons in section 0.1.

The order is not a detail. UST applications register with the sessiond **when the process starts**. If you start the simulation and then restart the sessiond, the nodes lose their registration and you stay at zero events. Worse: if you delete `~/.lttng` while the sessiond is alive, the `lttng-ust-sock-8` socket is not recreated and nobody registers any more.

### Terminal 1: LTTng daemons, BEFORE everything

```bash
pkill -9 lttng-consumerd 2>/dev/null; pkill -9 lttng-relayd 2>/dev/null; pkill -9 lttng-sessiond 2>/dev/null
sleep 2
rm -rf ~/.lttng /dev/shm/lttng-ust-wait*
sleep 1
lttng-sessiond --daemonize; sleep 2
lttng-relayd -d; sleep 2

ls -l ~/.lttng/lttng-ust-sock-8   # MUST exist and belong to 'user'
```

It must print something like `srw-rw-rw- 1 user user ... /home/<user>/.lttng/lttng-ust-sock-8`. If it says "No such file", you are almost always running as root: see section 0.1.

A `rm: cannot remove '/dev/shm/lttng-ust-wait-8-0': Operation not permitted` is harmless: it is a file left by another user, and LTTng creates its own.

### Terminal 2: simulation

```bash
ros2 launch tiago_pro_gazebo tiago_pro_gazebo.launch.py \
    gazebo_version:=gazebo world_name:=empty gzclient:=False
```

`gazebo_version:=gazebo` is the new Gazebo (Ignition Fortress). With `classic` you would get Gazebo Classic 11, which is the one of the 199 historical datasets: the two **are not comparable**, and the provenance fingerprint flags it.

`gzclient:=False` turns off the graphical window, and must stay that way. The GUI adds rendering, threads and traffic that end up in the telemetry: a baseline collected with the window open is not comparable with one collected without it. If you need to watch it once, the container has to be recreated with `-e DISPLAY=$DISPLAY -v /tmp/.X11-unix:/tmp/.X11-unix` plus `xhost +local:docker` on the host, and then `gzclient:=True`. Never during a collection.

Wait about 3 minutes and check that the controllers are all active:

```bash
ros2 control list_controllers
```

In the launch log you must see lines `Configured and activated <name>_controller` for `head`, `torso`, `gripper_left`, `gripper_right` and `joint_state_broadcaster`, and at the end `Arm tucked`. If instead you see spawner tracebacks, you are in the root lock case: section 0.1.

Two noises to ignore, both harmless:

* `twist_relay` dying and restarting several times with `RuntimeError: Wrong input topic: /mobile_base_controller/cmd_vel`. It is a startup race: it looks for the topic before the controller exists. It stops by itself when `mobile_base_controller` becomes active.
* `libEGL warning: egl: failed to create dri2 screen` and `Unsupported pixel format [8]`. They come from headless rendering without a GPU and do not affect physics or controllers.

---

## 3. Plan 0: can we record?

`session0_collector_check.sh` is not part of this repository: the authors keep it, under its old path `experiments/realistic_anomalies/session0_collector_check.sh`. Run it from a checkout of that tag.

```bash
# Terminal 3
source /opt/ros/humble/setup.bash
source /opt/tiago_pro_gz_ws/install/setup.bash
source ~/inj_ws/install/setup.bash
cd $REPO_DIR                       # see 1.4 for the right value

bash experiments/realistic_anomalies/session0_collector_check.sh
```

It must end with **PIANO 0 OK**. It does a real smoke run and checks the three numbers that nobody had looked at in July:

* `total_events_processed > 0`
* `clock_offset_ns == 0` (the signature of the calibration done on the first event)
* rows with `cb_count > 0`

If it exits with code 1, **do not record**: it tells you exactly what is missing.

Two warnings the script prints that are **not blocking** in our setup:

* `utente NON nel gruppo 'tracing'` (user not in the `tracing` group). It only matters if you use the system sessiond. We start our own as `user`, so it is not needed.
* `lttng-sessiond di sistema ABILITATO` (system lttng-sessiond enabled). Worth checking, because two sessiond at once are another way to end up with zero events. Check with `ps -o pid,user,cmd -C lttng-sessiond`: a single line must come out, user `user`. If two come out, kill everything and redo the terminal 1 sequence.

The real blocker is `collector non trovato in ...` (collector not found in ...): it means that `COLLECTOR_DIR` points to a path that does not exist. Reread 1.4.

---

## 4. The sessions

Same environment as terminal 3, with `REPO_DIR` and `COLLECTOR_DIR` already set as in 1.4.

| command | duration | what it does |
|---|---|---|
| `bash robot/run_session.sh A` | 130 min | clean idle |
| `bash robot/run_session.sh B` | 60 min | safe motion, 5 regimes |
| `bash robot/run_session.sh C` | 75 min | HRI with inference, 2 regimes |
| `bash robot/run_session.sh D` | 130 min | like A, another session |
| `bash robot/run_creep_battery.sh` | ~9 h | the creep battery |

Dry run, without commanding the robot:

```bash
bash robot/run_session.sh B --dry-run
```

**If you are short of time, start with B.** It lasts an hour, moves the robot and tells you straight away whether the chain holds. A is the longest and the least interesting to watch while it runs, but it is the one actually needed for calibration.

### What each one does

**A, idle 130 min.** Three things at once: it is the calibration set (780 windows against the 61 of all previous campaigns together), it is the validation beyond 120 minutes of the LTTng ring buffer that six documents had been asking for since 2026-05-03, and it is the measurement of the false alarm rate on nominal telemetry. The phases follow the real timings of the Step detector: 25 minutes for a series to reach `n_min_samples=150`, then 40 of grace, then strict. Below 70 minutes the Step detector never enters strict, which is why a 15 minute session is useless.

**B, safe motion 60 min.** Twelve phases of 5 minutes, five regimes, each visited at least twice, because the Slow Drift detector admits a regime only if it is stable (30 windows) and recurrent (2 episodes). Never the base, never the arms. Positions are clamped to the limits read from the URDF at runtime.

**C, HRI 75 min.** Two regimes (`hri_watch` still, `hri_track` with the head following), three episodes each. The difference between the two is not the level of a metric but the **correlation** between perception load and motion: it is the case the Broken Correlation detector exists for. On the physical robot it is better to use PAL's real ros4hri stack instead of our node, and to note it in the manifest.

**D.** Same as A but on another session. It is the cross-session check, that is the most important open question: with intra-session calibration localisation scores 12/14 and 20/20, with the cross-session protocol it drops to PA-F1 0.278-0.690 and points to the wrong node in 4 runs out of 6.

**E, the creep battery.** See section 6.

---

## 5. What to watch

### While it runs

```bash
tail -f <RUN_DIR>/collector.log | grep trace_heartbeat
```

The rate must stay stable. If it drops towards zero, the buffer or the relay has died: stop and start again, do not keep recording.

Also keep an eye on `active_callbacks` in the heartbeat: if it keeps growing without stopping, there are `callback_start` events without the matching `end`, that is memory going up.

### At the end

```bash
python3 -m json.tool <RUN_DIR>/manifest.json | head -40
```

The fields that matter:

* `usable: true`
* `callback_channel_alive: true`
* `data.rows_with_cb_count > 0`
* `compatibility_fingerprint`

### The fingerprint

It is a 12 character hash over: hostname, CPU model, number of cores, RAM, virtualisation, simulator type and version, ROS distro, RMW, `window_seconds`. **Two sessions with different fingerprints are not comparable.**

It is needed because the repository silently mixes 199 Gazebo Classic sessions taken on the simulation laptop (kernel 6.17, Python 3.10) and Ignition sessions taken on an entirely different machine. To compare two of them:

```bash
python3 robot/capture_provenance.py --compare A/provenance_pre.json B/provenance_pre.json
```

---

## 6. The creep battery

```bash
bash robot/run_creep_battery.sh --list   # list of conditions
bash robot/run_creep_battery.sh          # all of them, ~9 hours
bash robot/run_creep_battery.sh ramp_fast  # a single one
SMOKE=1 bash robot/run_creep_battery.sh    # 3 minute test
```

**What creep is.** A node that absorbs +2% CPU per minute: after an hour it is at 50% and the robot is compromised, but at no single instant has anything happened. With 10 s windows, +2%/min is **+0.33% per window**, below any threshold. The Step detector does not see it because it compares against a band. The Broken Correlation detector does not see it because it judges one window at a time. Only something that accumulates evidence against a **frozen** reference sees it, which is the reason the Slow Drift detector exists. It is also the case where fine-tuning is dangerous: if the model retrains during the climb, it learns the ramp as normal and the fault becomes invisible for ever.

The five conditions:

| condition | duration | what it answers |
|---|---|---|
| `ramp_fast` | 100 min | +2%/min: the canonical case of the project |
| `ramp_slow` | 160 min | +0.5%/min: is there a limit below which you no longer see it? |
| `mem_leak` | 100 min | +5 MB/s: does it hold only for CPU or in general? |
| `ramp_short` | 60 min | interrupted degradation: how much evidence is needed? |
| `control` | 100 min | **no fault**: false alarms at equal duration |

The control run is not an extra: without it, a method that fires on creep but also fires on clean data would look as if it worked.

The ground truth is computed automatically: every `manifest.json` has a `ground_truth` block with the anomalous windows and the string ready for the labeller:

```bash
python3 -m ros2_anomaly.evaluation.labeller --gating <run>/gating.csv \
    --window-size-s 10.0 --anomaly-time-range <labeller_time_range>
```

---

## 6bis. Probe and duration protocol, in force since 2026-08-12

On 2026-08-11 it was found that in the correlation runs the probe was always born exactly 30 windows before the onset and died with the end of the fault: the derived columns `d30_*` were born and died in sync with the label, and their mere presence was worth VUS-PR 1.0 without looking at any value. The protocol below removes that oracle and applies to the five `corr_*` types and to `cpu_creep`.

**Desynchronisation.** The probe warm-up is a minimum of 400 s plus a random jitter per run, uniform between 0 and 200 s. The jitter seed ends up in `injector.log` and in `anomaly_log.json` (field `protocollo`), and can be reproduced with `--jitter-seed`. The keys are in the fault targets YAML (`configs/faults/tiago_pro.yaml`, `configs/faults/tiago.yaml`: `node_baseline_seconds`, `baseline_jitter_max_seconds`), with the reason in a comment.

**Survival.** The probe no longer dies at the end of the degradation: it stays alive in baseline behaviour (`--post-s` of the C++ node, key `post_run_seconds` in the YAML) and `run_block.sh` turns it off only after the recording has stopped. This needs the rebuilt `degrading_node` binary: the preflight of `robot/run_block.sh` and `robot/sim_session.sh` rejects the old one.

**Birth at the start of the recording.** The check of block 15 showed that jitter and survival are not enough: the probe was still born 400-600 s before the onset and its lifetime covered an interval correlated with the label (check (c) FAIL, presence model with VUS-PR 0.606-0.895 against null 0.373-0.693). Since 2026-08-13, in the runs of the probe family, `run_block.sh` no longer sleeps the `PRE_MIN` clean minutes before the injector: it launches it immediately, passing `--anticipo-s` equal to the clean seconds, which are added to the probe warm-up. The probe is thus born with the recording (within a few seconds) and its presence carries no information about the label; the onset stays where it was (clean + 400-600 s + jitter from the start) and the distances of check (a) stay wide. For all other types, and for anyone who does not pass `--anticipo-s`, the behaviour is identical to before.

**Durations.** `duration_seconds` of the five corr types goes from 60 to 300: with 60 s the labelled segment is 7 windows, and no sequential method was measured to accumulate evidence in 7 windows (0/25).

**Baptism.** Every probe (the SEVEN of `accendi_sonde`: the six corr ones, `corr_sink` included, plus `creep_probe` since 2026-08-13) must live in the `00_baseline` for at least 75 windows: 30 of `d30` latency plus 45 of minimum support per column in the reference. With 10 s windows that is 12.5 minutes: `BASELINE_MIN=15` is the practical minimum, and `run_block.sh` rejects `SONDE=1` with a shorter baseline. The creep probe was missing (verdict (b) of block 15: `/creep_probe` absent from every reference, hence P1 and P2 on creep without a band): its clean instance is the `ramp` mode with `--degrade-s 0`, default heartbeat (5 Hz, as in the real run) and the same node name `creep_probe`.

**Cost in time, to account for when planning the session.** The corr injection goes from 360 s to 700..900 s (400 + jitter 0..200 + 300), the creep from 1800 to 1800..2000. The 2026-08-13 anticipation does NOT change these figures nor the duration of the runs: the injector process lives `PRE_MIN` minutes longer, but those minutes used to be the clean sleep, and onset and stop fall where they fell. With the robot defaults (`PRE_MIN=4`, `POST_MIN=4`, 60 s pause, 15 min baseline) the block of the six new anomalies goes from about 2 hours to about 2 hours 47 in the average case and 2 hours 57 in the worst case, plus the collector stops: the 3 hour ceiling is at risk, and the proposed countermeasure is in the runbook. In simulation (`robot/sim_session.sh 1`, `POST_MIN=2`) the block alone reaches about 165 minutes in the worst case.

**Check.** After building the dataset on the server, run the checker: it must give PASS on data collected with the new protocol and FAIL on old data.

```bash
.venv/bin/python3 -m ros2_anomaly.data.check_protocol --dataset experiments/dataset
```

---

## 7. If something goes wrong

| symptom | cause | remedy |
|---|---|---|
| `total_events_processed = 0` | `/dev/shm` at 64 MB | `--shm-size=2g` |
| same, with shm already large | tracetools without tracing | sections 1.2 and 1.3 |
| same, with tracing active | sessiond restarted after the nodes | section 2, in order |
| same, everything in order | sessiond as root, nodes as `user` | section 0.1: same user for everything |
| `lttng-ust-sock-8` missing | `~/.lttng` deleted with the sessiond alive | stop the daemons, clean up, restart |
| same, but you are root | root's socket is in `/var/run/lttng/` | not a fault: re-enter as `user` |
| two `lttng-sessiond` in `ps` | system sessiond plus yours | kill everything, restart from terminal 1 |
| `Permission denied: /tmp/ros2-control-controller-spawner.lock` | the file belongs to root from an earlier launch | `rm -f` that file as root, then relaunch as `user` |
| `no active JointTrajectory controllers` | consequence of the lock above | same thing |
| `cb_*` at zero only on some nodes | those nodes are rclpy | normal: use the C++ nodes |
| `~/inj_ws/install` empty | built as root in `/root/inj_ws` | rebuild as `user`, section 1.5 |
| `collector non trovato in ...` | wrong `COLLECTOR_DIR` | section 1.4 |
| preflight fails on the controllers | different names on this robot | set `optional: true` or `requires:` |
| the collector does not stop | `/proc` scan in progress | wait up to 2 min, do not `kill -9` |
| `twist_relay` dies and restarts | startup race | ignore it, it settles by itself |
| `libEGL warning`, `Unsupported pixel format` | headless rendering without a GPU | ignore it |

Decisive diagnosis, separates "LTTng problem" from "ROS problem":

```bash
lttng create diag --output=/tmp/diag
lttng enable-event -u -a -s diag        # ALL userspace tracepoints
lttng start diag; sleep 15; lttng stop diag
babeltrace2 /tmp/diag | wc -l
lttng destroy diag
```

With `-a` the statedump events are included, which fire at session start for every registered application. If even those are zero, the problem is in LTTng or in the environment, not in ROS nor in tracetools.

---

## 8. The physical robot

Procedure verified on the TIAGo Pro. **Do not assume tracing is already active**: the sessions of 2026-04-02 with 1.7 million events were on another machine, and on this robot `ros2 run tracetools status` answered `Tracing disabled`. Every robot has to be prepared once.

### 8.1 The rule that comes before everything: `init-pal-env`

In **every** terminal on the robot, first line:

```bash
source /usr/bin/init-pal-env
```

It has nothing to do with tracing: it is what sets `ROS_DOMAIN_ID`, `RMW_IMPLEMENTATION`, the overlays and the PATHs. Without it, `ros2 node list` answers `0` even with 180 active nodes and a perfectly working robot. It is needed for the collector, for the orchestrator, for any `ros2` command.

Check whether the login already does it by itself: `echo $ROS_DOMAIN_ID` must print a number (2 on this robot).

**Never source `/opt/pal/<distro>/setup.bash` by hand.** It replaces part of the environment without rebuilding it, and the symptom is exactly `ros2 node list` at zero plus `PackageNotFoundError: ros2cli`. It looks like a broken robot and it is not.

### 8.2 If `tracetools status` says "Tracing disabled"

`tracetools` has to be built with tracing inside `~/deployed_ws`, which is PAL's official mechanism: `init-pal-env` sources it at every boot in place of the system one, without modifying any system file. The full procedure is in [Tracing on a TIAGo Pro](../collector/TRACING_SETUP_TIAGO.md), in the documentation of the collector; here are the three points that waste time.

**`colcon` may be missing.** The robot image is the production one. Check first: `which colcon && python3 -c "import colcon_ros"`. If it is missing, `sudo apt install -y python3-colcon-common-extensions python3-colcon-ros`. Without `colcon-ros`, colcon runs but sees no ROS package.

**`--base-paths` is mandatory.** Even when launched from `~/deployed_ws`, colcon does not look into `src/`: `colcon list` prints an empty line and the build answers `ignoring unknown package 'tracetools'` with `Summary: 0 packages finished`. It looks like a naming problem and it is not. The right command:

```bash
colcon build --base-paths ~/deployed_ws/src \
    --packages-select tracetools tracetools_trace tracetools_launch \
    --cmake-args -DTRACETOOLS_TRACING_ENABLED=ON
```

**The line to look for in the output is `LTTng found: tracing enabled`.** The warning `Manually-specified variables were not used: TRACETOOLS_TRACING_ENABLED` is harmless (that variable no longer exists in this version; tracing turns on by itself if CMake finds LTTng), and the warning about overriding the `tracetools` already present in `/opt/ros/humble` is the very point of the operation.

Then the wrapper, which must **not** be a symlink and must **not** also source PAL by hand (`init-pal-env` already does that):

```bash
cat > ~/deployed_ws/setup.bash << 'EOF'
source /home/<user>/deployed_ws/install/setup.bash
EOF
sudo reboot
```

The reboot is needed for three reasons together: the `tracing` group applies at login, the nodes must restart with the new tracetools, and `pal_startup` reads `deployed_ws` only at startup.

Check after the reboot, in a new shell and without sourcing anything by hand:

```bash
groups | grep tracing
ros2 node list | wc -l      # about 180 on TIAGo Pro
ros2 run tracetools status  # Tracing enabled
```

The login banner must say `Using packages and overlays in /home/<user>/deployed_ws`.

**Way out**, if something goes wrong: `rm -rf ~/deployed_ws` and `sudo systemctl restart pal_startup` bring the robot back exactly as it was. No system file has been touched.

### 8.3 `ulimit -n`, the line that decides everything on the robot

**With more than a hundred or so nodes, `lttng-sessiond` runs out of file descriptors and stops registering applications, without any error.** On the TIAGo Pro (180 nodes) this burned two hours on 2026-07-28.

```bash
ulimit -n 65536
echo 'ulimit -n 65536' >> ~/.bashrc
```

It is needed in the shell that launches the daemons **and** in the one that launches the collector.

The symptom is misleading because everything looks fine: `lttng create` and `lttng start` answer ok, `ros2 run tracetools status` says `Tracing enabled`, but the socket `~/.lttng/lttng-ust-sock-8` is not created and the collector captures zero events. The error only shows if you launch `lttng-sessiond` **without** `--daemonize`: `Too many open files` and `Health error occurred in thread_application_registration`.

Before and after, on the same robot: 2 registered applications and zero `ros2:` events, against **114 applications and 6.9 million events in 20 seconds**.

It is not a problem in simulation (about ten nodes) nor on the robot traced in April (51-72 nodes). It appears beyond a hundred.

### 8.4 Before recording

`/dev/shm` on the robot is half the RAM, so the problem that blocks the container does not arise. Check `nproc` and `df -h /dev/shm` anyway.

LTTng daemons as user `pal`, never as root, and **never with `kill -9`**: brutal killing leaves locks and shared memory around.

```bash
ulimit -n 65536
pkill lttng-consumerd; pkill lttng-relayd; pkill lttng-sessiond
sleep 3
rm -rf ~/.lttng
sleep 1
lttng-sessiond --daemonize; sleep 5
ls -l ~/.lttng/lttng-ust-sock-8
lttng-relayd -d; sleep 2
```

Do not delete `/dev/shm/lttng-ust-wait-*`: the user's file has the uid as suffix, and removing it while applications are waiting on it leaves them silent for ever.

Then **restart the nodes**, because UST applications register only at birth:

```bash
sudo systemctl restart pal_startup
sleep 120
```

And check that they really registered, before committing hours of collection:

```bash
lttng create diag --output=/tmp/diag
lttng enable-event -u -a -s diag
lttng start diag; sleep 20; lttng stop diag
babeltrace2 /tmp/diag | grep -c procname     # ~100, not 2
babeltrace2 /tmp/diag | grep -cE "ros2:"     # millions, not zero
lttng destroy diag
```

Then the quick check, which lasts 8 minutes and **does not move the robot** (it only starts the collector, which is a pure observer with no publisher):

```bash
export REPO_DIR=~/exchange/no_ros/auscult/analysis
export COLLECTOR_DIR=~/exchange/no_ros/auscult/collector
cd $REPO_DIR && bash robot/verify_collector.sh
```

It also serves to measure `max_windows_pending` on the robot, which is the number used to tune `drain_timeout_seconds`: with 180 nodes the consumer delay differs from the one in simulation.

With 180 nodes the collector's initial discovery takes about two minutes: at the beginning the activity looks low, that is normal, do not interrupt.

### 8.5 What changes compared with simulation

**Controller names depend on the robot and must be checked.** On the TIAGo Pro there are `gripper_left_controller` and `gripper_right_controller`, as in simulation. On the robot traced in April there was a single `gripper_controller` instead. The scenarios adapt by themselves with `optional:` and `requires:`, and the preflight lists what it skipped, but check first with `ros2 control list_controllers`.

**For session C use PAL's real ros4hri stack**, not our node: `/humans/faces/tracked`, `/humans/bodies/tracked`, `/humans/persons/tracked`, `/humans/voices/tracked` are already there. It is the real load, and it is the most interesting data of the campaign. Note in the manifest which of the two you used: it changes the regime, and so it changes what the Slow Drift detector has to learn.

**Safety, which does not exist in simulation.** A moves nothing and is the one to start from. B really moves: the torso has **20 cm** of travel, the head ±0.5 rad of pan and ±0.25 of tilt, the gripper opens and closes. You need free space above and around, and someone with a hand on the stop for the whole hour. Base and arms are never commanded, and positions are clamped to the limits read from the URDF at runtime. **The creep battery must not be launched on the robot** without discussing it first: it saturates the CPU of the control PC and can disturb the control loops.

**Check the emergency stop before every session with motion.** On 2026-07-28 the battery of the emergency stop button ran flat in the middle of session B: the robot went into safety and disengaged the actuators, so from that moment the motion phases no longer moved anything. The collector keeps recording normally and **nothing in the log signals the problem**: you end up with an hour of trace labelled "motion" that is actually idle, which is worse than not having it.

Two minutes before launching:

```bash
ros2 topic echo /power/is_emergency --once
ros2 topic echo /head_1_actuator/engage_state --once
```

And a real motion test, which is the only check that counts:

```bash
ros2 topic pub --once /head_controller/joint_trajectory trajectory_msgs/msg/JointTrajectory \
  '{joint_names: [head_1_joint, head_2_joint], points: [{positions: [0.3, 0.0], time_from_start: {sec: 3}}]}'
```

If the head turns, put it back to `[0.0, 0.0]` and launch. If it does not turn, the robot is disarmed and the session would be wasted.

It is worth repeating it **halfway through the session** too, while watching the robot: it is the only way to notice a disarm while it happens.

**The April sessions have the old 29 column schema**, without `cb_cpu_share`, which is one of the 16 metrics thresholded by the Step detector: they cannot be used as a baseline against the current 35 column output.
