# Enabling LTTng tracing on a TIAGo Pro

This guide brings up the LTTng tracing of ROS 2 on a TIAGo Pro by PAL Robotics, as user `pal`, and explains how to undo every change. The robot scripts of this repository (`analysis/robot/`) prepare the robots and the simulation container and run the collector; this guide is what they assume has been done once on each robot.

> **Running in simulation instead?** The same instructions apply inside the PAL simulation image, but what the collector can attribute differs from the physical robot: see [`SIM_VS_REAL.md`](SIM_VS_REAL.md).


## Read this first: `ulimit -n`

**On a robot with more than about a hundred nodes, `lttng-sessiond` runs out of file descriptors and stops registering the applications, without any visible error.** This is what happens on a TIAGo Pro with 180 nodes.

```bash
ulimit -n 65536        # BEFORE starting lttng-sessiond, and before the collector
```

Every registered application costs the sessiond a pipe, an epoll and a socket. With the default limit (1024) the descriptors run out after a few dozen nodes, and at that point:

* the socket `~/.lttng/lttng-ust-sock-8` **is not created**, or disappears;
* the applications stay waiting and trace nothing;
* `lttng create`, `lttng start` and all the client commands answer **ok**, because the client socket works;
* `ros2 run tracetools status` says **Tracing enabled**, because it looks at the library, not at the daemon;
* the collector captures zero trace events.

The error exists but is visible **only when the sessiond runs in the foreground**:

```bash
lttng-sessiond      # without --daemonize
```

```
PERROR: epoll_create1: Too many open files
PERROR: lttng pipe: Too many open files
PERROR: accept: Too many open files
PERROR: Failed to open "wait" shared memory object: '/lttng-ust-wait-8-1000': Too many open files
Error: Health error occurred in thread_application_registration
```

With `ulimit -n 65536` before the start, on the same robot: **114 registered applications and 6.9 million events in 20 seconds**, against 2 applications and zero `ros2:` events with the default limit.

Make it permanent, because it applies to every terminal:

```bash
echo 'ulimit -n 65536' >> ~/.bashrc
```

It is needed in the shell that starts the sessiond **and** in the one that starts the collector: the collector opens many descriptors too.

It does not appear with a few dozen registered applications, as in simulation; it appears beyond about a hundred.


## The problem

ROS 2 nodes on the TIAGo Pro are launched by the PAL startup system (`pal_startup.service` calls `init-pal-env` which calls `pal_module_manager`). The system-installed `tracetools` package is compiled with tracing disabled. Without tracing, the collector captures only system metrics (CPU, RAM) but no callback or publish events.


## Two ways, and how to choose

**If `~/deployed_ws` is empty**, use `deployed_ws` (below). It is the clean way: no system file modified.

**If `~/deployed_ws` already contains packages**, as on the TIAGo Pro (`tiago_pro_bringup`, `collision_aware_joint_trajectory_wrapper`), **do NOT install `tracetools` into it with colcon**. That folder is already a colcon install prefix with its own `setup.bash`, and adding packages to it by hand breaks the sourcing chain: `init-pal-env` prints

```
not found: ".../deployed_ws/tracetools/share/tracetools/local_setup.bash"
```

and from there on the environment stays incomplete, to the point that `ros2 run demo_nodes_cpp talker` answers `Package not found`. The nodes start with an incomplete environment and do not trace.

On those robots go straight to replacing the system library:

```bash
# build in a neutral folder, without touching deployed_ws
source /opt/ros/humble/setup.bash
git clone https://github.com/ros2/ros2_tracing.git -b humble /tmp/tt_src/ros2_tracing
colcon build --base-paths /tmp/tt_src \
    --build-base /tmp/tt_build --install-base /tmp/tt_install \
    --packages-select tracetools \
    --cmake-args -DTRACETOOLS_TRACING_ENABLED=ON
# the output must contain: LTTng found: tracing enabled

sudo cp -a /opt/ros/humble/lib/libtracetools.so /opt/ros/humble/lib/libtracetools.so.orig
sudo cp -a /tmp/tt_install/tracetools/lib/libtracetools.so /opt/ros/humble/lib/libtracetools.so
sudo chown root:root /opt/ros/humble/lib/libtracetools.so
sudo systemctl restart pal_startup
```

Check that it is the right library: the original one weighs about 14 KB, the one with the tracepoints about 170 KB. If the sizes are equal you copied the wrong thing.

Going back in one line:

```bash
sudo cp -a /opt/ros/humble/lib/libtracetools.so.orig /opt/ros/humble/lib/libtracetools.so
sudo systemctl restart pal_startup
```

This way modifies a system file, unlike the `deployed_ws` way below. It is the same library, same version, with the tracepoints compiled in; with the LTTng session off the cost is one predicted branch per callback. On the robots with an already populated `deployed_ws` it is the only way that works without breaking the PAL overlay.


## The solution: deployed_ws

PAL provides an official mechanism for custom packages: the `deployed_ws/` directory in the home of the user `pal`. The `init-pal-env` script checks for it on every session:

```bash
if test -f /home/pal/deployed_ws/setup.bash; then
    source /home/pal/deployed_ws/setup.bash  # ← overlay custom
elif test -f /opt/pal/$PAL_DISTRO/setup.bash; then
    source /opt/pal/$PAL_DISTRO/setup.bash	# ← default PAL
fi
```

By compiling `tracetools` with tracing enabled inside `deployed_ws`, all nodes on the robot use it automatically on every session. No system files are modified.


## Installation (one time only)

### Step 1: install dependencies

```bash
sudo apt install lttng-tools liblttng-ust-dev babeltrace2 python3-bt2
pip3 install psutil pyyaml
```

`colcon` is needed too, and it may be missing from the production image of the robot. Check first, so you do not find out halfway through the procedure:

```bash
which colcon && python3 -c "import colcon_ros" && echo "colcon complete"
# if missing:
sudo apt install -y python3-colcon-common-extensions python3-colcon-ros
```

`colcon-ros` is the part that can read the `package.xml` files: without it, colcon runs but finds no ROS package.

### Step 2: configure permissions and services

The `pal` user must be in the `tracing` group (required by the LTTng consumer). The system sessiond (running as root) must be disabled because it conflicts with the user-level sessiond.

```bash
sudo usermod -aG tracing pal
sudo systemctl stop lttng-sessiond
sudo systemctl disable lttng-sessiond
```

Both changes are permanent and survive reboots. To undo: `sudo gpasswd -d pal tracing` and `sudo systemctl enable lttng-sessiond`.

### Step 3: compile tracetools in deployed_ws

```bash
mkdir -p ~/deployed_ws/src
cd ~/deployed_ws/src
git clone https://github.com/ros2/ros2_tracing.git -b humble

source /opt/pal/alum/setup.bash

cd ~/deployed_ws
colcon build --base-paths ~/deployed_ws/src \
    --packages-select tracetools tracetools_trace tracetools_launch \
    --cmake-args -DTRACETOOLS_TRACING_ENABLED=ON
```

> **`--base-paths` is not optional on the robot.** Without it, colcon does not look in `~/deployed_ws/src` even when started from `~/deployed_ws`: `colcon list` prints an empty line and `colcon build` answers `ignoring unknown package 'tracetools'` for all three, closing with `Summary: 0 packages finished`. It looks like a naming problem and it is not: the search paths are fixed by the configuration of the PAL image. Counter-check: `colcon list --base-paths ~/deployed_ws/src` lists all eight packages of `ros2_tracing`.

> **Two expected messages during the build, neither of them is an error.**
>
> `WARNING: Some selected packages are already built in one or more underlay workspaces: 'tracetools' is in: /opt/ros/humble` is the whole point of the operation: you are deliberately overriding the system `tracetools`, which is compiled without tracing. Colcon warns and goes on.
>
> `CMake Warning: Manually-specified variables were not used by the project: TRACETOOLS_TRACING_ENABLED` means that in this version that variable no longer exists: tracing is enabled by itself when CMake finds LTTng. The flag stays harmless. **The line to look for is `LTTng found: tracing enabled`**: if it appears, the build is the right one; if it does not, `liblttng-ust-dev` is missing and you must rebuild after installing it.

> **Do not add `--allow-overriding` after `--cmake-args`.** Everything that follows `--cmake-args` is forwarded to CMake, which answers `CMake Error: Unknown argument --allow-overriding` and the build fails.
>
> The flag is also superfluous. `--allow-overriding` exists only with the `colcon-override-check` extension, which is installed neither on the robot nor in the development image: if you put it in the right place, colcon answers `unrecognized argument`. Colcon signals the override with a warning and goes on, which is exactly what is needed.
>
> If the extension is on your machine and you want to silence the warning, the flag goes BEFORE `--cmake-args`:
> ```bash
> colcon build --packages-select tracetools tracetools_trace tracetools_launch \
>     --allow-overriding tracetools tracetools_trace tracetools_launch \
>     --cmake-args -DTRACETOOLS_TRACING_ENABLED=ON
> ```

Check that the build really found LTTng, otherwise you get a library without tracing that still answers "enabled":

```bash
grep -r TRACETOOLS_LTTNG_ENABLED ~/deployed_ws/install/tracetools/include/
# it must print:  #define TRACETOOLS_LTTNG_ENABLED

ldd ~/deployed_ws/install/tracetools/lib/libtracetools.so | grep lttng
# liblttng-ust.so.1, liblttng-ust-common.so.1,
# liblttng-ust-tracepoint.so.1 must appear
```

### Step 4: create the wrapper setup.bash

Do not use a symlink. `init-pal-env` executes `setup.bash` from the `~/deployed_ws/` directory, but colcon places `_local_setup_util_sh.py` inside `install/`. A symlink causes "can't open file `_local_setup_util_sh.py`". The solution is a wrapper script that redirects to the real file:

```bash
cat > ~/deployed_ws/setup.bash << 'EOF'
source /home/pal/deployed_ws/install/setup.bash
EOF
```

### Step 5: reboot the robot

A full reboot is required because the `tracing` group is loaded only at login, the nodes must restart with the new tracetools, and `pal_startup` reads `deployed_ws` only at boot.

```bash
sudo reboot
```

### Step 6: verify (after reboot)

In a new SSH terminal:

```bash
groups | grep tracing
ros2 run tracetools status
```

The first command should show `tracing` in the list. The second should print `Tracing enabled`. The login banner should show `Using packages and overlays in /home/pal/deployed_ws`. If all three pass, the installation is complete and persistent across reboots.


## Daily usage: recording a session

The recordings of the data deposit restart the stack inside a creation session, an LTTng session with only the creation and linking events, opened before the restart and kept open while the runs of the session are recorded. Without it the trace of a run lacks the events that bind a node to its process, and the data come out different from those of the deposit: takes attributed to the process, the nodes of shared processes without their names, substring matches of the discovery left uncorrected (`DOCUMENTATION.md`, section 12). The order is: the session daemon, the creation session, the restart of the stack inside it, the check, the collector for each run, and at the end the closing of the creation session and the postprocess of each run with `--ponte`.

On the robot this is what `analysis/robot/run_block.sh` does with `PILA_NELLA_TRACCIA=1` (its page [Recording a block](../analysis/recording_a_block.md) gives the variables of each robot). By hand, [`CREATION_SESSION.md`](CREATION_SESSION.md) gives the commands of each step; the steps below say what is specific to this robot.

### Preparation (once per session)

```bash
source /usr/bin/init-pal-env
ulimit -n 65536                 # MANDATORY: see the section at the top

pkill lttng-consumerd
pkill lttng-relayd
pkill lttng-sessiond
sleep 3

rm -rf ~/.lttng/
sleep 1

lttng-sessiond --daemonize
sleep 5
ls -l ~/.lttng/lttng-ust-sock-8  # MUST exist: if it is missing, it is the fd limit
```

The disk mode of `config.yaml` needs no relay daemon. Only in live mode (`capture_mode: live`) start it too, with `lttng-relayd -d`.

Two things in this block matter.

**No `kill -9` on the sessiond.** Plain `pkill`, that is SIGTERM: brutal killing leaves the locks and the shared memory object around, and the next sessiond may not restart correctly.

**Do not delete `/dev/shm/lttng-ust-wait-*`.** `lttng-ust-wait-8` is the file of the **root** sessiond; the user one has the uid suffix (`lttng-ust-wait-8-1000`). Deleting it by hand does not help, and if you remove it while applications are waiting on it, they are no longer woken up.

### The creation session and the restart of the stack

Open the creation session (step 1 of `CREATION_SESSION.md`), then restart the stack inside it:

```bash
sudo systemctl restart pal_startup   # the nodes register only if they are born AFTER the sessiond
```

**The nodes must be restarted after the daemons, and inside the creation session.** UST applications register at birth: if the sessiond restarts, the 180 nodes already running stay attached to one that no longer exists, so every time you touch the daemons the stack must be restarted. Before the runs of a session, the last restart of the stack must be the one inside the creation session: a restart done outside it, like those of the sections below, registers the applications but leaves their creation events out of every trace.

Wait until the nodes are back (`ros2 node list`, about 180 on the TIAGo Pro) and let the stack settle; the blocks of the deposit waited five minutes on the robots, twenty-two in the saturation blocks of the TIAGo. Then check that the applications really registered, before starting the collector:

```bash
lttng create diag --output=/tmp/diag
lttng enable-event -u -a -s diag
lttng start diag; sleep 20; lttng stop diag
babeltrace2 /tmp/diag | grep -c procname     # must be ~100, not 2
babeltrace2 /tmp/diag | grep -cE "ros2:"     # must be in the order of millions
lttng destroy diag
```

If `procname` is 2 and the `ros2:` events are zero, do not record: read again the section on the file descriptor limit. The check session is separate from the creation session and does not touch it.

### Launch (each run)

From the copy of the collector on the robot (the folder of this repository, here `$COLLECTOR_DIR`), with the shipped `config.yaml`:

```bash
cd "$COLLECTOR_DIR"
PYTHONPATH=src python3 -m ros2_collector --config config.yaml --description "idle baseline"
```

The first discovery takes about two minutes with 150 nodes. The collector opens its own LTTng session, `ros2_monitoring`, and destroys only a session with that name, so the creation session stays open. With `capture_mode: disk`, the mode of `config.yaml`, nothing decodes the trace during the session: the raw trace goes to `ctf/` in the session folder.

### Stop

Press Ctrl+C for graceful shutdown. The collector writes session_info.json and prints a summary.

After the last run of the session, close the creation session and count its discarded events (step 4 of `CREATION_SESSION.md`), then decode each run on another machine with `python3 -m ros2_collector.postprocess <session> --ponte <creation session>/ctf` (step 5).


## Manual LTTng verification

To check that LTTng can create a session with the channel of the collector before launching it:

```bash
lttng create test --output=/tmp/lttng_test
lttng enable-channel -u ros2channel -s test --subbuf-size=4194304 --num-subbuf=8 --overwrite
lttng start test
lttng stop test
lttng destroy test
rm -rf /tmp/lttng_test
```

All the commands must complete without errors. The `enable-channel` command should print `ust channel ros2channel enabled for session test`.


## Troubleshooting

### lttng create hangs

The sessiond or relayd are stuck, usually after an earlier forced kill. Stop them with `pkill` (SIGTERM); only if one does not exit within a few seconds, use `pkill -9` on it. Then clean and restart as in the preparation above, the nodes included:

```bash
pkill lttng-consumerd; pkill lttng-relayd; pkill lttng-sessiond
sleep 3
pgrep -l lttng          # nothing must be left; otherwise pkill -9 the survivor
rm -rf ~/.lttng/
ulimit -n 65536
lttng-sessiond --daemonize
sleep 5
ls -l ~/.lttng/lttng-ust-sock-8
sudo systemctl restart pal_startup     # registers the applications; before recording, restart inside a creation session (Daily usage)
```

### "64-bit UST consumer start failed"

Three possible causes.

The system sessiond (root) is active and conflicts with the user-level one. Fix with `sudo systemctl stop lttng-sessiond` and `sudo systemctl disable lttng-sessiond`.

Stale sockets in `~/.lttng/`. The consumer tries to connect to sockets from a previous session. Stop all LTTng processes first, then remove `~/.lttng/`, restart the sessiond and the nodes.

The `pal` user is not in the `tracing` group. The consumer runs with `--group tracing`. Fix with `sudo usermod -aG tracing pal` followed by logout/login or reboot.

### "No session daemon is available"

The sessiond is not running. Start it with `lttng-sessiond --daemonize`. If it fails to start, remove `~/.lttng/` (stale PID file) and try again.

### "can't open file _local_setup_util_sh.py"

The `setup.bash` in `~/deployed_ws/` is a symlink to `install/setup.bash`. Colcon generates scripts that look for files relative to the current directory, not the symlink target. Replace the symlink with a wrapper:

```bash
rm ~/deployed_ws/setup.bash
cat > ~/deployed_ws/setup.bash << 'EOF'
source /home/pal/deployed_ws/install/setup.bash
EOF
```

### 0 trace events (system metrics only)

Causes in order of frequency.

**1. tracetools without tracing.** `ros2 run tracetools status` says "Tracing disabled": `deployed_ws` is not configured correctly. See the installation section.

**2. Nodes started before the overlay.** It says "Tracing enabled" but the events are zero: the nodes were already running. `sudo systemctl restart pal_startup` or a reboot.

**3. `/dev/shm` too small.** This is the most insidious cause, because it produces no error: the session is created, all the `lttng` commands answer ok, the applications register, but only the `metadata` file is written and no data stream.

LTTng allocates a ring buffer **per CPU**. At least `subbuf_size x num_subbuf x n_cores` is needed. With the collector configuration (4 MB x 8 = 32 MB per core) on a 32-core machine you need **1 GB**, while the Docker default for `/dev/shm` is **64 MB**.

Check and remedy:

```bash
nproc                     # number of cores
df -h /dev/shm            # available space
```

In Docker add `--shm-size=2g` to `docker run`. On a physical machine `/dev/shm` is normally half of the RAM and the problem does not arise.

Decisive diagnosis, which separates an "LTTng problem" from a "ROS problem": enable ALL the userspace tracepoints and see whether anything is captured.

```bash
lttng create diag --output=/tmp/diag
lttng enable-event -u -a -s diag
lttng start diag ; sleep 15 ; lttng stop diag
babeltrace2 /tmp/diag | wc -l
lttng destroy diag
```

With `-a` the statedump events of lttng-ust are included, which fire at the start of the session for every registered application. If those are zero too, the problem is in LTTng or in the environment, not in ROS nor in tracetools.

**4. The sessiond restarted after the nodes.** If you delete `~/.lttng` while the sessiond is alive, the socket `~/.lttng/lttng-ust-sock-8` is not recreated and no application can register any more. The correct order is: stop the daemons, clean, restart the daemons, **then** start the ROS nodes. Check that the socket exists before launching anything.

### Fallback discovery is slow (about 2 minutes)

Normal with 150 nodes. The discovery iterates all system processes for each node. Do not press Ctrl+C during discovery. Nodes that matter will also be discovered in real-time by the TraceConsumer via `rcl_node_init` events.

### Permission denied on /proc/[pid]/io

```bash
sudo sysctl -w kernel.yama.ptrace_scope=0
```


## Restore: putting the robot back exactly as it was

Six possible changes, each reversible on its own. If you only want to **stop tracing** without undoing anything, it is enough not to start the sessiond: without it the tracepoints stay compiled in the binaries but emit nothing, and the cost is one predicted branch per callback. The rest is needed only if you have to hand the robot over to someone else or rule tracing out of an investigation.

### 1. The system library (the only change that touches `/opt`)

Done only if you followed the replacement way, that is if `deployed_ws` was already populated.

```bash
ls -la /opt/ros/humble/lib/libtracetools.so*
sudo cp -a /opt/ros/humble/lib/libtracetools.so.orig /opt/ros/humble/lib/libtracetools.so
sudo chown root:root /opt/ros/humble/lib/libtracetools.so
sudo systemctl restart pal_startup
ros2 run tracetools status      # says again: Tracing disabled
```

Check that the original is back: about **14 KB**, against the ~170 KB of the one with the tracepoints. If the `.orig` no longer exists, rebuild the `tracetools` package without LTTng or reinstall `ros-humble-tracetools` with apt.

To delete the backup too, **only after** checking that the robot works: `sudo rm /opt/ros/humble/lib/libtracetools.so.orig`.

### 2. `deployed_ws`

If you used the overlay way on a `deployed_ws` that was empty:

```bash
rm -rf ~/deployed_ws
sudo systemctl restart pal_startup
```

**If instead `deployed_ws` already contained PAL packages, do not delete it.** Remove only what you put in it, otherwise you throw away the overlay of the robot:

```bash
ls -d ~/deployed_ws/*/          # look at what is there BEFORE deleting
rm -rf ~/deployed_ws/tracetools ~/deployed_ws/tracetools_launch \
       ~/deployed_ws/tracetools_trace ~/deployed_ws/src \
       ~/deployed_ws/build ~/deployed_ws/log
cp -a ~/deployed_ws_backup/. ~/deployed_ws/     # restore the original setup.* files
sudo systemctl restart pal_startup
```

The packages that were there before must remain (on the TIAGo Pro: `tiago_pro_bringup` and `collision_aware_joint_trajectory_wrapper`). Check that the environment is healthy, because an inconsistent `deployed_ws` leaves the nodes with an incomplete environment:

```bash
bash -lc 'source /usr/bin/init-pal-env; ros2 pkg list | wc -l'
```

No `not found: ".../local_setup.bash"` must appear, and the number of packages must be the full one.

### 3. The system sessiond

**This is the point to read carefully if you go back.**

The installation disables `lttng-sessiond.service`, which runs as **root**. The reason is that a root sessiond and a user one compete for the same applications: the processes register with the global socket `/var/run/lttng/lttng-ust-sock-8` or with the user one `~/.lttng/lttng-ust-sock-8` depending on who started them, and with both active the registration becomes unpredictable. That is why we start our sessiond **by hand, as user `pal`**, and the system one stays off.

The operational consequence, to remember while the setup is in place: **after every reboot of the robot the sessiond is not there** and must be started again, followed by the restart of the nodes.

```bash
ulimit -n 65536
lttng-sessiond --daemonize; sleep 5
ls -l ~/.lttng/lttng-ust-sock-8
sudo systemctl restart pal_startup     # registers the applications; before recording, restart inside a creation session (Daily usage)
```

To go back to the factory configuration:

```bash
pkill lttng-consumerd; pkill lttng-relayd; pkill lttng-sessiond
sudo systemctl enable lttng-sessiond
sudo systemctl start lttng-sessiond
systemctl is-enabled lttng-sessiond     # must say: enabled
```

If instead you want to **keep the setup but not start it by hand**, do not re-enable the system one: create a user service, which runs as `pal` and starts at boot with the descriptor limit already raised.

```bash
mkdir -p ~/.config/systemd/user
cat > ~/.config/systemd/user/lttng-sessiond-user.service <<'EOF'
[Unit]
Description=LTTng session daemon (user pal, for ROS 2 tracing)

[Service]
Type=forking
LimitNOFILE=65536
ExecStart=/usr/bin/lttng-sessiond --daemonize
Restart=on-failure

[Install]
WantedBy=default.target
EOF

systemctl --user daemon-reload
systemctl --user enable --now lttng-sessiond-user
sudo loginctl enable-linger pal      # without this it dies when you leave SSH
```

Watch out for a non-obvious detail: even with the user service **the nodes must still be restarted after the sessiond**, because UST applications register at birth. At session systemd can start `pal_startup` before the user service. If you want it deterministic, keep the manual restart or add `sudo systemctl restart pal_startup` at the end of the sequence.

### 4. The `tracing` group

```bash
sudo gpasswd -d pal tracing
```

It takes effect from the next login. It is needed only if you use the system sessiond; with the user one it is harmless to leave it.

### 5. `ulimit` and variables in `.bashrc`

If you had made them permanent:

```bash
grep -nE "ulimit -n|REPO_DIR|COLLECTOR_DIR" ~/.bashrc
```

and delete by hand the lines you had added.

### 6. `capture_mode`

The collector does not touch the system, but in disk mode it writes raw CTF to disk at every session, about 2 MB/s, under the `traces/` folder of its copy (`$COLLECTOR_DIR`). Check what is there and remove the sessions you no longer need, or switch to live mode:

```bash
du -sh "$COLLECTOR_DIR"/traces/* 2>/dev/null | tail -5
sed -i 's/^capture_mode: disk$/capture_mode: live/' "$COLLECTOR_DIR"/config.yaml
```

### Final check

```bash
ros2 run tracetools status              # Tracing disabled, if you restored the library
ros2 node list | wc -l                  # ~180: the robot works
systemctl is-enabled lttng-sessiond     # according to the choice made at point 3
ls -la /opt/ros/humble/lib/libtracetools.so*
df -h ~
```

If `ros2 node list` gives a number much lower than usual or `not found` messages appear during the source, the problem is almost always `deployed_ws`: read point 2 again.


## File structure on the robot

In the home of the user `pal`:

```
~/
    deployed_ws/
        setup.bash                  <-- wrapper script (NOT a symlink)
        install/
            setup.bash              <-- real setup generated by colcon
            local_setup.bash
            _local_setup_util_sh.py
            tracetools/
            tracetools_trace/
            tracetools_launch/
        src/
            ros2_tracing/           <-- source code

    <copy of the collector>/        <-- $COLLECTOR_DIR, the folder of this repository
        config.yaml
        src/ros2_collector/
        traces/
            session_<YYYYMMDD>_<HHMMSS>/
```


## Summary of the changes to the system

All reversible. The complete procedure to undo them is in the **Restore** section.

| change | when | permanent | how to undo it |
|---|---|---|---|
| `~/deployed_ws/` created or populated | always | yes | `rm -rf ~/deployed_ws`, **or** only the added packages if there were some already |
| `pal` in the `tracing` group | always | yes | `sudo gpasswd -d pal tracing` |
| `lttng-sessiond.service` disabled | always | yes | `sudo systemctl enable --now lttng-sessiond` |
| **`/opt/ros/humble/lib/libtracetools.so` replaced** | only on the "system library" way | yes | `sudo cp -a ...so.orig ...so` |
| `ulimit -n` and variables in `~/.bashrc` | if made permanent | yes | delete the lines |
| `capture_mode: disk` | in the shipped config.yaml | no, it is only config | put `live` back |

**If you followed the library replacement way, a system file has been modified.** It is `/opt/ros/humble/lib/libtracetools.so`, it has its `.orig` next to it, and it must be declared when the robot is handed over to someone else.

**And one to remember while the setup is in place**: `lttng-sessiond` is not a service, the system one is off on purpose so as not to compete for the applications with the user one. After **every reboot of the robot** it must be started again by hand, and right after it the nodes must be restarted, otherwise they stay attached to a sessiond that no longer exists. The Restore section, point 3, also explains how to make it a user service if you prefer to automate it.
