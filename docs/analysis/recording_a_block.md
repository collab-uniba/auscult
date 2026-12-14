# Recording a block

This page describes how a block is recorded on the three machines: the TIAGo Pro, the TIAGo and the TIAGo Pro simulation in Gazebo. The script that does the work is `robot/run_block.sh`. Its header comments are the reference: where this page and the script disagree, the script is right.

Note on the layout. During the campaign of October 2026 the robots ran an earlier layout of the code, which is not part of this repository (the authors keep it). There the script was `experiments/sessions/run_block.sh` (md5 `413b64784ec5c0eb737776f7970a363c`), the fault catalogue was `experiments/anomaly_targets_tiago_pro.yaml`, and the script printed its messages in Italian (`seduta` for sitting, `PILA CAMBIATA` for stack changed, `pila parziale` for partial stack, `FLUSSO CTF FERMO` for a stopped stream). This page uses the current layout: `robot/run_block.sh`, `configs/faults/...`, `ros2/baseline_orchestrator/scenarios/...`, and the injector and degrader run as `python3 -m ros2_anomaly.injection...`.

## What a block is

A block is one power-on of the machine. It starts with a clean baseline (15 minutes by default) and then goes through a list of fault types, one run each. Every run records some clean minutes, the injection, and a recovery tail. Repetitions of the same type go into different blocks, that is different power-ons. This separates the effect of the fault type from the effect of the power-on, which would otherwise be the same thing.

So the machine is rebooted completely between two blocks. A block that fails is not resumed on the same power-on.

Inside the block, `run_block.sh` also restarts the robot stack inside an LTTng "bridge" session (`PILA_NELLA_TRACCIA=1`). Without it the trace starts after the stack and about half of the nodes have no name. After the restart it waits for the nodes to come back, lets the machine settle for `ASSESTAMENTO_MIN` minutes, and only then records the baseline.

The anti-position protocol draws the wait before the fault, the fault length and the tail for every run. One number, `SEME_POSIZIONE`, replays all the draws of a block. A power-on must not exceed the sitting ceiling of 168 minutes, and the script refuses to start a block whose plan does not fit.

Nothing is analysed on the robot. The block is recorded in disk mode, carried to the analysis server, and decoded there.

## The three machines

| | TIAGo Pro | TIAGo | simulation |
|---|---|---|---|
| where the analysis lives (`analysis/` of the copy of the repository) | `/home/<user>/exchange/no_ros/auscult/analysis` | same as the Pro | `/home/<user>/exchange/no_ros2_code/auscult/analysis`, in the container `tiago-pro-gz` |
| collector (`collector/` of the same copy) | `/home/<user>/exchange/no_ros/auscult/collector` | same as the Pro | `.../auscult/collector` in the container |
| probe workspace | `~/inj_ws` | `~/inj_ws` | `/home/<user>/anomaly_ws` |
| output (`OUT_BASE`) | `/media/pal/AUSCULT/blocchi` | `/media/pal/esterno/blocchi` | default, `<repo>/experiments/results/blocchi` |
| `ROBOT` | not set | `$ROBOT_TIAGO` | not set |
| `NODI_ATTESI` / `PILA_TOLL` | 170 / 0.30 | 155 / 0.45 | not set / default |
| stack restart | `sudo systemctl restart pal_startup` (default) | same | `bash <repo>/robot/restart_sim_pro.sh` |
| live nodes | 179, with 7 `/eulero_db_client_impl` | about 172 | about 30 |
| trace in the baseline | about 150-165 MB/min | about 140-180 MB/min | about 100 MB/min |
| disk per block | about 20 GB | about 20 GB | about 7 GB |
| launch | tmux, `sudo -v`, foreground with `tee` | same | `nohup` and `tail -f` |

Both robots write to the same external SSD, labelled `AUSCULT`. The Pro mounts it at `/media/pal/AUSCULT` (desktop automount). The TIAGo mounts it at `/media/pal/esterno` from `/etc/fstab`. The blocks are born on the SSD, so there is nothing to copy off the robot.

In the commands below `<repo>` and `<collector>` stand for the paths in this table, and `<n>` for the block number.

## One-time setup on the Pro

These two fixes are permanent, but check them if the robot was reinstalled.

The real-time kernel of the Pro does not load `usb_storage` by itself, and without it the SSD does not show in `lsusb` or `lsblk`. If the disk is missing after a reboot, look at the module before the cable. Do not add `uas` to the file: it does not exist in this kernel.

```bash
lsmod | grep usb_storage
sudo modprobe usb-storage
echo usb-storage | sudo tee /etc/modules-load.d/usb-storage.conf
```

The processes started by `pal_startup` had a soft limit of 1024 file descriptors. LTTng opens descriptors inside every traced process, one channel per CPU, and the busiest navigation nodes hit the limit after about twenty minutes and disappeared. The `ulimit -n` of your shell does not reach them, because systemd starts them. The fix is a drop-in for the service. The block restarts `pal_startup` inside the bridge, so the new limit applies without a reboot.

```bash
sudo mkdir -p /etc/systemd/system/pal_startup.service.d
printf '[Service]\nLimitNOFILE=65536\n' \
  | sudo tee /etc/systemd/system/pal_startup.service.d/nofile.conf
sudo systemctl daemon-reload
systemctl show pal_startup -p LimitNOFILESoft
```

The last line must print `LimitNOFILESoft=65536`.

## Preparing a robot after a full reboot

Do all of this after every full reboot, that is before every block.

### The disk

Plug the SSD, then check that it is mounted read-write and that there is room for the block. A saturation block takes about 19 GB.

```bash
findmnt -no SOURCE,TARGET,OPTIONS /media/pal/AUSCULT
df -h /media/pal/AUSCULT | tail -1
ls /media/pal/AUSCULT/blocchi | tail -8
```

On the TIAGo use `/media/pal/esterno` instead. If space is short, delete only the blocks that are already archived on the server.

### Is the stack complete?

After a reboot the stack sometimes comes up partial: on the Pro, 177 nodes and 5 `/eulero_db_client_impl` instead of 179 and 7. The block would run, but some navigation nodes stay at zero callbacks for the whole power-on. Count the nodes six times, ten seconds apart.

```bash
source /usr/bin/init-pal-env
for i in 1 2 3 4 5 6; do
  echo "$(ros2 node list 2>/dev/null | grep -v _ros2cli_daemon | wc -l) nodes," \
    "$(ros2 node list 2>/dev/null | grep -c eulero_db_client_impl) eulero"
  sleep 10
done
```

On the Pro you want six equal lines with 179 nodes and 7 eulero. If the numbers are lower, or still climbing, reboot again. The script repeats the eulero check after its own stack restart and stops the block if it fails (see below).

### tmux and the environment

Everything from here to the launch goes in the same tmux pane. The `sudo` permission and the `ulimit` belong to the terminal, and a dropped ssh must not kill two hours of recording.

```bash
tmux new -s blocco<n>
```

Then, inside tmux, the four lines of the environment:

```bash
source /usr/bin/init-pal-env
source ~/deployed_ws/install/setup.bash
source ~/inj_ws/install/setup.bash
ulimit -n 65536
```

Without the first line `ros2 node list` answers 0 with the nodes alive. Without the third, the preflight rejects every type that needs the C++ probe (`degrading_node_cpp not built`), because it looks for the package in the environment and not on disk. Without the fourth, `lttng-sessiond` traces two applications instead of all of them, and nothing says so. `tracing_ws` does not need to be sourced. Keep the lines separate: a long line pasted over ssh has lost variables before without any message.

To leave tmux running use `Ctrl+b` then `d`, and `tmux attach -t blocco<n>` to come back.

### Machine checks

```bash
cd <repo>
md5sum robot/run_block.sh
pgrep -x statsdcc | wc -l
pgrep -a -f satura_ombra; pgrep -a degrading_node
findmnt -no SOURCE,TARGET,OPTIONS /media/pal/AUSCULT
df -h /media/pal/AUSCULT | tail -1
for p in /sys/bus/usb/devices/*/power/control; do
  echo on | sudo tee $p >/dev/null
done
cat /sys/bus/usb/devices/*/power/control | sort -u
```

What you want to see:

- the md5 of `run_block.sh` is the same as the copy on the analysis server that you mean to run. Write it down with the block.
- `statsdcc` at 0. PAL's metrics daemon has a memory race and once grew to 26 GB out of 31. It stays off on both robots.
- no output from the two `pgrep`: no probe left from a previous block.
- the disk mounted `rw`.
- only `on` from the last line. USB power saving comes back at every boot, and with it the disk can drop in the middle of a block.

### The network on the TIAGo

On the TIAGo the DDS configuration of PAL prefers `wlan0` over the cable bridge `br0`, and it binds when each participant is born, whatever interface your ssh uses. When the wifi dropped during a block, every write failed, even towards `127.0.0.1`, and three nodes stayed alive and silent for the rest of the block. So the TIAGo records on the cable with the wifi off.

First check that your ssh session arrives on the cable address, or turning the wifi off locks you out. The fourth field of `SSH_CONNECTION` must be the address of `br0`, not the wifi one.

```bash
echo $SSH_CONNECTION
ip -br addr
sudo nmcli radio wifi off
ip -br addr show wlan0
nmcli radio
```

`wlan0` must be `DOWN` with no address and the radio `WIFI disabled`. Use `nmcli`, not `ip link`: NetworkManager can bring a link back by itself in the middle of a recording. The state survives the reboot in both directions, so read it instead of remembering it, and turn the radio back on at the end of the day with `sudo nmcli radio wifi on`. Only touch the radio when no ROS 2 participant is about to be born, that is between blocks. The cable stays plugged for the whole block.

Save the network state next to the block. After the bridge, check that no UDP socket is bound to the wifi address:

```bash
( ip -br addr; echo; ip route ) | tee /media/pal/esterno/rete_<n>.txt
ss -u -a -n | grep -c <robot-wifi-address>
```

The second line must print 0.

Do not run RViz on the robot during a block. It costs about two cores and its start or stop shows up as a step in the machine columns. If a block really needs it (mapping, localisation), open it before the block starts, leave it open to the end, and write it in `NOTE.md`.

### Head test and emergency stop

On the Pro, move the head for about 20 seconds before every block and check that both pan and tilt follow. The pan can freeze after about two hours of power-on and no metric sees it (see [The pan freeze on the Pro](#the-pan-freeze-on-the-pro)). If the pan does not move, reboot before recording, not after.

Re-arm the emergency stop and keep it within reach for the whole block. With the stop pressed, the controllers reject every command in silence and the block records a still robot. The motion witness catches this in the baseline (see below), but it costs a launch.

## Preparing the simulation

The simulation is the TIAGo Pro in Gazebo, inside the container `tiago-pro-gz`. From the host, start the container and give the container user the cgroup root. Without this delegation the CPU throttling faults fail in silence and the run enters the dataset with a label that is not in it.

```bash
df -h ~/exchange | tail -1
docker start tiago-pro-gz
docker exec -u root tiago-pro-gz sh -c 'chown user /sys/fs/cgroup \
  /sys/fs/cgroup/cgroup.procs /sys/fs/cgroup/cgroup.subtree_control \
  /sys/fs/cgroup/cgroup.threads && echo delegation ok'
docker exec -it -u user tiago-pro-gz bash
```

Inside the container, in every terminal:

```bash
source /opt/pal/alum/setup.bash
source /home/<user>/anomaly_ws/install/setup.bash
ulimit -n 65536
```

Then the checks:

```bash
ulimit -n
cat /sys/fs/cgroup/cgroup.subtree_control
touch /sys/fs/cgroup/cgroup.procs && echo "cgroup writable"
pgrep -x lttng-sessiond || lttng-sessiond --daemonize
timeout 30 ros2 node list | wc -l
df -h /home/<user>/exchange | tail -1
```

You want 65536, a writable cgroup, a live daemon, about 30 nodes, and about 7 GB free per block. The base does not move in the simulation, because the `twist_relay` dies in a loop: that is expected.

If the block contains `corr_link_nodo_vero`, check that `tc netem` works. Without it the injector does not stop: it falls back to micro freezes and the run is labelled as a correlation fault with a Step fault inside.

```bash
sudo -k; sudo -n tc qdisc add dev lo root netem delay 1ms \
  && sudo -n tc qdisc del dev lo root && echo "NET_ADMIN ok" \
  || echo "NET_ADMIN missing: remove the type from the block"
```

## Environment variables

Set them one per line with `export`. The ones you set for a block:

| variable | what it does | Pro | TIAGo | sim |
|---|---|---|---|---|
| `ROBOT` | picks the default catalogue (`configs/faults/<robot>.yaml`), background and witness joints, and turns on a check that the catalogue declares the same robot and that its controllers are in the graph. Unset means `tiago_pro`. | unset | `$ROBOT_TIAGO` | unset |
| `COLLECTOR_DIR` | where the collector lives. The default is `collector/` next to `analysis/` in the same copy of the repository. | default | default | default |
| `OUT_BASE` | where the block folder is created (`$OUT_BASE/blocco<n>`). | SSD | SSD | default |
| `TIPI` | the fault types of the block, separated by spaces, not commas. The default is an old list; always set it. In simulation do not use `tf_publisher_drop`: its target does not exist in Gazebo. | set | set | set |
| `SEME_POSIZIONE` | master seed of the block. It replays every draw. Without it one is drawn and written into `piano_posizione.tsv`. | set | set | set |
| `PILA_NELLA_TRACCIA` | 1 restarts the stack inside the bridge session. | 1 | 1 | 1 |
| `RIAVVIO_PILA_CMD` | the restart command. | default | default | `bash <repo>/robot/restart_sim_pro.sh` |
| `NODI_ATTESI` | how many nodes must come back after the restart. Default: those counted before it. Put it a bit below the live count. | 170 | 155 | unset |
| `PILA_TOLL` | tolerance of the stack guard on the trace flow ratio. Default 0.30. | 0.30 | 0.45 | default |
| `DELEGA_CGROUP_PATHS` | the six cgroup paths handed back to the user after the restart. Empty in simulation. | default | default | `''` |
| `ASSESTAMENTO_MIN` | settling minutes after the restart. Default 5. In simulation the callback durations of the controllers and of `/move_group` jump 4 to 8 times about nineteen minutes after the simulator starts (750 to 790 s into a baseline recorded after five minutes of settling) and stay there, so the baseline must start after it. The TIAGo used 22 too in its saturation blocks and in its second long clean block. | default | default | 22 |
| `SONDE` | 1 stops the probe processes left after the baseline, at the right moment, by itself. | 1 | 1 | 1 |
| `GEMELLE_ROBOT_FISICO` | 1 lets the degrader act on real stack nodes outside simulation. Without it the block skips every real-node fault in silence. Never in simulation. | 1 | 1 | never |
| `BASELINE_MIN` | minutes of the head baseline. Default 15, and at least 13 with `SONDE=1`. | | | |
| `PAUSA_S` | pause between runs. Default 60. | | | |
| `RCLPY_TRACING` | 0 turns off the rclpy tracing hook in the Python processes started from this shell. | | | 0 |
| `MINUTI_GIA_SPESI` | minutes already recorded on this power-on before the block. The ceiling applies to the power-on. | | | 0 |

Variables you normally leave alone: `PRE_MIN` and `POST_MIN` (4), `TETTO_MIN` (168, 0 turns the ceiling off), `SFORA_TETTO=1` (record even if the plan exceeds the ceiling, and write it in `NOTE.md`), `MODO_POSIZIONE` (`completo`, from the catalogue), `EULERO_MINIMI` (7, 0 turns the partial stack check off), `TESTIMONE`, `GUARDIA_MEMORIA` and `GUARDIA_PILA` (1, the three guards), `TARGETS` and `SCENARIO` (override the catalogue and the background). Turning a guard off is allowed, and it goes in `NOTE.md`.

Do not set `ROBOT` on the Pro. `configs/faults/tiago_pro.yaml` does not declare `robot.nome`, so the check that `ROBOT` turns on fails and the preflight stops.

An example for the Pro:

```bash
export COLLECTOR_DIR=/home/<user>/exchange/no_ros/auscult/collector
export OUT_BASE=/media/pal/AUSCULT/blocchi
export TIPI="finta_nodo_vero congelamento_nodo_vero node_cpu_runaway"
export SEME_POSIZIONE=<seed>
export PILA_NELLA_TRACCIA=1
export NODI_ATTESI=170
export PILA_TOLL=0.30
export SONDE=1
export GEMELLE_ROBOT_FISICO=1
```

On the TIAGo, add `export ROBOT=$ROBOT_TIAGO`, use `/media/pal/esterno/blocchi`, `NODI_ATTESI=155` and `PILA_TOLL=0.45`. In simulation:

```bash
export RCLPY_TRACING=0 SONDE=1
export PILA_NELLA_TRACCIA=1
export RIAVVIO_PILA_CMD="bash <repo>/robot/restart_sim_pro.sh"
export DELEGA_CGROUP_PATHS=''
unset ROBOT OUT_BASE TETTO_MIN PRE_MIN POST_MIN MODO_POSIZIONE TARGETS
unset SEME_POSIZIONE SONDE_SORTEGGIATE GEMELLE_ROBOT_FISICO NODI_ATTESI TIPI
export COLLECTOR_DIR=<collector>
export ASSESTAMENTO_MIN=22
export MINUTI_GIA_SPESI=0
export BASELINE_MIN=15
export TIPI="<types of the block>"
```

Save the environment next to the block, so it never has to be rebuilt. Add `BASELINE_MIN` to the list when you set it.

```bash
V="ROBOT|COLLECTOR_DIR|OUT_BASE|TIPI|PILA_NELLA_TRACCIA|NODI_ATTESI|PAUSA_S"
V="$V|PILA_TOLL|SONDE|GEMELLE_ROBOT_FISICO|SEME_POSIZIONE|BASELINE_MIN"
env | grep -E "^($V)=" | sort | tee /media/pal/AUSCULT/ambiente_<n>.txt
```

## The plan: `--list`, `--tetto` and the seed

`--list` and `--tetto` are pure computations. They do not start the collector, do not touch ROS and do not create folders.

```bash
cd <repo>
bash robot/run_block.sh <n> --list
bash robot/run_block.sh <n> --tetto; echo $?
```

`--list` prints the plan and always exits 0. `--tetto` answers whether the sitting fits the ceiling with an exit code: 0 fits, 3 exceeds (0 with `SFORA_TETTO=1`). It is for scripts that must decide before switching anything on.

Choose the seed among the free ones: run `--list` for each, take the shortest sitting under the ceiling, and break a tie by the order of the list. Keep a list of the seeds already spent on each machine and never reuse one.

```bash
for s in <free seeds>; do
  printf "seed %-4s " $s
  SEME_POSIZIONE=$s bash robot/run_block.sh <n> --list 2>&1 | grep 'sitting  :'
done
```

Then read the full `--list` of the chosen seed and check these lines:

- `scenario`: `anomaly_run_constant.yaml` on the Pro and in simulation, a name ending in `_tiago` on the TIAGo.
- `bridge`: present.
- `output`: the right folder, on the SSD for the robots.
- `position`: mode `completo`, and the seed you chose.
- `sitting`: under the ceiling. If the plan was also computed on the server with the same script, the waits, durations and tails must match to the tenth of a second. If they do not, stop and find out why.

If the sitting exceeds the ceiling, the script refuses to start and lists the remedies: another seed, splitting the block into two with `TIPI` (keeping each twin with its probe), the `economico` mode, or `SFORA_TETTO=1` written in `NOTE.md`.

## Launch

### On a robot

Start the LTTng daemon in the shell that has the `ulimit`, because it inherits it. If a daemon is already running from such a shell, do not start a second one. Then check the collector import: skipping it once cost 54 minutes of machine time.

```bash
pgrep -x lttng-sessiond || lttng-sessiond --daemonize
grep "open files" /proc/$(pgrep -o lttng-sessiond)/limits
C=<collector>/src
python3 -c "import sys; sys.path.insert(0, '$C'); import ros2_collector; print('ok')"
```

Then the dry run, which reads the whole preflight without spending the power-on. It must print `DRY RUN` with no `KO` and no `STOP`.

```bash
sudo -v
bash robot/run_block.sh <n> --dry-run 2>&1 | tee /media/pal/AUSCULT/lancio_<n>_dryrun.log
```

Then the block, in the foreground, in the same tmux pane:

```bash
sudo -v && bash robot/run_block.sh <n> 2>&1 | tee /media/pal/AUSCULT/blocco<n>.log
```

`run_block.sh` calls `sudo` from inside (the stack restart, `sudo -n true` in the preflight, the cgroup chowns). The permission lasts 15 minutes and belongs to the terminal. In the background a password prompt cannot be seen or answered, so never use `nohup` on a robot. Put `sudo -v` on the same line as the launch so that it is fresh. Never put a fallback command in the same paste as the launch: once that started two `run_block.sh` on the same block.

### In simulation

The container user has passwordless `sudo`, so the block can run in the background:

```bash
mkdir -p /home/<user>/exchange/log_sim
cd <repo>
bash robot/run_block.sh <n> --dry-run 2>&1 \
  | grep -E 'sitting|scenario|bridge|KO|STOP|DRY RUN'
nohup bash robot/run_block.sh <n> > /home/<user>/exchange/log_sim/blocco<n>.log 2>&1 &
tail -f /home/<user>/exchange/log_sim/blocco<n>.log
```

`Ctrl+C` on the `tail` does not touch the block. During the block keep the host quiet: no web interface, no other work. A contaminated baseline shifts the reference of the whole block.

## During the block

Do not run `ros2` commands, stay near the emergency stop, and watch the log.

Press the emergency stop if the robot becomes slow, if the head or the arms do something strange, or if free memory drops below 3 GB.

About eight minutes after the launch, when the bridge has closed and the baseline has started, look at the node families that came back with fewer members. Names that end with a hex address or a pid change at every start and are normal. A stable name in this list means a part of the stack is missing: stop the block with `Ctrl+C` and relaunch it with the same seed, which is not spent because nothing was recorded.

```bash
grep -vE "_(impl_)?[0-9a-f]{10,}$|_private_[0-9]+$|^/launch_ros_[0-9]+$" \
  <OUT_BASE>/blocco<n>/ponte/nodi_mancanti.txt
```

`Ctrl+C` and `kill -INT` are safe. The shutdown path stops, in order, probes, witness, memory guard, background, collector and bridge, and checks that nothing is left.

## What the guards do, and what to do when they stop a block

Before relaunching after any stop, check that nothing was left behind, and move the block folder aside. A relaunch into an existing folder merges the old baseline into the new one.

```bash
pgrep -a -f satura_ombra; pgrep -a degrading_node
mv /media/pal/AUSCULT/blocchi/blocco<n> /media/pal/AUSCULT/blocchi/blocco<n>_<reason>
```

### Partial stack

After its stack restart, the script counts `/eulero_db_client_impl` in `ponte/nodi_dopo.txt`. With fewer than `EULERO_MINIMI` (7) it stops before the baseline with `partial stack: ...`. If the check passes it prints `eulero complete after the restart: 7`. The simulation has no eulero nodes and skips the check.

What to do: move the folder aside (for example `blocco<n>_tentativo1_pila_parziale`), reboot the robot completely, repeat the node and eulero check, and relaunch the same block number with the same seed. Nothing was recorded, so the seed is not spent.

### Stack changed

In every run the stack guard measures how fast the trace grows between 60 and 180 seconds, a stretch that is always clean, and compares it with the same measure in the baseline of the block. If the ratio is outside `PILA_TOLL`, it prints `STACK CHANGED` and stops the whole block, injector included, the same way as `Ctrl+C`. The typical cause is nodes that died in silence after a memory crisis: the runs after that point would be recorded on another machine. The verdict of each run is in `<run>/flusso_ctf.json` and in the `# pila:` line of `INDICE.tsv`.

What to do: move the folder aside (`blocco<n>_PILA_CAMBIATA`), reboot completely, and record the same plan (same types, same seed) under the next block number. The runs completed before the stop stay on disk; whether they are used is decided on the server.

### Stream stopped

At the end of each run the script compares the size of the per-CPU trace streams. A stream below half of the median has stopped, and LTTng does not report it as discarded events. The script prints `CTF STREAM STOPPED` and writes `<run>/flussi_ctf.json`, but the block goes on. From that point every count of the run is low by one CPU out of all, and the gate on the server quarantines the run.

What to do: if it happens, the usual choice is to stop the block, move the folder aside (`blocco<n>_tentativo1_flusso_fermo`), reboot and redo the block.

### Memory

Three things watch memory.

- The memory guard samples every 10 seconds into `<run>/memoria.tsv`. If `MemAvailable` drops below 1500 MB, or a process goes above 5120 MB of RSS, the run is marked `contaminata` in `INDICE.tsv`. The run stays recorded. For the types that allocate memory on purpose, the guard only warns and does not mark the run.
- In saturation runs a watchman checks the machine every 2 seconds against hard limits: `MemAvailable` below 2560 MB, swap grown by more than 512 MB, CPU above 95% for 15 seconds, temperature above 92 C. On a breach it kills the process that carries the load and writes `ARRESTO DI SICUREZZA` into a `.arresto` file next to the run. The probe has its own softer limits, so a watchman stop means that run must be looked at.
- You, with the emergency stop, below 3 GB free.

A real memory crisis kills stack nodes, and then the stack guard stops the block. That is why `statsdcc` stays off.

### The robot does not move

The motion witness reads `/joint_states` for 60 seconds, 90 seconds after the background starts, and checks the head joints (and the gripper on the TIAGo). In the head baseline, if the robot is still, the block stops at about 150 seconds with `the robot does not move`. In the later runs a still robot is only marked in the `movimento` column of `INDICE.tsv` and in the final summary. What to do: re-arm the emergency stop, move the folder aside and relaunch.

### Other stops

- `sudo no longer valid after the restart`: relaunch with `sudo -v` right before.
- A type rejected by the preflight (for example the C++ probe not built): fix it or take the type out of `TIPI`. The dry run shows all of these.

## Saturation blocks

The four `satura_*` types take the whole machine towards saturation in 25 to 35 minutes, with a closed-loop regulator. CPU rises to 85% on the robots and 55% in simulation, or available memory falls to 4096 MB on the Pro and in simulation and 2048 MB on the TIAGo (keys `tetto_cpu` and `pavimento_mem_mb` of `configs/faults/<robot>.yaml`). Then the load is held for 60 seconds and released. `satura_cpu` and `satura_mem` carry the load inside the probe node `/creep_probe`, so the culprit is visible. `satura_cpu_ombra` and `satura_mem_ombra` carry it from `satura_ombra`, a process outside ROS, so only the effects are visible.

A saturation block pairs one of each kind, for example `TIPI="satura_mem satura_cpu_ombra"` or `TIPI="satura_cpu satura_mem_ombra"`. It lasts about two hours and takes about 19 GB.

They need `degrading_node_cpp` rebuilt with the saturation modes and the `satura_ombra` binary in `~/inj_ws`. The preflight checks both. Launch the block right after the reboot, because of the pan (next section). After a stop, and before unmounting the disk, check that no `satura_ombra` process is left.

## Long clean blocks

A long clean block has a 120-minute baseline and one fault-free run on a real node:

```bash
export TIPI="finta_nodo_vero"
export BASELINE_MIN=120
```

`finta_nodo_vero` does everything a real-node fault does (cgroup, watchdog, draws of wait, length and tail) except the fault. The degrader exits 3, so the run can never become a positive: it enters the dataset as a control. The sitting is about 155 to 165 minutes, close to the ceiling, so choose the seed with `--list`.

When `ROBOT` is unset or `tiago_pro`, that is on the Pro and in simulation, and `BASELINE_MIN` is 60 or more, the head baseline automatically uses `anomaly_run_constant_long_clean.yaml`. It is the same background with a 90-second pause every 30 minutes, and `build_dataset` removes the pauses from the reference. `SCENARIO_BASELINE_LUNGA=none` turns this off. The TIAGo keeps the continuous background.

Add `BASELINE_MIN` to the saved environment, and `unset BASELINE_MIN` before the next ordinary block.

## The pan freeze on the Pro

On the Pro the head pan stops after a long stretch of continuous trajectories, about two hours into a power-on. The tilt keeps moving, `/joint_states` keeps publishing the same pan value, and none of the metrics see it: the counts do not look at values. A reboot clears it. Short runs with a pause between them have not shown it.

So on the Pro:

- do the 20-second head test before every block;
- launch the block right after the reboot;
- keep the sitting near two hours or below when you can;
- for long baselines, let the script use the background with pauses.

The witness at the end of each recording shows a frozen pan in the `movimento` column, but only after the fact.

## After the block

### Quick checks on the robot

```bash
B=/media/pal/AUSCULT/blocchi/blocco<n>
grep -E '^# (ponte|pila|flussi):' $B/INDICE.tsv
```

On the TIAGo, also check that the DDS transport never failed. Each run must print 0.

```bash
grep -c ddsi_udp_conn_write /media/pal/esterno/blocchi/blocco<n>/*/orchestrator.log
```

A non-zero count means the block has a delivery gap. Look at `take_count` per window to find it, and at nodes that stay alive and silent afterwards.

### Unmounting the disk

Stop what is left, flush, unmount, and check. Unplugging without unmounting leaves the journal dirty.

```bash
pgrep -a -f satura_ombra
pkill -x lttng-sessiond
sync
sudo umount /media/pal/AUSCULT
findmnt /media/pal/AUSCULT
```

The last line must print nothing. On the TIAGo use `/media/pal/esterno`, and turn the wifi back on at the end of the day.

### Transfer through the operator PC

There is no route from the robots to the analysis server. Carry the SSD to `<operator-pc>`, where the desktop mounts it at `/run/media/<user>/AUSCULT`, and copy from there. First count what has to arrive:

```bash
find /run/media/<user>/AUSCULT/blocchi/blocco<n>/ -type f | wc -l
du -sb /run/media/<user>/AUSCULT/blocchi/blocco<n>/
```

Then copy one block at a time. Write the paths in full, with no shell variables in the source: an empty variable once copied the wrong folder. Both paths end with a slash. Without it the block lands one level deeper and `build_dataset` skips it without saying anything. `-z` matters: the CTF compresses about six times.

```bash
rsync -azS --partial --info=progress2 \
  /run/media/<user>/AUSCULT/blocchi/blocco<n>/ \
  <analysis-server>:<staging>/<date>_blocco<n>/
rsync -a --include='*.log' --include='*.txt' --exclude='*' \
  /run/media/<user>/AUSCULT/ <analysis-server>:<staging>/log_AUSCULT_<date>/
```

In simulation the copy goes straight from the simulation host. Run it on the host, not in the container. There `<host-repo>` is `analysis/` of the copy as the host sees it, `~/exchange/no_ros2_code/auscult/analysis`.

```bash
rsync -azS --partial --info=progress2 \
  <host-repo>/experiments/results/blocchi/blocco<n>/ \
  <analysis-server>:<staging>/<date>_blocco<n>/
```

Do not use `--remove-source-files` and do not delete anything from the SSD yet. The block stays in two copies until it is archived.

### Verification

Check the content, not the word of rsync. A checksum dry run must list nothing:

```bash
rsync -a -n -c --itemize-changes \
  /run/media/<user>/AUSCULT/blocchi/blocco<n>/ \
  <analysis-server>:<staging>/<date>_blocco<n>/ | wc -l
```

It must print 0. Then, on the server, the file count and the byte total must match the ones read on the operator PC before the copy. A folder with the right name and nothing inside is how a block leaves the dataset without anyone noticing.

### Decoding on the server

The robot records raw CTF only. The callback columns are filled on the server by the collector's postprocess, run on every recording of the block, baseline included, with the bridge trace so that every node gets its name:

```bash
B=<staging>/<date>_blocco<n>
for s in $B/*/traces/session_*; do
  PYTHONPATH=<collector>/src python3 -m ros2_collector.postprocess "$s" \
    --ponte $B/ponte/ctf
done
```

`run_block.sh` never decodes anything itself, and prints this same command at the end of the block. Until the postprocess has run, the `cb_*` columns are all zero.

Then the block gate, `python robot/admission_gate.py <decoded block>` (see [Admission criteria and guards](admission_and_guards.md)). It checks the block as a whole: named nodes in the baseline, no events discarded by the bridge, all nodes back and the cgroups delegated after the restart, the witness, the memory verdicts and the per-CPU streams. On the TIAGo it runs with `NOMINATI_MIN=150 CGROUP_ATTESI=6`.

### verify_run

`verify_run.py` answers three questions for each run: does the injection window fall inside the recording, does the target process appear in the CSV, and do its metrics move during the injection. It runs after the postprocess.

```bash
python3 <repo>/robot/verify_run.py $B/*/
```

For the real-node faults, also check that the degrader did not fall back to another mechanism. In each `anomaly_log.json`, `ripiego` must be `false` and `meccanismo_effettivo` must have no fallback suffix:

```bash
grep -H -o '"ripiego": [a-z]*' $B/*/anomaly_log.json
grep -H -o '"meccanismo_effettivo": "[^"]*"' $B/*/anomaly_log.json
```

### Archiving

`archive_block.sh` archives the block as one unit, because being one power-on is what ties its runs together. It moves the block to `$DATI/<environment>/blocchi/<date>_blocco<N>/`, writes a `NOTE.md` with the table of the runs and their verdicts, and adds one row to `$DATI/INDICE_BLOCCHI.tsv`. Run it after the postprocess and after `verify_run.py`, so that their verdicts end up in `NOTE.md`.

```bash
DATI=<data-root> bash <repo>/robot/archive_block.sh $B -n "short note"
```

Add to `NOTE.md` everything that was declared during the block: an exceeded ceiling, a guard turned off, RViz open, a stopped stream, the md5 of the script. Once the block is archived on the server, it can be deleted from the SSD.

An excluded block goes to `$DATI/blocchi_esclusi/` as one `<date>_blocco<N>_<REASON>.tar.zst`, with its `NOTE.md` inside saying why; check the compressed file against the folder (same files, same sha256) before deleting the folder.

After the last block of the evening is archived, record the new state of the raw archive in the private registry of the raw data.
