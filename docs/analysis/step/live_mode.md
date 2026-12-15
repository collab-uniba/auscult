# Live inference of the Step detector alongside the collector

> **Earlier design, not used in the paper.** This page describes the stand-alone Step detector of the package `ros2_anomaly.detectors.step` (formerly L1), an earlier design kept for its command-line tools and its output files. No number of the paper comes from it: the Step numbers of the paper come from the candidates of the launch judged with the moving reference and the alarm method of the Step, described in [Alarm methods](../alarm_methods.md) and computed by `ros2_anomaly/alarms/` and `ros2_anomaly/reproduce/step.py` ([REPRODUCE.md](https://github.com/collab-uniba/auscult/blob/v1.0.1/REPRODUCE.md)). Where this page says "the paper" or names phases, it means the work that preceded the paper (a workshop abstract and its experiments), whose result folders were never part of this repository.

Operational document for using `step-detector` in *live* (streaming) mode while the robot, or the Gazebo simulation, is running. The detector polls the rolling CSVs the collector is writing, processes the rows as they arrive, prints coloured alarms on the console and (optionally) persists them to disk.

Use case: operational monitoring during a real mission. Secondary use case: live demo for the paper, interactive inspection, debugging.


## 1. Concept

The flow is:

```
                +-----------------------+
                |     the collector     |
                |  (write traces/...)   |
                +---------+-------------+
                          |  rolling CSV append
                          v
                +-----------------------+
                | step-detector         |
                |  --live --auto-latest |
                +---------+-------------+
                          |
                          v
              console (coloured FLAG + heartbeat)
                          +
              alerts.csv / gating.csv / summary.txt
              (unless --no-save)
```

The collector writes an `aggregated_NNN.csv` file in its session directory. The detector reads that file row by row every `poll_interval_seconds` (default 1 s). When a row arrives, it extracts the metrics, passes them to the detector, and if a metric exceeds the alert threshold it immediately produces a red line on the console.


## 2. Quick start (3 terminals)

### Terminal 1: collector

```bash
cd /home/<user>/exchange/no_ros2_code/auscult/collector
ros2-collector --session live_demo --output-dir ./traces
```

Wait for the message `TraceConsumer listening for events...`. From then on the collector is writing `traces/session_<ts>_live_demo/aggregated_000.csv`.

### Terminal 2: Gazebo / robot

Start the robot or Gazebo as you normally do. Example in simulation:

```bash
ros2 launch tiago_pro_gazebo tiago_pro_gazebo.launch.py
```

### Terminal 3: the Step detector in live mode

```bash
cd /home/<user>/exchange/no_ros2_code/auscult/analysis
step-detector --config configs/step_detector.yaml \
  --baseline-directory /path/to/baseline_session \
  --input-directory /home/<user>/exchange/no_ros2_code/auscult/collector/traces \
  --auto-latest \
  --live \
  --heartbeat-seconds 30 \
  --output-directory ./live_output
```

**`--auto-latest`** tells the detector: "treat `--input-directory` as the *parent* folder of the collector sessions and automatically follow the most recent session". So you do not need to know the collector timestamp: the detector finds it by itself.

**`--live`** forces streaming mode (alternative to `--batch`).

**`--heartbeat-seconds 30`** prints a status line every 30 s with: detector phase, rows consumed, total alarms, windows closed.

Console output looks like this (the `[FLAG]` entries are red when stdout is a TTY):

```
[14:32:01] INFO ... Live mode: polling /home/<user>/.../traces every 1.00s  (heartbeat=30s, save=True)
[14:32:01] INFO ... === Switching to live detection ===========================
[14:32:01] INFO ... Phase: WARMUP  (first 5 windows silent, buffer filling)
[14:32:31] INFO ... [heartbeat] phase=warmup  rows=24 (+24, 0.8/s)  alarms=0 (+0)  windows=5
[14:33:01] INFO ... [heartbeat] phase=accumulating  rows=72 (+48, 1.6/s)  alarms=0 (+0)  windows=15
[14:33:14] INFO ... FLAG  win=42  /head_controller::cpu_pct_max  value=87.3  bounds=[5.2, 12.1]  reason=above_bound
[14:33:31] INFO ... [heartbeat] phase=detection  rows=96 (+24, 0.8/s)  alarms=1 (+1)  windows=20
```

At the end of the session: `Ctrl+C` on the detector. The final summary.txt is written into the output directory (unless `--no-save`).


## 3. All the new flags in detail

### `--live`

Forces tail-follow mode. Mutually exclusive with `--batch`. If both are omitted, the value of `configs/step_detector.yaml::input.batch_mode` wins (default false → live).

### `--auto-latest`

Requires `--input-directory` pointing to a **parent folder** (e.g. `traces/`). The detector enumerates the `session_*` subdirectories, sorts them by modification time, and selects the most recent. It exits immediately with `FileNotFoundError` if the directory does not exist; if there are no `session_*` entries under it, it uses the directory passed directly (back-compat).

Typical combination:

```bash
--input-directory /path/to/traces --auto-latest
```

The detector keeps up with the collector: every time you restart the collector, the detector hooks onto the new session by itself (it is enough to restart the detector as well). If instead the collector keeps writing into the same session, the detector follows the same file until a more recent session appears.

### `--no-save`

Disables writing of `alerts.csv`, `gating.csv` and `summary.txt`. The detector produces console output only. Useful for:

- Quick calibration sessions where you do not want to clutter the disk with ephemeral files.
- Live demos for the paper or a pitch.
- Quick tests of the effect of a config parameter.

Internally the detector replaces `AlertWriter` and `GatingWriter` with drop-in *no-op* versions (`_NullAlertWriter`, `_NullGatingWriter`): the rest of the runner does not notice.

### `--heartbeat-seconds N`

Frequency of the periodic status log in live mode. Default 30.0 s. Set it to 0 to disable it. Example output:

```
[14:33:31] INFO ... [heartbeat] phase=detection  rows=72 (+24, 0.8/s)  alarms=1 (+1)  windows=20
```

It shows:

- `phase`: warmup / accumulating / detection (see [configuration](configuration.md)).
- `rows=N (+M, R/s)`: total rows consumed, delta since the last heartbeat, rate per second.
- `alarms=A (+D)`: total alarms and delta.
- `windows=W`: windows closed so far.

The heartbeat is especially useful in long runs (hours) where nothing happens for minutes: it tells you the detector is alive and processing.

### `--no-color`

Disables ANSI colours. Useful when you run the detector behind a wrapper that does not interpret the escapes correctly (e.g. CI / cron / journald). When `stdout` is not a TTY, colours are disabled automatically anyway, even without this flag.


## 4. Coloured rendering

When stdout is a TTY and `--no-color` is not set:

- **`FLAG`** in bold red at the start of every alarm line.
- **Node name + metric** (`/torso_controller::cb_p99_us`) in bold.
- **Bounds and reason** in subdued grey so as not to distract.
- **`[heartbeat]`** in bold cyan, separate from the normal line.

In journald, log files, or SSH without a TTY, the output is the equivalent plain text.


## 5. Practical workflows

### Workflow A: live detection during a lab experiment

1. Pre-generate a clean baseline (Mode A): a 15-20 min idle run without the orchestrator, saved in `traces/session_<ts>_baseline_idle`. For a more "varied" baseline (more robot states covered), use `baseline_orchestrator`: see `ros2/baseline_orchestrator/README.md`.
2. Start the collector for the test session.
3. Start the detector with `--live --auto-latest --baseline-directory /path/to/baseline`.
4. Launch the test (orchestrator, scenario, real robot).
5. Watch the console: every anomaly appears within 1-2 seconds of the arrival of the first row of the new window in the collector CSV.
6. At the end of the test, `Ctrl+C` on the detector. Summary saved.

### Workflow B: live demo for the paper

```bash
step-detector --config configs/step_detector.yaml \
  --baseline-directory /path/baseline \
  --input-directory /path/traces --auto-latest \
  --live \
  --no-save \
  --heartbeat-seconds 10 \
  --no-color
```

`--no-save` keeps the filesystem clean; `--heartbeat-seconds 10` makes the screen "alive" for the audience. Remember to remove `--no-color` if the projector supports ANSI.

### Workflow C: continuous monitoring of a robot in production

1. A systemd unit for the collector that writes into `/var/lib/ros2-monitoring/traces`.
2. A systemd unit for the detector with:

   ```bash
   step-detector --config /etc/ros2-l1-detector/config.yaml \
     --baseline-directory /var/lib/ros2-monitoring/baselines/idle \
     --input-directory /var/lib/ros2-monitoring/traces --auto-latest \
     --live \
     --no-color \
     --output-directory /var/lib/ros2-monitoring/l1_output \
     --heartbeat-seconds 60
   ```

3. Log routed into journald. A simple grep for `FLAG` gives you the alarms.


## 6. Caveats

- **The baseline has to be loaded anyway**. In live mode without `--baseline-directory`, the detector does a cold start: ~25 s of silence + 100 s of accumulation before the first useful alarm. For detection from T0, the baseline is mandatory (Mode A).
- **The detector follows one session at a time**. If the collector opens a new session (restart, different `--session`), the detector must be restarted to pick it up: `--auto-latest` helps only at detector startup.
- **`--no-save` is permanent for the run**: you cannot change your mind halfway through the session. If you want to save afterwards, you have to rerun in batch against the same input directory.
- **Heartbeat = 0** disables the periodic message but not alarm detection. Use `0` if you prefer clean logs containing only `FLAG` and the phase transition logs.
- **Auto-latest** detects the latest session **at the moment the detector starts**. If the collector opens a new session during the run (e.g. because the timestamp changed through rotation), the detector does NOT follow it. This is the intended pattern: the detector hooks onto a single session and follows it while it lives.


## 7. Quick test that it works

In the environment of [Install in `analysis/README.md`](https://github.com/collab-uniba/auscult/blob/v1.0.1/analysis/README.md#install):

```bash
# in 1 terminal: start a mock CSV writer so you do not have to launch ROS
echo "window_start,window_end,window_id,node_name,pid,cb_count,cb_mean_us,cb_std_us,cb_min_us,cb_max_us,cb_p95_us,cb_p99_us,pub_count,cb_cpu_time_us,cb_cpu_share,cpu_pct_mean,cpu_pct_max,rss_mb_mean,rss_mb_max,vms_mb_mean,num_threads_mean,io_read_kbs,io_write_kbs,vol_ctx_per_s,invol_ctx_per_s,global_cpu_pct,global_ram_pct,global_ram_avail_mb,load_avg_1m,load_avg_5m,cpu_freq_ghz,gpu_util_pct,gpu_mem_used_mb,gpu_mem_total_mb,gpu_temp_c" > /tmp/aggregated_000.csv
mkdir -p /tmp/live_demo_session
cp /tmp/aggregated_000.csv /tmp/live_demo_session/

# in another terminal: launch the detector against this "traces directory"
step-detector --input-directory /tmp --auto-latest --live --no-save --heartbeat-seconds 5
```

You will see the startup logs, the WARMUP phase transition, and the heartbeat. If you add rows to the CSV while the detector is running, you will see new processed rows in the next heartbeat.


## 8. Known limits

1. **There is no REST API in live mode**. Only logs on stdout or files. For a live dashboard, use the visualizer `packages/l1_detector/visualizer/` (not published; the authors keep it) pointed at the detector's live output directory (the AlertWriter writes in append mode, the visualizer reads at every reload).
2. **A single session at a time**. Multiple sessions would need N independent detectors.
3. **No back-pressure**. If the collector writes 10k rows/s and the detector cannot keep up, the rows pile up in the CSV but polling processes them with a delay. For our rates (< 100 rows/s) this is not a problem.

For future extensions, see `packages/l1_detector/doc/SOTA_L1.md` section 9 (not published; the authors keep it).
