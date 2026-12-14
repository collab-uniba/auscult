# Cost of the instrument and length of a session

## Cost of the instrument

The collector costs 6.4% of the processor time of the TIAGo, about one of its 16 logical CPUs, and about 760 MiB of memory, three quarters of it the ring buffers of the tracer. Nearly half of the processor cost falls inside the processes of the ROS 2 stack, where the tracepoints run, and nearly half in the processes of the instrument, the collector and the tracer daemons.

### How it is measured

The cost is measured on the TIAGo by a paired design within one session: four cells of twelve minutes with tracing off, on, on and off, the background scenario running in all four, a minute of guard between cells, sampled once per second by a sampler that is not part of the instrument. The first 60 samples of every cell are dropped. The contrast (on2 + on3)/2 - (off1 + off4)/2 cancels a drift that is linear along the session, whatever its slope, while a comparison of two cells would charge that drift to the instrument. Three sessions, each a replica of the machine: the figure is the median of the three contrasts, and its spread is their range, 0.43 percentage points. No interval is computed from the samples, which are strongly autocorrelated.

The processor figure is the processor of the whole machine on the means of the cells, because the instrument consumes in bursts and only the means balance: the cost of the machine against the instrument's processes plus every other process. What neither part explains is reported as unattributed.

### Memory

Only the second and the third session sampled the memory of the system, so the memory figure rests on those two sessions. The resident memory of the processes is not the cost. The tracer keeps its ring buffers in shared memory and maps them into every traced process, so a sum of resident memory counts them once per process: with tracing on, the summed resident memory of the processes outside the instrument rises by about 66,250 MiB, more than four times the memory of the machine. The cost is read instead on the available memory of the system, which counts every page once, and the share of the tracer on the shared memory of the system. The ring buffers that `config.yaml` of the collector configures are eight sub-buffers of 4 MiB per logical CPU, 512 MiB on the 16 logical CPUs of the TIAGo.

### What is not measured

How much tracing delays the callbacks of the nodes, in callback latency and its jitter, is not measured. Every reference from which a detector learns normal behavior is recorded with tracing active, so this cost is the same on both sides of each comparison.

On the TIAGo Pro the same contrast was taken with the metrics daemon of the vendor still running, and the memory growth of that daemon would be charged to the instrument, so no figure is reported for that machine. During every block of the dataset the daemon was disabled on both robots: the first line of each `index.tsv` says `statsdcc=disabled`.

### Command and expected values

    python -m ros2_anomaly.instrument.cost <deposit>/instrument_cost/tiago/2026-10-06_boot1 \
        <deposit>/instrument_cost/tiago/2026-10-06_boot2 <deposit>/instrument_cost/tiago/2026-10-07_boot3 --json cost.json

Expected: processor of the whole machine on the means +6.42, +6.02 and +6.45 points; median 6.42% (1.03 of the 16 logical CPUs), range 0.43 points; per session the instrument's processes take 45, 48 and 45% of the cost, the stack 47, 44 and 46%, and 8, 8 and 9% stays unattributed; on the two sessions whose sampler recorded system memory, 759.27 and 765.08 MiB of available memory on the medians (4.94 and 4.98% of 15,368.8 MiB), of which 576.10 MiB is shared memory, the tracer's ring buffers (75.9 and 75.3%). The sampler writes memory in MiB, although its columns end in `_mb`.

The samples are in the deposit under `instrument_cost/tiago/`, twelve files in all, described in [Reading the deposit](deposit.md).

## Length of a session

The session cap comes from the idle recording of the TIAGo Pro behind it:

    python -m ros2_anomaly.instrument.session_cap <deposit>/tiago_pro/long_sessions/2026-07-29_A_a-idle-130min/aggregated.csv

The module leaves out, and counts, the rows whose clock is empty or zero: they are the rows of the unattributed path, which do not carry the clock of the machine (the recordings of that time wrote their machine columns as zero). It prints the count and writes it in its result (`rows_read`, `rows_without_reading`): 4,358 rows of 70,629 on this session. Two different readings in one window, or a window without a reading, stop it. Expected: 981 windows, 163.5 minutes; median clock 3.80 GHz over the first ten minutes and 3.60 GHz over the last ten; per twenty minutes 3.80, 3.70 five times, 3.60 three times (the final level from minute 120).
