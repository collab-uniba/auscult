# Admission criteria and guards

## Admission of a block

Which recordings may enter is settled before a session is recorded, by the block gate, a check that runs on the analysis server after a block has been transferred and its baseline decoded with the creation session. It reads only files the block already wrote (the block index, the record of the stack restart, the decoding sidecar of the creation session, the baseline aggregate, the memory and cohabitation verdicts of every run) and passes a block only when every criterion passes. The twelve criteria:

1. the baseline names at least `NOMINATI_MIN` nodes (150 on the TIAGo), and no traced node outside our instrumentation is left anonymous;
2. the creation session discarded no trace event;
3. (a) the decoding emptied no process row of a node (only rows of the nodes declared as restarted are allowed to be emptied); (b) every baseline row of the process that hosts `/controller_manager` carries its process columns;
4. (a) after the stack restart the graph holds as many nodes as before it (pools declared in advance left out); (b) the expected number of delegated cgroups is there (`CGROUP_ATTESI`, 6);
5. the motion witness confirms that the background scenario moved the robot in every run;
6. the resident memory of `/twist_mux` in the baseline lies within 60 MiB of a reference recorded without the creation session (skipped on a machine without such a reference);
7. the memory guard is ok and the cohabitation sentinel is not "contaminated" in every run;
8. the clean prefix of every run (its first six windows) matches the baseline: callbacks per window within 30% and at least 90% of the nodes with callbacks (`PREFISSO_FIN`, `TOLL_CB`, `QUOTA_NODI`);
9. every per-CPU stream of the trace is whole in every run (none below half the median of the streams);
10. no node active at the start of the baseline stops inside the baseline (a warning: it does not fail the block).

The gate is `robot/admission_gate.py`. It ran on the analysis server, once per block, after the transfer and the decoding of the baseline: `python robot/admission_gate.py <decoded block>` prints one line per criterion and exits 0 when every applicable criterion passes. Criterion 8 reads the first minute of every run, which on a saturation block is also the first minute after the saturation before it; the minute before each onset is checked separately, on the published aggregates, in [Recovery after a saturation](recovery_after_saturation.md).

Guards watch a recording while it runs (`robot/run_block.sh`):

- the memory guard writes a verdict per run from the available memory of the machine and the largest process (`MEM_MIN_MB`, 1500);
- the cohabitation sentinel scores the processes outside the graph that consume the machine: below 1 quiet, from 1 to 2 suspect, from 2 cohabited; contaminated when the machine reclaims pages under them (`robot/cohabitation_sentinel.py`);
- the saturation watchman, only in the four saturation run types, reads the machine every 2 s and kills the process that carries the load at a hard ceiling: available memory below 2,560 MB, swap above 512 MB, processor above 95% for 15 s, temperature above 92 °C; the run then records a safety stop;
- the partial-stack guard stops the block before its baseline when fewer than `EULERO_MINIMI` (7) instances of `/eulero_db_client_impl` came back after the restart;
- the trace-flow check compares the rate of the trace between the first and the third minute of a run with the same rate on the baseline of the block;
- the per-CPU streams of the trace are checked at the end of every run, as in criterion 9.

A session stopped by a guard is excluded, and so is a run marked by one. On a saturation run the memory guard and the sentinel are not read, because that run is built to produce what they report. The tracer daemons run at a raised priority (`nice -5`) so that the trace keeps up under load.
