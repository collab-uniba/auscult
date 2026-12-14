# Contract of the event meter

This file says what every arm must do so that the event meter, `ros2_anomaly/evaluation/event_metrics.py`, can calibrate and judge downstream, in the same way for everyone.

## The placeholder

`iperparametri["__metro"] = "v2"` in the cell. It enters the signature (`firma`). Without the placeholder every arm does EXACTLY what it did before (same files, same numbers): this is the non-regression proof.

- Broken Correlation (worker): the scheduler removes it from the hyperparameters and passes it as `chiamata["metro"]` (`ros2_anomaly/orchestration/scheduler.py`, function `chiamata_da_campi`, lines 604 and 620).
- Slow Drift (worker): `chiamata["metro"]` (same function, line 672); the `__*` hyperparameters do not reach the model.
- Step, classic lane, mechanisms (scripts: `ros2_anomaly/orchestration/run_step.py`, `ros2_anomaly/detectors/name_free/run_name_free.py`, `ros2_anomaly/orchestration/run_mechanisms.py`): it arrives in the `--iper __metro="v2"` row. The script removes it before building the model.

## With the placeholder

1. **Edges.** After the renumbering of the `window_id` values (the one in `load_aggregated` or the arm's equivalent), the rows with the minimum and the maximum `window_id` of every session read are removed. For sessions whose name ends in `__pre` only the minimum is removed. The `window_id` values stay as they are: no second renumbering. They are removed before fitting, scaling and scoring.
1b. **P0 with the hold-out (added on the afternoon of 23 October).** On P0 the reference is the first 60% of the `__pre`: keep the `__pre` windows with `window_id < ceil(0.6 * n_pre_windows)` (`n_pre_windows` from the manifest), after removing the first one. The rest of the `__pre` is the out-of-sample clean stretch in the same session, on which the event meter calibrates and counts false alarms. This applies to every read of a `__pre` used as reference (including in the baseline pseudo-runs). Reason: the `__pre` ends where the injection starts, and the block baseline is another session, with a level shift that triggers the maximum |z| 83% of the time (measured on the 9 validation runs of C1). If the shortened reference breaks the cell's current threshold (embargo, short reference), the cell writes it in the row and carries on with the event meter step: the file matters more than today's outcome.
2. **Runs to score.**
   - **`pozzo`** (calibration pool): every run of the sessions in `fold_addestramento` that is not a fault-free run (`finta` false in the manifest). The model is fitted as in the cell's protocol (P0: on the `__pre` of the run itself; P1: on the block baseline) and the `__test` of the run is scored.
   - **`giudicata`** (judged): every run of the sessions in `fold_giudicati`, in the same way.
   - Never runs of other sessions: if a run outside these two lists reaches scoring, the cell stops with an error.
3. **What is written**: all the `__test` windows left after point 1, including those of the prefix (the event meter chooses them). In addition, ONLY on P0, as a secondary measure (false alarms on another session), the windows of the block baseline of the run (the session that `ros2_anomaly/evaluation/fold_thresholds.py`, formerly `soglie.py`, scores today in the pseudo-run), scored WITH THE SAME MODEL fitted on the run's `__pre`, edges removed, with role `"pozzo_base"` or `"giudicata_base"`, the same run name and the baseline's `window_id` values. ADDED ON THE AFTERNOON OF 23 OCTOBER: after the prefix no clean window is left before the fault (the `__pre` ends where the injection starts), so the out-of-sample clean stretch of P0 is the baseline; on P1 it is the part of the `__test` before the fault, which is already there. A `.npz` file with:
   - `run` (strings, run name as in `manifest.json["run"]`), `ruolo` (role: `"pozzo"`, `"giudicata"`, `"pozzo_base"`, `"giudicata_base"`), `window_id` (int, coordinates of the `__test` after renumbering, that is the same as the labels), `punteggio` (score, float64, higher = more anomalous, NaN allowed only for "not judgeable");
   - `info` (JSON string): `firma`, `braccio`, `modello`, `protocollo`, `seme`, `dataset`, `scalare` (a sentence that says what the score is), and for Slow Drift `passo`.
   - Atomic write: temporary file with the pid in the same folder, then `os.replace`. With `np.savez` pass an open handle, not a name (otherwise it appends `.npz`).
4. **Where**:
   - Broken Correlation: `onde/<onda>/esiti/punteggi/<firma>.npz` (the `perrun_csv` folder, sibling of `perrun/`);
   - Slow Drift: `onde/<onda>/esiti/punteggi/<firma>__<sottocella>.npz`, one per subcell if the scalar changes with the subcell;
   - scripts: `<out>/punteggi_metro.npz`; if the cell has several protocols or seeds inside, `<out>/punteggi_metro__<protocollo>__s<seme>.npz`.
5. **Reference cache switched off** with the placeholder (the current entries have no ids and are computed with the edges).
6. **The scalar** is the one on which the arm decides today, before the threshold:
   - BC: `prep["scores"]` of the harness (`ros2_anomaly/detectors/broken_correlation/eval_harness.py`);
   - Step: the maximum over the series of the ratio to the detector's threshold, computed before `predict` (>= 1 means "at least one cell"); for the k rule the k-th maximum; for the vote the number of votes;
   - classic lane and mechanisms: the maximum over the judged nodes of the window (`punteggi_di_finestra` in `run_name_free.py`, `_finestre` in `run_mechanisms.py`);
   - Slow Drift: for every evaluation, the maximum over the nodes of `log capital - log(20 * n_series)` with the capital without resetting; `window_id` = the `fine` (end) of the sequence, one row per evaluation (step 5), without filling.
7. **The cell's threshold, alarms and false alarms stay** computed as today, so today's outcome stays readable; what counts for the new event meter is only the file.

## Acceptance test for every arm

- Without the placeholder: on one cell, outcome identical to before.
- With the placeholder, on a real validation cell:
  - the file is there;
  - the runs are only `pozzo` and judged;
  - the `window_id` values of every run are contiguous between first+1 and last-1 of the session;
  - where today's decision is a threshold on the scalar, the scalar reproduces it (same windows above threshold, up to the edges).
