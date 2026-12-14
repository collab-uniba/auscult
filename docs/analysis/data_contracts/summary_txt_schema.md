# `summary.txt` schema

Human-readable file written by the Step detector at the end of a session (both in batch mode and, in live mode, on Ctrl+C). Current version: **v1.0**.

## Layout

```
===========================================================
ros2_l1_detector shutdown summary
===========================================================
Mode: A (warm start)  |  baseline=<path>
Input: <path>
Output: <path>

--- Volume -----------------------------------------------
Baseline: rows_consumed=<int>  samples_admitted=<int>
Live/batch: rows_consumed=<int>  samples_processed=<int>  windows_closed=<int>
Window range: [<min>, <max>]  (span=<int> windows)

--- Detection summary ------------------------------------
Alarms     (alerts.csv)  : <int>  (<float>% of processed samples)
Flag-only  (gating-only) : <int>  (dirty in gating but below alert threshold)
Clean      (is_clean=1)  : <int>  (<float>% of gating rows) -> usable by L2/L3
Dirty      (is_clean=0)  : <int>  (<float>% of gating rows) -> excluded from L2/L3
Total gating rows        : <int>

--- Alarms per metric (top 10) ---------------------------
  <metric>                          <count>  ( <pct>%)
  ...

--- Alarms per node (top 10) -----------------------------
  <node>                            <count>  ( <pct>%)
  ...

--- Dirty series (top 10 by number of dirty windows) -----
  <series_key>                      <wins> win  ( <pct>%)
  ...

--- Buffer state at shutdown -----------------------------
Reference buffer: <int> series, <int> samples  (active=<int>, accumulating=<int>)
===========================================================
```

The summary is written by `ros2_anomaly/detectors/step/runner.py`.

## Notes

- It is **not structured for automatic parsing**; it is meant for people.
- The statistics shown here are the same ones exposed as JSON by the old `visualizer/` app (`packages/l1_detector/visualizer/`, not published; the authors keep it), which is more convenient for scripts.
- The Broken Correlation and Slow Drift detectors will write their own `l2_summary.txt` and `l3_summary.txt` with a similar layout.
