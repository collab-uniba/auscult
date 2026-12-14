# Sequential evidence for Slow Drift (`ros2_anomaly.detectors.slow_drift`)

The sequential-evidence detector for Slow Drift, v2: is this node getting worse, when no single window is abnormal? It builds on the conformal core in `ros2_anomaly/stats/conformal/` (p-values, e-values, the Simple Jumper martingale, the two-window test).

Modules:

- `charts.py`: the `SequentialChart` protocol, `PvalueCusum` (CUSUM on probit-transformed conformal p-values), `RegimeAwareCusum` (freeze and resume per regime), `TrendVote` (Mann-Kendall with Sen slope), `HostLane` (CUSUM and martingale on host-global series, with a regime veto).
- `gate.py`: `SafeUpdateGate` (the three-condition retraining gate) and `MetaMonitor` (Mann-Kendall on the succession of frozen targets, which closes the slice-absorption loop).
- `regimes.py`: `RegimeLayer`, a GMM over aggregate features with hysteresis and an explicit NO_REGIME / CANDIDATE / ACCEPTED / QUARANTINED state machine, including the monotonicity veto (panel objection 15).
- `lifecycle.py`: `ReferenceLifecycle`, with the epoch-0 golden anchor, the frozen current reference, versioning, and snapshot and restore of the sequential state.
- `fusion.py`: `LevelFusion` (the class name is historical) merges the evidence of the three classes as e-values and gives an e-BH cross-node verdict.

The adaptation policy (one model per operational regime) is in the subpackage `adaptation/`, described in [adaptation](adaptation.md).

Score convention everywhere: higher means more anomalous (for p-values, lower means more anomalous, as usual).

Tests, from `analysis/`:

```bash
python -m pytest tests/detectors/slow_drift/ -q
```
