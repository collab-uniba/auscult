# Geometry (`ros2_anomaly.detectors.broken_correlation.geometry`)

The geometric detector for Broken Correlation, v2. Its companion by reconstruction is the rest of `ros2_anomaly/detectors/broken_correlation/` (see [reconstruction](reconstruction.md)); the two answer the same question by different means and are compared, not merged.

It judges one window at a time: "is this metric vector plausible for this node (or for a node of this system)?". Score convention everywhere: higher means more anomalous.

Modules:

- `features.py`: `FeatureBuilder` and `RobustScalerFrozen`. Frozen robust scaling (log1p plus median/MAD, a MAD=0 policy with an any-change lane), Sen-slope and delta features derived over k windows for the monotone degradation metrics, global workload covariates, and a presence mask for structurally missing series.
- `scorers.py`: the `PerWindowScorer` protocol and its members (`PCANodeScorer`, `MahaNodeScorer`, `PooledScorer`, `ECODScorer`), plus `NodeScorerBank` with a pooled fallback for unseen nodes and nodes with a short history.
- `fusion.py`: `RobustScoreNormalizer` (frozen erf), `OEAverageFusion`, `Stage2Fusion` (cross-node Mahalanobis on the system score vector).
- `conformal_wrapper.py`: `ConformalL2`, split-conformal p-values per (node, window) on top of a `NodeScorerBank`, with SRR calibration hygiene, a Benjamini-Yekutieli cross-node decision and a per-regime calibration API.
- `injection.py`: a pure synthetic-injection harness (spike, level shift, ramp or creep, correlated tail contamination) with ground truth.

It depends on the conformal core in `ros2_anomaly/stats/conformal/`.

Tests, from `analysis/`:

```bash
python -m pytest tests/detectors/broken_correlation/geometry/ -q
```
