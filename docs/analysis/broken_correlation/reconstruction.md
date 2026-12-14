# Reconstruction models for Broken Correlation (`ros2_anomaly.detectors.broken_correlation`)

The reconstruction side of the Broken Correlation question: given the metric vector of one node in one window, is this configuration plausible for a healthy node, even when every single metric sits inside its own band? The [geometry](geometry.md) subpackage `ros2_anomaly/detectors/broken_correlation/geometry/` answers the same question with per-window geometry and conformal p-values; the modules described here answer it by reconstruction, and the two are meant to be compared, not merged.

Entry point: the console script `broken-correlation-detector` (module `ros2_anomaly.detectors.broken_correlation.cli`), which evaluates a model over a set of experiment runs.

## Models

All behind one interface (`models/base.py`, selected through `models/registry.py`), so that a comparison cannot accidentally change the protocol along with the model. Score convention throughout: higher means more anomalous.

| module | model |
|---|---|
| `dense_ae.py` | dense autoencoder on the window vector |
| `usad.py` | USAD, two decoders with adversarial training |
| `kitnet_node.py` | KitNET, the ensemble of small autoencoders over feature subsets |
| `loda.py` | LODA, lightweight on-line detector of anomalies |
| `maha_node.py` | per-node Mahalanobis |
| `pca_global.py` | PCA fitted on all nodes together |
| `pca_node_fusion.py` | per-node PCA, scores fused across nodes |
| `ecod_control.py` | ECOD, as a control: it is parameter free, so it says how much the tuned models are worth |
| `rel_residuo.py` | relative residual |
| `zero.py` | returns a constant. The floor: any model that does not beat it has learned nothing |

## The other modules

    data.py          reads the dataset, builds the (window, node) matrix, handles series absent
                     from some windows as absent rather than as zero
    normalize.py     per-series scaling, fitted on the reference only and frozen
    thresholds.py    the operating point: a threshold chosen on the reference, not on the run
                     being judged
    eval_harness.py  the evaluation loop, shared so that two models are never scored by two
                     different definitions

Tests:

    python -m pytest tests/detectors/broken_correlation/ -q

## Contract

Input is the clean rows of `gating.csv` from the Step side, schema in [gating_csv_schema.md](../data_contracts/gating_csv_schema.md). Output follows [alerts_csv_schema.md](../data_contracts/alerts_csv_schema.md) with the reason field set to the Broken Correlation case, plus per-window reconstruction errors that the Slow Drift side can consume as a series.

## Note on earlier numbers

Any result in `experiments/results/` or in a `risultati_*` directory (local working directories, never committed) predates the current models and the campaign 3 protocol. It is working state, not a result: not published, not cited.
