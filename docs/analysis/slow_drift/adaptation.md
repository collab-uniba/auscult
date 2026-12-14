# The adaptation policy (`ros2_anomaly.detectors.slow_drift.adaptation`)

One model per operational regime, and the rules that decide when to switch, when to retrain and when to refuse. This is the part of the Slow Drift side that manages models over time; the parent package `ros2_anomaly/detectors/slow_drift/` (see [Slow Drift](index.md)) holds the sequential tests that decide whether a node is getting worse.

Entry point: the console script `slow-drift-adapter` (module `ros2_anomaly.detectors.slow_drift.adaptation.cli`).

## Modules

    regime.py   the regime gate: which operational state the robot is in (idle, navigating,
                manipulating), with an explicit refusal for a state never seen before
    pool.py     the pool of per-regime models, and which one is live
    policy.py   when to reload on a regime change, when to retrain, when to refuse
    cli.py      entry point

Tests, including an end-to-end one:

    python -m pytest tests/detectors/slow_drift/adaptation/ -q

## Why a refusal is a feature

A model fine-tuned per regime is only honest if the regime is identified before the model is applied. A state never seen before must produce "I do not know" and not a score, because a score computed with the wrong reference looks exactly like a degradation. The refusal path is tested (`tests/detectors/slow_drift/adaptation/test_regime.py`), and the regime layer in `ros2_anomaly/detectors/slow_drift/regimes.py` carries the same idea with an explicit state machine, including a quarantine state.

## Note on earlier numbers

Any result in `experiments/results/` or in a `risultati_*` directory (local working directories, never committed) predates the current code and the campaign 3 protocol. It is working state, not a result: not published, not cited.
