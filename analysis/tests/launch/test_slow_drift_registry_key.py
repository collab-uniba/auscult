"""The Slow Drift lanes of the worker find every Slow Drift model of the catalogue in the registry of
evaluate_slow_drift, through the registry_key of its catalogue entry."""
import yaml

from ros2_anomaly.config import CONFIGS_DIR
from ros2_anomaly.orchestration import worker
from ros2_anomaly.pipeline import evaluate_slow_drift as V

CATALOGUE = yaml.safe_load((CONFIGS_DIR / "models" / "catalogue.yaml").read_text(encoding="utf-8"))["models"]
SLOW_DRIFT = [e for e in CATALOGUE if str(e.get("executor", "")).endswith("pipeline/evaluate_slow_drift.py")
              and e.get("role") != "axes_not_model"]


def test_every_slow_drift_model_of_the_catalogue_is_in_the_registry():
    registry = V.load_models(None)
    assert SLOW_DRIFT
    for e in SLOW_DRIFT:
        assert worker.slow_drift_registry_key(e["id"]) in registry, e["id"]


def test_the_key_comes_from_the_catalogue_and_not_from_the_id():
    assert worker.slow_drift_registry_key("robust_zscore_segment_mean_sd") == "pure_zeta"
    assert "robust_zscore_segment_mean_sd" not in V.load_models(None)
    assert worker.slow_drift_registry_key("l3_no_entry") == "no_entry"
    # the name null of the registry is a string in the catalogue, not the null of YAML
    assert worker.slow_drift_registry_key("segment_null") == "null"
