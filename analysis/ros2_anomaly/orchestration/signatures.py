"""Reads the TRUE constructor signatures of every model of the project.

It serves to build the grids without guessing: every hyperparameter declared in the model catalogue must appear here, with its default.
Run it with the project interpreter; it prints JSON on stdout.
"""
import importlib
import inspect
import json
import sys

from ros2_anomaly.compat import new_module_name

OUT = {}


def signature(label, cls):
    """Records name, module, parameters and defaults of the constructor."""
    try:
        sig = inspect.signature(cls.__init__)
    except (TypeError, ValueError) as err:
        OUT[label] = {"error": str(err)}
        return
    params = {}
    for name, p in sig.parameters.items():
        if name in ("self", "args", "kwargs"):
            continue
        params[name] = {
            "default": repr(p.default) if p.default is not inspect.Parameter.empty else "MANDATORY",
            "annotation": str(p.annotation) if p.annotation is not inspect.Parameter.empty else "",
        }
    OUT[label] = {
        "fault_class": cls.__name__,
        "modulo": cls.__module__,
        "file": inspect.getsourcefile(cls),
        "parameters": params,
        "class_attributes": {
            k: repr(getattr(cls, k))
            for k in ("name", "name", "handles_unseen", "usa_torch", "requires_gpu")
            if hasattr(cls, k)
        },
    }


def main():
    # --- Broken Correlation arm: the l2_autoencoder registry --------------------
    from ros2_anomaly.detectors.broken_correlation.models import registry as reg_l2
    import ros2_anomaly.detectors.broken_correlation.models as models  # noqa: F401  loads the @register decorators

    for name in reg_l2.available_models():
        signature(f"l2_autoencoder/{name}", reg_l2._REGISTRY[name])

    # --- Broken Correlation arm: l2_geometry ------------------------------------
    from ros2_anomaly.detectors.broken_correlation.geometry import scorers as geo_s
    from ros2_anomaly.detectors.broken_correlation.geometry import fusion as geo_f
    from ros2_anomaly.detectors.broken_correlation.geometry import features as geo_feat  # noqa: F401
    from ros2_anomaly.detectors.broken_correlation.geometry import conformal_wrapper as geo_cw

    for mod, prefix in ((geo_s, "scorers"), (geo_f, "fusion"), (geo_cw, "conformal")):
        for nm, obj in vars(mod).items():
            if inspect.isclass(obj) and obj.__module__ == mod.__name__ and not nm.startswith("_"):
                signature(f"l2_geometry/{prefix}.{nm}", obj)

    # --- Slow Drift arm: base bench + deep registries ---------------------------
    from ros2_anomaly.detectors.slow_drift.models import BASE_REGISTRY

    for name, cls in BASE_REGISTRY.items():
        signature(f"l3_bench/{name}", cls)

    for modname in ("deep_lstm_ae", "deep_prevseq", "deep_tcn", "deep_attention", "deep_svdd_seq"):
        try:
            m = importlib.import_module(new_module_name(f"ros2_l3_evidence.{modname}"))
        except Exception as err:  # torch missing, or something else
            OUT[f"l3_deep/{modname}"] = {"error_import": str(err)}
            continue
        for name, cls in getattr(m, "REGISTRY", {}).items():
            signature(f"l3_deep/{name}", cls)

    # --- sequential charts, regimes, fusion, duo --------------------------------
    for modname in ("gate", "regimes", "fusion", "duo", "lifecycle", "bench_l3"):
        m = importlib.import_module(new_module_name(f"ros2_l3_evidence.{modname}"))
        for nm, obj in vars(m).items():
            if inspect.isclass(obj) and obj.__module__ == m.__name__ and not nm.startswith("_"):
                signature(f"l3_{modname}/{nm}", obj)

    # --- Step arm: l1_detector --------------------------------------------------
    for modname in ("estimators", "series_detector", "multi_method", "detector", "config", "buffer"):
        m = importlib.import_module(new_module_name(f"ros2_l1_detector.{modname}"))
        for nm, obj in vars(m).items():
            if inspect.isclass(obj) and obj.__module__ == m.__name__ and not nm.startswith("_"):
                signature(f"l1_{modname}/{nm}", obj)

    json.dump(OUT, sys.stdout, indent=1, ensure_ascii=False, default=str)


if __name__ == "__main__":
    main()
