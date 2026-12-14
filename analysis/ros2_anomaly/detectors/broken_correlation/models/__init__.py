"""L2 window models: interface, registry, and built-in implementations."""

import importlib
import pkgutil

from ros2_anomaly.detectors.broken_correlation.models.base import WindowModel
from ros2_anomaly.detectors.broken_correlation.models.registry import available_models, get_model, register

# Auto-import every sibling module for its registration side effect, so
# adding a model never requires touching this file. Modules with missing
# optional deps (e.g. torch) are skipped silently and their models simply
# do not appear in the registry.
for _mod in pkgutil.iter_modules(__path__):
    if _mod.name in ("base", "registry"):
        continue
    try:
        importlib.import_module(f"{__name__}.{_mod.name}")
    except ImportError:
        pass

__all__ = ["WindowModel", "available_models", "get_model", "register"]
