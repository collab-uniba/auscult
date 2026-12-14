"""Name-based registry of L2 window models."""

from __future__ import annotations

_REGISTRY: dict[str, type] = {}


def register(name: str):
    """Class decorator: register a WindowModel implementation under `name`."""

    def decorator(cls: type) -> type:
        if name in _REGISTRY:
            raise ValueError(f"model '{name}' already registered ({_REGISTRY[name]!r})")
        _REGISTRY[name] = cls
        return cls

    return decorator


def get_model(name: str, **kwargs):
    """Instantiate a registered model by name."""
    if name not in _REGISTRY:
        raise KeyError(
            f"unknown model '{name}' (available: {available_models()})"
        )
    return _REGISTRY[name](**kwargs)


def available_models() -> list[str]:
    return sorted(_REGISTRY)
