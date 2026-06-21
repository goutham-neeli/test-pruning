"""Lever registry (stub skeleton).

A *lever* is a function ``fn(pipe, cfg, ctx) -> pipe`` registered under a
``(category, name)`` key with the config class it consumes. Levers self-register via
``@register_lever`` when their module is imported.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List

LeverFn = Callable[..., Any]

# category -> name -> Lever
_REGISTRY: Dict[str, Dict[str, "Lever"]] = {}


class MissingBackendError(ImportError):
    """Raised when an optional backend dependency is absent (with a pip install hint)."""


@dataclass(frozen=True)
class Lever:
    category: str
    name: str
    apply: LeverFn
    config_cls: type


def register_lever(category: str, name: str, config_cls: type):
    """Decorator that registers a lever and returns the function unchanged."""

    def decorator(fn: LeverFn) -> LeverFn:
        _REGISTRY.setdefault(category, {})[name] = Lever(category, name, fn, config_cls)
        return fn

    return decorator


def get_lever(category: str, name: str) -> "Lever":
    try:
        return _REGISTRY[category][name]
    except KeyError:
        raise KeyError(
            f"No lever registered for category={category!r} name={name!r}. "
            f"Available: {available_levers()}"
        ) from None


def available_levers() -> Dict[str, List[str]]:
    """Return ``{category: [lever names]}`` for every registered lever."""
    return {category: sorted(levers) for category, levers in _REGISTRY.items()}


def iter_levers() -> List["Lever"]:
    return [lever for levers in _REGISTRY.values() for lever in levers.values()]
