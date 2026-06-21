"""Public Optimizer + optimize() (stub skeleton).

``optimize()`` resolves a profile (or explicit config) and applies it via
``Optimizer(cfg).apply(pipe)``. report()/save_recipe()/gates are omitted from the stub.
"""

from __future__ import annotations

from typing import Any, Optional

from . import profiles
from .config import OptimizationConfig
from .orchestrator import Orchestrator


class Optimizer:
    def __init__(self, config: OptimizationConfig) -> None:
        self.config = config
        self._orchestrator = Orchestrator(config)

    def apply(self, pipe) -> Any:
        return self._orchestrator.apply(pipe)


def optimize(
    pipe,
    *,
    profile: Optional[str] = "balanced",
    config: Optional[OptimizationConfig] = None,
    **overrides,
) -> Any:
    """Resolve a profile (or explicit config), apply it, return the pipe."""
    if config is None:
        if profile is None:
            raise ValueError("optimize() requires either profile= or config=.")
        config = profiles.get_profile(profile)

    for key, value in overrides.items():
        if not hasattr(config, key):
            raise TypeError(f"Unknown optimize() override: {key!r}")
        setattr(config, key, value)

    return Optimizer(config).apply(pipe)
