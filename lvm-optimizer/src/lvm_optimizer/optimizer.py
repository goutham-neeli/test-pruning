"""optimizer.py — public ``Optimizer`` class + ``optimize()`` entry point (plan §2.2).

Both entry points funnel into one code path: ``optimize()`` resolves a profile (or an
explicit config) into an :class:`OptimizationConfig`, then calls
``Optimizer(cfg).apply(pipe)``, which delegates to the :class:`Orchestrator`.
"""

from __future__ import annotations

from typing import Any, Optional

from . import profiles, registry
from .config import OptimizationConfig
from .orchestrator import Orchestrator


class Optimizer:
    """Explicit, reusable, inspectable optimizer over an :class:`OptimizationConfig`."""

    def __init__(
        self,
        config: OptimizationConfig,
        *,
        on_gate_fail: str = "stop",
        profile: bool = False,
    ) -> None:
        self.config = config
        self._orchestrator = Orchestrator(config, on_gate_fail=on_gate_fail, profile=profile)

    def apply(self, pipe) -> Any:
        """Apply the configured levers (ordered, gated, with rollback) to ``pipe``."""
        return self._orchestrator.apply(pipe)

    def report(self) -> dict:
        """What ran: ordering, per-lever timings, gate results, rollbacks, errors."""
        return self._orchestrator.report()

    # -- recipe persistence (plan §13.4) ------------------------------------ #
    def save_recipe(self, path: str) -> None:
        """Save a reproducible recipe (config + §13.2 metadata) to JSON.

        We persist the *recipe*, not the mutated model — ``load_recipe`` rebuilds the
        config so ``apply()`` reproduces the result. Refuses (rather than emitting a
        recipe that won't reload) if any active lever is non-serializable or not
        registered (plan §13.4).
        """
        blockers = []
        for lc in self.config.active_levers():
            try:
                lever = registry.get_lever(lc.category, lc.lever_name)
            except KeyError:
                blockers.append(f"{lc.category}/{lc.lever_name} (not registered)")
                continue
            if not lever.serializable:
                blockers.append(f"{lever.category}/{lever.name} (non-serializable)")
        if blockers:
            raise ValueError(
                "Cannot save a reproducible recipe; these active levers will not "
                "round-trip: " + ", ".join(blockers)
            )
        self.config.save(path)

    @classmethod
    def load_recipe(cls, path: str, **kwargs) -> "Optimizer":
        """Rebuild an :class:`Optimizer` from a saved recipe.

        ``**kwargs`` (e.g. ``on_gate_fail``, ``profile``) are forwarded to the
        constructor so ``load_recipe(path).apply(pipe)`` reproduces the result.
        """
        return cls(OptimizationConfig.load(path), **kwargs)


def optimize(
    pipe,
    *,
    profile: Optional[str] = "balanced",
    config: Optional[OptimizationConfig] = None,
    on_gate_fail: str = "stop",
    **overrides,
) -> Any:
    """One-shot, preset-driven optimization. The primary path for ~90% of users.

    Resolution order: an explicit ``config=`` wins; otherwise the named ``profile``
    is resolved into a config. ``**overrides`` set top-level ``OptimizationConfig``
    fields (e.g. ``device="cuda"``). Returns the optimized pipe; inspect what
    happened via a constructed :class:`Optimizer` and its ``report()`` if needed.
    """
    if config is None:
        if profile is None:
            raise ValueError("optimize() requires either profile= or config=.")
        config = profiles.get_profile(profile)

    for key, value in overrides.items():
        if not hasattr(config, key):
            raise TypeError(f"Unknown optimize() override: {key!r}")
        setattr(config, key, value)

    return Optimizer(config, on_gate_fail=on_gate_fail).apply(pipe)
