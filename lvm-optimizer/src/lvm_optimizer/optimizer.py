"""optimizer.py — public ``Optimizer`` class + ``optimize()`` entry point (plan §2.2).

Both entry points funnel into one code path: ``optimize()`` resolves a profile (or an
explicit config) into an :class:`OptimizationConfig`, then calls
``Optimizer(cfg).apply(pipe)``, which delegates to the :class:`Orchestrator`.
"""

from __future__ import annotations

import warnings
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
        measure: bool = False,
        profile: Optional[bool] = None,   # deprecated alias for `measure`
    ) -> None:
        if profile is not None:
            warnings.warn(
                "Optimizer(profile=...) is deprecated; use measure=... "
                "(turns on per-lever latency profiling).",
                DeprecationWarning,
                stacklevel=2,
            )
            measure = profile
        self.config = config
        self._orchestrator = Orchestrator(config, on_gate_fail=on_gate_fail, measure=measure)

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

        ``**kwargs`` (e.g. ``on_gate_fail``, ``measure``) are forwarded to the
        constructor so ``load_recipe(path).apply(pipe)`` reproduces the result.
        """
        return cls(OptimizationConfig.load(path), **kwargs)


def optimize(
    pipe,
    *,
    profile: Optional[str] = "balanced",
    config: Optional[OptimizationConfig] = None,
    on_gate_fail: str = "stop",
    measure: bool = False,
    return_report: bool = False,
    **overrides,
) -> Any:
    """One-shot, preset-driven optimization. The primary path for ~90% of users.

    Resolution order: an explicit ``config=`` wins; otherwise the named ``profile``
    is resolved into a config. ``**overrides`` set top-level ``OptimizationConfig``
    fields (e.g. ``device="cuda"``).

    ``profile`` is the preset **name** (``"quality"``/``"balanced"``/``"max"``), not a
    toggle. To profile each lever's before/after latency, pass ``measure=True`` (it
    runs extra throwaway inferences, so it's off by default). A configured
    ``quality_gate`` turns measurement on regardless.

    Returns the optimized pipe. Pass ``return_report=True`` to get
    ``(pipe, report)`` instead — the report is the same dict as ``Optimizer.report()``
    (ordering, per-lever applied/rolled_back/error, gate results), which is the only
    way to see a lever that failed and rolled back (those are not printed).
    """
    if isinstance(profile, bool):
        raise TypeError(
            "optimize(profile=...) takes a preset NAME (str), e.g. 'balanced'. To turn "
            "on per-lever latency profiling, use optimize(..., measure=True)."
        )
    if config is None:
        if profile is None:
            raise ValueError("optimize() requires either profile= or config=.")
        config = profiles.get_profile(profile)

    for key, value in overrides.items():
        if not hasattr(config, key):
            raise TypeError(f"Unknown optimize() override: {key!r}")
        setattr(config, key, value)

    optimizer = Optimizer(config, on_gate_fail=on_gate_fail, measure=measure)
    result = optimizer.apply(pipe)
    if return_report:
        return result, optimizer.report()
    return result
