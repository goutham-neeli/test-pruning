"""Lever registry.

A *lever* is one optimization (e.g. ``compile``, ``aoti``). Each lever is a plain
function ``fn(pipe, cfg, ctx) -> pipe`` registered under a ``(category, name)`` key
together with the typed config class it consumes. The orchestrator looks levers up
by category/name and calls ``Lever.apply``.

This module is intentionally dependency-free (no torch import) so that
``import lvm_optimizer`` stays cheap — see detailed_plan.md §13.1.

Design notes:
- Levers carry ``status`` and ``supported_torch`` so the orchestrator can run the
  per-lever preflight / experimental-warning behaviour required by plan §13.5.
  In Phase 1 no levers are registered yet, so ``available_levers()`` returns ``{}``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List

# A lever is a callable: (pipe, cfg, ctx) -> pipe
LeverFn = Callable[..., Any]

# category -> name -> Lever
_REGISTRY: Dict[str, Dict[str, "Lever"]] = {}


class MissingBackendError(ImportError):
    """Raised when an optional backend dependency is absent.

    Lives in this foundational module so both the orchestrator and (future) lever
    modules can raise it. Carries an actionable ``pip install lvm-optimizer[...]``
    hint instead of a bare ``ImportError`` (plan §13.1).
    """


@dataclass(frozen=True)
class Lever:
    """A registered optimization lever.

    Attributes:
        category: lever category, e.g. ``"compiler"``. Drives ordering (§5.1).
        name: lever name unique within its category, e.g. ``"compile"``.
        apply: the implementation, ``fn(pipe, cfg, ctx) -> pipe``.
        config_cls: the ``LeverConfig`` subclass this lever consumes.
        status: ``"stable" | "experimental" | "deprecated"`` (plan §13.5).
        supported_torch: human-readable supported torch range, e.g. ``">=2.8"``.
            ``None`` means "unspecified"; the lever's preflight may still check.
        serializable: whether re-applying this lever from saved config reproduces the
            result (plan §13.4). ``True`` for config-driven levers; a future
            calibrated/non-reproducible lever sets ``False`` so ``save_recipe``
            refuses rather than emitting a recipe that won't reload.
    """

    category: str
    name: str
    apply: LeverFn
    config_cls: type
    status: str = "stable"
    supported_torch: str | None = None
    serializable: bool = True


def register_lever(
    category: str,
    name: str,
    config_cls: type,
    *,
    status: str = "stable",
    supported_torch: str | None = None,
    serializable: bool = True,
) -> Callable[[LeverFn], LeverFn]:
    """Decorator that registers a lever and returns the function unchanged.

    Usage::

        @register_lever(category="compiler", name="compile", config_cls=Compile)
        def compile_lever(pipe, cfg, ctx):
            ...
            return pipe
    """

    def decorator(fn: LeverFn) -> LeverFn:
        lever = Lever(
            category=category,
            name=name,
            apply=fn,
            config_cls=config_cls,
            status=status,
            supported_torch=supported_torch,
            serializable=serializable,
        )
        _REGISTRY.setdefault(category, {})[name] = lever
        return fn

    return decorator


def get_lever(category: str, name: str) -> Lever:
    """Look up a registered lever, raising a clear ``KeyError`` if absent."""
    try:
        return _REGISTRY[category][name]
    except KeyError:
        raise KeyError(
            f"No lever registered for category={category!r} name={name!r}. "
            f"Available: {available_levers()}"
        ) from None


def available_levers() -> Dict[str, List[str]]:
    """Return ``{category: [lever names]}`` for every registered lever.

    Returns ``{}`` in the Phase 1 scaffold (no lever modules imported yet).
    """
    return {category: sorted(levers) for category, levers in _REGISTRY.items()}


def iter_levers() -> List[Lever]:
    """Return every registered :class:`Lever` (flat list)."""
    return [lever for levers in _REGISTRY.values() for lever in levers.values()]
