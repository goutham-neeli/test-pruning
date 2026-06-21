"""lvm_optimizer (stub) — API skeleton.

Same public surface as lvm-optimizer, but the levers are no-ops and the engine is
minimal (no quality gates, rollback, report, serialization, or hardware autodetect).
Use it as a template: fill in the lever bodies and the orchestrator/config logic.
"""

from __future__ import annotations

# --- config layer ---
from .config import (
    AOTI,
    Compile,
    Fora,
    LeverConfig,
    Olss,
    OptimizationConfig,
    QualityGate,
)

# --- lever registry ---
from .registry import Lever, MissingBackendError, available_levers, get_lever, register_lever

# --- warmup utility ---
from .warmup import warmup

# --- entry points ---
from .optimizer import Optimizer, optimize
from .orchestrator import IncompatibleLeversError
from .profiles import available_profiles

# --- register the levers (import side effect) ---
from . import caching, compiler, sampler  # noqa: F401,E402

try:
    from importlib.metadata import PackageNotFoundError, version

    try:
        __version__ = version("lvm-optimizer-stub")
    except PackageNotFoundError:
        __version__ = "0.0.0+unknown"
except Exception:
    __version__ = "0.0.0+unknown"

__all__ = [
    "optimize",
    "Optimizer",
    "OptimizationConfig",
    "LeverConfig",
    "Olss",
    "Fora",
    "Compile",
    "AOTI",
    "QualityGate",
    "register_lever",
    "available_levers",
    "get_lever",
    "Lever",
    "available_profiles",
    "warmup",
    "MissingBackendError",
    "IncompatibleLeversError",
    "__version__",
]
