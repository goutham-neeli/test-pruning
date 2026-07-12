"""lvm_optimizer (`lvmo`) — optimization library for latent video & image diffusion models.

Public API (plan §4): one-shot ``optimize(pipe, profile=...)`` or the explicit
``Optimizer(cfg).apply(pipe)``, typed per-lever configs in category slots, a quality
gate, and a standalone ``warmup`` utility.

``import lvm_optimizer`` stays cheap and never imports a heavy/optional backend at
module load (plan §13.1): the levers self-register on import (a cheap side effect),
but each imports torch/diffusers only inside its ``apply()``.
"""

from __future__ import annotations

# --- config infrastructure (plan §4) ---
# config.py holds only the infra (LeverConfig, the per-category bases, QualityGate,
# OptimizationConfig). Concrete lever configs are co-located with their levers and
# re-exported by their subpackages (below).
from . import config
from .config import *  # noqa: F401,F403

# --- lever registry (plan §2.3) ---
from .registry import Lever, MissingBackendError, available_levers, get_lever, register_lever

# --- hardware autodetect (plan §5.2) ---
from .hardware import HardwareInfo, detect

# --- warmup utility (plan §7) ---
from .warmup import warmup

# --- orchestration entry points (plan §2.2) ---
from .optimizer import Optimizer, optimize
from .orchestrator import IncompatibleLeversError
from .profiles import available_profiles

# --- levers: register them (import side effect) and re-export their co-located
#     configs into the package namespace. Each subpackage star-export is its config
#     surface (subpackage.__all__); the module refs are kept for the __all__ math.
from . import attention, caching, compiler, fusion, merging, pipeline, quantizer, runtime, sampler  # noqa: F401,E402
from .sampler import *  # noqa: F401,F403,E402
from .merging import *  # noqa: F401,F403,E402
from .caching import *  # noqa: F401,F403,E402
from .attention import *  # noqa: F401,F403,E402
from .quantizer import *  # noqa: F401,F403,E402
from .fusion import *  # noqa: F401,F403,E402
from .runtime import *  # noqa: F401,F403,E402
from .pipeline import *  # noqa: F401,F403,E402
from .compiler import *  # noqa: F401,F403,E402

# Version is derived from git tags via setuptools-scm; falls back when run from a
# source tree without an installed dist (plan §9.1).
from .config import _pkg_version as _pkg_version

__version__ = _pkg_version()

# Stable core API (kept as a literal list so type checkers see these re-exports).
__all__ = [
    # entry points
    "optimize",
    "Optimizer",
    # registry
    "register_lever",
    "available_levers",
    "get_lever",
    "Lever",
    # profiles
    "available_profiles",
    # hardware
    "detect",
    "HardwareInfo",
    # utilities
    "warmup",
    # errors
    "MissingBackendError",
    "IncompatibleLeversError",
    # meta
    "__version__",
]

# Config surface is aggregated from the infra module plus each lever subpackage, so
# this file never changes when a lever is added (edit the lever module + its
# subpackage __all__). The `__all__ += module.__all__` form keeps it type-checkable.
__all__ += config.__all__
__all__ += sampler.__all__ + caching.__all__ + attention.__all__ + compiler.__all__
__all__ += quantizer.__all__ + fusion.__all__ + runtime.__all__ + pipeline.__all__
__all__ += merging.__all__
