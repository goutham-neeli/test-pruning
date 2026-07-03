"""Runtime-category levers.

Levers in this category tune process/backend/global state (TF32 & matmul precision
flags, cuDNN autotune, Inductor knobs, VAE memory format) rather than a specific
module's algorithm. They run first in the canonical order so everything after sees
the tuned backend. Importing each lever module registers the lever (decorator side
effect) and gives us its co-located config to re-export. ``__all__`` is this
category's public config surface; the top-level package aggregates it.
"""

from __future__ import annotations

from .flags import BackendFlags  # noqa: F401  (re-export config + register lever on import)
from .vae import VaeTune  # noqa: F401  (re-export config + register lever on import)

__all__ = ["BackendFlags", "VaeTune"]
