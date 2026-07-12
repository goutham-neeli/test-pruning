"""Attention-backend levers.

Levers in this category swap the model's scaled-dot-product attention for a faster
backend. Importing each lever module registers the lever (decorator side effect) and
gives us its co-located config to re-export. ``__all__`` is this category's public
config surface; the top-level package aggregates it.
"""

from __future__ import annotations

from .sageattn import SageAttention2  # noqa: F401  (re-export config + register lever on import)
from .spargeattn import SpargeAttention2  # noqa: F401  (re-export config + register lever on import)
from .dfa2 import DiTFastAttn2  # noqa: F401  (re-export config + register lever on import)

__all__ = ["SageAttention2", "SpargeAttention2", "DiTFastAttn2"]
