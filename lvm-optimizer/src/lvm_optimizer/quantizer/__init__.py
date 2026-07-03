"""Quantizer-category levers.

Levers in this category swap high-precision GEMMs for low-precision tensor-core
paths (weights and/or activations). Importing each lever module registers the lever
(decorator side effect) and gives us its co-located config to re-export. ``__all__``
is this category's public config surface; the top-level package aggregates it.
"""

from __future__ import annotations

from .fp8 import Fp8  # noqa: F401  (re-export config + register lever on import)

__all__ = ["Fp8"]
