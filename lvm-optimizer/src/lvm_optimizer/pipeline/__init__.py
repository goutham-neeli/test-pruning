"""Pipeline-category levers.

Levers in this category restructure the pipeline's denoise loop itself (e.g.
merging the two per-step CFG transformer calls into one batched forward) rather
than wrapping a module. Importing each lever module registers the lever (decorator
side effect) and gives us its co-located config to re-export. ``__all__`` is this
category's public config surface; the top-level package aggregates it.
"""

from __future__ import annotations

from .batched_cfg import BatchedCfg  # noqa: F401  (re-export config + register lever on import)

__all__ = ["BatchedCfg"]
