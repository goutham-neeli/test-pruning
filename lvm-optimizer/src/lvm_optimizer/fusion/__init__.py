"""Fusion-category levers.

Levers in this category simplify the module graph at the *weight* level (e.g.
folding LoRA adapters into their base linears) so downstream quantizer/compiler
levers see plain modules. Importing each lever module registers the lever
(decorator side effect) and gives us its co-located config to re-export.
``__all__`` is this category's public config surface; the top-level package
aggregates it.
"""

from __future__ import annotations

from .lora import LoraFuse  # noqa: F401  (re-export config + register lever on import)

__all__ = ["LoraFuse"]
