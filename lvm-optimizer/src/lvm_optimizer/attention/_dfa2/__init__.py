"""Vendored **DiTFastAttnV2** machinery (arrow attention + head-wise caching + planner).

Not import-cheap: the submodules import torch (and, at call time, diffusers / FlexAttention),
so this package is imported **lazily** — only from inside the ``dfa2`` lever's ``apply``.
The optional ``dfav2`` FA3 fused kernel is imported lazily too (:mod:`.arrow`), so it is
never required unless ``kernel='dfav2'`` is selected.
"""

from __future__ import annotations

from .calibrate import calibrate_dfa2, plan_layer_step
from .plan import DfaPlan
from .processor import (
    DEFAULT_CANDIDATES,
    DfaRuntime,
    Flux2DfaAttnProcessor,
    Flux2ParallelDfaAttnProcessor,
)

__all__ = [
    "DfaPlan",
    "DfaRuntime",
    "Flux2DfaAttnProcessor",
    "Flux2ParallelDfaAttnProcessor",
    "DEFAULT_CANDIDATES",
    "calibrate_dfa2",
    "plan_layer_step",
]
