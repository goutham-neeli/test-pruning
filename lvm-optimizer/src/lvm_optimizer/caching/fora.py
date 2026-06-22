"""caching/fora.py — FORA feature-caching lever (STUB, plan §6.2) + its config.

The ``Fora`` config lives here, next to the lever (co-located plugin layout): it
subclasses :class:`..config.CacherConfig` and is re-exported by ``caching/__init__``.
Marked ``experimental`` so the orchestrator warns that it is not yet functional.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from ..config import CacherConfig
from ..registry import register_lever


@dataclass
class Fora(CacherConfig):
    lever_name: ClassVar[str] = "fora"
    threshold: float = 0.08


@register_lever(
    category="cacher",
    name="fora",
    config_cls=Fora,
    status="experimental",
    supported_torch=">=2.8",
)
def fora(pipe, cfg: Fora, ctx):
    """FORA feature caching across denoising steps.

    TODO(maintainer): subclass :class:`..caching._base.BlockCache` with FORA's policy
    (``should_reuse`` = reuse when ``step % cfg.cache_interval != 0``; ``combine`` =
    return cached output verbatim) and call ``.install(pipe.transformer)`` here. These
    hooks + data-dependent control flow break ``torch.export``, so FORA is
    **incompatible with the 'aoti' lever** (enforced by the orchestrator, §8); it works
    with 'compile' but may cause graph breaks/recompiles. For now, no-op.
    """
    return pipe
