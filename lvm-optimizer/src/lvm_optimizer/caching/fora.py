"""caching/fora.py — FORA feature-caching lever (STUB, plan §6.2).

Marked ``experimental`` so the orchestrator warns that it is not yet functional.
"""

from __future__ import annotations

from ..config import Fora
from ..registry import register_lever


@register_lever(
    category="cacher",
    name="fora",
    config_cls=Fora,
    status="experimental",
    supported_torch=">=2.8",
)
def fora(pipe, cfg: Fora, ctx):
    """FORA feature caching across denoising steps.

    TODO(maintainer): register forward hooks on ``pipe.transformer`` blocks to reuse
    cached block outputs every ``cfg.cache_interval`` steps. These hooks +
    data-dependent control flow break ``torch.export``, so FORA is **incompatible
    with the 'aoti' lever** (enforced by the orchestrator, §8); it works with
    'compile' but may cause graph breaks/recompiles. For now, no-op.
    """
    return pipe
