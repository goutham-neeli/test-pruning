"""caching/fora.py — FORA feature-caching lever (STUB)."""

from __future__ import annotations

from ..config import Fora
from ..registry import register_lever


@register_lever(category="cacher", name="fora", config_cls=Fora)
def fora(pipe, cfg: Fora, ctx):
    """FORA feature caching across denoising steps.

    TODO: implement. Returns the pipe unchanged.
    """
    return pipe
