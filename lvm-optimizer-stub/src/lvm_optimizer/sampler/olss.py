"""sampler/olss.py — OLSS step-reduction lever (STUB)."""

from __future__ import annotations

from ..config import Olss
from ..registry import register_lever


@register_lever(category="sampler", name="olss", config_cls=Olss)
def olss(pipe, cfg: Olss, ctx):
    """Optimal Linear Subspace Search — reduce sampling steps.

    TODO: implement. Returns the pipe unchanged.
    """
    return pipe
