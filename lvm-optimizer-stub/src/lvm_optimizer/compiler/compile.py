"""compiler/compile.py — torch.compile lever (STUB)."""

from __future__ import annotations

from ..config import Compile
from ..registry import register_lever


@register_lever(category="compiler", name="compile", config_cls=Compile)
def compile_lever(pipe, cfg: Compile, ctx):
    """Compile pipe.transformer with torch.compile.

    TODO: implement. Returns the pipe unchanged.
    """
    return pipe
