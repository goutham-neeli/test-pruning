"""compiler/aoti.py — AOTInductor lever (STUB)."""

from __future__ import annotations

from ..config import AOTI
from ..registry import register_lever


@register_lever(category="compiler", name="aoti", config_cls=AOTI)
def aoti_lever(pipe, cfg: AOTI, ctx):
    """Export + AOT-compile the transformer to a .pt2 and swap in a runner.

    TODO: implement (torch.export, aoti_compile_and_package, AOTIRunner,
    build_flux2_example_inputs). Returns the pipe unchanged.
    """
    return pipe
