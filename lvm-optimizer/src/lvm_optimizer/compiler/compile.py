"""compiler/compile.py — torch.compile lever (IMPLEMENTED, plan §6.3).

Compiles each component in ``cfg.targets`` — ``"transformer"`` by default, plus any of
``"vae.decode"`` / ``"vae.encode"`` / ``"<attr>.<method>"`` you add. The transformer
uses regional compilation when available (compile one repeated block, reuse kernels);
everything else is a generic ``torch.compile`` of that attribute. Then warms whatever
compiled.

torch is imported inside ``apply`` (plan §13.1) so ``import lvm_optimizer`` is cheap.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import ClassVar, List

from ..config import CompilerConfig
from ..registry import register_lever
from ._common import resolve_callable, warmup_components


@dataclass
class Compile(CompilerConfig):
    lever_name: ClassVar[str] = "compile"
    mode: str = "max-autotune"          # or "reduce-overhead", "default"
    fullgraph: bool = True
    dynamic: bool = False               # static shapes => best perf for fixed H/W
    regional: bool = True               # compile one transformer block, reuse kernels
    # Components to compile. "transformer" is special-cased (regional); others are a
    # generic torch.compile of pipe.<dotted.attr> (e.g. "vae.decode", "vae.encode").
    targets: List[str] = field(default_factory=lambda: ["transformer"])


@register_lever(
    category="compiler",
    name="compile",
    config_cls=Compile,
    status="stable",
    supported_torch=">=2.8",
)
def compile_lever(pipe, cfg: Compile, ctx):
    """Compile each ``cfg.targets`` component with ``torch.compile``.

    Defaults: ``mode="max-autotune"`` with static shapes (``dynamic=False``) for the
    best kernels on a fixed deployment H/W, ``fullgraph=True`` to surface graph breaks.
    Per-component compile is best-effort (a failure warns and is skipped). The first
    compiled call is slow (JIT + autotune); ``cfg.warmup`` absorbs it before traffic.
    """
    import torch  # lazy (plan §13.1)

    # Best-effort QKV fusion (DiT/MMDiT speedup), once. Flux2's parallel attention
    # already fuses QKV, so this may no-op or raise — keep it non-fatal.
    if hasattr(pipe, "fuse_qkv_projections"):
        try:
            pipe.fuse_qkv_projections()
        except Exception as e:
            warnings.warn(f"fuse_qkv_projections skipped: {e}", stacklevel=2)

    compiled = [c for c in cfg.targets if _compile_component(pipe, c, cfg, torch)]

    if cfg.warmup and compiled:
        # Warm exactly what we compiled, calling each module directly with the inputs
        # from config.example_inputs (falling back to the hardcoded default); a warmup
        # hiccup won't undo a good compile.
        warmup_components(pipe, compiled, ctx.config.resolve_example_inputs(), num_runs=cfg.warmup_runs)
    return pipe


def _compile_component(pipe, component: str, cfg: Compile, torch) -> bool:
    """Compile one component in place. Returns True if it was compiled."""
    if component == "transformer":
        transformer = getattr(pipe, "transformer", None)
        if transformer is None:
            warnings.warn("compile target 'transformer' not found; skipping.", stacklevel=2)
            return False
        if cfg.regional and hasattr(transformer, "compile_repeated_blocks"):
            # Regional: compile one repeated block, reuse kernels across the stack
            # (~7x faster cold-start). diffusers forwards these kwargs to torch.compile.
            transformer.compile_repeated_blocks(
                mode=cfg.mode, fullgraph=cfg.fullgraph, dynamic=cfg.dynamic
            )
        else:
            if cfg.regional:
                warnings.warn(
                    "regional=True but the transformer has no compile_repeated_blocks(); "
                    "falling back to full-module torch.compile.",
                    stacklevel=2,
                )
            pipe.transformer = torch.compile(
                transformer, mode=cfg.mode, fullgraph=cfg.fullgraph, dynamic=cfg.dynamic
            )
        return True

    # Generic: compile pipe.<dotted.attr> in place (e.g. vae.decode / vae.encode).
    owner, attr, target = resolve_callable(pipe, component)
    if target is None:
        warnings.warn(f"compile target {component!r} not found on pipe; skipping.", stacklevel=2)
        return False
    try:
        setattr(
            owner,
            attr,
            torch.compile(target, mode=cfg.mode, fullgraph=cfg.fullgraph, dynamic=cfg.dynamic),
        )
        return True
    except Exception as e:
        warnings.warn(f"compile of {component!r} skipped: {e}", stacklevel=2)
        return False
