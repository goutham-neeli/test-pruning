"""compiler/compile.py — torch.compile lever (IMPLEMENTED, plan §6.3).

Compiles ``pipe.transformer`` (the hot path, ~all the FLOPs), optionally the VAE
decoder. Uses regional compilation when available (compile one repeated block and
reuse kernels) to slash cold-start while keeping ~all runtime gains.

torch is imported inside ``apply`` (plan §13.1) so ``import lvm_optimizer`` is cheap.
"""

from __future__ import annotations

import warnings

from ..config import Compile
from ..registry import MissingBackendError, register_lever
from ..warmup import warmup


@register_lever(
    category="compiler",
    name="compile",
    config_cls=Compile,
    status="stable",
    supported_torch=">=2.8",
)
def compile_lever(pipe, cfg: Compile, ctx):
    """Compile the transformer with ``torch.compile``.

    Defaults: ``mode="max-autotune"`` with static shapes (``dynamic=False``) for the
    best kernels on a fixed deployment H/W, ``fullgraph=True`` to surface graph
    breaks. Optional steps (QKV fusion, VAE compile) are best-effort and degrade to
    a working compiled transformer rather than crashing. The first compiled call is
    slow (JIT + autotune); ``cfg.warmup`` absorbs it before real traffic.
    """
    torch = _require_torch()
    _warn_if_old_torch(torch)
    _warn_if_not_cuda(ctx)

    transformer = pipe.transformer

    # Best-effort QKV fusion (DiT/MMDiT speedup). Flux2's parallel attention already
    # fuses QKV (``_supports_qkv_fusion = False``), so this may no-op or raise — keep
    # it non-fatal.
    if hasattr(pipe, "fuse_qkv_projections"):
        try:
            pipe.fuse_qkv_projections()
        except Exception as e:
            warnings.warn(f"fuse_qkv_projections skipped: {e}", stacklevel=2)

    if cfg.regional and hasattr(transformer, "compile_repeated_blocks"):
        # Regional compilation: compile ONE repeated block, reuse kernels across the
        # stack (~7x faster cold-start on H100). diffusers exposes this on models that
        # declare ``_repeated_blocks`` (Flux2 does) and forwards kwargs verbatim to
        # torch.compile, so mode/dynamic are honored here too.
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

    if cfg.compile_vae and hasattr(pipe, "vae"):
        try:
            pipe.vae.decode = torch.compile(
                pipe.vae.decode, mode=cfg.mode, fullgraph=cfg.fullgraph, dynamic=cfg.dynamic
            )
        except Exception as e:
            warnings.warn(f"VAE decode compile skipped: {e}", stacklevel=2)

    if cfg.warmup:
        warmup(
            pipe,
            num_runs=cfg.warmup_runs,
            height=ctx.height,
            width=ctx.width,
            steps=ctx.steps or 4,
            ctx=ctx,
        )
    return pipe


def _require_torch():
    try:
        import torch

        return torch
    except Exception as e:
        raise MissingBackendError(
            "The 'compile' lever requires PyTorch: pip install lvm-optimizer"
        ) from e


def _warn_if_old_torch(torch) -> None:
    try:
        major, minor = (int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
        if (major, minor) < (2, 8):
            warnings.warn(
                f"torch {torch.__version__} < 2.8; the compile/aoti levers target "
                ">=2.8 and may behave differently.",
                stacklevel=2,
            )
    except Exception:
        pass


def _warn_if_not_cuda(ctx) -> None:
    # Device-capability preflight (plan §13.5): torch.compile targets GPU.
    device = getattr(ctx, "device", None)
    if device != "cuda":
        warnings.warn(
            f"compile lever: device is {device!r}, not 'cuda'. torch.compile works on "
            "CPU but yields little/no benefit; compile on the GPU it will run on.",
            stacklevel=2,
        )
