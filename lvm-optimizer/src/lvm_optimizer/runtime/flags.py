"""runtime/flags.py — global backend/precision tuning flags (sub1s_spec.md §4.E1).

Flips a handful of PyTorch/cuDNN/Inductor knobs that are cheap wins on H100 and cost
nothing in quality **for the bf16 inference path this library targets** (see the
lever docstring below for the one nuance: TF32 only ever touches fp32 matmuls).

This is the first lever in canonical category order (``runtime`` = 0, config.py
``_CATEGORY_ORDER``) so every later lever (attention/quantizer/compiler) runs with
the tuned backend already in place.

torch is not imported at module scope — only inside ``apply_backend_flags`` and the
lever function — so ``import lvm_optimizer`` stays cheap and works without torch
installed.
"""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from typing import Any, ClassVar, Dict

from ..config import RuntimeConfig
from ..registry import register_lever


@dataclass
class BackendFlags(RuntimeConfig):
    lever_name: ClassVar[str] = "backend_flags"
    allow_tf32: bool = True
    matmul_precision: str = "high"          # torch.set_float32_matmul_precision
    fp16_reduced_reduction: bool = True     # allow_fp16_reduced_precision_reduction (+bf16 twin)
    cudnn_benchmark: bool = True
    inductor_tweaks: bool = True


@register_lever(
    category="runtime",
    name="backend_flags",
    config_cls=BackendFlags,
    status="stable",
    supported_torch=">=2.8",
)
def backend_flags(pipe, cfg: BackendFlags, ctx):
    """Flip global PyTorch/cuDNN/Inductor tuning flags (see :func:`apply_backend_flags`).

    **This mutates process-global state**, not anything scoped to ``pipe``: every
    flag here lives on ``torch.backends.*`` or ``torch._inductor.config`` module
    singletons, so it affects *every* model/tensor op running in this process for
    its lifetime, not just this pipeline. Safe to call once at startup.

    Lossless-in-practice for the bf16 inference path this library targets: TF32
    (``allow_tf32``, ``matmul_precision``) only changes the internal precision of
    **fp32** matmul/convolution accumulation — it has zero effect on bf16/fp16
    tensor-core matmuls, which is the dtype this pipeline runs in end to end. It
    only matters for any residual fp32 math (e.g. a stray fp32 buffer or a
    reference/CPU-side comparison), where it trades a small amount of numerical
    precision for throughput — hence "lossless in practice" rather than exactly
    lossless in the general case. The reduced-precision-reduction flags are a
    similar trade limited to the *reduction* step of certain matmuls.

    Every individual flag set is best-effort (a failure warns and is skipped, never
    raises) since some are version-sensitive private APIs (Inductor config). What
    actually took effect is collected into a dict and stashed on
    ``pipe._lvmo_backend_flags`` for introspection/debugging.
    """
    applied = apply_backend_flags(
        allow_tf32=cfg.allow_tf32,
        matmul_precision=cfg.matmul_precision,
        fp16_reduced_reduction=cfg.fp16_reduced_reduction,
        cudnn_benchmark=cfg.cudnn_benchmark,
        inductor_tweaks=cfg.inductor_tweaks,
    )
    pipe._lvmo_backend_flags = applied
    return pipe


def apply_backend_flags(
    *,
    allow_tf32: bool = True,
    matmul_precision: str = "high",
    fp16_reduced_reduction: bool = True,
    cudnn_benchmark: bool = True,
    inductor_tweaks: bool = True,
) -> Dict[str, Any]:
    """Set global backend/precision flags; return what actually took effect.

    Parameters mirror :class:`BackendFlags`' fields 1:1 so a caller can pass either
    ``**dataclasses.asdict(cfg)`` (minus ``enabled``) or explicit kwargs. Every flag
    is set independently inside its own ``try/except`` — a missing attribute (older
    torch, no CUDA build, private Inductor API drift) warns and is skipped rather
    than aborting the rest.

    Parameters
    ----------
    allow_tf32 : bool
        Enable TF32 for CUDA matmul and cuDNN conv/matmul (fp32 ops only; no effect
        on bf16/fp16 tensor-core math).
    matmul_precision : str
        Passed to ``torch.set_float32_matmul_precision`` (``"highest"`` | ``"high"``
        | ``"medium"``); ``"high"`` allows TF32/bf16x3 reduced-precision fp32 matmul.
    fp16_reduced_reduction : bool
        Enable ``allow_fp16_reduced_precision_reduction`` (and its bf16 twin, when
        present) for CUDA matmul — lets the reduction step of a matmul run in a
        lower-precision accumulator for throughput.
    cudnn_benchmark : bool
        Enable cuDNN's autotuner (``torch.backends.cudnn.benchmark``); picks the
        fastest conv algorithm for the observed input shapes after a brief warmup.
        Worthwhile here because the deployment shape (1024x1024) is fixed.
    inductor_tweaks : bool
        Also set a handful of ``torch._inductor.config`` knobs (coordinate-descent
        tuning, epilogue fusion, conv-as-mm, and the on-disk FX graph cache for
        warm-restart compiles). Private API — every knob is individually guarded.

    Returns
    -------
    dict[str, Any]
        ``{flag_name: value}`` for every flag that was actually applied. Flags that
        failed or don't exist in the running torch are simply absent (a warning was
        already emitted for each).
    """
    import torch  # lazy: keep `import lvm_optimizer` torch-free

    applied: Dict[str, Any] = {}

    if allow_tf32:
        try:
            torch.backends.cuda.matmul.allow_tf32 = True
            applied["cuda.matmul.allow_tf32"] = True
        except Exception as e:
            warnings.warn(
                f"backend_flags: could not set cuda.matmul.allow_tf32 "
                f"({type(e).__name__}: {e}); skipping.",
                stacklevel=2,
            )
        try:
            torch.backends.cudnn.allow_tf32 = True
            applied["cudnn.allow_tf32"] = True
        except Exception as e:
            warnings.warn(
                f"backend_flags: could not set cudnn.allow_tf32 "
                f"({type(e).__name__}: {e}); skipping.",
                stacklevel=2,
            )

    if matmul_precision:
        try:
            torch.set_float32_matmul_precision(matmul_precision)
            applied["float32_matmul_precision"] = matmul_precision
        except Exception as e:
            warnings.warn(
                f"backend_flags: set_float32_matmul_precision({matmul_precision!r}) "
                f"failed ({type(e).__name__}: {e}); skipping.",
                stacklevel=2,
            )

    if fp16_reduced_reduction:
        try:
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
            applied["cuda.matmul.allow_fp16_reduced_precision_reduction"] = True
        except Exception as e:
            warnings.warn(
                f"backend_flags: could not set "
                f"cuda.matmul.allow_fp16_reduced_precision_reduction "
                f"({type(e).__name__}: {e}); skipping.",
                stacklevel=2,
            )
        # bf16 twin is newer and not present on every torch build; guarded separately.
        if hasattr(torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction"):
            try:
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
                applied["cuda.matmul.allow_bf16_reduced_precision_reduction"] = True
            except Exception as e:
                warnings.warn(
                    f"backend_flags: could not set "
                    f"cuda.matmul.allow_bf16_reduced_precision_reduction "
                    f"({type(e).__name__}: {e}); skipping.",
                    stacklevel=2,
                )

    if cudnn_benchmark:
        try:
            torch.backends.cudnn.benchmark = True
            applied["cudnn.benchmark"] = True
        except Exception as e:
            warnings.warn(
                f"backend_flags: could not set cudnn.benchmark "
                f"({type(e).__name__}: {e}); skipping.",
                stacklevel=2,
            )

    if inductor_tweaks:
        applied.update(_apply_inductor_tweaks())

    return applied


def _apply_inductor_tweaks() -> Dict[str, Any]:
    """Best-effort ``torch._inductor.config`` knobs (private API, version drift).

    Each knob is set in its own ``try/except`` so a rename/removal in one torch
    version doesn't take the others down with it. Includes enabling the on-disk FX
    graph cache (``fx_graph_cache`` + ``TORCHINDUCTOR_FX_GRAPH_CACHE=1``), which lets
    ``torch.compile`` skip re-tracing/re-autotuning identical graphs across process
    restarts (warm-restart compiles) — a real win for a fixed deployment shape.
    """
    applied: Dict[str, Any] = {}
    try:
        import torch._inductor.config as inductor_config
    except Exception as e:
        warnings.warn(
            f"backend_flags: torch._inductor.config unavailable "
            f"({type(e).__name__}: {e}); skipping inductor tweaks.",
            stacklevel=2,
        )
        return applied

    for name in ("coordinate_descent_tuning", "epilogue_fusion", "conv_1x1_as_mm"):
        try:
            setattr(inductor_config, name, True)
            applied[f"inductor.{name}"] = True
        except Exception as e:
            warnings.warn(
                f"backend_flags: torch._inductor.config.{name} unavailable in this "
                f"torch build ({type(e).__name__}: {e}); skipping.",
                stacklevel=2,
            )

    try:
        inductor_config.fx_graph_cache = True
        os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
        applied["inductor.fx_graph_cache"] = True
    except Exception as e:
        warnings.warn(
            f"backend_flags: could not enable the Inductor FX graph cache "
            f"({type(e).__name__}: {e}); skipping.",
            stacklevel=2,
        )

    return applied
