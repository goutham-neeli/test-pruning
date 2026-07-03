"""runtime/vae.py — VAE decode-path tuning (sub1s_spec.md §4.E2).

Flux2's VAE (an AutoencoderKL) is conv-heavy, and decode runs once per image (plan
§1.10). Three cheap, lossless tweaks help it on a fixed-shape H100 deployment:
``channels_last`` memory format (NHWC is the native layout NVIDIA's conv kernels
target on Tensor Cores), and dropping the slicing/tiling memory-saving paths that
diffusers enables by default — irrelevant trade-offs on an 80GB H100 where latency,
not memory, is the constraint.

Pair with the ``compiler/compile`` lever's ``targets=["transformer", "vae.decode"]``
(already supported there — this module does not reimplement compilation) for the
combined decode-compile win.

torch is only imported inside ``apply_vae_tune`` (for the ``channels_last`` call), so
``import lvm_optimizer`` stays torch-free.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, ClassVar, Dict

from ..config import RuntimeConfig
from ..registry import register_lever


@dataclass
class VaeTune(RuntimeConfig):
    lever_name: ClassVar[str] = "vae_tune"
    channels_last: bool = True
    disable_slicing: bool = True
    disable_tiling: bool = True


@register_lever(
    category="runtime",
    name="vae_tune",
    config_cls=VaeTune,
    status="stable",
    supported_torch=">=2.8",
)
def vae_tune(pipe, cfg: VaeTune, ctx):
    """Tune ``pipe.vae`` for latency on a fixed-shape H100 deployment.

    Best-effort like every runtime lever: if ``pipe`` has no ``vae``, this warns and
    no-ops rather than raising. Pair with the ``compile`` lever's
    ``targets=["transformer", "vae.decode"]`` (see ``compiler/compile.py`` — do not
    reimplement compilation here) for the decode-compile win on top of this tuning.
    """
    apply_vae_tune(
        pipe,
        channels_last=cfg.channels_last,
        disable_slicing=cfg.disable_slicing,
        disable_tiling=cfg.disable_tiling,
    )
    return pipe


def apply_vae_tune(
    pipe: Any,
    *,
    channels_last: bool = True,
    disable_slicing: bool = True,
    disable_tiling: bool = True,
) -> Dict[str, bool]:
    """Apply VAE-specific runtime tuning to ``pipe.vae``.

    Parameters
    ----------
    pipe : Any
        The diffusers pipeline. Read-only except for its ``vae`` attribute, which is
        mutated in place (``.to(memory_format=...)`` and the slicing/tiling toggles).
    channels_last : bool
        Convert the VAE to ``torch.channels_last`` memory format — NHWC is the layout
        NVIDIA's conv kernels target on Tensor Cores, so this is a measurable win for
        a conv-heavy decoder. ``Module.to(memory_format=...)`` is itself safe to call
        on any module (it only touches 4-D-or-higher parameters/buffers), but this is
        still wrapped in a ``try/except`` — VAE variants can carry non-standard
        submodules where a conversion misbehaves, and this lever must never raise.
    disable_slicing : bool
        Call ``vae.disable_slicing()`` if present. diffusers' slicing decodes the
        batch one image at a time to save memory; on an 80GB H100 with the batch
        sizes here, latency matters far more than memory, so this trades memory
        headroom you don't need for a faster decode.
    disable_tiling : bool
        Call ``vae.disable_tiling()`` if present. Same trade-off as slicing, but for
        spatial tiling of large images — irrelevant at this pipeline's fixed 1024x1024
        resolution.

    Returns
    -------
    dict[str, bool]
        ``{knob_name: True}`` for every tweak that actually took effect (empty if
        ``pipe`` has no ``vae``, or if the individual method/conversion wasn't
        available).
    """
    applied: Dict[str, bool] = {}
    vae = getattr(pipe, "vae", None)
    if vae is None:
        warnings.warn(
            "vae_tune: pipe has no 'vae' attribute; skipping (no-op).", stacklevel=2
        )
        return applied

    if channels_last:
        try:
            import torch  # lazy: keep `import lvm_optimizer` torch-free

            vae.to(memory_format=torch.channels_last)
            applied["channels_last"] = True
        except Exception as e:
            warnings.warn(
                f"vae_tune: converting the VAE to channels_last failed "
                f"({type(e).__name__}: {e}); leaving its memory format unchanged.",
                stacklevel=2,
            )

    if disable_slicing:
        fn = getattr(vae, "disable_slicing", None)
        if callable(fn):
            try:
                fn()
                applied["disable_slicing"] = True
            except Exception as e:
                warnings.warn(
                    f"vae_tune: vae.disable_slicing() failed "
                    f"({type(e).__name__}: {e}); leaving slicing as-is.",
                    stacklevel=2,
                )
        else:
            warnings.warn(
                "vae_tune: vae has no disable_slicing(); skipping.", stacklevel=2
            )

    if disable_tiling:
        fn = getattr(vae, "disable_tiling", None)
        if callable(fn):
            try:
                fn()
                applied["disable_tiling"] = True
            except Exception as e:
                warnings.warn(
                    f"vae_tune: vae.disable_tiling() failed "
                    f"({type(e).__name__}: {e}); leaving tiling as-is.",
                    stacklevel=2,
                )
        else:
            warnings.warn(
                "vae_tune: vae has no disable_tiling(); skipping.", stacklevel=2
            )

    return applied
