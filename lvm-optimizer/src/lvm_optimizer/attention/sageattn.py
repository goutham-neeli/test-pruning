"""attention/sageattn.py — SageAttention2++ attention-backend lever + its config.

Swaps the model's scaled-dot-product attention for an accurate 8-bit kernel
(**INT8** QK quantization, low-bit PV — SageAttention2++, arXiv:2505.21136). The
backend is selected by GPU architecture, and in **both** cases it is *our own*
vendored code — no dependency on the ``sageattention`` PyPI package and no
``setup.py install``:

* **Hopper, sm_90 (H100)** → the real **FP8-PV CUDA** kernel
  (``sageattn_qk_int8_pv_fp8_cuda_sm90``): INT8 QK · per-channel FP8 V · TMA + WGMMA,
  fp32+fp32 accumulation. The CUDA sources are vendored under ``_sm90/csrc/`` and
  **JIT-compiled** on first use via ``torch.utils.cpp_extension.load`` (needs nvcc).
  This matches SageAttention's sm_90 path exactly.
* **Ampere/Ada (sm_80/sm_86/sm_89)** → a standalone **INT8-QK / FP16-PV Triton**
  kernel (:mod:`._kernels`), which JIT-compiles via Triton (no nvcc needed).

Integration is the plug-and-play SDPA swap: we replace
``torch.nn.functional.scaled_dot_product_attention`` with an adapter that routes
supported calls through the Sage backend and **transparently falls back** to PyTorch's
own SDPA for anything it can't handle (odd dtype/shape, ``dropout_p>0``, head_dim>128,
an explicit ``attn_mask`` on the CUDA path, …). The original SDPA is saved and a
restore handle is attached to the model, so the swap is reversible.

``torch`` / ``triton`` and the CUDA build are touched only inside ``apply`` (and the
lazily-imported backends), so ``import lvm_optimizer`` stays torch-free.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, ClassVar

from ..config import AttentionConfig
from ..registry import MissingBackendError, register_lever

# Module/attribute names used to stash reversal state on the patched function & model.
_PATCH_FLAG = "_lvmo_sage_sdpa"
_ORIG_ATTR = "_lvmo_orig_sdpa"
_HANDLE_ATTR = "_lvmo_sageattn"


@dataclass
class SageAttention2(AttentionConfig):
    """Config for the SageAttention2++ backend (category ``attention``).

    ``fallback`` is inherited from :class:`..config.AttentionConfig`.
    """

    lever_name: ClassVar[str] = "sageattn2"
    smooth_k: bool = True                  # subtract the per-head K mean before quantizing (accuracy)
    qk_quant_gran: str = "per_thread"      # INT8 QK granularity on the sm_90 CUDA path:
                                           # "per_thread" (default, most accurate) or "per_warp"


@register_lever(
    category="attention",
    name="sageattn2",
    config_cls=SageAttention2,
    status="experimental",
    supported_torch=">=2.8",
)
def sageattention2(pipe, cfg: SageAttention2, ctx):
    """Install the SageAttention2++ SDPA backend on ``pipe`` (see :func:`apply_sageattn`).

    Patches the denoiser's attention (``pipe.transformer`` when present, else ``pipe``).
    Incompatible with the 'aoti' compiler (``torch.export`` can't trace the kernel / the
    global SDPA swap, §8); works with 'compile' (the attention kernel needs
    non-cudagraph mode and may introduce graph breaks).
    """
    model = getattr(pipe, "transformer", pipe)
    apply_sageattn(
        model,
        smooth_k=cfg.smooth_k,
        qk_quant_gran=cfg.qk_quant_gran,
        fallback=cfg.fallback,
        hardware=getattr(ctx, "hardware", None),
    )
    return pipe


def apply_sageattn(
    model,
    *,
    smooth_k: bool = True,
    qk_quant_gran: str = "per_thread",
    fallback: bool = True,
    hardware: Any = None,
):
    """Swap ``torch.nn.functional.scaled_dot_product_attention`` for the Sage backend.

    Selects the backend by GPU arch: the **FP8-PV CUDA** kernel on Hopper (sm_90, H100),
    else the **FP16-PV Triton** kernel on Ampere/Ada (see module docstring).

    Parameters
    ----------
    model :
        The module the swap is associated with (used to attach the restore handle, e.g.
        ``pipe.transformer``). The patch itself is process-global, as is standard for
        SDPA-replacement attention backends.
    smooth_k :
        Subtract the per-head K mean before INT8 quantization (improves accuracy).
    qk_quant_gran :
        INT8 QK granularity for the sm_90 CUDA path: ``"per_thread"`` or ``"per_warp"``.
    fallback :
        When ``True`` (default), calls the Sage backend can't serve are routed to the
        original SDPA instead of raising — making the global swap safe pipeline-wide.
    hardware :
        Optional :class:`..hardware.HardwareInfo`; used only for the arch check. The
        true compute capability is read from torch when available.

    Returns the restore handle (also stored on ``model``); call :func:`disable_sageattn`
    to revert.
    """
    import torch
    import torch.nn.functional as F

    if not torch.cuda.is_available():
        raise MissingBackendError(
            "SageAttention2 requires a CUDA GPU (H100 / any Ampere+ device)."
        )

    cc = _compute_capability(torch, hardware)
    if cc is not None and cc[0] < 8:
        raise MissingBackendError(
            f"SageAttention2 needs compute capability >= 8.0 (Ampere+); got {cc[0]}.{cc[1]}."
        )

    # Pick the backend for this arch. `backend(query, key, value, is_causal, scale, attn_mask)`
    # returns the attention output; `backend_supports_mask` says whether it accepts an
    # explicit attn_mask (the CUDA sm_90 kernel does not — it does dense/causal only).
    backend, backend_supports_mask, kernel_name = _select_backend(
        torch, cc, smooth_k=smooth_k, qk_quant_gran=qk_quant_gran, fallback=fallback
    )

    # Don't nest-wrap: if SDPA is already ours, recover the true original first.
    current = F.scaled_dot_product_attention
    orig_sdpa = getattr(current, _ORIG_ATTR, current)

    fp_dtypes = (torch.float16, torch.bfloat16)
    latched = [False]  # once the kernel fails (e.g. unvalidated arch / build drift), stop using it

    def sage_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
        unservable = (attn_mask is not None and not backend_supports_mask) or not _supported(
            query, key, value, attn_mask, dropout_p, is_causal, fp_dtypes
        )
        if latched[0] or (fallback and unservable):
            return _call_orig(orig_sdpa, query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa)
        try:
            return backend(query, key, value, is_causal, scale, attn_mask)
        except Exception as e:
            if not fallback:
                raise
            latched[0] = True  # latch off for the rest of the run; don't retry a failing kernel
            warnings.warn(
                f"SageAttention2 {kernel_name} kernel failed ({type(e).__name__}: {e}); "
                "falling back to torch SDPA for the rest of this run.",
                stacklevel=2,
            )
            return _call_orig(orig_sdpa, query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa)

    setattr(sage_sdpa, _PATCH_FLAG, True)
    setattr(sage_sdpa, _ORIG_ATTR, orig_sdpa)
    F.scaled_dot_product_attention = sage_sdpa

    handle = {"orig": orig_sdpa, "patched": sage_sdpa, "smooth_k": smooth_k,
              "fallback": fallback, "kernel": kernel_name}
    try:
        setattr(model, _HANDLE_ATTR, handle)
    except Exception:
        pass  # some models forbid arbitrary attrs; the global patch still applies
    return handle


def _select_backend(torch, cc, *, smooth_k: bool, qk_quant_gran: str, fallback: bool):
    """Return ``(backend, supports_mask, name)`` for this compute capability.

    Hopper (sm_90) → the vendored FP8-PV CUDA kernel (JIT-compiled). Anything else with
    INT8 tensor cores → the standalone FP16-PV Triton kernel. If the sm_90 CUDA build
    fails, degrade to the Triton kernel (unless ``fallback`` is off, then re-raise).
    """
    if cc == (9, 0):
        try:
            from ._sm90 import load as _load_sm90
            from ._sm90 import sageattn_qk_int8_pv_fp8_cuda_sm90

            _load_sm90()  # compile now so build errors surface at apply time, not first call

            def cuda_backend(query, key, value, is_causal, scale, attn_mask):
                # attn_mask is gated out upstream (supports_mask=False).
                return sageattn_qk_int8_pv_fp8_cuda_sm90(
                    query, key, value, tensor_layout="HND", is_causal=is_causal,
                    qk_quant_gran=qk_quant_gran, sm_scale=scale, smooth_k=smooth_k,
                )

            return cuda_backend, False, "cuda-fp8-sm90"
        except Exception as e:
            if not fallback:
                raise MissingBackendError(
                    f"SageAttention2 sm_90 CUDA build failed ({type(e).__name__}: {e}). "
                    "Ensure nvcc/CUDA toolkit is installed, or set fallback=True."
                ) from e
            warnings.warn(
                f"SageAttention2: sm_90 CUDA build failed ({type(e).__name__}: {e}); "
                "falling back to the Triton FP16-PV kernel.",
                stacklevel=3,
            )

    # Triton FP16-PV path (Ampere/Ada, or sm_90 build fallback).
    if cc is not None and cc[0] >= 10:
        warnings.warn(
            f"SageAttention2: no validated kernel for Blackwell (sm_{cc[0]}{cc[1]}, e.g. "
            "B300) — the Triton path is unvalidated there upstream. Calls that fail fall "
            "back to torch SDPA; use the FP8 CUDA SageAttention build for Blackwell.",
            stacklevel=3,
        )
    try:
        from ._kernels import sageattn_qk_int8_pv_fp16_triton
    except Exception as e:
        raise MissingBackendError(
            "SageAttention2 needs Triton (ships with CUDA torch). Import failed: "
            f"{type(e).__name__}: {e}"
        ) from e

    def triton_backend(query, key, value, is_causal, scale, attn_mask):
        return sageattn_qk_int8_pv_fp16_triton(
            query, key, value, tensor_layout="HND", is_causal=is_causal,
            attn_mask=attn_mask, sm_scale=scale, smooth_k=smooth_k,
        )

    return triton_backend, True, "triton-fp16"


def disable_sageattn(model=None) -> None:
    """Restore the original ``scaled_dot_product_attention`` (reverse :func:`apply_sageattn`)."""
    import torch.nn.functional as F

    current = F.scaled_dot_product_attention
    orig = getattr(current, _ORIG_ATTR, None)
    if orig is None and model is not None:
        handle = getattr(model, _HANDLE_ATTR, None)
        orig = handle.get("orig") if handle else None
    if orig is not None:
        F.scaled_dot_product_attention = orig
    if model is not None and hasattr(model, _HANDLE_ATTR):
        try:
            delattr(model, _HANDLE_ATTR)
        except Exception:
            pass


# --------------------------------------------------------------------------- #
# Helpers (called only at runtime, from inside the patched SDPA)
# --------------------------------------------------------------------------- #
def _compute_capability(torch, hardware):
    """(major, minor) compute capability, preferring torch's authoritative value."""
    try:
        return torch.cuda.get_device_capability()
    except Exception:
        return getattr(hardware, "cc", None)


def _supported(query, key, value, attn_mask, dropout_p, is_causal, fp_dtypes) -> bool:
    """Whether the Sage kernel can serve this exact SDPA call; else we fall back."""
    if query.dim() != 4 or key.dim() != 4 or value.dim() != 4:
        return False
    if not (query.is_cuda and key.is_cuda and value.is_cuda):
        return False
    if query.dtype not in fp_dtypes or key.dtype != query.dtype or value.dtype != query.dtype:
        return False
    if dropout_p and dropout_p > 0.0:
        return False
    if query.shape[-1] > 128:                       # head_dim; kernel pads up to 128, errors beyond
        return False
    h_q, h_kv = query.shape[1], key.shape[1]        # [B, H, N, D] -> heads dim
    if h_kv == 0 or h_q % h_kv != 0:                # GQA needs heads_q divisible by heads_kv
        return False
    if is_causal and attn_mask is not None:         # kernel's causal path forbids an explicit mask
        return False
    if query.stride(-1) != 1 or key.stride(-1) != 1 or value.stride(-1) != 1:
        return False                                # kernel requires a contiguous last dim
    return True


def _call_orig(orig_sdpa, query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa):
    """Forward to the real SDPA, tolerating older signatures (no scale/enable_gqa)."""
    try:
        return orig_sdpa(
            query, key, value,
            attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal,
            scale=scale, enable_gqa=enable_gqa,
        )
    except TypeError:
        return orig_sdpa(
            query, key, value,
            attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal,
        )
