"""attention/spargeattn.py — SpargeAttn training-free ``topk`` sparse-attention lever.

Swaps the model's scaled-dot-product attention for SpargeAttn's **block-sparse**
INT8-QK / FP8-PV kernel (arXiv:2502.18137, ICML 2025). SpargeAttn is a superset of
SageAttention2: it runs the *same* quantized kernel but **only over the key-blocks a
per-query-block map selects**, so it composes the Sage2 quantization win with a sparsity
win in one kernel. That is why it lives in the ``attention`` slot *instead of*
``sageattn2`` (enabling both is redundant — see the orchestrator's warn rule).

**v1 scope (this file):** the *tuning-free* ``topk`` variant only — a single global
``topk`` ratio, no per-model calibration — and the **Hopper (sm_90 / H100)** kernel only.
The per-layer *tuned* meansim mode and sm80/sm89 kernels are deliberately out of scope.

Like the vendored SageAttention backend, the kernel is **our own vendored CUDA**
(``attention/_sparge/``), JIT-compiled on first use — no ``spas-sage-attn`` PyPI
dependency. Integration is the plug-and-play SDPA swap: we replace
``torch.nn.functional.scaled_dot_product_attention`` with an adapter that routes eligible
calls through SpargeAttn and **transparently falls back** to PyTorch's own SDPA for
anything it can't serve (short sequences via ``min_seq_len``, ``head_dim`` not in
{64,128}, an explicit ``attn_mask``, odd dtype/shape, …). The original SDPA is saved and
a restore handle attached, so the swap is reversible.

``torch`` and the vendored CUDA build are touched only inside ``apply`` (and the lazily
imported backend), so ``import lvm_optimizer`` stays torch-free.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, ClassVar

from ..config import AttentionConfig
from ..registry import MissingBackendError, register_lever

# Attributes used to stash reversal state on the patched function & model.
_PATCH_FLAG = "_lvmo_sparge_sdpa"
_ORIG_ATTR = "_lvmo_orig_sdpa"
_HANDLE_ATTR = "_lvmo_spargeattn"


@dataclass
class SpargeAttention2(AttentionConfig):
    """Config for the SpargeAttn tuning-free ``topk`` backend (category ``attention``).

    ``fallback`` is inherited from :class:`..config.AttentionConfig`.
    """

    lever_name: ClassVar[str] = "spargeattn2"
    topk: float = 0.5              # fraction of key-blocks kept per query-block (higher = more
                                   # accurate/denser, lower = sparser/faster). The quality knob.
    smooth_k: bool = True          # subtract per-head K mean before INT8 quant (accuracy)
    min_seq_len: int = 1024        # only sparsify attention with query seq_len >= this; shorter
                                   # attentions (text encoder, low-res) fall back to exact SDPA.
                                   # Kernel floor is 128; 1024 keeps the swap near-lossless.


@register_lever(
    category="attention",
    name="spargeattn2",
    config_cls=SpargeAttention2,
    status="experimental",
    supported_torch=">=2.8",
)
def spargeattention2(pipe, cfg: SpargeAttention2, ctx):
    """Install the SpargeAttn ``topk`` SDPA backend on ``pipe`` (see :func:`apply_spargeattn`).

    Patches the denoiser's attention (``pipe.transformer`` when present, else ``pipe``).
    Hopper-only in v1: on non-sm_90 hardware it warns and no-ops (leaving torch SDPA in
    place). Incompatible with the 'aoti' compiler (torch.export can't trace the kernel or
    the global SDPA swap); composes with 'compile' (may introduce graph breaks); redundant
    with 'sageattn2' (both swap SDPA — the orchestrator warns and the last one installed
    wins).
    """
    model = getattr(pipe, "transformer", pipe)
    apply_spargeattn(
        model,
        topk=cfg.topk,
        smooth_k=cfg.smooth_k,
        min_seq_len=cfg.min_seq_len,
        fallback=cfg.fallback,
        hardware=getattr(ctx, "hardware", None),
    )
    return pipe


def apply_spargeattn(
    model,
    *,
    topk: float = 0.5,
    smooth_k: bool = True,
    min_seq_len: int = 1024,
    fallback: bool = True,
    hardware: Any = None,
):
    """Swap ``torch.nn.functional.scaled_dot_product_attention`` for the SpargeAttn backend.

    Hopper (sm_90 / H100) only in v1. On other architectures this **warns and no-ops** so
    the pipeline is unchanged (use ``sageattn2`` there). If the vendored CUDA build fails,
    it warns + no-ops when ``fallback`` (default), else raises :class:`MissingBackendError`.

    Parameters
    ----------
    model :
        The module the swap is associated with (used to attach the restore handle, e.g.
        ``pipe.transformer``). The patch itself is process-global, as is standard for
        SDPA-replacement attention backends.
    topk :
        Fraction of key-blocks kept per query-block (SpargeAttn's tuning-free knob).
    smooth_k :
        Subtract the per-head K mean before INT8 quantization (accuracy).
    min_seq_len :
        Only route attention whose query sequence length is >= this to SpargeAttn; shorter
        calls fall back to exact SDPA (keeps the swap near-lossless and avoids sparsifying
        the text encoder / small attentions). Must be >= 128 (the kernel floor).
    fallback :
        When ``True`` (default), calls SpargeAttn can't serve are routed to the original
        SDPA instead of raising — making the global swap safe pipeline-wide.
    hardware :
        Optional :class:`..hardware.HardwareInfo`; used only for the arch check. The true
        compute capability is read from torch when available.

    Returns the restore handle (also stored on ``model``), or ``None`` when the lever
    no-ops. Call :func:`disable_spargeattn` to revert.
    """
    import torch
    import torch.nn.functional as F

    if not torch.cuda.is_available():
        raise MissingBackendError(
            "SpargeAttention requires a CUDA GPU (Hopper / H100)."
        )

    cc = _compute_capability(torch, hardware)
    if cc != (9, 0):
        warnings.warn(
            f"SpargeAttention2 v1 ships only a Hopper (sm_90 / H100) kernel; this device is "
            f"cc {cc[0]}.{cc[1] if cc else '?'}. Leaving torch SDPA in place (no-op) — use "
            "'sageattn2' on non-Hopper hardware.",
            stacklevel=2,
        )
        return None

    # Compile the vendored CUDA now so build errors surface at apply time, not first call.
    try:
        from ._sparge import load as _load_sparge
        from ._sparge import spas_sage2_attn_meansim_topk_cuda as _sparge_attn

        _load_sparge()
    except Exception as e:  # nvcc missing / build drift / triton absent
        if not fallback:
            raise MissingBackendError(
                f"SpargeAttention2 sm_90 CUDA build failed ({type(e).__name__}: {e}). "
                "Ensure the CUDA toolkit (nvcc) and Triton are installed."
            ) from e
        warnings.warn(
            f"SpargeAttention2: vendored sm_90 CUDA build failed ({type(e).__name__}: {e}); "
            "leaving torch SDPA in place (no-op).",
            stacklevel=2,
        )
        return None

    min_seq_len = max(int(min_seq_len), 128)  # kernel floor

    # Don't nest-wrap: if SDPA is already ours (or Sage's), recover the true original first.
    current = F.scaled_dot_product_attention
    orig_sdpa = getattr(current, _ORIG_ATTR, current)

    fp_dtypes = (torch.float16, torch.bfloat16)
    latched = [False]  # once the kernel fails (unvalidated arch / build drift), stop using it

    def sparge_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
        unservable = (attn_mask is not None) or not _supported(
            query, key, value, dropout_p, fp_dtypes, min_seq_len
        )
        if latched[0] or (fallback and unservable):
            return _call_orig(orig_sdpa, query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa)
        try:
            return _sparge_attn(
                query, key, value,
                is_causal=is_causal, scale=scale, topk=topk, smooth_k=smooth_k,
                tensor_layout="HND",
            )
        except Exception as e:
            if not fallback:
                raise
            latched[0] = True  # latch off for the rest of the run; don't retry a failing kernel
            warnings.warn(
                f"SpargeAttention2 kernel failed ({type(e).__name__}: {e}); falling back to "
                "torch SDPA for the rest of this run.",
                stacklevel=2,
            )
            return _call_orig(orig_sdpa, query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa)

    setattr(sparge_sdpa, _PATCH_FLAG, True)
    setattr(sparge_sdpa, _ORIG_ATTR, orig_sdpa)
    F.scaled_dot_product_attention = sparge_sdpa

    handle = {"orig": orig_sdpa, "patched": sparge_sdpa, "topk": topk,
              "smooth_k": smooth_k, "min_seq_len": min_seq_len, "fallback": fallback,
              "kernel": "cuda-sparse-fp8-sm90"}
    try:
        setattr(model, _HANDLE_ATTR, handle)
    except Exception:
        pass  # some models forbid arbitrary attrs; the global patch still applies
    return handle


def disable_spargeattn(model=None) -> None:
    """Restore the original ``scaled_dot_product_attention`` (reverse :func:`apply_spargeattn`)."""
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


def _supported(query, key, value, dropout_p, fp_dtypes, min_seq_len) -> bool:
    """Whether the SpargeAttn ``topk`` kernel can serve this exact SDPA call; else fall back.

    Stricter than the SageAttention predicate: SpargeAttn requires ``head_dim`` in {64,128}
    exactly (no pad-up), a query sequence >= ``min_seq_len`` and kv sequence >= 128 (the
    block-sparse kernel floor), and no explicit attention mask (gated by the caller).
    """
    if query.dim() != 4 or key.dim() != 4 or value.dim() != 4:
        return False
    if not (query.is_cuda and key.is_cuda and value.is_cuda):
        return False
    if query.dtype not in fp_dtypes or key.dtype != query.dtype or value.dtype != query.dtype:
        return False
    if dropout_p and dropout_p > 0.0:
        return False
    if query.shape[-1] not in (64, 128):            # head_dim; SpargeAttn asserts exactly 64/128
        return False
    if query.shape[-1] != key.shape[-1] or value.shape[-1] != query.shape[-1]:
        return False
    if query.shape[-2] < min_seq_len or key.shape[-2] < 128:  # seq_len floors
        return False
    h_q, h_kv = query.shape[1], key.shape[1]        # [B, H, N, D] -> heads dim
    if h_kv == 0 or h_q % h_kv != 0:                # GQA needs heads_q divisible by heads_kv
        return False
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
