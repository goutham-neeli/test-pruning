"""Arrow attention — the spatial-sparse compute core of DiTFastAttnV2.

"Arrow attention" keeps **full attention for every text-involving block** (query or key in
the text prefix) and a **local window** for visual↔visual interactions, per head. On the
FLUX.2-Klein joint sequence the text tokens are the prefix ``[0, text_len)`` (Klein
concatenates ``[encoder(text), image]``), so the mask is::

    keep(q, k) = full_head  or  |q - k| <= w_h // 2  or  q < text_len  or  k < text_len

where ``w_h`` is head ``h``'s window size (``<= 0`` ⇒ that head does full attention). Heads
the plan marks as *output_share* (cached) are handled by the processor, not here — this
module only computes attention for a given per-head window vector.

Two backends:

* **FlexAttention** (default, in-tree, no external build) — builds the arrow pattern as a
  ``BlockMask`` and runs ``torch.nn.attention.flex_attention``. Block masks are cached
  (their construction is the expensive part). For real speed the surrounding transformer
  should be compiled (the ``compile`` lever) — eager flex materializes scores.
* **dfav2** (optional) — DiTFastAttnV2's fused FA3 kernel (``headwise_arrow_attn_trans``),
  lazily imported; raises :class:`..registry.MissingBackendError` if absent. It also skips
  the cached heads inside the kernel (the FlexAttention path computes-then-overwrites them).

torch is imported lazily inside functions so importing this module stays cheap.
"""

from __future__ import annotations

import functools
from typing import Optional

# Per-head plan codes carried in the window vector: -1 ⇒ full attention, 0 ⇒ output_share
# (cached — computed here as full then overwritten by the processor), >0 ⇒ visual window
# half-size. FlexAttention treats any code <= 0 as "full head".


def _arrow_mask_mod(window_per_head, text_len: int):
    """Build a FlexAttention ``mask_mod`` closure for a per-head window tensor.

    ``window_per_head`` is a 1-D int tensor on the compute device (indexed by head inside
    the kernel). A value ``<= 0`` means head does full attention.
    Mirrors upstream ``generate_partial_sliding_window_per_head`` but treats ``w <= 0`` as
    *full* (upstream masked ``w == 0`` fully because its kernel skips cached heads; we keep
    them valid and let the processor overwrite cached heads to avoid NaN softmax rows).
    """
    import torch

    def mask_mod(b, h, q_idx, kv_idx):
        w = window_per_head[h]
        local = torch.abs(q_idx - kv_idx) <= (w // 2)
        full_head = w <= 0
        text = (q_idx < text_len) | (kv_idx < text_len)
        return full_head | local | text

    return mask_mod


@functools.lru_cache(maxsize=256)
def _cached_block_mask(window_key: tuple, text_len: int, seq_len: int, heads: int, device_str: str):
    """Create (and cache) a FlexAttention ``BlockMask`` for a per-head window signature.

    Keyed on the hashable ``window_key`` (``tuple(window_per_head.tolist())``) plus shape so
    the same plan across CFG calls / generations reuses the mask instead of rebuilding it.
    """
    import torch
    from torch.nn.attention.flex_attention import create_block_mask

    device = torch.device(device_str)
    window_per_head = torch.tensor(window_key, dtype=torch.int32, device=device)
    mask_mod = _arrow_mask_mod(window_per_head, text_len)
    # B=None,H=heads → a per-head mask shared across batch. create_block_mask compiles the
    # mask_mod; _compile=True keeps construction fast on repeated shapes.
    return create_block_mask(
        mask_mod, B=None, H=heads, Q_LEN=seq_len, KV_LEN=seq_len, device=device_str, _compile=True
    )


def arrow_attention_flex(query, key, value, window_per_head, text_len: int, scale: Optional[float] = None):
    """Arrow attention via ``flex_attention``.

    Parameters
    ----------
    query, key, value :
        ``[B, H, S, D]`` (heads-second layout, as SDPA expects).
    window_per_head :
        1-D int tensor of length ``H``; per-head visual window size (``<= 0`` ⇒ full head).
    text_len :
        Number of text tokens in the sequence prefix (512 for Klein at any resolution).
    scale :
        Softmax scale; defaults to ``head_dim**-0.5``.

    Returns the attention output ``[B, H, S, D]``.
    """
    from torch.nn.attention.flex_attention import flex_attention

    heads, seq_len = query.shape[1], query.shape[2]
    window_key = tuple(int(w) for w in window_per_head.tolist())
    block_mask = _cached_block_mask(window_key, int(text_len), int(seq_len), int(heads), str(query.device))
    return flex_attention(query, key, value, block_mask=block_mask, scale=scale)


def arrow_attention_dfav2(query, key, value, window_per_head, text_len: int):
    """Arrow attention via DiTFastAttnV2's fused FA3 kernel (optional backend).

    Expects ``[B, H, S, D]`` and converts to the kernel's ``[B, S, H, D]`` + per-head
    ``(H, 2)`` left/right window tensor. Heads with window ``0`` are skipped by the kernel
    (cached); the caller supplies their outputs. Raises :class:`..registry.MissingBackendError`
    if the ``dfav2`` package (the FA3 fork) isn't built/installed.
    """
    import torch

    try:
        import dfav2
    except Exception as e:
        from ...registry import MissingBackendError

        raise MissingBackendError(
            "DiTFastAttnV2 kernel='dfav2' needs the DiTFastAttnV2 fused kernel "
            "(build it from https://github.com/changdong1687/dfav2_fused_kernel). "
            "Use kernel='flex' for the in-tree FlexAttention backend."
        ) from e

    seq_len = query.shape[2]
    # kernel wants [B, S, H, D]
    q = query.transpose(1, 2).contiguous()
    k = key.transpose(1, 2).contiguous()
    v = value.transpose(1, 2).contiguous()
    # Pass the plan codes straight through as (H, 2) int32 [left, right]: the kernel reads
    # -1 ⇒ full attention, 0 ⇒ cached head (skipped, caller fills it), >0 ⇒ window. Do NOT
    # clamp (that would turn 'full' heads into 'cached' ones).
    window_sizes = window_per_head.to(torch.int32).view(-1, 1).repeat(1, 2)
    out = dfav2.headwise_arrow_attn_trans(
        q, k, v, window_sizes=window_sizes,
        seqlen_q_vision=seq_len - text_len, seqlen_k_vision=seq_len - text_len,
    )
    return out.transpose(1, 2)  # back to [B, H, S, D]


def full_attention(query, key, value, scale: Optional[float] = None):
    """Plain full attention (the 'raw' step), via SDPA. ``[B, H, S, D]`` in and out."""
    import torch.nn.functional as F

    return F.scaled_dot_product_attention(query, key, value, dropout_p=0.0, is_causal=False, scale=scale)
