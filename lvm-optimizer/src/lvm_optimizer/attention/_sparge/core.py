"""sm_90 (Hopper / H100) SpargeAttn entry — tuning-free ``topk`` block-sparse attention.

A trimmed port of SpargeAttn's ``spas_sage2_attn_meansim_topk_cuda`` (upstream
``spas_sage_attn/core.py``), kept to **only** the sm_90 code path that the
``spargeattn2`` lever uses. The tuning-free ``topk`` variant needs no per-model
calibration: a single ``topk`` ratio controls how many key-blocks each query-block
attends to (higher ``topk`` = more accurate + denser, lower = sparser + faster).

Pipeline (identical to upstream, sm_90 branch):

1. quantize Q/K to INT8 per block **and** pool each block's mean, all fused, then pick
   per-query-block the top-``topk`` key-blocks by mean-similarity → a compressed
   ``(lut, valid_block_num)`` block map (Triton, :mod:`.utils`);
2. quantize V to FP8 (e4m3), transposed/padded, via the ``_fused`` CUDA helper;
3. run the Hopper INT8-QK / FP8-PV **block-sparse** kernel over only the selected blocks.

The heavy lifting is the vendored CUDA built by :mod:`.loader`. ``torch`` is imported at
module top (the Triton helpers in :mod:`.utils` need it), so this module is imported
lazily — only from inside the lever's ``apply`` — to keep ``import lvm_optimizer`` cheap.
"""

from __future__ import annotations

import torch

from .loader import load as _load_exts
from .utils import get_block_map_meansim_fuse_quant, hyperparameter_check

# sm_90 block layout for the mean-similarity block map (upstream: BLKQ=64, BLKK=128).
_BLKQ, _BLKK = 64, 128
# V FP8 scale_max used by upstream for the block-sparse sm_90 path (note: *not* 448.0).
_V_SCALE_MAX = 2.25


def spas_sage2_attn_meansim_topk_cuda(
    q,
    k,
    v,
    *,
    is_causal: bool = False,
    scale: float | None = None,
    smooth_k: bool = True,
    simthreshd1: float = -0.1,
    cdfthreshd: float | None = None,
    topk: float = 0.5,
    pvthreshd: int = 50,
    attention_sink: bool = False,
    tensor_layout: str = "HND",
    return_sparsity: bool = False,
):
    """Tuning-free ``topk`` block-sparse INT8-QK / FP8-PV attention on Hopper.

    Parameters
    ----------
    q, k, v :
        fp16 or bf16 tensors, layout ``"HND"`` (``[B, H, N, D]``) or ``"NHD"``. ``head_dim``
        must be 64 or 128 and sequence length >= 128 (kernel requirement).
    is_causal :
        Causal masking (``False`` for FLUX's bidirectional joint attention).
    scale :
        Softmax scale; defaults to ``head_dim**-0.5``.
    topk :
        Fraction of key-blocks kept per query-block (``0<topk<=1``). Higher is more
        accurate/denser, lower is sparser/faster. The lever's single quality knob.
    return_sparsity :
        Also return the realized QK block-sparsity (diagnostic; forces a device sync).

    Returns the attention output (same dtype/layout as ``q``), or ``(output, sparsity)``
    when ``return_sparsity``.
    """
    assert tensor_layout in ("HND", "NHD")
    if tensor_layout == "NHD":  # [B, L, H, D] -> [B, H, L, D]  (upstream: '... L H D -> ... H L D')
        q, k, v = (t.transpose(-3, -2) for t in (q, k, v))
    assert q.size(-2) >= 128, "seq_len should be not less than 128."
    torch.cuda.set_device(v.device)

    qattn, fused = _load_exts()

    dtype = q.dtype
    if dtype in (torch.float32, torch.float16):
        q, k, v = q.contiguous().to(torch.float16), k.contiguous().to(torch.float16), v.contiguous().to(torch.float16)
    else:  # bf16: Q/K stay bf16, V goes fp16 for the FP8-PV path
        q, k, v = q.contiguous().to(torch.bfloat16), k.contiguous().to(torch.bfloat16), v.contiguous().to(torch.float16)

    km = k.mean(dim=-2, keepdim=True) if smooth_k else None
    headdim = q.size(-1)
    assert headdim in (64, 128), "head_dim should be in [64, 128]; pad and pass an explicit scale otherwise."

    lut, valid_block_num, q_int8, q_scale, k_int8, k_scale = get_block_map_meansim_fuse_quant(
        q, k, km,
        is_causal=is_causal, simthreshd1=simthreshd1, cdfthreshd=cdfthreshd, topk=topk,
        return_lut=True, attention_sink=attention_sink, BLKQ=_BLKQ, BLKK=_BLKK,
    )

    if scale is None:
        scale = headdim ** -0.5

    pvthreshd = hyperparameter_check(pvthreshd, q.size(-3), q.device)
    o = torch.empty_like(q)

    # V -> FP8 (e4m3), transposed & padded to a multiple of 128 (kernel requirement).
    b, h_kv, kv_len, head_dim = v.shape
    padded_len = (kv_len + 127) // 128 * 128
    v_tp = torch.empty((b, h_kv, head_dim, padded_len), dtype=v.dtype, device=v.device)
    fused.transpose_pad_permute_cuda(v, v_tp, 1)
    v_fp8 = torch.empty(v_tp.shape, dtype=torch.float8_e4m3fn, device=v.device)
    v_scale = torch.empty((b, h_kv, head_dim), dtype=torch.float32, device=v.device)
    fused.scale_fuse_quant_cuda(v_tp, v_fp8, v_scale, kv_len, _V_SCALE_MAX, 1)

    qattn.qk_int8_sv_f8_accum_f32_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold_sm90(
        q_int8, k_int8, v_fp8, o, lut, valid_block_num, pvthreshd, q_scale, k_scale, v_scale,
        1, False, 1, scale, 0,  # tensor_layout=HND, is_causal, qk_quant_gran, sm_scale, return_pv_count
    )

    if tensor_layout == "NHD":  # [B, H, L, D] -> [B, L, H, D]
        o = o.transpose(-3, -2)

    if return_sparsity:
        denom = lut.size(3) * lut.size(2) * lut.size(0) * lut.size(1)
        if is_causal:
            denom = (lut.size(3) + 2) // 2 * lut.size(2) * lut.size(0) * lut.size(1)
        qk_sparsity = 1 - (valid_block_num.float().sum()) / denom
        return o, qk_sparsity.item()
    return o
