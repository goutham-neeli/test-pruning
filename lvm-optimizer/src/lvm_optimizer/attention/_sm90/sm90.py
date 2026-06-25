"""sm_90 (Hopper / H100) SageAttention2++ entry — INT8 QK · FP8 PV (CUDA).

A faithful port of SageAttention's ``sageattn_qk_int8_pv_fp8_cuda_sm90`` (core.py) and
the quantization helpers it needs (``per_channel_fp8`` / ``per_warp_int8`` from quant.py,
``per_thread_int8`` from the vendored Triton module). The heavy lifting is the vendored
CUDA kernel built by :mod:`.loader`:

* **QK** — INT8, per-thread (default) or per-warp quantization.
* **PV** — V quantized to **FP8 (e4m3)** per channel; the matmul accumulates in FP32
  with the two-level ``fp32+fp32`` buffering SageAttention2++ uses on Hopper.

torch / triton are imported lazily inside the functions, so importing this module is cheap.
"""

from __future__ import annotations

from typing import Optional

from .loader import load as _load_exts


# --------------------------------------------------------------------------- #
# V → FP8 per-channel quant (uses the _fused extension), ported from quant.py
# --------------------------------------------------------------------------- #
def per_channel_fp8(v, fused, tensor_layout: str = "HND", scale_max: float = 448.0, smooth_v: bool = False):
    import torch

    _tensor_layout = 0 if tensor_layout == "NHD" else 1

    if tensor_layout == "HND":
        b, h_kv, kv_len, head_dim = v.shape
        padded_len = (kv_len + 63) // 64 * 64
        v_transposed_permutted = torch.empty((b, h_kv, head_dim, padded_len), dtype=v.dtype, device=v.device)
    else:
        b, kv_len, h_kv, head_dim = v.shape
        padded_len = (kv_len + 63) // 64 * 64
        v_transposed_permutted = torch.empty((b, head_dim, h_kv, padded_len), dtype=v.dtype, device=v.device)

    fused.transpose_pad_permute_cuda(v, v_transposed_permutted, _tensor_layout)

    v_fp8 = torch.empty(v_transposed_permutted.shape, dtype=torch.float8_e4m3fn, device=v.device)
    v_scale = torch.empty((b, h_kv, head_dim), dtype=torch.float32, device=v.device)
    vm = torch.empty((b, h_kv, head_dim), dtype=torch.float32, device=v.device)

    if smooth_v:
        fused.mean_scale_fuse_quant_cuda(v_transposed_permutted, v_fp8, vm, v_scale, kv_len, scale_max, _tensor_layout)
        return v_fp8, v_scale, vm
    fused.scale_fuse_quant_cuda(v_transposed_permutted, v_fp8, v_scale, kv_len, scale_max, _tensor_layout)
    return v_fp8, v_scale, None


# --------------------------------------------------------------------------- #
# QK → INT8 per-warp quant (uses the _fused extension), ported from quant.py
# --------------------------------------------------------------------------- #
def per_warp_int8(q, k, km, fused, BLKQ: int = 64, WARPQ: int = 16, BLKK: int = 128, tensor_layout: str = "HND"):
    import torch

    q_int8 = torch.empty(q.shape, dtype=torch.int8, device=q.device)
    k_int8 = torch.empty(k.shape, dtype=torch.int8, device=k.device)

    if tensor_layout == "HND":
        b, h_qo, qo_len, head_dim = q.shape
        _, h_kv, kv_len, _ = k.shape
    else:
        b, qo_len, h_qo, head_dim = q.shape
        _, kv_len, h_kv, _ = k.shape

    _tensor_layout = 0 if tensor_layout == "NHD" else 1

    q_scale = torch.empty(
        (b, h_qo, ((qo_len + BLKQ - 1) // BLKQ) * (BLKQ // WARPQ)), device=q.device, dtype=torch.float32
    )
    k_scale = torch.empty((b, h_kv, (kv_len + BLKK - 1) // BLKK), device=q.device, dtype=torch.float32)

    fused.quant_per_warp_int8_cuda(q, q_int8, q_scale, BLKQ, WARPQ, _tensor_layout)

    if km is not None:
        km = km.squeeze(1) if _tensor_layout == 0 else km.squeeze(2)
        fused.quant_per_block_int8_fuse_sub_mean_cuda(k, km, k_int8, k_scale, BLKK, _tensor_layout)
    else:
        fused.quant_per_block_int8_cuda(k, k_int8, k_scale, BLKK, _tensor_layout)

    return q_int8, q_scale, k_int8, k_scale


# --------------------------------------------------------------------------- #
# High-level sm_90 entry (matches core.py exactly)
# --------------------------------------------------------------------------- #
def sageattn_qk_int8_pv_fp8_cuda_sm90(
    q,
    k,
    v,
    tensor_layout: str = "HND",
    is_causal: bool = False,
    qk_quant_gran: str = "per_thread",
    sm_scale: Optional[float] = None,
    pv_accum_dtype: str = "fp32+fp32",
    smooth_k: bool = True,
    return_lse: bool = False,
):
    """INT8-QK / FP8-PV attention on Hopper. Mirrors SageAttention core.py.

    ``q``/``k``/``v`` are fp16 or bf16, layout ``"HND"`` (``[B, H, N, D]``) or ``"NHD"``.
    ``qk_quant_gran`` is ``"per_thread"`` (default) or ``"per_warp"``. Returns the output
    (and log-sum-exp if ``return_lse``).
    """
    import torch

    qattn, fused = _load_exts()

    dtype = q.dtype
    assert q.is_cuda, "Input tensors must be on cuda."
    assert dtype in (torch.float16, torch.bfloat16), "q/k/v must be float16 or bfloat16."
    assert qk_quant_gran in ("per_warp", "per_thread"), "qk_quant_gran must be 'per_warp' or 'per_thread'."
    assert q.device == k.device == v.device, "All tensors must be on the same device."
    assert q.dtype == k.dtype == v.dtype, "All tensors must have the same dtype."

    torch.cuda.set_device(v.device)

    _tensor_layout = 0 if tensor_layout == "NHD" else 1
    _is_causal = 1 if is_causal else 0
    _qk_quant_gran = 3 if qk_quant_gran == "per_thread" else 2
    _return_lse = 1 if return_lse else 0

    head_dim_og = q.size(-1)
    if head_dim_og < 64:
        q = torch.nn.functional.pad(q, (0, 64 - head_dim_og))
        k = torch.nn.functional.pad(k, (0, 64 - head_dim_og))
        v = torch.nn.functional.pad(v, (0, 64 - head_dim_og))
    elif 64 < head_dim_og < 128:
        q = torch.nn.functional.pad(q, (0, 128 - head_dim_og))
        k = torch.nn.functional.pad(k, (0, 128 - head_dim_og))
        v = torch.nn.functional.pad(v, (0, 128 - head_dim_og))
    elif head_dim_og > 128:
        raise ValueError(f"Unsupported head_dim: {head_dim_og}")

    assert q.stride(-1) == 1 and k.stride(-1) == 1 and v.stride(-1) == 1, "Last dim of q/k/v must be contiguous."

    if sm_scale is None:
        sm_scale = head_dim_og**-0.5

    seq_dim = 1 if _tensor_layout == 0 else 2
    nh_dim = 2 if _tensor_layout == 0 else 1

    lse_correction = None
    if smooth_k:
        km = k.mean(dim=seq_dim, keepdim=True)
        nqheads = q.size(nh_dim)
        nkheads = k.size(nh_dim)
        q_per_kv_heads = nqheads // nkheads
        km_broadcast = torch.repeat_interleave(km, q_per_kv_heads, dim=nh_dim) if q_per_kv_heads > 1 else km
        if return_lse:
            if tensor_layout == "NHD":
                lse_correction = torch.matmul(q.transpose(1, 2), km_broadcast.transpose(1, 2).transpose(2, 3)).squeeze(-1).to(torch.float32)
            else:
                lse_correction = torch.matmul(q, km_broadcast.transpose(2, 3)).squeeze(-1).to(torch.float32)
    else:
        km = None

    if qk_quant_gran == "per_warp":
        q_int8, q_scale, k_int8, k_scale = per_warp_int8(
            q, k, km, fused, tensor_layout=tensor_layout, BLKQ=64, WARPQ=16, BLKK=128
        )
    else:  # per_thread (default) — vendored Triton quant
        from .quant_per_thread import per_thread_int8
        q_int8, q_scale, k_int8, k_scale = per_thread_int8(
            q, k, km, tensor_layout=tensor_layout, BLKQ=64, WARPQ=16, BLKK=128, WARPK=128
        )

    o = torch.empty(q.size(), dtype=dtype, device=q.device)

    # pad v's sequence length to a multiple of 128 (kernel requirement)
    kv_len = k.size(seq_dim)
    v_pad_len = 128 - (kv_len % 128) if kv_len % 128 != 0 else 0
    if v_pad_len > 0:
        if tensor_layout == "HND":
            v = torch.cat(
                [v, torch.zeros(v.size(0), v.size(1), v_pad_len, v.size(3), dtype=v.dtype, device=v.device)], dim=2
            )
        else:
            v = torch.cat(
                [v, torch.zeros(v.size(0), v_pad_len, v.size(2), v.size(3), dtype=v.dtype, device=v.device)], dim=1
            )

    v_fp8, v_scale, _ = per_channel_fp8(v, fused, tensor_layout=tensor_layout, smooth_v=False)

    if pv_accum_dtype == "fp32":
        raise NotImplementedError("Please use pv_accum_dtype='fp32+fp32' for sm90.")
    lse = qattn.qk_int8_sv_f8_accum_f32_fuse_v_scale_attn_inst_buf(
        q_int8, k_int8, v_fp8, o, q_scale, k_scale, v_scale,
        _tensor_layout, _is_causal, _qk_quant_gran, sm_scale, _return_lse,
    )

    o = o[..., :head_dim_og]

    if return_lse:
        return o, lse / 1.44269504 + lse_correction * sm_scale if smooth_k else lse / 1.44269504
    return o
