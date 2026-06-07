"""Load an OBS-Diff-Klein pruned transformer (unstructured / N:M / structured).

Export layout produced by `main.py:export_pruned_transformer`:

    <pruned_dir>/diffusion_pytorch_model.safetensors   (bf16, 169 keys, metadata {"format":"pt"})
    <pruned_dir>/config.json                            (copied from the source transformer)
    <pruned_dir>/prune_dims.json                        (structured ONLY; per-block dims)

Why this module exists:
  * Unstructured / N:M  -> tensor shapes are UNCHANGED, so the export is a true drop-in.
    You can either copy the files over the original `transformer/` folder and use
    `from_pretrained`, OR call `load_pruned_transformer` (it just loads the state dict).
  * Structured          -> tensor shapes SHRINK (heads / FFN neurons removed). A vanilla
    `Flux2Transformer2DModel(**config)` builds dense layers, so `load_state_dict` would hit
    size mismatches. This loader first RESIZES each block to the pruned dims recorded in
    `prune_dims.json`, then loads. The forward math is unchanged (the processors read
    `attn.heads` / `attn.inner_dim` / `attn.mlp_hidden_dim` and the layer shapes at runtime).

Usage:
    import torch
    from diffusers import Flux2KleinPipeline
    from lib.load_pruned import load_pruned_transformer

    BASE = "/path/to/FLUX.2-klein-base-4B"          # for vae/text_encoder/scheduler/tokenizer
    pipe = Flux2KleinPipeline.from_pretrained(BASE, torch_dtype=torch.bfloat16)
    pipe.transformer = load_pruned_transformer("./output/klein_structured_20pct",
                                               dtype=torch.bfloat16)
    pipe.to("cuda")

NOTE: this builds the model skeleton from config first (a dense ~4B allocation on CPU),
resizes, then loads. Run on a box with enough CPU RAM (>=32 GB headroom).
"""
import json
import os

import torch
import torch.nn as nn
from safetensors.torch import load_file


def _relinear(old: nn.Linear, out_features: int, in_features: int) -> nn.Linear:
    """A fresh bias-free (Klein) Linear with the requested shape, same dtype/device."""
    new = nn.Linear(in_features, out_features, bias=(old.bias is not None))
    return new.to(dtype=old.weight.dtype, device=old.weight.device)


def _resize_double_block(blk, d, head_dim):
    a = blk.attn
    heads = d["attn_heads"]
    inner = heads * head_dim
    a.heads = heads
    a.inner_dim = inner
    # Attention: heads removed -> q/k/v OUTPUT shrinks, to_out INPUT shrinks
    a.to_q = _relinear(a.to_q, inner, a.to_q.in_features)
    a.to_k = _relinear(a.to_k, inner, a.to_k.in_features)
    a.to_v = _relinear(a.to_v, inner, a.to_v.in_features)
    a.add_q_proj = _relinear(a.add_q_proj, inner, a.add_q_proj.in_features)
    a.add_k_proj = _relinear(a.add_k_proj, inner, a.add_k_proj.in_features)
    a.add_v_proj = _relinear(a.add_v_proj, inner, a.add_v_proj.in_features)
    a.to_out[0] = _relinear(a.to_out[0], a.to_out[0].out_features, inner)
    a.to_add_out = _relinear(a.to_add_out, a.to_add_out.out_features, inner)
    # Gated SwiGLU FFN: neurons removed -> linear_in OUT = 2*ff_inner, linear_out IN = ff_inner
    ff_inner = d["ff_inner"]
    blk.ff.linear_in = _relinear(blk.ff.linear_in, 2 * ff_inner, blk.ff.linear_in.in_features)
    blk.ff.linear_out = _relinear(blk.ff.linear_out, blk.ff.linear_out.out_features, ff_inner)
    ff_ctx = d["ff_ctx_inner"]
    blk.ff_context.linear_in = _relinear(
        blk.ff_context.linear_in, 2 * ff_ctx, blk.ff_context.linear_in.in_features)
    blk.ff_context.linear_out = _relinear(
        blk.ff_context.linear_out, blk.ff_context.linear_out.out_features, ff_ctx)


def _resize_single_block(blk, d, head_dim):
    # Single-stream structured pruning is not produced by the current pipeline,
    # so for unstructured/N:M exports these dims equal the dense defaults (no-op resize).
    a = blk.attn
    heads = d["attn_heads"]
    inner = d["attn_inner"]
    mlp = d["mlp_hidden"]
    a.heads = heads
    a.inner_dim = inner
    a.mlp_hidden_dim = mlp
    a.to_qkv_mlp_proj = _relinear(
        a.to_qkv_mlp_proj, 3 * inner + mlp * a.mlp_mult_factor, a.to_qkv_mlp_proj.in_features)
    a.to_out = _relinear(a.to_out, a.to_out.out_features, inner + mlp)


def load_pruned_transformer(pruned_dir, dtype=torch.bfloat16, device="cpu"):
    """Rebuild (if needed) and return a Flux2Transformer2DModel with the pruned weights.

    Works for all three pruning types:
      * no prune_dims.json  -> shapes unchanged -> straight load (unstructured / N:M)
      * prune_dims.json     -> resize per block -> load (structured)
    """
    from diffusers import Flux2Transformer2DModel  # imported lazily so the diffusers path can be set first

    cfg_path = os.path.join(pruned_dir, "config.json")
    weights_path = os.path.join(pruned_dir, "diffusion_pytorch_model.safetensors")
    dims_path = os.path.join(pruned_dir, "prune_dims.json")

    with open(cfg_path) as f:
        cfg = json.load(f)
    model = Flux2Transformer2DModel.from_config(cfg)
    head_dim = cfg["attention_head_dim"]

    if os.path.exists(dims_path):
        with open(dims_path) as f:
            dims = json.load(f)
        for blk, d in zip(model.transformer_blocks, dims["double"]):
            _resize_double_block(blk, d, head_dim)
        for blk, d in zip(model.single_transformer_blocks, dims["single"]):
            _resize_single_block(blk, d, head_dim)
        print(f"[load_pruned] rebuilt structured model from {dims_path}")
    else:
        print("[load_pruned] no prune_dims.json -> unstructured/N:M (shapes unchanged)")

    model = model.to(dtype=dtype)
    sd = load_file(weights_path)
    model.load_state_dict(sd, strict=True)   # raises on any shape/key mismatch
    print(f"[load_pruned] loaded {len(sd)} tensors from {weights_path}")
    return model.to(device=device)
