#!/usr/bin/env python
"""
viz_param_distribution.py — horizontal bar charts of where the parameters live.

Two panels:
  (1) transformer params by top-level component
  (2) whole-pipeline params by sub-model (transformer / text_encoder / vae)

Transformer + VAE params are counted from meta-built modules (exact, no weights).
Text-encoder params are counted from its config.json analytically (so we don't
have to load the 8 GB Qwen3 shards just to draw a bar).

Saves PNG to ../figures/param_distribution.png

Usage:
    python viz_param_distribution.py
    python viz_param_distribution.py --real-weights   # count from real checkpoints
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common  # noqa: E402


def transformer_component_params(real_weights: bool) -> dict:
    model = common.build_transformer(real_weights=real_weights, device="meta" if not real_weights else "cpu")
    return {name: sum(p.numel() for p in child.parameters()) for name, child in model.named_children()}


def qwen3_param_estimate(cfg: dict) -> int:
    """Analytical Qwen3 param count from config (tied embeddings)."""
    h = cfg["hidden_size"]
    L = cfg["num_hidden_layers"]
    inter = cfg["intermediate_size"]
    n_heads = cfg["num_attention_heads"]
    n_kv = cfg["num_key_value_heads"]
    head_dim = cfg["head_dim"]
    vocab = cfg["vocab_size"]

    q = h * (n_heads * head_dim)
    k = h * (n_kv * head_dim)
    v = h * (n_kv * head_dim)
    o = (n_heads * head_dim) * h
    attn = q + k + v + o
    mlp = 3 * h * inter  # gate, up, down (SwiGLU)
    per_layer = attn + mlp
    embed = vocab * h  # tied -> counted once
    return per_layer * L + embed


def vae_param_estimate(real_weights: bool) -> int:
    import torch
    from diffusers import AutoencoderKLFlux2

    if real_weights:
        vae = AutoencoderKLFlux2.from_pretrained(common.MODEL_DIR, subfolder="vae")
    else:
        cfg = AutoencoderKLFlux2.load_config(common.VAE_DIR)
        with torch.device("meta"):
            vae = AutoencoderKLFlux2.from_config(cfg)
    return sum(p.numel() for p in vae.parameters())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real-weights", action="store_true")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    comp = transformer_component_params(args.real_weights)
    transformer_total = sum(comp.values())
    qwen3 = qwen3_param_estimate(common.text_encoder_config())
    vae = vae_param_estimate(args.real_weights)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # Panel 1: transformer components
    items = sorted(comp.items(), key=lambda x: x[1])
    names = [k for k, _ in items]
    vals = [v / 1e6 for _, v in items]
    ax1.barh(names, vals, color="#4C72B0")
    ax1.set_xlabel("parameters (millions)")
    ax1.set_title(f"Transformer params by component\n(total {transformer_total / 1e9:.3f} B)")
    for i, v in enumerate(vals):
        ax1.text(v, i, f" {v:.0f}M ({100 * v * 1e6 / transformer_total:.1f}%)", va="center", fontsize=8)

    # Panel 2: whole pipeline sub-models
    sub_names = ["transformer\n(denoiser)", "text_encoder\n(Qwen3)", "vae"]
    sub_vals = [transformer_total / 1e9, qwen3 / 1e9, vae / 1e9]
    colors = ["#C44E52", "#55A868", "#8172B3"]
    bars = ax2.bar(sub_names, sub_vals, color=colors)
    ax2.set_ylabel("parameters (billions)")
    ax2.set_title("Whole-pipeline params by sub-model")
    for b, v in zip(bars, sub_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}B", ha="center", va="bottom")
    ax2.annotate(
        "transformer runs 2x/step x N steps;\ntext_encoder + vae run once",
        xy=(0, sub_vals[0]),
        xytext=(0.5, max(sub_vals) * 0.7),
        fontsize=9,
        ha="center",
        color="gray",
    )

    fig.tight_layout()
    out = args.out or str(common.ensure_dir(common.FIGURES_DIR) / "param_distribution.png")
    fig.savefig(out, dpi=130)
    print(f"Wrote {out}")
    print(f"transformer={transformer_total / 1e9:.3f}B  qwen3~={qwen3 / 1e9:.3f}B  vae={vae / 1e6:.1f}M")


if __name__ == "__main__":
    main()
