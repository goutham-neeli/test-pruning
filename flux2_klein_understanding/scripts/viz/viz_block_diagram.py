#!/usr/bin/env python
"""
viz_block_diagram.py — schematic diagrams of the two Flux2 transformer block
types, drawn with matplotlib primitives (no graphviz needed).

  figures/block_double_stream.png  : Flux2TransformerBlock (MMDiT dual stream)
  figures/block_single_stream.png  : Flux2SingleTransformerBlock (parallel block)

These mirror the forward() bodies in transformer_flux2.py:
  * Flux2TransformerBlock.forward     (img + txt lanes, joint attention)
  * Flux2SingleTransformerBlock.forward + Flux2ParallelSelfAttnProcessor

Usage:
    python viz_block_diagram.py
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common  # noqa: E402


def _box(ax, x, y, w, h, text, color, fontsize=8):
    import matplotlib.patches as mpatches

    box = mpatches.FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.03",
        linewidth=1.2, edgecolor="#333333", facecolor=color,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, wrap=True)
    return (x + w / 2, y, x + w / 2, y + h)  # (cx, ybottom, cx, ytop)


def _arrow(ax, x1, y1, x2, y2, color="#333333"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.2))


def draw_double_stream(D, heads, head_dim, mlp_hidden):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 12))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 13)
    ax.axis("off")
    ax.set_title(
        f"Flux2TransformerBlock (double / MMDiT)   D={D}, heads={heads}x{head_dim}, ff_inner={mlp_hidden}",
        fontsize=11,
    )

    img_c, txt_c = "#cfe2f3", "#fce5cd"
    attn_c, op_c = "#d9ead3", "#ead1dc"

    # Inputs
    _box(ax, 0.5, 12, 3.5, 0.7, "hidden_states (img)\n(B, img_seq, D)", img_c)
    _box(ax, 6.0, 12, 3.5, 0.7, "encoder_hidden_states (txt)\n(B, txt, D)", txt_c)

    # Norm + modulation (img / txt)
    _box(ax, 0.5, 10.8, 3.5, 0.8, "norm1 (LayerNorm, no affine)\n*(1+scale_msa)+shift_msa", img_c)
    _box(ax, 6.0, 10.8, 3.5, 0.8, "norm1_context\n*(1+c_scale_msa)+c_shift_msa", txt_c)

    # Joint attention
    _box(ax, 2.3, 9.0, 5.4, 1.2,
         "Flux2Attention (JOINT)\nconcat[txt, img] -> QKV + RMSNorm(QK) + RoPE\n"
         "SDPA over L=txt+img  ->  split back to (txt | img)", attn_c, fontsize=8)
    _arrow(ax, 2.25, 11.2, 3.5, 10.2)   # img norm -> attn
    _arrow(ax, 7.75, 11.2, 6.5, 10.2)   # txt norm -> attn

    # gates + residual
    _box(ax, 0.5, 7.6, 3.5, 0.8, "* gate_msa\n+ residual(img)", op_c)
    _box(ax, 6.0, 7.6, 3.5, 0.8, "* c_gate_msa\n+ residual(txt)", op_c)
    _arrow(ax, 4.0, 9.0, 2.25, 8.4)
    _arrow(ax, 6.0, 9.0, 7.75, 8.4)
    _arrow(ax, 2.25, 12.0, 2.25, 11.6)
    _arrow(ax, 7.75, 12.0, 7.75, 11.6)

    # FF img / txt
    _box(ax, 0.5, 6.2, 3.5, 0.8, "norm2 + mod_mlp", img_c)
    _box(ax, 6.0, 6.2, 3.5, 0.8, "norm2_context + mod_mlp", txt_c)
    _box(ax, 0.5, 4.6, 3.5, 1.1, f"ff (SwiGLU)\nLinear D->2*{mlp_hidden}\nLinear {mlp_hidden}->D", img_c)
    _box(ax, 6.0, 4.6, 3.5, 1.1, f"ff_context (SwiGLU)\nLinear D->2*{mlp_hidden}\nLinear {mlp_hidden}->D", txt_c)
    _box(ax, 0.5, 3.2, 3.5, 0.8, "* gate_mlp + residual", op_c)
    _box(ax, 6.0, 3.2, 3.5, 0.8, "* c_gate_mlp + residual", op_c)
    for cx in (2.25, 7.75):
        _arrow(ax, cx, 7.6, cx, 7.0)
        _arrow(ax, cx, 6.2, cx, 5.7)
        _arrow(ax, cx, 4.6, cx, 4.0)

    # Outputs
    _box(ax, 0.5, 1.8, 3.5, 0.7, "hidden_states (img) out", img_c)
    _box(ax, 6.0, 1.8, 3.5, 0.7, "encoder_hidden_states out", txt_c)
    _arrow(ax, 2.25, 3.2, 2.25, 2.5)
    _arrow(ax, 7.75, 3.2, 7.75, 2.5)

    ax.text(5, 0.7, "Shared modulation params come from double_stream_modulation_img / _txt (2 sets each).",
            ha="center", fontsize=8, color="gray")

    fig.tight_layout()
    out = str(common.ensure_dir(common.FIGURES_DIR) / "block_double_stream.png")
    fig.savefig(out, dpi=130)
    print(f"Wrote {out}")
    plt.close(fig)


def draw_single_stream(D, heads, head_dim, mlp_hidden):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 12))
    ax.set_xlim(0, 8)
    ax.set_ylim(0, 13)
    ax.axis("off")
    ax.set_title(
        f"Flux2SingleTransformerBlock (parallel / ViT-22B style)\nD={D}, heads={heads}x{head_dim}, mlp_hidden={mlp_hidden}",
        fontsize=11,
    )

    c_in, c_norm, c_proj, c_attn, c_mlp, c_op = "#cfe2f3", "#d9d2e9", "#fff2cc", "#d9ead3", "#fce5cd", "#ead1dc"

    _box(ax, 1.5, 12, 5, 0.7, "hidden_states = concat[txt, img]\n(B, txt+img, D)", c_in)
    _box(ax, 1.5, 10.9, 5, 0.7, "norm (LayerNorm) * (1+mod_scale) + mod_shift", c_norm)
    _box(ax, 1.5, 9.4, 5, 1.0,
         f"to_qkv_mlp_proj : Linear(D -> 3D + 2*{mlp_hidden})\n(FUSED attn-QKV + MLP-in)", c_proj)

    # split into two lanes
    _box(ax, 0.5, 7.6, 3.3, 1.1,
         f"qkv (3D) -> heads\nRMSNorm(Q,K) + RoPE\nSDPA -> (B,L,D)", c_attn, fontsize=8)
    _box(ax, 4.2, 7.6, 3.3, 1.1, f"mlp ({mlp_hidden}*2)\nSwiGLU gate\n-> (B,L,{mlp_hidden})", c_mlp, fontsize=8)
    _arrow(ax, 3.5, 9.4, 2.1, 8.7)
    _arrow(ax, 4.5, 9.4, 5.8, 8.7)

    _box(ax, 1.5, 6.0, 5, 1.0,
         f"concat[attn_out (D), mlp_out ({mlp_hidden})]\nto_out : Linear({D + mlp_hidden} -> D)\n(FUSED attn-out + MLP-out)", c_proj, fontsize=8)
    _arrow(ax, 2.1, 7.6, 3.0, 7.0)
    _arrow(ax, 5.8, 7.6, 5.0, 7.0)

    _box(ax, 1.5, 4.6, 5, 0.8, "* mod_gate + residual", c_op)
    _arrow(ax, 4.0, 6.0, 4.0, 5.4)
    _box(ax, 1.5, 3.2, 5, 0.7, "hidden_states out\n(txt sliced off after last single block)", c_in)
    _arrow(ax, 4.0, 4.6, 4.0, 3.9)
    for y0, y1 in [(12, 11.6), (10.9, 10.4)]:
        _arrow(ax, 4.0, y0, 4.0, y1)

    ax.text(4, 2.2,
            "One modulation set (single_stream_modulation).\nAttention + MLP run in PARALLEL on the same norm input,\n"
            "with input and output projections fused into 2 big GEMMs.",
            ha="center", fontsize=8, color="gray")

    fig.tight_layout()
    out = str(common.ensure_dir(common.FIGURES_DIR) / "block_single_stream.png")
    fig.savefig(out, dpi=130)
    print(f"Wrote {out}")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=str, default=None)
    args = ap.parse_args()
    if args.out_dir:
        common.FIGURES_DIR = common.Path(args.out_dir)

    d = common.derived_dims()
    draw_double_stream(d["inner_dim"], d["heads"], d["head_dim"], d["mlp_hidden_dim"])
    draw_single_stream(d["inner_dim"], d["heads"], d["head_dim"], d["mlp_hidden_dim"])


if __name__ == "__main__":
    main()
