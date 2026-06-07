#!/usr/bin/env python
"""
viz_seqlen_attention.py — how the joint attention sequence length and the cost
of a naive (materialized) attention matrix grow with image resolution, and why
a fused/flash attention kernel matters.

Panels:
  (1) image_seq_len and joint_len (txt+img) vs square resolution
  (2) naive attention score-matrix memory per block (all heads, bf16) vs the
      O(L) memory a flash/fused kernel uses instead (log scale)

Pure analytical (config-driven); no torch / weights / GPU.
Saves PNG to ../figures/seqlen_attention.png

Usage:
    python viz_seqlen_attention.py
    python viz_seqlen_attention.py --resolutions 256,512,1024,2048,4096 --txt-len 512
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--resolutions", type=str, default="256,512,768,1024,1536,2048,3072,4096")
    ap.add_argument("--txt-len", type=int, default=512)
    ap.add_argument("--bytes-per-elem", type=int, default=2, help="bf16=2")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = common.derived_dims()
    heads, head_dim, D = d["heads"], d["head_dim"], d["inner_dim"]

    resolutions = [int(x) for x in args.resolutions.split(",") if x.strip()]
    img_seq, joint, naive_mem_gb, flash_mem_gb = [], [], [], []
    for res in resolutions:
        sl = common.seq_lens(res, res, args.txt_len)
        L = sl["joint_len"]
        img_seq.append(sl["image_seq_len"])
        joint.append(L)
        # naive scores: heads * L * L elements (per block), bf16
        naive = heads * L * L * args.bytes_per_elem
        naive_mem_gb.append(naive / 1e9)
        # flash/fused: Q,K,V + O streamed, ~ 4 * L * D elements (no LxL materialized)
        flash = 4 * L * D * args.bytes_per_elem
        flash_mem_gb.append(flash / 1e9)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5))

    ax1.plot(resolutions, joint, marker="o", label="joint_len (txt+img)", color="#C44E52")
    ax1.plot(resolutions, img_seq, marker="s", label="image_seq_len", color="#4C72B0")
    ax1.axhline(args.txt_len, ls="--", color="gray", alpha=0.6, label=f"txt_len={args.txt_len}")
    ax1.set_xlabel("square resolution (px)")
    ax1.set_ylabel("tokens")
    ax1.set_title("Attention sequence length vs resolution")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    for x, y in zip(resolutions, joint):
        ax1.annotate(str(y), (x, y), fontsize=7, ha="center", va="bottom")

    ax2.plot(resolutions, naive_mem_gb, marker="o", label="naive scores (heads*L^2, bf16)", color="#C44E52")
    ax2.plot(resolutions, flash_mem_gb, marker="s", label="flash/fused (~4*L*D, bf16)", color="#55A868")
    ax2.set_yscale("log")
    ax2.set_xlabel("square resolution (px)")
    ax2.set_ylabel("attention memory per block (GB, log)")
    ax2.set_title(f"Why fused attention matters ({heads} heads, head_dim {head_dim})")
    ax2.legend()
    ax2.grid(True, alpha=0.3, which="both")

    fig.tight_layout()
    out = args.out or str(common.ensure_dir(common.FIGURES_DIR) / "seqlen_attention.png")
    fig.savefig(out, dpi=130)
    print(f"Wrote {out}")
    for r, j, n in zip(resolutions, joint, naive_mem_gb):
        print(f"  res={r:>5}  joint_len={j:>6}  naive_score_mem/block={n:8.3f} GB")


if __name__ == "__main__":
    main()
