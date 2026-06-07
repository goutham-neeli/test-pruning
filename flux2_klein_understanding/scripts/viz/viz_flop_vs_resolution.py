#!/usr/bin/env python
"""
viz_flop_vs_resolution.py — show how transformer compute scales with image
resolution and text length, separating attention (O(L^2)) from linear (O(L)).

Panels:
  (1) per-forward TFLOPs vs square resolution, stacked attention vs linear
  (2) attention fraction of per-forward FLOPs vs resolution (the "knee")
  (3) per-forward TFLOPs vs text length (at a fixed resolution)

Pure analytical (common.flop_breakdown); no torch, no weights, no GPU.
Saves PNG to ../figures/flop_vs_resolution.png

Usage:
    python viz_flop_vs_resolution.py
    python viz_flop_vs_resolution.py --resolutions 256,512,768,1024,1536,2048,3072
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--resolutions", type=str, default="256,512,768,1024,1536,2048,3072")
    ap.add_argument("--txt-len", type=int, default=512)
    ap.add_argument("--fixed-res", type=int, default=1024, help="resolution for the txt-len sweep panel")
    ap.add_argument("--txt-lens", type=str, default="64,128,256,512,1024")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    resolutions = [int(x) for x in args.resolutions.split(",") if x.strip()]
    attn, lin, frac, imgseq = [], [], [], []
    for res in resolutions:
        fb = common.flop_breakdown(res, res, txt_len=args.txt_len, steps=1, cfg_guidance=False)
        pf = fb["per_forward"]
        attn.append(pf["attention_total"] / 1e12)
        lin.append(pf["linear_total"] / 1e12)
        frac.append(100 * pf["attention_total"] / pf["forward_total"])
        imgseq.append(fb["config"]["image_seq_len"])

    txt_lens = [int(x) for x in args.txt_lens.split(",") if x.strip()]
    txt_fwd = []
    for tl in txt_lens:
        fb = common.flop_breakdown(args.fixed_res, args.fixed_res, txt_len=tl, steps=1, cfg_guidance=False)
        txt_fwd.append(fb["per_forward"]["forward_total"] / 1e12)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

    # Panel 1: stacked attention vs linear
    ax = axes[0]
    ax.bar(range(len(resolutions)), lin, label="linear / MLP (O(L))", color="#4C72B0")
    ax.bar(range(len(resolutions)), attn, bottom=lin, label="attention (O(L^2))", color="#C44E52")
    ax.set_xticks(range(len(resolutions)))
    ax.set_xticklabels([str(r) for r in resolutions], rotation=45)
    ax.set_xlabel("square resolution (px)")
    ax.set_ylabel("per-forward TFLOPs")
    ax.set_title(f"Per-forward FLOPs vs resolution (txt={args.txt_len})")
    ax.legend()

    # Panel 2: attention fraction (the knee)
    ax = axes[1]
    ax.plot(resolutions, frac, marker="o", color="#C44E52")
    ax.set_xlabel("square resolution (px)")
    ax.set_ylabel("attention % of per-forward FLOPs")
    ax.set_title("Attention share grows with resolution (quadratic knee)")
    ax.grid(True, alpha=0.3)
    for x, y, s in zip(resolutions, frac, imgseq):
        ax.annotate(f"{y:.0f}%\nseq={s}", (x, y), fontsize=7, ha="center", va="bottom")

    # Panel 3: vs text length
    ax = axes[2]
    ax.plot(txt_lens, txt_fwd, marker="s", color="#55A868")
    ax.set_xlabel("text sequence length (tokens)")
    ax.set_ylabel("per-forward TFLOPs")
    ax.set_title(f"Per-forward FLOPs vs txt length (res={args.fixed_res})")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    out = args.out or str(common.ensure_dir(common.FIGURES_DIR) / "flop_vs_resolution.png")
    fig.savefig(out, dpi=130)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
