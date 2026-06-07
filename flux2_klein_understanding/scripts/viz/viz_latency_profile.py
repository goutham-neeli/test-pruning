#!/usr/bin/env python
"""
viz_latency_profile.py — measure where wall-clock time goes inside ONE
transformer forward pass on the GPU, using CUDA events on per-module hooks, and
plot it. This is the empirical complement to the analytical FLOP model.

Needs real weights and a CUDA device (this is the H100 script). Random-init
weights (default) give the SAME timing as the real checkpoint (timing depends on
shapes/dtype, not values) while skipping the 7.75 GB load; pass --real-weights
to load the actual checkpoint.

Outputs:
  * per-category timing (double blocks / single blocks / embedders+head)
  * per-block timing (shows block-to-block uniformity)
  * optional torch.profiler key-averages table (--profiler)
Saves PNG to ../figures/latency_profile.png

Usage:
    python viz_latency_profile.py --height 1024 --width 1024 --txt-len 512 --iters 20
    python viz_latency_profile.py --real-weights --compile --profiler
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common  # noqa: E402


def build_inputs(height, width, txt_len, batch, device, dtype):
    import torch
    from diffusers import Flux2KleinPipeline

    cfg = common.transformer_config()
    D_in, J = cfg["in_channels"], cfg["joint_attention_dim"]
    f = common.vae_scale_factor() * 2
    lat_h = (2 * (height // f)) // 2
    lat_w = (2 * (width // f)) // 2
    img_seq = lat_h * lat_w
    hs = torch.randn(batch, img_seq, D_in, device=device, dtype=dtype)
    ehs = torch.randn(batch, txt_len, J, device=device, dtype=dtype)
    img_ids = Flux2KleinPipeline._prepare_latent_ids(torch.zeros(batch, D_in, lat_h, lat_w)).to(device)
    txt_ids = Flux2KleinPipeline._prepare_text_ids(ehs.float()).to(device)
    timestep = torch.full((batch,), 0.5, device=device, dtype=dtype)
    return dict(hidden_states=hs, encoder_hidden_states=ehs, timestep=timestep,
                img_ids=img_ids, txt_ids=txt_ids, guidance=None, return_dict=False), img_seq


def main() -> None:
    import torch

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--height", type=int, default=1024)
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--txt-len", type=int, default=512)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--real-weights", action="store_true")
    ap.add_argument("--compile", action="store_true", help="torch.compile the model first")
    ap.add_argument("--profiler", action="store_true", help="also dump a torch.profiler key-averages table")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    if args.device != "cuda" or not torch.cuda.is_available():
        print("WARNING: this script is meant for CUDA; per-module CUDA-event timing needs a GPU.")
    dtype = getattr(torch, args.dtype)

    print(f"Building transformer (real_weights={args.real_weights}) ...")
    if args.real_weights:
        model = common.build_transformer(real_weights=True, dtype=dtype).to(args.device)
    else:
        model = common.build_transformer(real_weights=False, device=args.device, dtype=dtype)
    model.eval()
    if args.compile:
        print("torch.compile(mode='max-autotune') ...")
        model = torch.compile(model, mode="max-autotune")

    inputs, img_seq = build_inputs(args.height, args.width, args.txt_len, args.batch, args.device, dtype)
    joint = img_seq + args.txt_len
    print(f"img_seq={img_seq}  txt_len={args.txt_len}  joint={joint}")

    # Per-module CUDA-event timing via hooks on the blocks + embedders.
    timed = {}
    starts = {}

    def categorize(name: str) -> str:
        if name.startswith("transformer_blocks."):
            return "double_blocks"
        if name.startswith("single_transformer_blocks."):
            return "single_blocks"
        return "embedders_head"

    target_names = set()
    for n, _ in model.named_modules():
        if n.count(".") == 1 and (n.startswith("transformer_blocks.") or n.startswith("single_transformer_blocks.")):
            target_names.add(n)
        if n in ("x_embedder", "context_embedder", "time_guidance_embed", "norm_out", "proj_out"):
            target_names.add(n)

    name_map = {m: n for n, m in model.named_modules()}
    handles = []
    for m, n in [(m, name_map[m]) for m in model.modules() if name_map.get(m) in target_names]:
        def pre(mod, inp, _n=n):
            e = torch.cuda.Event(enable_timing=True)
            e.record()
            starts[_n] = e

        def post(mod, inp, out, _n=n):
            e = torch.cuda.Event(enable_timing=True)
            e.record()
            timed.setdefault(_n, []).append((starts[_n], e))

        handles.append(m.register_forward_pre_hook(pre))
        handles.append(m.register_forward_hook(post))

    @torch.no_grad()
    def run_once():
        return model(**inputs)

    # warmup
    for _ in range(args.warmup):
        run_once()
    torch.cuda.synchronize()

    # timed full-forward
    full = []
    for _ in range(args.iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        run_once()
        e.record()
        torch.cuda.synchronize()
        full.append(s.elapsed_time(e))

    for h in handles:
        h.remove()

    # aggregate per-module average ms (events accumulated across warmup+timed; use last `iters`)
    per_module_ms = {}
    for n, evlist in timed.items():
        evs = evlist[-args.iters:]
        per_module_ms[n] = sum(s.elapsed_time(e) for s, e in evs) / max(len(evs), 1)

    cat_ms = {"double_blocks": 0.0, "single_blocks": 0.0, "embedders_head": 0.0}
    for n, ms in per_module_ms.items():
        cat_ms[categorize(n)] += ms

    avg_full = sum(full) / len(full)
    print("\n=== per-forward latency ===")
    print(f"full forward (measured): {avg_full:.2f} ms")
    for k, v in cat_ms.items():
        print(f"  {k:<16} {v:7.2f} ms  ({100 * v / avg_full:5.1f}%)")
    print(f"NOTE: a CFG step runs the transformer 2x => ~{2 * avg_full:.1f} ms/step")
    print(f"      50-step CFG generation (transformer only) ~ {2 * avg_full * 50 / 1000:.2f} s")

    # ---- plot ----
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5))

    cats = list(cat_ms.keys())
    vals = [cat_ms[c] for c in cats]
    ax1.bar(cats, vals, color=["#C44E52", "#4C72B0", "#55A868"])
    ax1.set_ylabel("avg ms / forward")
    ax1.set_title(f"Forward-pass time by category ({args.height}x{args.width}, {args.dtype})")
    for i, v in enumerate(vals):
        ax1.text(i, v, f"{v:.1f}ms\n{100 * v / avg_full:.0f}%", ha="center", va="bottom", fontsize=9)

    dbl = sorted([(int(n.split(".")[1]), ms) for n, ms in per_module_ms.items()
                  if n.startswith("transformer_blocks.")])
    sgl = sorted([(int(n.split(".")[1]), ms) for n, ms in per_module_ms.items()
                  if n.startswith("single_transformer_blocks.")])
    if dbl:
        ax2.plot([i for i, _ in dbl], [m for _, m in dbl], marker="o", label="double blocks", color="#C44E52")
    if sgl:
        ax2.plot([i for i, _ in sgl], [m for _, m in sgl], marker="s", label="single blocks", color="#4C72B0")
    ax2.set_xlabel("block index")
    ax2.set_ylabel("avg ms")
    ax2.set_title("Per-block latency (uniformity check)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    out = args.out or str(common.ensure_dir(common.FIGURES_DIR) / "latency_profile.png")
    fig.savefig(out, dpi=130)
    print(f"\nWrote {out}")

    if args.profiler:
        from torch.profiler import ProfilerActivity, profile

        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
            for _ in range(5):
                run_once()
            torch.cuda.synchronize()
        table = prof.key_averages().table(sort_by="cuda_time_total", row_limit=30)
        print(table)
        ppath = common.ensure_dir(common.REPORTS_DIR) / "profiler_key_averages.txt"
        with open(ppath, "w") as f:
            f.write(table)
        print(f"Wrote {ppath}")


if __name__ == "__main__":
    main()
