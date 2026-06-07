#!/usr/bin/env python
"""
01_print_module_tree.py — print the Flux2Transformer2DModel module tree with
per-module parameter counts and Linear shapes, then summarize params by
top-level component and by repeated block type.

By default the model is built on the `meta` device straight from config.json:
this is instant, allocates no memory, and the parameter counts / layer shapes
are EXACT (they are defined by the config, not the weight values). Pass
--real-weights to load the actual 7.75 GB checkpoint instead.

Outputs:
  * a depth-limited module tree to stdout
  * a per-component + per-block-type summary table
  * (optional) a JSON report via --json

Usage:
    python 01_print_module_tree.py
    python 01_print_module_tree.py --max-depth 3 --json reports/param_report.json
    python 01_print_module_tree.py --real-weights        # loads real ckpt (CPU/GPU)
"""

from __future__ import annotations

import argparse
import json

import common


def module_param_count(module) -> int:
    return sum(p.numel() for p in module.parameters())


def linear_shape_str(module) -> str:
    import torch.nn as nn

    if isinstance(module, nn.Linear):
        bias = module.bias is not None
        return f"Linear({module.in_features}->{module.out_features}, bias={bias})"
    if isinstance(module, (nn.LayerNorm,)):
        return f"LayerNorm(elementwise_affine={module.elementwise_affine})"
    if isinstance(module, nn.RMSNorm):
        return f"RMSNorm(dim={module.normalized_shape}, affine={module.elementwise_affine})"
    return module.__class__.__name__


def print_tree(model, max_depth: int) -> None:
    print("\n" + "=" * 78)
    print(f"MODULE TREE (max_depth={max_depth})")
    print("=" * 78)
    for name, module in model.named_modules():
        if name == "":
            depth = 0
        else:
            depth = name.count(".") + 1
        if depth > max_depth:
            continue
        indent = "  " * depth
        label = name.split(".")[-1] if name else model.__class__.__name__
        n_params = module_param_count(module)
        # Only annotate shape for "interesting" leaves to keep it readable.
        extra = linear_shape_str(module)
        params_str = f"[{common.human_count(n_params)}]" if n_params else ""
        print(f"{indent}{label}: {extra} {params_str}")


def summarize(model) -> dict:
    """Group params by top-level child and by repeated block type."""
    total = module_param_count(model)
    by_component = {}
    for name, child in model.named_children():
        by_component[name] = module_param_count(child)

    # Per-block-type: pull one representative block and multiply.
    block_types = {}
    d = common.derived_dims()
    if len(model.transformer_blocks) > 0:
        one = module_param_count(model.transformer_blocks[0])
        block_types["Flux2TransformerBlock (double)"] = {
            "per_block": one,
            "count": len(model.transformer_blocks),
            "total": one * len(model.transformer_blocks),
        }
    if len(model.single_transformer_blocks) > 0:
        one = module_param_count(model.single_transformer_blocks[0])
        block_types["Flux2SingleTransformerBlock (single)"] = {
            "per_block": one,
            "count": len(model.single_transformer_blocks),
            "total": one * len(model.single_transformer_blocks),
        }

    return {
        "total_params": total,
        "by_top_level_component": by_component,
        "by_block_type": block_types,
        "derived_dims": d,
    }


def print_summary(summary: dict) -> None:
    total = summary["total_params"]
    print("\n" + "=" * 78)
    print("PARAMETER SUMMARY")
    print("=" * 78)

    print(f"\nTotal transformer params: {common.human_count(total)} ({total:,})")
    bytes_bf16 = total * 2
    print(f"  bf16 footprint:         {bytes_bf16 / 1e9:.3f} GB")

    print("\nBy top-level component:")
    comp = summary["by_top_level_component"]
    wname = max(len(k) for k in comp)
    for k, v in sorted(comp.items(), key=lambda x: -x[1]):
        pct = 100 * v / total if total else 0
        print(f"  {k:<{wname}}  {common.human_count(v):>10}  ({pct:5.1f}%)")

    print("\nBy repeated block type:")
    for k, info in summary["by_block_type"].items():
        pct = 100 * info["total"] / total if total else 0
        print(
            f"  {k}\n"
            f"      per_block={common.human_count(info['per_block'])}  "
            f"x{info['count']}  =  {common.human_count(info['total'])}  ({pct:.1f}% of model)"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-depth", type=int, default=2, help="module tree depth (default 2)")
    ap.add_argument("--real-weights", action="store_true", help="load the real checkpoint instead of meta")
    ap.add_argument("--device", type=str, default="meta", help="device for structure build (default meta)")
    ap.add_argument("--json", type=str, default=None, help="write the param summary as JSON here")
    args = ap.parse_args()

    print(f"Building transformer (real_weights={args.real_weights}, device={args.device}) ...")
    model = common.build_transformer(real_weights=args.real_weights, device=args.device)

    print_tree(model, args.max_depth)
    summary = summarize(model)
    print_summary(summary)

    if args.json:
        path = common.Path(args.json)
        common.ensure_dir(path.parent if str(path.parent) not in ("", ".") else common.REPORTS_DIR)
        with open(path, "w") as f:
            json.dump(summary, f, indent=2, default=str)
        print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
