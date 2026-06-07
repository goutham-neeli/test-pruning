#!/usr/bin/env python
"""
02_count_params_flops.py — parameter counts (empirical, from the built module)
and analytical FLOP accounting (from common.flop_breakdown) for the
Flux2Transformer2DModel.

Two independent sources of truth:
  * params  : counted from the actual nn.Module (meta build by default -> exact).
  * FLOPs   : computed analytically as f(height, width, txt_len, steps, CFG).
              Approximate (big matmuls + attention only); see common.flop_breakdown.

Outputs a params table, a per-forward FLOP breakdown (attention vs linear), a
resolution sweep, and optional CSVs.

Usage:
    python 02_count_params_flops.py
    python 02_count_params_flops.py --height 1024 --width 1024 --steps 50 --cfg
    python 02_count_params_flops.py --sweep 512,768,1024,1536,2048 --csv reports/flops.csv
"""

from __future__ import annotations

import argparse
import csv

import common


def params_table(model) -> dict:
    """Per top-level component param counts from the real module graph."""
    total = sum(p.numel() for p in model.parameters())
    rows = {name: sum(p.numel() for p in child.parameters()) for name, child in model.named_children()}
    return {"total": total, "components": rows}


def print_params(pt: dict) -> None:
    total = pt["total"]
    print("=" * 78)
    print("PARAMETERS (counted from the module graph)")
    print("=" * 78)
    print(f"Total: {common.human_count(total)} ({total:,})   bf16 = {total * 2 / 1e9:.3f} GB\n")
    wname = max(len(k) for k in pt["components"])
    for k, v in sorted(pt["components"].items(), key=lambda x: -x[1]):
        pct = 100 * v / total if total else 0
        print(f"  {k:<{wname}}  {common.human_count(v):>10}  ({pct:5.1f}%)")


def print_flops(fb: dict) -> None:
    c = fb["config"]
    pf = fb["per_forward"]
    print("\n" + "=" * 78)
    print(
        f"ANALYTICAL FLOPs  ({c['height']}x{c['width']}, txt={c['txt_len']}, "
        f"img_seq={c['image_seq_len']}, joint={c['joint_len']}, D={c['inner_dim']})"
    )
    print("=" * 78)
    fwd = pf["forward_total"]
    print(f"\nPer single forward pass: {common.human_flops(fwd)}")
    order = [
        ("double_linear", "double-stream linear/MLP"),
        ("double_attention", "double-stream attention"),
        ("single_linear", "single-stream linear/MLP"),
        ("single_attention", "single-stream attention"),
        ("embedders_head", "embedders + output head"),
    ]
    for key, label in order:
        v = pf[key]
        pct = 100 * v / fwd if fwd else 0
        print(f"  {label:<28} {common.human_flops(v):>14}  ({pct:5.1f}%)")
    print(f"  {'-' * 28} {'-' * 14}")
    print(
        f"  {'attention subtotal':<28} {common.human_flops(pf['attention_total']):>14}  "
        f"({100 * pf['attention_total'] / fwd:5.1f}%)"
    )
    print(
        f"  {'linear subtotal':<28} {common.human_flops(pf['linear_total']):>14}  "
        f"({100 * pf['linear_total'] / fwd:5.1f}%)"
    )
    print(
        f"\nWhole generation ({c['steps']} steps x {c['forwards_per_step']} forward/step"
        f"{' (CFG)' if c['cfg_guidance'] else ''}): {common.human_flops(fb['generation_total_flops'])}"
    )


def resolution_sweep(resolutions: list[int], txt_len: int, steps: int, cfg: bool) -> list[dict]:
    rows = []
    for res in resolutions:
        fb = common.flop_breakdown(res, res, txt_len=txt_len, steps=steps, cfg_guidance=cfg)
        pf = fb["per_forward"]
        rows.append(
            {
                "resolution": res,
                "image_seq_len": fb["config"]["image_seq_len"],
                "joint_len": fb["config"]["joint_len"],
                "forward_TFLOP": pf["forward_total"] / 1e12,
                "attention_TFLOP": pf["attention_total"] / 1e12,
                "linear_TFLOP": pf["linear_total"] / 1e12,
                "attention_frac": pf["attention_total"] / pf["forward_total"],
                "generation_TFLOP": fb["generation_total_flops"] / 1e12,
            }
        )
    return rows


def print_sweep(rows: list[dict]) -> None:
    print("\n" + "=" * 78)
    print("RESOLUTION SWEEP (per-forward; shows the quadratic attention knee)")
    print("=" * 78)
    print(f"  {'res':>6} {'img_seq':>8} {'joint':>7} {'fwd TF':>9} {'attn TF':>9} {'lin TF':>9} {'attn%':>6}")
    for r in rows:
        print(
            f"  {r['resolution']:>6} {r['image_seq_len']:>8} {r['joint_len']:>7} "
            f"{r['forward_TFLOP']:>9.2f} {r['attention_TFLOP']:>9.2f} "
            f"{r['linear_TFLOP']:>9.2f} {100 * r['attention_frac']:>5.1f}%"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--height", type=int, default=1024)
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--txt-len", type=int, default=512)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--cfg", action="store_true", help="account for classifier-free guidance (2x forwards/step)")
    ap.add_argument("--no-cfg", dest="cfg", action="store_false")
    ap.set_defaults(cfg=True)
    ap.add_argument("--sweep", type=str, default="512,768,1024,1536,2048", help="comma list of square resolutions")
    ap.add_argument("--real-weights", action="store_true")
    ap.add_argument("--device", type=str, default="meta")
    ap.add_argument("--csv", type=str, default=None, help="write sweep rows to this CSV")
    ap.add_argument("--skip-params", action="store_true", help="don't build the model (FLOPs only)")
    args = ap.parse_args()

    if not args.skip_params:
        print(f"Building transformer (real_weights={args.real_weights}, device={args.device}) ...")
        model = common.build_transformer(real_weights=args.real_weights, device=args.device)
        print_params(params_table(model))

    fb = common.flop_breakdown(
        args.height, args.width, txt_len=args.txt_len, steps=args.steps, cfg_guidance=args.cfg
    )
    print_flops(fb)

    resolutions = [int(x) for x in args.sweep.split(",") if x.strip()]
    rows = resolution_sweep(resolutions, args.txt_len, args.steps, args.cfg)
    print_sweep(rows)

    if args.csv:
        path = common.Path(args.csv)
        common.ensure_dir(path.parent if str(path.parent) not in ("", ".") else common.REPORTS_DIR)
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
