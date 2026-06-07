#!/usr/bin/env python
"""
03_shape_trace_hooks.py — register forward hooks on EVERY submodule of the
Flux2Transformer2DModel, run ONE forward pass, and log the input/output
shape+dtype of every module in execution order. This is the empirical ground
truth for the shape table in detailed_architecture.md.

Shapes do not depend on weight VALUES, so by default this builds the model with
random weights (from config) on the chosen device — no need to load the 7.75 GB
checkpoint just to read shapes. Pass --real-weights to use the actual ckpt.

The transformer inputs (img_ids / txt_ids) are constructed with the pipeline's
own static helpers so the coordinate layout exactly matches real inference.

Usage:
    python 03_shape_trace_hooks.py                       # 512x512, random weights, cuda
    python 03_shape_trace_hooks.py --height 1024 --width 1024 --txt-len 512
    python 03_shape_trace_hooks.py --device cpu          # slow but no GPU needed
    python 03_shape_trace_hooks.py --real-weights --out reports/shape_trace.txt
"""

from __future__ import annotations

import argparse

import common


def _shape_of(x):
    import torch

    if isinstance(x, torch.Tensor):
        return f"{tuple(x.shape)}:{str(x.dtype).replace('torch.', '')}"
    if isinstance(x, (tuple, list)):
        inner = ", ".join(_shape_of(e) for e in x)
        return f"[{inner}]"
    if isinstance(x, dict):
        return "{" + ", ".join(f"{k}={_shape_of(v)}" for k, v in x.items()) + "}"
    if x is None:
        return "None"
    return type(x).__name__


def build_inputs(model, height, width, txt_len, batch, device, dtype):
    """Construct transformer inputs mirroring pipeline_flux2_klein.prepare_latents."""
    import torch
    from diffusers import Flux2KleinPipeline

    cfg = common.transformer_config()
    D_in = cfg["in_channels"]  # 128
    J = cfg["joint_attention_dim"]  # 7680
    f = common.vae_scale_factor() * 2  # 16
    lat_h = (2 * (height // f)) // 2
    lat_w = (2 * (width // f)) // 2
    img_seq = lat_h * lat_w

    # hidden_states: (B, img_seq, in_channels)
    hidden_states = torch.randn(batch, img_seq, D_in, device=device, dtype=dtype)
    # encoder_hidden_states: (B, txt_len, joint_attention_dim)
    encoder_hidden_states = torch.randn(batch, txt_len, J, device=device, dtype=dtype)

    # ids built from the pipeline's own static helpers (faithful coordinate layout)
    dummy_latents = torch.zeros(batch, D_in, lat_h, lat_w)  # (B, C, H, W) shape only
    img_ids = Flux2KleinPipeline._prepare_latent_ids(dummy_latents).to(device)  # (B, img_seq, 4)
    txt_ids = Flux2KleinPipeline._prepare_text_ids(encoder_hidden_states.float()).to(device)  # (B, txt_len, 4)

    timestep = torch.full((batch,), 0.5, device=device, dtype=dtype)  # pipeline passes t/1000

    return {
        "hidden_states": hidden_states,
        "encoder_hidden_states": encoder_hidden_states,
        "timestep": timestep,
        "img_ids": img_ids,
        "txt_ids": txt_ids,
        "guidance": None,
        "return_dict": False,
        "_meta": {"img_seq": img_seq, "txt_len": txt_len, "joint": img_seq + txt_len, "lat_hw": (lat_h, lat_w)},
    }


def main() -> None:
    import torch

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--height", type=int, default=512)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--txt-len", type=int, default=512)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--real-weights", action="store_true", help="load real checkpoint instead of random init")
    ap.add_argument("--out", type=str, default=None, help="write the trace to this file")
    ap.add_argument("--max-lines", type=int, default=100000)
    args = ap.parse_args()

    dtype = getattr(torch, args.dtype)
    device = args.device

    print(f"Building transformer (real_weights={args.real_weights}, device={device}, dtype={args.dtype}) ...")
    if args.real_weights:
        model = common.build_transformer(real_weights=True, dtype=dtype)
        model = model.to(device)
    else:
        model = common.build_transformer(real_weights=False, device=device, dtype=dtype)
    model.eval()

    name_map = {m: (n or "<root>") for n, m in model.named_modules()}
    records: list[dict] = []

    def make_hook(mod):
        def hook(module, inputs, kwargs, output):
            name = name_map.get(module, module.__class__.__name__)
            depth = 0 if name == "<root>" else name.count(".") + 1
            pos = ", ".join(_shape_of(i) for i in inputs)
            kw = ", ".join(f"{k}={_shape_of(v)}" for k, v in kwargs.items())
            records.append(
                {
                    "name": name,
                    "cls": module.__class__.__name__,
                    "depth": depth,
                    "in": ", ".join(s for s in (pos, kw) if s),
                    "out": _shape_of(output),
                }
            )

        return hook

    # with_kwargs=True so block-level keyword inputs (hidden_states=, etc.) are captured.
    handles = [m.register_forward_hook(make_hook(m), with_kwargs=True) for m in model.modules()]

    inputs = build_inputs(model, args.height, args.width, args.txt_len, args.batch, device, dtype)
    meta = inputs.pop("_meta")
    print(f"Input sizes: img_seq={meta['img_seq']} (latent {meta['lat_hw']}), "
          f"txt_len={meta['txt_len']}, joint={meta['joint']}")

    with torch.no_grad():
        out = model(**inputs)

    for h in handles:
        h.remove()

    lines = []
    lines.append("=" * 90)
    lines.append("SHAPE TRACE (execution order; indentation = module depth)")
    lines.append(
        f"  cfg: {args.height}x{args.width}  img_seq={meta['img_seq']}  txt_len={meta['txt_len']}  "
        f"joint={meta['joint']}  batch={args.batch}  dtype={args.dtype}"
    )
    lines.append("=" * 90)
    for r in records[: args.max_lines]:
        indent = "  " * r["depth"]
        lines.append(f"{indent}{r['name']} [{r['cls']}]")
        lines.append(f"{indent}    in : {r['in']}")
        lines.append(f"{indent}    out: {r['out']}")
    out_shape = out[0].shape if isinstance(out, (tuple, list)) else out.shape
    lines.append("=" * 90)
    lines.append(f"FINAL OUTPUT: {tuple(out_shape)}  (expected (B, img_seq, in_channels) = "
                 f"({args.batch}, {meta['img_seq']}, {common.transformer_config()['in_channels']}))")
    lines.append(f"Total modules fired: {len(records)}")

    text = "\n".join(lines)
    print(text)
    if args.out:
        path = common.Path(args.out)
        common.ensure_dir(path.parent if str(path.parent) not in ("", ".") else common.REPORTS_DIR)
        with open(path, "w") as f:
            f.write(text + "\n")
        print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
