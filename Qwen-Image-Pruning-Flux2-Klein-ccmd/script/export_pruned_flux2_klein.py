"""
Export a trained PPCL student into a drop-in pruned transformer (brief Phase 3).

Loads the base Klein transformer, recreates the distill blocks, loads the trained
distill checkpoint, then runs `build_pruned_model` to assemble the pruned,
contiguously-renumbered transformer and `save_pretrained` it as a standard diffusers
transformer dir (config.json + diffusion_pytorch_model.safetensors). The result is a
drop-in for the UNCHANGED Flux2KleinPipeline: point the pipeline's transformer at
this folder (or copy it over the model's `transformer/`).

A reload through the base `Flux2Transformer2DModel` confirms zero key errors.

  python script/export_pruned_flux2_klein.py \
      --model_path /home/gtm/2026/hf_hub_models/FLUX.2-klein-base-4B \
      --distill_ckpt output/distill_flux2_klein/20000/distill_blocks.pt \
      --output_dir output/pruned_transformer

--dry-run-meta validates the surgery (counts/renumber) at real depth on `meta`,
no checkpoint or save required.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=str, default="/home/gtm/2026/hf_hub_models/FLUX.2-klein-base-4B")
    p.add_argument("--distill_ckpt", type=str, default=None, help="distill_blocks.pt from training")
    p.add_argument("--double_intervals", type=str, default=None, help="override; else read from ckpt")
    p.add_argument("--single_intervals", type=str, default=None)
    p.add_argument("--output_dir", type=str, default="output/pruned_transformer")
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--dry_run_meta", "--dry-run-meta", dest="dry_run_meta", action="store_true")
    return p.parse_args()


def _intervals(args, ckpt):
    if args.double_intervals is not None and args.single_intervals is not None:
        return json.loads(args.double_intervals), json.loads(args.single_intervals)
    if ckpt is not None:
        return ckpt["double_intervals"], ckpt["single_intervals"]
    # dry-run default
    return json.loads(args.double_intervals or "[]"), json.loads(args.single_intervals or "[[3,5],[9,11],[14,16]]")


def main():
    args = parse_args()
    import torch
    from diffusers import Flux2Transformer2DModel
    from src.transformer_flux2_pruning import Flux2KleinPruningTransformer

    if args.dry_run_meta:
        with open(os.path.join(args.model_path, "transformer", "config.json")) as f:
            cfg = json.load(f)
        di, si = _intervals(args, None)
        with torch.device("meta"):
            t = Flux2KleinPruningTransformer.from_config(cfg)
        t.init_distill(di, si)
        new_sd, new_cfg = t.assemble_pruned_state_dict()
        print(f"[meta] pruned: {new_cfg['num_layers']} double / {new_cfg['num_single_layers']} single; "
              f"{len(new_sd)} state-dict keys assembled (no save on meta).")
        print("[meta] OK: surgery planning + renumber valid at real depth.")
        return 0

    dtype = getattr(torch, args.dtype)
    ckpt = torch.load(args.distill_ckpt, map_location="cpu") if args.distill_ckpt else None
    di, si = _intervals(args, ckpt)

    transformer = Flux2KleinPruningTransformer.from_pretrained(
        args.model_path, subfolder="transformer", torch_dtype=dtype
    )
    transformer.init_distill(di, si)
    if ckpt is not None:
        transformer.double_distill_blocks.load_state_dict(ckpt["double_distill_blocks"])
        transformer.single_distill_blocks.load_state_dict(ckpt["single_distill_blocks"])
    else:
        print("WARNING: no --distill_ckpt; exporting UNTRAINED (deepcopy-init) students.")

    # Pass dtype so the pruned model is built/saved in (e.g.) bf16 -- otherwise
    # from_config instantiates float32 params and the saved model is ~2x the size.
    pruned, new_cfg = transformer.build_pruned_model(dtype=dtype)
    os.makedirs(args.output_dir, exist_ok=True)
    pruned.save_pretrained(args.output_dir)

    reloaded = Flux2Transformer2DModel.from_pretrained(args.output_dir, torch_dtype=dtype)
    assert len(reloaded.transformer_blocks) == new_cfg["num_layers"]
    assert len(reloaded.single_transformer_blocks) == new_cfg["num_single_layers"]
    print(f"exported pruned transformer -> {args.output_dir} "
          f"({new_cfg['num_layers']} double / {new_cfg['num_single_layers']} single); reload OK, no key errors.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
