"""
Runner for the FLUX.2-Klein-base-4B block scan (brief Phase 2a / Phase 3 step 1).

Produces a per-block redundancy map (double vs single made explicit) used to pick
PPCL interval-merge depth-pruning targets. Writes a JSON report.

Two modes
---------
--dry-run-meta   GPU-FREE plumbing check. Builds the transformer on the `meta`
                 device (no real allocation) from the model config, then exercises
                 the skip-swap and hook wiring WITHOUT any forward. Asserts the two
                 block lists have the expected lengths/indexing. This is the check
                 we can stand behind before the GPU arrives.

(default)        TODO(GPU): the real scan. Loads Flux2KleinPipeline, runs the
                 contribution pass (skip each block, regenerate, measure delta) and
                 the CKA pass (hook activations on calibration prompts), then writes
                 the ranked report.

Exact GPU commands
------------------
  # plumbing only, no GPU:
  python script/block_scan_flux2_klein.py --dry-run-meta \
      --model_path /home/gtm/2026/hf_hub_models/FLUX.2-klein-base-4B

  # full scan on the GPU box:
  python script/block_scan_flux2_klein.py \
      --model_path /home/gtm/2026/hf_hub_models/FLUX.2-klein-base-4B \
      --prompts script/scan_prompts.txt \
      --device cuda --guidance_scale 4 --num_inference_steps 50 \
      --output output/block_scan/flux2_klein_scan.json
"""

import argparse
import json
import os
import sys

# make `import src...` work when launched from repo root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.flux2_klein_block_scan import (  # noqa: E402
    BlockActivationRecorder,
    find_redundant_intervals,
    rank_droppable,
    skip_blocks,
)


def parse_args():
    p = argparse.ArgumentParser(description="FLUX.2-Klein block-scan diagnostic")
    p.add_argument("--model_path", type=str, default="/home/gtm/2026/hf_hub_models/FLUX.2-klein-base-4B")
    p.add_argument("--prompts", type=str, default=None, help="text file, one prompt per line")
    p.add_argument("--num_prompts", type=int, default=16, help="cap on prompts used")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--height", type=int, default=1024)
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--guidance_scale", type=float, default=4.0)
    p.add_argument("--num_inference_steps", type=int, default=50)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--dtype", type=str, default="bfloat16")
    # interval finding
    p.add_argument("--fo_threshold_double", type=float, default=0.15)
    p.add_argument("--fo_threshold_single", type=float, default=0.10)
    p.add_argument("--min_interval_len", type=int, default=2)
    p.add_argument("--output", type=str, default="output/block_scan/flux2_klein_scan.json")
    p.add_argument("--dry_run_meta", "--dry-run-meta", dest="dry_run_meta", action="store_true")
    return p.parse_args()


def _load_transformer_config(model_path: str) -> dict:
    with open(os.path.join(model_path, "transformer", "config.json")) as f:
        return json.load(f)


def dry_run_meta(args) -> int:
    """GPU-free: meta construction + skip/hook wiring assertions. No forward."""
    import torch
    from diffusers import Flux2Transformer2DModel

    cfg = _load_transformer_config(args.model_path)
    n_double = cfg["num_layers"]
    n_single = cfg["num_single_layers"]
    print(f"[meta] config: num_layers={n_double}, num_single_layers={n_single}, "
          f"inner_dim={cfg['num_attention_heads'] * cfg['attention_head_dim']}")

    with torch.device("meta"):
        model = Flux2Transformer2DModel.from_config(cfg)

    assert len(model.transformer_blocks) == n_double, "double block count mismatch"
    assert len(model.single_transformer_blocks) == n_single, "single block count mismatch"

    # skip-swap must preserve list length + indexing and restore cleanly
    orig_d = list(model.transformer_blocks)
    orig_s = list(model.single_transformer_blocks)
    with skip_blocks(model, double_idx=[0, n_double - 1], single_idx=[5, 6]):
        assert len(model.transformer_blocks) == n_double
        assert len(model.single_transformer_blocks) == n_single
        assert type(model.transformer_blocks[0]).__name__ == "_IdentityDoubleBlock"
        assert type(model.single_transformer_blocks[5]).__name__ == "_IdentitySingleBlock"
    assert list(model.transformer_blocks) == orig_d, "double blocks not restored"
    assert list(model.single_transformer_blocks) == orig_s, "single blocks not restored"

    # hook wiring registers one handle per block, on both lists
    rec = BlockActivationRecorder(model, text_seq_len=512)
    with rec:
        assert len(rec._handles) == n_double + n_single, "unexpected hook count"
    assert len(rec._handles) == 0, "hooks not removed on exit"

    print("[meta] OK: block counts, skip-swap restore, and hook wiring all consistent.")
    return 0


# ----------------------------------------------------------------------------------
# TODO(GPU): real scan passes. Kept import-clean so the module loads without a GPU.
# ----------------------------------------------------------------------------------
def _load_pipeline(args):
    import torch
    from diffusers import Flux2KleinPipeline

    dtype = getattr(torch, args.dtype)
    pipe = Flux2KleinPipeline.from_pretrained(args.model_path, torch_dtype=dtype)
    pipe = pipe.to(args.device)
    return pipe


def _read_prompts(args):
    if args.prompts and os.path.exists(args.prompts):
        with open(args.prompts) as f:
            prompts = [ln.strip() for ln in f if ln.strip()]
    else:
        prompts = ["A cat holding a sign that says hello world"]
    return prompts[: args.num_prompts]


def run_contribution(pipe, prompts, args):
    """TODO(GPU): skip each block, regenerate, measure latent-MSE delta vs full model."""
    import torch

    transformer = pipe.transformer
    n_double = len(transformer.transformer_blocks)
    n_single = len(transformer.single_transformer_blocks)

    def gen_latents(double_skip=None, single_skip=None):
        outs = []
        for i, prompt in enumerate(prompts):
            g = torch.Generator(device=args.device).manual_seed(args.seed + i)
            with skip_blocks(transformer, double_idx=double_skip, single_idx=single_skip):
                lat = pipe(
                    prompt=prompt, height=args.height, width=args.width,
                    guidance_scale=args.guidance_scale, num_inference_steps=args.num_inference_steps,
                    generator=g, output_type="latent",
                ).images
            outs.append(lat.float())
        return outs

    base = gen_latents()

    def delta_for(double_skip=None, single_skip=None):
        pert = gen_latents(double_skip=double_skip, single_skip=single_skip)
        return float(sum(((a - b) ** 2).mean() for a, b in zip(base, pert)) / len(base))

    contrib = {"double": [], "single": []}
    for i in range(n_double):
        contrib["double"].append({"index": i, "latent_mse_delta": delta_for(double_skip=[i])})
    for i in range(n_single):
        contrib["single"].append({"index": i, "latent_mse_delta": delta_for(single_skip=[i])})
    return contrib


def run_cka(pipe, prompts, args):
    """TODO(GPU): capture per-block in/out activations across the whole denoising
    trajectory (all steps + CFG passes) and return averaged CKA/first-order stats.

    One recorder spans every prompt/step/CFG-pass; it accumulates running means in
    the hooks, so there is no single-timestep bias and no large tensors are kept.
    """
    import torch

    transformer = pipe.transformer
    text_seq_len = getattr(args, "max_sequence_length", 512)

    with BlockActivationRecorder(transformer, text_seq_len=text_seq_len) as rec:
        for i, prompt in enumerate(prompts):
            g = torch.Generator(device=args.device).manual_seed(args.seed + i)
            pipe(
                prompt=prompt, height=args.height, width=args.width,
                guidance_scale=args.guidance_scale, num_inference_steps=args.num_inference_steps,
                generator=g, output_type="latent",
            )
        per_block = rec.per_block_stats()
        adjacent = rec.adjacent_cka()
    return per_block, adjacent


def main():
    args = parse_args()
    if args.dry_run_meta:
        return dry_run_meta(args)

    # ---- TODO(GPU): everything below requires the GPU box ----
    pipe = _load_pipeline(args)
    prompts = _read_prompts(args)

    contribution = run_contribution(pipe, prompts, args)
    per_block, adjacent = run_cka(pipe, prompts, args)

    report = {
        "model_path": args.model_path,
        "config": {"num_prompts": len(prompts), "seed": args.seed,
                   "guidance_scale": args.guidance_scale, "num_inference_steps": args.num_inference_steps},
        "contribution": contribution,
        "per_block_cka": per_block,
        "adjacent_cka": adjacent,
        "ranked_droppable": {
            "double": rank_droppable(per_block["double"]),
            "single": rank_droppable(per_block["single"]),
        },
        "redundant_intervals": {
            "double": find_redundant_intervals(
                per_block["double"], args.fo_threshold_double, args.min_interval_len, stream_len=len(contribution["double"])
            ),
            "single": find_redundant_intervals(
                per_block["single"], args.fo_threshold_single, args.min_interval_len, stream_len=len(contribution["single"])
            ),
        },
    }

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(report, f, indent=2)
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
