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
import torch
from PIL import Image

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


def _get_output_dir(args):
    """Get the base output directory from args.output path."""
    return os.path.dirname(args.output) or "output/block_scan"


def _save_intermediate(data, output_dir, filename, description=""):
    """Save intermediate results to the output directory."""
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, filename)
    if isinstance(data, dict):
        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)
    elif isinstance(data, torch.Tensor):
        torch.save(data, filepath)
    print(f"[SAVE] {description} -> {filepath}")


def _save_image_from_latent(latent, output_path, prompt_text=""):
    """Convert latent tensor to image and save as PNG."""
    # Latent is in format [1, C, H, W], needs to be converted to PIL Image
    # First convert from latent space to image space
    img = latent.squeeze(0).permute(1, 2, 0).cpu().float().numpy()
    
    # Normalize to [0, 1] range if needed
    img = (img - img.min()) / (img.max() - img.min() + 1e-8)
    img = (img * 255).clip(0, 255).astype("uint8")
    
    # Handle grayscale vs RGB
    if img.shape[-1] == 1:
        img = img[:, :, 0]
        pil_img = Image.fromarray(img, mode="L")
    else:
        pil_img = Image.fromarray(img[:, :, :3], mode="RGB")
    
    pil_img.save(output_path)
    if prompt_text:
        print(f"[SAVE] Image saved: {output_path}")
    return pil_img


def run_contribution(pipe, prompts, args, output_dir=None):
    """TODO(GPU): skip each block, regenerate, measure latent-MSE delta vs full model.
    
    Saves output images at each inference step to the output directory.
    """
    import torch

    transformer = pipe.transformer
    n_double = len(transformer.transformer_blocks)
    n_single = len(transformer.single_transformer_blocks)

    def gen_latents_and_save(double_skip=None, single_skip=None, save_images=False, image_dir=None):
        """Generate latents and optionally save images."""
        outs = []
        for i, prompt in enumerate(prompts):
            g = torch.Generator(device=args.device).manual_seed(args.seed + i)
            with skip_blocks(transformer, double_idx=double_skip, single_idx=single_skip):
                result = pipe(
                    prompt=prompt, height=args.height, width=args.width,
                    guidance_scale=args.guidance_scale, num_inference_steps=args.num_inference_steps,
                    generator=g, output_type="latent",
                )
                lat = result.images.float()
                outs.append(lat)
                
                # Save image if requested
                if save_images and image_dir:
                    _save_image_from_latent(
                        lat,
                        os.path.join(image_dir, f"prompt{i:03d}.png"),
                        prompt_text=prompt[:50]
                    )
        return outs

    # Generate base latents (full model, no skips) and save images
    print("\n[Contribution Pass] Generating base latents (full model)...")
    if output_dir:
        base_image_dir = os.path.join(output_dir, "images", "contribution", "base")
        os.makedirs(base_image_dir, exist_ok=True)
        print(f"[SAVE] Base images directory: {base_image_dir}")
    else:
        base_image_dir = None
    
    base = gen_latents_and_save(double_skip=None, single_skip=None, save_images=(output_dir is not None), image_dir=base_image_dir)
    
    # Save base latents as tensors too
    if output_dir:
        base_latent_dir = os.path.join(output_dir, "contribution", "base_latents")
        os.makedirs(base_latent_dir, exist_ok=True)
        for i, lat in enumerate(base):
            torch.save(lat.cpu(), os.path.join(base_latent_dir, f"prompt_{i}_base.pt"))
        print(f"[SAVE] Base latents saved to {base_latent_dir}")

    def delta_for(double_skip=None, single_skip=None):
        """Calculate MSE delta between base and perturbed latents."""
        pert = gen_latents_and_save(double_skip=double_skip, single_skip=single_skip)
        return float(sum(((a - b) ** 2).mean() for a, b in zip(base, pert)) / len(base))

    # Measure delta for each double block and save images
    print(f"\n[Contribution Pass] Scanning {n_double} double blocks...")
    contrib = {"double": [], "single": []}
    for i in range(n_double):
        if output_dir:
            double_image_dir = os.path.join(output_dir, "images", "contribution", f"double_block_{i}_skipped")
            os.makedirs(double_image_dir, exist_ok=True)
            print(f"  Double block {i}: scanning...", end=" ")
            delta = delta_for(double_skip=[i])
            # Save images for this skipped block
            gen_latents_and_save(double_skip=[i], save_images=True, image_dir=double_image_dir)
        else:
            delta = delta_for(double_skip=[i])
        contrib["double"].append({"index": i, "latent_mse_delta": delta})
        print(f"delta={delta:.6f}")
    
    # Save intermediate double block results
    if output_dir:
        _save_intermediate(
            {"double": contrib["double"]},
            os.path.join(output_dir, "contribution"),
            "double_blocks.json",
            "Double block contribution"
        )

    # Measure delta for each single block and save images
    print(f"\n[Contribution Pass] Scanning {n_single} single blocks...")
    for i in range(n_single):
        if output_dir:
            single_image_dir = os.path.join(output_dir, "images", "contribution", f"single_block_{i}_skipped")
            os.makedirs(single_image_dir, exist_ok=True)
            print(f"  Single block {i}: scanning...", end=" ")
            delta = delta_for(single_skip=[i])
            # Save images for this skipped block
            gen_latents_and_save(single_skip=[i], save_images=True, image_dir=single_image_dir)
        else:
            delta = delta_for(single_skip=[i])
        contrib["single"].append({"index": i, "latent_mse_delta": delta})
        print(f"delta={delta:.6f}")
    
    # Save intermediate single block results
    if output_dir:
        _save_intermediate(
            {"single": contrib["single"]},
            os.path.join(output_dir, "contribution"),
            "single_blocks.json",
            "Single block contribution"
        )
    
    # Save full contribution results
    if output_dir:
        _save_intermediate(
            contrib,
            os.path.join(output_dir, "contribution"),
            "full_contribution.json",
            "Full contribution analysis"
        )

    return contrib


def run_cka(pipe, prompts, args, output_dir=None):
    """TODO(GPU): capture per-block in/out activations across the whole denoising
    trajectory (all steps + CFG passes) and return averaged CKA/first-order stats.

    One recorder spans every prompt/step/CFG-pass; it accumulates running means in
    the hooks, so there is no single-timestep bias and no large tensors are kept.
    
    Saves output images at each inference step to the output directory.
    """
    import torch

    transformer = pipe.transformer
    text_seq_len = getattr(args, "max_sequence_length", 512)

    print("\n[CKA Pass] Capturing per-block activations...")
    
    # Setup image output directory for CKA pass
    cka_image_dir = None
    if output_dir:
        cka_image_dir = os.path.join(output_dir, "images", "cka")
        os.makedirs(cka_image_dir, exist_ok=True)
        print(f"[SAVE] CKA images directory: {cka_image_dir}")
    
    with BlockActivationRecorder(transformer, text_seq_len=text_seq_len) as rec:
        for i, prompt in enumerate(prompts):
            g = torch.Generator(device=args.device).manual_seed(args.seed + i)
            result = pipe(
                prompt=prompt, height=args.height, width=args.width,
                guidance_scale=args.guidance_scale, num_inference_steps=args.num_inference_steps,
                generator=g, output_type="latent",
            )
            
            # Save output image for this prompt
            if cka_image_dir:
                lat = result.images.float()
                _save_image_from_latent(
                    lat,
                    os.path.join(cka_image_dir, f"prompt{i:03d}_cka.png"),
                    prompt_text=prompt[:50]
                )
        
        per_block = rec.per_block_stats()
        adjacent = rec.adjacent_cka()
    
    # Save intermediate CKA results
    if output_dir:
        _save_intermediate(
            per_block,
            os.path.join(output_dir, "cka"),
            "per_block_cka.json",
            "Per-block CKA stats"
        )
        _save_intermediate(
            adjacent,
            os.path.join(output_dir, "cka"),
            "adjacent_cka.json",
            "Adjacent block CKA"
        )
    
    return per_block, adjacent


def main():
    args = parse_args()
    if args.dry_run_meta:
        return dry_run_meta(args)

    # ---- TODO(GPU): everything below requires the GPU box ----
    pipe = _load_pipeline(args)
    prompts = _read_prompts(args)
    
    # Get output directory for saving intermediate results
    output_dir = _get_output_dir(args)
    print(f"\n[Block Scan] Output directory: {output_dir}")

    contribution = run_contribution(pipe, prompts, args, output_dir=output_dir)
    per_block, adjacent = run_cka(pipe, prompts, args, output_dir=output_dir)

    # Compute final analysis
    print("\n[Analysis] Computing ranked droppable blocks and redundant intervals...")
    ranked_droppable_double = rank_droppable(per_block["double"])
    ranked_droppable_single = rank_droppable(per_block["single"])
    redundant_intervals_double = find_redundant_intervals(
        per_block["double"], args.fo_threshold_double, args.min_interval_len, stream_len=len(contribution["double"])
    )
    redundant_intervals_single = find_redundant_intervals(
        per_block["single"], args.fo_threshold_single, args.min_interval_len, stream_len=len(contribution["single"])
    )
    
    # Save final analysis results
    if output_dir:
        _save_intermediate(
            {"double": ranked_droppable_double, "single": ranked_droppable_single},
            os.path.join(output_dir, "analysis"),
            "ranked_droppable.json",
            "Ranked droppable blocks"
        )
        _save_intermediate(
            {"double": redundant_intervals_double, "single": redundant_intervals_single},
            os.path.join(output_dir, "analysis"),
            "redundant_intervals.json",
            "Redundant intervals"
        )

    report = {
        "model_path": args.model_path,
        "config": {"num_prompts": len(prompts), "seed": args.seed,
                   "guidance_scale": args.guidance_scale, "num_inference_steps": args.num_inference_steps},
        "contribution": contribution,
        "per_block_cka": per_block,
        "adjacent_cka": adjacent,
        "ranked_droppable": {
            "double": ranked_droppable_double,
            "single": ranked_droppable_single,
        },
        "redundant_intervals": {
            "double": redundant_intervals_double,
            "single": redundant_intervals_single,
        },
    }

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n[COMPLETE] wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
