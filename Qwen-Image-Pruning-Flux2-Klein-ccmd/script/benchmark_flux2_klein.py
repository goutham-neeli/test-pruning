"""
Benchmark base vs pruned FLUX.2-Klein (brief Phase 3, step 4).

Same prompts / seeds / gs / steps for both models, so differences isolate the
pruning. Reports per-step latency and base-vs-pruned image agreement (PSNR + MSE,
plus LPIPS if the `lpips` package is available). Benchmark prompts MUST be held out
of distillation training -- use script/benchmark_prompts.txt and do not include it
in the training manifest.

One pipeline is loaded; the base transformer is swapped for the pruned one between
the two passes to keep memory bounded.

  python script/benchmark_flux2_klein.py \
      --model_path /home/gtm/2026/hf_hub_models/FLUX.2-klein-base-4B \
      --pruned_transformer output/pruned_transformer \
      --prompts script/benchmark_prompts.txt --device cuda \
      --guidance_scale 4 --num_inference_steps 50 \
      --output output/benchmark/flux2_klein_bench.json --save_images

--dry-run-meta just confirms the pruned transformer dir loads through the base
class on `meta` and reports its (reduced) block counts.
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=str, default="/home/gtm/2026/hf_hub_models/FLUX.2-klein-base-4B")
    p.add_argument("--pruned_transformer", type=str, default="output/pruned_transformer")
    p.add_argument("--prompts", type=str, default="script/benchmark_prompts.txt")
    p.add_argument("--num_prompts", type=int, default=32)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--height", type=int, default=1024)
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--guidance_scale", type=float, default=4.0)
    p.add_argument("--num_inference_steps", type=int, default=50)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--warmup", type=int, default=1, help="warmup generations excluded from timing")
    p.add_argument("--save_images", action="store_true")
    p.add_argument("--output", type=str, default="output/benchmark/flux2_klein_bench.json")
    p.add_argument("--dry_run_meta", "--dry-run-meta", dest="dry_run_meta", action="store_true")
    return p.parse_args()


def dry_run_meta(args) -> int:
    import torch
    from diffusers import Flux2Transformer2DModel

    with torch.device("meta"):
        t = Flux2Transformer2DModel.from_pretrained(args.pruned_transformer, low_cpu_mem_usage=False) \
            if os.path.exists(os.path.join(args.pruned_transformer, "config.json")) else None
    if t is None:
        print(f"[meta] no pruned transformer at {args.pruned_transformer} yet "
              "(export one first); benchmark wiring is otherwise import-clean.")
        return 0
    print(f"[meta] pruned transformer loads: {len(t.transformer_blocks)} double / "
          f"{len(t.single_transformer_blocks)} single.")
    return 0


def _read_prompts(args):
    with open(args.prompts) as f:
        prompts = [ln.strip() for ln in f if ln.strip()]
    return prompts[: args.num_prompts]


def _generate(pipe, prompts, args, tag):
    import torch

    images, per_call_latency = [], []
    for i, prompt in enumerate(prompts):
        g = torch.Generator(device=args.device).manual_seed(args.seed + i)
        if args.device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        img = pipe(
            prompt=prompt, height=args.height, width=args.width,
            guidance_scale=args.guidance_scale, num_inference_steps=args.num_inference_steps,
            generator=g,
        ).images[0]
        if args.device == "cuda":
            torch.cuda.synchronize()
        per_call_latency.append(time.perf_counter() - t0)
        images.append(img)
    # drop warmup calls from the timing summary
    timed = per_call_latency[args.warmup:] or per_call_latency
    return images, timed


def _image_metrics(base_imgs, pruned_imgs):
    import numpy as np

    psnrs, mses = [], []
    for a, b in zip(base_imgs, pruned_imgs):
        x = np.asarray(a, dtype=np.float32) / 255.0
        y = np.asarray(b, dtype=np.float32) / 255.0
        mse = float(((x - y) ** 2).mean())
        mses.append(mse)
        psnrs.append(float("inf") if mse == 0 else 10.0 * np.log10(1.0 / mse))
    out = {"psnr_mean": float(np.mean([p for p in psnrs if p != float("inf")] or [0.0])),
           "mse_mean": float(np.mean(mses))}
    try:
        import lpips
        import torch

        loss_fn = lpips.LPIPS(net="alex")
        vals = []
        for a, b in zip(base_imgs, pruned_imgs):
            ta = torch.from_numpy(np.asarray(a, np.float32) / 127.5 - 1).permute(2, 0, 1)[None]
            tb = torch.from_numpy(np.asarray(b, np.float32) / 127.5 - 1).permute(2, 0, 1)[None]
            vals.append(float(loss_fn(ta, tb)))
        out["lpips_mean"] = float(sum(vals) / len(vals))
    except Exception as e:  # lpips optional
        out["lpips_mean"] = None
        out["lpips_note"] = f"lpips unavailable: {type(e).__name__}"
    return out


def main():
    args = parse_args()
    if args.dry_run_meta:
        return dry_run_meta(args)

    # ---- TODO(GPU) ----
    import torch
    from diffusers import Flux2KleinPipeline, Flux2Transformer2DModel

    dtype = getattr(torch, args.dtype)
    prompts = _read_prompts(args)

    pipe = Flux2KleinPipeline.from_pretrained(args.model_path, torch_dtype=dtype).to(args.device)
    base_transformer = pipe.transformer
    n_base = len(base_transformer.transformer_blocks) + len(base_transformer.single_transformer_blocks)

    base_imgs, base_lat = _generate(pipe, prompts, args, "base")

    pruned_transformer = Flux2Transformer2DModel.from_pretrained(args.pruned_transformer, torch_dtype=dtype).to(args.device)
    n_pruned = len(pruned_transformer.transformer_blocks) + len(pruned_transformer.single_transformer_blocks)
    del base_transformer
    if args.device == "cuda":
        torch.cuda.empty_cache()
    pipe.transformer = pruned_transformer
    pruned_imgs, pruned_lat = _generate(pipe, prompts, args, "pruned")

    def lat_stats(lat):
        return {"per_image_s_mean": sum(lat) / len(lat),
                "per_step_s_mean": (sum(lat) / len(lat)) / args.num_inference_steps}

    report = {
        "model_path": args.model_path,
        "pruned_transformer": args.pruned_transformer,
        "blocks": {"base_total": n_base, "pruned_total": n_pruned},
        "settings": {"prompts": len(prompts), "seed": args.seed, "gs": args.guidance_scale,
                     "steps": args.num_inference_steps, "h": args.height, "w": args.width},
        "latency": {"base": lat_stats(base_lat), "pruned": lat_stats(pruned_lat),
                    "speedup_per_step": (sum(base_lat) / len(base_lat)) / (sum(pruned_lat) / len(pruned_lat))},
        "agreement_base_vs_pruned": _image_metrics(base_imgs, pruned_imgs),
    }

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))

    if args.save_images:
        img_dir = os.path.join(os.path.dirname(args.output), "images")
        os.makedirs(img_dir, exist_ok=True)
        for i, (a, b) in enumerate(zip(base_imgs, pruned_imgs)):
            a.save(os.path.join(img_dir, f"{i:03d}_base.png"))
            b.save(os.path.join(img_dir, f"{i:03d}_pruned.png"))
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
