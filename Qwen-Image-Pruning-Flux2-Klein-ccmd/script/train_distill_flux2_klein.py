"""
PPCL recovery distillation for FLUX.2-Klein-base-4B (brief Phase 3, step 3).

Teacher = unpruned base Klein transformer (frozen). Student = the per-interval
distill blocks created by Flux2KleinPruningTransformer.init_distill. Each training
step: encode a real image to latents, add flow-matching noise at ONE sampled
timestep, and run `distill_forward`, which feature-matches every student block to
its teacher interval's output. Backprop touches ONLY the distill blocks -- there is
NO backprop through the 50-step denoising chain (brief 2b).

Data prep reuses the real pipeline's own methods (encode_prompt / _encode_vae_image
/ _pack_latents / _prepare_latent_ids), so the student sees exactly the inputs the
unchanged pipeline would produce.

Modes
-----
--dry-run-meta   GPU-FREE: build the pruning transformer on `meta`, init_distill,
                 create the optimizer, and assert it optimises ONLY distill params.
                 No data, no forward.

(default)        TODO(GPU): the real training loop on the GPU box.

Exact GPU command
-----------------
  python script/train_distill_flux2_klein.py \
      --model_path /home/gtm/2026/hf_hub_models/FLUX.2-klein-base-4B \
      --manifest /path/to/shutterstock/metadata.jsonl \
      --double_intervals "[]" --single_intervals "[[3,5],[9,11],[14,16]]" \
      --resolution 1024 --batch_size 1 --learning_rate 1e-5 \
      --max_train_steps 20000 --gradient_checkpointing \
      --output_dir output/distill_flux2_klein
"""

import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=str, default="/home/gtm/2026/hf_hub_models/FLUX.2-klein-base-4B")
    p.add_argument("--manifest", type=str, default=None, help="image+caption .jsonl or imagefolder dir")
    p.add_argument("--data_root", type=str, default="")
    # merge intervals chosen from the block scan (JSON list of [start,end], inclusive)
    p.add_argument("--double_intervals", type=str, default="[]")
    p.add_argument("--single_intervals", type=str, default="[[3,5],[9,11],[14,16]]")
    p.add_argument("--resolution", type=int, default=1024)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--learning_rate", type=float, default=1e-5)
    p.add_argument("--max_train_steps", type=int, default=20000)
    p.add_argument("--gradient_accumulation_steps", type=int, default=1)
    p.add_argument("--gradient_checkpointing", action="store_true")
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--num_train_timesteps", type=int, default=1000)
    p.add_argument("--weighting_scheme", type=str, default="none",
                   choices=["sigma_sqrt", "logit_normal", "mode", "cosmap", "none"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--checkpointing_steps", type=int, default=1000)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--output_dir", type=str, default="output/distill_flux2_klein")
    p.add_argument("--dry_run_meta", "--dry-run-meta", dest="dry_run_meta", action="store_true")
    return p.parse_args()


def build_pruning_transformer(args, device=None, dtype=None):
    """Construct the pruning transformer and create student blocks. Shared by the
    dry-run (meta) path and the real training path."""
    import torch
    from src.transformer_flux2_pruning import Flux2KleinPruningTransformer

    double_intervals = json.loads(args.double_intervals)
    single_intervals = json.loads(args.single_intervals)

    if device == "meta":
        with open(os.path.join(args.model_path, "transformer", "config.json")) as f:
            cfg = json.load(f)
        with torch.device("meta"):
            transformer = Flux2KleinPruningTransformer.from_config(cfg)
    else:
        transformer = Flux2KleinPruningTransformer.from_pretrained(
            args.model_path, subfolder="transformer", torch_dtype=dtype
        )
    transformer.init_distill(double_intervals, single_intervals)
    return transformer


def dry_run_meta(args) -> int:
    import torch

    transformer = build_pruning_transformer(args, device="meta")
    params = transformer.distill_parameters()
    assert len(params) > 0, "no distill parameters -- check intervals"

    trainable = {n for n, p in transformer.named_parameters() if p.requires_grad}
    assert trainable and all(
        n.startswith(("double_distill_blocks.", "single_distill_blocks.")) for n in trainable
    ), "optimizer would touch non-distill params"

    opt = torch.optim.AdamW(params, lr=args.learning_rate)
    opt_count = sum(p.numel() for g in opt.param_groups for p in g["params"])
    distill_count = sum(p.numel() for p in params)
    assert opt_count == distill_count
    print(f"[meta] distill blocks: {len(transformer.double_distill_blocks)} double + "
          f"{len(transformer.single_distill_blocks)} single | "
          f"optimizer params: {opt_count:,} (== distill params)")
    print("[meta] OK: trainer optimises ONLY the distill blocks; teacher frozen.")
    return 0


# ---------------------------------------------------------------------------------
# TODO(GPU): real training. Sampling mirrors PPCL train_phase (flow-matching).
# ---------------------------------------------------------------------------------
def get_sigmas(scheduler, timesteps, n_dim, device, dtype):
    import torch

    sigmas = scheduler.sigmas.to(device=device, dtype=dtype)
    schedule_timesteps = scheduler.timesteps.to(device)
    timesteps = timesteps.to(device)
    step_indices = [(schedule_timesteps == t).nonzero().item() for t in timesteps]
    sigma = sigmas[step_indices].flatten()
    while len(sigma.shape) < n_dim:
        sigma = sigma.unsqueeze(-1)
    return sigma


def main():
    args = parse_args()
    if args.dry_run_meta:
        return dry_run_meta(args)

    # ---- TODO(GPU): everything below requires the GPU box ----
    import copy

    import torch
    from torch.utils.data import DataLoader
    from diffusers import Flux2KleinPipeline
    from diffusers.training_utils import compute_density_for_timestep_sampling

    from src.dataset_flux2_klein import ImageCaptionDataset, collate

    if args.manifest is None:
        raise ValueError("--manifest is required for training (image+caption pairs).")

    dtype = getattr(torch, args.dtype)
    device = args.device
    os.makedirs(args.output_dir, exist_ok=True)
    torch.manual_seed(args.seed)

    # Pipeline gives us the exact data-prep + a frozen teacher VAE / Qwen3 encoder.
    pipe = Flux2KleinPipeline.from_pretrained(args.model_path, torch_dtype=dtype)
    transformer = build_pruning_transformer(args, device=device, dtype=dtype)
    pipe.transformer = transformer
    pipe.to(device)

    pipe.vae.requires_grad_(False)
    pipe.text_encoder.requires_grad_(False)
    if args.gradient_checkpointing:
        transformer.gradient_checkpointing = True

    scheduler = copy.deepcopy(pipe.scheduler)
    scheduler.set_timesteps(args.num_train_timesteps, device=device)

    optimizer = torch.optim.AdamW(transformer.distill_parameters(), lr=args.learning_rate)

    dataset = ImageCaptionDataset(args.manifest, data_root=args.data_root)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.num_workers, collate_fn=collate, drop_last=True)

    global_step = 0
    transformer.train()
    while global_step < args.max_train_steps:
        for batch in loader:
            with torch.no_grad():
                # text -> Qwen3 prompt embeds + ids (pipeline does this exactly)
                prompt_embeds, text_ids = pipe.encode_prompt(prompt=batch["caption"], device=device)

                # image -> VAE latents (patchified + BN-normalised), packed, + ids
                images = [pipe.image_processor.preprocess(im, height=args.resolution, width=args.resolution).to(device, dtype)
                          for im in batch["image"]]
                images = torch.cat(images, dim=0)
                x0 = pipe._encode_vae_image(images, generator=torch.Generator(device=device).manual_seed(args.seed))
                latent_ids = pipe._prepare_latent_ids(x0).to(device)
                x0 = pipe._pack_latents(x0)  # (B, image_seq_len, 128)

                bsz = x0.shape[0]
                noise = torch.randn_like(x0)
                u = compute_density_for_timestep_sampling(
                    weighting_scheme=args.weighting_scheme, batch_size=bsz,
                    logit_mean=0.0, logit_std=1.0, mode_scale=1.29,
                )
                indices = (u * scheduler.config.num_train_timesteps).long()
                timesteps = scheduler.timesteps[indices].to(device)
                sigmas = get_sigmas(scheduler, timesteps, x0.ndim, device, x0.dtype)
                noisy = (1.0 - sigmas) * x0 + sigmas * noise

            loss, loss_list = transformer.distill_forward(
                hidden_states=noisy,
                encoder_hidden_states=prompt_embeds,
                timestep=timesteps / 1000,
                img_ids=latent_ids,
                txt_ids=text_ids,
                guidance=None,
            )
            loss = loss / args.gradient_accumulation_steps
            loss.backward()

            if (global_step + 1) % args.gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(transformer.distill_parameters(), args.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad()

            if global_step % 50 == 0:
                print(f"step {global_step} loss {loss.item():.5f}  " + str(loss_list))

            if global_step > 0 and global_step % args.checkpointing_steps == 0:
                _save_distill(transformer, args.output_dir, global_step)

            global_step += 1
            if global_step >= args.max_train_steps:
                break

    _save_distill(transformer, args.output_dir, global_step)
    print("done.")
    return 0


def _save_distill(transformer, output_dir, step):
    import torch

    save_dir = os.path.join(output_dir, str(step))
    os.makedirs(save_dir, exist_ok=True)
    torch.save(
        {
            "double_distill_blocks": transformer.double_distill_blocks.state_dict(),
            "single_distill_blocks": transformer.single_distill_blocks.state_dict(),
            "double_intervals": transformer.double_intervals,
            "single_intervals": transformer.single_intervals,
        },
        os.path.join(save_dir, "distill_blocks.pt"),
    )
    print(f"saved distill blocks -> {save_dir}/distill_blocks.pt")


if __name__ == "__main__":
    raise SystemExit(main())
