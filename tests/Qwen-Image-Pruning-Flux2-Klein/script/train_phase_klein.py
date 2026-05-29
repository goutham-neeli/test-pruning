"""
PPCL depth-distillation training for FLUX.2-Klein-base-4B.

Replaces each pruned interval [start, end] of transformer blocks with a single
student block trained via non-sequential feature-alignment distillation.

Architecture assumptions (derived from config.json + pipeline code):
  - num_layers=5 double blocks, num_single_layers=20 single blocks
  - inner_dim=3072 (24 heads × 128 head_dim)
  - joint_attention_dim=7680 (Qwen3 hidden states at layers 9+18+27)
  - VAE: AutoencoderKLFlux2 with BN normalisation
  - guidance_embeds=False → guidance=None
  - Scheduler: FlowMatchEulerDiscreteScheduler (use_dynamic_shifting=True)

Example launch (8×H100, DeepSpeed ZeRO-1):
    accelerate launch --config_file accelerate_config.yaml \
        script/train_phase_klein.py \
        --teacher_path /home/gtm/2026/hf_hub_models/FLUX.2-klein-base-4B \
        --layer_indexs_double "[]" \
        --layer_indexs_single  "[[4,7],[10,13],[16,19]]" \
        --output_dir ./outputs/klein_depth \
        --max_train_steps 6000 \
        --batch_size 2 \
        --gradient_accumulation_steps 1 \
        --learning_rate 1e-4 \
        --use_8bit_adam \
        --webdataset_base_urls /data/shutterstock/*.tar \
        --resolution 1024

TODO(GPU): Run a ~50-step smoke test before launching the full 6k-step schedule
           to verify loss is finite and decreasing.
"""

import argparse
import copy
import json
import logging
import math
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

import accelerate
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed
from diffusers.optimization import get_scheduler
from diffusers.schedulers import FlowMatchEulerDiscreteScheduler
from diffusers.training_utils import compute_density_for_timestep_sampling
from tqdm.auto import tqdm
from transformers import Qwen2TokenizerFast, Qwen3ForCausalLM

import diffusers
import transformers

# ---- local imports ----
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC = os.path.join(_ROOT, "src")
_DIFFUSERS = os.path.join(_ROOT, "..", "..", "diffusers", "src")
for _p in [_ROOT, _SRC, _DIFFUSERS]:
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from diffusers.models import AutoencoderKLFlux2
from src.transformer_flux2klein_depth import Flux2KleinDepthDistillModel
from src.custom_dataset_flux2klein import DataModuleKlein

logger = get_logger(__name__)


# ------------------------------------------------------------------ #
# CLI                                                                  #
# ------------------------------------------------------------------ #

def parse_args():
    p = argparse.ArgumentParser()

    # Model paths
    p.add_argument("--teacher_path", required=True,
                   help="Path to full FLUX.2-Klein-base-4B model root")

    # Pruning intervals
    p.add_argument("--layer_indexs_double", type=str, default="[]",
                   help='JSON [start,end] intervals for double blocks, e.g. "[[1,2]]"')
    p.add_argument("--layer_indexs_single", type=str, default="[[4,7],[10,13],[16,19]]",
                   help='JSON [start,end] intervals for single blocks')

    # Text encoder layers used for prompt embedding (must match pipeline)
    p.add_argument("--text_encoder_out_layers", type=str, default="[9,18,27]",
                   help="Qwen3 hidden-state layer indices to stack for prompt embeds")

    # Training
    p.add_argument("--output_dir", type=str, default="outputs/klein_depth")
    p.add_argument("--logging_dir", type=str, default="logs")
    p.add_argument("--max_train_steps", type=int, default=6000)
    p.add_argument("--num_train_epochs", type=int, default=1000)
    p.add_argument("--gradient_accumulation_steps", type=int, default=1)
    # p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--checkpointing_steps", type=int, default=500)
    p.add_argument("--resume_from_checkpoint", type=str, default=None)
    p.add_argument("--seed", type=int, default=42)

    # Optimiser
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--lr_scheduler", type=str, default="constant_with_warmup")
    p.add_argument("--lr_warmup_steps", type=int, default=100)
    p.add_argument("--use_8bit_adam", action="store_true")
    p.add_argument("--adam_beta1", type=float, default=0.9)
    p.add_argument("--adam_beta2", type=float, default=0.999)
    p.add_argument("--adam_weight_decay", type=float, default=1e-2)
    p.add_argument("--adam_epsilon", type=float, default=1e-8)
    p.add_argument("--scale_lr", action="store_true")

    # Misc
    p.add_argument("--mixed_precision", type=str, default="bf16")
    p.add_argument("--report_to", type=str, default="none")
    p.add_argument("--weighting_scheme", type=str, default="logit_normal",
                   choices=["sigma_sqrt", "logit_normal", "mode", "cosmap"])

    # Data
    DataModuleKlein.add_data_specific_args(p)

    return p.parse_args()


# ------------------------------------------------------------------ #
# Sigma / timestep helpers                                             #
# ------------------------------------------------------------------ #

def get_sigmas(timesteps, scheduler, n_dim: int, device, dtype):
    sigmas = scheduler.sigmas.to(device=device, dtype=dtype)
    schedule_timesteps = scheduler.timesteps.to(device)
    step_indices = [(schedule_timesteps == t).nonzero().item() for t in timesteps.to(device)]
    sigma = sigmas[step_indices].flatten()
    while sigma.ndim < n_dim:
        sigma = sigma.unsqueeze(-1)
    return sigma


# ------------------------------------------------------------------ #
# Prompt embedding (matches Flux2KleinPipeline._get_qwen3_prompt_embeds)
# ------------------------------------------------------------------ #

@torch.no_grad()
def encode_prompt(
    text_encoder: Qwen3ForCausalLM,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    hidden_states_layers=(9, 18, 27),
    dtype=torch.bfloat16,
):
    """
    Returns prompt_embeds of shape (B, seq_len, 3*hidden_dim) = (B, 512, 7680).
    """
    out = text_encoder(
        input_ids=input_ids,
        attention_mask=attention_mask,
        output_hidden_states=True,
        use_cache=False,
    )
    stacked = torch.stack([out.hidden_states[k] for k in hidden_states_layers], dim=1)
    # stacked: (B, num_layers, seq_len, hidden_dim)
    B, L, S, D = stacked.shape
    prompt_embeds = stacked.permute(0, 2, 1, 3).reshape(B, S, L * D)
    return prompt_embeds.to(dtype=dtype)


# ------------------------------------------------------------------ #
# RoPE / latent ID helpers (match pipeline)                            #
# ------------------------------------------------------------------ #

def prepare_latent_ids(latents: torch.Tensor) -> torch.Tensor:
    """latents: (B, C, H, W) → ids: (B, H*W, 4)"""
    B, _, H, W = latents.shape
    t = torch.arange(1)
    h = torch.arange(H)
    w = torch.arange(W)
    l = torch.arange(1)
    ids = torch.cartesian_prod(t, h, w, l).unsqueeze(0).expand(B, -1, -1)
    return ids


def prepare_text_ids(prompt_embeds: torch.Tensor) -> torch.Tensor:
    """prompt_embeds: (B, L, D) → ids: (B, L, 4)"""
    B, L, _ = prompt_embeds.shape
    t = torch.arange(1)
    h = torch.arange(1)
    w = torch.arange(1)
    l = torch.arange(L)
    ids = torch.cartesian_prod(t, h, w, l).unsqueeze(0).expand(B, -1, -1)
    return ids


def pack_latents(latents: torch.Tensor) -> torch.Tensor:
    """(B, C, H, W) → (B, H*W, C)"""
    B, C, H, W = latents.shape
    return latents.reshape(B, C, H * W).permute(0, 2, 1)


# ------------------------------------------------------------------ #
# Model utility                                                        #
# ------------------------------------------------------------------ #

def unwrap(model, accelerator):
    from diffusers.utils.torch_utils import is_compiled_module
    m = accelerator.unwrap_model(model)
    return m._orig_mod if is_compiled_module(m) else m


# ------------------------------------------------------------------ #
# Main                                                                 #
# ------------------------------------------------------------------ #

def main():
    args = parse_args()
    layer_indexs_double = json.loads(args.layer_indexs_double)
    layer_indexs_single = json.loads(args.layer_indexs_single)
    text_encoder_out_layers = tuple(json.loads(args.text_encoder_out_layers))

    weight_dtype = torch.bfloat16

    logging_dir = Path(args.output_dir, args.logging_dir)
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=args.report_to,
        project_config=ProjectConfiguration(
            project_dir=args.output_dir, logging_dir=logging_dir
        ),
    )

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        level=logging.INFO,
    )
    if accelerator.is_local_main_process:
        transformers.logging.set_verbosity_warning()
        diffusers.logging.set_verbosity_info()
    else:
        transformers.logging.set_verbosity_error()
        diffusers.logging.set_verbosity_error()

    if args.seed is not None:
        set_seed(args.seed)

    if accelerator.is_main_process:
        os.makedirs(args.output_dir, exist_ok=True)

    teacher_path = args.teacher_path

    # ---------------------------------------------------------------- #
    # Load frozen components                                             #
    # ---------------------------------------------------------------- #
    noise_scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        teacher_path, subfolder="scheduler"
    )
    noise_scheduler_copy = copy.deepcopy(noise_scheduler)

    vae: AutoencoderKLFlux2 = AutoencoderKLFlux2.from_pretrained(
        teacher_path, subfolder="vae", torch_dtype=weight_dtype
    )

    text_encoder: Qwen3ForCausalLM = Qwen3ForCausalLM.from_pretrained(
        teacher_path, subfolder="text_encoder", torch_dtype=weight_dtype
    )
    tokenizer = Qwen2TokenizerFast.from_pretrained(
        teacher_path, subfolder="tokenizer"
    )

    # ---------------------------------------------------------------- #
    # Load transformer + init distillation                               #
    # ---------------------------------------------------------------- #
    transformer = Flux2KleinDepthDistillModel.from_pretrained(
        teacher_path, subfolder="transformer", torch_dtype=weight_dtype
    )
    transformer.init_distill(
        layer_indexs_double=layer_indexs_double,
        layer_indexs_single=layer_indexs_single,
    )

    # Freeze VAE and text encoder
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)

    vae.to(accelerator.device, dtype=weight_dtype)
    text_encoder.to(accelerator.device, dtype=weight_dtype)
    transformer.to(accelerator.device, dtype=weight_dtype)

    # VAE BN stats (used for normalising latents, same as pipeline)
    vae_bn_mean = vae.bn.running_mean.view(1, -1, 1, 1).to(accelerator.device, weight_dtype)
    vae_bn_std = torch.sqrt(
        vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps
    ).to(accelerator.device, weight_dtype)

    # ---------------------------------------------------------------- #
    # Optimiser                                                          #
    # ---------------------------------------------------------------- #
    if args.scale_lr:
        args.learning_rate *= args.gradient_accumulation_steps * args.batch_size * accelerator.num_processes

    if args.use_8bit_adam:
        try:
            import bitsandbytes as bnb
            optimizer_cls = bnb.optim.AdamW8bit
        except ImportError:
            raise ImportError("Install bitsandbytes for --use_8bit_adam")
    else:
        optimizer_cls = torch.optim.AdamW

    trainable_params = (
        list(transformer.double_distill_blocks.parameters())
        + list(transformer.single_distill_blocks.parameters())
    )
    optimizer = optimizer_cls(
        trainable_params,
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=args.adam_weight_decay,
        eps=args.adam_epsilon,
    )

    # ---------------------------------------------------------------- #
    # Data                                                               #
    # ---------------------------------------------------------------- #
    datamodule = DataModuleKlein(args, tokenizer=tokenizer)
    train_dataloader = datamodule._train_dataloader()

    # ---------------------------------------------------------------- #
    # LR scheduler                                                       #
    # ---------------------------------------------------------------- #
    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps * args.gradient_accumulation_steps,
        num_training_steps=args.max_train_steps * args.gradient_accumulation_steps,
    )

    # ---------------------------------------------------------------- #
    # Accelerate prepare                                                 #
    # ---------------------------------------------------------------- #
    transformer, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        transformer, optimizer, train_dataloader, lr_scheduler
    )

    # ---------------------------------------------------------------- #
    # Training loop                                                      #
    # ---------------------------------------------------------------- #
    logger.info("***** PPCL depth distillation — FLUX.2-Klein *****")
    logger.info(f"  double intervals : {layer_indexs_double}")
    logger.info(f"  single intervals : {layer_indexs_single}")
    logger.info(f"  max_train_steps  : {args.max_train_steps}")
    logger.info(f"  batch_size/device: {args.batch_size}")

    global_step = 0
    initial_global_step = 0
    first_epoch = 0

    if args.resume_from_checkpoint is not None:
        resume_path = args.resume_from_checkpoint
        if resume_path == "latest":
            ckpts = sorted(
                [d for d in os.listdir(args.output_dir) if d.isdigit()],
                key=int
            )
            resume_path = os.path.join(args.output_dir, ckpts[-1]) if ckpts else None

        if resume_path and os.path.isdir(resume_path):
            accelerator.print(f"Resuming from {resume_path}")
            ckpt = torch.load(
                os.path.join(resume_path, "distill_blocks.pt"),
                map_location="cpu",
            )
            m = unwrap(transformer, accelerator)
            m.double_distill_blocks.load_state_dict(ckpt["double_distill_blocks"])
            m.single_distill_blocks.load_state_dict(ckpt["single_distill_blocks"])
            global_step = ckpt.get("global_step", 0)
            initial_global_step = global_step

    progress_bar = tqdm(
        range(0, args.max_train_steps),
        initial=initial_global_step,
        desc="Steps",
        disable=not accelerator.is_local_main_process,
    )

    transformer.enable_gradient_checkpointing()

    for epoch in range(first_epoch, args.num_train_epochs):
        train_loss = 0.0
        for step, batch in enumerate(train_dataloader):
            with accelerator.accumulate(transformer):

                # ---- Encode image → latent ----
                with torch.no_grad():
                    pixel_values = batch["pixel_values"].to(
                        device=accelerator.device, dtype=vae.dtype
                    )
                    # VAE expects (B, C, H, W) — the pipeline patchifies after encoding
                    latents = vae.encode(pixel_values).latent_dist.sample()
                    # Patchify: (B, C, H, W) → (B, C*4, H//2, W//2) for BN lookup
                    B, C, H, W = latents.shape
                    latents_p = latents.view(B, C, H // 2, 2, W // 2, 2)
                    latents_p = latents_p.permute(0, 1, 3, 5, 2, 4)
                    latents_p = latents_p.reshape(B, C * 4, H // 2, W // 2)
                    # BN normalisation (same as pipeline _encode_vae_image)
                    latents_p = (latents_p - vae_bn_mean) / vae_bn_std
                    model_input = latents_p.to(dtype=weight_dtype)
                    # img_ids for RoPE
                    img_ids = prepare_latent_ids(model_input).to(accelerator.device)

                    # ---- Add flow-matching noise ----
                    noise = torch.randn_like(model_input)
                    bsz = model_input.shape[0]
                    u = compute_density_for_timestep_sampling(
                        weighting_scheme=args.weighting_scheme,
                        batch_size=bsz,
                        logit_mean=0,
                        logit_std=1,
                        mode_scale=1.29,
                    )
                    indices = (u * noise_scheduler_copy.config.num_train_timesteps).long()
                    timesteps = noise_scheduler_copy.timesteps[indices].to(
                        device=accelerator.device
                    )
                    sigmas = get_sigmas(
                        timesteps, noise_scheduler_copy,
                        n_dim=model_input.ndim,
                        device=accelerator.device,
                        dtype=model_input.dtype,
                    )
                    noisy_input = (1.0 - sigmas) * model_input + sigmas * noise

                    # Pack latents: (B, C, H, W) → (B, H*W, C)
                    packed = pack_latents(noisy_input)

                    # ---- Encode text ----
                    prompt_embeds = encode_prompt(
                        text_encoder=text_encoder,
                        input_ids=batch["input_ids"].to(accelerator.device),
                        attention_mask=batch["attention_mask"].to(accelerator.device),
                        hidden_states_layers=text_encoder_out_layers,
                        dtype=weight_dtype,
                    )
                    txt_ids = prepare_text_ids(prompt_embeds).to(accelerator.device)

                # ---- Distillation forward ----
                _, loss, loss_list = transformer.distill_forward(
                    hidden_states=packed,
                    encoder_hidden_states=prompt_embeds,
                    timestep=timesteps / 1000,
                    img_ids=img_ids,
                    txt_ids=txt_ids,
                    guidance=None,
                )

                avg_loss = accelerator.gather(
                    loss.repeat(args.batch_size)
                ).mean()
                train_loss += avg_loss.item() / args.gradient_accumulation_steps

                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    all_params = (
                        list(unwrap(transformer, accelerator).double_distill_blocks.parameters())
                        + list(unwrap(transformer, accelerator).single_distill_blocks.parameters())
                    )
                    accelerator.clip_grad_norm_(all_params, args.max_grad_norm)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            if accelerator.sync_gradients:
                progress_bar.update(1)
                global_step += 1
                accelerator.log({"train_loss": train_loss}, step=global_step)
                train_loss = 0.0

                if accelerator.is_main_process and global_step % args.checkpointing_steps == 0:
                    save_path = os.path.join(args.output_dir, str(global_step))
                    os.makedirs(save_path, exist_ok=True)
                    m = unwrap(transformer, accelerator)
                    m.save_distill_blocks(os.path.join(save_path, "distill_blocks.pt"))
                    print(f"Checkpoint saved → {save_path}")

            progress_bar.set_postfix(
                loss=f"{loss.detach().item():.5f}",
                lr=lr_scheduler.get_last_lr()[0],
            )

            if accelerator.is_main_process and step % 100 == 0 and loss_list:
                print(
                    "\nloss_list:\n  "
                    + "\n  ".join(
                        f"interval {i}: " + ", ".join(f"{v:.5f}" for v in vt)
                        for i, vt in enumerate(loss_list)
                    )
                )

            if global_step >= args.max_train_steps:
                break

    accelerator.wait_for_everyone()

    # Final save
    if accelerator.is_main_process:
        final_path = os.path.join(args.output_dir, "final")
        os.makedirs(final_path, exist_ok=True)
        m = unwrap(transformer, accelerator)
        m.save_distill_blocks(os.path.join(final_path, "distill_blocks.pt"))
        print(f"Final checkpoint saved → {final_path}")

    accelerator.end_training()


if __name__ == "__main__":
    main()
