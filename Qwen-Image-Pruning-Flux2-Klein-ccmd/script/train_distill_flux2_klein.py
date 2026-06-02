"""
PPCL recovery distillation for FLUX.2-Klein-base-4B with multi-GPU support.

Teacher = unpruned base Klein transformer (frozen). Student = the per-interval
distill blocks created by Flux2KleinPruningTransformer.init_distill. Each training
step: encode a real image to latents, add flow-matching noise at ONE sampled
timestep, and run `distill_forward`, which feature-matches every student block to
its teacher interval's output. Backprop touches ONLY the distill blocks.

Features (ported from Qwen-Image-Pruning):
- Multi-GPU distributed training with Accelerate (4x H100 support)
- LR Scheduler with warmup (cosine, linear, constant_with_warmup)
- Checkpoint resume from latest or specific checkpoint
- EMA support for better generalization
- Gradient checkpointing (memory efficient)
- Progress bar with logging
- Validation loop for quality monitoring
- Batched data loading

Usage (single GPU):
  python script/train_distill_flux2_klein.py \
      --model_path /home/sr5/n.goutham/hf_hub_models/FLUX.2-klein-base-4B \
      --data_dir /home/sr5/n.goutham/datasets/home/gtm/gs27/shutterstock_subset/100/SSTK_000000 \
      --double_intervals "[]" --single_intervals "[[6,9]]" \
      --resolution 1024 --batch_size 4 --learning_rate 1e-5 \
      --max_train_steps 20000 --gradient_checkpointing \
      --output_dir output/distill_flux2_klein

Usage (multi-GPU with accelerate):
  accelerate launch --num_processes=4 --mixed_precision=bf16 \
      script/train_distill_flux2_klein.py \
      --model_path /home/sr5/n.goutham/hf_hub_models/FLUX.2-klein-base-4B \
      --data_dir /home/sr5/n.goutham/datasets/home/gtm/gs27/shutterstock_subset/100/SSTK_000000 \
      --double_intervals "[]" --single_intervals "[[6,9]]" \
      --resolution 1024 --batch_size 4 --learning_rate 1e-5 \
      --max_train_steps 20000 --gradient_checkpointing \
      --output_dir output/distill_flux2_klein
"""

import argparse
import copy
import json
import logging
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.checkpoint import checkpoint
from tqdm.auto import tqdm

from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed
from diffusers import Flux2KleinPipeline
from diffusers.training_utils import compute_density_for_timestep_sampling, EMAModel
from diffusers.optimization import get_scheduler

from src.dataset_flux2_klein import ImageCaptionDataset, ShutterstockDataset, collate, create_dataloader
from src.transformer_flux2_pruning import Flux2KleinPruningTransformer

logger = get_logger(__name__)


def parse_args():
    """Parse command line arguments."""
    p = argparse.ArgumentParser(description="PPCL recovery distillation for FLUX.2-Klein")
    
    # Model paths
    p.add_argument(
        "--model_path",
        type=str,
        default="/home/sr5/n.goutham/hf_hub_models/FLUX.2-klein-base-4B",
        help="Path to the base FLUX.2-Klein model",
    )
    p.add_argument(
        "--data_dir",
        type=str,
        default=None,
        help="Path to Shutterstock subset directory or manifest file",
    )
    p.add_argument(
        "--data_root",
        type=str,
        default="",
        help="Root directory for relative data paths",
    )
    
    # Pruning intervals
    p.add_argument(
        "--double_intervals",
        type=str,
        default="[]",
        help="JSON list of [start, end] intervals for double blocks",
    )
    p.add_argument(
        "--single_intervals",
        type=str,
        default="[[6,9]]",
        help="JSON list of [start, end] intervals for single blocks",
    )
    
    # Data settings
    p.add_argument(
        "--resolution",
        type=int,
        default=1024,
        help="Resolution for input images",
    )
    p.add_argument(
        "--center_crop",
        action="store_true",
        help="Whether to center crop images",
    )
    p.add_argument(
        "--random_flip",
        action="store_true",
        default=True,
        help="Whether to apply random horizontal flip",
    )
    
    # Training settings
    p.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Batch size per GPU",
    )
    p.add_argument(
        "--learning_rate",
        type=float,
        default=1e-4,
        help="Initial learning rate (PPCL recovery distillation; original Qwen run used 1e-4)",
    )
    p.add_argument(
        "--max_train_steps",
        type=int,
        default=20000,
        help="Total number of training steps",
    )
    p.add_argument(
        "--num_train_epochs",
        type=int,
        default=100,
        help="Number of training epochs (overridden by max_train_steps)",
    )
    p.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="Number of gradient accumulation steps",
    )
    p.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help="Whether to use gradient checkpointing",
    )
    p.add_argument(
        "--max_grad_norm",
        type=float,
        default=1.0,
        help="Maximum gradient norm for clipping",
    )
    
    # LR scheduler
    p.add_argument(
        "--lr_scheduler",
        type=str,
        default="cosine",
        choices=["linear", "cosine", "cosine_with_restarts", "polynomial", "constant", "constant_with_warmup"],
        help="Learning rate scheduler type",
    )
    p.add_argument(
        "--lr_warmup_steps",
        type=int,
        default=500,
        help="Number of warmup steps for LR scheduler",
    )
    p.add_argument(
        "--lr_num_cycles",
        type=int,
        default=1,
        help="Number of cycles for cosine_with_restarts scheduler",
    )
    
    # EMA
    p.add_argument(
        "--use_ema",
        action="store_true",
        default=True,
        help="Whether to use EMA model",
    )
    p.add_argument(
        "--ema_decay",
        type=float,
        default=0.999,
        help="EMA decay rate. 0.999 ~= 1k-step window (progress visible in validation soon "
             "after it appears); 0.9999 ~= 10k-step window lags far behind and makes early "
             "validation look frozen even when the student is training.",
    )
    p.add_argument(
        "--ema_update_after_step",
        type=int,
        default=0,
        help="Start EMA updates after this step",
    )
    
    # Checkpointing
    p.add_argument(
        "--checkpointing_steps",
        type=int,
        default=1000,
        help="Save checkpoint every X steps",
    )
    p.add_argument(
        "--checkpoints_total_limit",
        type=int,
        default=3,
        help="Maximum number of checkpoints to keep",
    )
    p.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help="Resume from checkpoint (path or 'latest')",
    )
    
    # Validation
    p.add_argument(
        "--validation_steps",
        type=int,
        default=1000,
        help="Run validation every X steps",
    )
    p.add_argument(
        "--validation_prompts",
        type=str,
        nargs="+",
        default=[
            "A cat sitting on a windowsill",
            "Professional studio product photography",
            "Mountain landscape at sunset",
        ],
        help="Prompts for validation image generation",
    )
    p.add_argument(
        "--validation_resolution",
        type=int,
        default=512,
        help="Resolution for validation images",
    )
    p.add_argument(
        "--num_validation_images",
        type=int,
        default=1,
        help="Number of validation images per prompt",
    )
    
    # Mixed precision
    p.add_argument(
        "--mixed_precision",
        type=str,
        default="bf16",
        choices=["no", "fp16", "bf16"],
        help="Mixed precision mode",
    )
    
    # Logging
    p.add_argument(
        "--logging_dir",
        type=str,
        default="logs",
        help="TensorBoard logging directory",
    )
    p.add_argument(
        "--report_to",
        type=str,
        default="tensorboard",
        choices=["tensorboard", "wandb", "all", "none"],
        help="Reporting backend",
    )
    
    # Other
    p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    p.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=["float32", "float16", "bfloat16"],
        help="Data type for training",
    )
    p.add_argument(
        "--num_train_timesteps",
        type=int,
        default=1000,
        help="Number of training timesteps",
    )
    p.add_argument(
        "--weighting_scheme",
        type=str,
        default="none",
        choices=["sigma_sqrt", "logit_normal", "mode", "cosmap", "none"],
        help="Loss weighting scheme",
    )
    p.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Number of dataloader workers",
    )
    p.add_argument(
        "--output_dir",
        type=str,
        default="output/distill_flux2_klein",
        help="Output directory",
    )
    p.add_argument(
        "--dry_run_meta",
        "--dry-run-meta",
        dest="dry_run_meta",
        action="store_true",
        help="Dry run on meta device (no GPU)",
    )
    
    return p.parse_args()


def compute_empirical_mu(image_seq_len: int, num_steps: int = 50) -> float:
    """Flow-matching time-shift `mu` for FLUX.2-Klein.

    Copied verbatim from diffusers' ``pipeline_flux2_klein.compute_empirical_mu`` so the
    noise levels seen in TRAINING match the ones the pipeline samples at INFERENCE. The
    previous hand-rolled ``1 + 0.78*log(megapixels)`` formula warped the timestep->sigma
    curve differently from inference, so the student was feature-matched on slightly
    out-of-distribution noise levels.
    """
    a1, b1 = 8.73809524e-05, 1.89833333
    a2, b2 = 0.00016927, 0.45666666
    if image_seq_len > 4300:
        return float(a2 * image_seq_len + b2)
    m_200 = a2 * image_seq_len + b2
    m_10 = a1 * image_seq_len + b1
    a = (m_200 - m_10) / 190.0
    b = m_200 - 200.0 * a
    return float(a * num_steps + b)


def get_sigmas(scheduler, timesteps, n_dim, device, dtype):
    """Get sigmas for given timesteps."""
    sigmas = scheduler.sigmas.to(device=device, dtype=dtype)
    schedule_timesteps = scheduler.timesteps.to(device)
    timesteps = timesteps.to(device)
    step_indices = [(schedule_timesteps == t).nonzero().item() for t in timesteps]
    sigma = sigmas[step_indices].flatten()
    while len(sigma.shape) < n_dim:
        sigma = sigma.unsqueeze(-1)
    return sigma


def build_pruning_transformer(args, device=None, dtype=None):
    """
    Construct the pruning transformer and create student blocks.
    
    IMPORTANT: We must explicitly pass all config values to from_config() because
    the default values in Flux2Transformer2DModel.__init__ are for the base Flux2 model
    (48 heads, inner_dim=6144), not FLUX.2-Klein (24 heads, inner_dim=3072).
    """
    double_intervals = json.loads(args.double_intervals)
    single_intervals = json.loads(args.single_intervals)

    # Always read config from the transformer folder
    config_path = os.path.join(args.model_path, "transformer", "config.json")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Transformer config not found at {config_path}")
    
    with open(config_path) as f:
        cfg = json.load(f)
    
    logger.info(f"Loading FLUX.2-Klein transformer with config:")
    logger.info(f"  num_layers={cfg.get('num_layers')}, num_single_layers={cfg.get('num_single_layers')}")
    logger.info(f"  num_attention_heads={cfg.get('num_attention_heads')}, attention_head_dim={cfg.get('attention_head_dim')}")
    logger.info(f"  inner_dim={cfg.get('num_attention_heads', 0) * cfg.get('attention_head_dim', 0)}")
    logger.info(f"  joint_attention_dim={cfg.get('joint_attention_dim')}")

    if device == "meta":
        with torch.device("meta"):
            # Explicitly pass all config values to avoid defaults
            transformer = Flux2KleinPruningTransformer(
                patch_size=cfg.get("patch_size", 1),
                in_channels=cfg.get("in_channels", 128),
                out_channels=cfg.get("out_channels"),
                num_layers=cfg.get("num_layers", 8),
                num_single_layers=cfg.get("num_single_layers", 48),
                attention_head_dim=cfg.get("attention_head_dim", 128),
                num_attention_heads=cfg.get("num_attention_heads", 48),
                joint_attention_dim=cfg.get("joint_attention_dim", 15360),
                timestep_guidance_channels=cfg.get("timestep_guidance_channels", 256),
                mlp_ratio=cfg.get("mlp_ratio", 3.0),
                axes_dims_rope=tuple(cfg.get("axes_dims_rope", [32, 32, 32, 32])),
                rope_theta=cfg.get("rope_theta", 2000),
                eps=cfg.get("eps", 1e-6),
                guidance_embeds=cfg.get("guidance_embeds", True),
            )
    else:
        # Explicitly pass all config values to avoid defaults
        transformer = Flux2KleinPruningTransformer(
            patch_size=cfg.get("patch_size", 1),
            in_channels=cfg.get("in_channels", 128),
            out_channels=cfg.get("out_channels"),
            num_layers=cfg.get("num_layers", 8),
            num_single_layers=cfg.get("num_single_layers", 48),
            attention_head_dim=cfg.get("attention_head_dim", 128),
            num_attention_heads=cfg.get("num_attention_heads", 48),
            joint_attention_dim=cfg.get("joint_attention_dim", 15360),
            timestep_guidance_channels=cfg.get("timestep_guidance_channels", 256),
            mlp_ratio=cfg.get("mlp_ratio", 3.0),
            axes_dims_rope=tuple(cfg.get("axes_dims_rope", [32, 32, 32, 32])),
            rope_theta=cfg.get("rope_theta", 2000),
            eps=cfg.get("eps", 1e-6),
            guidance_embeds=cfg.get("guidance_embeds", True),
        )
        
        # Load state dict manually
        import safetensors.torch
        
        transformer_path = os.path.join(args.model_path, "transformer")
        
        # Try loading diffusion_pytorch_model.safetensors or .bin
        model_file = os.path.join(transformer_path, "diffusion_pytorch_model.safetensors")
        if not os.path.exists(model_file):
            # Find any .safetensors or .bin file
            import glob
            for ext in ["*.safetensors", "diffusion_pytorch_model*.bin"]:
                matches = glob.glob(os.path.join(transformer_path, ext))
                if matches:
                    model_file = matches[0]
                    break
        
        if os.path.exists(model_file):
            logger.info(f"Loading weights from {model_file}")
            if model_file.endswith(".safetensors"):
                state_dict = safetensors.torch.load_file(model_file, device="cpu")
            else:
                state_dict = torch.load(model_file, map_location="cpu")
            
            # Load state dict into the model
            transformer.load_state_dict(state_dict, strict=True)
            
            # Cast model to target dtype after loading weights
            transformer.to(dtype=dtype)
            logger.info(f"Weights loaded successfully and cast to {dtype}!")
        else:
            raise FileNotFoundError(f"No model weights found in {transformer_path}")
    
    # Initialize distill blocks AFTER the dtype cast (they deepcopy the bf16 teacher).
    transformer.init_distill(double_intervals, single_intervals)

    # CRITICAL (fixes "loss not going down"): keep the TRAINABLE student blocks in
    # float32 master weights. The frozen teacher stays bf16. With bf16 student weights
    # the AdamW update `p -= lr * step` (lr~1e-5..1e-4) is far smaller than the bf16
    # representable gap around a typical weight, so every update rounds straight back to
    # the same bf16 value -- the student never moves and the loss/validation stay flat.
    # Mixed-precision autocast (enabled in the training step) downcasts these fp32 params
    # to bf16 for the matmuls while accumulating updates in fp32. This is the standard
    # diffusers recipe; the original Qwen run got fp32 masters implicitly via DeepSpeed.
    transformer.double_distill_blocks.float()
    transformer.single_distill_blocks.float()

    logger.info("Teacher kept in %s; student distill blocks kept in float32 (master weights)", dtype)
    return transformer


def dry_run_meta(args) -> int:
    """Dry run on meta device to verify setup."""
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


def _save_distill(transformer, ema_model, accelerator, optimizer, lr_scheduler, output_dir, step, prefix="checkpoint", save_pruned_model=False, dtype=None):
    """
    Save distillation checkpoint.
    
    Args:
        transformer: The pruning transformer with distill blocks
        ema_model: EMA model (optional)
        accelerator: Accelerator instance
        optimizer: Optimizer for saving state
        lr_scheduler: LR scheduler for saving state
        output_dir: Output directory
        step: Current training step
        prefix: Checkpoint prefix ("checkpoint" or "final")
        save_pruned_model: If True, also save the pruned model in diffusers format
    """
    save_dir = os.path.join(output_dir, f"{prefix}-{step}")
    os.makedirs(save_dir, exist_ok=True)

    # Access the underlying model (handle DDP wrapper)
    model_for_state = transformer.module if hasattr(transformer, 'module') else transformer

    def _snapshot_distill_sd():
        """Snapshot the current distill-block weights off the live model (CPU)."""
        double = {k: v.cpu() for k, v in model_for_state.state_dict().items()
                  if k.startswith('double_distill_blocks.')}
        single = {k: v.cpu() for k, v in model_for_state.state_dict().items()
                  if k.startswith('single_distill_blocks.')}
        return double, single

    # Snapshot the EMA weights by temporarily copying them onto the live params.
    # diffusers EMAModel is NOT an nn.Module: it exposes store()/copy_to()/restore()
    # over a flat parameter list, so we round-trip through the live model's params.
    if ema_model is not None:
        params = model_for_state.distill_parameters()
        ema_model.store(params)       # stash the raw (current) weights
        ema_model.copy_to(params)     # write EMA weights onto the live params
        double_sd, single_sd = _snapshot_distill_sd()
        ema_model.restore(params)     # restore the raw weights so training continues unchanged
    else:
        double_sd, single_sd = _snapshot_distill_sd()

    # Intervals come from the same underlying model
    model_for_save = model_for_state
    
    # Save distill checkpoint (for resume training)
    # This contains ONLY the trainable student blocks, not the frozen teacher weights
    torch.save(
        {
            "double_distill_blocks": double_sd,
            "single_distill_blocks": single_sd,
            "double_intervals": model_for_save.double_intervals,
            "single_intervals": model_for_save.single_intervals,
            "global_step": step,
        },
        os.path.join(save_dir, "distill_blocks.pt"),
    )
    
    # NOTE: We intentionally do NOT call accelerator.save_state() here because it would
    # save the full model (teacher + student blocks) making checkpoints ~7.5GB.
    # The distill_blocks.pt contains everything needed to resume training:
    # - Student block weights (what we're training)
    # - Intervals (which blocks are collapsed)
    # - Global step (for LR scheduler, logging)
    # Teacher weights are reloaded from the base model when resuming.
    
    # Save optimizer and LR scheduler states separately (much smaller than full model state)
    torch.save(optimizer.state_dict(), os.path.join(save_dir, "optimizer.pt"))
    torch.save(lr_scheduler.state_dict(), os.path.join(save_dir, "lr_scheduler.pt"))

    # Save EMA state so resume continues the moving average instead of resetting it
    if ema_model is not None:
        torch.save(ema_model.state_dict(), os.path.join(save_dir, "ema.pt"))

    # Optionally save the pruned model in diffusers format (ready to use)
    if save_pruned_model:
        _save_pruned_model(transformer, ema_model, output_dir, step, accelerator.is_main_process, dtype=dtype)
    
    logger.info(f"Saved checkpoint -> {save_dir}")
    return save_dir


def _save_pruned_model(transformer, ema_model, output_dir, step, is_main_process=True, dtype=None):
    """
    Save the pruned model in diffusers format (config.json + diffusion_pytorch_model.safetensors).
    This creates a drop-in replacement for the original transformer.

    Args:
        transformer: The pruning transformer with trained distill blocks
        ema_model: EMA model (optional)
        output_dir: Output directory
        step: Current training step
        is_main_process: Whether this is the main process (for distributed training)
        dtype: Target dtype for the saved model (e.g. torch.bfloat16). Without it the
            pruned model is built in float32 (~2x size on disk).
    """
    if not is_main_process:
        return

    import safetensors.torch

    pruned_dir = os.path.join(output_dir, "pruned_transformer")
    os.makedirs(pruned_dir, exist_ok=True)

    try:
        # Access the underlying model for building pruned model (handle DDP wrapper)
        model_for_prune = transformer.module if hasattr(transformer, 'module') else transformer

        # If EMA is enabled, build from the EMA weights (round-trip via store/restore so
        # the live training params are left untouched).
        ema_params = None
        if ema_model is not None:
            ema_params = model_for_prune.distill_parameters()
            ema_model.store(ema_params)
            ema_model.copy_to(ema_params)
        try:
            # Build pruned model (this assembles the state dict with proper key names)
            pruned_model, new_config = model_for_prune.build_pruned_model(dtype=dtype)
        finally:
            if ema_params is not None:
                ema_model.restore(ema_params)

        # Save config.json
        config_path = os.path.join(pruned_dir, "config.json")
        with open(config_path, "w") as f:
            json.dump(new_config, f, indent=2)
        logger.info(f"Saved pruned config to {config_path}")
        
        # Get state dict from pruned model
        pruned_sd = pruned_model.state_dict()
        
        # Save as safetensors (preferred format)
        model_path = os.path.join(pruned_dir, "diffusion_pytorch_model.safetensors")
        safetensors.torch.save_file(pruned_sd, model_path, metadata={"format": "pt"})
        logger.info(f"Saved pruned model to {model_path}")
        
        # Also save as .bin for compatibility
        bin_path = os.path.join(pruned_dir, "diffusion_pytorch_model.bin")
        torch.save(pruned_sd, bin_path)
        logger.info(f"Saved pruned model (bin) to {bin_path}")
        
        # Log summary
        num_double = new_config.get("num_layers", 0)
        num_single = new_config.get("num_single_layers", 0)
        total_params = sum(p.numel() for p in pruned_model.parameters())
        logger.info(f"Pruned model: {num_double} double blocks, {num_single} single blocks, {total_params:,} params")
        
    except Exception as e:
        logger.error(f"Failed to save pruned model: {e}")
        raise


def _delete_old_checkpoints(output_dir, checkpoint_prefix, keep_total: int):
    """Delete old checkpoints, keeping only the most recent ones."""
    if keep_total is None or keep_total <= 0:
        return
    
    checkpoints = list(Path(output_dir).glob(f"{checkpoint_prefix}-*"))
    if len(checkpoints) <= keep_total:
        return
    
    # Sort by step number and delete oldest
    checkpoints.sort(key=lambda x: int(x.name.split("-")[-1]))
    for checkpoint in checkpoints[:-keep_total]:
        shutil.rmtree(checkpoint)
        logger.info(f"Deleted old checkpoint: {checkpoint}")


@torch.no_grad()
def validate_and_log(
    accelerator,
    transformer,
    ema_model,
    pipe,
    validation_prompts: List[str],
    validation_resolution: int,
    num_validation_images: int,
    step: int,
    output_dir: str,
    dtype: torch.dtype,
    device: torch.device,
):
    """Run validation and log images.

    CRITICAL: we must validate the *pruned* model, not the pruning transformer.
    The pipeline calls ``transformer.forward(...)``, which is the inherited base
    Flux2 forward -- it iterates over ALL the original teacher blocks and never
    touches the trained distill blocks. So feeding the pruning transformer to the
    pipeline just renders the frozen, unpruned teacher (identical every step).

    Instead we assemble the contiguous pruned model (kept teacher blocks + trained
    student blocks, renumbered) via ``build_pruned_model`` and run THAT through the
    pipeline -- exactly the inference path the exported checkpoint uses. If EMA is
    enabled we build from the EMA weights.
    """
    logger.info(f"Running validation at step {step}...")

    # Get the underlying model (handle DDP wrapper)
    model_for_eval = transformer.module if hasattr(transformer, 'module') else transformer
    model_for_eval.eval()

    pipe.vae.to(dtype=dtype)
    pipe.text_encoder.to(dtype=dtype)

    validation_dir = os.path.join(output_dir, "validation", f"step-{step}")
    orig_transformer = pipe.transformer

    def _render(tag: str):
        """Assemble the pruned model from the CURRENT live student params and render."""
        out_dir = os.path.join(validation_dir, tag)
        os.makedirs(out_dir, exist_ok=True)
        pruned_model = None
        try:
            pruned_model, _ = model_for_eval.build_pruned_model(dtype=dtype)
            pruned_model = pruned_model.to(device).eval()
            pipe.transformer = pruned_model
            for prompt in validation_prompts:
                for i in range(num_validation_images):
                    image = pipe(
                        prompt=prompt,
                        height=validation_resolution,
                        width=validation_resolution,
                        guidance_scale=4.0,
                        num_inference_steps=50,
                        generator=torch.Generator(device=device).manual_seed(i),
                    ).images[0]
                    safe_prompt = prompt.replace(" ", "_").replace("/", "_")[:50]
                    image.save(os.path.join(out_dir, f"{safe_prompt}_{i}.png"))
        finally:
            pipe.transformer = orig_transformer
            if pruned_model is not None:
                del pruned_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    try:
        # 1) Raw = live training weights. Shows progress immediately (no EMA lag).
        _render("raw")

        # 2) EMA = smoothed weights (what the exported checkpoint uses). Round-trip the
        #    EMA weights onto the live params, render, then restore so training continues
        #    from the exact raw weights.
        if ema_model is not None:
            ema_params = model_for_eval.distill_parameters()
            ema_model.store(ema_params)
            ema_model.copy_to(ema_params)
            try:
                _render("ema")
            finally:
                ema_model.restore(ema_params)
    finally:
        model_for_eval.train()

    logger.info(f"Validation images saved to {validation_dir} (raw/ + ema/)")


def main():
    """Main training function."""
    args = parse_args()
    
    if args.dry_run_meta:
        return dry_run_meta(args)
    
    # Initialize accelerator
    logging_dir = os.path.join(args.output_dir, args.logging_dir)
    
    accelerator_project_config = ProjectConfiguration(
        project_dir=args.output_dir,
        logging_dir=logging_dir,
    )
    
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=args.report_to if args.report_to != "none" else None,
        project_config=accelerator_project_config,
    )
    
    # Setup logging
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)
    
    if accelerator.is_local_main_process:
        import datasets
        datasets.utils.logging.set_verbosity_warning()
        import transformers
        transformers.utils.logging.set_verbosity_warning()
        import diffusers
        diffusers.utils.logging.set_verbosity_info()
    else:
        import datasets
        datasets.utils.logging.set_verbosity_error()
        import transformers
        transformers.utils.logging.set_verbosity_error()
        import diffusers
        diffusers.utils.logging.set_verbosity_error()
    
    # Set seed
    if args.seed is not None:
        set_seed(args.seed)
    
    # Create output directory
    if accelerator.is_main_process:
        os.makedirs(args.output_dir, exist_ok=True)
    
    # Data type
    dtype = getattr(torch, args.dtype)
    device = accelerator.device
    
    # Load pipeline and transformer
    logger.info("Loading model...")
    pipe = Flux2KleinPipeline.from_pretrained(args.model_path, torch_dtype=dtype)
    transformer = build_pruning_transformer(args, device=device, dtype=dtype)
    pipe.transformer = transformer
    pipe.to(device)
    
    # Freeze components
    pipe.vae.requires_grad_(False)
    pipe.text_encoder.requires_grad_(False)
    
    # Enable gradient checkpointing
    if args.gradient_checkpointing:
        transformer.gradient_checkpointing = True
        transformer.enable_gradient_checkpointing()

    # Route forward(...) -> distill_forward so the trainer calls the DDP-wrapped model.
    transformer._distill_mode = True
    
    # Create scheduler
    scheduler = copy.deepcopy(pipe.scheduler)
    
    # Compute mu for time shifting to MATCH the inference pipeline. The packed latent
    # sequence length is (H // (vae_scale_factor*2)) * (W // (vae_scale_factor*2)),
    # exactly as Flux2KleinPipeline.prepare_latents produces it.
    patch = pipe.vae_scale_factor * 2
    image_seq_len = (args.resolution // patch) * (args.resolution // patch)
    mu = compute_empirical_mu(image_seq_len=image_seq_len, num_steps=50)
    logger.info(f"Flow-matching mu={mu:.4f} (image_seq_len={image_seq_len}, patch={patch})")

    scheduler.set_timesteps(args.num_train_timesteps, device=device, mu=mu)
    
    # Create optimizer
    optimizer = torch.optim.AdamW(
        transformer.distill_parameters(),
        lr=args.learning_rate,
        betas=(0.9, 0.999),
        weight_decay=1e-2,
        eps=1e-8,
    )
    
    # Create EMA model - only track trainable distill parameters
    ema_model = None
    if args.use_ema:
        ema_model = EMAModel(
            transformer.distill_parameters(),
            step_param_name="step",
            model_cls=Flux2KleinPruningTransformer,
            model_config=transformer.config,
            decay=args.ema_decay,
            update_after_step=args.ema_update_after_step,
        )
        logger.info(f"Created EMA model with decay={args.ema_decay}")
    
    # Create dataset and dataloader
    if args.data_dir is None:
        raise ValueError("--data_dir is required for training")
    
    logger.info(f"Loading dataset from {args.data_dir}...")
    dataset = ImageCaptionDataset(
        data_source=args.data_dir,
        data_root=args.data_root,
        caption_key="caption",
        image_key="image",
        random_flip=args.random_flip,
        resolution=args.resolution,
        center_crop=args.center_crop,
    )
    
    # Create dataloader with distributed support
    dataloader = create_dataloader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=True,
        drop_last=True,
        pin_memory=True,
        use_distributed=accelerator.num_processes > 1,
        accelerator=accelerator,
    )
    
    # Create LR scheduler
    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
        num_training_steps=args.max_train_steps * accelerator.num_processes,
        num_cycles=args.lr_num_cycles,
    )
    
    # Prepare for distributed training
    transformer, optimizer, dataloader, lr_scheduler = accelerator.prepare(
        transformer, optimizer, dataloader, lr_scheduler
    )
    
    # NOTE: EMAModel is not a model/optimizer/dataloader/scheduler, so it must NOT be
    # passed through accelerator.prepare(). We just move its shadow params to device.
    if ema_model is not None:
        ema_model.to(device=accelerator.device)
    
    # Resume from checkpoint
    global_step = 0
    first_epoch = 0
    initial_global_step = 0
    
    if args.resume_from_checkpoint:
        if args.resume_from_checkpoint != "latest":
            path = os.path.basename(args.resume_from_checkpoint)
        else:
            # Get most recent checkpoint
            dirs = [d for d in os.listdir(args.output_dir) if d.startswith("checkpoint-")]
            dirs = sorted(dirs, key=lambda x: int(x.split("-")[1]))
            path = dirs[-1] if dirs else None
        
        if path is None:
            accelerator.print(f"Checkpoint '{args.resume_from_checkpoint}' does not exist. Starting fresh.")
            args.resume_from_checkpoint = None
        else:
            accelerator.print(f"Resuming from checkpoint {path}")
            
            # Load distill checkpoint (contains only student blocks, not full model state)
            checkpoint_path = os.path.join(args.output_dir, path, "distill_blocks.pt")
            if os.path.exists(checkpoint_path):
                checkpoint = torch.load(checkpoint_path, map_location=accelerator.device)
                
                # Get the underlying model for loading (handle DDP wrapper)
                model_for_load = transformer.module if hasattr(transformer, 'module') else transformer
                
                # Load student block weights
                model_for_load.double_distill_blocks.load_state_dict(checkpoint["double_distill_blocks"])
                model_for_load.single_distill_blocks.load_state_dict(checkpoint["single_distill_blocks"])
                
                # Restore intervals (should match, but verify)
                assert model_for_load.double_intervals == checkpoint["double_intervals"], "Double intervals mismatch!"
                assert model_for_load.single_intervals == checkpoint["single_intervals"], "Single intervals mismatch!"
                
                global_step = checkpoint["global_step"]
                initial_global_step = global_step
                first_epoch = global_step // len(dataloader)
                
                # Restore optimizer state if available
                optimizer_path = os.path.join(args.output_dir, path, "optimizer.pt")
                if os.path.exists(optimizer_path):
                    optimizer.load_state_dict(torch.load(optimizer_path, map_location=accelerator.device))
                
                # Restore LR scheduler state if available
                scheduler_path = os.path.join(args.output_dir, path, "lr_scheduler.pt")
                if os.path.exists(scheduler_path):
                    lr_scheduler.load_state_dict(torch.load(scheduler_path, map_location=accelerator.device))

                # Restore EMA state so the moving average continues instead of resetting
                ema_path = os.path.join(args.output_dir, path, "ema.pt")
                if ema_model is not None and os.path.exists(ema_path):
                    ema_model.load_state_dict(torch.load(ema_path, map_location=accelerator.device))

                accelerator.print(f"Resumed from checkpoint {path} at global_step={global_step}")
            else:
                accelerator.print(f"Checkpoint file {checkpoint_path} does not exist. Starting fresh.")
                args.resume_from_checkpoint = None
    
    # Training loop
    total_batch_size = args.batch_size * accelerator.num_processes * args.gradient_accumulation_steps
    
    logger.info("***** Running training *****")
    logger.info(f"  Dataset size = {len(dataset)}")
    logger.info(f"  Num Epochs = {args.num_train_epochs}")
    logger.info(f"  Instantaneous batch size per device = {args.batch_size}")
    logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
    logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {args.max_train_steps}")
    
    progress_bar = tqdm(
        range(initial_global_step, args.max_train_steps),
        initial=initial_global_step,
        desc="Steps",
        disable=not accelerator.is_local_main_process,
    )
    
    transformer.train()
    train_loss = 0.0
    
    for epoch in range(first_epoch, args.num_train_epochs):
        # Reshuffle distributed data each epoch (otherwise the sampler repeats the
        # same per-rank order every epoch). accelerate's prepared loader exposes
        # set_epoch; fall back to the underlying sampler if present.
        if hasattr(dataloader, "set_epoch"):
            dataloader.set_epoch(epoch)
        elif getattr(dataloader, "sampler", None) is not None and hasattr(dataloader.sampler, "set_epoch"):
            dataloader.sampler.set_epoch(epoch)

        for step, batch in enumerate(dataloader):
            with accelerator.accumulate(transformer):
                with torch.no_grad():
                    # Encode prompt
                    prompt_embeds, text_ids = pipe.encode_prompt(
                        prompt=batch["caption"],
                        device=device,
                    )
                    
                    # Encode image
                    images = batch["image"].to(device=device, dtype=dtype)
                    x0 = pipe._encode_vae_image(
                        images,
                        generator=torch.Generator(device=device).manual_seed(args.seed + global_step)
                    )
                    latent_ids = pipe._prepare_latent_ids(x0).to(device)
                    x0 = pipe._pack_latents(x0)
                    
                    # Sample noise and timestep
                    bsz = x0.shape[0]
                    noise = torch.randn_like(x0)
                    u = compute_density_for_timestep_sampling(
                        weighting_scheme=args.weighting_scheme,
                        batch_size=bsz,
                        logit_mean=0.0,
                        logit_std=1.0,
                        mode_scale=1.29,
                    )
                    indices = (u * scheduler.config.num_train_timesteps).long()
                    timesteps = scheduler.timesteps[indices].to(device)
                    sigmas = get_sigmas(scheduler, timesteps, x0.ndim, device, x0.dtype)
                    noisy = (1.0 - sigmas) * x0 + sigmas * noise
                
                # Forward pass.
                # Call the PREPARED (DDP-wrapped) transformer, NOT transformer.module, so
                # DDP synchronises the student gradients across the 4 ranks. forward() is
                # routed to distill_forward via _distill_mode. The autocast keeps the fp32
                # student master weights while computing the matmuls in bf16 -- without it
                # the fp32 student would receive bf16 teacher activations and error out, and
                # raw-bf16 weights would have their tiny updates rounded away.
                with torch.autocast(device_type=device.type, dtype=dtype, enabled=(args.mixed_precision != "no")):
                    loss, loss_list = transformer(
                        hidden_states=noisy,
                        encoder_hidden_states=prompt_embeds,
                        timestep=timesteps / 1000,
                        img_ids=latent_ids,
                        txt_ids=text_ids,
                        guidance=None,
                    )

                # Scale loss for gradient accumulation
                loss = loss / args.gradient_accumulation_steps
                
                # Backward pass
                accelerator.backward(loss)
                
                if accelerator.sync_gradients:
                    # Access the underlying module when wrapped in DDP
                    model_to_clip = transformer.module if hasattr(transformer, 'module') else transformer
                    params_to_clip = model_to_clip.distill_parameters()
                    accelerator.clip_grad_norm_(params_to_clip, args.max_grad_norm)
                
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()
                
                # Update EMA - pass parameters instead of model (required for distill-only EMA)
                if ema_model is not None:
                    # Get the underlying model for accessing distill_parameters
                    model_for_params = transformer.module if hasattr(transformer, 'module') else transformer
                    # Pass only the distill parameters that EMA was initialized with
                    ema_model.step(model_for_params.distill_parameters())
                
                # Track loss
                train_loss += loss.item() * args.gradient_accumulation_steps
                
                # Progress bar and logging
                if accelerator.sync_gradients:
                    progress_bar.update(1)
                    global_step += 1
                    
                    if global_step % 10 == 0:
                        avg_loss = train_loss / 10
                        progress_bar.set_postfix({"loss": f"{avg_loss:.4f}", "lr": f"{lr_scheduler.get_last_lr()[0]:.2e}"})
                        logger.info(f"Step {global_step}: loss={avg_loss:.4f}, lr={lr_scheduler.get_last_lr()[0]:.2e}")
                        train_loss = 0.0
                    
                    # Save checkpoint
                    if global_step % args.checkpointing_steps == 0:
                        if accelerator.is_main_process:
                            _save_distill(transformer, ema_model, accelerator, optimizer, lr_scheduler, args.output_dir, global_step, dtype=dtype)
                            _delete_old_checkpoints(args.output_dir, "checkpoint", args.checkpoints_total_limit)
                    
                    # Validation
                    if global_step % args.validation_steps == 0:
                        if accelerator.is_main_process:
                            validate_and_log(
                                accelerator,
                                transformer,
                                ema_model,
                                pipe,
                                args.validation_prompts,
                                args.validation_resolution,
                                args.num_validation_images,
                                global_step,
                                args.output_dir,
                                dtype,
                                device,
                            )
            
            # Log per-step loss
            if global_step % 50 == 0 and accelerator.sync_gradients:
                logger.info(f"Step {global_step} loss_list: {loss_list}")
            
            if global_step >= args.max_train_steps:
                break
        
        if global_step >= args.max_train_steps:
            break
    
    # Final save - also save the pruned model in diffusers format
    if accelerator.is_main_process:
        _save_distill(transformer, ema_model, accelerator, optimizer, lr_scheduler, args.output_dir, global_step, prefix="final", save_pruned_model=True, dtype=dtype)
        logger.info(f"Training complete! Pruned model saved to {args.output_dir}/pruned_transformer/")
    
    accelerator.end_training()
    logger.info("Training completed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
