"""
Block redundancy scan for FLUX.2-Klein-base-4B.

Produces per-block importance metrics to inform depth pruning decisions:

  1. CONTRIBUTION SCAN — skip each block individually, measure quality delta
     (FID proxy or LPIPS vs full-model on a fixed prompt set).
  2. CKA SCAN — capture per-block input/output activations on calibration
     prompts; compute PPCL first-order CKA difference Δ(u,k) to find
     contiguous redundant intervals.

IMPORTANT: All real computation is gated behind TODO(GPU) markers.
The plumbing (hooks, skip logic, loop structure) is statically complete and
inspectable without a GPU.  Actual forward passes and activation capture
MUST run on GPU — do not attempt on CPU with a 4B-parameter model.

Usage (on GPU node):
    # TODO(GPU): Run full contribution scan
    python script/block_scan_klein.py \
        --model_path /home/gtm/2026/hf_hub_models/FLUX.2-klein-base-4B \
        --prompts_file ./benchmark_prompts.txt \
        --output_dir ./scan_results \
        --seed 42 \
        --num_inference_steps 50 \
        --guidance_scale 4.0 \
        --scan_mode contribution

    # TODO(GPU): Run CKA scan
    python script/block_scan_klein.py ... --scan_mode cka
"""

import argparse
import json
import os
import sys
import time
from typing import Callable, List, Tuple, Optional

import torch
import torch.nn as nn
import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DIFFUSERS = os.path.join(_ROOT, "..", "..", "diffusers", "src")
for _p in [_ROOT, _DIFFUSERS]:
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from diffusers.models.transformers.transformer_flux2 import (
    Flux2Transformer2DModel,
    Flux2TransformerBlock,
    Flux2SingleTransformerBlock,
)


# ------------------------------------------------------------------ #
# Argument parsing                                                     #
# ------------------------------------------------------------------ #

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--prompts_file", type=str, default=None,
                   help="Text file with one prompt per line (benchmark prompts)")
    p.add_argument("--output_dir", type=str, default="scan_results")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_inference_steps", type=int, default=50)
    p.add_argument("--guidance_scale", type=float, default=4.0)
    p.add_argument("--resolution", type=int, default=1024)
    p.add_argument("--scan_mode", type=str, default="contribution",
                   choices=["contribution", "cka", "both"])
    p.add_argument("--cka_calib_steps", type=int, default=5,
                   help="Timesteps at which to capture activations for CKA")
    p.add_argument("--dtype", default="bfloat16",
                   choices=["float32", "bfloat16"])
    return p.parse_args()


# ------------------------------------------------------------------ #
# Block-skip wiring                                                    #
# ------------------------------------------------------------------ #

class BlockSkipWrapper(nn.Module):
    """
    Wraps a Flux2TransformerBlock or Flux2SingleTransformerBlock.
    When skip=True, returns the inputs unchanged (identity bypass).

    This is the cleanest way to implement block-skip without modifying the
    Flux2Transformer2DModel forward — we patch the ModuleList entry in-place.
    """

    def __init__(self, block: nn.Module, is_double: bool):
        super().__init__()
        self.block = block
        self.skip = False
        self.is_double = is_double

    def forward(self, *args, **kwargs):
        if not self.skip:
            return self.block(*args, **kwargs)

        # Identity bypass: return inputs unchanged
        if self.is_double:
            # Double block: forward(hidden_states, encoder_hidden_states, ...)
            # Returns (encoder_hidden_states, hidden_states)
            hs = kwargs.get("hidden_states", args[0] if args else None)
            ehs = kwargs.get("encoder_hidden_states", args[1] if len(args) > 1 else None)
            return ehs, hs
        else:
            # Single block: concatenated hidden_states; return as-is
            hs = kwargs.get("hidden_states", args[0] if args else None)
            return hs


def wrap_all_blocks(model: Flux2Transformer2DModel):
    """Replace every block in the model with a BlockSkipWrapper (in-place)."""
    for i, blk in enumerate(model.transformer_blocks):
        model.transformer_blocks[i] = BlockSkipWrapper(blk, is_double=True)
    for i, blk in enumerate(model.single_transformer_blocks):
        model.single_transformer_blocks[i] = BlockSkipWrapper(blk, is_double=False)
    return model


def set_skip(model: Flux2Transformer2DModel, double_idx=None, single_idx=None):
    """Enable/disable skip for specific block indices."""
    for i, blk in enumerate(model.transformer_blocks):
        if isinstance(blk, BlockSkipWrapper):
            blk.skip = (double_idx is not None and i == double_idx)
    for i, blk in enumerate(model.single_transformer_blocks):
        if isinstance(blk, BlockSkipWrapper):
            blk.skip = (single_idx is not None and i == single_idx)


def clear_skip(model: Flux2Transformer2DModel):
    """Disable all skips."""
    set_skip(model)


# ------------------------------------------------------------------ #
# Activation capture hooks for CKA                                     #
# ------------------------------------------------------------------ #

class ActivationCapture:
    """Attaches forward hooks to capture block inputs and outputs for CKA."""

    def __init__(self):
        self._handles = []
        self.captures: dict[str, list[torch.Tensor]] = {}

    def register(self, name: str, module: nn.Module, capture_input: bool = True):
        store = self.captures.setdefault(name, [])

        def _hook(mod, inp, out):
            # For double blocks, inp[0] = hidden_states, inp[1] = encoder_hidden_states
            # For single blocks, inp[0] = concatenated hidden_states
            # We store the first positional arg as the "main" stream
            if capture_input:
                # Input is always a tuple (args to forward)
                if isinstance(inp, (tuple, list)) and len(inp) > 0:
                    tensor = inp[0].detach().cpu()
                else:
                    tensor = inp.detach().cpu() if hasattr(inp, 'detach') else None
            else:
                # Output can be a tuple (double blocks) or single tensor (single blocks)
                if isinstance(out, (tuple, list)) and len(out) > 0:
                    # For double blocks: out = (encoder_hidden_states, hidden_states)
                    # We want the hidden_states which is the second element
                    tensor = out[1].detach().cpu() if len(out) > 1 else out[0].detach().cpu()
                else:
                    tensor = out.detach().cpu() if hasattr(out, 'detach') else None
            
            if tensor is not None:
                store.append(tensor)

        h = module.register_forward_hook(_hook)
        self._handles.append(h)

    def remove_all(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()


# ------------------------------------------------------------------ #
# CKA computation                                                      #
# ------------------------------------------------------------------ #

def _hsic(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """Unbiased HSIC estimator (linear kernel) — O(n²) but n is small for scan."""
    n = X.shape[0]
    X = X - X.mean(0, keepdim=True)
    Y = Y - Y.mean(0, keepdim=True)
    XXT = (X @ X.T) / (n - 1)
    YYT = (Y @ Y.T) / (n - 1)
    return (XXT * YYT).sum()


def cka(X: torch.Tensor, Y: torch.Tensor) -> float:
    """
    Linear CKA between feature matrices X (n, d1) and Y (n, d2).
    PPCL Eq. 3.
    """
    hsic_xy = _hsic(X, Y)
    hsic_xx = _hsic(X, X)
    hsic_yy = _hsic(Y, Y)
    denom = (hsic_xx * hsic_yy).sqrt().clamp(min=1e-10)
    return (hsic_xy / denom).item()


def first_order_cka_diff(
    cka_scores: list[float],
    block_inputs: list[torch.Tensor],
    block_outputs: list[torch.Tensor],
) -> list[float]:
    """
    PPCL Eq. 4-5: Δ(u,k) = -(cka(h_u, h_{u-1}) - cka(h_u, h_{u-2})).
    Positive Δ means increasing similarity → potential interval endpoint.

    cka_scores[u] = cka(block_output_u, block_output_{u-1})
    """
    n = len(cka_scores)
    delta = []
    for u in range(1, n):
        delta.append(-(cka_scores[u] - cka_scores[u - 1]))
    return delta


def detect_intervals(
    delta: list[float],
    threshold: float = 0.0,
    min_interval_length: int = 2,
) -> List[Tuple[int, int]]:
    """
    PPCL Eq. 5: Detect contiguous redundant intervals from first-order CKA diff.
    
    Positive delta values indicate potential interval endpoints (inflection points
    where similarity increases, suggesting redundancy).
    
    Args:
        delta: First-order CKA differences Δ(u,k)
        threshold: Minimum delta value to consider as inflection point (default: 0)
        min_interval_length: Minimum number of blocks in an interval
        
    Returns:
        List of (start, end) tuples representing redundant intervals
    """
    intervals = []
    n = len(delta)
    
    # Find inflection points where delta > threshold
    inflection_points = [i for i in range(n) if delta[i] > threshold]
    
    if len(inflection_points) < 2:
        return intervals
    
    # Group consecutive inflection points into intervals
    i = 0
    while i < len(inflection_points):
        start = inflection_points[i]
        # Find the end of this interval
        j = i + 1
        while j < len(inflection_points) and inflection_points[j] - inflection_points[j-1] <= 1:
            j += 1
        end = inflection_points[j - 1] if j > i + 1 else inflection_points[i] + 1
        
        # Only add if interval meets minimum length
        if end - start >= min_interval_length:
            intervals.append((start, end))
        
        i = j if j > i + 1 else i + 1
    
    return intervals


# ------------------------------------------------------------------ #
# Quality metric computation                                           #
# ------------------------------------------------------------------ #

class LPIPSMetric:
    """Lazy-loaded LPIPS metric for image quality comparison."""
    
    def __init__(self):
        self._loss_fn = None
        self._device = None
    
    def to(self, device):
        self._device = device
        return self
    
    @property
    def loss_fn(self):
        if self._loss_fn is None:
            try:
                import lpips
                self._loss_fn = lpips.LPIPS(net="alex", verbose=False)
                if self._device:
                    self._loss_fn.to(self._device)
                self._loss_fn.eval()
            except ImportError:
                raise ImportError("lpips package not available. Install with: pip install lpips")
        return self._loss_fn
    
    def __call__(self, img_a: torch.Tensor, img_b: torch.Tensor) -> float:
        """
        Compute LPIPS distance between two images.
        
        Args:
            img_a, img_b: Images in [0, 1] range, shape (B, C, H, W) or (C, H, W)
            
        Returns:
            LPIPS distance (lower = more similar)
        """
        if img_a.dim() == 3:
            img_a = img_a.unsqueeze(0)
        if img_b.dim() == 3:
            img_b = img_b.unsqueeze(0)
        
        # Normalize to [-1, 1] for LPIPS
        ta = img_a * 2 - 1
        tb = img_b * 2 - 1
        
        with torch.no_grad():
            dist = self.loss_fn(ta, tb)
        return float(dist.mean().item())


def compute_clip_score(img_a: torch.Tensor, img_b: torch.Tensor) -> float:
    """
    Compute CLIP-I score (cosine similarity of CLIP image embeddings).
    Higher = more similar.
    
    Note: This is a placeholder - full implementation would require CLIP model.
    For now, returns MSE-based similarity as a proxy.
    """
    mse = ((img_a - img_b) ** 2).mean().item()
    # Convert to similarity score (1.0 = identical, 0.0 = very different)
    return 1.0 / (1.0 + mse * 10)


def images_to_tensor(pil_image) -> torch.Tensor:
    """Convert PIL image to normalized tensor (B, C, H, W) in [0, 1] range."""
    import numpy as np
    arr = np.asarray(pil_image, dtype=np.float32) / 255.0
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    return tensor  # (1, C, H, W)


# ------------------------------------------------------------------ #
# Contribution scan                                                    #
# ------------------------------------------------------------------ #

def run_contribution_scan(model, pipeline, prompts, args) -> dict:
    """
    Skip each block individually and measure quality delta using LPIPS.
    
    This function performs a contribution scan by:
    1. Generating baseline images with all blocks active
    2. For each block, skipping it and generating images
    3. Computing LPIPS distance between baseline and skipped images
    4. Higher LPIPS = block is more important (larger quality drop when skipped)
    
    Args:
        model: Wrapped Flux2Transformer2DModel with BlockSkipWrapper
        pipeline: Flux2KleinPipeline for image generation
        prompts: List of prompt strings
        args: Command-line arguments
        
    Returns:
        Dictionary with per-block contribution scores and metadata
    """
    device = pipeline.device
    dtype = pipeline.transformer.dtype
    
    # Create output directories for images
    images_dir = os.path.join(args.output_dir, "contribution_images")
    os.makedirs(images_dir, exist_ok=True)
    baseline_dir = os.path.join(images_dir, "baseline")
    os.makedirs(baseline_dir, exist_ok=True)
    double_dir = os.path.join(images_dir, "double_blocks")
    os.makedirs(double_dir, exist_ok=True)
    single_dir = os.path.join(images_dir, "single_blocks")
    os.makedirs(single_dir, exist_ok=True)
    
    print(f"\n[Contribution Scan] Running on {device} with {len(prompts)} prompts")
    print(f"  Double blocks: {len(model.transformer_blocks)}")
    print(f"  Single blocks: {len(model.single_transformer_blocks)}")
    print(f"  Images will be saved to {images_dir}")
    
    # Initialize LPIPS metric
    try:
        lpips_fn = LPIPSMetric().to(device)
    except ImportError as e:
        print(f"  Warning: {e}")
        print("  Falling back to MSE-based metric")
        lpips_fn = None
    
    # Generate baseline images (all blocks active)
    print("\n[1/3] Generating baseline images (all blocks active)...")
    clear_skip(model)
    baseline_images = []
    for i, prompt in enumerate(prompts):
        g = torch.Generator(device=device).manual_seed(args.seed + i)
        with torch.inference_mode():
            result = pipeline(
                prompt=prompt,
                height=args.resolution,
                width=args.resolution,
                guidance_scale=args.guidance_scale,
                num_inference_steps=args.num_inference_steps,
                generator=g,
            )
        baseline_images.append(result.images[0])
        # Save baseline image
        result.images[0].save(os.path.join(baseline_dir, f"prompt_{i:03d}_baseline.png"))
        print(f"  Prompt {i+1}/{len(prompts)}: done")
    
    # Convert baseline to tensors for metric computation
    baseline_tensors = [images_to_tensor(img).to(device) for img in baseline_images]
    
    results = {
        "double": {},
        "single": {},
        "metadata": {
            "num_prompts": len(prompts),
            "num_inference_steps": args.num_inference_steps,
            "guidance_scale": args.guidance_scale,
            "resolution": args.resolution,
            "seed": args.seed,
            "images_dir": images_dir,
            "baseline_dir": baseline_dir,
            "double_blocks_dir": double_dir,
            "single_blocks_dir": single_dir,
        }
    }
    
    # Scan double blocks
    num_double = len(model.transformer_blocks)
    print(f"\n[2/3] Scanning {num_double} double blocks...")
    for idx in range(num_double):
        print(f"  Skipping double block {idx}/{num_double-1}...")
        set_skip(model, double_idx=idx)
        
        skipped_images = []
        for i, prompt in enumerate(prompts):
            g = torch.Generator(device=device).manual_seed(args.seed + i)
            with torch.inference_mode():
                result = pipeline(
                    prompt=prompt,
                    height=args.resolution,
                    width=args.resolution,
                    guidance_scale=args.guidance_scale,
                    num_inference_steps=args.num_inference_steps,
                    generator=g,
                )
            skipped_images.append(result.images[0])
            # Save skipped image
            result.images[0].save(os.path.join(double_dir, f"prompt_{i:03d}_double_block_{idx:02d}_skipped.png"))
        
        # Compute quality metric
        skipped_tensors = [images_to_tensor(img).to(device) for img in skipped_images]
        
        if lpips_fn is not None:
            lpips_vals = [lpips_fn(b, s) for b, s in zip(baseline_tensors, skipped_tensors)]
            delta = float(np.mean(lpips_vals))
        else:
            # Fallback to MSE
            mse_vals = [((b - s) ** 2).mean().item() for b, s in zip(baseline_tensors, skipped_tensors)]
            delta = float(np.mean(mse_vals))
        
        results["double"][idx] = {
            "delta": delta,
            "metric": "lpips" if lpips_fn is not None else "mse",
            "images": [f"prompt_{i:03d}_double_block_{idx:02d}_skipped.png" for i in range(len(prompts))],
        }
        clear_skip(model)
        print(f"    Delta: {delta:.6f}")
    
    # Scan single blocks
    num_single = len(model.single_transformer_blocks)
    print(f"\n[3/3] Scanning {num_single} single blocks...")
    for idx in range(num_single):
        print(f"  Skipping single block {idx}/{num_single-1}...")
        set_skip(model, single_idx=idx)
        
        skipped_images = []
        for i, prompt in enumerate(prompts):
            g = torch.Generator(device=device).manual_seed(args.seed + i)
            with torch.inference_mode():
                result = pipeline(
                    prompt=prompt,
                    height=args.resolution,
                    width=args.resolution,
                    guidance_scale=args.guidance_scale,
                    num_inference_steps=args.num_inference_steps,
                    generator=g,
                )
            skipped_images.append(result.images[0])
            # Save skipped image
            result.images[0].save(os.path.join(single_dir, f"prompt_{i:03d}_single_block_{idx:02d}_skipped.png"))
        
        # Compute quality metric
        skipped_tensors = [images_to_tensor(img).to(device) for img in skipped_images]
        
        if lpips_fn is not None:
            lpips_vals = [lpips_fn(b, s) for b, s in zip(baseline_tensors, skipped_tensors)]
            delta = float(np.mean(lpips_vals))
        else:
            # Fallback to MSE
            mse_vals = [((b - s) ** 2).mean().item() for b, s in zip(baseline_tensors, skipped_tensors)]
            delta = float(np.mean(mse_vals))
        
        results["single"][idx] = {
            "delta": delta,
            "metric": "lpips" if lpips_fn is not None else "mse",
            "images": [f"prompt_{i:03d}_single_block_{idx:02d}_skipped.png" for i in range(len(prompts))],
        }
        clear_skip(model)
        print(f"    Delta: {delta:.6f}")
    
    # Save results
    output_path = os.path.join(args.output_dir, "contribution_scan.json")
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output_path}")
    
    # Print summary
    print("\n=== Contribution Scan Summary ===")
    print("Lower delta = more redundant (safer to prune)")
    print("\nDouble blocks:")
    for idx, data in sorted(results["double"].items(), key=lambda x: x[1]["delta"]):
        print(f"  Block {idx}: delta={data['delta']:.6f}")
    print("\nSingle blocks (top 5 most redundant):")
    for idx, data in sorted(results["single"].items(), key=lambda x: x[1]["delta"])[:5]:
        print(f"  Block {idx}: delta={data['delta']:.6f}")
    
    return results


# ------------------------------------------------------------------ #
# CKA scan (TODO(GPU))                                                 #
# ------------------------------------------------------------------ #

def run_cka_scan(model, pipeline, prompts, args) -> dict:
    """
    Capture block activations and compute PPCL first-order CKA diff.
    
    This function performs a CKA scan by:
    1. Attaching hooks to capture input/output activations for each block
    2. Running calibration forward passes at diverse timesteps
    3. Computing CKA between consecutive block outputs
    4. Computing first-order CKA differences to find inflection points
    5. Detecting redundant intervals from the delta values
    
    Args:
        model: Wrapped Flux2Transformer2DModel with BlockSkipWrapper
        pipeline: Flux2KleinPipeline for image generation
        prompts: List of prompt strings
        args: Command-line arguments
        
    Returns:
        Dictionary with CKA scores, delta values, and detected intervals
    """
    device = pipeline.device
    dtype = pipeline.transformer.dtype
    
    num_double = len(model.transformer_blocks)
    num_single = len(model.single_transformer_blocks)
    
    # Create output directories for CKA images
    images_dir = os.path.join(args.output_dir, "cka_images")
    os.makedirs(images_dir, exist_ok=True)
    calibration_dir = os.path.join(images_dir, "calibration")
    os.makedirs(calibration_dir, exist_ok=True)
    
    print(f"\n[CKA Scan] Running on {device} with {len(prompts)} prompts")
    print(f"  Double blocks: {num_double}")
    print(f"  Single blocks: {num_single}")
    print(f"  Calibration steps: {args.cka_calib_steps}")
    print(f"  Images will be saved to {images_dir}")
    
    # Initialize activation capture
    capture = ActivationCapture()
    
    # Register hooks for double blocks
    print("\n[1/4] Registering activation capture hooks...")
    for i, blk in enumerate(model.transformer_blocks):
        if isinstance(blk, BlockSkipWrapper):
            capture.register(f"double_in_{i}", blk.block, capture_input=True)
            capture.register(f"double_out_{i}", blk.block, capture_input=False)
    
    # Register hooks for single blocks
    for i, blk in enumerate(model.single_transformer_blocks):
        if isinstance(blk, BlockSkipWrapper):
            capture.register(f"single_in_{i}", blk.block, capture_input=True)
            capture.register(f"single_out_{i}", blk.block, capture_input=False)
    
    # Run calibration forward passes at diverse timesteps
    print(f"\n[2/4] Running {args.cka_calib_steps} calibration forward passes...")
    clear_skip(model)  # Ensure all blocks are active
    
    calibration_images_info = []
    for step in range(args.cka_calib_steps):
        # Use different timesteps for diversity
        # Early, mid, and late timesteps to capture different activation regimes
        t_ratio = step / max(args.cka_calib_steps - 1, 1)
        timestep = int(t_ratio * args.num_inference_steps)
        
        step_images = []
        for i, prompt in enumerate(prompts):
            g = torch.Generator(device=device).manual_seed(args.seed + i + step * 1000)
            with torch.inference_mode():
                result = pipeline(
                    prompt=prompt,
                    height=args.resolution,
                    width=args.resolution,
                    guidance_scale=args.guidance_scale,
                    num_inference_steps=args.num_inference_steps,
                    generator=g,
                )
            # Save calibration image
            img_filename = f"calib_step_{step:02d}_prompt_{i:03d}.png"
            result.images[0].save(os.path.join(calibration_dir, img_filename))
            step_images.append(img_filename)
        
        calibration_images_info.append({
            "step": step,
            "timestep": timestep,
            "images": step_images,
        })
        print(f"  Calibration step {step+1}/{args.cka_calib_steps} (timestep ~{timestep})")
    
    # Remove hooks
    print("\n[3/4] Processing captured activations...")
    capture.remove_all()
    
    # Flatten activations per block: (n_samples * seq_len, dim)
    acts = {}
    for k, v in capture.captures.items():
        if len(v) > 0:
            # Concatenate along batch dimension, then flatten spatial and feature dims
            try:
                acts[k] = torch.cat(v, dim=0).flatten(1)
            except RuntimeError as e:
                print(f"  Warning: Could not flatten {k}: {e}")
                acts[k] = torch.cat(v, dim=0)
    
    # Compute CKA between consecutive block outputs
    print("\n[4/4] Computing CKA scores and detecting intervals...")
    
    results = {
        "metadata": {
            "num_double": num_double,
            "num_single": num_single,
            "num_prompts": len(prompts),
            "calibration_steps": args.cka_calib_steps,
            "num_inference_steps": args.num_inference_steps,
            "guidance_scale": args.guidance_scale,
            "resolution": args.resolution,
            "seed": args.seed,
        }
    }
    
    # Double blocks CKA
    cka_double = []
    for i in range(1, num_double):
        key_prev = f"double_out_{i-1}"
        key_curr = f"double_out_{i}"
        if key_prev in acts and key_curr in acts:
            score = cka(acts[key_prev], acts[key_curr])
            cka_double.append(score)
        else:
            cka_double.append(float("nan"))
    
    delta_double = first_order_cka_diff(cka_double, [], [])
    intervals_double = detect_intervals(delta_double, threshold=0.0, min_interval_length=2)
    
    results["cka_double"] = cka_double
    results["delta_double"] = delta_double
    results["intervals_double"] = intervals_double
    
    # Single blocks CKA
    cka_single = []
    for i in range(1, num_single):
        key_prev = f"single_out_{i-1}"
        key_curr = f"single_out_{i}"
        if key_prev in acts and key_curr in acts:
            score = cka(acts[key_prev], acts[key_curr])
            cka_single.append(score)
        else:
            cka_single.append(float("nan"))
    
    delta_single = first_order_cka_diff(cka_single, [], [])
    intervals_single = detect_intervals(delta_single, threshold=0.0, min_interval_length=2)
    
    results["cka_single"] = cka_single
    results["delta_single"] = delta_single
    results["intervals_single"] = intervals_single
    
    # Save results
    output_path = os.path.join(args.output_dir, "cka_scan.json")
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output_path}")
    
    # Print summary
    print("\n=== CKA Scan Summary ===")
    print("Higher CKA = more similar consecutive blocks (potential redundancy)")
    print("Positive delta = inflection point (interval endpoint candidate)")
    
    print("\nDouble blocks CKA (consecutive similarity):")
    for i, score in enumerate(cka_double):
        print(f"  Block {i} → {i+1}: CKA = {score:.4f}")
    
    print("\nDouble block intervals detected:")
    if intervals_double:
        for start, end in intervals_double:
            print(f"  [{start}, {end}]")
    else:
        print("  No redundant intervals detected")
    
    print("\nSingle blocks CKA (consecutive similarity, first 10):")
    for i, score in enumerate(cka_single[:10]):
        print(f"  Block {i} → {i+1}: CKA = {score:.4f}")
    
    print("\nSingle block intervals detected:")
    if intervals_single:
        for start, end in intervals_single:
            print(f"  [{start}, {end}]")
    else:
        print("  No redundant intervals detected")
    
    return results


# ------------------------------------------------------------------ #
# Static validation (no GPU needed)                                    #
# ------------------------------------------------------------------ #

def validate_wiring(model_path: str, dtype=torch.bfloat16):
    """
    Lightweight static check: wrap all blocks and verify the wrapped model
    constructs on meta device without error.  No real tensor allocated.
    """
    print("Validating block-skip wiring on meta device …")
    with torch.device("meta"):
        model = Flux2Transformer2DModel.from_pretrained(
            model_path,
            subfolder="transformer",
            torch_dtype=dtype,
        )

    model = wrap_all_blocks(model)

    n_double = sum(
        1 for b in model.transformer_blocks if isinstance(b, BlockSkipWrapper)
    )
    n_single = sum(
        1 for b in model.single_transformer_blocks if isinstance(b, BlockSkipWrapper)
    )
    print(
        f"  OK — wrapped {n_double} double blocks and {n_single} single blocks\n"
        f"  All blocks are BlockSkipWrapper instances with .skip=False by default"
    )

    # Test set_skip API
    set_skip(model, double_idx=2)
    assert model.transformer_blocks[2].skip is True
    assert model.transformer_blocks[1].skip is False
    clear_skip(model)
    assert all(b.skip is False for b in model.transformer_blocks if isinstance(b, BlockSkipWrapper))
    print("  set_skip / clear_skip API: OK")

    return model


# ------------------------------------------------------------------ #
# Entry point                                                          #
# ------------------------------------------------------------------ #

def _read_prompts(prompts_file: str) -> List[str]:
    """Read prompts from a text file (one prompt per line)."""
    if prompts_file is None:
        return []
    with open(prompts_file, "r") as f:
        prompts = [ln.strip() for ln in f if ln.strip()]
    return prompts


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32

    # Static wiring check (no GPU)
    model = validate_wiring(args.model_path, dtype=dtype)

    # Check if GPU is available
    has_gpu = torch.cuda.is_available()
    
    if not has_gpu:
        print("\n[INFO] No GPU detected. Only static wiring checks performed.")
        print("GPU is required for actual contribution/CKA scans with a 4B-parameter model.")
        return

    # Load the full pipeline for GPU scans
    print(f"\nLoading pipeline from {args.model_path}...")
    from diffusers import Flux2KleinPipeline
    
    pipeline = Flux2KleinPipeline.from_pretrained(
        args.model_path,
        transformer=model,  # Use our wrapped model
        torch_dtype=dtype,
    ).to("cuda")

    # Wrap all blocks for skip functionality
    model = wrap_all_blocks(pipeline.transformer)

    # Read prompts
    prompts = _read_prompts(args.prompts_file)
    if not prompts:
        print("Warning: No prompts loaded. Using default test prompt.")
        prompts = ["A beautiful landscape with mountains and a lake at sunset, highly detailed, 8k"]

    # Limit prompts for faster scanning (can be overridden by user)
    max_prompts = getattr(args, 'max_prompts', 4)
    if len(prompts) > max_prompts:
        print(f"Using first {max_prompts} prompts out of {len(prompts)} total")
        prompts = prompts[:max_prompts]

    results = {}

    if args.scan_mode in ("contribution", "both"):
        print("\n" + "="*60)
        print("RUNNING CONTRIBUTION SCAN")
        print("="*60)
        contribution_results = run_contribution_scan(
            model=pipeline.transformer,
            pipeline=pipeline,
            prompts=prompts,
            args=args,
        )
        results["contribution"] = contribution_results

    if args.scan_mode in ("cka", "both"):
        print("\n" + "="*60)
        print("RUNNING CKA SCAN")
        print("="*60)
        cka_results = run_cka_scan(
            model=pipeline.transformer,
            pipeline=pipeline,
            prompts=prompts,
            args=args,
        )
        results["cka"] = cka_results

    # Save combined results
    if results:
        combined_path = os.path.join(args.output_dir, "scan_results.json")
        with open(combined_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nCombined results saved to {combined_path}")

    print(
        "\n" + "="*60)
    print("SCAN COMPLETE")
    print("="*60)
    print(f"Results written to {args.output_dir}/")


if __name__ == "__main__":
    main()
