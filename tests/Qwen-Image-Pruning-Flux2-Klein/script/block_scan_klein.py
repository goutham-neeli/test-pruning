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
from typing import Callable

import torch
import torch.nn as nn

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
            tensor = inp[0].detach().cpu() if capture_input else (
                out[0].detach().cpu() if isinstance(out, (tuple, list)) else out.detach().cpu()
            )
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


# ------------------------------------------------------------------ #
# Contribution scan (TODO(GPU))                                        #
# ------------------------------------------------------------------ #

def run_contribution_scan(model, pipeline, prompts, args) -> dict:
    """
    TODO(GPU): Skip each block individually and measure quality delta.

    Pseudocode (needs real pipeline execution on GPU):
        baseline_images = pipeline(prompts, ...)
        results = {}
        for block_type in ["double", "single"]:
            n_blocks = num_double if block_type == "double" else num_single
            for idx in range(n_blocks):
                set_skip(model, double_idx=idx if block_type=="double" else None,
                                single_idx=idx if block_type=="single" else None)
                skipped_images = pipeline(prompts, ...)
                delta = quality_metric(baseline_images, skipped_images)  # LPIPS or CLIP-I
                results[f"{block_type}_{idx}"] = delta
                clear_skip(model)
        return results
    """
    raise NotImplementedError(
        "TODO(GPU): contribution_scan requires real forward passes. "
        "Run on GPU: python script/block_scan_klein.py --scan_mode contribution"
    )


# ------------------------------------------------------------------ #
# CKA scan (TODO(GPU))                                                 #
# ------------------------------------------------------------------ #

def run_cka_scan(model, pipeline, prompts, args) -> dict:
    """
    TODO(GPU): Capture block activations and compute PPCL first-order CKA diff.

    Pseudocode:
        capture = ActivationCapture()
        for i, blk in enumerate(model.transformer_blocks):
            capture.register(f"double_in_{i}",  blk.block, capture_input=True)
            capture.register(f"double_out_{i}", blk.block, capture_input=False)
        for i, blk in enumerate(model.single_transformer_blocks):
            capture.register(f"single_in_{i}",  blk.block, capture_input=True)
            capture.register(f"single_out_{i}", blk.block, capture_input=False)

        # Run N calibration forward passes at diverse timesteps
        run_forward_passes(pipeline, prompts, steps=args.cka_calib_steps)

        capture.remove_all()

        # Flatten activations per block: (n_samples * seq_len, dim)
        acts = {k: torch.cat(v, dim=0).flatten(0, 1) for k, v in capture.captures.items()}

        # CKA between consecutive block outputs
        cka_double = [cka(acts[f"double_out_{i-1}"], acts[f"double_out_{i}"])
                      for i in range(1, num_double)]
        delta_double = first_order_cka_diff(cka_double, ...)

        # Identify high-delta inflection points → interval endpoints (Eq. 5)
        intervals_double = detect_intervals(delta_double, threshold=...)
        ...
        return {"cka_double": cka_double, "delta_double": delta_double,
                "intervals_double": intervals_double, ...}
    """
    raise NotImplementedError(
        "TODO(GPU): cka_scan requires real forward passes and activation capture. "
        "Run on GPU: python script/block_scan_klein.py --scan_mode cka"
    )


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

def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32

    # Static wiring check (no GPU)
    model = validate_wiring(args.model_path, dtype=dtype)

    if args.scan_mode in ("contribution", "both"):
        # TODO(GPU): load pipeline and run contribution scan
        print(
            "\nTODO(GPU): To run contribution scan, load the full pipeline and call:\n"
            "  run_contribution_scan(model, pipeline, prompts, args)\n"
            "Command:\n"
            f"  python script/block_scan_klein.py "
            f"--model_path {args.model_path} "
            f"--scan_mode contribution "
            f"--prompts_file {args.prompts_file}"
        )

    if args.scan_mode in ("cka", "both"):
        print(
            "\nTODO(GPU): To run CKA scan, load the full pipeline and call:\n"
            "  run_cka_scan(model, pipeline, prompts, args)\n"
            "Command:\n"
            f"  python script/block_scan_klein.py "
            f"--model_path {args.model_path} "
            f"--scan_mode cka "
            f"--prompts_file {args.prompts_file} "
            f"--cka_calib_steps {args.cka_calib_steps}"
        )

    print(
        "\nStatic checks passed.  GPU scan is required for real redundancy numbers.\n"
        f"Results will be written to {args.output_dir}/"
    )


if __name__ == "__main__":
    main()
