import sys
import argparse
import os
import numpy as np
import torch

# Custom diffusers build that includes Flux2KleinPipeline
sys.path.insert(0, '/home/gtm/2026/mmdit_pruning/diffusers/src')
from diffusers import Flux2KleinPipeline

from lib.prune import (
    prune_OBS_Diff,
    prune_OBS_Diff_Structured,
    check_sparsity,
    check_size,
)


# ---------------------------------------------------------------------------
# Target module name constants
# ---------------------------------------------------------------------------

# Double-stream (Flux2TransformerBlock) — pipe.transformer.transformer_blocks
# Unstructured / N:M: all linear projections in each block
DOUBLE_STREAM_MODULES_UNSTRUCTURED = [
    "attn.to_q",
    "attn.to_k",
    "attn.to_v",
    "attn.to_out.0",           # first element of the to_out ModuleList
    "attn.add_q_proj",
    "attn.add_k_proj",
    "attn.add_v_proj",
    "attn.to_add_out",
    "ff.linear_in",            # SwiGLU gate+up fused  (out = 2 × inner_dim = 18432)
    "ff.linear_out",           # down projection        (in  =     inner_dim =  9216)
    "ff_context.linear_in",
    "ff_context.linear_out",
]

# Double-stream structured: FFN down-projections + joint attention output
DOUBLE_STREAM_MODULES_STRUCTURED = [
    "ff.linear_out",
    "ff_context.linear_out",
    "attn.to_out.0",
]

# Single-stream (Flux2SingleTransformerBlock) — pipe.transformer.single_transformer_blocks
# Fused layers; only unstructured / N:M pruning is supported here
SINGLE_STREAM_MODULES_UNSTRUCTURED = [
    "attn.to_qkv_mlp_proj",   # Linear(3072, 27648) — QKV + MLP-in fused
    "attn.to_out",             # Linear(12288, 3072) — attn-out + MLP-out fused
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_timestep_weight(strategy, min_w, max_w, n_steps):
    """Return a numpy array of shape [n_steps]."""
    if strategy == "uniform":
        return np.ones(n_steps)
    if strategy == "linear_increase":
        return np.linspace(min_w, max_w, n_steps)
    if strategy == "linear_decrease":
        return np.linspace(max_w, min_w, n_steps)
    space = np.arange(n_steps)
    log_w = min_w + (max_w - min_w) / np.log(n_steps) * np.log(1 + space)
    if strategy == "log_increase":
        return log_w
    # log_decrease: highest weight at step 0 (early = most important)
    return log_w[::-1]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str,
                        default="/home/gtm/2026/hf_hub_models/FLUX.2-klein-base-4B")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sparsity_ratio", type=float, default=0)
    parser.add_argument("--sparsity_type", type=str,
                        choices=["unstructured", "4:8", "2:4", "structured"])
    parser.add_argument("--prune_method", type=str,
                        choices=["OBS-Diff", "OBS-Diff-Structured"])
    parser.add_argument("--save_model", type=str, default=None)
    parser.add_argument("--dataset", type=str, default="journeydb",
                        choices=["journeydb", "gcc3m"])
    parser.add_argument("--num_samples", type=int, default=100,
                        help="Calibration prompt count. 100 saturates quality (paper ablation).")
    parser.add_argument("--minlayer", type=int, default=None,
                        help="First double-stream block to prune (inclusive, 0-indexed).")
    parser.add_argument("--maxlayer", type=int, default=None,
                        help="Double-stream block upper bound (exclusive).")
    parser.add_argument("--prune_single_blocks", action="store_true",
                        help="Also prune single-stream blocks (unstructured/N:M only).")
    parser.add_argument("--demo_evaluate", action="store_true")
    parser.add_argument("--demo_dir", type=str, default="eval_output.png")
    parser.add_argument("--num_pruned_groups", type=int, default=4,
                        help="Module packages for double-stream blocks.")
    parser.add_argument("--num_pruned_groups_single", type=int, default=10,
                        help="Module packages for single-stream blocks. "
                             "Each attn.to_out Hessian is ~604 MB; use >=10 to stay safe.")
    parser.add_argument("--timestep_weight_strategy", type=str, default="log_decrease",
                        choices=["uniform", "linear_increase", "linear_decrease",
                                 "log_increase", "log_decrease"])
    parser.add_argument("--timestep_min_weight", type=float, default=0.8)
    parser.add_argument("--timestep_max_weight", type=float, default=1.2)
    parser.add_argument("--num_inference_steps", type=int, default=25)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--guidance_scale", type=float, default=4.0)
    parser.add_argument("--no_compensate", action="store_true")
    parser.add_argument("--percdamp", type=float, default=0.01)
    # Klein has attention_head_dim=128 (not 64 like SD3).
    # This is used in structured head pruning to identify head boundaries.
    parser.add_argument("--head_dim", type=int, default=128,
                        help="Must match transformer.config.attention_head_dim.")

    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.random.manual_seed(args.seed)

    # N:M sparsity
    prune_n, prune_m = 0, 0
    if args.sparsity_type not in (None, "unstructured", "structured"):
        assert args.sparsity_ratio == 0.5, "sparsity_ratio must be 0.5 for N:M"
        prune_n, prune_m = map(int, args.sparsity_type.split(":"))

    device = torch.device("cuda:0")

    # ------------------------------------------------------------------
    # Load model  (Flux2-Klein uses bfloat16, not float16)
    # ------------------------------------------------------------------
    print(f"Loading {args.model_path} ...")
    pipe = Flux2KleinPipeline.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
    ).to("cuda")
    pipe.transformer.eval()

    num_double = pipe.transformer.config.num_layers         # 5
    num_single = pipe.transformer.config.num_single_layers  # 20

    # ------------------------------------------------------------------
    # Double-stream layer range
    # ------------------------------------------------------------------
    min_d = max(args.minlayer, 0) if args.minlayer is not None else 0
    max_d = min(args.maxlayer, num_double) if args.maxlayer is not None else num_double
    # Structured: exclude FIRST and LAST block by convention (paper Tables 4, 9).
    # First block is the most sensitive; only override the default if the user
    # explicitly passed --minlayer.
    if args.sparsity_type == "structured":
        if args.minlayer is None:
            min_d = max(min_d, 1)            # exclude first block
        if max_d == num_double:
            max_d = num_double - 1           # exclude last block
    args.minlayer, args.maxlayer = min_d, max_d
    print(f"Double-stream: pruning blocks [{min_d}, {max_d})  "
          f"(model has {num_double} double + {num_single} single)")

    # ------------------------------------------------------------------
    # Target modules
    # ------------------------------------------------------------------
    if args.sparsity_type == "structured":
        target_modules_double = DOUBLE_STREAM_MODULES_STRUCTURED
    else:
        target_modules_double = DOUBLE_STREAM_MODULES_UNSTRUCTURED

    # ------------------------------------------------------------------
    # Timestep weight array
    # ------------------------------------------------------------------
    timestep_weight = _build_timestep_weight(
        args.timestep_weight_strategy,
        args.timestep_min_weight,
        args.timestep_max_weight,
        args.num_inference_steps,
    )
    print(f"Timestep weights [{args.timestep_weight_strategy}] "
          f"step-0={timestep_weight[0]:.3f} ... step-last={timestep_weight[-1]:.3f}")

    # ------------------------------------------------------------------
    # Pruning
    # ------------------------------------------------------------------
    if args.sparsity_ratio != 0:

        if args.prune_method == "OBS-Diff":
            # Double-stream blocks
            print("\n=== Pruning double-stream transformer_blocks ===")
            prune_OBS_Diff(
                args, pipe, target_modules_double, device,
                prune_n=prune_n, prune_m=prune_m,
                timestep_weight=timestep_weight,
                block_list=pipe.transformer.transformer_blocks,
            )

            # Single-stream blocks (unstructured / N:M only)
            if args.prune_single_blocks:
                print("\n=== Pruning single-stream single_transformer_blocks ===")
                _saved_groups = args.num_pruned_groups
                _saved_min, _saved_max = args.minlayer, args.maxlayer
                args.num_pruned_groups = args.num_pruned_groups_single
                args.minlayer, args.maxlayer = 0, num_single
                prune_OBS_Diff(
                    args, pipe, SINGLE_STREAM_MODULES_UNSTRUCTURED, device,
                    prune_n=prune_n, prune_m=prune_m,
                    timestep_weight=timestep_weight,
                    block_list=pipe.transformer.single_transformer_blocks,
                )
                args.num_pruned_groups = _saved_groups
                args.minlayer, args.maxlayer = _saved_min, _saved_max

        elif args.prune_method == "OBS-Diff-Structured":
            print("\n=== Structured pruning of double-stream transformer_blocks ===")
            prune_OBS_Diff_Structured(
                args, pipe, target_modules_double, device,
                timestep_weight=timestep_weight,
                block_list=pipe.transformer.transformer_blocks,
            )
            if args.prune_single_blocks:
                print("NOTE: structured pruning of fused single-stream blocks is not "
                      "implemented. Run again with --prune_method OBS-Diff for them.")

    # ------------------------------------------------------------------
    # Sparsity check
    # ------------------------------------------------------------------
    all_targets = list(target_modules_double)
    if args.prune_single_blocks and args.sparsity_type != "structured":
        all_targets += SINGLE_STREAM_MODULES_UNSTRUCTURED

    if args.sparsity_type != "structured":
        ratio = check_sparsity(pipe.transformer, all_targets)
        print(f"Sparsity sanity check: {ratio:.4f}%")
    else:
        check_size(pipe.transformer, list(target_modules_double))

    # ------------------------------------------------------------------
    # Demo image
    # ------------------------------------------------------------------
    if args.demo_evaluate:
        os.makedirs("./eval_output", exist_ok=True)
        img = pipe(
            prompt="A cat holding a sign that says hello world",
            height=1024, width=1024,
            num_inference_steps=4, guidance_scale=1.0,
            generator=torch.Generator("cuda").manual_seed(0),
        ).images[0]
        img.save(f"./eval_output/{args.demo_dir}")
        print(f"Demo image saved to ./eval_output/{args.demo_dir}")

    # ------------------------------------------------------------------
    # Save pruned transformer (original diffusers transformer-folder format)
    # ------------------------------------------------------------------
    if args.save_model:
        export_pruned_transformer(pipe, args)


def export_pruned_transformer(pipe, args):
    """Write the pruned transformer in the SAME layout as the original
    `<model>/transformer/` folder so it is a drop-in:

        <save_model>/diffusion_pytorch_model.safetensors   (bf16, metadata {"format":"pt"})
        <save_model>/config.json                            (copied from the source transformer)
        <save_model>/prune_dims.json                        (ONLY for structured; per-block dims)

    Unstructured / N:M  -> shapes unchanged -> true drop-in (config.json identical).
    Structured          -> shapes change    -> reload with lib/load_pruned.py
                           (it reads prune_dims.json to rebuild the model first).
    """
    import json
    import shutil
    from safetensors.torch import save_file

    os.makedirs(args.save_model, exist_ok=True)

    # 1. weights -> contiguous bf16 state dict (same keys as the original 169-tensor file)
    sd = {k: v.detach().contiguous().to(torch.bfloat16)
          for k, v in pipe.transformer.state_dict().items()}
    weights_path = os.path.join(args.save_model, "diffusion_pytorch_model.safetensors")
    save_file(sd, weights_path, metadata={"format": "pt"})

    # 2. config.json — copy the source transformer config verbatim
    src_cfg = os.path.join(args.model_path, "transformer", "config.json")
    if os.path.exists(src_cfg):
        shutil.copy(src_cfg, os.path.join(args.save_model, "config.json"))
    else:
        print(f"WARNING: source config not found at {src_cfg}; "
              f"copy a transformer/config.json into {args.save_model} manually.")

    # 3. structured -> record per-block pruned dimensions for the loader
    if args.sparsity_type == "structured":
        prune_dims = {
            "double": [
                {"attn_heads": int(b.attn.heads),
                 "ff_inner": int(b.ff.linear_out.in_features),
                 "ff_ctx_inner": int(b.ff_context.linear_out.in_features)}
                for b in pipe.transformer.transformer_blocks
            ],
            "single": [
                {"attn_heads": int(b.attn.heads),
                 "attn_inner": int(b.attn.inner_dim),
                 "mlp_hidden": int(b.attn.mlp_hidden_dim)}
                for b in pipe.transformer.single_transformer_blocks
            ],
        }
        with open(os.path.join(args.save_model, "prune_dims.json"), "w") as f:
            json.dump(prune_dims, f, indent=2)
        print(f"Wrote per-block dims to {args.save_model}/prune_dims.json")

    print(f"Pruned transformer exported (original format) to {args.save_model}/")
    print(f"  -> {weights_path}")
    if args.sparsity_type != "structured":
        print("  Unstructured/N:M: drop-in. Copy these files over the original "
              "model's transformer/ folder, or load with lib/load_pruned.py.")
    else:
        print("  Structured: reload via lib/load_pruned.load_pruned_transformer().")


if __name__ == "__main__":
    main()
