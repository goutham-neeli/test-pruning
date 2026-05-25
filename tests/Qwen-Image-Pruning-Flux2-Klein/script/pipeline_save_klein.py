"""
Assemble and save a pruned FLUX.2-Klein transformer as a drop-in .safetensors.

After depth distillation, each pruned interval [start, end] is replaced by the
single trained student block.  Remaining blocks are renumbered contiguously so
the pruned model loads through the UNCHANGED Flux2Transformer2DModel pipeline
without any code modifications — only a new config.json + .safetensors file.

Usage (example — after distillation training):

    python script/pipeline_save_klein.py \
        --teacher_path /home/gtm/2026/hf_hub_models/FLUX.2-klein-base-4B \
        --distill_checkpoint /path/to/distill_checkpoint.pt \
        --layer_indexs_double "[[1,2],[3,4]]" \
        --layer_indexs_single  "[[4,7],[10,13],[16,19]]" \
        --output_dir  /path/to/pruned-klein-transformer

The output_dir will contain:
    config.json             (updated num_layers / num_single_layers)
    model.safetensors       (pruned, renumbered state-dict)

Drop-in usage (unchanged inference code):
    pipe = Flux2KleinPipeline.from_pretrained(
        "<full_model_path>",
        transformer=Flux2Transformer2DModel.from_pretrained("<output_dir>"),
    )
"""

import argparse
import copy
import json
import os
import sys
import torch

# Allow running from repo root
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC = os.path.join(_ROOT, "src")
_DIFFUSERS = os.path.join(_ROOT, "..", "..", "diffusers", "src")
for _p in [_SRC, _DIFFUSERS]:
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from diffusers.models.transformers.transformer_flux2 import Flux2Transformer2DModel
from src.transformer_flux2klein_depth import Flux2KleinDepthDistillModel


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--teacher_path", required=True,
                   help="Path to full FLUX.2-Klein-base-4B model root")
    p.add_argument("--distill_checkpoint", required=True,
                   help="Path to .pt file saved by save_distill_blocks()")
    p.add_argument("--layer_indexs_double", type=str, default="[]",
                   help='JSON list of [start,end] intervals for double blocks, e.g. "[[1,2],[3,4]]"')
    p.add_argument("--layer_indexs_single", type=str, default="[]",
                   help='JSON list of [start,end] intervals for single blocks, e.g. "[[4,7],[10,13]]"')
    p.add_argument("--output_dir", required=True,
                   help="Directory to write the pruned transformer to")
    p.add_argument("--dtype", default="bfloat16",
                   choices=["float32", "bfloat16", "float16"])
    return p.parse_args()


def build_pruned_state_dict(
    teacher_sd: dict,
    double_student_sd: dict,
    single_student_sd: dict,
    layer_indexs_double: list[list[int]],
    layer_indexs_single: list[list[int]],
    orig_num_double: int,
    orig_num_single: int,
) -> tuple[dict, int, int]:
    """
    Return (pruned_state_dict, new_num_double, new_num_single).

    Rules:
      - Blocks inside an interval [start, end] are removed.
      - The corresponding student block replaces the interval.
      - All resulting blocks are renumbered contiguously from 0.
      - Non-block keys are passed through unchanged.
    """

    # Build sorted sets of blocks to remove (the INTERIOR blocks of each
    # interval — the START block is replaced by the student, END+1..N are
    # kept and renumbered).
    # Strategy: keep a list of (new_index_or_None, source) for each original
    # block, where source is either ("teacher", orig_idx) or ("student", s_idx).

    # ---- double blocks ----
    double_plan = []  # list of ("teacher", orig_idx) | ("student", s_idx)
    skip_double: set[int] = set()
    for si, (start, end) in enumerate(layer_indexs_double):
        for i in range(start, end + 1):
            skip_double.add(i)

    student_double_iter = iter(range(len(layer_indexs_double)))
    next_student_double: dict[int, int] = {start: si for si, (start, _) in enumerate(layer_indexs_double)}

    for i in range(orig_num_double):
        if i in next_student_double:
            double_plan.append(("student_double", next_student_double[i]))
        elif i not in skip_double:
            double_plan.append(("teacher_double", i))
        # interior blocks of interval (start+1 .. end): skipped entirely

    new_num_double = len(double_plan)

    # ---- single blocks ----
    skip_single: set[int] = set()
    for si, (start, end) in enumerate(layer_indexs_single):
        for i in range(start, end + 1):
            skip_single.add(i)

    next_student_single: dict[int, int] = {start: si for si, (start, _) in enumerate(layer_indexs_single)}

    single_plan = []
    for i in range(orig_num_single):
        if i in next_student_single:
            single_plan.append(("student_single", next_student_single[i]))
        elif i not in skip_single:
            single_plan.append(("teacher_single", i))

    new_num_single = len(single_plan)

    print(f"Double blocks: {orig_num_double} → {new_num_double}  (removed {orig_num_double - new_num_double})")
    print(f"Single blocks: {orig_num_single} → {new_num_single}  (removed {orig_num_single - new_num_single})")

    # ---- Build new state dict ----
    new_sd = {}

    # Non-block keys (pass through unchanged)
    block_prefixes = ("transformer_blocks.", "single_transformer_blocks.")
    for k, v in teacher_sd.items():
        if not any(k.startswith(p) for p in block_prefixes):
            new_sd[k] = v

    def _copy_block(src_sd, prefix_in, new_prefix, keys_in_sd):
        """Copy all keys with prefix_in → new_prefix."""
        for k in keys_in_sd:
            if k.startswith(prefix_in):
                suffix = k[len(prefix_in):]
                new_sd[new_prefix + suffix] = src_sd[k]

    # Double blocks
    teacher_double_keys = [k for k in teacher_sd if k.startswith("transformer_blocks.")]
    student_double_keys = list(double_student_sd.keys())

    for new_idx, (src_type, src_idx) in enumerate(double_plan):
        new_prefix = f"transformer_blocks.{new_idx}."
        if src_type == "teacher_double":
            old_prefix = f"transformer_blocks.{src_idx}."
            _copy_block(teacher_sd, old_prefix, new_prefix, teacher_double_keys)
        else:  # student_double
            old_prefix = f"{src_idx}."  # student SD is indexed as 0, 1, ...
            _copy_block(double_student_sd, old_prefix, new_prefix, student_double_keys)

    # Single blocks
    teacher_single_keys = [k for k in teacher_sd if k.startswith("single_transformer_blocks.")]
    student_single_keys = list(single_student_sd.keys())

    for new_idx, (src_type, src_idx) in enumerate(single_plan):
        new_prefix = f"single_transformer_blocks.{new_idx}."
        if src_type == "teacher_single":
            old_prefix = f"single_transformer_blocks.{src_idx}."
            _copy_block(teacher_sd, old_prefix, new_prefix, teacher_single_keys)
        else:  # student_single
            old_prefix = f"{src_idx}."
            _copy_block(single_student_sd, old_prefix, new_prefix, student_single_keys)

    return new_sd, new_num_double, new_num_single


def main():
    args = parse_args()
    layer_indexs_double = json.loads(args.layer_indexs_double)
    layer_indexs_single = json.loads(args.layer_indexs_single)

    dtype_map = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
    dtype = dtype_map[args.dtype]

    os.makedirs(args.output_dir, exist_ok=True)

    # ---- Load teacher config ----
    config_path = os.path.join(args.teacher_path, "transformer", "config.json")
    with open(config_path) as f:
        orig_config = json.load(f)

    orig_num_double = orig_config["num_layers"]        # 5 for Klein-base
    orig_num_single = orig_config["num_single_layers"]  # 20 for Klein-base

    # ---- Load teacher state-dict (CPU, no grad) ----
    print("Loading teacher state-dict …")
    teacher_model = Flux2Transformer2DModel.from_pretrained(
        args.teacher_path,
        subfolder="transformer",
        torch_dtype=dtype,
    )
    teacher_sd = teacher_model.state_dict()
    del teacher_model

    # ---- Load distill checkpoint ----
    print(f"Loading distill checkpoint from {args.distill_checkpoint} …")
    ckpt = torch.load(args.distill_checkpoint, map_location="cpu")
    double_student_sd = ckpt.get("double_distill_blocks", {})
    single_student_sd = ckpt.get("single_distill_blocks", {})

    # ---- Build pruned state-dict ----
    pruned_sd, new_num_double, new_num_single = build_pruned_state_dict(
        teacher_sd=teacher_sd,
        double_student_sd=double_student_sd,
        single_student_sd=single_student_sd,
        layer_indexs_double=layer_indexs_double,
        layer_indexs_single=layer_indexs_single,
        orig_num_double=orig_num_double,
        orig_num_single=orig_num_single,
    )

    # ---- Save config.json ----
    new_config = copy.deepcopy(orig_config)
    new_config["num_layers"] = new_num_double
    new_config["num_single_layers"] = new_num_single

    out_config_path = os.path.join(args.output_dir, "config.json")
    with open(out_config_path, "w") as f:
        json.dump(new_config, f, indent=2)
    print(f"Saved config.json → {out_config_path}")

    # ---- Save .safetensors ----
    try:
        from safetensors.torch import save_file
        out_weights_path = os.path.join(args.output_dir, "model.safetensors")
        # safetensors requires contiguous, CPU tensors
        pruned_sd_contiguous = {k: v.contiguous().cpu() for k, v in pruned_sd.items()}
        save_file(pruned_sd_contiguous, out_weights_path)
        print(f"Saved model.safetensors → {out_weights_path}")
    except ImportError:
        # Fallback: save as .bin (still loadable by from_pretrained)
        out_weights_path = os.path.join(args.output_dir, "diffusion_pytorch_model.bin")
        torch.save({k: v.cpu() for k, v in pruned_sd.items()}, out_weights_path)
        print(f"[WARNING] safetensors not installed; saved as .bin → {out_weights_path}")

    # ---- Round-trip verification (CPU / meta — no GPU needed) ----
    print("\nVerifying round-trip load on CPU …")
    try:
        pruned_model = Flux2Transformer2DModel.from_pretrained(
            args.output_dir,
            torch_dtype=dtype,
        )
        print(
            f"  OK — loaded pruned model: "
            f"{new_num_double} double blocks, {new_num_single} single blocks, "
            f"params={sum(p.numel() for p in pruned_model.parameters()):,}"
        )
        del pruned_model
    except Exception as e:
        print(f"  [ERROR] Round-trip failed: {e}")
        raise

    print("\nDone.  Drop the output_dir into the pipeline as the transformer subfolder.")


if __name__ == "__main__":
    main()
