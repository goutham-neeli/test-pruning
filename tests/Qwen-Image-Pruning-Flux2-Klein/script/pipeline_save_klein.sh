#!/usr/bin/env bash
# Merge trained student blocks into a drop-in pruned FLUX.2-Klein transformer.
#
# Produces <output_dir>/{config.json, model.safetensors} that loads through the
# UNCHANGED Flux2Transformer2DModel — the benchmark uses the same inference code
# as the base model, swapping only the transformer subfolder.
#
# The intervals MUST match those used during training (train_phase_klein.sh).

TEACHER="/home/gtm/2026/hf_hub_models/FLUX.2-klein-base-4B"

python script/pipeline_save_klein.py \
    --teacher_path "$TEACHER" \
    --distill_checkpoint "output/klein_depth/final/distill_blocks.pt" \
    --layer_indexs_double "[]" \
    --layer_indexs_single "[[4,7],[10,13],[16,19]]" \
    --output_dir "output/klein_pruned/transformer" \
    --dtype bfloat16
