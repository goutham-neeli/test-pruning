#!/usr/bin/env bash
# ==============================================================================
# PPCL recovery distillation for FLUX.2-Klein-base-4B  (4x H100)
#
# Tuned launch script. The key correctness fixes live in the Python (fp32 student
# master weights + autocast + DDP-routed forward); the hyperparameters below are
# chosen for those fixes. See CHANGES.md for the full rationale.
#
# Usage:
#   bash script/run_distill_flux2_klein.sh
# ==============================================================================
set -euo pipefail

# ---- paths -------------------------------------------------------------------
MODEL_PATH="/home/gtm/2026/hf_hub_models/FLUX.2-klein-base-4B"
DATA_DIR="/path/to/your/700k_image_text_pairs"   # <-- EDIT: dir of .jpg + .desc/.json, or a metadata.jsonl
OUTPUT_DIR="output/distill_flux2_klein_single_6_9"

# ---- pruning plan ------------------------------------------------------------
# Collapse single blocks 6..9 (4 blocks) -> 1 trainable student block.
# Klein has 5 double + 20 single blocks. To prune harder, add more intervals,
# e.g. --single_intervals "[[6,9],[13,16]]"  (keep them sorted & non-overlapping).
DOUBLE_INTERVALS="[]"
SINGLE_INTERVALS="[[6,9]]"

# ---- training ----------------------------------------------------------------
# Global batch = batch_size * num_gpus * grad_accum = 8 * 4 * 1 = 32.
NUM_GPUS=4
BATCH_SIZE=8
GRAD_ACCUM=1
LR=1e-4                      # fp32 masters now make this actually move (was 1e-5)
MAX_STEPS=40000             # ~1.8 epochs over 700k at global batch 32
WARMUP=1000
RES=1024                    # match inference target; teacher runs under no_grad so it fits
EMA_DECAY=0.999             # ~1k-step window: progress shows up in validation quickly

accelerate launch --num_processes=${NUM_GPUS} --mixed_precision=bf16 \
    script/train_distill_flux2_klein.py \
    --model_path "${MODEL_PATH}" \
    --data_dir "${DATA_DIR}" \
    --double_intervals "${DOUBLE_INTERVALS}" \
    --single_intervals "${SINGLE_INTERVALS}" \
    --resolution ${RES} \
    --batch_size ${BATCH_SIZE} \
    --gradient_accumulation_steps ${GRAD_ACCUM} \
    --learning_rate ${LR} \
    --lr_scheduler cosine \
    --lr_warmup_steps ${WARMUP} \
    --max_train_steps ${MAX_STEPS} \
    --max_grad_norm 1.0 \
    --weighting_scheme none \
    --mixed_precision bf16 \
    --dtype bfloat16 \
    --use_ema \
    --ema_decay ${EMA_DECAY} \
    --checkpointing_steps 2000 \
    --checkpoints_total_limit 3 \
    --validation_steps 1000 \
    --validation_resolution 1024 \
    --num_validation_images 1 \
    --validation_prompts \
        "A cat holding a sign that says hello world" \
        "Professional studio product photography of a perfume bottle" \
        "Mountain landscape at sunset, dramatic clouds" \
    --num_workers 8 \
    --seed 42 \
    --output_dir "${OUTPUT_DIR}"

# Notes:
# * gradient_checkpointing is intentionally OFF: only 1-2 small student blocks carry
#   grad and the teacher runs under no_grad, so activation memory is low and OFF is
#   faster. If you OOM (bigger prune / higher res / bigger batch), add
#   --gradient_checkpointing.
# * Watch output/.../validation/step-*/raw/ for live progress and .../ema/ for the
#   smoothed weights that get exported.
# * If resuming a run that was started BEFORE the fp32-master fix, start fresh instead
#   (old optimizer/EMA state is bf16 and not worth migrating).
