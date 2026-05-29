#!/usr/bin/env bash
# PPCL depth-distillation launch for FLUX.2-Klein-base-4B.
#
# Depth pruning ONLY (width pruning is out of scope and not wired here).
# Klein-base has 5 double blocks + 20 single blocks; single blocks are the
# primary drop target. The intervals below are CONSERVATIVE PLACEHOLDERS —
# replace them with the contiguous redundant intervals reported by
# script/block_scan_klein.py once the CKA/contribution scan has run on GPU.
#
# TODO(GPU): run block_scan_klein.py first, then set the intervals here.

export CC=gcc
export CXX=g++

TEACHER="/home/sr5/n.goutham/hf_hub_models/FLUX.2-klein-base-4B"

accelerate launch --config_file "/home/sr5/n.goutham/.cache/huggingface/accelerate/default_config.yaml" \
    --num_processes 4 \
    script/train_phase_klein.py \
    --teacher_path "$TEACHER" \
    --layer_indexs_double "[]" \
    --layer_indexs_single "[[4,7],[10,13],[16,19]]" \
    --text_encoder_out_layers "[9,18,27]" \
    --webdataset_base_urls "/home/gtm/2026/data/shutterstock/*.tar" \
    --num_workers 2 \
    --batch_size 2 \
    --resolution 1024 \
    --max_sequence_length 512 \
    --train_split 1.0 \
    --val_split 0.0 \
    --test_split 0.0 \
    --shuffle_train \
    --resample_train \
    --gradient_accumulation_steps 1 \
    --max_train_steps 6000 \
    --learning_rate 1e-4 \
    --lr_scheduler "constant_with_warmup" \
    --lr_warmup_steps 100 \
    --mixed_precision "bf16" \
    --checkpointing_steps 500 \
    --output_dir "output/klein_depth" \
    --max_grad_norm 1.0 \
    --use_8bit_adam \
    --seed 42
