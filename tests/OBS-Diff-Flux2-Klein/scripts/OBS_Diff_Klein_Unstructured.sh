#!/usr/bin/env bash
# Unstructured (magnitude) pruning of Flux2-Klein double-stream + single-stream blocks.
# Adjust --sparsity_ratio, --num_samples, and --save_model before running.

python main.py \
    --model_path  /home/gtm/2026/hf_hub_models/FLUX.2-klein-base-4B \
    --prune_method OBS-Diff \
    --seed 42 \
    --sparsity_ratio 0.5 \
    --sparsity_type unstructured \
    --timestep_weight_strategy log_decrease \
    --timestep_min_weight 0.8 \
    --timestep_max_weight 1.2 \
    --dataset journeydb \
    --num_samples 100 \
    --num_inference_steps 25 \
    --batch_size 1 \
    --height 512 \
    --width 512 \
    --guidance_scale 4.0 \
    --num_pruned_groups 4 \
    --prune_single_blocks \
    --num_pruned_groups_single 10 \
    --head_dim 128 \
    --demo_evaluate \
    --demo_dir OBS_Diff_Klein_Unstructured.png \
    --save_model ./output/klein_unstructured_50pct
