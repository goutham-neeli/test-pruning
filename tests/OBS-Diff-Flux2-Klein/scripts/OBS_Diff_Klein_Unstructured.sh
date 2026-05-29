#!/usr/bin/env bash
# Unstructured (magnitude) pruning of Flux2-Klein double-stream + single-stream blocks.
# Adjust --sparsity_ratio, --num_samples, and --save_model before running.

python main.py \
    --model_path  /home/sr5/n.goutham/hf_hub_models/FLUX.2-klein-4B \
    --prune_method OBS-Diff \
    --seed 42 \
    --sparsity_ratio 0.5 \
    --sparsity_type unstructured \
    --timestep_weight_strategy log_decrease \
    --timestep_min_weight 0.8 \
    --timestep_max_weight 1.2 \
    --dataset journeydb \
    --num_samples 1000 \
    --num_inference_steps 4 \
    --batch_size 16 \
    --height 1024 \
    --width 1024 \
    --guidance_scale 1.0 \
    --num_pruned_groups 4 \
    --prune_single_blocks \
    --num_pruned_groups_single 10 \
    --head_dim 128 \
    --demo_evaluate \
    --demo_dir OBS_Diff_Klein_Unstructured_b16_4_10_1000.png \
    --save_model ./output/klein_unstructured_50pct_b16_4_10_1000
