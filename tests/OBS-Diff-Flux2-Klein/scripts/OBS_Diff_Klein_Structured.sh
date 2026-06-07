#!/usr/bin/env bash
# Structured (head / FFN-neuron) pruning of Flux2-Klein double-stream blocks.
# Klein has 5 double-stream blocks; by convention structured pruning excludes the FIRST
# (block 0) and LAST (block 4) blocks. With --minlayer 1 --maxlayer 5 it prunes blocks
# 1,2,3 (maxlayer is auto-reduced to 4). Single-stream structured pruning is not
# implemented (fused projection layers); use OBS_Diff_Klein_Unstructured.sh for those.

python main.py \
    --model_path  /home/sr5/n.goutham/hf_hub_models/FLUX.2-klein-4B \
    --prune_method OBS-Diff-Structured \
    --seed 42 \
    --sparsity_ratio 0.20 \
    --sparsity_type structured \
    --timestep_weight_strategy log_decrease \
    --timestep_min_weight 0.8 \
    --timestep_max_weight 1.2 \
    --minlayer 1 \
    --maxlayer 5 \
    --dataset journeydb \
    --num_samples 100 \
    --num_inference_steps 4 \
    --batch_size 1 \
    --height 1024 \
    --width 1024 \
    --guidance_scale 1.0 \
    --num_pruned_groups 4 \
    --num_pruned_groups_single 10 \
    --head_dim 128 \
    --demo_evaluate \
    --demo_dir OBS_Diff_Klein_Structured_distilled_b1_4_10_200.png \
    --save_model ./output/klein_structured_20pct_distilled_b1_4_10_200
