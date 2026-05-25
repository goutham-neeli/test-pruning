#!/usr/bin/env bash
# Structured (head / FFN-neuron) pruning of Flux2-Klein double-stream blocks.
# Klein has 5 double-stream blocks; structured pruning excludes the last one by convention,
# so maxlayer defaults to 4 (num_layers - 1). Single-stream structured pruning is not
# implemented (fused projection layers); use OBS_Diff_Klein_Unstructured.sh for those.

python main.py \
    --model_path  /home/gtm/2026/hf_hub_models/FLUX.2-klein-base-4B \
    --prune_method OBS-Diff-Structured \
    --seed 42 \
    --sparsity_ratio 0.20 \
    --sparsity_type structured \
    --timestep_weight_strategy log_decrease \
    --timestep_min_weight 0.8 \
    --timestep_max_weight 1.2 \
    --minlayer 0 \
    --maxlayer 5 \
    --dataset journeydb \
    --num_samples 100 \
    --num_inference_steps 25 \
    --batch_size 1 \
    --height 512 \
    --width 512 \
    --guidance_scale 4.0 \
    --num_pruned_groups 4 \
    --head_dim 128 \
    --demo_evaluate \
    --demo_dir OBS_Diff_Klein_Structured.png \
    --save_model ./output/klein_structured_20pct
