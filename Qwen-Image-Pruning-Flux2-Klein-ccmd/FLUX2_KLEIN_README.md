# PPCL depth pruning for FLUX.2-Klein-base-4B

Adaptation of PPCL (interval-merge depth pruning + recovery distillation) to
`Flux2Transformer2DModel`. Depth-only; width pruning is OUT of scope; the Qwen3-4B
text encoder is untouched. Deliverable: a drop-in pruned `transformer/` dir
(`config.json` + `.safetensors`) for the UNCHANGED `Flux2KleinPipeline`.

## Status (prepared GPU-free; all forwards are TODO(GPU))

Every step below has a `--dry-run-meta` GPU-free check that PASSES via the project
venv `/home/gtm/AI-ML/mmdit_exp/.venv/bin/python3` (torch 2.5.1, diffusers 0.37).
The default `python3` has no torch — **use the venv**. Real numbers need the GPU.

## Architecture (verified against the pipeline + config, not assumed)

- `Flux2Transformer2DModel`, inner_dim 3072. **5** double blocks `transformer_blocks.0..4`,
  **20** single blocks `single_transformer_blocks.0..19`. Single blocks are the primary
  drop target (more numerous, parallel ViT-22B style, run on `cat[txt,img]`).
- Modulation is SHARED/top-level (not per block) → removing blocks is clean; every
  block is pure residual `x = x + gate·f(x)`.
- `guidance_embeds=false` → `guidance=None`; CFG via two forward passes at gs=4, 50 steps,
  `FlowMatchEulerDiscreteScheduler`.

## Files

| File | Role |
|---|---|
| `src/flux2_klein_block_scan.py` | skip-block ctx mgr, linear CKA, first-order change, activation recorder, interval finder |
| `src/transformer_flux2_pruning.py` | `Flux2KleinPruningTransformer` (subclass): `init_distill`, `distill_forward`, `build_pruned_model` |
| `src/dataset_flux2_klein.py` | image+caption dataset (captions REQUIRED) |
| `script/block_scan_flux2_klein.py` | step 1: redundancy scan |
| `script/train_distill_flux2_klein.py` | step 3: recovery distillation |
| `script/export_pruned_flux2_klein.py` | trained students → drop-in pruned transformer |
| `script/benchmark_flux2_klein.py` | step 4: base vs pruned (latency + agreement) |
| `script/checks/check_roundtrip_flux2_klein.py` | drop-in `.safetensors` round-trip check |

## GPU run order (tomorrow)

```bash
PY=/home/gtm/AI-ML/mmdit_exp/.venv/bin/python3
M=/home/gtm/2026/hf_hub_models/FLUX.2-klein-base-4B

# 0. smoke: confirm GPU-free assumptions hold on hardware
$PY script/block_scan_flux2_klein.py --dry-run-meta
$PY script/checks/check_roundtrip_flux2_klein.py --real-config --model_path $M

# 1. block scan -> pick intervals (double vs single split in the JSON)
$PY script/block_scan_flux2_klein.py --model_path $M \
    --prompts script/scan_prompts.txt --device cuda \
    --guidance_scale 4 --num_inference_steps 50 \
    --output output/block_scan/flux2_klein_scan.json

# 2. recovery distillation (set intervals from the scan; single-only example)
$PY script/train_distill_flux2_klein.py --model_path $M \
    --manifest /path/to/shutterstock/metadata.jsonl \
    --double_intervals "[]" --single_intervals "[[3,5],[9,11],[14,16]]" \
    --resolution 1024 --batch_size 1 --learning_rate 1e-5 \
    --max_train_steps 20000 --gradient_checkpointing \
    --output_dir output/distill_flux2_klein
# first verify loss is finite + decreasing on a few steps BEFORE the full run.

# 3. export drop-in pruned transformer
$PY script/export_pruned_flux2_klein.py --model_path $M \
    --distill_ckpt output/distill_flux2_klein/20000/distill_blocks.pt \
    --output_dir output/pruned_transformer

# 4. benchmark (held-out prompts; do NOT train on benchmark_prompts.txt)
$PY script/benchmark_flux2_klein.py --model_path $M \
    --pruned_transformer output/pruned_transformer \
    --prompts script/benchmark_prompts.txt --device cuda \
    --guidance_scale 4 --num_inference_steps 50 --save_images \
    --output output/benchmark/flux2_klein_bench.json
```

To use the pruned model with stock inference: copy `output/pruned_transformer/*`
over `$M/transformer/` (or point the pipeline's transformer at that folder). The
pipeline code is unchanged.

## Notes / things to confirm on GPU

- Block-scan contribution pass is ~25× a generation per prompt (skip each of 25 blocks).
  Fine for a few dozen prompts; estimate GPU-hours before a larger sweep.
- `train_distill`'s flow-match timestep/sigma sampling mirrors PPCL `train_phase.py`;
  verify loss is finite + decreasing on a handful of steps first.
- Captions are required for distillation; if the Shutterstock subset lacks them, run a
  captioner (the dataset raises rather than training on empty prompts).
- LPIPS in the benchmark is optional (used if `pip install lpips`).
