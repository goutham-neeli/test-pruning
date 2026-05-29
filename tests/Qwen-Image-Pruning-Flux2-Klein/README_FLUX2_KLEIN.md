# PPCL Depth Pruning for FLUX.2-Klein-base-4B

This is an adaptation of [Qwen-Image-Pruning](https://github.com/OPPO-Mente-Lab/Qwen-Image-Pruning)
(PPCL — Pluggable Pruning with Contiguous Layer Distillation) to **depth-prune
the FLUX.2-Klein-base-4B diffusion transformer**.

The goal is a smaller/faster transformer that remains a **drop-in
`.safetensors`** for the *unchanged* `Flux2KleinPipeline` — only the transformer
weights + `config.json` change; the inference code is identical to the base
model.

> **Scope:** depth pruning (whole-block removal) + recovery distillation ONLY.
> Width pruning is intentionally NOT wired up. The Qwen3-4B text encoder and the
> VAE are never touched.

---

## Architecture facts (FLUX.2-Klein-base-4B)

Derived from `transformer/config.json` and the pipeline code — **not** from the
Qwen-Image assumptions:

| Property | Value |
|---|---|
| Double-stream blocks (`transformer_blocks`) | **5** |
| Single-stream blocks (`single_transformer_blocks`) | **20** |
| `inner_dim` | 3072 (24 heads × 128 head_dim) |
| `joint_attention_dim` | 7680 (Qwen3 hidden states at layers 9,18,27 stacked) |
| Modulation | **Shared per forward pass**, not per-block |
| `guidance_embeds` | `False` → `guidance=None` always |
| Text encoder | `Qwen3ForCausalLM` (+ `Qwen2TokenizerFast`, chat template) |
| VAE | `AutoencoderKLFlux2` (BN-stat latent normalization) |
| Scheduler | `FlowMatchEulerDiscreteScheduler`, `shift=3.0`, dynamic shifting |

### Why this architecture makes depth pruning clean

In Qwen-Image, AdaLN modulation is *per-block*. In FLUX.2-Klein, modulation is
computed **once** in the forward pass (`double_stream_modulation_img/_txt`,
`single_stream_modulation`) and passed to **all** blocks. So removing a block is
just: drop it from the `ModuleList`, renumber the rest contiguously, update
`num_layers` / `num_single_layers` in `config.json`. No per-block modulation
parameters to carry — the pruned state-dict reloads through the unchanged model
class.

---

## What changed vs. the Qwen-Image version

| Qwen-Image | FLUX.2-Klein | New file |
|---|---|---|
| `src/transformer_qwenimage_attn.py` | `src/transformer_flux2klein_depth.py` | depth-distill model |
| `src/custom_dataset_qwen.py` | `src/custom_dataset_flux2klein.py` | data loader |
| `script/train_phase.py` | `script/train_phase_klein.py` | depth distillation training |
| `script/pipeline_save.py` | `script/pipeline_save_klein.py` | merge → drop-in `.safetensors` |
| — | `script/block_scan_klein.py` | redundancy scan (new) |

Key adaptations:
- **Dual block streams.** `init_distill(layer_indexs_double, layer_indexs_single)`
  builds one student per interval over each of `transformer_blocks` and
  `single_transformer_blocks`. `distill_forward` runs double blocks, concatenates
  text+image, then single blocks — matching the base `forward`.
- **Text encoding.** Replaced Qwen2.5-VL (+ 34-token strip) with
  `Qwen3ForCausalLM`, stacking hidden states from layers 9/18/27 and reshaping to
  `joint_attention_dim=7680` (mirrors `Flux2KleinPipeline.encode_prompt`).
- **Latents.** 4D `(B,C,H,W)` patchified + BN-normalized + packed to `(B,H*W,C)`
  (replaces Qwen-Image 5D latents and `AutoencoderKLQwenImage`).
- **Loss.** Same PPCL non-sequential L2-normalized MSE feature alignment at each
  interval's endpoint. Double intervals align both image + text streams; single
  intervals align the concatenated stream.

---

## Workflow

### 0. Environment
```bash
pip install -r requirement.txt
pip install -e /home/gtm/2026/mmdit_pruning/diffusers   # local diffusers w/ Flux2
```

### 1. Block scan — find redundant intervals  ·  TODO(GPU)
Identifies which blocks/intervals are safe to drop. Single blocks are the
expected primary target (20 of them, individually more redundant).
```bash
python script/block_scan_klein.py \
    --model_path /home/sr5/n.goutham/hf_hub_models/FLUX.2-klein-base-4B \
    --prompts_file ./benchmark_prompts.txt \
    --scan_mode both \
    --output_dir ./scan_results
```
The static wiring (block-skip + CKA hooks) is checked on `meta` device with no
GPU. Real contribution/CKA numbers require GPU — those code paths raise
`NotImplementedError` with a `TODO(GPU)` message until run on hardware.

### 2. Depth distillation — train student blocks  ·  TODO(GPU)
Set the intervals reported by step 1 in `train_phase_klein.sh`, then:
```bash
bash script/train_phase_klein.sh
```
Only the student blocks are trainable; teacher blocks, embedders, modulation,
VAE and text encoder are frozen. Saves `output/klein_depth/<step>/distill_blocks.pt`.

### 3. Merge → drop-in `.safetensors`
```bash
bash script/pipeline_save_klein.sh
```
Writes `output/klein_pruned/transformer/{config.json, model.safetensors}` with
blocks renumbered contiguously and `num_layers`/`num_single_layers` updated. The
script round-trip-loads the result through the unchanged `Flux2Transformer2DModel`
to assert no missing/unexpected keys.

### 4. Benchmark (same inference code, swapped transformer)
```python
from diffusers import Flux2KleinPipeline, Flux2Transformer2DModel
pipe = Flux2KleinPipeline.from_pretrained(
    "/home/gtm/2026/hf_hub_models/FLUX.2-klein-base-4B",
    transformer=Flux2Transformer2DModel.from_pretrained(
        "output/klein_pruned/transformer", torch_dtype=torch.bfloat16),
    torch_dtype=torch.bfloat16,
)
# gs=4, 50 steps — identical to infer_klein_base.py
```

---

## GPU-deferred items (TODO(GPU))

Everything that runs a real forward/backward or captures activations is gated
behind `TODO(GPU)` and must NOT be run on CPU (4B params):
1. Block scan — contribution + CKA producing real numbers.
2. Distillation training loop — verify loss is finite and decreasing.
3. Quality/latency benchmark of pruned vs. base.

First GPU action: a short smoke run (scan on a few prompts, then a few
distillation steps) to confirm the GPU-free assumptions hold before launching
the full ~6k-step schedule.

## Static checks already passing (no GPU)
- `Flux2KleinDepthDistillModel` constructs on `meta`; `init_distill` freezes
  everything except student blocks (only the students are trainable).
- `build_pruned_state_dict` renumbers blocks contiguously; round-trip load
  through the unchanged model class verified on a small config.
