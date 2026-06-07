# OBS-Diff for FLUX.2-Klein-4B-base — Usage Guide

How to run all three pruning types, the recommended settings for **FLUX.2-Klein-4B-base**, how to
export/reload the pruned model, and how to **maximize inference speed on an H100**.

> This is the Klein adaptation of OBS-Diff. The OBS math engine (`lib/OBS_Diff.py`,
> `lib/OBS_Diff_Structured.py`) is unchanged from upstream; the Klein-specific wiring lives in
> `main.py`, `lib/prune.py`, `lib/dataloader.py`, `lib/load_pruned.py`, and `scripts/OBS_Diff_Klein_*.sh`.

---

## 0. Architecture recap (why settings are what they are)

FLUX.2-Klein-4B-base transformer (`transformer/config.json`):

| field | value | meaning |
|---|---|---|
| `num_layers` | 5 | double-stream blocks (`transformer_blocks`) |
| `num_single_layers` | 20 | single-stream blocks (`single_transformer_blocks`, ~⅔ of params) |
| `num_attention_heads` | 24 | heads |
| `attention_head_dim` | 128 | head size → **`--head_dim 128`** (NOT 64 like SD3) |
| `inner_dim` | 3072 | residual stream (never pruned) |
| FFN inner | 9216 | `mlp_ratio=3.0`; SwiGLU `linear_in` outputs `2×9216` |
| bias | none | all linears `bias=False` |
| dtype | bf16 | |

Implications baked into this repo:
- You must prune **both** block lists → pass `--prune_single_blocks` (unstructured / N:M).
- Single-stream blocks are **fused** → structured pruning runs on **double-stream only** (single-stream
  structured is intentionally not implemented; the run prints a NOTE and skips it).
- The `attn.to_out` Hessian for single blocks is `12288² ≈ 604 MB` (fp32) → use a higher
  `--num_pruned_groups_single` (default 10) to cap peak memory.

---

## 1. Setup

1. **Diffusers** — Klein needs the Flux2-capable diffusers build. `main.py` and `infer_pruned_klein.py`
   prepend it via `sys.path.insert(...)`. **Edit that path for your machine** (it currently points to the
   dev checkout used during development).
2. **Dependencies** — `torch`, the local `diffusers`, `torch_pruning` (structured only), `safetensors`,
   `pandas` (gcc3m). (Don't `pip install -r requirements.txt` over your Flux2 env — it pins an old
   diffusers; the `sys.path` insert takes precedence, but avoid surprises.)
3. **Calibration prompts** — set the dataset path:
   - `--dataset journeydb` → edit `JOURNEYDB_SPLITS_DIR` in `lib/dataloader.py`.
   - `--dataset gcc3m` → put the GCC3M tsv under `data/` and run `data/gcc3m_preprocessing.py`.
4. **Model** — set `--model_path` to your Klein folder.

> **Match calibration to deployment.** If you deploy the **base** model (50 steps, guidance 4.0), calibrate
> with those. If you deploy a **distilled few-step** variant (4 steps, guidance 1.0), calibrate with those
> instead — the shipped `scripts/OBS_Diff_Klein_*.sh` use the few-step recipe. Calibration steps must equal
> `--num_inference_steps`, and `guidance_scale > 1` turns CFG on (the hooks then see 2 forward passes/step,
> which is fine and handled).

---

## 2. The three pruning types

All three go through `main.py`. The only structural choices are `--sparsity_type`, `--prune_method`,
and (for unstructured/N:M) `--prune_single_blocks`.

### 2a. Unstructured
Zero individual weights to a target ratio. Best quality per sparsity; **no dense-hardware speedup**
(see §5). Use it to find the sparsity ceiling.

```bash
python main.py \
  --model_path  /path/to/FLUX.2-klein-base-4B \
  --prune_method OBS-Diff  --sparsity_type unstructured  --sparsity_ratio 0.30 \
  --prune_single_blocks  --num_pruned_groups 4  --num_pruned_groups_single 10 \
  --head_dim 128 \
  --timestep_weight_strategy log_decrease  --timestep_min_weight 0.8 --timestep_max_weight 1.2 \
  --dataset journeydb  --num_samples 100 \
  --num_inference_steps 28  --guidance_scale 4.0  --height 512 --width 512  --batch_size 4 \
  --seed 42 \
  --demo_evaluate --demo_dir klein_unstruct_30.png \
  --save_model ./output/klein_unstructured_30pct
```
Or just run `bash scripts/OBS_Diff_Klein_Unstructured.sh` (few-step preset).

### 2b. N:M semi-structured (2:4) — the H100-friendly one
`--sparsity_ratio` **must be 0.5**. `2:4` = 2 zeros in every 4 → accelerated by H100 sparse tensor cores
(see §5). `4:8` also supported.

```bash
python main.py \
  --model_path  /path/to/FLUX.2-klein-base-4B \
  --prune_method OBS-Diff  --sparsity_type 2:4  --sparsity_ratio 0.5 \
  --prune_single_blocks  --num_pruned_groups 4  --num_pruned_groups_single 10 \
  --head_dim 128 \
  --timestep_weight_strategy log_decrease  --timestep_min_weight 0.8 --timestep_max_weight 1.2 \
  --dataset journeydb  --num_samples 100 \
  --num_inference_steps 28  --guidance_scale 4.0  --height 512 --width 512  --batch_size 4 \
  --seed 42 \
  --demo_evaluate --demo_dir klein_24.png \
  --save_model ./output/klein_2_4
```
Or `bash scripts/OBS_Diff_Klein_Semi.sh`.

### 2c. Structured (heads + FFN neurons) — real dense speedup
Removes whole attention heads and FFN neurons from **double-stream blocks**; matrices physically shrink.
First and last double blocks are excluded by convention (auto: pass `--minlayer 1`, last is auto-dropped).

```bash
python main.py \
  --model_path  /path/to/FLUX.2-klein-base-4B \
  --prune_method OBS-Diff-Structured  --sparsity_type structured  --sparsity_ratio 0.15 \
  --minlayer 1 --maxlayer 5 \
  --num_pruned_groups 4 --head_dim 128 \
  --timestep_weight_strategy log_decrease  --timestep_min_weight 0.8 --timestep_max_weight 1.2 \
  --dataset journeydb  --num_samples 100 \
  --num_inference_steps 28  --guidance_scale 4.0  --height 512 --width 512  --batch_size 1 \
  --seed 42 \
  --demo_evaluate --demo_dir klein_struct_15.png \
  --save_model ./output/klein_structured_15pct
```
Or `bash scripts/OBS_Diff_Klein_Structured.sh`.

> Structured uses `torch_pruning` to resize partner layers and correctly handles the **gated SwiGLU**
> (drops neuron `q` AND `q+inner` from `linear_in`) and the **128-dim heads** (`headsize=args.head_dim`).

---

## 3. Recommended settings for FLUX.2-Klein-4B-base

Common calibration knobs (start here, then sweep):

| Knob | Recommended | Notes |
|---|---|---|
| `--num_samples` | **100** | sweep 50/100/200; ~100 saturates quality (paper Fig. 3). |
| `--num_inference_steps` | **28** (base) / **4** (distilled) | must match deployment family; 28 is a cheap, robust proxy for 50. |
| `--guidance_scale` | **4.0** (base) / **1.0** (distilled) | >1 enables CFG during calibration (2 passes/step). |
| `--height/--width` | **512** for sweeps, **1024** for the final model | 512 is 4× cheaper; finalize at 1024. |
| `--timestep_weight_strategy` | **log_decrease** (0.8 / 1.2) | best in the paper's ablation. |
| `--num_pruned_groups` | **4** | double-stream packages; memory↔time, quality-insensitive. |
| `--num_pruned_groups_single` | **10** (raise if OOM) | single-stream packages; caps the 604 MB `to_out` Hessians. |
| `--percdamp` | **0.01** | Hessian dampening; keep ≥0.01 for bf16 stability. |
| `--batch_size` | 4 (unstructured/2:4), 1 (structured) | throughput vs memory. |
| `--seed` | fixed (e.g. 42) | reproducible calibration. |

Per-type sparsity to sweep:

| Type | `--sparsity_ratio` | scope | exclude |
|---|---|---|---|
| Unstructured | 0.2, 0.3, 0.4, 0.5 | both (`--prune_single_blocks`) | — (consider block 0 / last single at high S) |
| 2:4 | **0.5** (fixed) | both (`--prune_single_blocks`) | optional: first/last block |
| Structured | 0.10, 0.15, 0.20 | double only | first + last block (default) |

**Suggested experiment order** (mirrors doc 04's E-series):
1. **E0 plumbing** — `--sparsity_ratio 0` (no-op): confirm it loads Klein, hooks fire, `check_sparsity` = 0%.
2. **E1 unstructured sweep** — find the quality knee (ImageReward / CLIP / FID + a fixed-seed grid).
3. **E2 2:4** — the shippable, H100-accelerable model.
4. **E3 structured (double)** — 0.10→0.20, validate head/FFN pruning.
5. **E5 ablations** — `num_samples`, `log_decrease` vs `uniform`, 512 vs 1024, per-block sparsity list.
6. **E6 final** — re-calibrate the winner at 1024² / deployment steps and validate in-pipeline.

Metric harness: hold out a prompt set (COCO-5K or a 1K subset) and always compare to the dense baseline.

---

## 4. Export & reload

`--save_model DIR` writes the pruned transformer in the **original transformer-folder format**:
```
DIR/diffusion_pytorch_model.safetensors   # bf16, 169 keys, metadata {"format":"pt"}
DIR/config.json                           # copied from the source transformer
DIR/prune_dims.json                       # structured ONLY (per-block pruned dims)
```

**Reload & run** — `infer_pruned_klein.py` (edit `BASE_MODEL`, `PRUNED_DIR`, and the deployment recipe):
```python
from diffusers import Flux2KleinPipeline
from lib.load_pruned import load_pruned_transformer
pipe = Flux2KleinPipeline.from_pretrained(BASE_MODEL, torch_dtype=torch.bfloat16)
pipe.transformer = load_pruned_transformer(PRUNED_DIR, dtype=torch.bfloat16)  # handles all 3 types
pipe.to("cuda")
```
- **Unstructured / 2:4**: shapes unchanged → also a literal drop-in (copy the two files over the original
  `transformer/` folder and use `from_pretrained`).
- **Structured**: `load_pruned_transformer` reads `prune_dims.json`, rebuilds the model at the pruned
  dims, then loads. The pipeline and transformer forward code need **no edits**.

---

## 5. Maximizing inference speed on H100

Speedup has two parts: **(a)** what the pruning type can give, and **(b)** general H100 levers that apply
on top. Stack them.

### 5a. What each pruning type yields on H100

| Type | Out-of-the-box speedup | How to actually get it |
|---|---|---|
| **Unstructured** | ~none | dense GEMM still multiplies the zeros. Treat as a *quality probe*, then ship 2:4 or structured. |
| **2:4** | **~1.3–1.9× per linear** | convert weights to semi-structured sparse (cuSPARSELt) — see below. |
| **Structured** | **proportional, on any kernel** | weights are already smaller → just run; add `torch.compile`. |

**Enable 2:4 sparse tensor cores** (after loading a 2:4-pruned model):
```python
import torch
from torch.sparse import to_sparse_semi_structured
torch.backends.cuda.matmul.allow_tf32 = True
# Optional: pick cuSPARSELt (best on Hopper) vs CUTLASS
# torch.sparse.SparseSemiStructuredTensor._FORCE_CUTLASS = False

@torch.no_grad()
def sparsify_2of4(transformer):
    for m in transformer.modules():
        if isinstance(m, torch.nn.Linear):
            W = m.weight.data
            # only convert if the row-blocks actually satisfy 2:4 and dims are aligned (mult. of 64)
            if W.shape[1] % 64 == 0 and _is_2of4(W):
                m.weight = torch.nn.Parameter(to_sparse_semi_structured(W.contiguous()),
                                              requires_grad=False)
sparsify_2of4(pipe.transformer)
```
Notes: requires bf16/fp16, weights must *exactly* satisfy 2:4 (our `--sparsity_type 2:4` run produces
this), and contracting dims must be 64-aligned — Klein's 3072/9216/12288/27648 all qualify. Always A/B the
numerics after converting.

### 5b. General H100 levers (apply to any model — pruned or dense)

Roughly in order of impact:

1. **Fewer denoising steps** — cost is ~linear in steps. A distilled few-step Klein (4–8 steps) beats any
   kernel trick. Use it if quality allows.
2. **FP8 linears (Hopper-native)** — run the big matmuls in FP8 with `torchao`:
   ```python
   from torchao.quantization import quantize_, float8_dynamic_activation_float8_weight
   quantize_(pipe.transformer, float8_dynamic_activation_float8_weight())
   ```
   ~1.3–1.7× on top of pruning; verify quality. (Or NVIDIA TransformerEngine.)
3. **`torch.compile`** — fuse + autotune kernels:
   ```python
   pipe.transformer = torch.compile(pipe.transformer, mode="max-autotune", fullgraph=True)
   ```
   First call compiles (slow), then fast. `mode="reduce-overhead"` adds CUDA graphs (helps small batch).
4. **FlashAttention-3** on Hopper — install `flash-attn` v3 and select the flash backend in diffusers'
   attention dispatch; big attention win at long sequences (1024² → 4096 image tokens + 512 text).
5. **TF32 + keep everything on GPU** — `torch.backends.cuda.matmul.allow_tf32 = True`,
   `torch.backends.cudnn.allow_tf32 = True`. H100-80GB fits 4B bf16 (8 GB) easily → **don't** use
   `enable_model_cpu_offload()` for inference (offload trades speed for memory you don't need).
6. **Batch** to saturate the GPU; **`channels_last`** for the VAE decode (not the transformer).
7. **Benchmark correctly** — warm up (compile + a few iters), `torch.cuda.synchronize()` around timing,
   average ≥10 runs.

### 5c. Recommended H100 recipes

- **Max quality + real speedup:** structured-pruned model (e.g. 15%) → `torch.compile(max-autotune)` →
  optional FP8. Smaller dense matrices + fused FP8 kernels, no sparsity-pattern caveats.
- **Max throughput:** 2:4-pruned model → `to_sparse_semi_structured` (cuSPARSELt) → `torch.compile` →
  FP8 (test stacking) → few-step scheduler → FA3.
- **Probe only:** unstructured (no kernel speedup) — use it to learn the sparsity ceiling, then reproduce
  that ratio as 2:4 or structured for deployment.

> Order-of-magnitude intuition for stacking: *fewer steps* > *FP8* > *torch.compile* > *2:4 / structured
> pruning* > *FA3*. Pruning is one multiplier among several — combine it with the compiler and FP8 rather
> than expecting pruning alone to carry the speedup.

---

## 6. Quick reference

| Goal | Command |
|---|---|
| Plumbing check | add `--sparsity_ratio 0` to any script |
| Unstructured | `bash scripts/OBS_Diff_Klein_Unstructured.sh` |
| 2:4 | `bash scripts/OBS_Diff_Klein_Semi.sh` |
| Structured | `bash scripts/OBS_Diff_Klein_Structured.sh` |
| Run a pruned model | edit + `python infer_pruned_klein.py` |
| Reload in code | `lib.load_pruned.load_pruned_transformer(DIR)` |
