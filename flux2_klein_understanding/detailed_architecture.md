# FLUX.2-Klein-base-4B — Detailed Architecture (end-to-end)

> Target: understand the model deeply enough to optimize inference latency on a single
> H100 (80 GB) without losing quality. Companion: [optimization_plan.md](optimization_plan.md).
>
> **Numbers in this doc:** parameter counts are *exact* (counted from the module graph;
> cross-checked against the on-disk checkpoint size). FLOP numbers are *analytical*
> (big GEMMs + attention only — see [`scripts/common.py`](scripts/common.py) `flop_breakdown`),
> good for relative reasoning, not cycle-accurate. Every architectural claim cites
> `file:line` in the local diffusers checkout.

Source of truth:
- Pipeline: `diffusers/src/diffusers/pipelines/flux2/pipeline_flux2_klein.py`
- Transformer: `diffusers/src/diffusers/models/transformers/transformer_flux2.py`
- VAE: `diffusers/src/diffusers/models/autoencoders/autoencoder_kl_flux2.py`
- Weights: `/home/gtm/2026/hf_hub_models/FLUX.2-klein-base-4B`

---

## 0. TL;DR

- **Family:** FLUX.2 "Klein" — a flow-matching, **MMDiT**-style latent text-to-image
  diffusion model. The "4B" is the **denoiser transformer** (≈ **3.876 B params**,
  7.751 GB bf16). It is paired with a ~**4 B Qwen3** text encoder and a small (~0.16 B) VAE.
- **Three sub-models** (`model_index.json`):
  | role | class | params (approx) | runs |
  |---|---|---|---|
  | text encoder | `Qwen3ForCausalLM` | ~4.0 B | **once** per prompt (+ once for "" if CFG) |
  | denoiser | `Flux2Transformer2DModel` | **3.876 B** | **2 × num_steps** times (CFG) |
  | autoencoder | `AutoencoderKLFlux2` | ~0.16 B | **once** (decode) |
- **The transformer is where inference time goes**: it runs ~100× (50 steps × 2 for CFG)
  while the text encoder and VAE run once. ⇒ All latency work targets the transformer.
- **Denoiser shape:** `inner_dim D = 3072` (24 heads × 128), **5 double-stream (MMDiT)
  blocks** + **20 single-stream (parallel) blocks**. Single-stream blocks are ~**80 %** of
  transformer FLOPs and are the #1 optimization target.
- **No guidance embedding** in this checkpoint (`guidance_embeds=false`) ⇒ guidance is real
  **classifier-free guidance** (two transformer forwards/step), *not* a distilled guidance
  scalar. Killing/!batching CFG is a first-order latency lever.

> ⚠️ **Config gotcha:** the transformer `__init__` *docstring/defaults* (num_layers=8,
> num_single_layers=48, heads=48, joint_attention_dim=15360) **do not** match this
> checkpoint. Always read `transformer/config.json`. `scripts/05_config_dump.py` flags every
> mismatch. ([transformer_flux2.py:668-714](../diffusers/src/diffusers/models/transformers/transformer_flux2.py#L668))

---

## 1. Configuration (this checkpoint)

`transformer/config.json` → `Flux2Transformer2DModel`:

| key | value | meaning |
|---|---|---|
| `num_layers` | **5** | double-stream (MMDiT) blocks |
| `num_single_layers` | **20** | single-stream (parallel) blocks |
| `num_attention_heads` | **24** | |
| `attention_head_dim` | **128** | → `inner_dim D = 24×128 = 3072` |
| `in_channels` | **128** | = VAE latent (32) × 2×2 patch |
| `joint_attention_dim` | **7680** | = **3 × Qwen3 hidden (2560)** — see §3 |
| `mlp_ratio` | **3.0** | ff inner = 3·D = 9216 |
| `axes_dims_rope` | **(32,32,32,32)** | 4 RoPE axes summing to head_dim 128 |
| `rope_theta` | **2000** | |
| `guidance_embeds` | **false** | no guidance embedder built |
| `patch_size` | **1** | transformer-level patch (latent already 2×2 packed) |

Other components:
- **Text encoder** `Qwen3ForCausalLM`: hidden 2560, 36 layers, 32 heads / **8 KV heads (GQA)**,
  head_dim 128, intermediate 9728 (SwiGLU), vocab 151936, `rope_theta` 1e6, bf16, tied embeddings.
- **Tokenizer** `Qwen2TokenizerFast`, chat template applied, `enable_thinking=False`.
- **VAE** `AutoencoderKLFlux2`: latent_channels 32, block_out [128,256,512,512]
  (`vae_scale_factor = 2^(4-1) = 8`), `patch_size (2,2)`, **BatchNorm latent normalization**
  (`self.bn`, 128 channels), `mid_block_add_attention=true`.
- **Scheduler** `FlowMatchEulerDiscreteScheduler`: `use_dynamic_shifting=true`, `shift=3.0`,
  `base_shift=0.5`, `max_shift=1.15`, exponential time-shift, `num_train_timesteps=1000`.

---

## 2. The pipeline at a glance

```mermaid
flowchart TD
    P["prompt (str)"] --> CT["Qwen2 chat template + tokenize<br/>pad to max_seq_len=512"]
    CT --> QW["Qwen3ForCausalLM<br/>output_hidden_states=True"]
    QW --> ST["stack hidden_states[9,18,27]<br/>permute+reshape → (B, L, 3·2560=7680)"]
    ST --> EP["encode_prompt → prompt_embeds, text_ids"]

    N["randn latents<br/>(B,128,H/16,W/16)"] --> PK["pack → (B, img_seq, 128)"]
    EP --> LOOP
    PK --> LOOP

    subgraph LOOP["denoising loop  (× num_steps)"]
      direction TB
      TF["Flux2Transformer2DModel(cond)"] --> CFG{CFG?}
      CFG -- "guidance_scale>1" --> TFU["Flux2Transformer2DModel(uncond, '')"]
      CFG --> COMB["neg + g·(cond − neg)"]
      TFU --> COMB
      COMB --> SS["scheduler.step → x_{t-1}"]
    end

    LOOP --> UP["unpack_with_ids → (B,128,H/16,W/16)"]
    UP --> DN["latent BatchNorm denorm (×std+mean)"]
    DN --> UPP["unpatchify → (B,32,H/8,W/8)"]
    UPP --> VAE["AutoencoderKLFlux2.decode"]
    VAE --> IMG["image (B,3,H,W)"]
```

Entry point: `Flux2KleinPipeline.__call__`
([pipeline_flux2_klein.py:609](../diffusers/src/diffusers/pipelines/flux2/pipeline_flux2_klein.py#L609)).

---

## 3. Text path (prompt → conditioning embeddings)

`_get_qwen3_prompt_embeds`
([pipeline_flux2_klein.py:208-262](../diffusers/src/diffusers/pipelines/flux2/pipeline_flux2_klein.py#L208)):

1. Wrap each prompt in a chat message and apply the Qwen2 chat template
   (`add_generation_prompt=True, enable_thinking=False`).
2. Tokenize with `padding="max_length", truncation=True, max_length=512` ⇒ **fixed 512 text tokens**.
3. Run Qwen3 with `output_hidden_states=True, use_cache=False`.
4. **Stack hidden states from layers `(9, 18, 27)`** and reshape:
   `(B, 3, 512, 2560) → permute → (B, 512, 3·2560 = 7680)`. This is *why*
   `joint_attention_dim = 7680`. ([line 256-260](../diffusers/src/diffusers/pipelines/flux2/pipeline_flux2_klein.py#L256))

Implications:
- **Layers 28-36 of Qwen3 are never used** for conditioning ⇒ ~9/36 of the text encoder is
  dead compute (see optimization plan).
- The text encoder is a CausalLM but used purely as a **feature extractor** (no generation,
  no KV cache benefit) — one forward pass.

`encode_prompt` ([line 425](../diffusers/src/diffusers/pipelines/flux2/pipeline_flux2_klein.py#L425))
then repeats for `num_images_per_prompt` and builds `text_ids` via `_prepare_text_ids`
(4-D coords `(t=0,h=0,w=0,l=0..L-1)`), used for RoPE.

For CFG, the negative prompt is the empty string `""`, encoded the same way
([line 742-753](../diffusers/src/diffusers/pipelines/flux2/pipeline_flux2_klein.py#L742)).

---

## 4. Latent path (noise → packed tokens) and position IDs

`prepare_latents` ([line 474](../diffusers/src/diffusers/pipelines/flux2/pipeline_flux2_klein.py#L474)):

- `num_channels_latents = transformer.in_channels // 4 = 128 // 4 = 32`
  ([line 783](../diffusers/src/diffusers/pipelines/flux2/pipeline_flux2_klein.py#L783)).
- latent grid: `h = 2·(H // 16)`, `w = 2·(W // 16)`; tensor shape
  `(B, 32·4=128, h/2, w/2)` = `(B,128, H/16, W/16)`.
- `_pack_latents`: `(B,128,Hl,Wl) → (B, Hl·Wl, 128)` ⇒ **img tokens = (H/16)·(W/16)**.
- `_prepare_latent_ids`: 4-D coords `(t=0, h, w, l=0)`.

Position IDs feed `Flux2PosEmbed`
([transformer_flux2.py:557](../diffusers/src/diffusers/models/transformers/transformer_flux2.py#L557)),
which builds **axial RoPE** over 4 axes `(32,32,32,32)`. Text RoPE and image RoPE are built
separately then concatenated `[txt, img]`
([transformer_flux2.py:847-852](../diffusers/src/diffusers/models/transformers/transformer_flux2.py#L847)).

For **image-conditioned (editing) inference**, reference images are VAE-encoded, patchified,
BatchNorm-normalized, packed, and concatenated onto the image token stream with a distinct
`T` coordinate per reference (`_prepare_image_ids`, `scale=10`)
([line 317-366](../diffusers/src/diffusers/pipelines/flux2/pipeline_flux2_klein.py#L317), [508](../diffusers/src/diffusers/pipelines/flux2/pipeline_flux2_klein.py#L508)).

---

## 5. The transformer forward (the hot path)

`Flux2Transformer2DModel.forward`
([transformer_flux2.py:784](../diffusers/src/diffusers/models/transformers/transformer_flux2.py#L784)):

1. **Timestep/guidance embed** (`timestep*1000` then sinusoid → MLP). `guidance=None` here, so
   no guidance term. → `temb (B, D)`. ([line 824-829](../diffusers/src/diffusers/models/transformers/transformer_flux2.py#L824))
2. **Modulation** — three `Flux2Modulation` projections (SiLU→Linear) produce shift/scale/gate
   sets, **shared across all blocks of a kind**:
   `double_stream_modulation_img` (2 sets), `double_stream_modulation_txt` (2 sets),
   `single_stream_modulation` (1 set). ([line 734-739](../diffusers/src/diffusers/models/transformers/transformer_flux2.py#L734), [831-833](../diffusers/src/diffusers/models/transformers/transformer_flux2.py#L831))
3. **Input projections:** `x_embedder` Linear(128→3072) on image tokens;
   `context_embedder` Linear(7680→3072) on text tokens. ([line 836-837](../diffusers/src/diffusers/models/transformers/transformer_flux2.py#L836))
4. **RoPE** built once (see §4).
5. **5 double-stream blocks** (separate img/txt streams; joint attention). ([line 855](../diffusers/src/diffusers/models/transformers/transformer_flux2.py#L855))
6. **Concat** `[txt, img]` into one stream. ([line 876](../diffusers/src/diffusers/models/transformers/transformer_flux2.py#L876))
7. **20 single-stream blocks** (parallel attn+MLP on the joint stream). ([line 879](../diffusers/src/diffusers/models/transformers/transformer_flux2.py#L879))
8. **Slice off text tokens** `hidden_states[:, num_txt_tokens:]`. ([line 898](../diffusers/src/diffusers/models/transformers/transformer_flux2.py#L898))
9. **Output head:** `norm_out` (AdaLayerNormContinuous, conditioned on `temb`) → `proj_out`
   Linear(3072 → 128). ([line 900-902](../diffusers/src/diffusers/models/transformers/transformer_flux2.py#L900))

### 5a. Double-stream block — `Flux2TransformerBlock`
([transformer_flux2.py:462](../diffusers/src/diffusers/models/transformers/transformer_flux2.py#L462))

Two streams (image `hidden_states`, text `encoder_hidden_states`), each with its own
LayerNorm (no affine) + AdaLN modulation, its own FF, but a **single joint attention**:

- modulate img (`norm1`, scale_msa/shift_msa) and txt (`norm1_context`, c_*).
- `Flux2Attention` ([line 184](../diffusers/src/diffusers/models/transformers/transformer_flux2.py#L184)):
  separate `to_q/k/v` (img) and `add_q/k/v` (txt), **RMSNorm on Q,K** (`norm_q/k`,
  `norm_added_q/k`), **concat `[txt, img]`**, apply RoPE, one SDPA over `L=txt+img`, then split
  back; img → `to_out`, txt → `to_add_out`. ([processor: line 115-181](../diffusers/src/diffusers/models/transformers/transformer_flux2.py#L115))
- residual with gates: img `+= gate_msa·attn`; FF (`norm2`+mod → SwiGLU FF → gate_mlp);
  txt symmetric with `ff_context`.
- fp16 guard: `clip(-65504, 65504)` to avoid overflow. ([line 452, 551](../diffusers/src/diffusers/models/transformers/transformer_flux2.py#L452))

### 5b. Single-stream block — `Flux2SingleTransformerBlock` (parallel / ViT-22B style)
([transformer_flux2.py:393](../diffusers/src/diffusers/models/transformers/transformer_flux2.py#L393))

Operates on the concatenated `[txt, img]` stream. The attention QKV and the MLP-in are **fused
into one big input projection**, and attention-out and MLP-out are **fused into one output
projection** — this is the key efficiency feature:

- `norm` (LayerNorm) + single modulation set `(1+mod_scale)·x + mod_shift`.
- `Flux2ParallelSelfAttention` ([line 315](../diffusers/src/diffusers/models/transformers/transformer_flux2.py#L315)):
  - `to_qkv_mlp_proj`: `Linear(D → 3·D + 2·mlp_hidden)` = `Linear(3072 → 9216 + 18432 = 27648)`.
  - split → `qkv (3D)` and `mlp (2·mlp_hidden)`.
  - attention lane: reshape to heads, **RMSNorm Q,K**, RoPE, SDPA.
  - MLP lane: `Flux2SwiGLU` (split in half, `SiLU(x1)·x2`). ([line 73](../diffusers/src/diffusers/models/transformers/transformer_flux2.py#L73))
  - concat `[attn_out (D), mlp_out (mlp_hidden)]` → `to_out`: `Linear(D+mlp_hidden=12288 → D)`.
- residual: `hidden += mod_gate · out`. Attention and MLP run **in parallel** on the same
  normalized input (2 GEMMs instead of 4).

### 5c. Attention backend
Both processors call `dispatch_attention_fn`
([attention_dispatch.py], imported at [transformer_flux2.py:27](../diffusers/src/diffusers/models/transformers/transformer_flux2.py#L27)),
a pluggable backend (SDPA / FlashAttention / etc.). QK-norm is **RMSNorm over head_dim**
*before* RoPE. No attention mask is used in txt2img (full bidirectional joint attention).

---

## 6. Shape table — 1024×1024, batch 1, txt_len 512

Derived: `vae_scale_factor=8`; latent grid `64×64`; **image tokens = 4096**;
text tokens = **512**; **joint length L = 4608**; `D = 3072`.

| stage | tensor | shape |
|---|---|---|
| tokenize | input_ids | (1, 512) |
| Qwen3 hidden[9/18/27] | stacked | (1, 3, 512, 2560) |
| prompt_embeds | encoder_hidden_states | **(1, 512, 7680)** |
| noise latents | (B,128,64,64) | (1, 128, 64, 64) |
| packed latents | hidden_states | **(1, 4096, 128)** |
| x_embedder out | image stream | (1, 4096, 3072) |
| context_embedder out | text stream | (1, 512, 3072) |
| RoPE (cos/sin) | concat[txt,img] | (4608, 128) ×2 |
| double block attn | concat Q/K/V | (1, 4608, 24, 128) |
| after 5 double blocks | (img, txt) | (1,4096,3072), (1,512,3072) |
| concat for single | hidden_states | **(1, 4608, 3072)** |
| after 20 single blocks | hidden_states | (1, 4608, 3072) |
| slice txt off | hidden_states | (1, 4096, 3072) |
| norm_out → proj_out | noise_pred | **(1, 4096, 128)** |
| unpack_with_ids | (B,128,64,64) | (1, 128, 64, 64) |
| BN denorm + unpatchify | (B,32,128,128) | (1, 32, 128, 128) |
| VAE decode | image | **(1, 3, 1024, 1024)** |

> Reproduce empirically with `scripts/03_shape_trace_hooks.py --height 1024 --width 1024 --txt-len 512`.

---

## 7. Parameter accounting (exact)

Total transformer = **3,875,539,456 ≈ 3.876 B** → 7.751 GB bf16 (matches the 7,751,105,712-byte
`flux-2-klein-base-4b.safetensors` almost exactly, confirming the count).

| component | params | % of transformer |
|---|---:|---:|
| 20 × single-stream block | **2.454 B** | **63.3 %** |
| 5 × double-stream block | **1.227 B** | 31.7 % |
| 3 × modulation projections | 0.142 B | 3.7 % |
| context_embedder (7680→3072) | 0.0236 B | 0.6 % |
| time_guidance_embed | 0.0102 B | 0.3 % |
| norm_out (AdaLN) | 0.0189 B | 0.5 % |
| x_embedder + proj_out | 0.0008 B | < 0.1 % |

Per block:
- single-stream block = `to_qkv_mlp_proj (3072→27648)` + `to_out (12288→3072)` ≈ **122.7 M** ×20.
- double-stream block = attn (q/k/v/out + added q/k/v/out = 8×3072²) + ff + ff_context ≈ **245.4 M** ×5.

> Reproduce with `scripts/01_print_module_tree.py` and `scripts/02_count_params_flops.py`.

---

## 8. FLOP accounting (analytical) — 1024×1024, txt 512

Per **single transformer forward** ≈ **34.97 TFLOP**:

| bucket | TFLOP | % of forward |
|---|---:|---:|
| single-stream linear/MLP | 22.61 | 64.7 % |
| single-stream attention | 5.22 | 14.9 % |
| double-stream linear/MLP | 5.65 | 16.2 % |
| double-stream attention | 1.30 | 3.7 % |
| embedders + output head | 0.19 | 0.5 % |
| **attention subtotal** | **6.52** | **18.6 %** |
| **linear subtotal** | **28.45** | **81.4 %** |

- **Single-stream blocks ≈ 79.6 %** of per-forward FLOPs ⇒ the dominant target.
- At 1024², compute is **GEMM-bound** (81 % linear). Attention's share grows ∝ L² with
  resolution and overtakes around ~2k–3k px (see `viz_flop_vs_resolution.py`).
- **Whole 50-step CFG generation (transformer only) ≈ 3.5 PFLOP**
  (50 steps × 2 forwards × 34.97 TFLOP).

### Top-3 latency suspects (before profiling)
1. **`to_qkv_mlp_proj` + `to_out` of the 20 single blocks** — the two largest GEMMs, ~65 % of
   forward FLOPs. Quantization / FP8 / `torch.compile` fusion pays off most here.
2. **Joint attention (25 blocks over L=4608)** — pick the best fused kernel; grows with resolution.
3. **The 2× CFG forwards** — doubles *everything*. Batch cond+uncond, or reduce/skip CFG.

> Reproduce with `scripts/02_count_params_flops.py --height 1024 --width 1024 --cfg`
> and measure empirically with `scripts/viz/viz_latency_profile.py`.

---

## 9. Denoising loop & scheduler

`__call__` loop ([pipeline_flux2_klein.py:826-894](../diffusers/src/diffusers/pipelines/flux2/pipeline_flux2_klein.py#L826)):

- `sigmas = linspace(1, 1/N, N)`; **dynamic shift** `mu = compute_empirical_mu(image_seq_len, N)`
  feeds `FlowMatchEulerDiscreteScheduler.set_timesteps(..., mu=mu)`
  ([line 807-818](../diffusers/src/diffusers/pipelines/flux2/pipeline_flux2_klein.py#L807)).
- Each step: build `latent_model_input` (concat reference image latents if editing),
  transformer **cond** forward under `cache_context("cond")`; if `do_classifier_free_guidance`,
  a second **uncond** forward under `cache_context("uncond")`, then
  `noise_pred = neg + guidance_scale·(cond − neg)`
  ([line 842-869](../diffusers/src/diffusers/pipelines/flux2/pipeline_flux2_klein.py#L842)).
- `do_classifier_free_guidance = guidance_scale > 1 and not is_distilled`
  ([line 588](../diffusers/src/diffusers/pipelines/flux2/pipeline_flux2_klein.py#L588)).
- `cache_context` comes from `CacheMixin` — there is a built-in step-cache hook to exploit.
- `scheduler.step` (flow-matching Euler) → `x_{t-1}`.

---

## 10. VAE decode (one-shot)

- Transformer output is unpacked by **scatter using position IDs** (`_unpack_latents_with_ids`,
  [line 398](../diffusers/src/diffusers/pipelines/flux2/pipeline_flux2_klein.py#L398)) → `(B,128,64,64)`.
- **Latent BatchNorm de-normalization**: `latents = latents·bn_std + bn_mean` using
  `vae.bn.running_var/mean` ([line 900-904](../diffusers/src/diffusers/pipelines/flux2/pipeline_flux2_klein.py#L900)) —
  this replaces the usual scalar `scaling_factor`/`shift_factor`.
- `_unpatchify_latents` `(B,128,64,64) → (B,32,128,128)` then `vae.decode → (B,3,1024,1024)`.
- VAE supports **tiling** (`enable_tiling`, `tile_sample_min_size`) for memory at high res.

---

## 11. Optimization surface (summary — details in [optimization_plan.md](optimization_plan.md))

| lever | where | first-order effect |
|---|---|---|
| FP8 / quantize the big single-block GEMMs | §5b, §8 | biggest FLOP bucket; H100 FP8 tensor cores |
| best fused attention backend | `dispatch_attention_fn` | scales with resolution |
| `torch.compile(max-autotune)` + CUDA graphs | whole transformer | kernel fusion, launch overhead |
| **batch CFG cond+uncond into one forward** | loop §9 | removes a serial 2× forward |
| fewer steps / distillation / step-cache | scheduler, `CacheMixin` | linear in step count |
| skip Qwen3 layers 28-36 | §3 | ~25 % text-encoder compute (one-shot) |
| cache prompt_embeds | §3 | amortize text encoder across a batch/session |
| VAE bf16 + tiling | §10 | one-shot, mostly memory |

---

## 12. How to regenerate everything

```bash
cd flux2_klein_understanding/scripts
python 05_config_dump.py                       # configs + docstring reconciliation (JSON only)
python 01_print_module_tree.py --json reports/param_report.json
python 02_count_params_flops.py --cfg --csv reports/flops.csv
python 03_shape_trace_hooks.py --height 1024 --width 1024 --txt-len 512 --out reports/shape_trace.txt
python 04_trace_pipeline_flow.py --steps 2 --out reports/pipeline_trace.txt   # needs GPU+weights
python viz/viz_param_distribution.py
python viz/viz_flop_vs_resolution.py
python viz/viz_block_diagram.py
python viz/viz_seqlen_attention.py
python viz/viz_latency_profile.py --height 1024 --width 1024 --iters 20       # needs GPU
```
See [README.md](README.md) for which scripts need the GPU vs run config-only.
