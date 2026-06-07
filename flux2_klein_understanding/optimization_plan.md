# FLUX.2-Klein-base-4B — H100 Inference Optimization Plan

Goal: **minimize latency on a single H100 (80 GB) while preserving quality.**
Grounding facts come from [detailed_architecture.md](detailed_architecture.md). Numbers below
are for the canonical **1024×1024, batch 1, 50 steps, CFG on** case unless noted.

## The cost model (why these levers)

- The **transformer runs `2 × steps` times** (CFG) ≈ **100 forwards**; text encoder + VAE run
  **once**. ⇒ ~99 % of optimizable latency is the transformer.
- Per forward ≈ **34.97 TFLOP**, **81 % in linear/GEMM**, **19 % in attention** (at 1024²).
- **Single-stream blocks ≈ 80 %** of per-forward FLOPs; the two fused GEMMs
  (`to_qkv_mlp_proj` 3072→27648, `to_out` 12288→3072) are the biggest kernels.
- Attention is **O(L²)**, L = txt(512)+img(4096)=4608; its share grows with resolution.

So, in priority order: (A) make the GEMMs cheaper (precision + compile), (B) make attention
cheaper (kernel), (C) **do fewer transformer forwards** (CFG batching, fewer steps, caching).

---

## Ranked experiments (do these first)

### Recommended first 3
1. **`torch.compile(mode="max-autotune")` + bf16 + CUDA graphs.** Lowest risk, no quality loss,
   fuses the elementwise/modulation around the big GEMMs and removes launch overhead across 25
   blocks × 100 forwards. *Measure:* `viz/viz_latency_profile.py --compile`.
2. **Batch the CFG cond+uncond into a single forward (batch=2).** Today the loop does two serial
   transformer calls per step ([pipeline:842-869](../diffusers/src/diffusers/pipelines/flux2/pipeline_flux2_klein.py#L842));
   stacking them into one batch-2 forward keeps math identical (no quality change) and improves GPU
   utilization. *Risk:* low (numerically identical). *Caveat:* RoPE/ids are built per-sample but
   cond/uncond share image ids and differ only in text — feasible since both share `img_ids` and the
   text streams have equal length (512).
3. **FP8 (e4m3) the single-stream block linears.** Biggest FLOP bucket on H100 FP8 tensor cores.
   *Risk:* medium (quality) — keep `norm`, modulation, attention softmax, and embedders in bf16;
   calibrate/scale per-tensor. *Measure:* latency + a CLIP-score/FID delta vs bf16 baseline.

### Full table

| # | lever | expected speedup | quality risk | supported here? | how to measure |
|---|---|---|---|---|---|
| 1 | `torch.compile` max-autotune + CUDA graphs | 1.2–1.7× | none | yes (PyTorch) | latency_profile `--compile` |
| 2 | batch CFG into one forward | up to ~2× util, ~1.3–1.8× wall | none (identical math) | needs a small pipeline patch | A/B wall-clock |
| 3 | FP8 single-block GEMMs | 1.3–1.8× on those GEMMs | medium | via TorchAO / TE quantization | latency + FID/CLIP |
| 4 | best fused attention backend | grows with res | none–low | `dispatch_attention_fn` / `set_attention_backend` | latency_profile, vary res |
| 5 | fewer steps (e.g. 50→28) + tuned shift | linear in steps | low–medium | scheduler `shift`/`mu` | FID/CLIP vs steps |
| 6 | step-feature caching (TeaCache/FBCache style) | 1.3–2× | medium | `CacheMixin.cache_context` hooks exist | FID/CLIP vs cache threshold |
| 7 | skip Qwen3 layers 28-36 | one-shot, ~25 % of text enc | none (outputs unused) | one-line: truncate forward | bit-exact embeds |
| 8 | cache prompt_embeds across a session/batch | amortizes text enc | none | pass `prompt_embeds=` | n/a |
| 9 | channels_last / fused QKV (double blocks) | small | none | `model.fuse_qkv_projections()` if present | latency_profile |
| 10 | VAE bf16 + tiling | one-shot, memory | none–low | `vae.enable_tiling()` | peak mem, latency |
| 11 | INT8/4-bit weight-only quant | memory + some latency | medium | TorchAO/bitsandbytes | FID/CLIP |
| 12 | distillation (fewer steps, drop CFG) | up to several× | high (needs training) | separate effort | FID/CLIP + human |

---

## Notes & gotchas per lever

**Precision (bf16 / FP8).**
- Default to **bf16 everywhere** (weights already bf16 on disk). The blocks have a
  `clip(-65504, 65504)` guard that only triggers in **fp16** — prefer bf16 to avoid it
  ([transformer_flux2.py:452,551](../diffusers/src/diffusers/models/transformers/transformer_flux2.py#L452)).
- FP8: target `to_qkv_mlp_proj`, `to_out` (single) and `to_q/k/v/out`, `ff` (double). Keep
  RMSNorm/LayerNorm, RoPE, softmax, and the small embedders in bf16. Per-tensor or per-row scales;
  validate against a bf16 reference on a fixed seed/prompt set.

**Attention backend.**
- Both processors route through `dispatch_attention_fn`
  ([transformer_flux2.py:27,158,294](../diffusers/src/diffusers/models/transformers/transformer_flux2.py#L158)).
  Try FlashAttention-2/3 vs cuDNN SDPA vs the default. QK is RMSNorm'd before RoPE — fine for all
  kernels. No mask in txt2img ⇒ can use the densest/fastest path; **sequence packing/varlen** only
  matters if you batch variable-length prompts.
- At 1024² attention is ~19 % of FLOPs; the win from a better kernel grows at ≥1536².

**Doing fewer forwards (the highest-leverage class).**
- **CFG batching (#2)** is the cleanest 2×-class win with zero quality change. Verify cond and
  uncond share `img_ids`/`latent_model_input` (they do) and only `encoder_hidden_states`/`txt_ids`
  differ; both text streams are padded to 512 so they batch cleanly.
- **Step reduction (#5):** FlowMatchEuler with dynamic `mu`. Sweep N∈{50,40,32,28,20} and the
  `shift` to find the quality cliff. Combine with #6.
- **Step caching (#6):** `cache_context("cond"/"uncond")` already wraps each forward
  ([pipeline:842,857](../diffusers/src/diffusers/pipelines/flux2/pipeline_flux2_klein.py#L842));
  diffusers `CacheMixin` supports caching transformer block outputs between similar timesteps.
  Tune the similarity threshold against FID/CLIP.

**Text encoder (one-shot, but free wins).**
- Only Qwen3 hidden states `[9,18,27]` are consumed ⇒ **layers 28-36 are dead compute**
  ([pipeline:215,256](../diffusers/src/diffusers/pipelines/flux2/pipeline_flux2_klein.py#L256)).
  Truncating the Qwen3 forward after layer 27 gives bit-identical embeddings and ~25 % less text
  encoder work. (Implementation: early-exit the encoder, or a thin wrapper that stops at layer 27.)
- Cache `prompt_embeds` and reuse across images / a UI session (`encode_prompt` accepts
  `prompt_embeds=`).
- The empty-string negative prompt embedding is constant — **precompute it once**.

**Memory / layout.**
- Transformer bf16 = 7.75 GB; Qwen3 ~8 GB; both fit on H100 alongside activations at 1024².
  `model_cpu_offload_seq` exists but **disable offload** when everything fits (offload adds H2D/D2H
  stalls). For batched/high-res, consider keeping only the transformer resident during the loop.
- Try `channels_last` and `model.fuse_qkv_projections()` (double-stream blocks declare a fuse path;
  single-stream QKV is already fused).

**VAE.**
- Decode runs once; cost is small vs 100 transformer forwards. Use bf16; `enable_tiling()` only if
  you hit memory at high resolution (it changes outputs slightly at tile seams).

---

## Suggested measurement protocol

1. **Baseline:** bf16, no compile, CFG on, 50 steps, 1024². Record wall-clock (median of N),
   peak VRAM, and a quality reference (fixed seeds × prompts → FID vs a held set + CLIP score).
2. Apply levers **one at a time**, re-measure latency and quality delta.
3. Gate every quality-affecting lever (#3,5,6,11,12) on an explicit FID/CLIP budget.
4. Keep an A/B image grid (same seeds/prompts) for human spot-checks.

Tooling: `scripts/viz/viz_latency_profile.py` (per-block timing, `--compile`, `--profiler`),
`scripts/02_count_params_flops.py` (FLOP scaling), `scripts/04_trace_pipeline_flow.py` (verify a
modified pipeline still flows correctly).
