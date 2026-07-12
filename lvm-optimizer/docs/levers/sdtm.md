# SDTM token merging — `merging/sdtm`

Post-training, fine-tuning-free **token merging** for Flux2 transformers,
implementing *Attend to Not Attended: Structure-then-Detail Token Merging for
Post-training DiT Acceleration* (CVPR 2025) adapted to
`Flux2Transformer2DModel` (FLUX.2-Klein). Merges redundant **image tokens**
before each block's attention/MLP and unmerges them after, following the
denoising priors:

- **Structure stage** (first `switch_ratio` ≈ 40% of steps): *SSM* — the most
  self-similar 2×2 windows (plus a merge-frequency prior) are merged to one
  token each, before **attention and MLP** of every block.
- **Detail stage** (remaining steps): *FIDM* — the attention-map-free variant of
  the paper's IDM from the official repo (SDPA never exposes attention maps):
  one "attentive" dst per window (highest steps-since-last-merged), most-similar
  src tokens merged into their best dst, before **MLP only** — attention stays
  exact.
- **CRA**: the per-step merge ratio follows a cosine descent from
  `ratio+deviation` to `ratio-deviation` (defaults 0.5 ± 0.2).

Status `experimental`, `supported_torch=">=2.8"`, category `merging` (order 3 —
deliberately **before** `cacher`: cachers capture block/transformer forwards at
apply time and must capture the SDTM-patched path). **Approximate**: near-lossless
at paper defaults on SD3-class models (paper: 1.55× with FID unchanged), but
quality degrades as `ratio` grows — always gate with PSNR/SSIM on the H100.

```python
import lvm_optimizer as lvmo

cfg = lvmo.OptimizationConfig(
    extras=[lvmo.SdtmMerge(ratio=0.5, deviation=0.2)],
    # ... backend_flags / vae_tune / prompt_cache / etc.
)
```

Functional API: `apply_sdtm(pipe, **knobs) -> SdtmHelper | None`,
`disable_sdtm(pipe)` (in `src/lvm_optimizer/merging/sdtm.py`; the numeric core is
`merging/_sdtm_core.py`, imported lazily so package import stays torch-free).

## Config

| Field | Default | What it does |
|---|---|---|
| `ratio` (base) | `0.5` | Basic fraction of image tokens to merge. |
| `deviation` | `0.2` | CRA amplitude: per-step ratio goes `ratio+d → ratio-d` (cosine). |
| `switch_step` / `switch_ratio` | `None` / `0.4` | Last structure-stage step index; `None` derives `int(switch_ratio*steps)` per generation from the real step count (via the `set_timesteps` hook). |
| `sx`, `sy` | `2`, `2` | Merge window; the token grid must divide by it. |
| `a_s` | `0.05` | Weight of the frequency prior in the SSM window score. |
| `use_rand` | `True` | Randomize the kept token inside each merged window. |
| `pseudo_merge` | `False` | Prune instead of average (ablation). |
| `mcw` | `0.2` | Unmerge fusion: merged rows = `mcw·new + (1-mcw)·cached`. Inert unless caches exist (`protect_steps_frequency` / `cache_each_step`). |
| `protect_steps_frequency` | `None` | Every k-th step runs unmerged and refreshes the per-layer feature caches. |
| `protect_layers_frequency` | `None` | Every k-th layer (and the last) runs unmerged. |
| `protect_first_layers` | `0` | First k layers run at the minimum ratio (paper protects the first ~4). |
| `protect_step_zero` | `True` | Bypass step 0 (token redundancy is low right after noise init — paper §3). |
| `single_stage2_mode` | `"split"` | Detail-stage handling of the fused single-stream blocks (below). |
| `round_to` | `16` | Merge-count quantization: GEMM-friendly shapes **and** bounds the distinct sequence lengths `torch.compile` sees. |

## Flux2-specific mechanics (why this isn't the SD3 reference verbatim)

1. **RoPE**: Flux2 applies rotary embeddings per token *inside* the attention
   processors. Whenever tokens are merged before attention, the rotary cos/sin
   tables are gathered to match (`[unm, dst]` order; a merged window inherits its
   dst token's rows — ≤1 latent cell of positional error, structure stage only).
2. **Batch-shared plans**: diffusers' `apply_rotary_emb` only accepts `[S, D]`
   tables, so merge plans are computed once per block on the batch-mean metric.
   Exact for Klein's separate-call CFG (each forward is effectively batch-1);
   see the `batched_cfg` note below.
3. **True CFG step tracking**: Klein-base runs two transformer forwards per step.
   Step boundaries are detected from the timestep value; frequency state and
   unmerge caches are keyed per stream (0=cond, 1=uncond).
4. **Fused single-stream blocks** (20 of Klein's 25): attention and MLP share
   `to_qkv_mlp_proj`/`to_out`. Stage I merges the whole block input. Stage II
   (`single_stage2_mode`):
   - `"split"` (default): the fused projections are decomposed
     (concat-linear ≡ sum of split linears — mathematically exact); attention
     runs full length, only the MLP branch (~69% of block linear FLOPs) sees
     merged tokens. Falls back to unmerged compute (with one warning) if the
     fused weights are not plain tensors (e.g. fp8-quantized).
   - `"full"`: merge the whole block in stage II too (faster, riskier).
   - `"skip"`: no stage-II merging in single blocks (most conservative).
5. **Auto-disable guards**: merging is inert (pipe behaves exactly like the
   unpatched original) whenever the layout isn't a plain single-image t=0 grid
   (reference-image conditioning), the grid doesn't divide by the window, the
   scheduler hook never armed a run (custom loops — call
   `pipe._sdtm_helper.arm(steps)` manually), or the step/layer is protected.

Per-generation arming/reset uses the house `scheduler.set_timesteps` hook
(chain-safe, same convention as FoRA's `CacheHelper`), which also supplies the
*real* step count for the CRA schedule and the stage switch.

## Interactions (rules pre-wired in `orchestrator._COMPAT_RULES`)

| Lever | Severity | Why |
|---|---|---|
| `aoti` | error | Data-dependent index selection + per-step token counts; torch.export rejects it. |
| `cudagraph` | error | Capture bakes in one sequence length; SDTM's changes every step. |
| `compile` | warn | Works, but per-step lengths mean dynamic shapes/recompiles; `round_to` bounds the shape count. Measure. |
| `step_cache` | warn | Its duplicated forward body bypasses the SDTM transformer wrapper → merging stays inert. Use `fora` instead (block-level cache captures the merged path correctly). |
| `batched_cfg` | warn | Cond+uncond share one batch-mean merge plan; quality unvalidated. |
| `fp8` | warn | Quantizes the fused single-block weights that `"split"` mode decomposes → built-in fallback to unmerged single blocks in stage II (reduced win). Exclude `to_qkv_mlp_proj`/`to_out` from fp8, or use `"full"`/`"skip"`. |

Composes freely with: `sageattn2`/`spargeattn2` (SDTM shrinks the sequences those
kernels see), `fora`, `cfg_cache`, `controlnet_cache`, `prompt_cache`,
`mod_cache`, `lora_fuse`, `backend_flags`, `vae_tune`, `olss`.

## Expected magnitude & validation

At 1024² / 50 steps (4096 image + 512 text tokens), defaults merge ~⅔ of image
tokens through attention+MLP for the first ~21 steps and run merged-MLP-only for
the rest — paper-equivalent settings gave **1.3–1.55×** on SD3-Medium with FID
roughly unchanged. Plan building costs a few small GEMMs per block per forward.

H100 validation order: (1) `pseudo_merge=False`, defaults, PSNR/SSIM + visual
check vs baseline; (2) sweep `ratio` 0.3/0.5/0.7 and `single_stage2_mode`;
(3) only then stack with the turbo-profile levers. Standalone (non-lever)
reference implementation and deeper analysis:
`/home/gtm/2026/mmdit_pruning/sdtm_flux2/` (`INTEGRATION_PLAN.md`).
