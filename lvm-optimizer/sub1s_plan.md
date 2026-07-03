# E2E Plan: FLUX.2‑Klein‑4B → sub‑1s on H100

> Optimization‑lever plan for `lvm-optimizer` targeting `FLUX.2-klein-base-4B`.
> Current state: **2.6s** baseline → **1.5s** with (torch.compile + sageattn2 + FoRA +
> RoPE caching + QKV fusion). Goal: **< 1s** on H100, lossless / near‑lossless only.

---

## 1. Where the current 1.5s goes (and what's actually in this tree)

**Model facts** (from `FLUX.2-klein-base-4B/transformer/config.json`): 5 double‑stream
(MMDiT) blocks + 20 single‑stream blocks, 24 heads × 128 head‑dim = 3072 hidden,
`mlp_ratio` 3.0, 4 RoPE axes (θ=2000), `guidance_embeds=false`. At 1024² that's
~4096 image tokens + text tokens.

**Critical finding — this is a true‑CFG model.**
`pipeline_flux2_klein.py` sets `do_classifier_free_guidance = guidance_scale > 1 and
not is_distilled`, default `guidance_scale=4.0`. So the base variant runs **2
transformer forwards per step** (cond + uncond) → up to 100 forwards for 50 steps.
The denoise loop is ~80–85% of wall time; VAE decode + text encode are one‑shot tails.

**What's implemented in THIS tree** (`lvm-optimizer/`):

- ✅ `compiler/compile` — regional `compile_repeated_blocks`, `max-autotune`. Attempts
  `pipe.fuse_qkv_projections()` best‑effort (`compiler/compile.py`).
- ✅ `attention/sageattn2` — vendored sm_90 FP8‑PV / INT8‑QK kernel, JIT‑built
  (`attention/sageattn.py`).
- ✅ `cacher/fora` — Python `block.forward` wrapping, interval caching, CFG‑aware cache
  keys (`caching/fora.py`).
- ⚠️ `sampler/olss` — stub (and it's lossy/step‑reducing, so out of scope for the
  "lossless" goal).
- ✅ `compiler/aoti` — but incompatible with fora + sageattn2 (export can't trace them),
  so not on the <1s path.
- ❌ **No RoPE‑caching lever** and **no dedicated QKV‑fusion lever** exist here. The 1.5s
  "updated version" has these; this tree does not. So part of the work is **parity**,
  part is **net‑new**.

The reserved‑but‑empty `quantizer` category (order 3, before compiler) in `config.py`
is the hook for the biggest new lever.

---

## 2. The budget: closing 1.5s → <1s

Estimated share of the 1.5s and what each lever recovers:

| Lever | Type | Mechanism | Est. saving |
|---|---|---|---|
| **FP8 linear quant** (new `quantizer/fp8`) | near‑lossless | H100 FP8 tensor cores at ~2× bf16 on the GEMM‑bound linears (65–75% of loop) | **~0.25–0.35s** |
| **CUDA‑graph / graph‑break removal** | lossless | kill per‑kernel launch overhead + fora/sage‑induced breaks at batch‑1 | **~0.12–0.18s** |
| **Batched CFG** (cond+uncond as batch=2) | lossless | 1 forward instead of 2; larger‑M GEMMs, half the launches | **~0.10–0.20s** |
| RoPE cache + QKV fusion + VAE compile + backend flags | lossless | small one‑time / per‑step overheads | **~0.05s** |

FP8 + graph‑break removal + the lossless tail already lands ~1.0s; batched CFG (or a
marginally higher FoRA interval) puts it **under 1s** with margin. FP8 is the linchpin —
everything else is supporting.

---

## 3. Lever plan (prioritized)

### Tier 0 — Lossless parity + free wins (do first, low risk)

**0a. `hardware`/backend tuning step** (orchestrator, once): set
`torch.backends.cuda.matmul.allow_tf32`, `torch.set_float32_matmul_precision("high")`,
`allow_fp16_reduced_precision_reduction`, cuDNN benchmark. Free, lossless.


**0d. VAE decode compile target.** Add `"vae.decode"` to compile targets (the machinery
already supports dotted targets in `compiler/compile.py`). One‑time per image,
lossless‑ish.

### Tier 1 — FP8 dynamic quantization (the headline lever)

**New lever: `quantizer/fp8`.** Dynamic per‑row activation + per‑channel weight FP8
(e4m3) on the block linears only — `to_qkv`, `to_added_qkv`, `to_out`, feed‑forward, and
the single‑block `to_qkv_mlp_proj`/`proj_out`. Keep modulation/embeddings/final
proj/norms in bf16.

- **Mechanism:** torchao `float8_dynamic_activation_float8_weight` (emits
  `torch._scaled_mm`, which Inductor fuses under `torch.compile`). Composes cleanly with
  regional compile.
- **Loss:** typically <1% output MSE with per‑channel scaling — same ballpark as
  SageAttention2, which is already accepted as "near‑lossless." Gate it with the existing
  `QualityGate` (PSNR/SSIM vs bf16 reference).
- **Integration:** add a `quantizer` **slot** to `OptimizationConfig`, wire it into
  `active_levers()` / `to_dict`/`from_dict` (the exact 4‑step recipe is documented in
  `docs/CODEBASE.md`). Order 3 → runs **after** sage/fora, **before** compile. That
  ordering matters: quantize, then let compile autotune FP8 kernels.
- **Optional stretch:** FP8 attention is already covered by sageattn2; no double‑dip
  needed.

### Tier 2 — Overhead elimination (lossless, unlocks the graph)

**2a. Compile‑friendly caching co‑design.** Today FoRA replaces `block.forward` with a
Python wrapper doing data‑dependent `if cache_schedule[step]` branching — this forces
**graph breaks / recompiles** under `fullgraph=True` (the orchestrator even warns about
it). Move the cache decision to the **denoise‑loop level** (skip/keep the whole compiled
transformer call per step) so the compiled block graph stays clean and CUDA‑graphable.
Same caching math, fewer/zero breaks. This is where the 0.12–0.18s hides.

**2b. CUDA graphs.** Once 2a removes the breaks, enable cudagraphs (compile
`mode="max-autotune"` graph capture, or `reduce-overhead`). At batch‑1 with 25 blocks ×
dozens of small ops × up to 100 forwards, launch overhead is real. Note the known
tension: sageattn2's kernel wants non‑cudagraph mode — so the design is **cudagraph the
compiled block subgraph, keep the Sage SDPA call as a graph‑safe custom op** (or capture
around it). This is the one lever with real design risk; validate it empirically before
committing.

### Tier 3 — CFG (biggest lossless win *if* the pipeline loops)

**3a. Batched CFG.** If the InOutPipeline runs cond and uncond as two separate
`transformer(...)` calls, batch them into one batch‑2 forward: doubles GEMM M (better
tensor‑core efficiency), halves kernel launches, halves Python overhead. Fully lossless.
**Needs verification against the custom InOutPipeline** — the vanilla pipeline's
structure suggests separate calls, but yours may already batch.

**3b. CFG caching (near‑lossless, optional).** The uncond branch changes slowly;
recompute it less often than cond. Near‑lossless, stackable with FoRA, but only if you
want to push past the 1s margin.

---

## 4. Recommended <1s recipe + new profile

Add a profile (in `profiles.py`), e.g. `"turbo"` / `"sub1s"`:

```python
OptimizationConfig(
    attention = SageAttention2(),                      # existing
    caching   = Fora(cache_interval=2),                # compile-friendly (Tier 2a)
    quantizer = Fp8(exclude=["mod","embed","final"]),  # NEW, Tier 1
    compile   = Compile(mode="max-autotune",
                        regional=True,
                        targets=["transformer","vae.decode"]),
    quality_gate = QualityGate(min_psnr=30, min_ssim=0.95),
)
```

Plus RoPE cache + backend flags applied unconditionally, and batched‑CFG at the pipeline
layer.

---

## 5. Validation & gating

- Every lossy‑ish lever (FP8, sage, fora) gated by `QualityGate` PSNR/SSIM vs a **bf16
  reference image**, with the orchestrator's existing rollback.
- Per‑lever latency deltas via `Optimizer.report()` so we see each lever's real
  contribution on the H100 — no guessing.
- All timing/quality validation happens on the H100 in discrete steps; the code lands
  lever‑by‑lever (no CPU compute during prep).

---

## 6. Implementation sequence (phases)

1. **Phase A (lossless, safe):** backend flags, RoPE cache lever, explicit QKV fusion,
   VAE compile target. Verify parity + small win.
2. **Phase B (headline):** `quantizer/fp8` lever + config slot wiring + `Fp8` config +
   gate. This is the make‑or‑break for <1s.
3. **Phase C (overhead):** compile‑friendly caching (2a), then cudagraphs (2b) — measure
   each; keep whichever survives the sage‑kernel interaction.
4. **Phase D (CFG):** verify the InOutPipeline's CFG structure, add batched CFG; optional
   CFG caching only if needed for margin.
5. New `"turbo"` profile + docs.

---

## 7. Open decisions

Three things change the plan materially — otherwise proceed with the defaults above:

- **FP8 loss tolerance:** OK to accept FP8 linear quant at ~sage‑level fidelity (gated by
  PSNR≥30)? It's the single biggest lever; without it, sub‑1s is very hard while staying
  lossless.
- **Batched CFG:** does the custom InOutPipeline currently run cond/uncond as two separate
  transformer calls, or already batched? (Determines whether Tier‑3a is a free ~0.1–0.2s
  or a no‑op.)
- **torchao dependency:** acceptable to add `torchao` as an optional extra for the FP8
  lever, or hand‑roll a `_scaled_mm` path with no new dependency?
