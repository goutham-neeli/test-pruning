# Deep Dive: Concrete Ideas (I1–I8)
### Second pass over every live axis — with corrections, killed ideas, and a unifying thesis

> ⚠️ **REVISED 2026-12-03 after adversarial debate — see [`09_debate_revision.md`](09_debate_revision.md).** **I1 is killed** (recompute costs ~80–100× more FLOPs and moves more bytes) → replaced by **I1′, the lever × sequence-length transfer map**; **I2's evidence was misattributed** (HTG mlp.fc1, not an output head) → becomes a head-only fold test; **I4's headline is killed**; I5's "weight quant independent of activation precision" is false as stated; I6 demoted.

> Read after `04_research_proposals.md` (P1–P8) and `07_lvm_directions.md` (L2–L7). This file is
> the *next* layer down: specific mechanisms, with the arithmetic done and the prior art checked.
> Same tags: `[MEASURED]` / `[DERIVED]` / `[HYPOTHESIS]` / `[GAP]`.

---

## 0. Corrections first

### C1 — Retracting the "batched candidates are cheap on an NPU" claim

Last pass I claimed that HMX's 32×32 tiles leave **31 of 32 rows idle**, so batching best-of-N
candidates would be nearly free. **That is wrong for diffusion.** The `[1,32]×[32,32]` tile
underutilisation is an **LLM-decode** phenomenon — batch 1, *one* token, so M=1.
`[MEASURED: arXiv 2509.23324]` A diffusion forward pass has **M = S ≈ 1024–4096 tokens**, so the
activation matrix already fills 32–128 full tiles. **Batching candidates does not recover any tile
utilisation; it scales cost linearly.**

What survives, weakly: batching **amortises weight DMA**. `[DERIVED]` A 600M model at W4 streams
~300 MB of weights per step; at ~68 GB/s LPDDR5X that's ~4.4 ms against a 66 ms step — a **~7%
ceiling**, and CFG already gives you batch 2. Not a paper.

The real NPU-specific twist for L5 is different and better — see **I6**.

### C2 — Three ideas I generated, then killed on prior art

Recording these so nobody re-derives them:

| Idea | Killed by | Precise residue that *is* still open |
|---|---|---|
| Reuse reference-image **K/V across denoising steps** in editing (they're clean and fixed) | **OminiControl2**, **KV-Edit**, AnchorCache, "Beyond Attention Masks" — and **Black Forest Labs ships it**: `flux.2-klein-9b-kv` has `forward_kv_extract` (step 0) + `forward_kv_cached` (steps 1+). Official speedups **1.21×–2.66×**. | Whether it helps **at all on an NPU** → this is **I1**, and it became the best idea in this file. |
| **Role-asymmetric** pruning of reference vs target tokens | **ToPi** (`2602.01609`): offline sensitivity analysis finds pivotal attention layers, an influence metric prunes context tokens, temporal update strategy; **>30% speedup**, training-free. Also "Keep The Essentials" (`2606.23682`). | Prune to a **VTCM budget** rather than to a FLOP target — i.e. the *stopping criterion*, not the *ranking*. Narrow but real. |
| **MLA / latent KV compression** for video diffusion | **VideoMLA** (`2605.30351`): shared content latent + head-shared decoupled 3D-RoPE key, **−92.7% per-token KV memory per cached layer**, Wan2.1-T2V-1.3B, minute-scale. | They sweep `d_c` for *quality* and note `d_c=64` "loses fine-grained details". Nobody has sized `d_c` to a **hardware** budget → **I4**. |

Lesson for the handoff: in this field the obvious idea is usually taken within ~6 months. The
durable edge is **the hardware constraint**, not the mechanism.

---

## 1. The unifying thesis: **compile-time adaptivity**

Every live proposal turns out to be the same move, and it's worth naming because it makes the whole
programme one argument rather than eight papers.

> **A statically compiled NPU graph forbids runtime adaptivity** — no dynamic shapes, no
> data-dependent branching, no runtime-computed quantisation scales, no runtime cache-policy
> decisions. `[MEASURED]` *"Dynamic control flow inside compiled models is not supported on
> static-graph edge NPUs."*
>
> **Therefore every adaptivity that GPU-era methods express at runtime must be re-expressed at
> compile time** — as a finite set of specialised graphs, folded constants, or an out-of-graph
> host-side gate.

| GPU-era method | Its runtime adaptivity | Compile-time re-expression | Where |
|---|---|---|---|
| Per-timestep quantisation scales | scale computed/selected per step | **fold modulation into per-step weights** | P1-M1 |
| Dynamic / per-token activation quant | min-max per tensor per step | **bounded-range architecture** | P1-M2, I2, I3 |
| Adaptive best-of-N, early exit | branch on a verifier score | **finite pre-compiled graph set + out-of-graph gate** | **I6** |
| Feature / KV caching | runtime cache-vs-recompute policy | **compile-time choice by memory budget** | **I1** |
| Dynamic token pruning | per-step token count | **fixed pruning schedule sized to VTCM** | L3 |
| Phase-dependent behaviour (unified models) | runtime mode switch | **two graphs, one weight set** | **I5** |

There's precedent for the pattern in detection — SeaSkip runs a TinyGate as a *separate static
subgraph* with a host orchestrator, "does not require dynamic control flow inside an OM model" —
but **nobody has applied it to generative models.** This framing is worth a position-paper intro or
the spine of a dissertation-scale programme.

---

## 2. I1 — **Caching Is Not Free**: re-evaluating diffusion acceleration levers on a memory-constrained NPU ⭐ *best new idea*

### The claim
The entire diffusion-acceleration literature trades **compute for memory**: feature caching, step
caching, KV caching, CFG caching. On a GPU with 80 GB of HBM and 3 TB/s that trade is almost always
a win. **On a phone, with 8 MiB of VTCM and ~68 GB/s of shared LPDDR, it may be net-negative** —
and nobody has checked. A survey of cache methods for diffusion exists covering dozens of
techniques; **every one is GPU-evaluated.**

### The arithmetic that makes it bite

Take FLUX.2-Klein editing with one 1024² reference. `[DERIVED]`, parametric:

```
cache_bytes = 2 (K,V) × S_ref × D × L × bytes_per_element
```

With `S_ref ≈ 4096` tokens, `D = 3072`, `L ≈ 25` blocks:

| precision | 1 reference | 4 references |
|---|---|---|
| bf16 | **1.26 GB** | 5.0 GB |
| INT8 | **629 MB** | 2.5 GB |

Against **8 MiB of VTCM** that is **~75× over** at INT8 for a single reference. So the cache is
unavoidably DRAM-resident, and **every denoising step must stream all of it**:

```
629 MB / 68 GB/s  ≈  9.3 ms per step   (1 ref, INT8)
                  ≈  37 ms per step    (4 refs, INT8)
```

against a ~66 ms step. Caching wins only if the compute it saves exceeds that, plus the VTCM
pressure it adds.

> **Verify the config before quoting:** D and L above are from the *Klein-base-4B* facts in your
> notes; the `klein-9b-kv` variant will differ. The *shape* of the argument doesn't change, but the
> numbers must be re-derived for the actual checkpoint.

### The falsifiable prediction ⭐
Black Forest Labs' published GPU speedups for `flux.2-klein-9b-kv` rise as output resolution
**falls** (more reference relative to target): `[MEASURED: flux2 docs, copied to papers/flux2_klein_kv_cache.md]`

| #Refs | 512² | 768² | 1024² | 1440² |
|---|---|---|---|---|
| 1 | 1.78× | 1.57× | 1.40× | 1.21× |
| 4 | 2.66× | 2.44× | 2.22× | 1.85× |

`[HYPOTHESIS]` **On an NPU this trend should flatten or invert.** The saved compute shrinks with
output resolution, but the KV streaming cost is fixed by the *reference* size — so at 512² output
with 4 refs, where the GPU gets its best result (2.66×), the NPU should get its **worst**. If that
holds, it is a clean, surprising, single-figure result that re-ranks a shipped optimisation.

### Why this is unusually well-suited to you
**You already have the entire lever suite implemented** in `lvm-optimizer` — FORA, ZEUS,
`step_cache`, `cfg_cache`, `prompt_cache`, `mod_cache`, `controlnet_cache`, plus SDTM token
merging. The study is mostly *running code you've written* against a profiler.

And it has a clean a-priori split worth stating as the paper's hypothesis:

- **Token-reduction levers** (SDTM, pruning, token merging) *reduce* the working set → should
  transfer to NPU, possibly better than on GPU.
- **Feature-caching levers** (FORA, step/KV/controlnet caches) *grow* the working set → should
  transfer poorly, or invert.
- **Step-skipping levers** (ZEUS) add almost no memory → should transfer cleanly.

That three-way split is the result. Either it holds (clean design rule) or it doesn't (also
interesting).

### Experiment
Extend E4's microbenchmarks with a **bytes-moved counter** alongside latency. For each lever:
`{ms/step, DRAM bytes/step, peak working set, quality}` on HTP and Exynos. Plot the GPU speedup
against the NPU speedup for the same lever — a scatter that doesn't lie on `y=x` *is* the paper.

**Risk:** low. **Effort:** low — code exists. **Novelty:** high, and nobody is looking.
**Patent:** moderate — "selecting among compute-reuse strategies by on-chip memory budget at
compile time".

**Venue.** MLSys / EMDL. A strong, self-contained first paper that needs no training at all.

---

## 3. The P1 "stationarity kit" — I2 and I3

P1-M1 (fold modulation) and P1-M2 (bounded modulation) handle the dominant term. Two more
mechanisms complete the package, and a kit is a better paper *and* a better patent than one trick.

### I2 — Output-head detimestepping
`[MEASURED]` FraQAT ran *"all linear layers at W4A8 **except the last layer** which runs in
W4A16"*, calling it "a good compromise". They don't explain why. `[HYPOTHESIS]` The reason is
structural: the output head's activations carry the prediction magnitude, which scales with the
noise level — and the diffusion-quantisation literature independently reports that the activation
median *"is around 10 at the early denoising stage, and decreases to ~3 as timestep gets smaller"*.

`[DERIVED]` A 3× range swing costs `log₂3 ≈ 1.6 bits` of effective precision for a single static
scale. At A8 that leaves ~6.4 effective bits before you've even considered channel outliers.

**Fix:** have the network predict a **scale-normalised** target and apply the timestep-dependent
scalar **outside** the quantised graph (one FP multiply on the output tensor, which is tiny). The
head's activation range becomes timestep-invariant and should move to A8.

Tiny change, tests directly against a *published, unexplained* failure, and it's the kind of result
that is immediately adopted. Do it as part of E2.

### I3 — Bounded residual stream
`[HYPOTHESIS]` Residual-stream magnitude grows with depth, so late blocks need a wider static scale
than early ones, and a per-tensor scale wastes range. **Fix:** per-block residual scaling
(`1/√L`, or a learned bounded gate) so the stream's range is depth-invariant by construction.
Zero inference cost. Diagnosable straight from E1's atlas — if plot 1 shows range rising
monotonically with depth, this is worth doing; if it's flat, skip it.

### The kit, as one contribution
> **bounded modulation (M2) + folded per-step modulation (M1) + detimestepped output head (I2) +
> bounded residual stream (I3) + QK-norm (already standard in FLUX/SD3.5)**
> = a diffusion transformer whose activation statistics are **invariant to timestep and depth by
> construction**, so a single static per-tensor scale per tensor is sufficient, and A8W4 — the most
> aggressive mode with an 8-bit activation path — is reachable without calibration tricks.

That is a clean paper title and a strong independent patent claim with four dependent mechanisms.

---

## 4. I4 — Is mobile autoregressive video feasible at all? The VTCM envelope

### The claim
Before anyone builds a mobile AR-video model, somebody should establish whether the memory
arithmetic permits it. **Nobody has.** This is a short, high-value analysis paper of the form
*"here is the feasible region, and here is where it meets the quality cliff."*

### The derivation
`[DERIVED]` VTCM budget for a rolling KV cache, after staging overhead (~6 MiB usable):

```
2 · S_ctx · D_kv · bytes  ≤  6 MiB
```

At `D = 1536`, INT8: `S_ctx ≤ ~2050 tokens` — **for one layer**. At ~640 tokens per 320×512 frame
that is **~3.2 frames of context, one layer at a time.** Full-context, all-layer residency is
off by two to three orders of magnitude. **Mobile AR video is DRAM-bandwidth-bound on the KV cache,
not compute-bound** — which is the opposite of how every AR-video paper frames it.

### Where it gets interesting
VideoMLA cuts per-token KV by **92.7%**, which moves `S_ctx` to ~28k tokens/layer — i.e. **~44
frames of context on-chip, one layer at a time.** So the question becomes sharp and answerable:

> **Is the `d_c` that makes the cache VTCM-resident above or below VideoMLA's quality cliff?**
> They report `d_c=64` already "loses fine-grained details". If the VTCM-feasible `d_c` is below
> 64, mobile AR video needs something other than latent-KV compression. If it's above, the recipe
> is settled and someone should just build it.

A yes/no answer to a question that gates a whole research direction, obtainable from arithmetic
plus one quality sweep on a public checkpoint. **Pair it with L2's MobileWan-vs-HMX microbenchmark**
and you have a complete, cheap, well-defined paper on the feasibility of mobile AR video.

**Risk:** low. **Effort:** low-medium. **Novelty:** high (the framing, not the mechanism).

---

## 5. I5 — Phase-conditional static quantisation for unified models

### The mechanism, concretely
A unified understanding+generation model has three phases: **image-understanding prefill**,
**text decode**, **image-generation steps**. They share one backbone but have different activation
statistics — and critically, **the phase is known at graph-selection time, not per step.** So
phase-conditional static scales are **deployable**, unlike the timestep-conditional scales that
`01_npu_cost_model.md` §6 rules out. This is P1's algebra with none of the per-step weight blow-up.

### The deployable configuration
`[DERIVED]` **Weight quantisation is independent of activation precision**, so:

- one **W4 weight set**, shared;
- **graph A**: understanding/prefill at **A16** — one pass, so the 2× HMX penalty costs little, and
  A16 buys accuracy where quantisation is hardest to control;
- **graph B**: generation at **A8** — N passes, where the 2× matters.

Two compiled graphs, one set of weights, selected by the host. This is directly buildable today and
is the natural sequel to QUAD's "LoRA weights as runtime inputs" trick — **building on your
competitor's result rather than racing it.**

**Risk:** medium (needs a unified checkpoint — Mobile-O or similar). **Attaches to:** P1 as an
extension, so it's cheap once P1 exists.

---

## 6. I6 — Compile-time test-time scaling (replaces the retracted L5 twist)

### The claim
Every test-time-scaling method for image generation is **adaptive at runtime**: Verifier-Threshold
"automatically reallocates test-time compute" (**2–4×** compute reduction at equal GenEval); early
rejection branches on a score. `[DERIVED]` **All of it is undeployable on a static NPU graph**, for
exactly the same structural reason per-timestep quantisation scales are: it requires
data-dependent control flow.

This is the same wall as P1, hit by a different method family — which is what makes the
compile-time-adaptivity thesis (§1) more than a slogan.

### The mechanism
Re-express adaptive allocation as compile-time structure:
1. **A finite pre-compiled graph set** — e.g. `{1 candidate × 8 steps, 2 × 4, 4 × 2}` — chosen once
   per request by a host-side decision, not mid-graph.
2. **An out-of-graph gate**: a tiny **latent** verifier (`2603.22492` — latent verifiers are the
   on-device-feasible kind; a pixel-space VLM verifier is not) compiled as its **own** static
   subgraph, with the host orchestrator deciding whether to continue. The SeaSkip pattern, applied
   to generation.
3. **Early exit as masking, not branching** — if you must decide inside the graph, implement
   rejection as a multiply-by-zero on a fixed-shape tensor so the graph stays static. Costs the
   compute but keeps the graph compilable; measure whether that's ever worth it.

### What makes it publishable
The question *"given a 1-second latency budget on an NPU, how do you allocate between steps,
candidates and verification — subject to the allocation being decidable at compile time?"* is
novel, well-posed, cheap (public checkpoints, no training), and the constraint is the interesting
part. **Risk:** low. **Effort:** low.

---

## 7. I7 — Banding-aware decoder quantisation

### The claim
The latent decoder is quantised against MSE/SQNR, but **the failure mode users see is banding and
colour shift in smooth regions** — sky, skin, gradients. Those are exactly the regions where MSE is
smallest and perceptual damage is largest. `[GAP]` There is a mature **banding-detection**
literature (BBAND, FS-BAND, CBAND, a chromatic-banding visual model) and **nobody has used any of
it as a quantisation objective.**

Supporting observation from the HDR literature: `[MEASURED]` *"directly relying on the VAE decoder
to expand dynamic range invites banding and gamut misplacement because the decoder is optimised for
in-distribution tones."* And banding is *"exacerbated by scaling down the bit-depth of the chroma
channel"* — which is precisely what per-tensor activation quantisation does, blind to channel role.

### Why the decoder is the right place for a perceptual objective
`[DERIVED]` The decoder runs **once per image**, not once per step — so unlike the backbone there is
**no error accumulation**. Its precision requirement is therefore set purely by **perceptual
visibility**, not numerical stability. That is a different optimisation problem from the backbone's,
and it licenses a perceptual objective that would be unjustifiable mid-trajectory.

### Method
Use a no-reference banding predictor as a **constraint** during PTQ/QAT layer-selection and
scale-search for the decoder: minimise bits subject to `banding_score ≤ τ` and `ΔE ≤ τ'`, rather
than minimising MSE. Report banding score and ΔE2000 alongside PSNR — metrics this literature never
reports.

**Risk:** low. **Effort:** low. **Immediately useful at work** — you have certainly seen this
artefact. **Attaches to:** P4, and shares its metric with L3's unedited-region fidelity question.
**Patent:** decent — a perceptual-constraint-driven quantisation method for generative decoders.

---

## 8. I8 — Receptive-field-bounded decoder for tiled on-chip decoding

### The gap in P4 as originally written
P4 proposed tiled decoding with a halo sized to the receptive field. `[DERIVED]` **For a deep
convolutional decoder the receptive field is hundreds of pixels**, so the halo dominates the tile
and tiling buys little — you recompute most of the overlap. **Tiling only pays if the decoder is
*designed* for a small receptive field.**

That inverts the contribution: the interesting claim isn't "tile the decoder", it's **"bound the
decoder's receptive field so that tiled, on-chip-resident decoding is cheap"** — a co-design claim
with a hard constraint, which is both a better paper and a much better patent claim than tiling
alone.

### Method
Measure accumulated receptive field per stage for SANA's DC-AE decoder, SDXL's VAE and
`AutoencoderKLFlux2`. Then constrain it: fewer/narrower conv stages, more upsampling, locality
restricted per stage, with distillation from the original decoder to preserve the generative latent
space (Neodragon's Asymmetric Decoder Distillation, reused). Report **halo overhead vs tile size**
and **peak live footprint vs output resolution** — the win is that footprint becomes *independent*
of output resolution, which is what makes 4K decode possible on-chip at all.

**Risk:** low. **Effort:** medium. **Patent:** strong — see `06_patent_angles.md` claim C, now
with the receptive-field bound as the inventive limitation rather than tiling per se.

---

## 9. Ranking the new ideas

| | Idea | Novelty | Risk | Effort | Attaches to | Needs training? |
|---|---|---|---|---|---|---|
| **I1** | **Caching is not free on an NPU** | ★★★★★ | Low | **Low** (your code) | standalone paper | **No** |
| **I2** | Output-head detimestepping | ★★★★☆ | Low | **Very low** | P1 / E2 | No |
| **I4** | VTCM envelope for AR video (feasibility) | ★★★★☆ | Low | Low-med | L2 | No |
| **I7** | Banding-aware decoder quantisation | ★★★★☆ | Low | Low | P4 | No (PTQ) |
| **I6** | Compile-time test-time scaling | ★★★★☆ | Low | Low | L5 | No |
| **I8** | Receptive-field-bounded decoder | ★★★☆☆ | Low | Med | P4 | Distillation |
| **I3** | Bounded residual stream | ★★★☆☆ | Low | Low | P1 / E3 | Fine-tune |
| **I5** | Phase-conditional static quantisation | ★★★★☆ | Med | Med | P1, L4 | Maybe |

**Note that seven of eight need no pretraining**, and I1/I2/I4/I6/I7 need no training at all. That
is deliberate: the binding constraint on this programme is GPU-hours, so the ideas are chosen to
put the novelty in the *hardware framing* rather than in a model you have to train.

### What I'd actually do, in order
1. **I2** inside E2 — hours of work, tests a published unexplained failure.
2. **I1** as the first standalone paper — your `lvm-optimizer` levers plus a bytes-moved counter.
3. **I4 + L2's microbenchmark** — the "is mobile AR video possible" paper, pure analysis.
4. **I7** — immediately useful at work, cheap, and nobody has connected the two literatures.
5. Then **P1's full stationarity kit** (M1+M2+I2+I3) as the flagship architecture paper.

→ `HANDOFF.md` for the consolidated picture.
