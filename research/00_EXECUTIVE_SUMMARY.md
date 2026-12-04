# Executive Summary

> ⚠️ **REVISED 2026-12-03 after adversarial debate — see [`09_debate_revision.md`](09_debate_revision.md).** the 56% / 2.3× headline is **unidentified (≈20–85%)**; I1 is **killed**; the new top four are N3, P2 (cost model), I1′ (lever × S map), and a re-centred P1.
**Date:** 2026-12-02 · **Scope:** deep literature review + research directions for (1) on-device-aware
diffusion architectures and (2) a new image-generation paradigm.

---

## 1. The short version

**Your Direction 1 instinct is correct, but your stated reason is the weak version of it.**

You said: *"all models are designed for server NVIDIA GPUs; some ops are fast on Qualcomm NPUs and
cross-attention-like layers are really slow."* True — but "redesign the architecture for mobile and
measure latency instead of FLOPs" has already been done, repeatedly and well: SnapFusion (2023),
MobileDiffusion (2023), EdgeFusion (2024, Exynos), SnapGen (CVPR 2025), **SnapGen++ (Jan 2026,
0.4 B DiT, 1024² in 1.8 s)**, **EdgeDiT (Mar 2026, Samsung RI Bangalore, explicitly for Hexagon +
ANE)**, **Neodragon (ICLR 2026, Qualcomm AI Research, on Hexagon)**. If you write that paper you'll
be the seventh.

**The strong version — the one that is still open — is this:**

> On a mobile NPU, the binding constraints on a diffusion model are **not** FLOPs and **not**
> parameters. They are:
> 1. **Activation quantisability** — can you reach *static, per-tensor* **A8W4**, or are you stuck at A16?
> 2. **Vector-unit op count** — how much work lands on HVX (softmax, norms, modulation, transposes)
>    rather than the HMX matrix unit?
> 3. **On-chip working set** — does the attention K/V fit in 8 MiB of VTCM, or does it thrash?
> 4. **Peak live feature-map footprint** — especially in the decoder, where models don't fail
>    slowly, they fail to compile.
>
> **No published architecture search has ever used these four as its cost function.** All of them
> use `{params, FLOPs, measured latency}` against an FP16 deployment.

And here is the number that makes this concrete:

> **FraQAT (Samsung AI Center Cambridge) deployed SANA-600M at static W4A8 on a Samsung S25U /
> Snapdragon 8 Elite HTP: 66 ms/step, versus 95 ms at W4A16 — a 30.5% gain.**
> Amdahl on that — `G + N = 95`, `0.5G + N = 66` ⟹ `G = 58 ms`, `N = 37 ms` — so at the
> **deployed** A8W4 point: **GEMM = 29 ms (44%), non-GEMM = 37 ms (56%).**
>
> And SANA is already the *most* NPU-friendly public T2I model there is: 1024 tokens at 1024²,
> **no softmax anywhere** (ReLU linear attention), **NoPE**, depthwise-conv local mixing. A
> softmax-attention MMDiT like FLUX.2-Klein is worse.

And — this is the point — **the Amdahl argument is precision-independent.** Improving GEMM
precision never reduces non-GEMM time, so **every further precision step makes the non-GEMM share
larger, not smaller.** (An earlier draft claimed "the precision ladder is exhausted at A8W4",
sourced from Qualcomm's Hot Chips **2023**, v73-era deck. **That was wrong** — current Qualcomm
material says *"INT2, INT4, INT8, FP8 and FP16"* without separating activation from weight
precision, and the one concrete v79 datapoint is weight-side. Corrected in
`01_npu_cost_model.md` §7.1; the thesis survives and strengthens.)

So on the best available starting point, at the most aggressive precision the silicon supports,
**56% of on-device step time is non-GEMM work that no architecture paper treats as a design
variable.** Eliminating it is worth **up to 2.3×** (66 → 29 ms) **at zero FLOP reduction.**
Compare EdgeDiT's 1.65× for −46% FLOPs *with a quality regression*.

**Your Direction 2 as stated ("invent a new paradigm") is the wrong bet.** There are **nine** live
paradigms in 2026, not two, each with a well-funded lab pushing it (see `03_prior_art_paradigms.md`).
The version of Direction 2 worth doing is a question nobody has asked: **which paradigm is
NPU-optimal, and why?** That question is novel, cheap to answer with public checkpoints, and it
*merges* your two directions into one programme instead of two unrelated bets.

---

## 2. The three facts that drive everything

All measured, all cited, all in `01_npu_cost_model.md`:

**Fact 1 — Softmax, not GEMM, is the attention bottleneck on Hexagon.** In a FlashAttention kernel
on Hexagon v79: **softmax 1.87 ms vs matmul 0.28 ms** of a 2.76 ms kernel. Softmax costs 33 ops per
element, **20 of them emulating `exp`** (HVX has no exponential instruction), and runs at 85% of the
vector roofline while the matrix unit sits in a pipeline bubble. A hardware softmax LUT does *not*
fix it. `[arXiv 2610.40039]`
→ *A FLOP in attention costs ~6–7× a FLOP in a weight GEMM. On an H100 the ratio is ~1. FLOP-matched
architecture comparisons are meaningless for NPU targets.*

**Fact 2 — VTCM is 8 MiB and your K/V is 24 MiB.** Hexagon has 1 MiB L2 + **8 MiB TCM**. One layer's
image K/V in SD3.5-Medium is **24.0 MiB**. `[arXiv 2611.19261]`
→ *Derived token budget: **~1–2 k tokens** at D≈1152–1536, and INT8 activations **double** it.
SANA's f32 autoencoder lands at exactly 1024 tokens at 1024²; SnapGen++ sits at 4096 and has to
invent sparse attention to cope. Latent compression is the cure; sparse attention is the symptom
treatment.*

**Fact 3 — The NPU requires static quantisation, and the entire diffusion-quantisation literature
solves the GPU version of that problem.** NPUs need static per-tensor activation scales, per-channel
weights, no dynamic min/max, no online rotations. `[arXiv 2605.20295]` But ViDiT-Q uses dynamic
token-wise scales; TaQ-DiT/TCAQ-DM use **per-timestep** scales; HQ-DM uses **online** Hadamard;
SVDQuant keeps a **16-bit** low-rank branch. None of it compiles. The mechanism is known —
DiT outlier channels are *"AdaLN-related and primarily timestep-modulated"* `[2607.02968]` — and
nobody has drawn the architectural conclusion.
→ *Evidence that this is really binding: **Qualcomm's own** Neodragon shipped at **W8A16 for every
module**, with CLIP/T5 left at FP16, and still only reached **deploy SQNR of 29 / 22 / 24 dB** across
its three MMDiT stages, noting the error "compounds quickly". `[arXiv 2511.06055, Table 9]`*

---

## 3. The single best idea

**P1 — Quantisation-Stationary Diffusion Architecture.** AdaLN is *linear* in the activation, so for
the GEMM that follows it:

```
y = W·(γ(t) ⊙ LN(x) + β(t))  =  (W·diag(γ(t)))·LN(x)  +  W·β(t)
```

For a **few-step** model, `t ∈ {t₁…t_K}` is a **compile-time constant set**. So fold `W·diag(γ(t))`
offline, per step. Then:

- every quantised GEMM sees plain `LN(x)` → unit variance, **timestep-invariant → a single static
  per-tensor scale is correct by construction**;
- the modulation broadcast-multiply, the timestep MLP, and the sinusoidal embedding **leave the
  runtime graph entirely** — all of it HVX work;
- **it is training-free.** Fold, re-quantise with AIMET, measure. A weekend experiment.

Positioning, which matters: **FraQAT and DiTaS attack static-A8 difficulty from the *training*
side; ViDiT-Q/PTQ4DiT/TaQ-DiT from the *calibration* side. Nobody attacks it from the *architecture*
side.** Quantisation-friendly architecture design is routine for CNNs — ReLU6 and h-swish exist
precisely for this reason — and has **never** been done for diffusion.

The memory cost of K folded weight sets is the real objection, and the answer is to fold only the
top-K most timestep-sensitive layers (criterion: `‖γ(t) − mean_t γ(t)‖` per block, which falls
straight out of experiment E1), with a shared-base-plus-low-rank-delta fallback. And there's a
cheaper variant that may be the better paper anyway: **range-constrained modulation**,
`γ(t) = 1 + α·tanh(g(t))`, which bounds the range *provably*, costs nothing at inference, and is
"the ReLU6 of diffusion".

This is also your **strongest patent**: structural, inspectable in a shipped binary, on the
deployment path, and the obvious workaround (per-timestep scales) is exactly what the NPU forbids.

---

## 4. All eight proposals, ranked

| | Proposal | Novelty | Risk | Effort | Patent |
|---|---|---|---|---|---|
| **P1** | **Quantisation-Stationary Diffusion Architecture** — make static A8W4 lossless *by construction*, and delete the HVX work | ★★★★★ | Low | Low (M1 is training-free) | ★★★★★ |
| **P2** | **NPU cost model for generative architecture search** — replace FLOPs with the four real variables | ★★★★☆ | Med | Med-high (grindy) | ★★☆☆☆ |
| **P3** | **GEMM-dense, vector-sparse DiT** — iso-*latency* (not iso-FLOP) Pareto frontier | ★★★★☆ | Med | Med | ★★★☆☆ |
| **P4** | **NPU-native latent decoder** — bounded peak footprint + tiled decode | ★★★☆☆ | Low | Low | ★★★★☆ |
| **P5** | **Which paradigm is NPU-optimal?** — the measurement paper that merges both directions | ★★★★☆ | Low | Low-med | ★★☆☆☆ |
| **P6** | **Few-token binary-latent masked discrete generation, integer-only** — the real "new paradigm" play | ★★★★★ | **High** | High | ★★★★☆ |
| **P7** | **Cross-NPU portability of generative models** (Qualcomm vs Exynos) — uniquely yours | ★★★★☆ | Low | Med | ★★★☆☆ |
| **P8** | **Depth-in-time vs depth-in-space** — is a VTCM-resident looped core ever optimal? | ★★★☆☆ | Med-high | Med | ★★☆☆☆ |

Full write-ups, with prior art each must beat, in `04_research_proposals.md`.

---

## 5. The one non-obvious insight for Direction 2

Among all nine paradigms, **masked discrete diffusion is uniquely NPU-native**, and its efficiency
properties have never been studied:

- fixed sequence length → **one static graph**
- no KV cache → **no dynamic memory**
- with a 1D tokenizer, 64–128 tokens per 1024² image → attention is **trivially VTCM-resident**
- no noise schedule, no timestep-modulated activation ranges → **P1's problem doesn't exist**
- categorical sampling, not Gaussian → **no FP RNG in the graph**
- **and the output space is discrete** → each step commits tokens by **argmax**, so quantisation
  error only matters if it *flips an argmax*. It cannot accumulate as a continuous residual.

That last point is the one worth testing immediately, because it is the exact inverse of what
Neodragon reported:

> `[HYPOTHESIS]` **W4A8 is near-lossless for masked discrete generation and catastrophic for
> continuous diffusion at the same bit-width.**

NVIDIA's Nemotron-Labs-Diffusion-Image (8 B masked discrete, **GenEval 0.90 / DPG 86.9 at 1024 px**)
closed the quality gap mid-2026, so there is now a SOTA paradigm with **zero** efficiency
literature — no quantisation study, no NPU deployment, no mobile model — against the hundreds of
papers accelerating continuous diffusion. That asymmetry is the opportunity, and testing the
hypothesis on the *existing* checkpoint costs you a few weeks, not a year.

---

## 6. Where you have an unfair advantage

Worth being explicit, because it should shape what you pick:

1. **You own the full AIMET → QNN → silicon loop.** Almost every paper above is missing either the
   architecture side (quantisation papers) or the deployment side (architecture papers). The
   patentable surface is exactly where those two meet.
2. **You have two vendors.** Qualcomm *and* Exynos. Nobody has published cross-NPU portability for
   a generative model, and INT8 is provably non-portable even for classifiers (P7).
3. **You already have the levers.** Your `lvm-optimizer` work, the Klein pruning/SDTM/ZEUS ports,
   and the FLUX.2-Klein architecture knowledge are the ablation infrastructure these papers need.
4. **The flagship competitor paper is weak.** EdgeDiT states the right premise and then never acts
   on it: generic compression knobs, no quantisation, undertrained baseline, latency measured
   forward-pass-only. The framing is validated as publishable and the bar is low.

**One caution.** Qualcomm AI Research (Neodragon) and Samsung AI Center Cambridge (FraQAT) are both
active in precisely this space and both patent. Read **FraQAT's claims**, not just its paper, before
you file on P1 — and get the filing/disclosure order right with your employer's IP people *before*
anything goes on arXiv.

---

## 7. Do this next

```
Week 1      E1 — activation non-stationarity atlas (GPU only, no training).
            Per-layer × per-timestep activation ranges for SANA-600M, FLUX.2-Klein-4B, SDXL.
            → The figure that seeds every other experiment. Decides P1-M1 vs M2.
Week 1–2    E0 — reproduce the baseline: SANA-600M static W4A16 / W4A8 on HTP, with the
            HMX / HVX / DMA split per op. Confirms or kills the 56%-non-GEMM estimate.
Week 2+     E4 — op-level microbenchmarks on HTP + Exynos. Start early, runs in background.
Week 3–6    E2 — P1-M1 training-free modulation folding on a 4-step model. The first result.
Month 2–4   E3 (P1-M2 fine-tune, ImageNet-256 sweep) · E5 (decoder footprint audit).
Month 3–5   E6 — paradigm quantisation-robustness shootout. Gates P6.
```

**File provisionals on P1-A and P4-C early** — both are structural, both reduce to practice fast.

**Cheapest sharp experiment in the whole set** (`07_lvm_directions.md` L2): MobileWan puts Wan2.2-5B
on a Snapdragon 8 Gen 5 NPU by reformulating self-attention as a chunk-wise recurrent RNN — which is
precisely the pattern the Hexagon study measured at **3.8% HMX utilisation** (double-activation
GEMMs forcing HVX repacking before every GEMM). Does it escape that because its state is small, or
hit the wall? One microbenchmark, no training, publishable either way. Fold it into E4.

---

## Document map

| File | Contents |
|---|---|
| `01_npu_cost_model.md` | **The technical foundation.** 8 measured facts about Hexagon/Exynos + 7 derived design rules. Read this second. |
| `02_prior_art_ondevice.md` | Direction 1: the timeline, honest teardowns of SnapGen++/EdgeDiT/Neodragon, and 6 ranked holes. |
| `03_prior_art_paradigms.md` | Direction 2: all nine paradigms scored, the compute-shape table, what's actually unclaimed. |
| `04_research_proposals.md` | **The eight proposals**, each with claim / prior art to beat / method / experiments / risk / patent shape. |
| `05_experiment_plan.md` | E0–E6 in run order, with success criteria and what each decides. |
| `06_patent_angles.md` | Claim skeletons ranked by strength; freedom-to-operate picture. |
| `07_lvm_directions.md` | **The wider LVM space** — editing, streaming video, unified understanding+generation, world models. Six live axes ranked (top: **L3 on-device editing**), plus competitive intel on Samsung RIB's two-paper programme and a correction to Neodragon's headline numbers. |
| `08_deep_dive_ideas.md` | **Second pass — I1–I8.** Concrete mechanisms with the arithmetic done; the *compile-time adaptivity* unifying thesis; one retracted claim and three ideas killed on prior art. Top new idea: **I1 "caching is not free on an NPU"**. |
| **`09_debate_revision.md`** | **Two-agent debate outcome — supersedes this summary's ranking and headline numbers.** Transcripts in `debate/`. |
| `HANDOFF.md` | **Consolidated brief** — the ask, decisions on record, file map, ranked shortlist across P/L/I, next actions, competitive landscape, caveats. |
| `papers/BIBLIOGRAPHY.md` | ~70 papers, downloaded as PDF + text, annotated with why each matters. |
