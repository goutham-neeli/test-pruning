# HANDOFF — NPU-Aware Diffusion Models and a New Generation Paradigm
**Revised 2026-12-04.** Everything lives under `/home/gtm/research/`; paths below are relative to that
directory.

> **What changed in this revision.** At the researcher's direction this handoff is narrowed to the
> two directions raised at the start: **(1) an NPU-aware diffusion architecture** and **(2) a new
> generation paradigm**, both seen through the AIMET → QNN → Hexagon/Exynos path. Work built on
> the `lvm-optimizer` library (the I1′ lever-transfer map), reference-KV caching, and the wider-LVM
> axes (editing, streaming video, unified models, world models) are **out of scope here**. §10
> points to them. The verdicts of the debate (`09_debate_revision.md`) are folded in. **Paper
> numbering differs from `09`:** `09`'s "paper 2" (I1′) is dropped, so the stationarity paper is
> paper 2 here. The previous version is kept at `archive/HANDOFF_2026-12-03.md`.

---

## 1. The researcher and the asks

**Day job.** Take large vision models (UNet-based **SDXL**, MMDiT-based **FLUX.2-Klein**), quantise
them with **Qualcomm AIMET**, convert with **QNN**, and deploy them on **Qualcomm Hexagon NPUs**; the
same for **Samsung Exynos NPUs**. In short: float checkpoint → static integer graph → phone NPU.

**Direction 1: an on-device-aware diffusion model.** SDXL/FLUX.2 quality, better latency, designed
*for* mobile NPUs rather than server GPUs. The premise as stated: today's models are shaped by
NVIDIA GPUs; some ops are fast on Qualcomm NPUs and some, such as cross-attention-like layers, are
very slow.

**Direction 2: a new image-generation paradigm.** Beyond GANs and diffusion: as good but faster,
or better.

Plus: find the relevant papers, give directions, and produce paper and patent ideas. The scope
later widened to "Large Vision Models", but this handoff keeps to the two directions above.

### Decisions on record
- **2026-12-02 — energy and thermal: rejected** ("not interested"). Do not re-propose. Parked in
  `07_lvm_directions.md` §8; papers kept in `papers/BIBLIOGRAPHY.md` §F as context only.
- **2026-12-02 — Direction 2 reframed.** Inventing a tenth paradigm against nine well-funded
  incumbents is the lowest-value bet. The question pursued instead is *which paradigm is
  NPU-optimal, and why* (`03_prior_art_paradigms.md` §1, §6).
- **2026-12-03 — the adversarial debate supersedes `00`–`08`** wherever they disagree
  (`09_debate_revision.md`).
- **2026-12-04 — handoff narrowed** to Directions 1 and 2, as above.

---

## 2. Direction 1 — what the NPU actually penalises

This answers the premise directly. The researcher's instinct is right, but the cost isn't
"cross-attention" as such. It is **work that lands on the HVX vector unit instead of the HMX matrix
unit, and any structure that isn't fixed at compile time.**

Tags: `[MEASURED]` = published measurement, `[DERIVED]` = arithmetic from one, `[HYPOTHESIS]` =
needs the bench, `[GAP]` = claimed absence in the literature. **Keep these tags when editing.**

### 2.1 Cheap on Hexagon
- **Weight GEMMs** on HMX (32×32 tiles). Weights are packed and transposed offline, so there is no
  runtime vector work. `[MEASURED: 2610.40039 §5.2.2]`
- **Depthwise and small-group convolution**, **fused activations** and **per-output-channel
  scaling** are all HMX-native. `[MEASURED: papers/hotchips2023_hexagon_npu.pdf]`
- **Static, per-tensor activation / per-channel weight quantisation** is the only granularity the
  NPU handles well. `[MEASURED: Quant.npu, 2605.20295]`

### 2.2 Expensive on Hexagon
| Cost | Evidence | Status after debate |
|---|---|---|
| **Softmax runs on HVX, which has no `exp` instruction** | FlashAttention on v79, S=1024: softmax **1.87 ms** vs HMX matmul **0.28 ms** of a **2.76 ms** kernel. Softmax costs 33 ops/element, 20 of them emulating `exp`. A hardware LUT does not remove the pipeline bubbles. `[MEASURED: 2610.40039]` | Holds, but it is LLM prefill at head_dim 64 in FP16: a kernel-part ratio, not a per-FLOP cost. |
| **Attention FLOPs vs linear FLOPs at model level** | From dit.xpu's attention shares for SD3.5-M (32/60/86% at 512²/1024²/2048²), an attention FLOP costs **≈2.5–3.4×** a linear FLOP, stable over 16× tokens. `[DERIVED: 2611.19261]` | Measured on an **FP16 ggml** stack, not QNN INT8. At A8 the GEMMs speed up and FP16 softmax does not, so the penalty on your stack is **probably larger**. Re-measure on QNN. |
| **Activation × activation GEMMs** (`QKᵀ`, `PV`) | HMX auto-transposes its second operand. A runtime-produced operand must be repacked by HVX before every call. In the worst case (a gated-delta-net layer) HMX utilisation fell to **3.8–3.9%**. `[MEASURED: 2610.40039]` | Holds. It does **not** generalise to SANA's ReLU-linear attention, whose state is only `d×d`. |
| **Data-dependent structure** | At equal 80% sparsity, a dynamic block-sparse kernel (PISA) takes **569.1 ms** against **41.6 ms** for static block-sparse: **13.7×**. End to end on SD3.5-M at 1024², dynamic sparse attention is **slower than dense** (PISA 1446 s, SpargeAttn 876 s, dense 579 s). `[MEASURED: 2611.19261 §3.1, Table 4]` | **The cleanest NPU-specific fact in the corpus.** Rule: any data-dependent index set must be fixed at compile time or amortised over ≥k steps. dit.xpu re-anchors every 5 steps. |
| **Vector-unit glue**: LayerNorm, GELU, transposes, concats, the AdaLN broadcast multiply | On a MediaTek APU, LayerNorm and PReLU don't map at all, and GELU runs at 5.8× the normalised latency of a 3×3 conv. Every unsupported op fragments the graph. `[MEASURED: sources in 01 §5]` | Op ranking in `01` §5 is `[DERIVED]`. The E0′ op table measures it. |
| **Fixed per-op overhead at small token counts** | At 512² = **256 tokens**, vector arithmetic (~3 ms) plus W4 weight DMA (~4.4 ms) explain only ~7 ms of FraQAT's ~37 ms precision-invariant time. `[DERIVED: 09 §2.3, N1]` | New in the debate. At low resolution, **fewer, fatter ops** (fusion) matter more than fewer FLOPs. |
| **Dynamic quantisation, online rotations** | A tree reduction for a runtime min/max costs ≥7 vector cycles per 128-element vector, on every tensor at every step. Online Hadamard (R3/R4) needs floating point. `[MEASURED: 2605.20295]` | Holds. This is why most diffusion PTQ (ViDiT-Q, TaQ-DiT, TCAQ-DM) cannot deploy on a static QNN graph. |

### 2.3 What this means for "cross-attention is slow"
`[DERIVED]` The measured penalty is softmax on HVX plus runtime repacking. Both scale with
**S²·H** (tokens² × heads).
- **In SDXL's cross-attention** the score matrix is S×77 (77 CLIP text tokens). At the 64×64 level
  (S=4096) that is ~53× smaller than self-attention at the same level. So in softmax terms
  cross-attention should be the *cheaper* attention.
- **Its distinctive costs** are recomputing the step-invariant text K/V projections inside every
  step (hoistable, design rule R6) and repacking K/V on every call. Both are `[HYPOTHESIS]` until
  profiled.
- **In an MMDiT such as Klein** there is no separate cross-attention. Text tokens join the joint
  sequence, so they add to S inside S².

**If your profiler shows cross-attention as slow, the cost model has to explain why.** So E0′
(§6) now includes a cross-attention shape (S_q ≫ S_kv) next to joint attention.

### 2.4 What did not survive
- **The VTCM "token budget" as a capacity law: killed.** 8 MiB TCM vs 24 MiB K/V per SD3.5-M layer
  is real `[MEASURED: 2611.19261]`, but streaming attention gets ~0.02 ms of transfer stall at 3×
  VTCM. Residency reduces stalls; it is not a ceiling. A stock-QNN S-sweep may still show a soft
  knee. **Measure it; don't assert it.**
- **"56% of the step is non-GEMM, worth 2.3×": unidentified.** From FraQAT's 66/95 ms, the
  precision-invariant share is **≈20–85%** depending on the unknown A16→A8 speedup `r`, and FraQAT
  ran at **256 tokens**. The A8/A16 per-op profile identifies it.
- **"A8W4 is the precision floor": over-read** from a 2023 (v73-era) deck. Current Qualcomm
  material lists INT2/INT4/INT8/FP8/FP16 without splitting activations from weights. The careful
  claim: **activations are 8/16-bit; sub-8-bit formats are weight-side** (`01` §7.1).

---

## 3. Direction 1 — why the obvious paper is taken, and what is open

**Taken: "redesign the architecture for mobile, measure latency not FLOPs."** Done by SnapFusion,
MobileDiffusion, EdgeFusion (Exynos), SnapGen, **SnapGen++** (0.4 B DiT, 1024², 360 ms/step,
iPhone 16 Pro Max, no quantisation details), **EdgeDiT** (Samsung RI Bangalore, Hexagon + ANE),
and **Neodragon** (Qualcomm AI Research, Hexagon, AIMET W8A16 PTQ). Teardowns are in
`02_prior_art_ondevice.md` §2.

Apply the corrections in `09` §2.8 before quoting the EdgeDiT teardown:
- drop "vs FID 2.27", which is cfg 1.5 against EdgeDiT's CFG 4;
- drop "latency excludes sampling", which is not in the extracted paper text;
- note that its text and table swap the 1.65×/1.45× device speedups.

**Open, and specific to the researcher's stack:**
1. **Nobody has measured the NPU cost model.** EdgeDiT states that "FLOPs do not reliably predict
   latency on NPUs" and then uses latency as a black-box search objective. No paper reports
   per-op HMX/HVX/DMA splits, S-scaling, head-dim effects or A8/A16 sensitivity for a diffusion
   model on QNN. `[GAP]`
2. **Nobody designs for static A8 by construction.** The massive-activation channels in DiTs are
   *"AdaLN-related and primarily timestep-modulated"* `[MEASURED: 2607.02968, 2505.18584]`.
   - FraQAT and DiTaS fix this by **training** (QAT).
   - ViDiT-Q, PTQ4DiT, TaQ-DiT and TCAQ-DM fix it by **calibration**, mostly undeployable.
   - Quantisation-friendly *architecture* is routine for CNNs (ReLU6, h-swish) and unpublished for
     diffusion. `[GAP]`
3. **The decoder is never co-designed with the NPU.** It is 28–34% of a CFG-free 4-step pipeline
   (~16–18% with CFG) `[DERIVED: AI Hub SD1.5 numbers, 09 §2.8]`. Its failure mode is peak live
   feature-map footprint and op support, not FLOPs: Neodragon's 226 M decoder would not fit at all,
   and once shrunk it took 3500 ms because of conv3D. `[MEASURED: 2511.06055]`
4. **Cross-NPU portability (Qualcomm vs Exynos) is unstudied** for generative models. INT8 is
   provably non-portable for discriminative ones `[MEASURED: 2609.16085]`. You have both toolchains.

**Reference points.**
- **SANA-600M, static W4A8, 66 ms/step on a Snapdragon 8 Elite HTP, at 512² (256 tokens)**; W4A16 is
  95 ms. `[MEASURED: FraQAT, 2510.14823]`
  - SANA is the friendliest public model for an NPU: a 32× autoencoder (1024 tokens at 1024²), no
    softmax (ReLU-linear attention), NoPE, and depthwise-conv FFN mixing.
- **For 1024² MMDiT there is no public QNN INT8 number.** dit.xpu's FLUX.2-klein figure (186 s
  dense, ~46.5 s/step on 8 Gen 4) is **Stable-Diffusion.cpp's FP16 ggml backend**, at an implied
  ~1 TFLOPS, so QNN INT8 may be 10–30× faster. **Your own QNN measurements of SDXL and Klein are the
  reference that matters.**

---

## 4. The revised thesis

> **On a mobile NPU, latency is shaped by things FLOP counts can't see:**
> - a **precision-invariant term** that is large but must be measured;
> - **fixed per-op overhead** that dominates at small token counts;
> - **softmax cost that scales with head count** (S²·H, not S²·D);
> - an **order-of-magnitude penalty for data-dependent structure** that isn't fixed at compile time.
>
> No published mobile-diffusion work measures these, and the design rules they imply differ from
> GPU-era intuition.

**The unifying frame, stated at the right granularity:** a static NPU graph forbids adaptivity
*inside* a graph (dynamic shapes, data-dependent indices, runtime scales). It is soft *across*
graphs: per-step graphs over shared weights are allowed. QNN shares weights across up to **64
graphs per context** (Qualcomm KBA-250306025001). BFL's `flux.2-klein-9b-kv` already ships a step-0
graph that differs from its steps-1+ graph. So GPU-era runtime adaptivity has to be re-expressed at
compile time, at per-graph granularity. **This is a framing, not a finding**; on its own it is not
a paper.

---

## 5. The programme for Directions 1 and 2

### Step 0 — N3, the weight-sharing encoding test (this week, minutes)
**Do weight-shared QNN graphs accept a different *activation* encoding per graph, and does a
differing *weight* encoding break sharing?**
- **If they do:** per-timestep static scales become deployable at near-zero memory cost. That
  overturns the "undeployable" verdicts on per-timestep quantisation in `01` §6, and it becomes the
  baseline every stationarity idea must beat.
- **If they don't:** modulation folding (P1-M1) comes back as a serious candidate.
- **Watch for:** AI Hub shares weights by name and content, so any per-step change to the weights
  defeats sharing. That includes the fold, the gate fold, and the converter constant-folding γ(t).

### Paper 1 — the measured NPU cost model and design rules (P2; no training)
The measurement EdgeDiT claimed and never delivered. All experiments are **E0′**, run on HTP and
Exynos:
- **S-sweep** at S ∈ {256…4096}: latency vs token count on stock QNN. It finds the
  overhead-dominated regime (N1) and any real knee (the soft residue of the VTCM claim).
- **Head-dim sweep** at d ∈ {32, 64, 128, 192} and fixed D. This tests **"fewer, wider heads"** (N4).
  - Prediction `[DERIVED]`: d 64→128 gives **~1.5×** on the attention kernel and **~1.12–1.25×** per
    step.
  - Z-Image vs SD3.5-M gives a 1.40 penalty ratio: consistent, but confounded.
  - Cite 2610.40039 Finding #5(b): head dim can change kernel *dispatch*, with d < 192 decode FA
    going to HVX. Sweep for that threshold.
- **A8 vs A16 per-op profile at batch 1/2/4.** This identifies `r` and the precision-invariant share,
  and tests whether batch-2 CFG amortises fixed per-op overhead (N1a). That matters directly for
  CFG models like SDXL.
- **Attention shapes:**
  - self-attention, joint (MMDiT) attention, and cross-attention with S_q ≫ S_kv (§2.3);
  - softmax vs ReLU-linear (SANA) vs static block-local.
- **Op table:**
  - LayerNorm vs RMSNorm vs DyT;
  - GELU vs SiLU vs ReLU²;
  - transpose, concat, requant, the AdaLN broadcast multiply;
  - depthwise conv and the Mix-FFN block;
  - GEMMs at tile-aligned and misaligned channel counts.

**Sections:** static-beats-dynamic (N2, the 13.7×), fewer-wider-heads (N4), the small-S overhead
regime (N1), and the compile-time-granularity frame (§4). **Deliverable:** design rules with measured
numbers, plus an analytic model `T ≈ T_HMX + T_HVX + T_DMA + n_ops·c` validated against end-to-end
latency on ≥8 architectures and both vendors, with FLOPs' poor R² as the foil.
**Detail:** `04_research_proposals.md` P2, `05_experiment_plan.md` E0/E4, `09` §5–§6.

### Paper 2 — quantisation-stationary diffusion (re-centred P1; small fine-tunes)
Making static A8 hold **by construction**:
- **E1, the activation atlas** (GPU only, one week). Per-layer × per-timestep × depth range maps for
  SANA-600M, FLUX.2-Klein-4B and SDXL. It splits static-A8 error into {timestep non-stationarity,
  channel outliers, depth growth}. **Nobody has published it**, and it decides everything below.
- **M2, bounded modulation:** `γ(t) = 1 + α·tanh(g(t))`, the "ReLU6 of diffusion". It costs nothing
  at inference. The steelman judged its novelty real where M1's is weak, and both sides re-centred
  the paper on it.
- **I3, bounded residual stream:** per-block residual scaling. Pursue only if E1 shows range growing
  with depth.
- **Head-only fold test** (what remains of I2): FraQAT kept its last layer at W4A16 without saying
  why. Test it; don't assume the reason. The earlier "median 10 → 3" quote came from HTG's `mlp.fc1`,
  not an output head.
- **M1, modulation folding, as an ablation.** The algebra `W·(γ⊙LN(x)+β) = (W·diag γ)·LN(x) + Wβ`
  holds on Klein, which has no learned LN affine, and gates fold on the output side.
  - **Memory cost:** full folding costs 5.95 / 11.3 GB at K=4 / 8 for Klein-4B.
  - **Prior art:** it is anticipated by HTG §4.3 (2503.06930), which is deployable on one static
    graph.
  - **Claim limits:** "provably sufficient" is false, because LN(x) keeps residual outliers and only
    a √D bound holds.

**Baseline: per-step graphs over shared weights (N3).** **SDXL has no AdaLN**, so M1/M2 don't apply
to it, but the atlas and I3 do.
**Detail:** `04` P1, `08` §3, `05` E1–E3, `09` §2.5–§2.6.

### Paper 3 — the NPU-native architecture itself (revised P3; needs distillation)
This is the model Direction 1 originally asked for, built from paper 1's measured rules instead of
GPU folklore. Planned shape:

| Design choice | Grounding | Confidence |
|---|---|---|
| No data-dependent structure in the graph. Any sparsity or selection is static or re-anchored every k steps. | N2, the 13.7× | High |
| Fewer, wider heads (d ≥ 128). Check the dispatch threshold near d = 192. | N4 | Medium, one sweep |
| Spend FLOPs in weight GEMMs rather than softmax attention. **But width at iso-FLOP is worth only ~8% at S=1024**; head dim is the bigger lever. | §2.2; `09` §4 | Medium |
| Softmax-free or static-mask token mixing: SANA-style ReLU-linear attention (`d×d` state), static block-local masks, conv mixing. | §2.2; R7 does not generalise to SANA | `[HYPOTHESIS]`; E0′ decides |
| Fewer vector ops per block: RMSNorm, ReLU/ReLU², no transposes or concats, step-invariant work (text K/V, RoPE tables) hoisted out of the loop. | `01` §5, R4/R6 | Ranking `[DERIVED]`; E0′ measures |
| Token count via a deep-compression AE (SANA's f32 → 1024 tokens at 1024²). Justify it by S² cost, **not** a VTCM law, and check where N1's overhead floor makes further reduction pointless. | §2.4, N1 | Medium |
| Stationary-by-construction blocks from paper 2 | Paper 2 | Gated on E1 |

**Method:** distil a student from Klein or SDXL. Run the architecture comparison at ImageNet-256
first (cheap), then scale only the winner to T2I.
**Targets:**
- **quality:** SDXL / Klein class (GenEval, DPG);
- **latency:** beat SANA-600M's 66 ms/step at equal resolution, and your own QNN Klein number at
  1024².

**Risk:** medium. It needs training compute, and the hardware may move (§8).

### Paper 4 — NPU-native decoder (P4 + I7 + I8; later)
Two parts:
- **A bounded-receptive-field decoder by design.** Real decoders are effectively global through
  mid-block attention and GroupNorm (conv-only RF ~280 px), so tiling alone buys little and is
  anticipated.
- **Static-A8 colour fidelity**, using a banding-aware quantisation objective instead of MSE.

Start with **E5**: a peak-footprint and op-support audit of SANA's DC-AE, SDXL's VAE and
`AutoencoderKLFlux2`. **Detail:** `04` P4, `08` §7–§8.

### Workshop — cross-NPU portability (P7)
One model, one set of weights, AIMET→QNN vs the Exynos toolchain. Report per-seed divergence,
FID/GenEval deltas, and the ops responsible. **Detail:** `04` P7.

### Direction 2 — the paradigm question
**Don't invent paradigm #10.** `03_prior_art_paradigms.md` §2 scores the nine live ones; §3 has the
compute-shape table (graph launches, static shapes, KV cache, error compounding), which exists
nowhere else.

**After the debate:**
- **"W4A8 is catastrophic for continuous diffusion" is refuted** by FraQAT's own W4A8 SANA. That was
  QAT, not PTQ.
  - What survives is a **narrowed, two-sided study**: under **static A8 PTQ on a real NPU**, does
    masked-discrete generation degrade less than continuous diffusion in both *mean* and *tail*
    error?
  - Mechanism: argmax commits tokens each step, so quantisation noise must flip an argmax to
    propagate.
  - Use public checkpoints (e.g. Nemotron-Labs-Diffusion-Image or Lumina-DiMOO vs SANA/SDXL); no
    pretraining.
  - **Must cite arXiv 2501.06218**, which already studies quantisation of discrete-token
    generators. P5 folds into this study (`05` E6, narrowed).
- **Normalizing flows:** the NPU problem is the **token-sequential AR inverse** (M≈1 rows, HMX tiles
  underused) and error compounding, not "fragile invertibility".
- **Untested leads, not debated:**
  - **Transition Matching** (Meta, NeurIPS 2025): train directly for the K-step graph you will
    compile, instead of distilling afterwards (`03` §4.2).
  - **Next-scale AR (VAR/Infinity)** needs ~10 shapes. `[HYPOTHESIS]` Per-scale graphs over shared
    weights (the N3 mechanism) may make it deployable.
- **The long shot** is the closest thing to a new paradigm you could actually win: **few-token
  (~128) binary-latent masked discrete generation on a static, integer-only graph** (P6).
  - Fixed length, no KV cache, discrete output, no timestep-modulated ranges.
  - It needs a tokenizer and pretraining. **Start it only if the narrowed study is positive.**

**Detail:** `03` §3–§6, `04` P5–P6, `09` §2.8 and §4.

**Do not propose** (prior art in `02` §5, `03` §5): generic mobile redesign; step distillation for
on-device; sparse attention for mobile DiT; elastic supernets; distilled text encoders; mobile VAE
by distillation; CPU/GPU/NPU runtime scheduling; one-step flow maps or consistency; GAN revival;
scaling normalizing flows; AR+diffusion hybrids; masked discrete at scale.

---

## 6. Run order

```
This week    N3   weight-shared QNN graphs × activation encodings (minutes)
             E0   baselines: reproduce FraQAT's SANA-600M 66/95 ms; your own SDXL and Klein on QNN
                  with per-op HMX/HVX/DMA splits. This replaces the 46.5 s/step ggml number.
Week 1       E1   activation atlas, GPU only: SANA-600M, Klein-4B, SDXL           → paper 2
Week 1-3     E0′  S-sweep · head-dim sweep · A8/A16 per-op at batch 1/2/4 · attention shapes
                  (self / joint / cross) · op table; on HTP and Exynos             → paper 1
Week 3-6     write paper 1 · head-only fold test
Month 2-4    M2 / I3 fine-tunes against the per-step-graph baseline           → paper 2
             E5 decoder footprint audit                                        → paper 4
Month 3-6    NPU-native student (ImageNet-256 first, then T2I distillation)   → paper 3
             narrowed paradigm study (E6, static A8 PTQ)                       → Direction 2
Later        decoder paper · P7 portability workshop · P6 model only if the study is positive
```

**Two rules for every number:**
- **Record whether each measurement is cold or at thermal steady state.** This is a reporting
  hygiene rule, not a research axis.
- **Have someone else re-derive every `[DERIVED]` number before a paper relies on it** (lesson
  from `09` §7).

---

## 7. Patents (Directions 1 and 2 only)

From `06_patent_angles.md`, re-ranked after the debate:

| Claim | After the debate | Action |
|---|---|---|
| **B: range-constrained (bounded) modulation** (M2) | The novel core of paper 2 | File after E1 shows the problem is timestep-driven |
| **C: decoder**, *only* with a bounded-receptive-field-by-design limitation | Plain tiling is anticipated by fused-layer tiling (Alwani et al., MICRO-49 2016) and shipped VAE tiling | Read **US10726330B2** first; it was seen by title only |
| **A: modulation folding** (M1) | Weak. HTG §4.3 reparameterises across the same boundary, and folding γ(t) for a fixed t is close to constant folding. Split the shift half, which is trivial. | Low priority |
| **D: integer-only discrete pipeline** (P6) | Speculative | Gated on the paradigm study |
| **F: portability-hardened op selection** (P7) | Moderate | Optional |
| **E: cost-model-driven search** (P2) | Weak as a method. Patent a discovered architecture instead | Via paper 3 |

**Before filing:**
- Read **FraQAT's claims**, not just its paper.
- Agree the disclosure-vs-filing order with employer IP **before anything goes on arXiv**.

---

## 8. Competitive landscape and the hardware clock

- **Samsung RI Bangalore:** EdgeDiT (`2603.28405`) plus QUAD (`2603.29535`), with overlapping
  authors. They publish fast. **Highest overlap risk for paper 3.**
- **Samsung AI Center Cambridge:** FraQAT (`2510.14823`), the nearest neighbour to paper 2. It already
  states publicly that "edge devices only support static quantization".
- **Qualcomm AI Research:** Neodragon (`2511.06055`). Has architecture *and* an AIMET loop; publishes
  and patents here.
- **PKU, dit.xpu** (`2611.19261`): the strongest Hexagon systems work, training-free and at runtime.
  One step from a design-rules paper.
- **Snap:** SnapGen / SnapGen++, on ANE in FP. **Nota AI + Samsung:** EdgeFusion on Exynos.
  **Google:** MobileDiffusion.
- **Direction 2:** NVIDIA (Nemotron-Labs-Diffusion-Image, masked discrete), Apple (STARFlow), Meta
  (Transition Matching).

**The hardware clock.** Qualcomm's next-gen NPU adds an **"Element Accelerator, a dedicated block for
transformer workloads"** and a **"50% larger NPU memory subsystem"**. That validates the diagnosis
and puts a clock on the vector-unit lever. Three of the four mitigating arguments in `01` §11
survive; the fourth, about VTCM, fell with the capacity law:
- the installed base runs current silicon for years;
- Amdahl still applies, because an accelerator shrinks the term rather than removing it;
- quantisation stationarity is orthogonal to softmax hardware.

`[HYPOTHESIS]` The static-vs-dynamic penalty comes from data-dependent access and packing, not from
`exp`, so a transformer block may not remove it.

**Implication:** paper 2 and the cost-model sweeps age slowest. Paper 3's softmax-specific rules
age fastest.

---

## 9. Caveats — don't take these on faith

- **Nothing has been run.** Every number is cited or derived. No experiment in `05` has executed.
- **dit.xpu's ratios come from an FP16 ggml backend**, and its "attention" share may include the
  QKV/out projections. If it does, the penalty is ~0.65–1.9×, not 2.5–3.4×.
- **FraQAT is 256 tokens**, and SANA's INT8 engine reportedly keeps norms, linear attention and
  cross-attention K/V at full precision. If FraQAT inherits any of that, the invariant share moves.
- **The 2610.40039 softmax numbers are LLM prefill** (SmolVLM2-500M, head_dim 64, FP16), not
  diffusion.
- **Neodragon's headline** (49 frames at 640×1024 in 6.7 s) is generated at 320×512 and
  supersampled 2×, runs on a **Snapdragon X Elite laptop part**, and took ~3 min unoptimised. It
  used W8A16 PTQ; it did not "retreat" from A8.
- **The HMX tile-underutilisation argument is retracted** (`08` §0 C1). It is an LLM-decode
  effect; diffusion has M = S ≈ 1k–4k, so tiles are full.
- **The data was right and the derivations were wrong.** Every quoted measurement survived the
  debate; the errors were identification, units, one-sided costing and bandwidth-vs-capacity.
  **Check the resolution and backend of every borrowed number.**

---

## 10. Out of scope for this handoff (pointers only)

| Item | Where | Status |
|---|---|---|
| I1 "caching is not free" | `08` §2, `09` §2.1 | Killed |
| I1′ lever × sequence-length map using `lvm-optimizer` levers | `09` §5–§6 | Live in `09`, out of scope here |
| Reference-KV capacity residue (Klein KV) | `09` §2.1, `papers/flux2_klein_kv_cache.md` | A section at most |
| L2–L7: editing, streaming video, unified models, video tokenizer, world models | `07_lvm_directions.md` | Demoted or out of scope |
| I4 AR-video envelope, I5 phase-conditional quant, I6 compile-time test-time scaling | `08` §4–§6 | Killed / gated / demoted |
| P8 depth-in-time | `04` P8 | Killed |
| Energy and thermal | `07` §8 | **Rejected by the researcher** |

---

## 11. File map

| Path | What it is | For this handoff |
|---|---|---|
| `HANDOFF.md` | This file | **Read first** |
| `09_debate_revision.md` | Adjudicated debate outcome; supersedes `00`–`08` | **Read second.** Skip I1′ |
| `01_npu_cost_model.md` | Hexagon/Exynos facts, design rules R1–R7, hardware-clock analysis | **Core for Direction 1.** Read with `09` §2.2–§2.4 open |
| `02_prior_art_ondevice.md` | Mobile T2I timeline, teardowns (SnapGen++, EdgeDiT, Neodragon), gaps H1–H6 | Core for Direction 1. Apply `09` §2.8 fixes |
| `03_prior_art_paradigms.md` | Nine paradigms, the compute-shape table, what's unclaimed | **Core for Direction 2** |
| `04_research_proposals.md` | P1–P8 in full: prior art, method, risk, patent shape | P1–P7 in scope; P8 killed |
| `05_experiment_plan.md` | E0–E6 with success criteria | E0, E1, E4 (→E0′), E5, E6 in scope |
| `06_patent_angles.md` | Claim skeletons A–F, freedom to operate, filing order | Re-ranked in §7 above |
| `08_deep_dive_ideas.md` | I1–I8, corrections C1/C2 | §0 corrections, §3 (I2/I3), §7–§8 (I7/I8) in scope |
| `07_lvm_directions.md` | Wider LVM axes L2–L7 | Out of scope |
| `00_EXECUTIVE_SUMMARY.md`, `README.md` | Original pre-debate summary and index | Background; headline numbers superseded |
| `debate/00_brief.md` … `debate/04_redteam_rebuttal.md` | Full two-round debate record | For the evidence behind a verdict |
| `papers/BIBLIOGRAPHY.md` | ~70 annotated papers, grouped A–F | Lookup |
| `papers/<arxiv-id>.pdf` / `.txt` | Downloaded papers with text extractions, grep-able | Verify any quote here |
| `papers/hotchips2023_hexagon_npu.pdf` | Qualcomm's Hexagon NPU deck (v73-era) | Primary hardware source; mind its date |
| `archive/HANDOFF_2026-12-03.md` | The previous, broader handoff | History |

**Most-used sources:**
- `2610.40039`: Hexagon measurement study;
- `2611.19261`: dit.xpu;
- `2510.14823`: FraQAT;
- `2605.20295`: Quant.npu;
- `2511.06055`: Neodragon;
- `2601.08303`: SnapGen++;
- `2603.28405`: EdgeDiT;
- `2503.06930`: HTG;
- `2410.10629`: SANA;
- `2501.06218`: quantised discrete generators.
