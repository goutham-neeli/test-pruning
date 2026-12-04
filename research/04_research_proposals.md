# Research Proposals
### Eight concrete paper/patent proposals, ranked by (novelty × defensibility × feasibility)

> ⚠️ **REVISED 2026-12-03 after adversarial debate — see [`09_debate_revision.md`](09_debate_revision.md).** **P1-M1 is demoted to an ablation** — per-step QNN graphs over shared weights likely dominate it (gated on test N3); "provably sufficient" is false; top-K is useless on Klein; SDXL has no AdaLN. **P8 is killed.** **P2 is promoted to paper 1.** The Amdahl intro's 56%/2.3× is unidentified.

Each proposal states: the claim, the prior art it has to beat, the method, the experiments, the
risk, and what the patent claim looks like. Numbers tagged as in `01_npu_cost_model.md`.

---

## The Amdahl argument that motivates P1–P3

The single most useful measurement in this whole literature search:

> **FraQAT** (Samsung AI Center Cambridge) deployed **SANA 600M** on a **Samsung S25U /
> Snapdragon 8 Elite HTP (SM8750-AB)** at **static W4A8** and measured
> **66 ms per forward step**, versus **95 ms at W4A16** — a **30.5%** improvement.
> `[MEASURED: arXiv 2510.14823 §4.3]`

Halving activation bit-width halves HMX time and leaves non-GEMM time unchanged, so with `G` =
GEMM time at A16 and `N` = non-GEMM time:

```
G + N = 95   (A16W4)
0.5G + N = 66  (A8W4)      =>   G = 58 ms,  N = 37 ms
```

So **at the deployed A8W4 operating point (66 ms): GEMM = 29 ms (44%), non-GEMM = 37 ms (56%)** —
norms, AdaLN modulation, ReLU-linear-attention elementwise, requantisation, transposes, graph
overhead. And **SANA is already the most NPU-friendly public T2I model there is**: 1024 tokens at
1024² (AE-F32C32P1), **no softmax anywhere** (ReLU linear attention), **NoPE** (no RoPE tables),
and depthwise-conv local mixing (Mix-FFN, which HMX accelerates natively). A softmax-attention
MMDiT would be considerably worse.

And critically, **the Amdahl argument is precision-independent**: improving GEMM precision never
reduces non-GEMM time, so every further precision step makes the non-GEMM share **larger**.
(An earlier draft asserted "A8W4 is the hardware floor, the ladder is exhausted" from Qualcomm's
Hot Chips **2023** v73-era deck. **Corrected** — see `01_npu_cost_model.md` §7.1. The conclusion
is unaffected and in fact strengthened.)

| Lever | Status | Headroom |
|---|---|---|
| Activation precision A16 → A8 | already taken | — |
| Weight precision → W4 | already taken | — |
| Weight-side formats below W4 (FP8-weight path, possibly MX) | not taken; *raises* the non-GEMM share | unquantified |
| **Eliminate non-GEMM / HVX work** | **untouched by any paper** | **up to 2.3×** (66 → 29 ms) |
| Token / FLOP reduction | partly taken (SANA's f32 AE) | model-dependent |
| HMX tile alignment / utilisation | unexamined | measure it |

**That is the thesis of Direction 1**: FLOP reduction is well-mined, every remaining precision step
makes the problem *worse* rather than better, and the one large untouched lever is the **56% of step
time that is not matrix multiplication** — which is an architecture problem. For comparison, the best FLOP-reduction result
in the literature is EdgeDiT's 1.65×, bought with −46% FLOPs *and* a quality regression.

**State of the art to beat: SANA-600M, static A8W4, 66 ms/step, Snapdragon 8 Elite HTP.**

---

# TIER 1 — do these

## P1. Quantisation-Stationary Diffusion Architecture (QSDA)
### *Make static A8W4 quantisation correct by construction, not by calibration — and delete the vector-unit work while you are at it*

**Claim.** Diffusion architectures are quantisation-hostile *by design*: AdaLN multiplies
normalised activations by a timestep-dependent per-channel vector, which creates outlier channels
whose magnitude moves with *t*. A single static per-tensor scale therefore cannot cover the range,
and every NPU requires exactly that. Change the architecture so activation statistics are
**timestep-invariant**, and static **A8W4** — the most aggressive mode the silicon offers —
becomes lossless without any calibration cleverness. The secondary prize is larger: removing
modulation also deletes HVX work, and HVX work is **56%** of the step.

**Prior art it must beat — read these first, the positioning is delicate:**
- **FraQAT** (`2510.14823`) and **DiTaS** attack this from the **training** side (QAT with a
  precision curriculum). They explicitly state the constraint — *"edge devices only support static
  quantization"* — and solve it by training harder. **They do not change the architecture.**
- **ViDiT-Q, PTQ4DiT, TaQ-DiT, TCAQ-DM, Hierarchical Timestep Grouping** attack it from the
  **calibration** side with dynamic / per-timestep / per-token scales → **undeployable** on a
  static QNN graph (cost model §6).
- **SVDQuant** (`2411.05007`) absorbs outliers into a **16-bit low-rank branch** → keeps FP work
  in the graph, and is W4A16-shaped (FraQAT measured that at 95 ms vs 66 ms).
- **Massive-activation analysis** (`2607.02968`, `2505.18584`) supplies the *mechanism*: the
  outlier channels are "AdaLN-related and primarily timestep-modulated". Nobody has drawn the
  obvious architectural conclusion.
- `[GAP]` **Quantisation-friendly *architecture* design is standard practice for CNNs** (ReLU6 and
  h-swish in MobileNet exist precisely because of this) **and has never been done for diffusion.**

**Method — four mechanisms, in increasing order of ambition:**

**(M1) Fold modulation into weights for a fixed step schedule — *training-free*.**
AdaLN is linear in the activation, so for the GEMM that follows it:
```
y = W·(γ(t) ⊙ LN(x) + β(t)) = (W·diag(γ(t)))·LN(x) + W·β(t)
```
For a few-step model t ∈ {t₁…t_K} is a **compile-time constant set**. So `W·diag(γ(t))` folds and
quantises offline per step (the SmoothQuant per-input-channel identity), and:
- every quantised GEMM now sees plain `LN(x)` → unit variance, timestep-invariant → **one static
  per-tensor scale is provably sufficient**;
- the AdaLN broadcast-multiply, the timestep-embedding MLP, and the Fourier/sinusoid embedding
  **leave the runtime graph entirely** (all HVX work, cost model Fact #4);
- cost: K folded weight sets for modulated linears. **Budget and bound this** — it is the main
  objection a reviewer will raise. Mitigations: (i) fold only the top-K most timestep-sensitive
  layers, (ii) keep a shared base `W` plus a rank-r per-step delta, (iii) note that K=4 and INT4
  weights means 4 × 0.5 bytes/param — for a 600 M model that's 1.2 GB, too much, so **(i) or (ii)
  is mandatory, not optional.** Start by measuring per-layer `‖γ(t)−γ(t̄)‖` to find the top-K.
- **This variant needs no training at all** → it is a weekend experiment on an existing 4-step
  model and it either works or it doesn't. Do this first.

**(M2) Range-constrained modulation — *cheap fine-tune*.** Reparameterise
`γ(t) = 1 + α·tanh(g(t))` with α a fixed small constant, so modulation is *provably bounded*
across all t. A single static scale then covers the whole schedule. Zero inference cost, trivially
compatible with any PTQ, and a short fine-tune should recover quality. This is the "ReLU6 of
diffusion".

**(M3) Post-modulation renormalisation.** Insert an RMSNorm *after* modulation so the GEMM input
has unit variance by construction. Costs one extra HVX norm — measure whether the A8 win pays for
it. (Measured reference: the whole A16→A8 step is worth 30.5%, so one extra norm has to cost
less than that to pay for itself — almost certainly true.)

**(M4) QK-norm + bounded residual scaling** to stop logit/residual range growth with depth, which
is the second-largest source of static-scale failure after modulation.

**Experiments.**
1. **Diagnostic (1 week, GPU only).** Per-layer, per-timestep activation range traces for
   FLUX.2-Klein-4B, SANA-600M, SDXL. Plot `max|a|` vs t per layer. Quantify "how much of the
   static-A8 error budget is spent on timestep non-stationarity vs channel outliers vs depth
   growth." **This figure alone is a workshop paper** and nobody has published it.
2. **M1 training-free.** Take a 4-step model (SANA-Sprint, SDXL-Lightning, or your Klein
   step-distilled variant), fold, re-quantise statically with AIMET, measure SQNR per block and
   FID/CLIP/GenEval. Target: beat FraQAT's W4A8 SANA at equal bit-width, and reach A8 where the
   baseline needed A16.
3. **M2/M3 fine-tune** at 256²/512² on ImageNet or a small T2I set — enough to show the trend.
4. **Deployment.** AIMET → QNN, both Hexagon and Exynos. Report ms/step, SQNR, and the
   **non-GEMM fraction** before and after (this is the paper's money table).

**Risk.** Low. The diagnostic is guaranteed-publishable. M1 is training-free so it cannot fail
expensively. The main risk is that the per-step weight blow-up makes M1 impractical — which is why
M2 exists as the fallback and is arguably the better paper anyway.

**Venue.** CVPR / ICCV main track; or MLSys / ICLR if you lean on the deployment measurements.

**Patent claim shape.** *"A method of configuring a conditional generative neural network for
fixed-point inference wherein conditioning-dependent affine modulation parameters, for each of a
predetermined finite set of conditioning values, are folded into the weight tensors of subsequent
linear layers prior to compilation, such that activation tensors entering quantised layers have
conditioning-invariant dynamic range and a single static quantisation scale per tensor is
sufficient."* Plus dependent claims on M2 (bounded modulation reparameterisation) and on the
top-K-layer selection criterion. **Strong claim: it is structural, measurable, and reads on any
NPU deployment of a few-step diffusion model.**

---

## P2. The NPU Cost Model for Generative Architecture Search
### *Replace FLOPs with the four variables that actually bind*

**Claim.** Every mobile-generative architecture search to date uses `{params, FLOPs, measured
latency}`. The correct objective vector on an NPU is
`{activation bit-width achievable, vector-unit op count, attention working-set bytes vs VTCM,
peak live feature-map footprint}`. Searching over the right objective finds different, better
architectures — and, unlike a black-box latency oracle, it yields **transferable design rules**.

**Prior art it must beat.**
- **EdgeDiT** (`2603.28405`): states the premise (*"FLOPs do not reliably predict latency on NPUs"*)
  and then uses latency as an opaque BO objective. Search space = block merging + MLP ratio +
  hidden dim, i.e. nothing NPU-specific. No quantisation. Class-conditional ImageNet only.
  Undertrained baseline. **This is the paper to beat and it is beatable.**
- **SnapGen** (`2412.09619`): did on-device latency ablations properly (and found latency falls
  1.4× faster than FLOPs when you remove self-attention) but for a **UNet on ANE in FP**.
- CNN-era joint NAS+quantisation (APQ, BatchQuant, JAQ, SimQ-NAS): right idea, wrong decade and
  wrong model class — never applied to generative models.
- `[GAP]` No cost model, no quantisability-in-the-loop, no generative model.

**Method.**
1. **Build the op-level cost table** by microbenchmarking on HTP + Exynos: GEMM (per
   precision, per tile alignment), depthwise/pointwise conv, LayerNorm vs RMSNorm vs DyT,
   GELU vs SiLU vs ReLU², softmax vs ReLU-linear attention at S ∈ {256…4096}, transpose/reshape,
   concat, requant. Report **ms and HVX-op-count**, not FLOPs.
2. **Fit a two-term analytic model** `T ≈ T_HMX(precision, tiles) + T_HVX(op counts) +
   T_DMA(working set vs VTCM)` and validate against end-to-end measurements. The discontinuity at
   the VTCM cliff is the interesting part.
3. **Add quantisability as a search dimension**, not a post-step: each candidate block is scored
   by the static-A8 SQNR it can reach (cheap proxy: per-channel range spread after calibration on
   64 samples). This is the thing no NAS has ever done for diffusion.
4. **Search**, then publish the **design rules** (cost model §9 R1–R7), with the architecture as
   the existence proof rather than the headline.

**Experiments.** Validate the cost model's predictions against measured latency across ≥8
architectures and 2 vendors; show FLOPs correlate poorly (report R²) and your cost model
correlates well. Show the searched model beats SANA-600M-W4A8's 66 ms/step at equal GenEval.

**Risk.** Medium — microbenchmarking is grindy, and vendor compilers will surprise you. But
**every intermediate artefact is publishable** and this is the piece that makes P1, P3 and P4
coherent instead of ad hoc.

**Venue.** MLSys, or CVPR with the architecture foregrounded. The cost table is a community
contribution; consider releasing it.

**Patent claim shape.** Architecture-search method claims are weaker (lots of prior art) — patent
the *discovered architecture* and the *quantisability-in-the-loop* step, not "we did BO".

---

## P3. The GEMM-Dense, Vector-Sparse Diffusion Transformer
### *Spend FLOPs where the matrix unit can eat them*

**Claim.** On a Hexagon-class NPU a FLOP inside softmax-attention costs **~6–7× more wall-clock**
than a FLOP inside a weight GEMM (cost model Fact #1), and double-activation GEMMs drop HMX
utilisation to **3.8%** (Fact #2). Therefore, at **iso-latency** (not iso-FLOPs), the optimal
architecture is **wider, FFN-heavier, shallower, and far more attention-sparse than any current
design** — and the gain is multiplicative with P1's precision gain.

**Prior art.** SnapGen (remove SA at high res — on ANE, FP, UNet). SnapGen++ ASSA (KV compression
+ blockwise neighbourhood attention + **input-dependent** blend → doubles softmax count and adds
data-dependent behaviour; good for FLOPs, questionable for HVX). SANA (ReLU-linear attention —
already softmax-free). dit.xpu (training-free static sparse attention at *runtime*, not a design
rule). `[GAP]` Nobody has built the iso-latency frontier on an NPU, and nobody has measured
whether linear attention actually helps on HMX.

**Method.**
- Build the **iso-latency Pareto frontier** over `{depth, width, FFN ratio, #attention layers,
  attention span, head dim vs 32-tile alignment}` using P2's cost model.
- Test the three softmax-free mixers that are plausibly HMX-native: (i) ReLU-linear attention à la
  SANA — note its inner `ReLU(K)ᵀV` is only `d×d`, so its double-activation transposes are *small*,
  unlike GDN's; (ii) static block-local attention with compile-time-fixed masks (no
  data-dependence); (iii) pure conv mixing (depthwise + pointwise), which is the most NPU-native
  option of all and is what SnapGen found cheapest.
- **Deliberately include the negative result**: does linear attention beat full attention on HMX?
  One published Hexagon measurement says a linear-recurrent layer ran at **0.29–0.70×** of GPU
  speed while full attention ran at **2.7–6.4×** (Finding #3, `2610.40039`). If that generalises to
  ReLU-linear attention, **"O(N) ⇒ faster on NPU" is folklore** and saying so with numbers is a
  genuine service to the field.

**Risk.** Medium. Needs real training to show quality parity. Mitigate by doing the architecture
comparison at ImageNet-256 scale first (DiT-B budgets, cheap) and only scaling the winner.

**Venue.** CVPR/ICCV. Pairs naturally with P2 as one strong paper or two linked ones.

---

## P4. NPU-Native Latent Decoder
### *The unglamorous 28% nobody is working on*

**Claim.** As backbones get distilled to 4 steps, the **decoder becomes the dominant cost and the
dominant deployment failure mode**, and its binding constraint is **peak live feature-map
footprint and op support — not parameters or FLOPs.**

**Evidence this is real.**
- Qualcomm AI Hub, SD1.5 on Galaxy S23 Ultra (QNN, NPU): text encoder **11.4 ms**, UNet
  **255.4 ms**, **VAE decoder 392.1 ms**; optimised INT8 variant **7.0 / 116.2 / 234.2 ms**.
  `[DERIVED]` at 4 steps the decoder is **~28%** of end-to-end, rising to **~34%** for the
  optimised variant — the share grows as the backbone gets faster.
- SnapGen++ gets this down to **7.7%** (decoder 120 ms vs 360 ms/step) — but only by building a
  bespoke tiny decoder. **28–34% is the default; ~8% is the achievable floor.** That gap is the prize.
- SnapGen: its decoder "cannot run on the neural engine of mobile, resulting in a huge runtime".
- Neodragon: a **226 M** decoder was *unrunnable* because of 4D feature-map buffers; shrunk to fit
  it took **3500 ms**; root cause **conv3D**. Fixed by swapping in a distilled decoder.
- "As DiT efficiency improves, the bottleneck has shifted to the VAE decoder" (Flash-VAED).

**Prior art.** Asymmetric Decoder Distillation (Neodragon) — *swaps in* an existing mobile-friendly
decoder. Turbo-VAED, Flash-VAED, TinyAEHV (**143 ms** on Hexagon) — mobile-ish decoders, mostly
video, mostly not NPU-cost-modelled. `[GAP]` Nobody has **designed** a decoder against an NPU cost
model with peak-footprint as the explicit objective, and nobody has studied **decoder
quantisability** (the decoder is where colour shift and banding show up first — you know this).

**Method.** (a) Instrument peak live footprint per decoder stage; (b) restructure upsampling to
cap it (tile-friendly, depthwise-separable, avoid large transient 4D buffers, avoid conv3D-like
ops); (c) **tile the decode** so footprint is bounded by design and independent of output
resolution — with overlap handling that provably avoids seams; (d) distil from the original
decoder to preserve the generative latent space (Neodragon's trick, reused); (e) **quantise it
properly** and report where colour fidelity breaks.

**Risk.** Low. Highly likely to work, immediately useful at work, and the tiling claim is clean.
Less prestigious as a standalone paper — consider making it a section of P1/P3, or an MAI/embedded
workshop paper plus a patent.

**Patent claim shape.** Strong and practical: *"tiled decoding of a latent representation with
bounded on-chip working set, wherein tile boundaries are selected such that the receptive-field
halo is contained within the on-chip buffer, and a distillation objective preserves the generative
latent space of a reference decoder."*

---

## P5. Which Generative Paradigm is NPU-Optimal?
### *The measurement paper that merges both of your directions*

**Claim.** The ranking of generative paradigms is **hardware-dependent**, every published
comparison is implicitly GPU-benchmarked, and the mobile-NPU ranking has never been computed. The
NPU-relevant axes are **graph-launch count, shape staticness, KV-cache dynamics, token count, and
numeric tolerance** — see the table in `03_prior_art_paradigms.md` §3.

**Why this is a good paper.** It is cheap (no pretraining — use public checkpoints), it is novel as
a *question*, it produces a reusable artefact, and it contains at least three results that will
surprise people:
1. `[HYPOTHESIS]` **Normalizing flows are the worst paradigm for an integer NPU**, despite the
   "single pass" appeal, because invertibility is numerically fragile under INT8.
2. `[HYPOTHESIS]` **Masked discrete diffusion tolerates W4A8 where continuous diffusion does not**,
   because it commits tokens by argmax each step instead of accumulating a continuous residual —
   so quantisation noise must flip an argmax to matter. This is the same mechanism Neodragon
   described as error "compounding quickly" — discrete generation short-circuits it.
3. `[HYPOTHESIS]` **Linear attention does not help on HMX** (see P3).

**Method.** Pick one public checkpoint per paradigm — continuous diffusion (SANA / SDXL), few-step
flow map (SANA-Sprint / SDXL-Lightning), one-step (NextGAN / ROAD-style), AR next-scale (Infinity),
masked discrete (Nemotron-Labs-Diffusion-Image or Lumina-DiMOO), NF (STARFlow). For each: export to
QNN, record what **fails to compile** and why (this is half the contribution), then measure
ms/image, energy/image, peak memory, and quality-vs-bit-width curves across the four HMX
fixed-point modes (A16W16, A16W8, A8W8, A8W4).

**Risk.** Low-medium. Main risk is that several models simply won't export — **but that is the
result**, not a failure. Report it.

**Venue.** MLSys / EMDL / MobiSys; or a CVPR "analysis" track paper.

---

# TIER 2 — strong, do after Tier 1

## P6. Few-Token Binary-Latent Masked Discrete Generation on an Integer NPU
### *The closest thing to a "new paradigm" that you can actually win*

**Claim.** The unclaimed combination is **~128 binary/discrete tokens per 1024² image × ~8
refinement steps × fixed-length static graph × integer-only arithmetic**. Every ingredient now
exists separately; nobody has assembled them, and the assembly's advantage is *defined by* the
hardware constraint you understand better than the people who built the ingredients.

**Ingredients that already exist.** Nemotron-Labs-Diffusion-Image (8 B masked discrete diffusion,
**GenEval 0.90 / DPG 86.9** at 1024 px — the quality gap is closed); token editing (32 NFEs ≈ 64
without editing); ReMDM remasking; Infinity's bitwise infinite-vocabulary tokenizer; 1D tokenizers
at **64–128 tokens per 1024² image** (MacTok, SemTok, Instella-T2I).

**Why it's NPU-native** (all `[DERIVED]`): fixed sequence length → **one static graph**, no KV
cache → no dynamic memory, 128 tokens → **trivially VTCM-resident** (attention becomes free),
discrete output → **argmax-only numeric tolerance**, no noise schedule / no timestep-modulated
activation ranges → **P1's problem does not exist**, sampling is categorical not Gaussian → no FP
RNG in the graph.

**Risk. High.** This needs real pretraining of a tokenizer + a masked transformer. Do **not** start
here. Start with P5's quantisation-robustness experiment on the *existing* Nemotron checkpoint — if
the W4A8 robustness hypothesis holds, you have the evidence to justify P6, and if it doesn't, you've
saved yourself a year.

**Patent claim shape.** Good: *"integer-only generative image synthesis wherein a fixed-length
discrete token field is refined over a predetermined number of static-graph passes, the
per-pass output being committed by argmax such that quantisation error does not propagate
across passes."*

## P7. Cross-NPU Portability of Generative Models
### *Uniquely yours — nobody else has both toolchains*

**Claim.** INT8 is provably non-portable for discriminative models — the sign of the speedup flips
with the CPU dot-product ISA (up to **2.1× faster** with SDOT/VNNI, **1.7× slower** without), INT8
outputs agree only **958–965/1000** across targets with different integer kernels, and one NPU
**failed silently** on a BYO-QDQ graph (accuracy 0.75 → 0.005 while compiling and running cleanly)
`[MEASURED: 2609.16085]`. For a **4-step generative** model these divergences compound into visibly
different images. Nobody has measured this, and "same model, same seed, two NPUs, different
picture" is both a great figure and a real product problem.

**Method.** One architecture, one set of weights, exported through AIMET→QNN and the Exynos
toolchain. Report per-seed pixel divergence, FID/CLIP/GenEval deltas, and which *ops* cause the
divergence. Then propose **portability-hardened design rules** (ops whose integer semantics are
identical across vendors) and show a hardened variant that converges.

**Risk.** Low. **Effort.** Moderate, and overlaps your day job almost completely.
**Venue.** MLSys / EMDL / DATE. **Patent:** moderate — claims around portability-hardened op
selection and cross-target equivalence validation.

## P8. Depth-in-Time vs Depth-in-Space: the NPU-Optimal Params/Steps Allocation
### *Does a tiny on-chip-resident core beaten many times win?*

**Claim.** On an NPU the per-step cost has a term GPUs don't have: weight traffic DRAM→VTCM, every
step. `[HYPOTHESIS]` There is therefore a regime where a **small weight-shared core whose weights
are VTCM-resident, iterated many times**, beats a large model run few times at equal latency —
inverting the GPU-era conclusion that step distillation always wins.

**Prior art.** Looped Diffusion Transformer (`2609.40305`), LoopPrune (`2611.22757`), dLoop,
Looped Uniform DLMs, "Intelligence per Iteration" — **all GPU-oriented**; the parameter-sharing
motivation is parameter *count*, never on-chip residency. Samsung's "Fixed-Size Reusable
Structures" (`2411.06119`) is the closest in spirit (one reusable block, explicitly for on-device)
but is motivated by uniformity/scalability, not memory hierarchy, and is evaluated on
unconditional CelebA.

**Method.** Measure the actual iso-latency frontier: sweep `(params, steps, loop depth)` on HTP,
with explicit instrumentation of weight-DMA bytes per step. Find whether a VTCM-resident regime
exists at all — at INT4, 6 MiB of weights is only **~12 M params**, which is probably too small
for T2I. So the honest version of this is likely *"we show the on-chip-resident regime does **not**
reach useful quality for T2I, and here is the crossover"*, possibly with a positive result for a
**hybrid**: VTCM-resident shared core + a few DRAM-streamed layers.

**Risk.** Medium-high, and may be a negative result. But the frontier measurement is novel and
useful either way, and it directly informs how you budget your `lvm-optimizer` levers.

---

# Not recommended

- **"Invent paradigm #10."** Nine live paradigms, each with a well-funded lab. See
  `03_prior_art_paradigms.md` §1.
- **One-step via flow maps / consistency.** Crowded to saturation in 2026 (FACM scaled it to 14 B;
  DuMo, Long-Short Flow-Map, Flow-Map GRPO, three MeanFlow variants).
- **"Mobile-friendly architecture + step distillation"** as a standalone contribution — SnapGen,
  SnapGen++, EdgeFusion and Neodragon all occupy this.
- **Caching / step-skipping levers** (FORA, ZEUS, TeaCache) as a *paper*: interval-dependent
  control flow is hostile to a statically compiled NPU graph. Worth a paragraph explaining *why
  they don't transfer to NPU* — that paragraph is more novel than the lever.
- **Elastic supernets for heterogeneous devices** — SnapGen++ did it.

---

# Recommended sequence

```
Week 1–2   P1 diagnostic: per-layer × per-timestep activation range traces.
           → decide M1 vs M2. This figure is the seed of everything.
Week 3–6   P1 M1 training-free fold on a 4-step model + AIMET static re-quant + HTP latency.
           → first paper's core result; also the strongest patent.
Parallel   P2 op-level microbenchmarks on HTP + Exynos (grindy, start early, runs in background).
Month 2–4  P1 M2/M3 fine-tune at 256²/512². P4 decoder work (fast, useful at work immediately).
Month 3–5  P5 paradigm survey — cheap, uses public checkpoints, merges both directions,
           and its result decides whether P6 is worth starting.
Month 6+   P3 (needs P2's cost model) and then either P6 or P7 depending on P5's outcome.
```

→ `05_experiment_plan.md` for the week-1 detail, `06_patent_angles.md` for claim drafting.
