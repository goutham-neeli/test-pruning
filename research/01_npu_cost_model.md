# The NPU Cost Model for Diffusion Models
### What actually costs time on a Hexagon / Exynos NPU — and why every published T2I architecture gets it wrong

> ⚠️ **REVISED 2026-12-03 after adversarial debate — see [`09_debate_revision.md`](09_debate_revision.md).** **Fact #3 / R2 (VTCM token budget) is killed as a capacity law** (streaming attention + dit.xpu's 0.02 ms stall); **Fact #6's 56%/2.3× is unidentified (≈20–85%)**, FraQAT ran at **256 tokens**, and the §7.2 caveat had its **sign backwards**; **Fact #1's 6–7×** is a kernel-part ratio, model-level is **≈2.5–3.4×**; **Fact #7's decoder share is ≈16–18% with CFG**; **R7 does not generalise to SANA**.

> **Purpose.** This is the technical foundation for Direction 1. Every design idea in
> `04_research_proposals.md` is derived from a fact in this file. Facts are tagged
> `[MEASURED]` (published measurement, with citation), `[DERIVED]` (my arithmetic from a
> measured fact), or `[HYPOTHESIS]` (needs your bench to confirm).

---

## 0. The one-paragraph version

On an NVIDIA GPU, a diffusion transformer's cost is ≈ FLOPs, attention is cheap (FlashAttention
has high arithmetic intensity on tensor cores), and activations are FP16/BF16 so numerics are a
non-issue. **On a mobile NPU all three of these are false.** Cost is set by (a) how much work
lands on the *vector* unit rather than the *matrix* unit, (b) whether activations survive INT8,
and (c) whether the attention working set fits in ~8 MiB of on-chip memory. FLOPs are a
third-order term. Every published mobile T2I model (SnapFusion, MobileDiffusion, SnapGen,
SnapGen++, EdgeDiT) optimizes FLOPs/params/latency-as-measured but *not these three variables
directly* — and the one paper that actually deployed to a Hexagon NPU at scale (Neodragon,
Qualcomm's own) had to retreat to **W8A16** to keep quality, which halves matrix throughput.
That retreat is the headline opportunity.

---

## 1. Hexagon NPU structure (the three engines)

| Engine | What it does | Consequence for diffusion |
|---|---|---|
| **HMX** (Hexagon Matrix eXtension) | Tensor/matrix core. Tile-first operand order, 32×32 tiles. Fixed-point modes: **A16W16, A16W8, A8W8, A8W4** (integer `(8/16)×(4/8/16)`), plus FP16×FP16. Also accelerates conv, **depthwise/small-group conv**, **fused activations**, **per-output-channel scaling**. | All your GEMMs want to live here. ~45 TOPS INT8 on Snapdragon X Elite. **A8W4 is the floor — no INT4 activation path** (see §7.1). |
| **HVX** (Hexagon Vector eXtension) | SIMD vector unit. Executes softmax, normalization, activation functions, transposes, repacking, quant/dequant. | **This is the bottleneck.** No native `exp` instruction. |
| **Scalar cores + DMA** | Control flow, UserDMA to move operands DRAM→VTCM. | Dynamic shapes / data-dependent control flow force CPU fallback and graph splits. |

**On-chip memory:** 1 MiB L2 + **8 MiB TCM** (configurably VTCM), plus small activation/weight
memories inside HMX. HMX operands *must* be staged in VTCM. `[MEASURED: dit.xpu, arXiv 2611.19261]`

---

## 2. Fact #1 — Softmax, not GEMM, is the attention bottleneck

Measured on **Hexagon v79** inside a FlashAttention kernel during prefill: `[MEASURED: arXiv 2610.40039]`

```
Total FA kernel latency        2.76 ms
  ├─ softmax on HVX            1.87 ms   (68%)
  └─ matrix compute on HMX     0.28 ms   (10%)
```

- Softmax costs **33 arithmetic ops per element**; **20 of the 33** are polynomial evaluation +
  exponent adjustment, i.e. software emulation of `exp`. HVX has no native exponential.
- Softmax drives HVX to **85% of its compute roofline** → softmax is *compute-bound*, not
  memory-bound. You cannot DMA your way out of it.
- HMX stalls waiting on HVX softmax output → **pipeline bubbles**. The matrix unit idles.
- The softmax share of kernel latency **rises with sequence length** (swept 64 → 3072 tokens).
- A hardware LUT for softmax (as on some DPU-based NPUs) **does not fix it** — the bubbles move
  but don't disappear. `[MEASURED: Finding #2, arXiv 2610.40039]`

**`[DERIVED]` Effective cost ratio.** A FLOP spent inside softmax-attention costs roughly
**6–7× more wall-clock** than the same FLOP in the GEMM it feeds, on the same chip. On an H100
with FlashAttention the ratio is ≈1. **This single number invalidates FLOP-matched architecture
comparisons for NPU targets.**

> Corroboration from a different vendor's silicon: removing self-attention from the
> high-resolution stages of SnapGen's UNet cut FLOPs by **17%** but latency by **24%** on an
> iPhone 15 Pro — latency fell 1.4× faster than FLOPs. `[MEASURED: SnapGen, arXiv 2412.09619]`

---

## 3. Fact #2 — Activation×activation GEMMs are penalised; weight GEMMs are not

HMX expects operand shapes `M × C_in` and `C_out × C_in`, and **auto-transposes its second
operand**. Therefore: `[MEASURED: arXiv 2610.40039 §5.2.2, Fig. 12]`

- **Weight GEMM** (`activation · Wᵀ`): the weight is static → packed and transposed **offline**,
  reused every step. Zero runtime HVX cost. HMX runs clean.
- **Double-activation GEMM** (`A₁ · A₂`): `A₂` is produced at runtime → **HVX must transpose and
  repack it before every single GEMM invocation.**

Measured consequence on a gated-delta-net layer (which is full of double-activation GEMMs):
**HMX utilisation collapses to 3.8–3.9%**, and HVX instruction counts — dominated by
*conversion, ALU, load/store* — grow linearly with sequence length.

**Why this matters for diffusion specifically:** attention contains exactly two
double-activation GEMMs (`QKᵀ` and `PV`). So attention is penalised **twice** — once by softmax
on HVX (Fact #1) and again by runtime operand repacking (Fact #2).

**`[MEASURED]` The same paper's Finding #3 is a warning for the naive fix:** a linear-attention /
SSM-style layer (GDN) with a fixed-size state ran **slower** on Hexagon than full attention did —
0.29–0.70× of GPU speed vs 2.7–6.4× for full attention. Full attention has a vendor-tuned
HMX kernel; your clever linear-attention recurrence has chunked double-activation GEMMs and no
kernel. **"Linear attention is NPU-friendly" is false as stated.** It is only friendly if the
recurrence is expressed as weight-GEMMs + cheap elementwise, and a kernel exists.

---

## 4. Fact #3 — VTCM is 8 MiB and your K/V doesn't fit

`[MEASURED: dit.xpu, arXiv 2611.19261]` One layer's **image K/V in SD3.5-Medium occupies 24.0 MiB**
against **8 MiB of total on-chip TCM** — a 3× overflow, before you account for Q tiles, text K/V,
intermediates and staging buffers. The result is batched reloads of the same operands from DRAM,
and the paper's whole contribution is scheduling around this.

> **Vendor corroboration, added 2026-12-03.** Qualcomm's own next-generation NPU pitch leads with
> a **"50% larger NPU memory subsystem [that] allows more model state, activations and intermediate
> tensors to remain on-chip"**. `[MEASURED: qualcomm.com/news/onq/2026/09]` The people who build the
> silicon have independently identified on-chip residency as the binding constraint and are
> spending area on it. That is the strongest external validation of this Fact available — and it
> also means the cliff **moves** on future parts rather than disappearing.

**`[DERIVED]` The budget, written as a design constraint.** For K/V to be VTCM-resident:

```
2 · S · D · bytes_per_elem  ≤  V_budget        (V_budget ≈ 5–6 MiB after staging overhead)
```

| precision | D = 1536 | D = 1152 | D = 768 |
|---|---|---|---|
| FP16 / INT16 (2 B) | S ≤ ~1000 | S ≤ ~1360 | S ≤ ~2040 |
| INT8 (1 B) | S ≤ ~2040 | S ≤ ~2720 | S ≤ ~4080 |

**This is the single most actionable number in this document.** It says: for a Hexagon-native
diffusion transformer at D≈1152–1536, the token budget is **~1–2 k tokens**, and INT8 activations
*double* the token budget — i.e. A8 buys you resolution, not just speed.

**`[DERIVED]` What 1024 tokens means for image resolution.** To render 1024×1024 with ≤1024
tokens you need an effective **32× spatial compression**: e.g. a DC-AE-style f32 autoencoder
(32×32 latent, patch 1), or f16 + patch-2 (64×64 latent → 1024 tokens). Standard SD-style f8 +
patch-2 gives 4096 tokens — **4× over budget**. SnapGen++ lands at 64×64 = 4096 tokens and has to
introduce sparse attention to cope `[MEASURED: arXiv 2601.08303]`; the alternative nobody has taken
is to **compress the latent until attention becomes free**.

---

## 5. Fact #4 — Non-GEMM ops are structurally expensive, and sometimes don't map at all

- LayerNorm and GELU "incur disproportionate cost or lack hardware support" on Hexagon; on a
  MediaTek APU **LayerNorm and PReLU fail to map to the accelerator at all**, and GELU runs at
  **5.8× the normalised latency of a 3×3 convolution**. `[MEASURED: cross-platform studies; see
  BIBLIOGRAPHY → 2609.16085, 2610.40039, 2604.23647]`
- Non-GEMM ops (softmax, LayerNorm, GELU) "often become the main bottleneck because of their
  nonlinear operations". A dedicated HW softmax unit is **942 µm²** and a LayerNorm unit
  **1199 µm²** in Samsung 28 nm — i.e. these are *not* free in silicon either, which is why
  vendors emulate them on the vector unit. `[MEASURED: arXiv 2604.23647]`
- Every non-GEMM op is also a **graph-partitioning hazard**: unsupported/awkward ops fragment the
  graph into subgraphs, some of which fall back off the NPU, and each boundary costs a
  materialisation + requantisation.

**`[DERIVED]` Op-class cost ranking for architecture design (Hexagon-like NPU):**

```
cheap      │ weight GEMM (INT8/INT4), pointwise conv, depthwise conv, residual add, ReLU/ReLU²
moderate   │ RMSNorm, sigmoid/SiLU (LUT-able), per-tensor requant
expensive  │ LayerNorm (mean+var reduction), GELU (erf/tanh), transposes & reshapes, concat on
           │ a dynamic axis, broadcast elementwise multiply (AdaLN modulation)
very bad   │ softmax over long sequences, double-activation GEMM, dynamic shapes, data-dependent
           │ control flow, online Hadamard/rotation, per-token or per-group dynamic quantisation
```
## 6. Fact #5 — The NPU demands *static* quantisation, and diffusion is the worst possible fit

NPU quantisation constraints `[MEASURED: Quant.npu, arXiv 2605.20295]`:

1. **Integer arithmetic preferred** — integer MAC units dominate on area/energy (>10× perf and
   4× energy efficiency vs mobile GPU).
2. **Fully static quantisation required.** No on-the-fly min/max. A tree reduction over a
   128-element INT8 vector costs **≥7 vector instruction cycles** — dynamic quantisation is a
   per-tensor bottleneck, every tensor, every step.
3. **Coarse granularity only.** Systolic-array cores want **per-tensor activations + per-channel
   weights**. Fine-grained per-block quantisation is inefficient.
4. **No online rotations.** Of the four Hadamard rotation types used by modern PTQ, only `R1`/`R2`
   (fused into weights offline) are deployable; `R3`/`R4` need **online floating-point** → dead on
   arrival for an integer NPU graph.

Now cross-reference with what diffusion PTQ research actually does:

| Method | Mechanism | Deployable on a static QNN graph? |
|---|---|---|
| ViDiT-Q | token-wise **dynamic** activation quant, online params per group | ❌ |
| PTQ4DiT | fixed channel balancing | ⚠️ insufficient across timesteps (its own ablation) |
| TaQ-DiT / TCAQ-DM | **per-timestep** scales / timestep-channel adaptive | ❌ (needs N scale sets + runtime switch) |
| Hierarchical Timestep Grouping | one scale **per timestep cluster** | ⚠️ only if you compile one graph per cluster |
| HQ-DM / rotation-based | **online** Hadamard transform | ❌ |

**`[DERIVED]` The entire diffusion-quantisation literature is solving the GPU version of the
problem.** Its central trick — let the activation scale vary with timestep and/or token — is
precisely the thing a statically-compiled NPU graph forbids. This is why:

> `[MEASURED: Neodragon, arXiv 2511.06055, Table 9]` Qualcomm AI Research's own on-device video
> DiT, built with AIMET PTQ and full hardware access, shipped at **W8A16 for every module** (CLIP
> and DistilT5 left at FP16), and still only reached **deploy SQNR of 29 / 22 / 24 dB** for its
> three MMDiT stages. They explicitly note "the quantization loss, despite minimal for each model,
> **compounds quickly**" along the pipeline, and that cutting to 1 timestep per stage was needed
> as much to stop error compounding as to save latency.

**This is the gap, stated as a number.** A16 → A8 roughly halves HMX time (§7 measures it at
30.5% end-to-end), and 22 dB SQNR is ≈8% relative error. Both are architecture problems, not
calibration problems — and nobody has attacked them architecturally.

### 6.1 Why diffusion activations are non-stationary (the mechanism)

Published analysis of massive activations in DiTs: the massive-activation channels are
**"spatially distributed, channel-concentrated, AdaLN-related, and primarily timestep-modulated"**,
and align closely with the residual scaling factors produced by AdaLN.
`[MEASURED: arXiv 2607.02968, 2505.18584]`

So the causal chain is:

```
timestep embedding → MLP → γ(t), β(t)  →  broadcast multiply onto normalised activations
    → per-channel outliers whose magnitude moves with t
    → one static per-tensor scale cannot cover the range
    → forced to A16, or forced to per-timestep scales (undeployable)
```

**`[DERIVED]` The algebraic escape hatch.** AdaLN is linear in the activation, so for a GEMM that
immediately follows modulation:

```
y = W · (γ(t) ⊙ LN(x) + β(t))
  = (W · diag(γ(t))) · LN(x)  +  W · β(t)
  └────── foldable ──────┘      └─ constant bias ─┘
```

For a **few-step** model the timesteps are a fixed, tiny set (t ∈ {t₁..t₄}), so `γ(t)` and `β(t)`
are **compile-time constants**. Therefore `W·diag(γ(t))` can be folded and quantised offline
per step (this is exactly the SmoothQuant per-input-channel identity), and:

- the activation entering every GEMM is plain `LN(x)` → **unit variance, timestep-invariant → one
  static per-tensor scale is correct by construction**;
- the AdaLN broadcast-multiply, the timestep MLP, and the embedding all **leave the runtime graph
  entirely** (Fact #4 "expensive" row, deleted);
- cost is K extra weight sets for the modulated linears, which is the thing to budget and bound.

This is Proposal **P1** in `04_research_proposals.md`. I could not find any paper doing it.

---

## 7. Fact #6 — At the best deployed operating point, ~56% of the step is not matrix multiplication

### 7.1 What HMX actually supports — and a correction

**CORRECTED 2026-12-03.** An earlier draft of this section claimed "A8W4 is the hardware floor,
the precision lever is exhausted." **That was wrong**, and the error is instructive: it read a
2023 datasheet as a statement about current silicon.

From Qualcomm's Hot Chips **2023** Hexagon NPU presentation
(`papers/hotchips2023_hexagon_npu.pdf`, verbatim) — a **v73-era** part: `[MEASURED]`

> **"Fixed-point: A16W16, A16W8, A8W8, A8W4. Floating-point: FP16*FP16"**
>
> HMX integer bit widths (activations × weights): **"Integer: (8/16) * (4/8/16)"**

But FraQAT's device is a **Snapdragon 8 Elite (v79-class)**, and Qualcomm's current public
material says: `[MEASURED: qualcomm.com/news/onq/2026/09/hexagon-npu-agentic-ai-architecture]`

> **"Support for INT2, INT4, INT8, FP8 and FP16 gives developers more flexibility to balance
> performance, memory, model quality and power."**

Note what that sentence does **not** do: **it never distinguishes activation precision from weight
precision.** The one concrete v79 datapoint available is weight-side — an FP8 path validated for
diffusion transformers on SM8750 uses the `activation.hf weight.f8` instruction path with FP32
accumulation, i.e. **FP8 weights with FP16 activations.**

**Careful surviving statement.** `[DERIVED]` The activation side appears to be 8- or 16-bit
integer (or FP16); the sub-8-bit formats Qualcomm advertises are **weight-side**. So A8 is
*probably* still the activation floor, and A8W4 is the most aggressive mode with an 8-bit
activation path — but **"the ladder is exhausted" overstates it**, there are weight-side formats
(FP8 weights, possibly OCP MX formats — claimed on a vendor-adjacent blog but **absent from
Qualcomm's own page, so treat as unverified**) that have not been taken, and this needs settling on
your own bench rather than from datasheets.

**Why the thesis does not depend on it — and gets stronger.** The Amdahl argument in §7.2 is
**precision-independent**: improving GEMM precision never reduces non-GEMM time, so **every further
step down the weight ladder makes the non-GEMM share larger, not smaller.** The claim to make is
not "this is all that's left" but **"this is increasingly where the time is."**

Two more lines from the same deck that matter for design:

> HMX **"ISA accelerates: Matrix multiply · Convolutional layer · Depth-wise and other small group
> sized convolutions · Fused activation functions · Per output-channel scaling"**

→ depthwise convolution is **HMX-accelerated**, not a vector-unit op (so SANA's Mix-FFN depthwise
conv runs on the matrix unit — good); certain activation functions are **fused for free**; and
**per-output-channel weight scaling is native**, which is exactly the quantisation granularity
Quant.npu says to use (§6).

And Qualcomm's own framing of the outlier problem:
> **"Transformers have outliers due to softmax (Bondarenko et al. 2023), but QAT naturally pulls in
> the outliers."**

Note what's missing from that sentence: **diffusion's outliers are not (only) from softmax — they
are AdaLN-driven and timestep-modulated** (§6.1). Qualcomm's stated remedy (QAT) is what FraQAT
does. The architectural remedy is unclaimed.

### 7.2 The Amdahl decomposition

> **FraQAT** (Samsung AI Center Cambridge) quantised **SANA 600M** with static QAT and deployed it
> on a **Samsung S25U / Snapdragon 8 Elite HTP (SM8750-AB)**:
> **A8W4 = 66 ms per forward step**, **A16W4 = 95 ms** → **30.5% improvement**.
> All linear layers at W4A8 except the final layer at W4A16. Static scales precomputed from 100
> samples at a 3-sigma inlier range. `[MEASURED: arXiv 2510.14823, Sec. 4.3]`

Halving activation bit-width halves HMX time and leaves HVX / non-GEMM time unchanged. Let `G` be
GEMM time at A16 and `N` non-GEMM time:

```
G + N = 95          (A16W4)
0.5G + N = 66       (A8W4)
=>  G = 58 ms,  N = 37 ms
```

So at the **deployed** operating point (A8W4, 66 ms):

| | time | share of step |
|---|---|---|
| GEMM on HMX | 29 ms | **44%** |
| **non-GEMM (HVX + DMA + graph)** | **37 ms** | **56%** |

**`[DERIVED]` At the state-of-the-art on-device operating point, the majority of step latency is
*not* matrix multiplication.** Eliminating non-GEMM work entirely would take 66 ms → 29 ms, a
**2.3× speedup with zero FLOP reduction.**

> **CORRECTED 2026-12-03 (debate, `09` §2.3) — this caveat originally had its sign backwards.**
> If A8 needs *more* requantisation work than A16, the precision-invariant time comes out
> **smaller**, not larger (≈31.7 ms / 48% at 1.2× extra requant work). More fundamentally, the
> split is **not identified by the data**: with `r` = the A16→A8 speedup of precision-sensitive
> work, `I = 95 − 29·r/(r−1)`, giving **≈20–85%** over plausible `r`. FraQAT also ran at **512² =
> 256 tokens**, where most of the invariant term looks like fixed per-op overhead. Treat "56%" and
> "2.3×" as one point in a wide range; the A8/A16 per-op profile (E0′) is what identifies it.

### 7.3 And this is measured on the *friendliest possible* model

**SANA is already the most NPU-friendly public T2I architecture there is** `[MEASURED: arXiv 2410.10629]`:

- **AE-F32C32P1** — 32× deep-compression autoencoder, 32 latent channels, **patch size 1** → at
  1024² the token count is **32×32 = 1024**. That is *exactly* the VTCM-resident budget from
  Fact #3, by accident.
- **No softmax anywhere** — ReLU linear attention. Fact #1 is pre-emptively neutralised. Its inner
  `ReLU(K)ᵀV` product is only `d×d`, so unlike a GDN-style recurrence its double-activation
  transposes are over *small* matrices (Fact #2 applies weakly, not catastrophically).
- **NoPE** — first DiT to remove positional embedding entirely → no RoPE tables, no sin/cos, no
  per-token index arithmetic in the graph.
- **Mix-FFN** — inverted residual with a 3×3 **depthwise conv** inside the FFN, supplying locality
  in place of PE. And per §7.1, depthwise conv is HMX-accelerated.

So on the best available starting point, with the most NPU-friendly attention design in
publication, and at the most aggressive precision the silicon supports — **56% of the step is
still non-GEMM.** A softmax-attention MMDiT (FLUX.2-Klein, SD3.5) would be considerably worse.

### 7.4 The headroom, stated plainly

| Lever | Status | Headroom |
|---|---|---|
| Activation precision A16 → A8 | **already taken** by FraQAT | — |
| Weight precision → W4 | **already taken** | — |
| Weight-side formats below W4 (FP8-weight path, possibly MX) | **not taken**; shrinks the GEMM term further | unquantified — and *raises* the non-GEMM share |
| **Eliminate non-GEMM / HVX work** (Facts #1, #2, #4, §6.1) | **untouched by any paper** | **up to 2.3×** |
| Token / FLOP reduction | partly taken (SANA's f32 AE) | model-dependent |
| HMX tile alignment & utilisation | unexamined | unknown, measure it |

Compare EdgeDiT's 1.65× for −46% FLOPs *with a quality regression*. **FLOP reduction is
well-mined and every remaining precision step makes the problem worse, not better: the non-GEMM
56% is the one large lever nobody has pulled, and it is an architecture problem.**

**State of the art to beat: SANA-600M, static A8W4, 66 ms/step, Snapdragon 8 Elite HTP.**

> Caveat to verify before quoting: SANA's own INT8 inference engine reportedly keeps normalisation
> layers, the linear-attention block, and cross-attention K/V projections at full precision. If
> FraQAT inherits any of that, `N` is larger still.

## 8. Fact #7 — The decoder is now the bottleneck, and it's a graph problem not a FLOP problem

- Qualcomm AI Hub, SD1.5 on Galaxy S23 Ultra (Snapdragon 8 Gen 2), QNN binary on NPU:
  **text encoder 11.371 ms, UNet 255.354 ms, VAE decoder 392.074 ms.** A further-optimised INT8
  variant: **7.012 / 116.181 / 234.171 ms.** The decoder is **1.5–2.0× a UNet step** in both.
  `[MEASURED: Qualcomm AI Hub / qualcomm/Stable-Diffusion-v1.5 model card]`
- `[DERIVED]` Decoder share of end-to-end at 4 steps:
  **392/(4·255+392) ≈ 28%**, and for the optimised variant **234/(4·116+234) ≈ 34%** — the share
  *rises* as the backbone gets faster.
- The counter-example is instructive, not contradictory: **SnapGen++ reports decoder 120 ms vs DiT
  360 ms/step** → only **7.7%** at 4 steps. `[MEASURED: arXiv 2601.08303]` But they got there by
  building a bespoke tiny decoder precisely because the default one didn't work. **28–34% is what
  you pay if you don't do decoder work; ~8% is what it costs to do it.** That delta is the size of
  the prize.
- SnapGen found its decoder could not run on the Neural Engine at all, "resulting in a huge
  runtime", and had to make it thinner + SepConv-based. `[MEASURED: arXiv 2412.09619]`
- Neodragon: the native decoder is only **226M params** but "its forward computation graph
  requires storing large 4D feature-map buffers. This made it impossible to fit even a single
  forward pass on the mobile platform." Shrinking the latent let it fit but it ran at
  **3500 ms**; root cause was **conv3D**. Fix was Asymmetric Decoder Distillation (swap in a
  mobile-friendly decoder, >20× params reduction, keep the generative latent space).
  `[MEASURED: arXiv 2511.06055]`
- "As the efficiency of DiT improves, the latency bottleneck has gradually shifted towards the
  VAE decoder." `[MEASURED: Flash-VAED, arXiv 2602.19161]`

**`[DERIVED]`** Params and FLOPs told you nothing here. **Peak live feature-map footprint** and
**op support** told you everything. A 226M decoder was unrunnable; a 10M one was fine.

---

## 9. Fact #8 — "Quantize once, deploy anywhere" is false, and that is a research opportunity

`[MEASURED: arXiv 2609.16085]` across 7 hardware classes (ARM/x86 CPU, dGPU, Jetson iGPU, NVDLA,
Qualcomm Hexagon HTP, DEEPX DX-M1):

- The **sign** of the INT8 speedup is set by the CPU dot-product ISA: up to **2.1× faster** with
  SDOT/VNNI, **1.7× slower** without — identical model, identical runtime.
- INT8 outputs agree **1000/1000** when two targets share an integer kernel, and only
  **958–965/1000** when they don't.
- A bring-your-own QDQ graph **failed silently** on one NPU (external scales ignored; accuracy
  0.75 → 0.005 while compiling, profiling and running without error).

**`[DERIVED]`** This is why your Qualcomm-vs-Exynos experience is a research asset: *cross-NPU
portability of a generative model* is an unstudied axis. "Same FID on both NPUs" is a publishable
claim, and a hard one.

---

## 10. The design rules that fall out

Ranked by expected latency leverage on a Hexagon-class NPU:

| # | Rule | Derived from |
|---|---|---|
| R1 | **Make static A8W4 achievable by construction.** Architectural stationarity beats clever calibration — and unlike calibration tricks, it is deployable on a static graph. | Fact #5, §6.1, §7.1 |
| R2 | **Keep S·D under the VTCM budget** (~1–2 k tokens). Buy this with latent compression, not with sparse attention. | Fact #3 |
| R3 | **Move FLOPs out of attention and into weight GEMMs.** Wider/FFN-heavier and shallower beats narrow/deep/attention-heavy at equal FLOPs. | Facts #1, #2 |
| R4 | **Delete vector-unit work from the runtime graph** — fold modulation, prefer RMSNorm/ReLU², avoid GELU, avoid transposes, keep shapes static. | Facts #4, #5 |
| R5 | **Budget peak live feature-map footprint, not params**, especially in the decoder; and co-design the decoder for the NPU. | Fact #6 |
| R6 | **Hoist every step-invariant computation out of the denoising loop** (text K/V, RoPE tables, folded modulation constants). | Facts #2, #5 |
| R7 | **Don't assume linear attention / SSM helps.** It must be expressible as weight-GEMMs, or a vendor kernel must exist. | Fact #2, Finding #3 |

### The claim worth staking
> Published mobile T2I work optimizes `{params, FLOPs, measured-latency}` against an FP16
> deployment. The actual NPU objective is
> `{activation bit-width, vector-unit op count, on-chip working set, peak feature-map footprint}`
> — four variables that no published architecture search has ever used as its cost function.

Next: `02_prior_art_ondevice.md` for who has done what, then `04_research_proposals.md`.

---

## 11. The shelf life of this analysis — and why that argues for moving now

`[MEASURED: qualcomm.com/news/onq/2026/09/hexagon-npu-agentic-ai-architecture; corroborated by
trade coverage]` Qualcomm's next-generation Hexagon NPU announcement contains two items that bear
directly on everything above:

1. a **"50% larger NPU memory subsystem"** so that **"more model state, activations and
   intermediate tensors [can] remain on-chip"**; and
2. an **"Element Accelerator, a dedicated block for transformer workloads"**, sitting alongside the
   existing scalar, vector and matrix units.

Read those against Facts #1–#4. HVX is the unit that currently executes softmax, LayerNorm and
GeLU/SiLU — **exactly the non-GEMM majority this document identifies as the dominant cost.** So:

**This is the strongest possible validation of the diagnosis.** Qualcomm independently identified
the same two bottlenecks — non-GEMM transformer ops, and on-chip residency — and is spending
silicon area on both. The analysis above is not a speculative reading of the hardware; it is the
same reading the vendor arrived at.

**It is also a clock.** `[HYPOTHESIS]` If a future part accelerates softmax/normalisation in
dedicated hardware, the architectural lever in §7.4 shrinks on that part.

Four things preserve the value, and they should be stated in any paper's discussion section:

- **The installed base runs current silicon for years.** v79-class parts are what ship today and
  what the deployed fleet will be running for roughly the next two years. Architecture-level wins
  remain deployable for that entire window.
- **Amdahl does not care.** An accelerator reduces non-GEMM cost; it does not eliminate it. A 4×
  faster softmax unit turns 56% into ~24% — still the second-largest term, and still worth
  designing against.
- **A transformer accelerator does nothing about activation outliers.** P1's quantisation-
  stationarity contribution is **orthogonal** to this hardware change: no amount of softmax
  acceleration makes a timestep-modulated activation range fit a single static scale.
- **A larger memory subsystem moves the cliff, it does not remove it.** Fact #3's budget is a
  formula, not a constant; +50% VTCM multiplies the token budget by 1.5 and the *shape* of the
  constraint is unchanged.

**Strategic consequence.** Prioritise the architecture-side work (P1, I1, I2) over the slower
cost-model/NAS programme (P2, P3). The former is publishable on current silicon within months; the
latter risks being overtaken by the hardware it is characterising.
