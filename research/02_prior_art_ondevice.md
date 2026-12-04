# Prior Art Map — Direction 1: On-Device / NPU-Aware Diffusion
### Who has done what, how good it is, and exactly where the holes are

> ⚠️ **REVISED 2026-12-03 after adversarial debate — see [`09_debate_revision.md`](09_debate_revision.md).** EdgeDiT teardown: drop the "vs FID 2.27" comparison (cfg 1.5 vs CFG 4) and the "latency excludes sampling" line; EdgeDiT's text and table swap the 1.65×/1.45× device figures. Neodragon used W8A16 PTQ — it did not "retreat" from A8.

---

## 1. The timeline of mobile T2I architecture work

| Year | Work | Target | Headline | What they actually changed |
|---|---|---|---|---|
| 2023 | **SnapFusion** (Snap) | mobile GPU | 512², <2 s | UNet redundancy analysis, robust training, step distillation |
| 2023 | **MobileDiffusion** (Google) | mobile | 512², sub-second | UNet simplification; drop SA at high res; sep-conv; MQA |
| 2024 | **EdgeFusion** (Nota AI + Samsung) | **Exynos 2400 NPU** | 512², <1 s, 2 steps | compressed SD (BK-SDM lineage) + advanced distillation + **model-level tiling, mixed-precision PTQ, kernel fusion** |
| 2024 | **BitsFusion** (Snap) | — | UNet weights to **1.99 bits** | mixed-precision weight quant + distillation |
| 2024 | **Fixed-Size Reusable Structures** (Samsung + IITB) | on-device | FID 1.6 CelebA uncond | **one fixed-size reusable transformer block**, token-free, no positional emb. |
| 2024 (CVPR25) | **SnapGen** (Snap + HKUST) | iPhone 16 PM | **1024², ~1.4 s**, 379 M | systematic UNet redesign w/ on-device latency ablations + cross-arch distillation from DiT + adversarial step distillation |
| 2026-01 | **SnapGen++** (Snap) | iPhone 16 PM | **1024², ~1.8 s**, 0.4 B DiT | 3-stage DiT (down/mid/up, mid at 2× downsample), **Adaptive Sparse Self-Attention** (2×2-stride KV compression + blockwise neighbourhood attention, input-dependent blend), **elastic supernetwork** (width slicing), KD from Qwen-Image + **K-DMD** 4-step distillation |
| 2026-03 | **EdgeDiT** (Samsung RI Bangalore) | A18 Pro ANE + **8850 NPU** | 1.65× latency, −20–30% params | block-pair merging, MLP ratio 4→2, hidden dim 1152→512; feature-wise KD; multi-objective BO |
| 2026 (ICLR) | **Neodragon** (Qualcomm AI Research) | **Hexagon NPU** (Snapdragon **X Elite**, laptop-class) | T2V 49 frames, generated at **320×512**, 2× supersampled to 640×1024, in **6.7 s** (unoptimised pipeline: **~3 min**) | DistilT5 text encoder (4.76 B→0.2 B, **3 ms** on NPU), **Asymmetric Decoder Distillation**, MMDiT block pruning, step distillation, **AIMET W8A16 PTQ** |
| 2026 | **NanoSD** (CVPR 2026) | mobile NPU | **20–27 ms**, 130–315 M | edge foundation model for real-time restoration |
| 2026-11 | **dit.xpu** (PKU) | Snapdragon SoC | 1.56× e2e denoise, 11.5× attn kernel | *training-free runtime*: tile-aligned static sparse attention + anchor-based error compensation, CPU/GPU/NPU co-scheduling, VTCM-aware DMA planning |

Also in the neighbourhood: **MobileWan** / **S2DiT** (mobile video diffusion), **HeteroVDiff**
(pipelining video diffusion across mobile NPU+GPU with shared weights), **Turbo-VAED /
Flash-VAED** (mobile VAE decoders), **CODA** (algorithm–hardware co-design for edge video
diffusion via near-memory-processing operator disaggregation), **llada.cpp** (first NPU-aware
diffusion-**LLM** framework, 8.9–9.6× vs CPU).

---

## 2. Honest assessment of the two closest competitors

### 2.1 SnapGen++ (arXiv 2601.08303) — the strong one

**What's good.** This is a serious, well-executed systems+modelling paper. 0.4 B DiT beats
SD3.5-Large (8.1 B) and FLUX.1-dev (12 B) on DPG-Bench (85.2 vs 83.8) and GenEval (0.70 vs 0.66).
360 ms/step and 1.6–1.8 s end-to-end at 1024² on an iPhone 16 Pro Max. The elastic-supernetwork
idea (one 1.6 B supernet serving 0.3/0.4/1.6 B subnets by width slicing, 18.8 GB training
footprint vs 6.6 GB standalone) is genuinely useful. K-DMD (DMD + output/feature KD from a
few-step teacher activated via LoRA) is a clean 4-step recipe.

**Where it leaves room — and this is the important part:**

1. **It is an Apple Neural Engine / FP paper.** The deployment framework is never named; there are
   **no quantisation details at all** and latency is measured at full precision. For your targets
   (QNN/HTP, Exynos) the entire integer story is missing.
2. **4096 tokens.** 64² tokens at 1024² → ~24 MiB of K/V per layer → **3× over Hexagon's VTCM**
   (§3 of the cost model). Their ASSA sparse attention is a *mitigation*; latent compression is the
   *cure* and they didn't take it.
3. **ASSA has two NPU problems.** The global branch is a 2×2-stride conv on K and V — fine. But
   the local branch is blockwise neighbourhood attention with an **input-dependent linear blend**
   between global and local. Input-dependent mixing weights = data-dependent behaviour, and the
   two-branch structure doubles the softmax count. On Hexagon, softmax is the bottleneck (Fact #1)
   — ASSA reduces attention *FLOPs* while keeping (arguably increasing) *HVX op count*.
4. **No limitations section, no quantisation, no second hardware target.** Their own numbers show
   per-step DiT 360 ms + VAE decoder 120 ms — the decoder is already 25% of a 4-step budget and
   they needed a bespoke "tiny decoder" to get there, but don't analyse it.

### 2.2 EdgeDiT (arXiv 2603.28405, CVPRW 2026 MAI) — the weak one, and it's instructive

**Read this paper to know what *not* to write.** It is from Samsung RI Bangalore, it is a
workshop paper, and the "hardware-aware" claim does not survive inspection:

- The search space is **block-pair merging + MLP ratio {2,4} + hidden dim {512,1152}**. These are
  completely generic compression knobs. Nothing in the space is NPU-specific. No op-level insight,
  no quantisation, no memory-hierarchy awareness, no data-layout awareness.
- The paper states the right premise — *"theoretical FLOPs do not reliably predict latency on
  NPUs, which are optimized for particular operations such as GEMM"* — and then **never acts on
  it**. Latency enters only as a black-box objective `g(a)` in Bayesian optimisation. No design
  rules are derived.
- Task is **class-conditional ImageNet 256²**, not text-to-image.
- The baseline is a **400 K-iteration DiT-XL/2 checkpoint** (FID 16.23). Real DiT-XL/2 is
  FID 2.27. So "EdgeDiT FID 12.3 beats baseline 16.23" is a statement about an undertrained
  baseline. sFID, IS, precision and recall all *regress* (13.97 vs 11.06; 75.72 vs 80.91;
  0.92 vs 0.93; 0.24 vs 0.26).
- Latency is **model-inference only**, explicitly excluding sampling steps and end-to-end time.
  And DiT-L/2 beats EdgeDiT-1 on latency anyway (68.99 ms vs 70.86 ms) — i.e. plain scaling-down
  is competitive with their search.
- Trained on 4×A100, 100 K iterations.

**Why this is good news for you.** The flagship "hardware-aware DiT for Qualcomm NPU" paper is
shallow, and it's from the team you're effectively competing with. The bar is low *and* the
framing is already validated as publishable. Your version — with real HTP op-level profiling,
AIMET quantisation sensitivity, and T2I — is strictly stronger on every axis.

### 2.3 Neodragon (Qualcomm AI Research, ICLR 2026) — the one to study hardest

This is the only paper in the list that did the **full real deployment** on Hexagon with AIMET,
and so it's the only one whose failure modes are honest. Three things to take from it:

1. **They shipped W8A16, not W8A8**, for every quantised module, with CLIP-L/CLIP-G/DistilT5 left
   at **FP16**. Deploy SQNR for the three MMDiT stages: **29 / 22 / 24 dB**.
2. **They state the compounding problem**: "the quantization loss, despite minimal for each model,
   compounds quickly" across text-encoder → 3 DiT stages × timesteps → VAE decoder → SR. Their
   mitigation is *fewer steps* (1 per stage) — i.e. they fixed a numerics problem with a sampling
   change, because the architecture gave them nothing better.
3. **The decoder story is pure graph-shape, not FLOPs**: a 226 M decoder wouldn't fit because of
   4D feature-map buffers; when shrunk to fit it ran at **3500 ms**; root cause **conv3D**.
4. **Read the headline carefully.** The 6.7 s is on **Snapdragon X Elite** (a laptop part);
   generation is at **[49×320×512]** with 640×1024 reached by 2× QuickSRNet supersampling (+5 ms);
   the unoptimised pipeline took **~3 minutes**; and MMDiT alone was **118.4 s** at 480 NFEs before
   step distillation. Phone-class video generation is less solved than the abstract implies — which
   matters if you ever benchmark against that number.

Also note the research-strategy signal: Qualcomm AI Research is publishing openly in this exact
space and patenting around it. Plan your claims with that in mind (see `06_patent_angles.md`).

---

## 3. Adjacent literature you need, grouped by what it gives you

**NPU measurement / cost-model evidence** (your Fact base — all in `papers/`)
- `2610.40039` *How Far Are We From On-Device VLM Inference? A Measurement Study on Edge NPUs* —
  **the single most valuable paper for you.** Softmax = 68% of FA kernel on Hexagon v79; 33 ops/el;
  HMX↔HVX bubbles; double-activation GEMM → 3.8% HMX utilisation; 6 numbered findings.
- `2611.19261` *dit.xpu* — VTCM 8 MiB vs 24 MiB K/V; tile-first operand layout; DMA planning.
- `2609.16085` *Is INT8 Portable?* — cross-platform INT8 non-portability, incl. silent QDQ failure.
- `2605.20295` *Quant.npu* — the four hard NPU quantisation constraints, stated cleanly.
- `2604.23647` — silicon area for softmax/LayerNorm units; why vendors emulate on vector units.
- `2511.15300` *Quant-Trim* — cross-platform low-bit deployment on edge NPUs.
- `2601.20706` *NPU Design for Diffusion Language Model Inference* — if you ever want the
  "what should the NPU look like" framing.

**Diffusion quantisation (all GPU-shaped — read them to cite as *not deployable*)**
- `2406.02540` ViDiT-Q (dynamic, token-wise) · PTQ4DiT (fixed channel balancing) ·
  `2503.06930` Hierarchical Timestep Grouping · TaQ-DiT · TCAQ-DM · HQ-DM (online Hadamard) ·
  `2606.00957` W8A8 HiFloat8 on Ascend.
- Massive-activation analysis: `2607.02968`, `2505.18584` — the *mechanism* linking AdaLN to the
  outliers that block A8.

**Efficiency levers orthogonal to architecture** (you already own much of this from `lvm-optimizer`)
- Step distillation: DMD2 / K-DMD, LCM, Hyper-SD, SDXL-Lightning, FACM, MeanFlow, Duality Models.
- Caching / step skipping: FORA, ZEUS, step/CFG caches — *note: caching is a poor fit for a
  statically compiled NPU graph; interval-dependent control flow is the enemy. Worth saying so.*
- Token merging / sparsity: SDTM, dit.xpu static sparse attention.
- Pruning: OBS-Diff, PPCL, LoopPrune, structural DiT pruning.
- Latent compression: DC-AE (f32/f64), TC-AE, MacTok, 1D tokenizers (TiTok/SemTok/Instella-T2I,
  64–128 tokens per 1024² image).
- Decoders: Turbo-VAED, Flash-VAED, Asymmetric Decoder Distillation (Neodragon), TinyAEHV
  (143 ms on Hexagon).

---

## 4. The holes — ranked by (value × defensibility)

| # | Hole | Why it's open | Who could scoop you |
|---|---|---|---|
| **H1** | **No architecture has ever been designed so that fully-static, per-tensor **A8W4** PTQ (the hardware floor) is lossless by construction.** All diffusion PTQ fights timestep non-stationarity at calibration time; all mobile T2I architectures ignore quantisation entirely. Qualcomm's own flagship retreated to A16. | Requires simultaneously owning architecture design *and* an AIMET→QNN deployment loop. Almost nobody has both. | Qualcomm AI Research (has both). Move fast. |
| **H2** | **No one treats on-chip-memory residency as the primary architectural constraint.** dit.xpu schedules *around* VTCM at runtime; nobody has designed a model whose attention working set *fits*. | The 8 MiB number only matters if you've actually watched a model thrash. | PKU (dit.xpu team) is one step away. |
| **H3** | **No NPU-aware cost model for generative architecture search.** Both NAS papers (EdgeDiT, and CNN-era APQ/BatchQuant/JAQ) use latency as a black box; none uses `{vector-op count, activation bit-width, working-set bytes, peak feature-map footprint}`. | Needs per-op HTP profiling infrastructure. You have it. | Samsung RIB (EdgeDiT follow-up). |
| **H4** | **The decoder/tokenizer is never co-designed with the NPU**, despite being ~28% of a 4-step budget and the thing that most often won't compile. | Unglamorous. Everyone wants to work on the backbone. | Mobile-VAE papers are circling (Turbo-VAED, Flash-VAED) but on GPU-ish targets. |
| **H5** | **Cross-NPU portability of a generative model is unstudied.** Qualcomm vs Exynos vs ANE: nobody reports the same model's quality on two NPUs. INT8 is provably non-portable for discriminative models; for a 4-step generative model the error compounds. | Needs access to two vendor toolchains. **You have exactly this.** | Nobody. This is uniquely yours. |
| **H6** | **"Linear attention is efficient" is unverified on NPUs and the one measurement says it's false.** Everyone (SANA, Mamba-diffusion, LinFusion) assumes O(N) ⇒ faster. Hexagon measurement: GDN ran at 0.29–0.70× of GPU while full attention ran at 2.7–6.4×. | A negative result, so less glamorous — but extremely citable and saves the field real money. | Anyone with a profiler, but nobody has bothered. |

---

## 5. What is *not* a hole (don't propose these)

- "Redesign the UNet/DiT for mobile and measure latency not FLOPs" — **done**: SnapFusion,
  MobileDiffusion, SnapGen, SnapGen++, EdgeDiT.
- "Distil to 4 steps for on-device" — **done** many times (K-DMD, EdgeFusion, SnapGen).
- "Sparse attention for mobile DiT" — **done**: SnapGen++ (trained-in), dit.xpu (training-free).
- "Elastic supernet for heterogeneous devices" — **done**: SnapGen++.
- "Replace the big text encoder with a distilled one" — **done**: Neodragon (DistilT5), SANA
  (decoder-only small LLM), SnapGen++ (TinyCLIP+Gemma3).
- "Mobile-friendly VAE decoder by distillation" — **done**: Neodragon, Turbo-VAED, Flash-VAED.
  (H4 is the *NPU-native decoder architecture* question, which is different and still open.)
- "Runtime scheduling across CPU/GPU/NPU" — **done**: dit.xpu, HeteroVDiff, MixMoMo.

→ Proposals built on H1–H6 are in `04_research_proposals.md`.
