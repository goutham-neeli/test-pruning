# Bibliography
All PDFs + `pdftotext` extractions are in this directory, named `<arxiv-id>.pdf` / `.txt`.
⭐ = read first. 🔑 = supplies a load-bearing fact in `01_npu_cost_model.md`.

---

## A. NPU / hardware measurement — the evidence base

| ID | Title | Why |
|---|---|---|
| ⭐🔑 `2610.40039` | How Far Are We From On-Device VLM Inference? A Measurement Study on Edge NPUs | **Most valuable paper in the set.** Hexagon v79: softmax = 1.87/2.76 ms of FA kernel; 33 ops/element (20 for `exp`); softmax at 85% of HVX roof; HMX↔HVX pipeline bubbles; double-activation GEMM → HMX utilisation 3.8–3.9%; 6 numbered findings incl. the linear-attention negative result. |
| ⭐🔑 `2611.19261` | dit.xpu: Taming DiT Sparse Inference on Mobile SoCs | Hexagon: 1 MiB L2 + **8 MiB TCM**; one layer's image K/V in SD3.5-M = **24.0 MiB**; tile-first HMX operand layout; VTCM-aware UserDMA planning. 1.56× e2e, 11.5× attention kernel. Code: github.com/IF-LAB-PKU/dit.xpu |
| 🔑 `2605.20295` | Quant.npu: Fully Static Quantization for on-device LLMs | The four NPU quantisation constraints stated cleanly: integer-preferred, **static required** (tree reduction ≥7 cycles), coarse-grained only, R3/R4 rotations need online FP. |
| 🔑 `2609.16085` | Is INT8 Portable? Cross-Platform Measurement Study | INT8 speedup sign flips with dot-product ISA (2.1× ↔ 0.59×); outputs agree 958–965/1000 across differing integer kernels; **silent QDQ failure** (0.75 → 0.005 accuracy). |
| 🔑 `2604.23647` | Hardware-Efficient Softmax and LayerNorm with Guaranteed Normalization | Non-GEMM ops dominate HW cost; softmax unit 942 µm², LayerNorm 1199 µm² in Samsung 28 nm; score-oriented tasks need guaranteed normalisation. |
| `2511.15300` | Quant-Trim in Practice: Cross-Platform Low-Bit Deployment on Edge NPUs | Cross-vendor low-bit deployment pathologies. |
| `2601.20706` | NPU Design for Diffusion Language Model Inference | "What should the NPU look like" framing. |
| `2606.13740` | Efficient On-Device Diffusion LLM Inference with Mobile NPU (llada.cpp) | First NPU-aware dLLM framework; GSM8K 2996 → 71.6 ms; 8.9–9.6× vs CPU. Good template for an NPU-systems paper. |
| `2606.27906` | Phase Matters: Heterogeneous VLM Inference on a Mobile SoC | Phase-dependent backend choice. |
| `2609.30846` | I-Parakeet: Integer-Only Conformer ASR on Mobile NPU | **Template**: what an "integer-only architecture" paper looks like in another modality. |
| `2610.16244` | HeteroVDiff: Pipelining Video Diffusion across Mobile NPU and GPU | Shared-weight NPU/GPU pipelining. |
| ⭐🔑 `hotchips2023_hexagon_npu.pdf` | **Qualcomm, Hot Chips 2023 — Hexagon NPU** (primary source, not arXiv) | The authoritative spec facts: HMX fixed-point modes are **exactly A16W16, A16W8, A8W8, A8W4** (integer `(8/16)*(4/8/16)`) — **no INT4 activations**; HMX ISA accelerates matmul, conv, **depthwise/small-group conv**, **fused activations**, **per-output-channel scaling**; TCM is a software-managed scratchpad with DMA, "predictable performance — no misses"; and Qualcomm's own line: *"Transformers have outliers due to softmax … but QAT naturally pulls in the outliers."* |

## B. On-device / mobile generative models — the competition

| ID | Title | Why |
|---|---|---|
| ⭐ `2601.08303` | **SnapGen++** (Snap) | Strongest competitor. 0.4 B DiT, 1024² in ~1.8 s on iPhone 16 PM, 360 ms/step + 120 ms decoder. 3-stage DiT, Adaptive Sparse Self-Attention (2×2-stride KV compression + blockwise neighbourhood attention + input-dependent blend), elastic width-sliced supernet, K-DMD 4-step. **No quantisation at all.** |
| ⭐ `2511.06055` | **Neodragon** (Qualcomm AI Research, ICLR 2026) | The only true Hexagon deployment at scale. T2V 49 frames @640×1024 in **6.7 s**. DistilT5 (4.76 B→0.2 B, **3 ms** on NPU), Asymmetric Decoder Distillation, MMDiT block pruning. **AIMET PTQ, W8A16 everywhere, deploy SQNR 29/22/24 dB**, CLIP/T5 left FP16, explicit "quantization loss compounds quickly". Table 9 is the key artefact. |
| ⭐ `2510.14823` | **FraQAT** (Samsung AI Center Cambridge) | **The number to beat.** SANA-600M static W4A8 on S25U / Snapdragon 8 Elite HTP: **66 ms/step vs 95 ms at W4A16 (30.5%)**. States the static-quantisation constraint explicitly. Attacks it via QAT, **not architecture** — that's your opening. |
| ⭐ `2603.28405` | **EdgeDiT** (Samsung RI Bangalore, CVPRW 2026 MAI) | The paper to beat and it is beatable. Search space = block-pair merge + MLP ratio + hidden dim; no NPU specificity; no quantisation; ImageNet-256 only; undertrained DiT-XL/2 baseline; latency is model-forward only. |
| `2412.09619` | SnapGen (Snap, CVPR 2025) | 379 M UNet, 1024² in ~1.4 s on iPhone 16 PM. **Best on-device architecture ablations in the literature**: drop SA at high res = −17% FLOPs but −24% latency; SepConv = −24% params, −62% latency; MQA = −16% params, −9% latency; decoder "cannot run on the neural engine". |
| `2404.11925` | EdgeFusion (Nota AI + Samsung) | **Exynos 2400 NPU** (17K MAC, 2-GNPU + 2-SNPU + DSP), 512² under 1 s, 2 steps. Model-level tiling, mixed-precision PTQ, kernel fusion. Shipping lineage → Exynos 2600 / Galaxy S26. |
| `2311.16567` | MobileDiffusion (Google) | Sub-second 512²; UNet simplification lineage. |
| `2306.00980` | SnapFusion (Snap) | The original <2 s mobile T2I. |
| `2601.09823` | NanoSD (CVPR 2026) | 130–315 M, **20–27 ms** on mobile NPU (restoration, not T2I) — useful latency calibration point. |
| `2605.28067` | BlazeEdit | Generalist image editing on mobile. |
| `2607.06173` / `2601.12719` | MobileWan / S2DiT | Mobile video diffusion. |
| `2602.19161` | Flash-VAED | "As DiT efficiency improves the bottleneck shifts to the VAE decoder"; 27% e2e speedup. |
| `2504.15298` | Diffusion Models on the Edge (survey) | Positioning / related-work scaffolding. |
| `2608.22110` | How Weight Encoding Affects LM Placement on the Apple Neural Engine | ANE-specific deployment constraints. |

## C. Efficient architectures worth building on

| ID | Title | Why |
|---|---|---|
| ⭐ `2410.10629` | **SANA** (NVIDIA/MIT/Tsinghua) | **Your best starting point.** AE-F32C32P1 → **1024 tokens at 1024²** (= the VTCM budget); **no softmax** (ReLU linear attention, inner `ReLU(K)ᵀV` is only `d×d`); **NoPE**; Mix-FFN with 3×3 depthwise conv. Accidentally NPU-native. |
| `2411.06119` | Hardware-Friendly Diffusion Models with Fixed-Size Reusable Structures (Samsung + IITB) | One fixed-size reusable transformer block, token-free, no PE, explicitly for on-device. Closest prior art to P8. FID 1.6 uncond CelebA. |
| `2609.40305` / `2611.22757` | Looped Diffusion Transformer / LoopPrune | Weight-shared loops — GPU-motivated (param count), not memory-hierarchy motivated. The gap P8 targets. |
| `2607.14908` | CODA: Algorithm–Hardware Co-design for Edge Video Diffusion (NMP) | Real co-design, near-memory processing. |

## D. Diffusion quantisation — read these to cite as *not NPU-deployable*

| ID | Title | Deployable on static QNN graph? |
|---|---|---|
| `2406.02540` | ViDiT-Q | ❌ token-wise **dynamic** activation quant |
| — | PTQ4DiT (NeurIPS 2024) | ⚠️ fixed channel balancing; its own ablation says insufficient across timesteps |
| `2503.06930` | PTQ for DiT via Hierarchical Timestep Grouping | ⚠️ one scale per timestep cluster → needs one graph per cluster |
| `2411.05007` | SVDQuant | ⚠️ outliers absorbed into a **16-bit low-rank branch** → W4A16-shaped (95 ms vs 66 ms) |
| `2606.00957` | Boundary-Protection W8A8 HiFloat8 (Ascend) | vendor-specific FP8 format; useful for the "static protection set is timestep-invariant" finding |
| — | TaQ-DiT, TCAQ-DM, HQ-DM | ❌ per-timestep scales / **online** Hadamard |
| `2604.20291` | INT8 SISR via Deployment-Aware Quantization | Good "deployment-aware" framing to borrow. |
| `2607.02968`, `2505.18584` | Massive Activation Modulation in DiTs | **The mechanism**: outlier channels are "AdaLN-related and primarily timestep-modulated". Cite as the motivation for P1. |

## E. Generative paradigms — Direction 2

| ID | Title | Paradigm |
|---|---|---|
| `2606.29814` | **Nemotron-Labs-Diffusion-Image** (NVIDIA, 8 B) | Masked discrete diffusion, **GenEval 0.90 / DPG 86.9 @1024px**; token editing (32 NFE ≈ 64). The quality gap is closed. |
| `2506.23589` | **Transition Matching** (Meta FAIR, NeurIPS 2025) | Discrete-time Markov transitions unifying diffusion/flow/continuous-AR. DTM / ARTM / FHTM. Underexplored. |
| `2412.04431` | Infinity | Bitwise VAR, 1024² in **0.8 s**, ~5× lower latency than SD3. Binary latents. |
| `2505.13447` | MeanFlow | One-step via average velocity. |
| `2506.06276` | STARFlow (Apple) | Latent normalizing flows at high res. |
| `2605.08029` | STARFlow2 | Bridging LMs and NFs. |
| `2611.06270` | NextGAN | One-step FID 2.87 / 1.54 / **1.36** on ImageNet 256². GAN revival. |
| `2607.02375` / `2610.39539` | Representation Distribution Matching / ROAD | One-step adversarial distillation at scale. |
| `2602.17682` | Duality Models (DuMo) | Velocity + flow-map jointly. |
| `2610.37626` | Know, then Draw | AR pretraining + diffusion post-training; 3 B, **6 600 H100-hrs**, GenEval 86 / DPG 87. |
| `2605.18267` / `2606.26016` | SRC-Flow / MIMFlow | NF variants. |
| `2603.07455` | Image Generation Models: A Technical History | Paradigm landscape survey. |

---

## F. Wider LVM space — for `07_lvm_directions.md`

### Energy / thermal — *direction parked 2026-12-02; context only*
Kept because these remain the best source on sustained-load behaviour if a reviewer challenges a
single-shot latency number. Not a live research axis.
| ID | Title | Why |
|---|---|---|
| ⭐🔑 `2603.23640` | LLM Inference at the Edge: Mobile, NPU, GPU Trade-offs **Under Sustained Load** | *"Thermal management supersedes peak compute."* Thermal thresholds 80–95 °C; **S24 Ultra degrades ~15% over 20 iterations**; two flagships show qualitatively different failure modes; NPU **2.52× lower energy/request**; Hailo-10H thermally stable. About **LLMs** — the LVM version doesn't exist. |
| ⭐ `2609.27926` | **The Joule Point**: an Energy-Optimal Operating Point for AI Inference | Energy/inference is **U-shaped** in the operating point; minimum at a cap of **43–46% of rated power**; **25–33%** energy cut at **1.2×** latency; **18–45%** less energy per served job in fleet simulation. Datacenter GPUs — nobody has located the mobile-NPU equivalent. |
| `2601.22076` | Where Do the Joules Go? Diagnosing Inference Energy Consumption | The only energy-per-image figure for diffusion I could find — and it's **kJ on a B200**. text+image = **1.1–5.2×** energy/token vs text; text+video **1.3–15.0×**. |
| `2603.26603` | Sustainability Is Not Linear (on-device intelligence trade-offs) | **Methodology source**: stock-Android energy via user-space BatteryManager APIs, lower precision than external instrumentation; rooting rejected (alters governors/thermal thresholds); **200 s cool-downs** + temperature monitoring. Qwen2.5-7B >300 J vs Qwen2-0.5B ~50 J per task. |

### Mobile video / streaming
| ID | Title | Why |
|---|---|---|
| ⭐ `2607.06173` | **MobileWan**: Closing the Quality Gap for Mobile Video Diffusion | Wan2.2 **5B** on **Snapdragon 8 Gen 5 NPU**. Learned self-attention **head pruning** + **fully recurrent linear/softmax hybrid** attention → DiT becomes a chunk-wise AR **RNN**: local softmax for the current chunk, causal linear attention for long context. Most architecturally ambitious mobile video work. **Open question: does this hit the double-activation-GEMM wall on HMX?** |
| `2606.25473` | Causal-rCM: teacher-forcing + self-forcing recipe for AR diffusion distillation | Streaming video + interactive world models; the TF/DF/SF taxonomy. |
| `2603.09488` | Streaming Autoregressive Video Generation via Diagonal Distillation | Streaming AR video. |
| `2601.21896`, `2609.32540`, `2611.11452` | KV-cache policies for AR video diffusion | Salience-based eviction, in-flight cache with clean anchors, semantically-aligned compression. The **N+1 NFEs per chunk** clean-context cost is documented here. |
| `2601.12719` | S2DiT: Sandwich DiT for Mobile Streaming Video | Mobile streaming video. |
| `2610.14726` | **LightVAE**: Compact and Efficient Video Autoencoders | Reparameterises causal **Conv3D** into aggregate spatial response + difference-driven temporal correction — the operator-substitution trick, already done for video VAEs. Read before proposing P4-for-video. |
| `2607.06216` | MoWorld: A Flash World Model | "First real-time NPU world model", **50 FPS** — but on a **Huawei Ascend 910C CloudMatrix384** *datacenter* NPU, 14B MoE. **Mobile world models remain open.** |

### Editing, unified models, multi-task serving
| ID | Title | Why |
|---|---|---|
| ⭐ `2603.29535` | **QUAD** (Samsung RI Bangalore — *same authors as EdgeDiT*) | *"multi-LoRA based one-for-all **Large Vision Models** on edge"*. LoRA weights as **runtime inputs** (no recompile per task) + QAT aligning adapters under a **shared quantisation profile**. **6× memory, 4× latency**, deployed on **Galaxy S25** NPU. The obvious multi-task paper is taken — by your direct competitor. Good work; read it. |
| ⭐ `2610.37599` | **MoI-Bench**: Image Generation and Editing **on Mobile Devices** | 64 subtasks / 1150 samples; 16 operations × 8 visual targets; MoI-Eval criteria; and uniquely a **baseline on-device deployment protocol** scoring *deployability*. **Adopt as your evaluation standard.** |
| `2602.20161` | **Mobile-O**: Unified Multimodal Understanding and Generation on Mobile | ~**3 s per 512×512** on iPhone. Unified-on-device has started. |
| `2602.01609` | Token Pruning for In-Context Generation in Diffusion Transformers | In-context editing inflates token count; pruning exists but is not on-chip-budget driven. |
| `2610.29733` | SAKURA: Serving Attention KV State Under Rate Adaptation for **Private Image Editing on Phones** | Closest systems work to on-device editing. |
| `2605.02152` | SpecEdit: Training-Free Acceleration for Diffusion Image Editing | Semantic locking; **10× / 7×** on Qwen-Image-Edit / FLUX-Kontext. |

### Test-time compute (the L5 axis) — *all GPU-framed, none energy-budgeted*
`2603.22492` Tiny Inference-Time Scaling with **Latent Verifiers** (the on-device-feasible kind) ·
`2607.04461` Flash-BoN · Verifier-Threshold (ICLR 2026, **2–4×** compute reduction at equal GenEval) ·
`2611.04948` PATTS · `2510.17786` Inference-Time Compute Scaling for Flow Matching.

---

## Not downloaded but referenced (fetch if needed)

- Qualcomm AI Hub, Stable-Diffusion-v1.5 model page — the S23 Ultra breakdown
  (**text encoder 11.4 ms / UNet 255.4 ms / VAE decoder 392.1 ms**).
- FACM: Flow-Anchored Consistency Models (ICLR 2026) — consistency distillation scaled to 14 B.
- DC-AE / TC-AE / MacTok / SemTok / Instella-T2I — deep-compression + 1D tokenizers
  (64–128 tokens per 1024² image).
- Turbo-VAED (AAAI) — mobile video VAE decoder; TinyAEHV = **143 ms** on Hexagon.
- APQ / BatchQuant / JAQ / SimQ-NAS — CNN-era joint NAS + quantisation prior art (for P2
  positioning and for the patent prior-art search).
- BitsFusion (Snap) — UNet weights to 1.99 bits.
