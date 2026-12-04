# Prior Art Map — Direction 2: New Paradigms for Image Generation
### The landscape is crowded. Here's what's actually unclaimed.

> ⚠️ **REVISED 2026-12-03 after adversarial debate — see [`09_debate_revision.md`](09_debate_revision.md).** "W4A8 catastrophic for continuous diffusion" is contradicted by FraQAT (QAT); **arXiv 2501.06218** already studies quantisation of discrete-token generators and must be cited; the NF problem is the sequential AR inverse, not invertibility per se. P5 folds into a narrowed P6 study.

---

## 1. Blunt assessment first

You asked for "a new paradigm, like GANs → diffusion". As of December 2026 there are **nine live
paradigms**, not two, and each has a well-funded lab pushing it. Inventing a tenth from first
principles is a 3–5 year bet that is currently being made by DeepMind, FAIR, Apple and NVIDIA
with hundreds of GPU-years each. As a solo/industrial researcher that is the lowest
expected-value play available to you.

**The high expected-value version of Direction 2 is a question nobody has asked:
*which paradigm wins when the deployment target is an NPU?*** Every paradigm comparison in the
literature is implicitly benchmarked on A100/H100. The ranking is hardware-dependent and the
mobile-NPU ranking has never been computed. That question is novel, cheap to answer, publishable,
and it is *directly downstream of your day job*. It also merges Directions 1 and 2 into one
coherent research programme instead of two unrelated bets.

---

## 2. The nine paradigms, honestly scored

| Paradigm | Representative 2026 SOTA | Status |
|---|---|---|
| **1. Continuous diffusion / flow matching** | FLUX.2, SD3.5, Qwen-Image, SANA | Dominant. Mature. |
| **2. Flow maps / few-step & one-step** | **FACM** (ICLR 2026, consistency distillation scaled to **14 B**), MeanFlow, Shortcut Models, IMM, Duality Models (DuMo), Long-Short Flow-Map, Flow-Map GRPO | **Hottest area in the field.** Very crowded. |
| **3. Transition Matching** | TM / DTM / ARTM / FHTM (Meta FAIR, NeurIPS 2025) | Genuinely new *framework*: discrete-time Markov transitions unifying diffusion, flow, and continuous AR. Underexplored → see §4. |
| **4. Visual autoregressive** | VAR (next-scale), **Infinity** (bitwise, 1024² in **0.8 s**, 2.6× faster than diffusion, ~5× lower latency than SD3), InfinityStar, NSARM | Mature, fast, strong. |
| **5. Masked discrete diffusion** | **Nemotron-Labs-Diffusion-Image** (NVIDIA, 8 B, **GenEval 0.90, DPG 86.9, HPSv3 10.76 at 1024 px**), Lumina-DiMOO, ReMDM, CubiD | **Just became SOTA-competitive.** Under-engineered relative to its promise → see §4. |
| **6. Normalizing flows** | STARFlow / STARFlow2 (Apple), TarFlow, FARMER, SRC-Flow, MIMFlow, SimFlow, NF-with-iterative-denoising | Revived and respectable, not yet beating diffusion. |
| **7. GANs (revived)** | R3GAN → **NextGAN** (one-step FID **2.87** pixel JiT-B, **1.54** latent DiT-XL/1, **1.36** adversarial, ImageNet 256²), ROAD (one-step adversarial distillation at scale) | Real comeback for *one-step*. |
| **8. Energy-based** | Energy Matching (NeurIPS 25), Scaling Transformer EBMs, Energy-Guided Flow Matching (**FID 1.45 @256²**) | Compositionality + zero-shot inpainting are genuine EBM-only wins. Niche. |
| **9. Paradigm-splitting hybrids** | **"Know, then Draw"** (AR pretraining for knowledge + diffusion post-training for rendering; 3 B, **6 600 H100-hrs**, GenEval 86, DPG 87) | New and interesting: treats AR and diffusion as *stages*, not rivals. |

---

## 3. The structural property each paradigm has, written as a compute shape

This table is the actual contribution. It does not exist anywhere in the literature.
`[DERIVED]` throughout — the columns are what an NPU compiler cares about.

| Paradigm | Graph launches | Static shapes? | KV cache? | Output space | Error compounds? | Numeric tolerance |
|---|---|---|---|---|---|---|
| Diffusion, N steps | N (20–50) | ✅ | ❌ | continuous | **yes, strongly** | **low** |
| Few-step flow map (4) | 4 | ✅ | ❌ | continuous | yes, mildly | medium |
| One-step (MeanFlow / NextGAN / ROAD) | **1** | ✅ | ❌ | continuous | **no** | **high** |
| AR next-token | ~10³ | ❌ (KV grows) | ✅ | discrete | yes | medium |
| VAR / Infinity next-scale | ~10 | ❌ (10 shapes) | ✅ | discrete (bitwise) | yes | medium |
| **Masked discrete diffusion** | K (8–32) | **✅ fixed length** | **❌** | **discrete** | **weakly (argmax commits)** | **high** |
| NF (TarFlow / STARFlow) | ~#AR blocks | ❌ | ✅ | continuous (invertible) | yes | **very low** (invertibility is numerically fragile) |
| EBM + Langevin | many | ✅ | ❌ | continuous | yes | low |

**Three things fall out of this table that nobody has said in print:**

**(a) `[DERIVED]` Normalizing flows are the *worst* paradigm for an integer NPU**, despite looking
attractive ("single pass, exact likelihood"). Invertibility requires that the forward and inverse
maps agree numerically; INT8 activations destroy that. Don't go here.

**(b) `[DERIVED]` Masked discrete diffusion is the best multi-step paradigm for an NPU**, and it
is the *only* paradigm that is simultaneously (i) fixed-length → one static graph, (ii) KV-cache
free → no dynamic memory, (iii) discrete-output → argmax-only tolerance, and (iv) now
SOTA-competitive at 1024 px. Its quantisation behaviour has **never been studied**.

**(c) `[DERIVED]` Quantisation tolerance and error compounding are the same axis, and it is the
axis the field never measures.** In continuous diffusion, step *k*'s quantisation error enters the
latent state and is carried into step *k+1* — this is exactly what Neodragon reported as
"compounds quickly". In masked discrete generation, step *k* emits **token IDs via argmax**; a
quantisation perturbation is harmless unless it flips the argmax, and logit margins are typically
wide. **Hypothesis: W4A8 is near-lossless for masked discrete generation and catastrophic for
continuous diffusion at the same bit-width.** That is a crisp, cheap, high-impact experiment, and
it is the sort of question only someone who quantises models for a living would think to ask.

---

## 4. The two genuinely under-exploited paradigms

### 4.1 Masked discrete diffusion (paradigm 5)
Why it's under-exploited: it spent 2022–2025 being *worse* than continuous diffusion, so the
efficiency community never optimised it. Then NVIDIA's Nemotron-Labs model (8 B, GenEval 0.90)
closed the quality gap in mid-2026. There is now a SOTA paradigm with **zero** efficiency
literature: no quantisation study, no NPU deployment, no step distillation to speak of, no mobile
model. Compare the hundreds of papers on accelerating continuous diffusion.

Key enablers that already exist: token editing / self-correction (sampling with **32 NFEs matches
64 without editing**), ReMDM remasking with inference-time scaling, bitwise/binary latents
(Infinity's infinite-vocabulary tokenizer), 1D tokenizers at **64–128 tokens per 1024² image**
(MacTok, SemTok, Instella-T2I).

`[DERIVED]` Stack those: **128 binary tokens × 8 refinement steps × static graph × INT4 weights**
is a radically different compute profile from a 4096-token continuous DiT, and it is *entirely*
unexplored. That is the single most interesting unclaimed combination I found.

### 4.2 Transition Matching (paradigm 3)
Meta's TM framework (NeurIPS 2025) replaces "learn a continuous velocity field" with "learn a
**discrete-time Markov transition kernel**". Because the time grid is *discrete and chosen by
you*, the number of steps is a design variable in the objective rather than a sampling
afterthought. `[DERIVED]` That is a much better fit for a device with a fixed step budget than
post-hoc distillation of a continuous model: you can train directly *for* the 4-step graph you
will compile. DTM (Difference TM) is reported as the high-efficiency-sampling variant. Very few
follow-ups so far — Discrete MeanFlow (2605.12805) is in the neighbourhood.

---

## 5. What is *not* unclaimed (don't propose these)

- "One-step generation via flow maps / consistency / MeanFlow." Extremely crowded: FACM scaled it
  to 14 B, DuMo, Long-Short Flow-Map, Flow-Map GRPO, Riemannian/Stochastic/Discrete MeanFlow all
  landed in 2026.
- "Bring back GANs for one-step." NextGAN and ROAD did it in 2026, well.
- "Normalizing flows can scale." Apple did it (STARFlow/STARFlow2), twice.
- "Linear attention / Mamba makes generation efficient." Done (SANA, DiM, LaMamba-Diff) — **and
  the NPU measurement says it backfires** (cost model Fact #2). Negative result, not a new paradigm.
- "AR + diffusion hybrid." "Know, then Draw" (2610.37626) just did the clean version.
- "Masked discrete diffusion works at high resolution." NVIDIA just did it at 8 B.

---

## 6. Recommendation for Direction 2

Do **not** try to invent paradigm #10. Instead:

1. **Primary (high confidence, cheap, novel):** answer *"which paradigm is NPU-optimal, and why"*
   with real measurements — the compute-shape table above, turned into an empirical paper. This is
   Proposal **P5**.
2. **Secondary (higher risk, higher ceiling):** build the unclaimed combination —
   **few-token binary-latent masked discrete generation with a static, integer-only graph**. This
   is Proposal **P6**, and it is the closest thing to a "new paradigm" that you can actually win,
   because its advantage is *defined by* the hardware constraint you uniquely understand.
3. Treat flow-maps/one-step, NFs and GANs as **tools to borrow**, not territory to claim.

→ `04_research_proposals.md`
