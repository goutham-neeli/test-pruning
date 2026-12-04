# Experiment Plan
### What to run first, in order, and what each result decides

> ⚠️ **REVISED 2026-12-03 after adversarial debate — see [`09_debate_revision.md`](09_debate_revision.md).** add **N3** (weight-shared graphs × activation encodings) before everything; E0 becomes **E0′** = S-sweep + head-dim sweep + A8/A16 per-op profile at batch 1/2/4; E2 (M1 fold) becomes an ablation.

Principle: **every early experiment must be cheap, must be publishable on its own, and must
decide something.** No experiment here needs a from-scratch T2I training run.

---

## E0 — Baseline reproduction (2–3 days)

Establish the number everything is measured against.

| Model | Precision | Target | Expected |
|---|---|---|---|
| SANA-600M | FP16 | HTP | — |
| SANA-600M | static W4A16 | HTP (8 Elite class) | ~95 ms/step `[FraQAT]` |
| SANA-600M | static W4A8 | HTP | ~66 ms/step `[FraQAT]` |
| SANA-600M | static W8A8 | HTP | measure |
| FLUX.2-Klein-4B (or a pruned variant) | static W8A8 / W8A16 | HTP | measure — expect much worse A8 behaviour (softmax + MMDiT modulation) |

**Also record, for each:** per-op latency breakdown from the QNN profiler, split into
**HMX vs HVX vs DMA**, and the **non-GEMM fraction**. This table is the backbone of two papers.

**Decides:** whether the derived **56% non-GEMM fraction at A8W4** is right. If it's much lower, P3's
headroom shrinks and P1 becomes the whole story. If higher, even better.

---

## E1 — The activation non-stationarity atlas (1 week, GPU only) ⭐ START HERE

The single highest-value early experiment. No NPU needed, no training.

**Procedure.** For each of SANA-600M, FLUX.2-Klein-4B, SDXL (and optionally Nemotron masked
discrete, for the P5 contrast), hook every quantisation-relevant tensor and record over a
calibration set and over all timesteps:

- `max|a|`, `p99.9|a|`, `std(a)` **per tensor, per timestep**
- **per-channel** max over tokens, to separate channel outliers from global range
- the AdaLN `γ(t)`, `β(t)` vectors themselves, per block, per t
- the **static-scale penalty**: for each tensor, `R_static / R_t` where `R_static` is the range a
  single scale must cover and `R_t` the range needed at timestep t. This ratio *is* the number of
  wasted quantisation levels.

**Plots to produce** (these are your paper figures):
1. `max|a|` vs t, one line per block → shows the non-stationarity directly.
2. Heatmap: block × timestep of the static-scale penalty → shows *which* blocks to fix.
3. `‖γ(t) − mean_t γ(t)‖ / ‖mean_t γ(t)‖` per block → **the top-K selection criterion for P1-M1.**
4. Decomposition of static-A8 SQNR loss into {timestep non-stationarity, channel outliers,
   depth-wise range growth}. Nobody has published this decomposition.

**Decides:**
- Is the problem dominated by timestep non-stationarity (→ P1-M1/M2 is the right fix) or by
  channel outliers (→ rotations/SmoothQuant territory, more crowded)?
- How many layers need per-step folding (K) → whether P1-M1 is memory-feasible.
- Whether SANA (ReLU-linear attention, no softmax) is *already* more stationary than MMDiT — a
  nice secondary result either way.

---

## E2 — P1-M1: training-free modulation folding (2–3 weeks)

**Prereq:** a model with a *fixed, small* timestep set. Options, easiest first:
SANA-Sprint (1–4 steps) · SDXL-Lightning / DMD2 4-step · your own step-distilled Klein.

**Steps.**
1. Verify the algebra holds in your target implementation: confirm the modulated path really is
   `GEMM(γ⊙LN(x) + β)` with no intervening nonlinearity. **In FLUX.2-Klein the modulation is
   shared per pass (`double_stream_modulation_img/_txt`, `single_stream_modulation`) and computed
   once in `forward`** — which makes folding *easier* than in a per-block-modulation model, since
   there is one γ/β set per stream per step. Check whether the single-stream fused
   `attn.to_qkv_mlp_proj` admits the same fold (it should — it's still a linear layer).
2. For each step `t_k`, fold `W_k = W·diag(γ(t_k))`, bias `+= W·β(t_k)`. Keep only the top-K
   layers from E1 plot 3 folded; leave the rest with modulation intact.
3. Re-run AIMET static PTQ with per-tensor activations + per-channel weights (match the real QNN
   config — no dynamic, no online rotation).
4. Measure: per-block SQNR, FID / CLIP / GenEval, and HTP ms/step.

**Success criteria.**
- **Primary:** reach static **W4A8 or W8A8** on a model that previously needed A16, at equal or
  better quality.
- **Secondary:** per-block SQNR improves by >6 dB on the folded blocks.
- **Tertiary:** measurable ms/step win from deleting the timestep MLP + modulation ops.

**Failure mode to watch:** K is large and weight memory explodes. If so, pivot to the shared-base
+ rank-r-delta variant, or go straight to E3.

---

## E3 — P1-M2: range-constrained modulation (3–5 weeks, needs fine-tuning)

Reparameterise `γ(t) = 1 + α·tanh(g(t))`. Sweep `α ∈ {0.1, 0.25, 0.5, 1.0}`.

Run at **ImageNet-256 with a DiT-B/SiT-B budget** first — this is cheap enough to do a real sweep
on 4×H100 and is the standard setting reviewers accept for architecture claims. Report
`FID(α)` vs `static-A8 SQNR(α)` — the Pareto curve *is* the result. Then fine-tune the best α into
a real T2I model for a short schedule and confirm the trend survives.

**Decides:** whether a free, inference-cost-zero architectural change buys A8. If yes, this is the
cleanest paper of the whole programme and the strongest patent.

---

## E4 — Op-level microbenchmark suite for the NPU cost model (start early, runs in background)

Build once, reuse forever. On HTP **and** Exynos, sweep:

- GEMM: `M × K × N` over the ranges a DiT actually uses, at FP16 / INT16 / INT8 / INT4; include
  **tile-misaligned** shapes (channel dims not multiples of 32) to quantify the alignment penalty.
- Attention: softmax attention vs ReLU-linear attention vs static block-local, at
  `S ∈ {256, 512, 1024, 2048, 4096}`. **Report the HMX/HVX split** — this is where Fact #1 and the
  VTCM cliff (Fact #3) should both show up as visible knees.
- Norms: LayerNorm vs RMSNorm vs DyT(tanh) vs no-norm.
- Activations: GELU vs SiLU vs ReLU vs ReLU².
- Plumbing: transpose, reshape, concat, requant, broadcast-multiply (AdaLN), residual add.
- Conv: depthwise 3×3, pointwise, and the Mix-FFN block as a unit.

**Deliverables:** (a) the cost table, (b) the fitted model
`T ≈ T_HMX(precision, tiles) + T_HVX(op counts) + T_DMA(working set)`, (c) **the measured location
of the VTCM cliff** — the sequence length at which latency jumps superlinearly. That cliff is the
best single figure in the eventual paper.

**Decides:** P2 and P3 entirely. Also tells you whether ReLU-linear attention actually beats
softmax attention on HMX (Fact #2's open question), which is a publishable negative result if not.

---

## E5 — Decoder footprint audit (1 week, high practical payoff)

For SANA's DC-AE decoder, SDXL's VAE, and Klein's `AutoencoderKLFlux2`:
instrument **peak live feature-map bytes** per stage, not params or FLOPs; record which ops fail
to map or force CPU fallback; measure ms on HTP.

Then test tiled decode with halo handling: does bounded-footprint decoding remove the cliff
without seams? Measure PSNR vs untiled, and check colour fidelity under W8A8 specifically — this
is where banding and colour shift appear.

**Decides:** P4's scope, and gives you something immediately useful at work.

---

## E6 — Paradigm quantisation-robustness shootout (3–4 weeks, no training)

The experiment that decides whether P6 is worth a year.

| Paradigm | Checkpoint | What to measure |
|---|---|---|
| Continuous diffusion | SANA-600M / SDXL | quality vs {A16W16, A16W8, A8W8, A8W4} |
| Few-step flow map | SANA-Sprint / SDXL-Lightning | same |
| One-step | NextGAN / ROAD-style | same |
| AR next-scale | Infinity | same + *does it even export?* |
| **Masked discrete** | **Nemotron-Labs-Diffusion-Image** (or Lumina-DiMOO if 8 B is too big) | same |
| Normalizing flow | STARFlow | same + invertibility error under INT8 |

**Hold constant:** the quantisation recipe (static per-tensor activations, per-channel weights, no
online rotation), the calibration set size, and the prompt set.

**Primary hypothesis under test:** masked discrete generation degrades far more slowly with
decreasing activation bit-width than continuous diffusion, because its per-step commitment is an
argmax rather than a continuous residual accumulation.

**Also record, and treat as a result:** which models **fail to export to QNN at all**, and the
exact op or shape that breaks them. Half the contribution of this paper is that table.

**Decides:** P6 (go / no-go), and supplies the core of P5.

---

## Resource notes

- **E1, E3, E6** need GPU only — your 4×H100 is sufficient. E3 is the only one needing real
  training, and only at ImageNet-256 scale.
- **E0, E2, E4, E5** need the phone + AIMET/QNN + Exynos toolchain, i.e. your day-job setup.
- **Nothing here requires pretraining a T2I model from scratch.** That is deliberate. P6 is the
  only proposal that would, and E6 is the gate that decides whether to pay for it.
- Budget the microbenchmark suite (E4) generously — vendor compilers will surprise you, and
  debugging "why did this op fall off the NPU" is where the time actually goes.

---

## Reporting discipline

For every result, record the trio **{quality, ms/step on named SoC, SQNR}** plus the **HMX/HVX/DMA
split**. The split is what makes your claims mechanistic instead of empirical, and it is the thing
no competing paper reports. Keep a single CSV of every run. When a number goes into a paper, it
should be traceable to a row.
