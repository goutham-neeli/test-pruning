# Debate & Revision (2026-12-03)
### Two agents argued over the whole corpus. This file records what survived, what died, and what replaces it.

> **This file supersedes earlier documents wherever they disagree.** `01`–`08` and `HANDOFF.md`
> carry revision banners that point here. The full transcripts are in `debate/`.

---

## 1. Process

| Round | Steelman (advocate) | Red team (adversary) |
|---|---|---|
| Brief | `debate/00_brief.md`: corpus map, ground rules (verify against `papers/*.txt`, no fabricated citations), priority list F1–F10 | same |
| Opening | `debate/01_steelman_opening.md`: strongest honest case + improvements | `debate/02_redteam_opening.md`: attack, ordered by severity |
| Rebuttal | `debate/03_steelman_rebuttal.md`: concede / refute / salvage, final verdict table | `debate/04_redteam_rebuttal.md`: concede / press / new findings, final verdict table |
| Adjudication | this file. Where the two final tables disagreed, the ruling and the reason are in §4. | |

Both agents read the corpus, grepped the paper texts, and used web search. Each checked the other's
key citations. Every citation flagged as load-bearing was confirmed to exist and to say what it was
claimed to say: BFL `Klein9BParams`, FlashAttention-3 (arXiv 2407.08608), arXiv 2501.06218, Alwani
et al. MICRO-49 2016, and Qualcomm KBA-250306025001 (QNN weight sharing). The one exception is US
patent US10726330B2, which was **seen by title only**.

**Headline: the debate converged.** The two final tables agree on the verdict direction for 29 of 33
items. Three foundation claims and the flagship new idea did not survive as written.

---

## 2. What died or was substantially wrong

### 2.1 I1 "caching is not free": **killed** (both sides, high confidence)
My original comparison charged caching for streaming the cached K/V but did not charge recompute for
the traffic recompute also pays.
- With BFL's actual `Klein9BParams` (D=4096, 8 double + 24 single blocks, KV cached in both block
  types), one INT8 1024² reference is **~1.07 GB**. It streams in **~15.8 ms/step** at 68 GB/s.
- Recomputing that reference costs **~57 TFLOP/step**, roughly **80–100× more**, and it moves *more*
  bytes, because its K/V (~32 MiB/layer) spills to DRAM anyway.
- The "falsifiable prediction" misread BFL's table. The saved work is fixed by the *reference* size,
  not the output size.
- The "~66 ms step" belonged to SANA-600M at 256 tokens, not to Klein. FLUX.2-klein (4B, 4 steps,
  1024²) on a Snapdragon 8 Gen 4 takes **186 s dense = ~46.5 s/step** (dit.xpu Table 4 + Table 3,
  cross-checked both ways). **Backend caveat (from `debate/04_redteam_rebuttal.md` §2.3, dropped from
  an earlier draft of this file):** that baseline is **Stable-Diffusion.cpp's FP16 ggml Hexagon
  backend, not QNN with AIMET INT8** — implied efficiency is only ~1 TFLOPS. A QNN INT8 deployment
  may be 10–30× faster, so **your own QNN measurement of Klein is the right reference, not this
  number.** The I1 verdict does not depend on it: even 30× faster, a step takes seconds and the
  80–100× FLOP-vs-bytes ratio is unchanged.

**Surviving residue:** a DRAM-*capacity* note. 1–4 GB of reference cache against a phone's usable
memory is a real limit. KV-cache quantisation and eviction are unstudied for diffusion. That is a
paragraph or a section, not a paper. The replacement paper is **I1′** (§5).

### 2.2 Fact #3 / design rule R2, the VTCM "token budget": **killed as a capacity law**
- Streaming FlashAttention needs **<10% of DRAM bandwidth**.
- dit.xpu, already in the corpus, streams K/V at **3× VTCM capacity** with double buffering and
  reaches **~0.02 ms of data-wait stall**.
- On-chip residency *reduces stalls*. It is not a hard ceiling. The "~1–2k token budget" was a
  bandwidth statement presented as a capacity limit.

**Inherited deaths:** I4's headline (mobile AR video is "DRAM-bandwidth-bound"; chunk-wise AR is in
fact compute-bound, which contradicts our own C1), P8 (see below), the VTCM residue of L3, and the
VTCM framing of L2.

**Survives:** a paragraph. Residency reduces stalls under naive scheduling. A stock-QNN
latency-vs-S sweep may still show a soft knee, and that is worth measuring, not asserting.

### 2.3 Fact #6, the "56% non-GEMM / up to 2.3×" Amdahl split: **revised; drop as a headline**
- **The data does not identify it.** Write I (precision-invariant time) as `I = 95 − 29·r/(r−1)`,
  where r is how much faster precision-sensitive work runs at A8 than A16. The corpus fixed r=2.
  Qualcomm's own deck says compute scales roughly quadratically with bit-width and lists **no A16W4
  mode at all**. The honest range is **~20–85%**, with the upper half favoured. Plausibility bounds
  differ slightly between the two agents.
- **The caveat had its sign backwards.** I wrote that extra requant work at A8 would make the
  non-GEMM share *larger*. It makes it **smaller**: at 1.2× extra requant cost, I falls to ~31.7 ms
  (48%).
- **FraQAT ran at 512² = 256 tokens, not 1024.** Verified: "In all cases during training and
  evaluation, we generate 512 × 512 images" (`papers/2510.14823.txt:664`). At 256 tokens, vector
  arithmetic (~3 ms) plus W4 weight DMA (~4.4 ms) explain only ~7 ms of the invariant term. The rest
  is most likely **fixed per-op overhead**. This became new finding N1.
- "N" also contained GEMMs (the final W4A16 layer), so "non-GEMM" was the wrong label.
  "Precision-invariant time" is correct.

**Survives:** "a large and unidentified share of the deployed step does not speed up with
activation precision", stated as the range above. The **A8/A16 per-op profile** (E0′, §6) is what
identifies it.

### 2.4 Fact #1, the "6–7× per FLOP" attention penalty: **revised**
- 1.87 ms softmax vs 0.28 ms matmul are **two parts of one kernel's latency** at S=1024 (LLM
  prefill, head_dim 64). That is not a per-FLOP cost, and it depends on head dim (~9.9–10× at d=64).
- At model level, using dit.xpu's measured attention shares for SD3.5-M (32/60/86% at
  512²/1024²/2048²), an attention FLOP costs **~2.5–3.4×** a linear FLOP, and the ratio holds across
  16× in token count. Caveat: dit.xpu's Fig. 1 doesn't say whether "attention" includes the QKV/out
  projections. If it does, the penalty is ~0.65–1.9×. It was also measured on an FP16 ggml backend,
  not QNN INT8.
- "≈1 on H100" is true only for *delivered throughput*: FA-3 hides `exp` under matmul. It is not a
  hardware ratio.
- SANA has no softmax, so none of this applies to the stated state-of-the-art baseline.

### 2.5 P1-M1, modulation folding: **demoted to an ablation**
- **The algebra holds** on DiT/FLUX.2-Klein. Klein's LN has no learned affine. The fused
  single-block projection is the best case. Gates fold on the output side. QK-norm doesn't block the
  fold. **It breaks for SDXL** (no AdaLN) and for per-token or per-frame timesteps.
- **Per-step graphs with shared weights dominate it.** QNN weight sharing allows **up to 64 graphs
  per context** (Qualcomm KBA-250306025001). If those graphs can carry *different activation
  encodings* over one weight set, static per-step scales become deployable at near-zero memory. That
  would overturn the "undeployable" verdicts in `01` §6, and full folding costs **5.95 / 11.3 GB at
  K=4 / 8** for Klein-4B.
  - **This is still unconfirmed.** It is the single most load-bearing open question (N3).
- **Folding can break sharing.** AI Hub shares weights by name and content, so any per-step change
  to weights would defeat it. That includes the fold, the gate fold, and the converter
  constant-folding γ(t).
- **"Provably sufficient" is false.** LN(x) keeps residual-stream outliers. Only a √D bound is
  provable.
- **The top-K layer criterion is useless on Klein**, because modulation is computed once and shared
  across all blocks.
- **The rank-r per-step delta was wrong maths.** The correct version is a column-sparse
  (outlier-channel) delta, which reduces to LLM.int8()-style splitting (arXiv 2208.07339) and so is
  not new.
- **The HVX saving is negligible**: ~0.1% of the step in arithmetic, ~1–5% with per-op overhead. No
  headline latency gain.
- **Novelty is weak.** HTG (2503.06930 §4.3, already in the corpus and misdescribed there)
  reparameterises across exactly this AdaLN→linear boundary. TFMQ-DM and QuaRot/FlashNorm are
  adjacent.

### 2.6 I2, output-head detimestepping: **revised into a test**
The supporting quote ("activation median ~10 → ~3") came from **HTG's `mlp.fc1` channel, not an
output head**: misattributed. The premise also fails for velocity and ε-prediction targets, whose
magnitude is roughly schedule-stable. What survives is a cheap **"head-only fold" test**: why did
FraQAT keep its last layer at W4A16? Run it, don't assume the answer.

### 2.7 P8 depth-in-time: **killed**
Weight DMA is ~7% of the step, and a VTCM-resident INT4 core is ~12 M parameters, far too small for
T2I.

### 2.8 Smaller factual corrections (all verified)
- **EdgeDiT teardown (`02` §2.2)** — three fixes, or it reads as unfair:
  - drop "vs real FID 2.27". That figure is cfg 1.5; EdgeDiT's table is CFG 4, so they aren't comparable;
  - drop "latency excludes sampling", which isn't in the extracted paper text;
  - note that EdgeDiT's text says **1.65× S25 Ultra / 1.45× iPhone**, but its table appears to swap them (~1.50 / ~1.67).
- **Decoder share (`01` Fact #7, P4):** 28–34% holds only for CFG-free models. With CFG it is
  **~16–18%**. Current AI Hub numbers also differ from the corpus's.
- **Neodragon did not "retreat" to W8A16.** It simply used W8A16 PTQ; there is no evidence it tried
  A8 and backed off.
- **"W4A8 is catastrophic for continuous diffusion" (P5/P6 hypothesis)** is contradicted by FraQAT's
  own W4A8 result, although that used QAT, not PTQ.
- **MASQ (2605.23226) is a name collision.** It covers inpainting-masked continuous diffusion. The
  corpus never cited it, so the masked-discrete gap is *not* voided by it. But **arXiv 2501.06218
  already studies quantisation of discrete-token generators** and must be cited.
- **I5's "weight quantisation is independent of activation precision" is false as stated.** AdaRound
  and GPTQ rounding depends on activation statistics.
- **Patent claim C (tiled decoding):** tiling is anticipated by fused-layer CNN tiling (Alwani et al.,
  MICRO-49 2016) and ships in diffusers/ComfyUI. Only a bounded-receptive-field-by-design limitation
  survives. Check US10726330B2 (seen by title only).
- **R7, "linear attention doesn't help on HMX":** the GDN measurement does **not** generalise to
  SANA's ReLU-linear attention, whose `d×d` state avoids the chunked-recurrence pathology.
- **SDXL has no AdaLN**, so P1 does not apply to half of the user's target models.

---

## 3. What survived

**Every quoted measurement both agents checked was verbatim correct:**
- FraQAT's 66/95 ms;
- dit.xpu's 24.0 MiB (re-derived) and 8 MiB TCM;
- 2610.40039's 1.87/2.76 ms;
- Quant.npu's constraints;
- Neodragon's Table 9;
- SnapGen's ablations.

The C1 retraction, the precision-ladder correction and the §11 hardware-risk reading were all judged
sound. The *data* was right; the errors were in **derivation and framing**. That pattern is what to
watch for in future work.

Also judged sound:
- **The Klein fold algebra**: correct, just not the best tool.
- **I3 bounded residual stream**: it addresses the one thing M1 cannot, residual-stream variation.
- **I8's premise**: real decoders have effectively global receptive fields via mid-block attention
  and GroupNorm, which is *stronger* than "hundreds of pixels".
- **P6's direction**, once narrowed.
- **The compile-time-adaptivity frame**, at the right granularity. dit.xpu chose ggml over QNN
  precisely so its sparse plan could change across steps. So the constraint is real for *intra-graph*
  structure and soft for per-step weights and encodings. BFL's klein-9b-kv (step-0 graph ≠ steps-1+
  graph) is a shipped instance of the *soft* form.

---

## 4. Adjudication of the four disagreements

| Item | Steelman | Red team | **Ruling** | Why |
|---|---|---|---|---|
| **I2** | revise (premise false) | keep-with-caveat (premise weak) | **revise → head-only fold test** | Both found the evidence misattributed; with no valid premise, it is a test, not a claim. |
| **I3** | keep-with-caveat (conditional on atlas) | keep | **keep-with-caveat** | The mechanism is sound, but whether depth-wise range growth exists is unmeasured; E1 decides. |
| **P6** | keep-with-caveat (narrowed) | demote | **demote to a narrowed study** | Both narrow it to the same thing: a two-sided (mean vs tail) static-A8 PTQ study of masked-discrete vs continuous, citing 2501.06218. It needs no pretraining and is a study, not a model paper. |
| **L3** | kill as axis | demote to paragraph | **demote to a paragraph** | Prior art (ToPi, OminiControl2, KV-Edit, BFL klein-9b-kv) leaves only the reference-KV *capacity* curve, which belongs in the I1 residue. |

Smaller label differences (P3 revise vs keep-with-caveat; I5/L4 revise vs keep-with-caveat-gated;
F6 demote vs revise) agree on substance. Rulings: **P3 revise**; **I5/L4 keep-with-caveat, gated on
N3**; **F6 revise**: true at intra-graph granularity, a framing not a finding.

---

## 5. New items from the debate

| ID | Item | Source | Value |
|---|---|---|---|
| **N3** | **Bench test, first:** do weight-shared QNN graphs accept different *activation* encodings, and do differing *weight* encodings break sharing? | red team, both endorse | **Highest.** P1's baseline, I5, L4 and every fold variant depend on it. ~10 minutes to answer. |
| **N1** | **The small-token regime is overhead-dominated.** At 256 tokens, ~30 of ~37 ms of invariant time is unexplained by arithmetic or DMA → fixed per-op cost. | both, derived independently | High. It reframes which levers matter at which resolution. |
| **I1′ (= N1b)** | **Lever-transfer map, lever × sequence length.** Run the existing `lvm-optimizer` levers (SDTM, FORA, ZEUS, caches, batched CFG) on HTP across S. Predictions: token reduction transfers *worst* at small S (fewer tokens ≠ fewer ops) and best at S ≳ 4k (softmax regime); dynamic token selection transfers worse than static. | red team, from steelman's evidence | **High, cheap, uses the user's existing code.** Replaces I1 as the first standalone paper. |
| **N1a** | **Overhead-amortised batching.** If fixed per-op cost dominates at small S, batch-2 CFG or best-of-N amortises it, and the marginal cost of a second candidate is well below 1×. This revives L5/I6 *for a different reason* than the retracted C1 tile argument. | red team | Medium. A batch 1/2/4 column in E0′. |
| **N2** | **Static beats dynamic by an order of magnitude on Hexagon.** The PISA kernel is **13.7× slower** than static sparse at equal sparsity, and dynamic sparse attention is slower than dense end to end. Design rule: *any data-dependent index set must be fixed at compile time or amortised over ≥k steps* (dit.xpu re-anchors every 5 steps). | red team, from steelman's SpargeAttn lead | High. The cleanest NPU-specific fact in the corpus, and the compile-time thesis stated at the correct granularity. A section of P2. |
| **N4** | **Fewer, wider heads.** Softmax work scales with **S²·H** (heads), not S²·D. So head_dim 64→128 at fixed D should speed attention ~1.5× at kernel level, **~1.12–1.25× per step**. Z-Image vs SD3.5-M gives a penalty ratio of 1.40, which is consistent but confounded. Must cite 2610.40039 Finding #5(b) (dispatch changes with head dim). | steelman, sized by red team | Medium. One sub-sweep, d ∈ {32, 64, 128, 192}. |

---

## 6. The revised programme

### Final verdicts, all items
`K` keep · `KC` keep-with-caveat · `R` revise · `D` demote · `X` kill

| | Verdict | | Verdict | | Verdict |
|---|---|---|---|---|---|
| F1 Amdahl split | R | P1 QSDA | R (re-centred) | I1 caching | **X → I1′** |
| F2 VTCM budget | **X** (paragraph) | P2 cost model | **K → paper 1** | I2 head detimestep | R (test) |
| F3 attention ratio | R | P3 GEMM-dense DiT | R | I3 bounded residual | KC |
| F4 fold algebra | KC (ablation) | P4 decoder | KC (bounded-RF + A8 colour) | I4 AR-video envelope | **X** headline |
| F5 = I1 | **X** | P5 paradigm study | D (into P6) | I5 phase-conditional | KC (gated N3) |
| F6 compile-time | R | P6 masked discrete | D (narrowed study) | I6 compile-time TTS | D (revive via N1a) |
| F7 EdgeDiT teardown | R | P7 portability | D (workshop) | I7 banding-aware | KC (into P4) |
| F8 tiled decoder | **X** (tiling) | P8 depth-in-time | **X** | I8 bounded-RF decoder | KC |
| F9 discrete > continuous | R | | | | |
| L2 streaming video | D | L3 editing | D (paragraph) | L4 unified | KC (gated N3) |
| L5 TTS under latency | R (via N1a) | L6 video tokenizer | D (into P4) | L7 world models | D |

### The new top four

**1. N3 — the weight-sharing encoding test.** Do this first, this week. It takes minutes, and it
decides whether per-step static scales are deployable. That in turn decides the shape of P1, I5 and
L4.

**2. Paper 1: P2, the NPU cost model, built on three microbenchmarks (E0′).** No training needed.
  - **S-sweep**: latency vs token count on stock QNN, to find any real knee (F2's soft residue) and the overhead regime (N1).
  - **head-dim sweep**: tests N4.
  - **A8 vs A16 per-op profile at batch 1/2/4**: identifies r and the invariant share (F1), and tests N1a.

  Sections: static-vs-dynamic (N2), fewer-wider-heads (N4), and the correctly-stated
  compile-time-granularity frame (F6). The deliverable is design rules with measured numbers behind
  them. That is exactly what EdgeDiT claimed and never delivered.

**3. Paper 2: I1′, the lever × sequence-length transfer map.** Uses the user's existing
`lvm-optimizer` levers. Cheap and novel, and its predictions (token levers lose at small S, static
beats dynamic) are falsifiable.

**4. Paper 3, smaller: the stationarity paper.** Re-centred on:
  - **the E1 activation atlas** (the timestep × layer × depth range map, which nobody has published);
  - **M2** (bounded modulation, inference-free);
  - **I3** (bounded residual, if E1 shows depth growth);
  - **the head-only fold test** (I2).

  **Baseline: per-step graphs over shared weights.** If N3 says those are deployable, this paper is
  about *quality at one static scale vs per-step scales*. If N3 says they aren't, M1 returns as a
  serious candidate.

### Demoted, still worth keeping
- **P4 + I7 + I8 + L6:** one decoder paper, about bounded-receptive-field-by-design decoding plus
  static-A8 colour fidelity (a banding-aware objective). Tiling alone is not novel.
- **P6:** a narrowed two-sided study (mean vs tail error) of masked-discrete vs continuous generation
  under static A8 PTQ on a real NPU. Cite 2501.06218.
- **P7:** a workshop measurement (distributional equivalence across NPUs).

### Revised sequence
```
This week    N3  weight-shared graphs x activation encodings (minutes)
Week 1       E1  activation atlas (GPU only)          → shapes paper 3
Week 1-3     E0′ S-sweep · head-dim sweep · A8/A16 per-op profile at batch 1/2/4 → paper 1
Week 3-6     I1′ lever × S transfer map with lvm-optimizer levers → paper 2
Month 2-4    M2 / I3 / head-only fold fine-tunes → paper 3
Later        decoder paper (P4+I7+I8) · narrowed P6 study
```

### Revised thesis
The old thesis named three hard resources: precision, vector-unit work, on-chip memory. The debate
showed that on-chip memory is soft and that the precision share is unidentified. The revised thesis
is narrower and better supported:

> **On a mobile NPU, latency is shaped by things FLOP counts can't see:** a precision-invariant term
> that is large but must be measured; fixed per-op overhead that dominates at small token counts;
> softmax cost that scales with head count; and an order-of-magnitude penalty for any data-dependent
> structure that isn't fixed at compile time. **No published mobile-diffusion work measures these,
> and the design rules they imply differ from GPU-era intuition.**

---

## 7. Lessons for whoever continues this

1. **The data was right and the derivations were wrong.** Every checked measurement held up. The
   errors were the inferences drawn from them: identification, units, a cost charged to one side
   only, and a capacity/bandwidth confusion. In future, have someone else re-derive every
   `[DERIVED]` number before relying on it.
2. **Don't turn a bandwidth fact into a capacity law.** Streaming kernels exist precisely to break
   that equivalence.
3. **Check the resolution of every borrowed number.** FraQAT's 256 tokens changed the meaning of the
   whole Amdahl argument.
4. **Vendor features overturn "undeployable" verdicts.** QNN weight sharing (64 graphs per context)
   may beat a clever architectural fold. Check the toolchain manual before claiming a constraint.
