# RED TEAM: rebuttal (round 2)

Tags: VERIFIED = I read it in papers/*.txt, the local diffusers source, or a primary vendor page during
this round. DERIVED = my arithmetic, shown. UNVERIFIED = stated but not checked.

Headline: the steelman and I agree on most verdicts (I1 as written is dead, R2 is not a capacity law,
"6-7× per FLOP" is the wrong quantity, P1-M1 is dominated by per-step graphs, P8 is dead). The open
disputes are narrower. (1) How robust are the steelman's replacement numbers? The 2.5-3.4× penalty and
the head-count rule are less robust than they are presented. (2) Is F6 a strawman? I partly concede: the
constraint has teeth for one kind of adaptivity. (3) Is the sparse-delta fix new? It is not.

---

## 1. Concessions (attacks withdrawn or narrowed)

C1. **F1 relabelling.** The steelman's split T = P/r + I, with I = "precision-invariant" rather than
"non-GEMM", is the right framing. It absorbs my b-parameter attack: requant and HVX lane effects scale
with precision, so they belong in P. My S2 point 3 ("N is not non-GEMM") becomes a labelling fix, not a
refutation. My sign correction to the HANDOFF caveat still holds under the old labels. Under the new
labels the caveat is simply moot. The two of us agree that the measurement is at 512² / 256 tokens.

C2. **F3 design-relevant quantity.** My "2.76/0.28 ≈ 9.9×" is a kernel-level number. For architecture
decisions the model-level ratio is the right one, so I withdraw 9.9× as a design number. Kernel-level ≈10×
stays correct as a statement about the GenieX kernel.

C3. **F6 is not a pure strawman.** dit.xpu, a Qualcomm-ecosystem systems paper, **left QNN on
purpose**: "Keeping the graph in ggml instead of QNN [38] allows the mask format, block size, and sparse
plan to change across denoising steps" (2611.19261.txt, §5, ~line 1212). VERIFIED. So static compilation
did push a real team off the vendor stack. The constraint has teeth for **intra-graph structural
change** (sparsity plans, shapes). It does not bite for **per-step weight or encoding variation**, which
weight-shared multi-graph contexts handle. I move F6 from "standard engineering" to "revise: real
constraint, overstated scope".

C4. **I4.** The steelman's chunk-wise analysis matches mine. We agree on this one.

---

## 2. Pressing surviving attacks, and checking the steelman's key claims

### 2.1 "Attention costs 2.5-3.4× per FLOP at model level" (dit.xpu Fig. 1). Arithmetic right, provenance weak.
- **Shares VERIFIED** (2611.19261.txt:219-222): 32/60/86% for SD3.5-M at 512/1024/2048, and 64% for
  Z-Image Turbo at 2048.
- **My re-derivation.** Attention:linear FLOP ratio per layer = S/(6D). SD3.5-M: D = 1536 (24×64,
  Table 3 VERIFIED), plus 333 text tokens.

  | res | S | r | FLOP share | penalty |
  |---|---|---|---|---|
  | 512² | 1357 | 0.147 | 12.8% | 3.2 |
  | 1024² | 4429 | 0.48 | 32.5% | 3.1 |
  | 2048² | 16717 | 1.81 | 64.5% | 3.4 |

  The steelman's arithmetic is right.
- **Problem 1: "attention" is undefined in Fig. 1.** If the bucket includes the QKV/out projections (4D²
  of the 12D² per layer), FLOP share = (1/3 + r)/(1 + r). That gives 42% at 512² and 76% at 2048², and
  implied penalties of **≈0.65× and ≈1.9×**. The headline therefore depends on an unstated bucketing
  choice. The 512² point would be impossible to explain under the inclusive reading (attention cheaper
  per FLOP than GEMM). That favours the steelman's reading, but nothing in the paper confirms it.
- **Problem 2: it is not the user's stack.** dit.xpu runs on ggml/stable-diffusion.cpp with
  `htp-ops-lib` kernels, **CPU-scheduled graph, FP32→FP16 conversion inside the QKV op, CPU fallback for
  some ops** (Fig. 8, "Fall Back to CPU"; §5; "standard ... precision on all backends", line 1275). All
  VERIFIED. The ratio is an FP16 ggml number, not a QNN/AIMET INT8 number. At A8W4 the GEMM side
  speeds up and FP16 softmax does not, so the penalty on the user's stack is probably **larger**. That
  cuts in the corpus's favour, but the number is not transferable.
- **Verdict:** "≈3× at model level on an FP16 Hexagon stack, assuming Fig. 1's 'attention' means the
  core S² part" is acceptable. "Stable across a 16× token range" is a real observation and worth stating.
  Re-measure on QNN before a paper relies on it.

### 2.2 "Softmax ∝ S²·H, so fewer, wider heads → 1.5-1.8× faster attention". Kernel arithmetic right. Model-level gain smaller. Partly anticipated.
- **Kernel arithmetic (DERIVED).** The 2610.40039 split at S=1024, d=64 is softmax 1.87 (68%), HMX 0.28
  (10%), and 0.61 ms other (22%). At fixed D, d=128 halves H.
  - Softmax halves to 0.94 ms. HMX stays at 0.28.
  - "Other" (packing, O-rescale) is ∝ S·D, so it is roughly H-invariant.
  - Kernel speedup is 2.76/1.83 ≈ **1.51×**. It reaches 1.8-2× only if "other" also scales with H.
  - So 1.5× is the defensible end of the range. 1.8× is optimistic.
- **The model-level gain is diluted.** At SD3.5-M 1024² (60% attention), 1.5× on attention gives
  1/(0.4 + 0.6/1.5) = **1.25× per step**. At 512² (32%) it gives **1.12×**.
- **New check on the one natural experiment in the corpus: Z-Image (30×128, D=3840) vs SD3.5-M (24×64,
  D=1536) at 2048².** The steelman called this "weakly consistent, confounded".
  - Most of the 86%→64% gap is **width, not head dim**. At S≈16.7k, Z-Image's FLOP share is
    r = 16.7k/23,040 = 0.73 → 42%, against SD3.5-M's 64%.
  - Implied penalties are 3.4× (d=64) vs 2.4× (d=128), a ratio of **1.40**.
  - The S²·H rule predicts ≈1.5. So the data is consistent with the rule, within confounds (FFN
    ratio, text length, S3-DiT single stream). One pair, so it is suggestive, not evidence.
- **Partly anticipated in the corpus's own source.** 2610.40039 Finding #5(b) (VERIFIED, ~line 2828):
  "Larger head dimensions, groups, and contexts can favour HMX-accelerated NPU execution". It also adds a
  **second, stronger mechanism**: "With d < 192, the measured GenieX implementation dispatches their
  decode FlashAttention to HVX". That is about decode, not diffusion prefill. Still, it means head dim
  can flip kernel *dispatch*, not only scale softmax work. Any "fewer wider heads" paper must cite this
  and sweep for dispatch thresholds.
- **Applicability.** The user cannot pretrain. Klein is already d=128. SANA is d=32 but has no softmax.
  SD3.5-M is d=64. The rule only applies when designing a **distilled student** (P3) or to justify
  head-merging during pruning. It is a P3 sub-rule, not a standalone paper.

### 2.3 "FLUX.2-klein ≈46 s/step on 8 Gen 4". VERIFIED, with a caveat on the backend.
- Table 4 (2611.19261.txt:2267-2340), FLUX.2-klein row: Dense 186 s, Ours 154 s, speedup 1.21×.
  186/154 = 1.208 ✓. Table 3 gives 4 steps, so **46.5 s/step** ✓.
- The steelman's column assignment holds: §6.2.1 says 1.21-1.56× over the Hexagon-NPU backend on
  8 Gen 4 at 1024².
- **Implied efficiency is ~1 TFLOPS** (DERIVED: about 36 TFLOP of linear work + 6.5 TFLOP of attention
  for 4.6k tokens through 3.9B params). That is a slow FP16 ggml stack. A QNN INT8 deployment may be
  10-30× faster. Even then a step takes seconds, so the I1 conclusion is unchanged.

### 2.4 "SpargeAttn spends 47.4% of attention latency mapping" — VERIFIED, plus a stronger number
- Line 153 says 47.4%. §3.1 gives 146.0 ms prep + 164.6 ms kernel = **47.0%**. The paper disagrees with
  itself; quote "≈47%".
- **Stronger datum the steelman missed (VERIFIED, §3.1, ~line 555):** at equal 80% sparsity, PISA's
  dynamic block-sparse *kernel* takes **569.1 ms vs 41.6 ms** for static block-sparse, a **13.7×**
  penalty for data-dependent access *excluding* prep. Table 4 is starker: end-to-end, **PISA and
  SpargeAttn are slower than dense** (SD3.5-M: 1446 s and 876 s vs 579 s dense).
- **Press: the steelman over-extends this to SDTM.** SpargeAttn/PISA are dynamic *attention sparsity*.
  SDTM-style merging is different:
  - It computes similarity as a GEMM, which suits HMX.
  - It does a top-r selection, then a gather/scatter.
  - After merging, every downstream GEMM and the attention are **dense on a smaller fixed-r shape**.
  - The dit.xpu evidence covers the selection/gather part. It does not cover the dense part.
  - "Dynamic token merging transfers worse" is therefore a [HYP] with a plausible mechanism (HVX top-k +
    gather + repack), not a measured result. The user's own SDTM code settles it.

### 2.5 "Shared base + sparse-channel delta ≈11% memory". Arithmetic right, mechanism mis-stated, and the novelty is gone.
- **Arithmetic VERIFIED.**
  - Single block: 9D × 64 × 20 = 35.4 M.
  - Double block: 9D × 64 × 2 streams × 5 = 17.7 M.
  - That is 53 M/step, and ×8 = 425 M = 11% of 3.876 B ✓.
- **But the stored delta is redundant.** W[:,S]·diag(δ_k[S])·LN(x)[S] = W[:,S]·(δ_k[S] ⊙ LN(x)[S]).
  W[:,S] is already inside W. Only the 64 scalars δ_k[S] are new, and they act on the *activation*.
  So the "mitigation" needs **≈0 extra weight memory**. What it really is: split the input channels
  into an outlier set S and the rest, then quantise the two activation slices with separate static
  scales over shared weights.
- **That is known.** It is outlier-channel decomposition in the LLM.int8() family (Dettmers et al.,
  arXiv 2208.07339, mixed-precision decomposition of outlier feature dimensions). The general
  "split outlier channels" idea also appears as OCS (Zhao et al., ICML 2019; cited from memory, not
  re-read). The only new parts would be "S is shared across blocks because Klein shares modulation"
  and "per-step encodings via per-step graphs". That is an engineering note.
- **And it no longer needs the fold.** With per-step graphs, each step already gets its own activation
  encodings, so cross-step stationarity is solved without touching W. What remains is **within-step
  channel spread**. That is SmoothQuant's problem, and SmoothQuant's solution (partial, static α) is
  the baseline.

### 2.6 P1 fold validity on Klein. Agreed on the algebra; three additions.
- **Modulation is per-sample [N, D], broadcast over all tokens.** VERIFIED: `time_guidance_embed` →
  `Flux2Modulation(temb)` at transformer_flux2.py:829-833, applied identically to every token.
  - So reference tokens in Klein edit mode get the **same** γ(t) as output tokens. The steelman's
    per-token-t breakage (i) does not apply to Klein editing. It does apply to diffusion-forcing video.
- **Correction to the steelman's gate fold.** Folding gate(t) into "per-output-channel weight scales
  over the same integer weights" changes the weight *encoding*. AI Hub states that weights "are shared
  automatically based on name and content" (link-job docs; VERIFIED via search snippet). Per-step
  weight scales therefore most likely **break** weight sharing. The gate is better left as the runtime
  multiply it already is, which costs ~0.1% of the step (my S4e).
- **The shift fold is free and the scale fold is not.** W·β(t) is only a per-step *bias vector* (D floats
  per linear). Any per-step graph can carry it with no weight duplication. Only diag(γ) touches W.
  Patent claim A should be split along this line, because the shift half is trivial.
- **Still unverified by both sides, and load-bearing:** whether weight-shared graphs may carry
  **different activation encodings**. My search found no Qualcomm text on it. The KBA's "limitations"
  section was not retrievable. This is the first thing to test on the bench (an hour's work), since
  P1, I5 and the F4 baseline all depend on it.

### 2.7 MASQ name collision. AGREED, with one correction to the brief.
The corpus does not cite MASQ (grep for "MASQ" and "2605.23226" across all .md files: 0 hits;
VERIFIED). No paper text is on disk. Both of us classify it as region-masked *continuous* diffusion
from search summaries only. That is a reasonable reading, but it is UNVERIFIED against full text.

### 2.8 EdgeDiT "excludes sampling". Both of us under-checked this.
- The steelman says the claim is not found and should be dropped. Correct as far as the text goes:
  02_prior_art_ondevice.md:75 asserts it, and no sentence in 2603.28405.txt says it.
- **However, the .txt is visibly truncated.** The "Second" limitation ends mid-sentence ("within a
  given", line 597) at a page break, and nothing follows before the references.
- So the right verdict is **"unsupported by the on-disk text, which is incomplete. Check the PDF before
  asserting or denying it."** For a reviewer-facing doc, drop the claim either way.
- I add one line: the paper's own headline (1.65× Samsung, 1.45× iPhone) **swaps** the two devices
  relative to its Table 3 (1.50× and 1.67×). That embarrasses the paper, not the user, and it is safe to
  point out.

### 2.9 Unanswered attack: P5/P6 central hypothesis vs FraQAT
The steelman did not address my S7 point. 03_prior_art_paradigms.md:71-72 says W4A8 is "catastrophic
for continuous diffusion". The corpus's own anchor (FraQAT) runs continuous SANA at **W4A8 static on
HTP** with acceptable images. The strong form of the hypothesis is refuted by the corpus itself. Only
"which paradigm degrades *less* under PTQ vs QAT" survives. Ding et al. (arXiv 2501.06218) already
anticipates the direction.

### 2.10 Pressing the steelman's I1′ "capacity" residue. It is weaker than either of us said.
- We both priced capacity as 9B W4 (~4.4 GB) + Qwen3-8B encoder + 4.3 GB of INT8 ref-KV.
- The text encoder runs **once per prompt** and can be unloaded before denoising. Without it, 4.4 + 4.3
  ≈ 8.7 GB for 4 refs, which fits on a 16 GB device. On 12 GB it only fits with 1-2 refs.
- And since a Klein step takes seconds (2.3), even **re-reading the ref-KV from UFS flash** each step
  (≈4 GB/s, about 0.27 s per 1 GiB ref; DERIVED, using a ballpark UFS 4.0 rate, UNVERIFIED) is not
  absurd next to a multi-second step.
- The capacity paper shrinks to "INT8/INT4 ref-KV with static scales, plus a memory/latency curve over
  #refs". That is a section, not a paper.

### 2.11 Step-0 detail both of us missed (BFL doc, VERIFIED)
- klein-9b-kv's step 0 (`forward_kv_extract`) is a **full forward with reference tokens**. Only steps
  1+ reuse the cache, and the checkpoint is "a variant ... optimized for" this mode.
- In base Klein, ref hidden states do change across steps: the modulation is t-dependent and ref tokens
  attend to the noisy tokens. So caching is an **approximation that needed a dedicated checkpoint**.
- Two consequences:
  - At 4 steps the saving is 3/4 of ref processing, not 4/4. This does not change the ~100× verdict.
  - BFL's design already ships "step-0 graph ≠ steps-1+ graph". It is a commercial instance of
    graph-granularity adaptivity with shared weights, which further weakens F6/I6's novelty.

---

## 3. New findings and directions

N1. **Small-token regime is overhead-dominated (steelman's [HYP]; I endorse it and extend it).** At
256 tokens, SANA-600M's ~37 ms invariant term cannot be explained by vector arithmetic (~3 ms) plus
W4 weight DMA (~4.4 ms). Both of us derived this independently. Two corollaries neither of us drew:
- (a) **The L5 batching twist may come back for a different reason.** C1 correctly retracted
  "batching fills idle HMX rows", because M = S already fills the tiles. But if fixed per-op cost
  dominates at S=256, batch-2 CFG or best-of-N amortises that overhead. The marginal cost of a second
  candidate could be well below 1×. [HYP] Testable with the same E0′ profile at batch 1/2/4.
- (b) **Token reduction (SDTM, ToMe) should transfer worst at small S.** Removing tokens does not
  remove ops. So the lever ranking depends on S. Token levers lose in the overhead regime and win in
  the softmax regime (S ≳ 4k). This turns the lever-transfer study (I1′) into a 2-D map (lever × S)
  rather than a single ranking. That is a real, cheap paper using the user's existing lvm-optimizer
  levers.

N2. **Static beats dynamic by an order of magnitude on Hexagon** (PISA kernel 13.7× slower than static
at equal sparsity, and dynamic sparse end-to-end slower than dense). This is the cleanest NPU-specific
fact in the corpus and is under-used. Design rule candidate: "any data-dependent index set must be
fixed at compile time or amortised across ≥k steps". dit.xpu itself amortises with anchors every 5
steps. It is the corpus's "compile-time" thesis stated correctly, at the right granularity.

N3. **The load-bearing unknown is now one bench item:** do weight-shared QNN graphs accept different
activation encodings, and do differing *weight* encodings break sharing? Per-step graphs (F4
baseline), I5, L4 phase-conditional quantisation, and the overhead of fold variants all depend on it.
Run it before anything else. It is cheaper than E0′.

N4. **Head-count/dispatch rule.** It is worth one E0′ sub-sweep (d ∈ {32, 64, 128, 192}). It must cite
2610.40039 #5(b). Novel only as "prefill/diffusion-attention cost ∝ H on HTP" with the dispatch
threshold mapped. Medium value.

---

## 4. Final position table

| ID | Idea | Verdict | Conf. |
|---|---|---|---|
| F1 | Amdahl 56% / 2.3× | **revise**: state I = 95 − 29r/(r−1), range ~10-85%, point at 512²/256 tok, "2.3×" is a bound | high |
| F2 | VTCM token budget / R2 | **kill** as capacity law. Keep "residency reduces stalls" and the stock-QNN knee test | high |
| F3 | 6-7× per FLOP | **revise** to "≈3× model-level (FP16 ggml, Fig. 1 bucketing assumed), ≈10× kernel-level, d-dependent" | med-high |
| F4 | P1 fold algebra | **keep-with-caveat**: algebra valid on Klein, but "provably sufficient" is false, top-K collapses, shift-fold trivial | high |
| F5 | I1 caching-not-free | **kill**. Caching wins ~100× on compute and also on bytes | high |
| F6 | compile-time adaptivity | **revise**: real for intra-graph structure (dit.xpu left QNN), soft for per-step weights/encodings | medium |
| F7 | EdgeDiT teardown / P3 / R7 | **revise**: drop "vs 2.27" and "excludes sampling", note the 1.65/1.45 swap. R7 does not generalise to SANA | high |
| F8 | tiled decoder novelty | **kill** tiling. Keep only the bounded-RF-by-design limitation | high |
| F9 | discrete > continuous at A8 | **revise**: strong form refuted by FraQAT. Two-sided (avg vs tail) study survives. MASQ not a void | med-high |
| F10 | L3/L2/I4/I5/P7 residue | **demote** (see rows) | high |
| P1 | QSDA (M1 fold) | **revise**: re-centre on M2 + I2 + diagnostic atlas, baseline = per-step shared-weight graphs, M1 an ablation | medium |
| P2 | NPU cost model for NAS | **keep-with-caveat**: the best first paper, if built on QNN microbenchmarks (S-sweep, d-sweep, A8/A16 per-op, batch) | med-high |
| P3 | GEMM-dense, vector-sparse DiT | **keep-with-caveat**: widening is worth ~8% at S=1024, add head-dim rule, moot for SANA | medium |
| P4 | NPU-native decoder | **keep-with-caveat**: only bounded-RF + static-A8 colour fidelity (absorbs I7/I8/L6) | medium |
| P5 | paradigm comparison | **demote**: large effort, hypothesis partly refuted by own anchor, cite 2501.06218 | medium |
| P6 | binary-latent masked discrete on NPU | **demote**: keep as two-sided error-locking study only | medium |
| P7 | cross-NPU portability | **demote**: workshop measurement (distributional equivalence), 2609.16085 anticipates | high |
| P8 | VTCM-resident looped core | **kill**: 12.6 M params, weight DMA ≈7% of step | high |
| I1 | caching is not free | **kill** → replace with I1′ = 2-D lever×S transfer map (N1b) | high |
| I2 | detimestepped output head | **keep-with-caveat**: fix the misattributed HTG evidence, flow-matching v-scale premise is weak | medium |
| I3 | bounded residual stream | **keep**: it is what M1 cannot fix (residual-stream variation) | medium |
| I4 | AR video VTCM envelope | **kill** headline (chunked AR is compute-bound). Keep VideoMLA d_c as capacity note | high |
| I5 | phase-conditional quant | **keep-with-caveat**: deployable via weight sharing, "independent of act precision" false, gated on N3 | medium |
| I6 | compile-time test-time scaling | **demote**: allocation study, revive only if N1a (overhead-amortised batching) holds | medium |
| I7 | banding-aware decoder quant | **keep-with-caveat**: fold into P4 | medium |
| I8 | RF-bounded decoder | **keep-with-caveat**: premise true (global via mid-block attn + GroupNorm), claim C only with bounded-RF limitation, check vs Turbo-/Flash-VAED | medium |
| L2 | streaming video on NPU | **demote**: loses the VTCM constraint and M1 breaks under per-frame t | med-high |
| L3 | on-device editing | **demote to a paragraph**: ToPi/KV-Edit/OminiControl2/BFL-kv. Ref-KV capacity curve (2.10) is the residue | high |
| L4 | unified model on one NPU | **keep-with-caveat**: phase-conditional quant sub-problem only, gated on N3 | medium |
| L5 | test-time compute under latency | **revise**: tile-row argument retracted (C1). Re-test via overhead amortisation (N1a) | low-med |
| L6 | video tokenizer | **demote**: section of P4, field moving fast (LightVAE, Turbo-VAED, Flash-VAED) | medium |
| L7 | mobile world models | **demote**: depends on L2, out of the user's compute budget | medium |

**New items to add:** N1b lever×S transfer map (keep, high value, cheap). N3 shared-weight encoding
test (do first). N2 static-vs-dynamic design rule (keep, as a P2 section). N4 head-dim/dispatch sweep
(keep-with-caveat, P2/P3 sub-sweep).
