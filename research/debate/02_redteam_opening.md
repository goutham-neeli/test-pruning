# RED TEAM: opening attack on /home/gtm/research/

Scope: I checked every number against papers/*.txt, the BFL flux2 source, the local diffusers
`transformer_flux2.py` and the Klein-4B config, plus a few vendor docs and papers found by web search.
The findings run from most to least severe. "VERIFIED" means I checked it against the primary source.
Where the corpus holds up, I say so.

---

## S1 (FATAL to I1). "Caching is not free" leaves out the recompute side, and on either side caching wins by about 100x

08_deep_dive_ideas.md:81-123 prices only the cache: 629 MB / 68 GB/s = 9.3 ms/step. The arithmetic is
right (2·4096·3072·25·1 B = 629.1 MB; ÷68 GB/s = 9.25 ms). The other side of the ledger is never priced.

**Wrong checkpoint (VERIFIED from BFL `flux2/src/flux2/model.py`).** `Klein9BParams`: hidden_size 4096,
num_heads 32, depth 8 double, depth_single_blocks 24 → D=4096, L=32. BFL's `forward_kv_extract` caches
k_ref/v_ref in **both** double and single blocks. S_ref=4096 for a 1024² ref is correct (AE f8 + 2×2
patchify; in_channels=128, patch_size=1). Corrected cache sizes: **INT8 1.07 GB (1.0 GiB) per ref,
bf16 2.15 GB. Streaming one INT8 ref takes 15.8 ms/step, four refs take 63 ms/step.**

**Recompute side (my derivation, using the BFL block shapes).** Per double block the image stream has
4D² attention + 9D² SwiGLU FFN (D→6D in, 3D→D out) = 13D². Per single block it has 9D² (to_qkv_mlp) +
4D² (to_out) = 13D². Check: 8·26D² + 24·13D² = 520D² = 8.7B params, which matches "9B". Each reference
token goes through 32·13D² = 416D² = 7.0B params, i.e. **≈14 GFLOP/token. For 4096 ref tokens that is
≈57 TFLOP per step for ONE reference**, before the extra attention. At a generous 45 TOPS this is
≥1.3 s/step. Caching costs 15.8 ms. **Caching wins by about 80× on compute alone.**

**On memory traffic, recompute is also worse.** Recompute has to produce and consume the same ref K/V
every layer: 32 MiB/layer at INT8, which is 4× VTCM, so it spills to DRAM anyway. That costs a write
plus a read, against one read for the cache. It also streams the ref hidden states. The brief guessed
the DMA term "largely cancels". It does better than cancel: it **reverses sign**. Recompute moves more
bytes and does about 10⁴ times more FLOPs.

**The same holds for feature caches in general.** One DiT block costs about 26·D FLOPs per byte of
cached per-token output (2·13D² FLOPs vs D bytes), which is ≈80k FLOP/B at D=3072. The NPU ridge point
is roughly 45e12/68e9 ≈ 660 FLOP/B. Recomputing a block costs about 100× more than reading its cache.
FORA, step_cache and the KV caches cannot lose on bandwidth on this hardware.

**The "falsifiable prediction" misreads the BFL table** (08:111-123; papers/flux2_klein_kv_cache.md).
The corpus says "the saved compute shrinks with output resolution". It does not. The saved work is
reference processing, and that is set by the reference size. What shrinks is the *total* cost, so the
saved *fraction* rises. That is why the GPU speedup rises as output size falls, and an NPU will show
the same pattern.

**The step baseline is from a different model.** "Against a ~66 ms step" (08:96) is SANA-600M at
FraQAT's operating point. A Klein-9B step with 8192 tokens (output + ref) is about 115 TFLOP: seconds,
not 66 ms.

**Field evidence the corpus already has.** papers/2606.13740 (dLLM on mobile NPU) reports *"17×-42×
over the CPU baseline with prefix KV cache reuse"* (line 173). dit.xpu caches a cross-step residual
and wins on the NPU. Every shipped on-device LLM streams its KV cache from DRAM every token.

**What survives.** A **DRAM capacity** argument, not bandwidth: 4 bf16 refs at 9B = 8.6 GB, which does
not fit next to a Qwen3-8B encoder on a 12-16 GB phone. That is a short "cache must be INT8/compressed
or it doesn't fit" note, not a paper re-ranking levers. Separately, the "three-way split" hypothesis
(token-reduction / caching / step-skipping) may still be worth profiling, but the predicted sign for
caching is almost certainly wrong. I1 should be removed from the #1 slot (HANDOFF §5 table, HANDOFF §6
"First standalone paper").

---

## S2 (SEVERE, F1). The 56% / 2.3× figure is one equation with three unknowns, and the corpus's own caveat has the wrong sign

**Numbers VERIFIED** (2510.14823.txt:888-891): "All linear layers ... W4A8 except for the last layer
which runs in W4A16 ... latency of 66ms per forward step, while the same model running in W4A16 ... 95ms
– a 30.5% latency improvement." The device (S25U / SM8750-AB HTP) is right.

**Not stated in the source:**
- **Resolution.** §4.4 does not give one. Appendix A.1 (line 1081): "For all approaches we use
  pre-trained models with default resolution 512 × 512." At 512², AE-F32 gives **16×16 = 256 tokens,
  not 1024.** A plausibility check points the same way. 1024 tokens means about 1.2 TFLOP of weight
  GEMM, and G_A8 = 29 ms would need about 42 TOPS sustained, which is near peak. 256 tokens needs about
  10 TOPS, which is plausible. So 01:331-333 / 04:26-27 ("1024 tokens ... exactly the VTCM budget by
  accident") very likely describes an operating point that was not the one measured.
- **CFG, step count, cold vs. thermal state.** Not given.

**The model has more freedom than the corpus lets it have.** Let A16 = G+N = 95 and A8 = aG+bN = 66.
The corpus fixes a=0.5 (GEMM exactly halves) and b=1 (everything else unchanged). In general:

`N_A8 = b(66−95a)/(b−a)`.

| a (GEMM speedup factor) | b | non-GEMM share at A8 |
|---|---|---|
| 0.50 | 1.0 | **56%** (the corpus value) |
| 0.40 | 1.0 | 71% |
| 0.60 | 1.0 | 34% |
| 0.65 | 1.0 | 20% |
| 0.25 (A16W8→A8W4, the "quadratic" scaling in the Hot Chips deck) | 1.0 | 85% |
| 0.50 | 1.2 (A8 adds requant) | **48%** |
| 0.50 | 0.8 (int8 HVX lanes are 2× wider than fp16) | 77% |

Three consequences:

1. **The sign in the caveat is backwards.** 01:322-325 and HANDOFF §8 bullet 1 say: "A8 can require
   *more* requantisation work ... N is **larger** than 37 ms and the argument gets stronger." But
   d(N_A8)/db = −9.25/(b−0.5)² < 0. If A8 adds non-GEMM work, the measured 29 ms saving has to come from
   a *larger* GEMM term, so the derived non-GEMM share goes **down** (b=1.2 gives 31.7 ms, 48%). The
   caveat repeated in HANDOFF is wrong.
2. **a=0.5 is not established.** The Hot Chips deck lists A16W16, A16W8, A8W8, A8W4 and **no A16W4
   mode** (hotchips2023_hexagon_npu.txt:260), so "W4A16" probably runs on the A16W8 datapath. The same
   deck says compute "can scale quadratically vs. bit width ... linear scaling with bit width of each
   operand" (line ~318), which gives a≈0.25 for A16W8→A8W4. Activation DMA halves, but weights are W4
   in both, so memory-bound GEMMs give a>0.5. The plausible range of a is roughly 0.25-0.69, and that
   maps to a **non-GEMM share of about 0-85%**. At a ≥ 0.695 the system has no solution (N<0).
3. **"N" is not "non-GEMM".** N is *precision-invariant time*. It includes the last layer (a GEMM at
   W4A16 in both runs), probably SANA's ReLU-linear-attention activation×activation matmuls (these are
   not "linear layers"), the depthwise conv if it was not quantized with the linears, and weight DMA
   (≈4.4 ms by the corpus's own C1 estimate). Labelling it "HVX + DMA + graph" (01:316) and listing
   "norms, AdaLN modulation, ..." (04:25-26) is unsupported.

**Honest statement.** "From one pair of measurements, the A16→A8 switch saved 29 ms. Under the
simplest model (GEMM halves, nothing else changes), about 56% of the A8 step is precision-invariant.
Plausible alternatives put this anywhere from about 20% to 85%." The "up to 2.3×" headline in 01:320,
04:43 and HANDOFF should be withdrawn until E0. I would also drop "the most aggressive precision the
silicon supports" from the 56% framing.

**Independent datapoint the corpus has but does not use.** Quant.npu (2605.20295.txt:51): "On Hexagon
NPUs, standard W4A8 per-tensor inference is ≈20% faster than W4A16 per-block." That is a different
model and comparison, but it shows the A16→A8 gain is workload-dependent.

---

## S3 (SEVERE, F2). VTCM residency is a soft constraint, and the corpus's own source shows K/V streaming at near-zero stall

**24.0 MiB VERIFIED** (2611.19261.txt:791-793). It is the image K/V of **one layer** of SD3.5-Medium at
1024² in FP16: 2·4096·1536·2 B = 25.17 MB = 24.0 MiB.

**The same paper refutes the cliff reading.** dit.xpu streams K/V that does not fit. It uses double
buffering ("While HMX processes the current query row, UserDMA prefetches K/V missing from the next
row"). It "reduces DRAM reads from 216.4 MB to 51.36 MB and **transfer stalls from 2.11 ms to 0.02
ms**" (lines ~1171-1200). The remaining cost was **repacking** (Fact #2), and fused packing at the QKV
projection's write-out removes it. What dit.xpu shows is that non-residency is an engineering cost, not
a capacity wall.

**Analytic version (my derivation).** In a FlashAttention schedule, a resident Q block of B_q tokens
re-reads K/V S/B_q times. For DMA time vs HMX time the ratio is ≈ b·F / (2·B_q·BW). With FP16 (b=2),
F ≈ 15 TFLOPS (back-computed from 2610.40039's 0.28 ms for SmolVLM2 at S=1024: 4·1024²·64·15 heads
≈ 4 GFLOP) and BW = 68 GB/s, this is ≈220/B_q. With B_q=512 (a 1.5 MiB Q block at D=1536) it is
≈0.4, so attention is compute-bound, and softmax-bound per Fact #1, **at any S.** The required VTCM
grows with D·B_q, not with S.

**What follows.**
- R2 ("Keep S·D under the VTCM budget", 01:422) and the token-budget table (01:110-123) state a
  bandwidth/reuse curve as if it were a capacity cliff. "~1-2k tokens" is not a hard design limit.
- "INT8 activations *double* the token budget — A8 buys you resolution" (01:122-123). Every Hexagon
  attention kernel in the corpus is FP16 (dit.xpu "32 × 32 FP16" tiles; GenieX exp manipulates "FP16
  exponent bits"). The INT8 column describes no measured kernel.
- **I4 contradicts the corpus's own C1.** I4 (08:201-211) concludes "Mobile AR video is
  DRAM-bandwidth-bound on the KV cache." But AR-video diffusion denoises a whole chunk (hundreds to
  thousands of query tokens) several times against the cache. That is M = S_chunk, not M=1. C1
  (08:12-20) makes exactly this point to retract the batching claim. With B_q ≈ 640 tokens/frame,
  attention over the cache is compute-bound by the formula above. The "feasible region" paper rests on
  the wrong regime.
- "The paper's whole contribution is scheduling around this" (01:101) overstates it. dit.xpu's
  contributions are tile-aligned static sparse attention, anchor-step residual compensation and
  NPU+GPU co-execution. Dataflow is one of three.
- The §11 "+50% VTCM ⇒ 1.5× token budget" inherits the same error.
- **What survives:** the residency/reuse statement ("bigger VTCM means fewer reloads and fewer stalls")
  and the vendor corroboration in (b). I1, L2, L3 and I4 lose their hard constraint.

---

## S4 (SEVERE, F4 + F6). P1-M1 is dominated by a mechanism the corpus itself calls deployable, and the fold does not deliver "provably sufficient" static scales

**(a) An internal contradiction makes M1 unnecessary.** 01:177-181 marks per-timestep scales (TaQ-DiT,
TCAQ-DM) as "❌ (needs N scale sets + runtime switch)". But I5 (08:239-247) proposes "Two compiled
graphs, one set of weights, selected by the host" as "directly buildable today". QNN HTP **weight
sharing** across up to 64 graphs in one context binary is a documented feature (Qualcomm KBA-250306025001
"QNN Weight Sharing Feature"; `QNN_HTP_CONTEXT_CONFIG_OPTION_WEIGHT_SHARING_ENABLED`; AI Hub link jobs
pick a graph via `context_enable_graphs`). It is how Genie ships prefill and decode graphs for LLMs.
For a K=4 few-step model that means **4 graphs with shared W4 weights and per-step activation
encodings**, costing nearly no extra memory. M1 instead costs **K full weight sets**. Klein-4B (3.876B
transformer params, verified from local config) at INT4 is 1.94 GB/set: **7.75 GB at K=4, 15.5 GB at
K=8**. SANA-600M is 1.2 GB at K=4 (04:113 is correct) and 2.4 GB at K=8. M1 loses to the corpus's own
I5 mechanism on memory by 4-8×. One thing to check on the bench: whether shared-weight graphs can
carry different activation encodings. I believe so but have not verified it.

**(b) "One static per-tensor scale is provably sufficient" (04:99-101, 01:227-228) is false.** After
the fold, the GEMM input is LN(x). Klein's norms are `nn.LayerNorm(..., elementwise_affine=False)`
(transformer_flux2.py:405, 475, 491). LN normalises each token across channels. It does **not** remove
per-channel outliers in the residual stream, and |LN(x)|_max can reach √D ≈ 55 at D=3072. The
residual stream x is still timestep-dependent. The corpus's own mechanism (01:200-203) says massive
activations "align closely with the residual scaling factors produced by AdaLN", i.e. the **gate** on
the branch output, which then accumulates in x. The fold moves γ off the GEMM input. It does nothing
for x, the residual adds, the FFN hidden state, or the attention operands.

**(c) A full SmoothQuant migration at W4 moves the outlier into the weights.** W·diag(γ(t)) scales
weight columns. If γ has outlier channels (the problem being solved), they become column outliers in
W. Per-output-channel INT4 handles column outliers worst. SmoothQuant migrates *partially* (α≈0.5) for
exactly this reason. "This is exactly the SmoothQuant per-input-channel identity" (01:225) skips its
key caveat.

**(d) Where the fold is valid or invalid, by architecture:**
- *FLUX.2-Klein (VERIFIED in source).* Modulation is **shared across all blocks** of each stream
  (transformer_flux2.py:734-739: "double stream and single stream blocks share modulation parameters").
  The fold is algebraically valid for to_qkv / to_qkv_mlp_proj / ff.linear_in (inputs are
  `(1+scale)*LN+shift`), and the gate folds into the to_out / linear_out output rows. QK-RMSNorm sits
  *after* the projection, so it does not block the fold. But removing all modulation means **every**
  linear in every block becomes per-step. The **top-K-layer mitigation collapses**: ‖γ(t)−γ(t̄)‖ is
  *identical* for all 20 single blocks because they share one γ. The proposed criterion (04:116)
  cannot rank them.
- *The "rank-r per-step delta" mitigation is wrong mathematically* (04:111). W·diag(γ_k) − W·diag(γ̄)
  = W·diag(δ_k) has the rank of W whenever δ_k has no zeros. It is low-rank only if δ is sparse, which
  would make it a column-sparse delta, not a low-rank one.
- *SDXL has no AdaLN* (UNet ResBlocks add a time-embedding bias before GroupNorm→SiLU→conv; its
  transformer blocks use plain LayerNorm). P1's causal chain (01:205-211) and M1 do not apply to SDXL
  or SDXL-Lightning, but 04:118-124 lists both as E1/M1 targets.
- *Convolutional consumers with zero padding.* Folding β into a following conv's bias is wrong at
  borders, the known padding caveat of BN folding. This applies to UNet-style and Mix-FFN-style
  layouts if modulation precedes a padded conv.

**(e) The "secondary prize" is negligible.** "Removing modulation also deletes HVX work, and HVX work
is 56% of the step" (04:68-69). In SANA-600M modulation is about 6 elementwise ops per S·D per block:
6·256·1152·28 ≈ 50 M ops. At HVX's 619 GOPS (2610.40039.txt:1554) that is ≈0.08 ms of a 66 ms step
(0.1%), or ≈0.3 ms at 1024 tokens. Even unfused, with each op a DDR round trip, it is a few percent.
The t-MLP and embedding run once per step on a [1,D] vector. **The fold has essentially no latency
prize.** It is purely a quantisation argument, and (a)-(c) weaken that.

**(f) Prior art near the fold.**
- **HTG (2503.06930, in the corpus!)** §4.3 "Re-parameterization": it merges the per-group shift and the
  per-channel scale into "the preceding AdaLN module", giving `γ̂=γ/s` and `β̂_G(t)=(β−z_G(t))/s`, and
  rescales W to diag(s)W, on attn.qkv, mlp.fc1 and o_proj. The corpus table (01:180) marks HTG "⚠️ only
  if you compile one graph per cluster". **That mischaracterises it.** HTG's per-group terms are
  absorbed into β̂, which the AdaLN MLP already computes at runtime from t, so no graph switching is
  needed ("does not introduce additional bit-operation"). HTG is the reverse direction (absorbing into
  AdaLN, not W), but it is a published reparameterisation across the exact AdaLN→linear boundary P1
  claims nobody has touched.
- PTQ4DiT (arXiv 2405.16005) "Salience Balancing Matrices ... offline absorb ... into adjacent layers"
  (search result; I did not re-read the full text).
- BN-folding into adjacent conv weights (Jacob et al., integer-only inference, CVPR 2018) and
  norm-scale-into-next-linear folding (QuaRot/SliceGPT-style LLM pipelines) are the general identity.
- The fold is also just **constant folding**. Export a fixed-t graph and γ(t)/β(t) become constants.
  Mul-by-constant-then-MatMul fusion is a standard graph-optimiser pattern. I did not confirm that
  AIMET or QNN performs this specific fusion, so this needs checking before filing patent claim A.
- **Residual novelty:** "per-conditioning-value folded weight sets as a claim element" survives only
  narrowly, and (a) shows it is the worse engineering choice.

**(g) I2's evidence is misattributed** (08:162-167). The "median ~10 → ~3" quote is HTG's
(2503.06930.txt:200-203) **"910th channel for the 27th block's mlp.fc1 layer of DiT-XL/2"**. That is a
post-modulation FFN input, not the output head. I2's "prediction magnitude scales with noise level"
premise also fails for flow-matching velocity targets (SANA, FLUX, SD3: v = ε − x₀ has roughly constant
scale over t). FraQAT does give a reason for the last layer: "a good compromise to preserve quality,
while not impacting latency" (2510.14823.txt:889). Keeping the last layer at higher precision is
standard quantisation practice, so it is not a "published, unexplained failure".

---

## S5 (MAJOR, F3). The "6-7× per FLOP" figure is a component-latency ratio, and the H100 "≈1" comparison is false

**VERIFIED** (2610.40039.txt:1546-1550): "For an input of 1024 tokens, softmax on HVX takes 1.87 ms out
of the 2.76 ms kernel latency, compared with only 0.28 ms for matrix computation on HMX". This is
**text prefill (causal) of SmolVLM2-500M (head_dim 64), FP16, GenieX's FA kernel, v79.**

- 1.87/0.28 = 6.7 compares *softmax time* with *QKᵀ/PV time*. These are different operation counts:
  33 ops/score versus 4·d = 256 FLOPs/score at d=64. Per operation, softmax is about 52× an HMX FLOP.
  The quantity the corpus wants ("a FLOP spent inside attention vs a FLOP in a weight GEMM") is total
  kernel time over HMX-only time for the *same* attention FLOPs: **2.76/0.28 ≈ 9.9×** at d=64. That
  also assumes HMX inside the FA kernel runs at weight-GEMM efficiency, which is unverified.
- **It depends on d.** Softmax cost ∝ S²·H, matmul cost ∝ S²·H·d. At d=128 (Klein/FLUX, verified
  `attention_head_dim: 128`) the softmax:matmul ratio halves to about 3.3, and the total-per-FLOP
  penalty is about 4.4-6.5× depending on how pack/epilogue scale. The headline lands near 6-7 for d=128
  by coincidence, not by derivation.
- **SANA has no softmax.** Fact #1 says nothing about the SANA 66 ms baseline. The §11 line "a 4×
  faster softmax unit turns 56% into ~24%" (01:466-468) applies a softmax speedup to a model with no
  softmax. (37/4 = 9.25 → 9.25/38.25 = 24% is correct arithmetic, but the premise is wrong.)
- **H100 "ratio ≈1" (01:60) is false.** FlashAttention-3 (arXiv 2407.08608, Shah et al.): H100 SXM5 has
  "989 TFLOPS of FP16 matrix multiply, but only 3.9 TFLOPS ... for special functions", and at head dim
  128 "exponential can take 50% of the time compared to matmul". FA-3 reaches about 75% of peak. The
  NPU penalty is worse in degree, not different in kind.
- **A design lever the corpus misses:** a larger head_dim at fixed D halves softmax per attention FLOP.
  That is more direct than R3's "wider/shallower".
- Minor: Finding #3 (01:87-90) compares *NPU-vs-GPU speedup ratios* across different models (GDN in
  Qwen3.5 vs full attention elsewhere). "GDN ran slower on Hexagon than full attention did" is not what
  was measured.

**What survives:** softmax on HVX is compute-bound (85% of the 619 GOPS roof, VERIFIED), lacks native
exp (20/33 ops, VERIFIED), and attention costs several times its FLOP share on Hexagon. Say "≈5-10×,
head-dim- and kernel-dependent".

---

## S6 (MAJOR, F6). The "compile-time adaptivity" thesis is standard engineering presented as a finding

- "Nobody has applied it to generative models" (08:65-67) is false. On-device LLMs are generative
  models, and they ship multiple static graphs with shared weights (prefill AR-N plus decode AR-1)
  selected host-side. Every on-device diffusion pipeline already runs the denoising loop, scheduler and
  CFG combination on the host between graph calls (the AI Hub SD pipelines do this).
- "No dynamic shapes" is stronger than QNN. The QNN API exposes
  `QNN_PROPERTY_TENSOR_SUPPORT_DYNAMIC_DIMENSIONS` (dims treated as max, actual shape supplied at run
  time), with **per-op** HTP support (the HtpOpDefSupplement lists e.g. Argmax as width-only).
  Restricted, but not absent.
- The epigraph tagged `[MEASURED]` (08:49-50) is a *quote* from a detection paper (SeaSkip), not a
  measurement.
- I6 (08:258-286): "All of it is undeployable on a static NPU graph". Best-of-N with a separately
  compiled verifier and a host loop is directly deployable, and the corpus's own "mechanism" is exactly
  that. What remains is a latency-budget allocation study, which is fine but is engineering, not a thesis.
- **What survives:** activation *encodings* really are compile-time static. That is the one hard
  constraint, and (S4a) shows that weight sharing already re-expresses it cheaply.

---

## S7 (MAJOR, F9). The P5/P6 central hypothesis is contradicted by the corpus's own anchor, and the [GAP] is partly taken

- 03_prior_art_paradigms.md:71-72: "W4A8 is near-lossless for masked discrete generation and
  **catastrophic for continuous diffusion** at the same bit-width." FraQAT, the corpus's own anchor,
  ran continuous SANA at **W4A8 static on HTP** and reports on-device images that "resemble the original
  model and its GPU version" (2510.14823.txt:891-894). That is not catastrophic.
- **Prior art:** Ding, Cao, Cao, Chen, "Dissecting Bit-Level Scaling Laws in Quantizing Vision
  Generative Models", arXiv 2501.06218. It finds "language-style models consistently outperform
  diffusion-style models across various quantization settings" and attributes this to the discrete
  representation. This anticipates the direction of the hypothesis. I could not confirm from the
  abstract whether it covers *masked* generators or activation quantisation. The residue is "masked,
  static-A8, on a real NPU". So 03:63-64 "Its quantisation behaviour has **never been studied**" needs
  narrowing.
- **MASQ (2605.23226) does NOT void the gap.** Its "masked diffusion" is region-masked *continuous*
  diffusion (inpainting-style) with MXINT8/4/2 per spatial stage, on a custom accelerator. Also, the
  corpus does not cite MASQ anywhere (grep finds 0 hits), contrary to the brief.
- **Mechanism counter-arguments:** MaskGIT-style samplers *sample* tokens and commit by confidence
  ranking. Quantisation noise perturbs *which* tokens are committed, and commitment is irreversible
  ("argmax-only tolerance" ignores the ranking). Margins are smallest exactly at uncertain positions,
  which are the ones committed late.
- **Normalizing flows (03:52, 04:292).** STARFlow samples with the inverse only ("x = fθ⁻¹(z)",
  2506.06276.txt:112; AR inverse at inference, line 218). Deployment never needs a forward/inverse
  round trip, so "invertibility is numerically fragile" is the wrong mechanism. The real NPU problems
  are the token-sequential AR inverse (M=1 HMX tiles, the corpus's own C1 regime) and errors compounding
  through stacked exp(σ) affine inverses. The conclusion "very low fit" may hold, for different reasons.

---

## S8 (MODERATE, F7-F8). Teardowns and decoder claims

- **EdgeDiT (2603.28405), checked line by line.** 16.23 FID at **CFG=4** (Table 1) ✓; 400K checkpoint ✓;
  sFID 11.06→13.97/14.96, IS 80.91→75.72/78, precision 0.93→0.92/0.91, recall 0.26→0.24/0.25, all
  regress ✓; no quantisation ✓. **Unfair part:** "FID 16.23 against the real 2.27" (HANDOFF §7). DiT-XL/2's
  2.27 is at cfg=1.5. FID at cfg=4 is inflated for *any* checkpoint, so that comparison would embarrass
  the user in review. Also, EdgeDiT *improves* FID (16.23→12.3). **1.65× is the iPhone number**
  (118.56→70.86 ms). On the Samsung S25 Ultra it is 129.00→86.13 ms = **1.50×** at 256². FLOPs at 256²
  are −39% (237.34→143.96), not −46% (that is the 512² figure).
- **Neodragon "had to retreat to W8A16 to keep quality" (01:21, 01:187-196).** The paper (2511.06055.txt:2628-2630)
  simply says "W8A16 quantization scheme is used for all but QuickSRNet", with AIMET **PTQ**. It reports
  no A8 attempt and no QAT. "Both are architecture problems, not calibration problems" (01:195-196) does
  not follow from a PTQ-only pipeline, and FraQAT shows QAT reaches static A8. The SQNR values 29/22/24 dB
  and "compounds quickly" are VERIFIED. 22 dB ≈ 7.9% amplitude error is correct.
- **Decoder share (01:369-375).** SD1.5 needs CFG, i.e. 2 UNet invocations per step. At 4 steps:
  392/(8·255+392) = **16%** and 234/(8·116+234) = **20%**, not 28-34%. (Not an issue if AI Hub's UNet
  call is batch-2; check the model card's input shape.)
- **I8 receptive field.** My count for the SD/SDXL VAE decoder, from its convs alone (11 convs at
  latent res, then 7 per upsampled stage): ≈ 22·8 + 7·2·4 + 7·2·2 + 8·2 ≈ **277 px diameter (≈140 px
  halo)**. So "hundreds of pixels" ✓. But that understates it: the decoder mid-block has
  **self-attention** and every stage has **GroupNorm**, so its dependency range is *global*. That is
  why A1111's "Tiled VAE" (multidiffusion-upscaler) has to synchronise GroupNorm statistics across tiles,
  and why diffusers `enable_tiling()` blends overlaps. DC-AE's deeper stages also use EfficientViT
  (linear-attention) blocks per its design (from memory, not re-read here).
- **Patent claim C.** "Tile boundaries selected so the receptive-field halo fits the on-chip buffer" is
  the core idea of fused-layer CNN accelerators (Alwani et al., "Fused-Layer CNN Accelerators", MICRO
  2016) and of shipped VAE tiling. Only the "distil to bound the RF" limitation could survive.
- **P8.** 6 MiB × 2 params/B at INT4 = 12.6 M params ✓. Its premise ("weight traffic DRAM→VTCM, a term
  GPUs don't have") is undercut by the corpus's own C1: weight DMA is about 4.4 ms of 66 ms (≈7%). GPUs
  also stream weights from HBM every step. P8 is dead on arrival by the corpus's own numbers.
- **P3/R3.** Directionally correct: attention/GEMM FLOP ratio = S/(6D) ≈ 0.15 at S=1024, D=1152, and it
  falls with width at iso-FLOP. But it ignores head_dim (S5) and is irrelevant to softmax-free SANA.
- **R7 / GDN → SANA.** GDN's 3.8% HMX comes from a *chunked delta-rule recurrence* that transposes
  activations every chunk. SANA's non-causal ReLU linear attention is two plain GEMMs (KᵀV is d×d, then
  Q·(KᵀV)) with no recurrence. The negative result does not generalise. The corpus's own 01:334-336 half
  concedes this, which conflicts with R7's blanket wording.

---

## S9 (MINOR, F10)
- **I5 "Weight quantisation is independent of activation precision"** (08:241). This is false for the
  data-aware rounding the user actually runs. AIMET AdaRound minimises ‖WX−ŴX‖ over calibration
  activations (and optionally quantised inputs), and QAT weights are trained against a specific
  activation precision (FraQAT). A shared weight set across A16/A8 phases is feasible but suboptimal for
  at least one phase. The deployment mechanism (weight-sharing graphs) is shipped practice, so the
  novelty is thin.
- **P7.** 2609.16085 already shows the effect: INT8 outputs agree 1000/1000 only when targets share
  integer kernels, and 958-965/1000 otherwise (VERIFIED in the corpus summary). "Same model, two NPUs,
  different image" is the expected consequence. It is publishable only as a careful measurement with a
  fix.
- **L3 / I4 / L2** inherit S3's soft-constraint problem. After ToPi/KV-Edit/OminiControl2/BFL-kv, what
  is left of L3 is the "prune to a VTCM budget" stopping criterion, and S3 weakens that too.

---

## What survived my scrutiny (corpus is RIGHT)
- FraQAT 66/95 ms, 30.5%, last layer W4A16, S25U SM8750-AB, 100-sample 3σ static calibration: all
  verbatim ✓. The G=58 / N=37 arithmetic is internally correct *under its stated assumptions*.
- dit.xpu: 8 MiB TCM, 1 MiB L2, HMX operands staged in VTCM, and 24.0 MiB/layer SD3.5-M image K/V at
  1024² FP16 ✓ (re-derived exactly).
- 2610.40039: 1.87/2.76/0.28 ms at S=1024; 67.9→71.0% softmax share; 526.6 GOPS = 85% of the 619 GOPS
  roof; 20 of 33 ops for exp; HMX auto-transposes its 2nd operand; GDN HMX at 3.8-3.9% ✓.
- Quant.npu: "at least 7 vector instruction cycles" tree reduction; R1/R2 fusable, R3/R4 online ✓.
- Neodragon Table 9 (W8A16 PTQ everywhere, 29/22/24 dB, "compounds quickly") ✓. SnapGen 17%/24% ✓.
  SnapGen++ decoder 120 ms vs 360 ms ✓.
- I1 cache sizes for Klein-4B (629 MB/1.26 GB, 9.3 ms) are correct arithmetic. S_ref = 4096 is right
  for klein-9b-kv. The BFL speedup table is copied correctly.
- The P1 memory figure (600M × 0.5 B × 4 = 1.2 GB) is correct, and the corpus already flags the blow-up
  as mandatory to mitigate.
- The fold identity holds algebraically for FLUX.2-Klein's modulated linears and gate-folding (QK-norm is
  post-projection, all linears bias-free so W·β becomes a new bias). The problems are memory, stationarity
  and novelty, not the algebra.
- The §11 strategic-risk reading and vendor corroboration (a)-(c) are fair.
- The C1 retraction (M=S fills HMX tiles) is correct. Applied consistently, it actually kills I4's
  bandwidth-bound claim (S3).
- The "obvious idea is taken within ~6 months" lesson holds, and S4(f) and S7 are two more cases of it.
