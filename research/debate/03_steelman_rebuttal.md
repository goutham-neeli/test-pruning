# STEELMAN: round 2 rebuttal

Tags: **[VERIFIED]** means I read it this round in papers/*.txt, the corpus, or a primary page I fetched. **[DERIVED-ME]** means my own arithmetic, shown. **[UNVERIFIED]** means not confirmed.

Bottom line. The red team's opening is accurate on almost everything I checked. Its two strongest hits, the reversed caveat sign and the rank-r delta, are both correct, and I concede them. The places where it overreaches are minor: two table cells, the "≈0–85%" lower bound, "M1 = K full weight sets", "the H100 ≈1 is false", and "the fold has zero latency prize". None of them rescues a pillar. On the shared points we agree: I1 as written is dead, R2 is not a capacity law, the 56% is unidentified, and M1 is dominated. **The programme that survives is a measured cost-model paper plus a narrower stationarity paper. Everything else becomes a section, a paragraph, or nothing.**

---

## 1. Concessions, item by item, with the corrected claim

| # | Red-team point | Checked | Corrected claim |
|---|---|---|---|
| C1 | **The caveat sign is backwards** (S2.1) | **Correct** [DERIVED-ME]. With a = 0.5: N_A16 = 18.5/(b−0.5) and N_A8 = 18.5·b/(b−0.5). At b = 1.2 that gives N_A16 = 26.4 and N_A8 = 31.7 ms (48%). Both are *below* 37, and dN_A8/db < 0. The corpus text is at 01:322-325 and HANDOFF:228-229, both [VERIFIED]. | "If A8 adds requant work, the derived invariant share *falls*. If int8 HVX lanes are faster, it *rises*." The HANDOFF bullet must be rewritten, not just softened. |
| C2 | **The rank-r per-step delta is wrong maths** (S4d) | **Correct.** W·diag(δ_k) has the rank of W restricted to supp(δ_k), which is generically full. A low-rank *approximation* exists, but nothing makes it good. | Replace it with my column-sparse delta: W·diag(γ̄) + W[:,S]·diag(δ_k[S]). The red team independently names the same fix ("a column-sparse delta"), so the corrected mitigation now has two-agent support. Whether it works depends on δ being channel-concentrated, which is measurable in seconds (my F4 expt a). |
| C3 | **My r-interval (45–71%) is too narrow** | **Mostly correct.** The Hot Chips deck lists no A16W4 mode (hotchips:260 [VERIFIED]), so W4A16 plausibly runs on the A16W8 datapath. The deck's "can scale quadratically vs. bit width … linear scaling with bit width of each operand" (hotchips:316-318 [VERIFIED]) then implies a ≈ 0.25 (r ≈ 4, 85%) for compute-bound GEMMs. Memory- or overhead-bound GEMMs push a above 0.5. | Honest range: **~20–85%**, with r unidentified from one pair. The vendor's own scaling statement favours the *upper* half for compute-bound GEMMs. Withdraw the "56%" point estimate and "up to 2.3×" until E0. |
| C4 | **"N" is not "non-GEMM"** (S2.3): it includes the A16 last layer, SANA's act×act linear-attention matmuls (not "linear layers", so plausibly not at A8), and weight DMA | **Correct.** This is why my opening relabelled N as "precision-invariant". | The term is "precision-invariant time", never "HVX" or "non-GEMM". Part of it is GEMM. |
| C5 | **The I1 recompute side is ~10⁴× more FLOPs; caching wins by ~80–100×** | **Correct, and the 9B config is now [VERIFIED].** BFL `flux2/src/flux2/model.py` Klein9BParams: hidden_size 4096, num_heads 32, depth 8, depth_single_blocks 24, mlp_ratio 3.0. `forward_kv_extract` stores k_ref/v_ref in both DoubleStreamBlock and SingleStreamBlock. Re-derived [DERIVED-ME]: 13D² per block-stream (4D² attn + 6D²+3D² SwiGLU), 8·26D² + 24·13D² = 520D² = 8.72 B ✓. Per-ref INT8 KV = 2·4096·4096·32 B = 1.07 GB and 15.8 ms at 68 GB/s ✓. Recompute = 2·416D²·4096 = 57 TFLOP ✓. | I1 is dead as a bandwidth claim. The survivor is I1′: a DRAM-capacity note plus a lever-transfer profile with the *corrected* sign prediction (section 4). |
| C6 | **The BFL-table misreading** (the saved work is set by the reference size; the *fraction* rises as output shrinks) | **Correct.** | The NPU should show the same trend as the GPU. My opening predicted that already. |
| C7 | **The I2 evidence is misattributed** (S4g) | **Correct** [VERIFIED 2503.06930:200-203]: "910th channel for the 27th block's mlp.fc1 layer of DiT-XL/2". That is a post-modulation FFN input, not the output head. Corpus 08:164 presents it as head evidence. | The quote supports timestep drift at *modulated linear inputs* (the M1/per-step-encoding case), not I2. |
| C8 | **I2's premise fails for flow matching** (v = ε − x₀ has roughly t-invariant scale) | **Correct in expectation** (E‖v‖² = E‖ε‖² + E‖x₀‖² when ε and x₀ are independent). The same holds for ε-prediction. | I2's "prediction magnitude scales with noise" premise is false for the target models. What survives is narrower (section 4). |
| C9 | **FraQAT's A16 last layer is not "unexplained"**: it says "a good compromise to preserve quality, while not impacting latency" (2510.14823:889 [VERIFIED]), and first/last-layer high precision is standard practice | **Correct.** | Drop "published, unexplained failure". The head is a *hypothesis* site, not evidence. |
| C10 | **SDXL has no AdaLN** | **Correct** for the SD/SDXL UNet (additive time-embedding bias in ResBlocks, plain LayerNorm in its transformer blocks). | M1/E1 targets are DiT/MMDiT only (SANA, SD3.5, FLUX.2, Klein). Remove SDXL and SDXL-Lightning from 04:118-124. |
| C11 | **Fold-into-conv padding caveat** | **Correct.** This is the standard BN-folding border issue. | Add it to the invalid-cases list next to my per-token-timestep, guidance-embedded and continuous-schedule cases. |
| C12 | **The fold is constant folding**: export a fixed-t graph and γ(t) becomes a constant | **Correct in substance.** [UNVERIFIED] whether the QNN/AIMET optimiser actually fuses Mul-const into MatMul weights. | This *strengthens* the anti-novelty case against patent claim A. It also has a practical corollary, given in section 3. |
| C13 | **HTG mischaracterised in 01:180** (its per-group terms are absorbed into β̂, which AdaLN already computes at runtime, so no graph switching is needed) | **Correct.** My opening cited HTG §4.3 as the anti-novelty threat but missed that it also makes the "⚠️" verdict wrong. | Mark HTG ✅ deployable on a single static graph. It is the strongest prior art against M1 and claim A. |
| C14 | **The MASQ name collision, plus the fact that the corpus doesn't cite MASQ** | **Correct.** `grep -rl "MASQ\|2605.23226"` over the corpus returns **0 hits** [VERIFIED]. The brief was wrong that the corpus cites it. | No action in the corpus. The gap is not voided by MASQ. |
| C15 | **2501.06218 anticipates the P5/P6 direction** | **Citation exists** [VERIFIED, arXiv abs page]: Ding, Cao, Cao, Chen, "Dissecting Bit-Level Scaling Laws in Quantizing Vision Generative Models". Language-style models outperform diffusion-style models across quantization settings, attributed to the discrete representation. The abstract does not say whether it covers masked generators or activation quantization; the red team flagged this honestly. | The [GAP] "never been studied" (03:63) must narrow to: **masked-discrete under static A8 on a real integer NPU, with tail-failure analysis.** |
| C16 | **The "W4A8 catastrophic for continuous diffusion" hypothesis (03:71-72) is contradicted by FraQAT** | **Correct as written.** FraQAT ran SANA at W4A8 static on HTP with "high quality pictures" (2510.14823:891-893). Partial defence: that needed QAT and an A16 head. | Restate as "*under PTQ* at matched bit-width", or as a tail-failure claim. "Catastrophic" goes. |
| C17 | **Neodragon "had to retreat to W8A16"** (01:21) | **Correct** [VERIFIED 2511.06055:2626-2627]: "We use AIMET … to perform Post Training Quantization (PTQ). W8A16 quantization scheme is used for all but QuickSRNet." Nothing says an A8 attempt failed. | "Neodragon shipped W8A16 with PTQ". Delete "retreat" and "architecture problems, not calibration problems". I missed this one. |
| C18 | **SeaSkip epigraph tagged [MEASURED] is a quote**; LLM prefill/decode graph sets *are* generative-model adaptivity | **Correct.** | F6 becomes a framing paragraph (section 4). |
| C19 | **I5 independence claim**, **P7 expected**, **P8 premise undercut by C1 (weight DMA ~7%)**, **I4 contradicts C1** | Same verdicts as my opening. | Shared. |
| C20 | **"INT8 column of the token table describes no measured kernel"** | I did not re-check every kernel, but dit.xpu (32×32 FP16 tiles) and GenieX (FP16 exponent manipulation) are FP16. | Drop "A8 buys you resolution" (01:122-123). |

---

## 2. Refutations and corrections of the red team

| # | Red-team claim | Verdict | Evidence |
|---|---|---|---|
| R1 | S2 table rows "a = 0.5, b = 0.8 → 77%" and "a = 0.65 → 20%" | **Small arithmetic slips.** | [DERIVED-ME] b = 0.8: 18.5·0.8/0.3 = 49.3 ms → **75%**. a = 0.65: (66−61.75)/0.35 = 12.1 ms → **18%**. The other rows (56, 71, 34, 85, 48) check out, as does the no-solution bound a ≥ 66/95 = 0.695. |
| R2 | "a ∈ 0.25–0.69 maps to a non-GEMM share of ~0–85%" vs "~20–85%" in its own honest statement | **Internally inconsistent; the low end is implausible.** | a → 0.69 means halving activation bits buys the weight GEMMs only 1.45× while activation DMA halves and the vendor claims per-operand linear scaling. That is possible only if the GEMMs are overhead-bound, and then the "invariant" time is still not FLOP-bound GEMM work, which is my overhead hypothesis. Use **~20–85%, upper half favoured.** |
| R3 | S4a "M1 costs K full weight sets: 7.75 GB at K=4, 15.5 GB at K=8" for Klein-4B | **Overstated by ~30%, conclusion unchanged.** | Only linears consuming modulated inputs need per-step copies (~69% of transformer weights: single-block to_qkv_mlp_proj 84.9 M of 122.6 M; double block 9D² of 13D² per stream). Gates can stay as runtime ops. [DERIVED-ME] **K=4: 5.95 GB, K=8: 11.3 GB**. The red team's figures are correct only if gates are also folded into to_out. Both are far worse than the ~1× of per-step graphs. |
| R4 | S4e "the fold has essentially no latency prize (≈0.08 ms, 0.1%)" | **Arithmetic correct; the conclusion is slightly too strong.** | 6·256·1152·28 = 49.5 M ops ÷ 619 GOPS = 0.08 ms ✓. That counts arithmetic only. My F1 analysis suggests the precision-invariant term is dominated by **per-op fixed cost** (dispatch, layout, HMX↔HVX sync), not HVX arithmetic. At ~168 modulation ops per SANA step, the prize is **bounded by op count, plausibly 1–5%** [HYP], which the red team's own "few percent unfused" concedes. Either way, **no headline latency prize**. I accept that M1 is a quantisation argument only. |
| R5 | S5 "H100 ratio ≈1 is false" | **Half right.** | FA-3 (arXiv 2407.08608, Shah, Bikshandi, Zhang, Thakkar, Ramani, Dao) [VERIFIED, HTML]: "989 TFLOPS of FP16 matmul but only 3.9 TFLOPS of special functions", and "exponential can take 50% of the cycle compared to matmul". But FA-3 also reports reaching 740 TFLOPS (75% utilisation) by overlapping softmax under matmul. As a statement about *delivered* per-FLOP cost, "≈1–1.3×" on H100 is defensible. As a *hardware* statement it is wrong. Correct wording: "the H100 hides its 250× exp deficit under asynchronous matmul; Hexagon does not hide it (softmax is 68–71% of the FA kernel)". The red team's "worse in degree, not kind" is fine. |
| R6 | S5 "penalty ≈5–10×, head-dim and kernel dependent" as the architecture number | **Wrong denominator for architecture work.** | 2.76/0.28 ≈ 9.9× compares a whole FA kernel with *HMX-only* time inside it. Architecture trade-offs compare attention time with *delivered weight-GEMM time*, overheads included. The model-level ratio from dit.xpu's attention shares (32/60/86% at 512²/1024²/2048², [VERIFIED] lines 219-221) against my FLOP count is **2.5–3.4×, stable over 16× tokens**. Both numbers are legitimate. P3/R3 should use the model-level number, and Fact #1 should quote both with denominators. |
| R7 | S3 "attention is compute-bound at any S" | **Agree, with one refinement.** | Its ratio 220/B_q uses the HMX-only rate (~14.4 TFLOPS; 4·1024²·64·15 = 4.03 GFLOP / 0.28 ms ✓). Measured against total kernel time (softmax-bound), DMA is ≈4% of the kernel at B_q = 512, which matches my "<10% of DRAM BW". The stock-QNN policy question stays open (section 3 of my opening: naive loading costs ~40% of the kernel in dit.xpu Table 2). |
| R8 | S8 "Patent claim C anticipated by Alwani et al., Fused-Layer CNN Accelerators, MICRO 2016" | **Citation exists and is on point** [VERIFIED by search: Alwani, Chen, Ferdman, Milder, Stony Brook, MICRO-49, Taipei, Oct 2016]. It fuses conv layers so intermediates stay on-chip; with 362 KB on-chip, feature-map traffic falls 95% (77 MB → 3.6 MB per image). | It anticipates the "halo fits the on-chip buffer" element. A related patent, US10726330B2, "System, method, and accelerator to process convolutional neural network layers", surfaced in the same search; I did not read it, so treat its relevance as [UNVERIFIED]. It must be checked before filing anything. |
| R9 | S7 "FraQAT contradicts the catastrophic claim" | **Correct, with a caveat it omitted.** | FraQAT needed QAT plus an A16 head. The PTQ version of the hypothesis is not refuted by FraQAT. |
| R10 | Everything else (Klein9BParams, S_ref = 4096, 24.0 MiB, dit.xpu 0.02 ms stall, EdgeDiT numbers, P7 958–965/1000) | **Verified accurate.** | EdgeDiT: the table (2603.28405:527-537) gives iPhone 118.56→70.86 = 1.67× and Samsung 129.00→86.13 = 1.50×. The text (386-387) says 1.65× Samsung and 1.45× iPhone. **The paper's text swaps or misstates its own table.** The corpus's 1.65× (HANDOFF:93, 02:17) inherits the paper's text. Quote the table. |

---

## 3. Resolving the disagreements

### 3a. P1-M1 vs per-graph activation encodings via QNN weight sharing
- **We agree** that M1 is memory-dominated by K graphs with shared weights. The weight-sharing feature is real: Qualcomm KBA-250306025001 "QNN Weight Sharing Feature", up to 64 graphs per context binary, Linux host only, off by default (HTP option). AI Hub link docs say [VERIFIED, fetched]: *"Weights are shared automatically based on name and content. Partial or no weight sharing is also possible."*
- **Still unverified by both of us:** whether graphs may carry *different activation encodings* over shared weights. Neither doc says so. The "name and content" rule is about weights. Activation encodings are per-graph tensor metadata, so different activation encodings should not break sharing. [UNVERIFIED, high prior.] **Ten-minute test:** link two graphs with identical weights but different activation encodings and check that the binary is ≈1× size and the second graph's outputs match its own encodings.
- **New consequence, which nobody stated.** By the same "content" rule, anything that changes the *weights* per step breaks sharing:
  - (i) the M1 fold itself;
  - (ii) the output-side gate fold into per-channel weight scales (my opening's speculative item: kill it);
  - (iii) **automatic constant folding of γ(t) into the MatMul by the converter (C12).** If the converter fuses Mul-const into MatMul for fixed-t graphs, per-step graphs silently lose weight sharing.
  The practical recipe is therefore: per-step graphs with γ(t)/β(t) as **graph inputs or non-foldable constants**, and per-step activation encodings. That is an engineering finding worth a paragraph.
- **Resolution:** M1 is **demoted to an ablation**. The deployable baseline is per-step graphs plus per-step activation encodings, which is TFMQ-DM / TaQ-DiT style calibration made deployable. Section 6 of 01 must flip the ❌ verdicts for few-step models, pending the test. M1's only possible edge is removing *within-step* γ-driven channel spread, and that moves the spread into W's input columns (SmoothQuant α = 1), which is bad at W4. **The sparse-channel delta is the only M1 variant compatible with weight sharing** (shared base W, small per-step side GEMM).

### 3b. The 56% figure
- **Joint position:** one equation cannot identify the split. The honest range is ~20–85%. The vendor's quadratic-scaling statement makes the upper half more plausible for compute-bound GEMMs. The caveat sign is reversed (C1).
- Quant.npu's "≈20% faster W4A8 per-tensor vs W4A16 per-block" (2605.20295:51) is a confounded second point (different granularity) and should not be combined.
- **What does not change:** the qualitative claim "a large share of the deployed A8 step is invariant to activation precision, so further precision steps give diminishing returns". That holds for any a ≤ 0.6, and it is precision-invariant in the sense of brief item (a).
- **Wording:** "Under the simplest model about 56% is precision-invariant; plausible alternatives give 20–85%; E0 measures it." Delete "2.3×" from headlines.

### 3c. Is FraQAT at 256 tokens?
- **Agreed, high confidence (~90%), not certain.** The evidence:
  - §4.1 "In all cases during training and evaluation, we generate 512 × 512 images" (line 664, my opening).
  - §4.4 says the procedure "does not change".
  - App. A.1 (line 1081 [VERIFIED]) says baselines use "default resolution 512 × 512". That line concerns baselines, so it is weaker.
  - The red team's throughput check is consistent: 0.6 B × 2 × 1024 = 1.2 TFLOP would need ~42 TOPS sustained for G = 29 ms, while 256 tokens needs ~10 TOPS.
- §4.4 states no resolution. **The corpus's "1024 tokens, exactly the VTCM budget by accident" (01:331-333, 04:26-27) must go.**

### 3d. Decoder share with CFG
- **Agreed arithmetic:** with two UNet calls per step at 4 steps, 392/(8·255 + 392) = 16%. Without CFG (or if AI Hub's UNet call is batch-2), 392/(4·255 + 392) = 28%.
- **Unresolved:** the batch shape. The current HF model card (qualcomm/Stable-Diffusion-v1.5) gives no input batch or CFG detail [VERIFIED, fetched]. It now lists different numbers (8 Elite Gen 5, w8a16: text encoder 1.568 ms, UNet 46.364 ms, VAE 79.242 ms), so the corpus's 11.371 / 255.354 / 392.074 come from an older device or card.
- **New numbers:** 79/(4·46 + 79) = **30%** CFG-free, and 79/(8·46 + 79) = **18%** with two-call CFG.
- **Resolution:** the decoder-share argument is stated **for CFG-free few-step models only**. That covers distilled Klein (guidance_embeds False), SDXL-Lightning/Turbo-style, and SnapGen-style models, which are the user's real targets, so the argument survives there. Use 16–18% for CFG models. Pin the device and date of every AI Hub figure.

---

## 4. Salvage: the narrowest surviving claim for each damaged idea

| Idea | Surviving claim | Size |
|---|---|---|
| **F1 / Amdahl** | "A large, unidentified (20–85%) share of the deployed A8W4 SANA step is invariant to activation precision. At small S it is probably per-op overhead, so the lever is op count and graph structure." Plus E0′: a per-op profile at A8 and A16, at 512² and 1024². | **Section** of the cost-model paper |
| **F2 / VTCM budget, R2** | "Above VTCM size, a *naive* K/V loading policy costs ~40% of the attention kernel (dit.xpu Table 2). Whether stock QNN does this is one microbenchmark away." Keep S small because attention costs ~3× per FLOP, not because K/V must fit. | **Paragraph** plus one microbenchmark (S-sweep) |
| **F3 / attention ratio** | "Model-level 2.5–3.4× per FLOP, stable over 512²–2048². Kernel-level ~10× vs HMX-only time. Softmax ∝ S²·H, so **fewer, wider heads** (both agents derived this independently)." | **Core of paper 1** |
| **F4 / P1-M1** | (i) Per-step graphs plus per-step activation encodings over shared weights; γ/β must not be constant-folded into weights. (ii) **Head-only fold:** Klein's final norm_out→proj_out (D = 3072 → 128 channels ≈ 0.39 M params) can be folded per step at K = 8 for ~3 M params, which is free. That is where FraQAT kept A16, so it is a cheap test of whether the head's A16 requirement is modulation-driven. (iii) Sparse-channel delta, if δ is concentrated. | (i) **paragraph**, (ii) and (iii) **section** of P1 |
| **P1 kit (M2 + I2 + I3)** | M2 (bounded modulation) and I3 (bounded residual stream) plus the diagnostic atlas are the novel core. Its baseline is per-step graphs. | **Paper** (the stationarity paper), smaller than claimed |
| **I1** | I1′: (a) a DRAM-capacity note (4 bf16 refs at 9B = 8.6 GB; INT8 or INT4 KV with static scales is mandatory); (b) a lever-transfer profile on the user's own lvm-optimizer, predicting that **step and block skipping transfer cleanly, static token reduction transfers better, and dynamic token selection (SDTM) transfers worse** (dit.xpu: SpargeAttn spends 47.4% of attention latency mapping sparsity); (c) cache error × quantisation error compounding. | (a) **paragraph**, (b) and (c) **section / workshop paper** |
| **F6 / I6** | "Adaptivity is restricted to graph granularity (≤64 graphs, host round-trip, fixed encodings per graph)." An organising frame, not a result. | **Intro paragraph** |
| **P3** | Width-at-iso-FLOP gives ~8% at S = 1024. The head-dim rule is the larger lever. | **Section** of paper 1 |
| **P4 / I8** | Only "bounded receptive field *by design* (no global attention or GroupNorm), distilled, exactly tileable". Both agents agree the nominal RF is global (mid-block attention plus GroupNorm), with a conv-only RF of ~280 px. Prior art: shipped VAE tiling, Alwani MICRO'16, Turbo-/Flash-VAED. | **Section**; patent claim C only with the bounded-RF limitation, after reading US10726330B2 |
| **P5 / P6** | "Masked-discrete vs continuous under static A8 *PTQ* on an integer NPU: average metrics vs tail failures (irreversible flips)". Must cite 2501.06218. | **Workshop paper** |
| **P7** | Distributional equivalence across NPUs: per-sample divergence vs step count. | **Workshop measurement** |
| **P8** | Negative result: weight DMA is ~7% of the step, so the residency regime is irrelevant. | **Paragraph** inside the cost model |
| **I4 / L2** | A capacity question only: VideoMLA d_c sweep for KV footprint. Chunk-wise AR is compute-bound, and M1 fails for per-frame noise levels. | **Paragraph** |
| **L3** | Nothing beyond a related-work paragraph. | **Paragraph** |
| **I5 / L4** | The quality cost of one W4 set shared by A16 and A8 graphs (AdaRound/GPTQ/QAT are activation-aware). | **Section** experiment |
| **I2** | Merged into F4 salvage (ii). | — |
| **I7** | Untouched by either agent. A banding metric as the decoder-quantisation objective remains a plausible [GAP] that I have not checked further. | **Section / workshop** |

---

## 5. Final position table

Confidence is how sure I am of the verdict, not of the idea's success.

| Idea | Verdict | One line | Conf. |
|---|---|---|---|
| **F1** Amdahl 56% / 2.3× | **revise** | Precision-invariant share is unidentified (20–85%); caveat sign reversed; 256 tokens, not 1024; drop 2.3×. | 0.9 |
| **F2** VTCM token budget / R2 | **kill as capacity rule; demote to paragraph** | Streaming FA needs <10% of BW; dit.xpu shows 0.02 ms stall; only a naive-policy soft cliff survives. | 0.85 |
| **F3** 6–7× per FLOP | **revise** | Quote model-level 2.5–3.4× and kernel-level ~10× with denominators; add softmax ∝ S²·H. H100 "≈1" only as delivered throughput. | 0.8 |
| **F4** P1-M1 fold | **demote** | Algebra valid on DiT/FLUX.2; memory-dominated by per-step graphs; HTG/TFMQ-DM prior art; SDXL out; rank-r wrong; keep head-only fold and sparse delta. | 0.85 |
| **F5** I1 "caching not free" | **kill (replace with I1′)** | Recompute costs ~57 TFLOP vs 15.8 ms DMA for one 9B ref; the sign reverses. | 0.95 |
| **F6** compile-time adaptivity | **demote** | "Restricts to graph granularity", not "forbids"; a frame, not a finding. | 0.85 |
| **F7** EdgeDiT / P3 / GDN / P8 | **keep-with-caveat (teardown), revise (P3), kill (R7 generalisation, P8)** | Drop "vs 2.27", quote the table speedups (1.50 Samsung / 1.67 iPhone), and note the text-table mismatch. | 0.85 |
| **F8** decoder | **revise** | Tiling not novel; RF nominally global; decoder share 28–30% only CFG-free, 16–18% with CFG. | 0.85 |
| **F9** paradigms | **revise** | MASQ irrelevant and uncited; 2501.06218 anticipates the direction; NF problem is the sequential AR inverse; "catastrophic" falsified by FraQAT (QAT). | 0.8 |
| **F10** L3 / L2 / I4 / I5 / P7 | **demote** | Mostly paragraphs; I5 independence false as stated. | 0.85 |
| **P1** QSDA | **revise** | Re-centre on M2 + I3 + atlas + head fold. Baseline: per-step graphs with shared weights. | 0.75 |
| **P2** NPU cost model | **keep (promote to paper 1)** | Three microbenchmarks (S-sweep, head-dim sweep, A8/A16 per-op profile); no training needed. | 0.85 |
| **P3** GEMM-dense DiT | **revise** | ~8% at S = 1024 from width; head-dim is the bigger lever; moot for SANA. | 0.75 |
| **P4** NPU-native decoder | **keep-with-caveat** | Only bounded-RF-by-design survives; CFG-free framing; check Alwani and US10726330B2. | 0.7 |
| **P5** paradigm comparison | **demote** | Fold into P6. | 0.7 |
| **P6** masked discrete on integer NPU | **keep-with-caveat** | Narrow to static-A8 PTQ on a real NPU, with tail failures; cite 2501.06218. | 0.65 |
| **P7** cross-NPU portability | **demote** | Expected consequence (2609.16085); workshop measurement only. | 0.8 |
| **P8** depth-in-time | **kill** | Weight DMA ~7%; a 12 M-param resident core is too small. | 0.85 |
| **I1** | **kill → I1′** | Capacity note plus lever-transfer profile (dynamic token selection transfers worse). | 0.9 |
| **I2** detimestepped head | **revise** | Premise false for v/ε-prediction; evidence misattributed; becomes the head-only fold test. | 0.8 |
| **I3** bounded residual | **keep-with-caveat** | Conditional on the atlas showing depth-wise range growth. | 0.6 |
| **I4** mobile AR video | **kill headline** | Chunk-wise AR is compute-bound (C1); keep the KV-capacity sweep only. | 0.85 |
| **I5** phase-conditional quant | **revise** | Independence false; becomes the quality cost of sharing weights across A16/A8 graphs. | 0.8 |
| **I6** compile-time TTS | **demote** | Deployable today; latency-budget allocation is engineering. | 0.8 |
| **I7** banding-aware decoder quant | **keep-with-caveat** | Not attacked; gap not independently checked. | 0.5 |
| **I8** bounded-RF decoder | **keep-with-caveat** | Premise (large RF) true, and stronger than stated; novelty only in by-design bounding plus distillation. | 0.65 |
| **L2** streaming video | **demote** | Inherits the F2 and I4 errors; capacity question only. | 0.8 |
| **L3** editing / in-context | **kill as axis** | ToPi / OminiControl2 / KV-Edit / klein-9b-kv; the VTCM residue died with F2. | 0.85 |
| **L4** unified models | **revise** | Same as I5: one weight set, two graphs, measure the sharing cost. | 0.65 |
| **L5** TTS under latency | **demote** | Batching twist retracted (C1); merges into I6. | 0.75 |
| **L6** video tokenizer | **keep-with-caveat** | Conv3D blocker is real (Neodragon); drop "VTCM-budgeted"; keep the quantisation-aware angle. | 0.6 |
| **L7** mobile world models | **demote** | Open but too expensive for 4×H100 without pretraining; a position paragraph. | 0.6 |

## Citations used this round (all seen)
- Klein9BParams and `forward_kv_extract`: github.com/black-forest-labs/flux2, src/flux2/model.py (fetched).
- arXiv 2407.08608 (FA-3, HTML fetched); arXiv 2501.06218 (abs page fetched).
- Alwani et al., MICRO-49 2016 (search result, abstract summary).
- Qualcomm KBA-250306025001 and AI Hub link_examples (fetched).
- HF qualcomm/Stable-Diffusion-v1.5 model card (fetched).
- Corpus papers: 2510.14823, 2503.06930, 2603.28405, 2511.06055, and hotchips2023 (lines cited above).
- US10726330B2: title only, not read.
