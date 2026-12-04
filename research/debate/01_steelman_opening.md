# STEELMAN — opening statement

Role: argue the strongest *honest* case for the programme in /home/gtm/research/, and improve it.
I read every number I quote in the paper text on disk unless I mark it otherwise. Tags: **[VERIFIED]** =
I read it in papers/*.txt or a primary page; **[DERIVED-ME]** = my own arithmetic, shown; **[UNVERIFIED]** =
I believe it but did not confirm it; **[HYP]** = prediction.

Bottom line first. **The diagnosis is stronger than the corpus says, in places where it didn't look. Several
of the mechanisms built on it are weaker than it says, and two (I1 as written, and R2 as a hard
capacity rule) are wrong.** The best version of the programme has fewer pillars: a measured NPU cost
model (attention ≈ 2.5–3.4× per FLOP at model level, softmax work ∝ S²·H, and a large precision-invariant
term), plus quantisation stationarity done as **M2 and I2**, not M1. The VTCM "token budget" and
"caching is not free" pillars should be withdrawn or rewritten.

---

## F1. The Amdahl decomposition (01 §7.2)

### What the source actually says [VERIFIED, 2510.14823 §4.4, lines 863–891]
- SANA-600M, Samsung S25U, SM8750-AB HTP, static QAT, scales from 100 samples at a 3σ inlier range.
- "All linear layers ... W4A8 except for the last layer which runs in W4A16 ... latency of 66ms per
  forward step, while the same model running in W4A16 ... has a latency of 95ms – a 30.5% latency
  improvement."
- **Resolution is not stated in §4.4**, but §4.1 says "In all cases during training and evaluation, we
  generate 512 × 512 images" (line 664), and §4.4 says the training procedure "does not change". So the
  66 ms is **almost certainly 512²**. With SANA's AE-F32C32P1 that is **16×16 = 256 tokens, not 1024.**
  This is a corpus error that matters: §7.3 says the measurement sits "exactly" at the 1024-token budget
  "by accident". It doesn't. It is at 256 tokens.
- The "last layer at A16 in both" caveat is negligible. If "last layer" means SANA's final projection
  (1152 → 32 channels, 256 tokens) it is a tiny fraction of the GEMM work. If it means the last transformer
  block, it is 1/28 ≈ 3.6% of the GEMM, which moves G by about 1 ms. **Defensible.**

### The strongest version of the claim (sharper than the corpus)
The algebra does not need "N = non-GEMM". It needs only that the step splits into a part that scales with
activation bit-width and a part that doesn't. Write T(A16) = P + I and T(A8) = P/r + I, where r is the
A16/A8 speed ratio of the scaling part:

```
I (precision-invariant) = 95 − 29·r/(r−1)       [DERIVED-ME]
r = 1.5 → I =  8 ms (12%)      r = 2.5 → I = 47 ms (71%)
r = 1.8 → I = 30 ms (45%)      r = 3   → I = 52 ms (78%)
r = 2   → I = 37 ms (56%)      r = 4   → I = 56 ms (85%)
```

**Honest restatement:** "≥ ~45–70% of the deployed A8W4 step is invariant to activation precision if the
precision-sensitive work speeds up 1.8–2.5× at A8." I could not find a public HMX A16-vs-A8 throughput
ratio. The Hot Chips deck lists modes but no per-mode TOPS. So **r is the real uncertainty, and the
interval is wide.** The corpus's "56%" is the r = 2 point estimate with no error bar.

The relabelling also defuses the "N isn't invariant" attack. HVX elementwise work on 8-bit lanes and halved
activation DMA both scale with precision, so they belong in P. They are not a violation. What is left in I
is work that **no further precision step can touch**. That is exactly the claim the corpus needs ("this is
increasingly where the time is"). It does not need I to be HVX arithmetic specifically.

### Evidence the corpus missed: the invariant term is probably *overhead*, not arithmetic
At 256 tokens and D = 1152 [DERIVED-ME, order of magnitude]:
- HVX arithmetic is tiny. One S×D elementwise pass is about 0.3 M elements. Even about 20 passes per layer
  × 28 layers × about 10 ops each is about 1.6 GOP, roughly 3 ms at the 619 GOPS HVX ceiling (2610.40039,
  line 1554).
- W4 weight streaming is about 300 MB, roughly 4.4 ms at 68 GB/s (the corpus's own figure, 08 §C1).
- So about 37 ms of invariant time is **far more than the vector arithmetic plus weight DMA can explain.**
  The most plausible remainder is per-op fixed cost: graph dispatch, requant/layout conversions, and
  sync between HMX and HVX. **[HYP]**

This sharpens the thesis. At small S, the lever is **op count and graph structure** (fusion, fewer
elementwise ops and layers, no layout changes), not FLOPs and not even HVX FLOPs. That is a cleaner and
more architectural claim than "56% is HVX".

### Cheapest experiment, with prediction
**E0′:** QNN HTP per-op profiling (qnn-profile-viewer / HTP optrace) of SANA-600M at A8W4 and A16W4, at
both **512² and 1024²**. Bucket each op as HMX-GEMM, HVX-elementwise, layout/requant, or DMA wait.
- **[HYP] r ≈ 1.8–2.2**, so the invariant share at 512² is 45–60%.
- **[HYP, against the corpus]** The invariant term grows sublinearly from 256 to 1024 tokens while GEMM
  grows about 4×, so **at 1024² the non-GEMM share is lower (perhaps 35–45%).** SANA has no softmax, so
  nothing in it is superlinear in S.
- If the share does not fall, the overhead hypothesis is wrong and the corpus's reading is better.

### Attacks I cannot defend
- If r turns out ≈ 1.5, the 56% evaporates. Nothing public rules this out.
- "Eliminating non-GEMM gives 2.3×" is an upper bound that includes things architecture can't delete
  (weight DMA, launch latency, the text cross-attention projections). It should be stated as a bound, not
  as headroom.

---

## F2. The VTCM token budget (Fact #3, R2): **mostly wrong as a capacity rule — concede, then salvage**

### The arithmetic is right [VERIFIED]
dit.xpu (2611.19261, lines 791–793): "one layer's image K/V in SD3.5 Medium occupies 24.0 MiB".
Re-derived: 2 (K, V) × 4096 tokens (1024², f8, patch 2) × D = 1536 × 2 B (FP16) = 25,165,824 B =
**24.0 MiB, per layer, image tokens only, FP16, 1024².** The S-budget table also re-derives correctly
(e.g. 6 MiB / (4 × 1536) = 1024).

### The inference from it is not right
1. **FlashAttention does not need K/V resident.** For a resident Q tile of B_q rows streaming K/V tiles,
   arithmetic intensity = 4·B_q·B_k·d / (2·B_k·d·b) = **2·B_q/b FLOP/byte** [DERIVED-ME]. With FP16 and
   B_q = 256 that is 256 FLOP/B, so 70 GB/s could feed about 18 TFLOPS. The softmax-bound kernel actually
   runs at roughly 1.5 TFLOPS effective: about 4 GFLOP in 2.76 ms (2610.40039, S = 1024, model config
   [UNVERIFIED]). **Streaming K/V needs under 10% of DRAM bandwidth.** Residency is not the binding
   constraint. Softmax is.
2. **The corpus's own source shows the overflow can be scheduled away.** dit.xpu Table 2 [VERIFIED, lines
   736–762], SD3.5-M static sparse attention on 8 Gen 4:

   | policy | DRAM read | data-wait | K/V repack | kernel |
   |---|---|---|---|---|
   | per-query loading | 456.3 MB | 4.52 ms | 5.45 ms | 24.96 ms |
   | cross-query reuse | 216.4 MB | 2.11 ms | 3.40 ms | 21.35 ms |
   | dit.xpu | 51.36 MB | **0.02 ms** | **0** | 13.30 ms |

   K/V is still 3× VTCM, yet data-wait is 0.02 ms. (Caveat: this is a sparse mask, so less K/V is
   touched. The dense case needs about 4 reloads at B_q = 1024, about 96 MiB/layer, roughly 1.4 ms of
   traffic hidden under a kernel of 10+ ms [DERIVED-ME].)
3. So the "~1–2k token budget" is a bandwidth/scheduling statement dressed up as a capacity limit. **R2,
   and the parts of I4, L2 and L3 that size things "to a VTCM budget", inherit the error.**

### What survives, stated honestly (and it is not nothing)
- **The cost of keeping S small is real, but its cause is Fact #1, not Fact #3.** Attention's share of
  SD3.5-M DiT runtime is **32% / 60% / 86% at 512² / 1024² / 2048²** [VERIFIED, dit.xpu Fig. 1, lines
  219–221], and a 2048² image needs "nearly half an hour" on 8 Gen 4 (line 138). Reasons to compress the
  latent remain overwhelming. The justification changes from "fits VTCM" to "softmax-on-HVX is quadratic".
- **A soft cliff on stock toolchains.** Under naive per-query loading, data-wait plus repacking is
  (4.52 + 5.45) / 24.96 ≈ **40% of the kernel** [DERIVED-ME from VERIFIED]. If the stock QNN attention op
  behaves like the naive policy above VTCM size, a residency-dependent penalty of that order exists for the
  user's actual toolchain. **[UNVERIFIED]:** I don't know which policy stock QNN uses. That is one
  microbenchmark away.
- The Qualcomm "+50% memory subsystem" corroborates that on-chip residency matters in general (weights,
  activations, fused intermediates). It is not evidence for the K/V-specific budget.

### Cheapest experiment, with prediction
Single-layer attention on stock QNN HTP: fixed D = 1536, sweep S = 512…4096. Plot latency / S².
**[HYP] There is no knee >15% at the predicted residency boundary (S ≈ 1000 at FP16). Latency/S² is
roughly flat and softmax-dominated.** A knee would revive R2 for the stock toolchain.

### Attack I cannot defend
"Design rule R2 is derived from a fact that, properly read, says the opposite." Correct. R2 should be
rewritten as "keep S small because attention costs ~3× per FLOP", not "because K/V must fit".

---

## F3. The attention cost ratio (Fact #1): **the corpus's number is the wrong quantity, the right numbers support it, and there is a better rule hiding here**

### What was measured [VERIFIED, 2610.40039 lines 1540–1550]
- Hexagon v79, GenieX FlashAttention, **text prefill of an LLM (SmolVLM2-500M)**, FP16, median of 60 runs.
  "**For an input of 1024 tokens**, softmax on HVX takes 1.87 ms out of the 2.76 ms kernel latency,
  compared with only 0.28 ms for matrix computation on HMX." The share rises from 67.9% to 71.0% by 3072
  tokens.
- So S = 1024 is exactly SANA-like length. But it is a causal LLM kernel at head_dim 64 [UNVERIFIED config].

### Is "6–7× per FLOP" legitimate? No, as stated
1.87 / 0.28 = 6.7 is a **latency ratio between two parts of one kernel**. Per FLOP: softmax does 33
ops/element × S² × H, while QKᵀ+PV does 4·S²·d·H FLOPs. So softmax does 33 / (4d) ≈ 0.13× the matmul's ops
at d = 64, yet takes 6.7× the time [DERIVED-ME]. The numbers that matter for architecture are:
- **Kernel-level:** an attention-matmul FLOP costs 2.76 / 0.28 ≈ **10× an HMX FLOP** inside this FP16
  kernel. This is larger than the corpus claims.
- **Model-level (the one P3 should use, and the corpus missed it):** from dit.xpu's attention shares for
  SD3.5-M, with FLOPs computed by me (12D² linear per token per layer, 333 text tokens; with and without
  MMDiT-X's extra self-attention in 13 of 24 layers) [DERIVED-ME]:

  | res | attention FLOP share | attention time share | per-FLOP penalty |
  |---|---|---|---|
  | 512² | 12.8–14.5% | 32% | **2.8–3.2×** |
  | 1024² | 32–38% | 60% | **2.5–3.1×** |
  | 2048² | 65–70% | 86% | **2.6–3.4×** |

  **An attention FLOP costs about 2.5–3.4× a projection/MLP FLOP on Hexagon, and the ratio is stable
  across a 16× change in token count.** The stability across resolution is a real finding nobody has
  stated. Caveat: dit.xpu's Fig. 1 backend is presumably SDCpp's Hexagon-NPU path, which is not stated in
  the caption. The ratio should be re-measured on QNN.
- The corpus's 6–7× overstates the architecture-relevant number by about 2×. The **direction is
  confirmed by an independent model-level measurement.**

### A sharper rule the corpus missed: **on Hexagon, attention cost scales with S²·H, not S²·D**
Softmax work is per score element: S² × (number of heads), independent of d. At fixed D, doubling head_dim
from 64 to 128 halves H and **halves softmax work** while matmul FLOPs stay the same [DERIVED-ME]. With
softmax at 68% of the kernel, d = 128 should make attention about 1.5–1.8× faster at fixed D on Hexagon,
versus about 1× on an H100. **[HYP]** Weakly consistent: Z-Image (head_dim 128, 30 heads, dit.xpu Table 3)
reaches only 64% attention share at 2048², against 86% for SD3.5-M (head_dim 64), though FFN-ratio and
config differences confound this [UNVERIFIED]. **"Fewer, wider heads" is a cheap, testable NPU design rule
that belongs in R3/P3.**

### Cheapest experiment
Same single-layer microbenchmark as F2: S = 1024, D = 1536, head_dim ∈ {32, 64, 128}, plus one weight GEMM
of equal FLOPs. **[HYP] Attention latency ∝ H (roughly 1.7× from d = 64 → 128). Per-FLOP penalty vs the
weight GEMM is 2.5–4× at A16 and larger at A8.** At A8 the weight GEMM gets faster and the FP16 softmax
does not.

### Attack I can only partly defend
"A kernel from a VLM runtime (GenieX) says nothing about QNN's attention op." True for absolute numbers.
The model-level dit.xpu ratio is the independent check, and it agrees in direction.

---

## F4. P1's folding algebra

### Where the identity holds and where it breaks (checked against diffusers `transformer_flux2.py`)
[VERIFIED from code in /home/gtm/2026/mmdit_pruning/diffusers/.../transformer_flux2.py]
- **Valid, and the best case:** single block = `LayerNorm(elementwise_affine=False)` → `(1+scale)·x + shift`
  → fused `to_qkv_mlp_proj` (lines 405, 441–442, 360). There is no learned LN affine to complicate it, and
  **one fold covers attention and MLP together**, since the fused projection is a single linear.
- **Valid:** double block, image and text streams separately (to_qkv / to_added_qkv, ff and ff_context, lines
  515–549). Final `norm_out` → `proj_out` is AdaLN → linear, so it is foldable. That is **FraQAT's
  unexplained A16 last layer**, so M1 and I2 meet at the head.
- **QK-norm (RMSNorm on q, k after the projection, lines 287–288) does not block the fold.** It acts on
  the output of the folded linear.
- **Gates act on the residual-branch output** (`gate_msa * attn_output`, line 451/533). This is an
  output-side fold, diag(g)·W_o, i.e. per-output-channel scaling. HMX supports per-output-channel scaling
  natively (Hot Chips deck). In principle it can sit in the per-channel weight scale with the same integer
  weights. **[UNVERIFIED]:** whether QNN weight sharing allows different per-channel encodings over
  shared integer weights.
- **Learned RMSNorm/LN scale:** folding a static norm gain into the next linear is standard (QuaRot
  arXiv 2404.00456 via SliceGPT computational invariance; FlashNorm arXiv 2407.09577). **It is not novel.**
- **Invalid or awkward cases:**
  - (i) **Per-token timesteps.** Diffusion-forcing / self-forcing AR video, per-frame noise levels, or any
    editing scheme that gives reference tokens a different t. A GEMM can't hold per-token weights, so you
    must split it by token group. **This breaks M1 for the AR-video directions (I4, L2).**
  - (ii) **Guidance-embedded models** (FLUX.1-dev style): γ depends on (t, g), so sets are K×G.
    Klein has `guidance_embeds=False`, so it is fine.
  - (iii) **Continuous / user-chosen schedules.** Only few-step fixed-schedule models qualify.
  - (iv) **LoRA at runtime:** (W+BA)·diag(γ) = W·diag(γ) + B·(A·diag(γ)). Still foldable.

### The claim that is false: "one static per-tensor scale is provably sufficient"
With `elementwise_affine=False`, ‖LN(x)‖² ≈ D per token, so |LN(x)_i| ≤ √D ≈ 55 for D = 3072. That is
**provably bounded, and the bound is timestep-invariant** [DERIVED-ME]. That is the honest provable
statement. But massive-activation channels in the residual stream x pass through LN as large values, and
the residual stream carries gate(t)-weighted history. So LN(x)'s within-tensor spread still depends on t.
**M1 removes γ-driven variation, not residual-stream variation.** That is why I3 exists. Also, M1 is a
SmoothQuant α = 1 migration: γ's channel spread moves into W's input channels, which per-output-channel W4
scales cannot absorb. **It can make W4 worse.** This is the reviewer's first question.

### Memory [DERIVED-ME, Klein-4B, config from memory notes: 5 double + 20 single, D = 3072]
Input-side fold targets are about 69% of transformer weights (single block: to_qkv_mlp_proj 84.9 M of
122.6 M; double block: 9D² of 13D² per stream).
- W4 base 1.94 GB → **K = 4: 5.95 GB; K = 8: 11.3 GB.** It collapses, as the corpus says.
- **"Top-K layers" does not help much in FLUX.2.** Modulation is **shared across all blocks**
  (`single_stream_modulation` is computed once, line 739/833), so every single block sees the same γ(t).
  There is no γ-based per-layer sensitivity ranking. Selection would have to use activation statistics,
  and since every block's input is modulated, the savings are small.
- **Better mitigation (new):** shared base + **sparse-channel per-step delta**:
  W·diag(γ_k) = W·diag(γ̄) + W[:,S]·diag(δ_k[S]) + (small dense remainder).
  Shared modulation means a single channel set S serves every block. At |S| = 64, K = 8 the deltas are
  about 425 M params, **about 11% overhead** [DERIVED-ME]. The large W stays **identical across per-step
  graphs, so it is compatible with QNN weight sharing.** This works only if δ_k is channel-concentrated,
  which the massive-activation papers suggest ("channel-concentrated, AdaLN-related", 2607.02968, as
  quoted by the corpus). **[HYP]**

### The baseline the corpus is missing, which threatens M1 directly
QNN supports **multiple graphs with shared weights in one context binary**: "up to 64 graphs within a single
QNN context binary" (Qualcomm KBA-250306025001, "QNN Weight Sharing Feature"; option
`QNN_HTP_CONTEXT_CONFIG_OPTION_WEIGHT_SHARING_ENABLED`; AI Hub "link jobs") [VERIFIED via search snippets of
Qualcomm docs]. So for a 4-step model, **per-timestep activation encodings (TFMQ-DM's finite-set
calibration, TaQ-DiT, HTG groups) are deployable as 4 graphs at ~1× weight memory.**
- **[UNVERIFIED]:** that the graphs may carry different activation encodings over shared weights. This is
  very likely, since encodings are per-graph tensors, but it needs confirming.
- If confirmed, the corpus's §6 table (❌ for TaQ-DiT/TCAQ, ⚠️ for HTG) is **wrong for few-step models**.
- **M1 is then dominated on memory** by a baseline that exists today. M1 must beat "4 graphs + per-step
  encodings" on quality, and it can only do so through within-step channel spread.

### Novelty: weak for M1, real for M2
- **HTG (2503.06930 §4.3) [VERIFIED, lines 457–591]:** re-parameterises channel shifting/scaling *into*
  the AdaLN module and switches bias terms "when a new temporal group begins". It also notes the scaling
  can merge into the de-quant of the preceding op. That is the same commutation, in the opposite direction,
  with per-timestep-group compile-time constants. **A reviewer will cite it against M1 and patent claim A.**
- **TFMQ-DM (arXiv 2311.16503, CVPR 2024) [VERIFIED via abstract]:** the temporal-feature pathway is
  input-independent and the timestep set is finite, so it is calibrated per timestep. That is prior art for
  "timestep MLP leaves the graph / finite-set constants".
- **PTQ4DiT (arXiv 2405.16005)** absorbs balancing matrices offline into adjacent layers. Whether it uses
  AdaLN specifically is [UNVERIFIED].
- **OrbitQuant (arXiv 2607.02461)** reportedly says AdaLN scale/shift "cannot be folded into neighbouring
  weights" [search snippet only, UNVERIFIED]. If accurate, this is a *useful* foil: it shows the
  few-step-fixed-schedule fold is not universally recognised.
- **What remains novel:** M2 (bounded modulation as "the ReLU6 of diffusion") plus I2 (detimestepped head)
  plus the diagnostic atlas. **I would re-centre P1 on M2 + I2 + diagnostic and demote M1 to an ablation.**

### Cheapest experiment
(a) **Seconds:** dump `Flux2Modulation` outputs for Klein's 4 timesteps. Measure the spread
max_c|1+γ_c| / median_c|1+γ_c| per step, and the fraction of ‖δ_k‖² in the top-64 channels.
**[HYP] Top-64 captures >70%.** If not, the sparse-delta mitigation is dead.
(b) **Days, GPU fake-quant (AIMET sim):** static A8W4 under four schemes: one global scale / 4 per-step
graphs / M1 fold / M1 sparse-delta. **[HYP] Per-step graphs recover most of the gap. M1 adds a small
gain over them at A8 and loses at W4 unless sparse-delta is used.**

---

## F5. I1 "Caching is not free": **as written, wrong, by about three orders of magnitude. Concede and replace.**

### Both-sides cost model [DERIVED-ME]
Per denoising step, for reference tokens, per layer:
- **Cache path:** read cached K_ref, V_ref (2·S_ref·D·b). Out/text queries attend over S_out + S_ref + S_txt.
- **Recompute path:** read the ref hidden state (S_ref·D·b), run every weight GEMM on S_ref extra tokens
  (about 2·P_layer·S_ref FLOPs), **materialise the same K_ref, V_ref**. At S_ref = 4096, D = 3072, INT8
  that is about 25 MB per layer, more than 3× VTCM, so it **spills to DRAM and is read back**. It also
  writes and reads the QKV and MLP intermediates for ref tokens, and adds S_ref query rows to attention.

So **recompute's DRAM traffic for reference tokens is ≥ caching's, before counting any FLOPs.** The DMA
term doesn't just cancel. It favours caching. The brief's suspicion is correct.

### Scale check: the corpus compared against the wrong step
- The corpus set 9.3 ms of KV streaming against "~66 ms/step". That figure is **SANA-600M at 256 tokens.**
- FLUX.2-klein on an 8 Gen 4 NPU at 1024² (SDCpp Hexagon backend, dense): **about 186 s for 4 steps,
  roughly 46 s/step** [VERIFIED numbers in dit.xpu Table 4 / Table 3, lines 2267–2340 and 1320–1335;
  my column-to-backend assignment is inferred from the 1.21× speedup column, 186/154 ≈ 1.21]. That is a
  slow backend, but even 10× faster leaves seconds per step.
- Recompute adds about 2 × 3.9 G × 4096 ≈ 32 TFLOP per step for one reference on 4B. Caching streams
  0.63 GB, about 9 ms. **Caching wins by 100–1000×.**
- **klein-9b-kv config: 8 double + 24 single, 32 heads × 128 = D 4096** [UNVERIFIED: from the rlx-flux2
  Rust crate on docs.rs, whose 4B preset (4+16) contradicts the real config.json (5+20) I trust from the
  user's notes, so treat it as weak]. That gives 1.07 GB INT8 per 1024² reference, 15.8 ms/step; 4.29 GB
  and 63 ms for 4 refs. **The conclusion doesn't change.**

### The falsifiable prediction in 08 §2 is predicted false
The fraction of work removed is the same for both the token-linear and the quadratic parts. Removing ref
query rows removes S_ref/S_tot of attention, and removing ref tokens removes S_ref/S_tot of GEMMs
[DERIVED-ME]. So **per-step NPU speedup should track the GPU's**, and could exceed it, because removed
attention rows are worth about 3× per FLOP more on Hexagon (F3). End-to-end, NPU gains will be somewhat
*lower* because fixed costs are a bigger share: VAE-encoding 4 refs, the text encoder, the decoder.
**[HYP] At 512² with 4 refs the NPU gets roughly its best per-step gain, not its worst.**

### Do the in-corpus mobile papers answer this? Yes, implicitly
- llada.cpp (2606.13740) builds its NPU design *around* prefix-KV reuse: block-wise decoding "reuses the
  prefix KV cache" and gets 17–42× over CPU (line 173).
- dit.xpu (2611.19261) itself caches a calibration residual across steps as its central mechanism (line 198).
- Neither treats caching as a net loss.

### Internal inconsistency to fix regardless
04 "Not recommended" says caching levers are hostile because "interval-dependent control flow is hostile
to a statically compiled NPU graph". 08 I1 says caching is "low risk, code exists". Both are wrong in
opposite directions. A fixed cache interval is compile-time-known, giving 2 graphs with shared weights.

### What survives: the honest replacement (I1′)
1. **Capacity, not bandwidth.** 9B at W4 (about 4.5 GB) + Qwen3-8B text encoder + 4.3 GB of INT8 ref-KV
   does not fit comfortably in a 12–16 GB phone with Android's low-memory killer. *"Reference-KV caching
   under a DRAM-capacity budget"* is real: KV precision (INT4 KV with static scales), and caching KV for
   early layers plus a hidden-state checkpoint at layer m instead of later layers. Narrow but correct.
2. **Lever-transfer study, re-predicted.** The a-priori three-way split should be **re-derived from F3**.
   Levers that delete whole blocks or steps (FORA, step-skip) transfer cleanly. Static token
   reduction (fixed-r merging) should transfer *better* (attention ≈ 3×/FLOP). **Dynamic** token
   selection should transfer *worse*: dit.xpu measured SpargeAttn spending **47.4% of attention latency
   mapping the sparsity pattern** on the NPU [VERIFIED, line 153]. This **inverts the corpus's "token
   reduction transfers best"** for SDTM-style dynamic merging. That is a non-obvious and checkable result
   using the user's own code.
3. **Quality interaction.** Cache-reuse error and static-quantisation error may compound
   super-additively (Neodragon: quantisation loss "compounds quickly"). GPU-only with AIMET fake-quant, so
   cheap. **[HYP] super-additive at A8.**

---

## F6. Compile-time adaptivity: **true as a description of the constraint's *granularity*, false as "forbids"; mostly vendor practice**

- **Softer than claimed [VERIFIED via search of Qualcomm docs]:**
  - QNN weight sharing: up to 64 graphs per context binary (KBA-250306025001). AI Hub link jobs combine
    graphs with shared weights.
  - Dynamic dimensions exist (`QNN_PROPERTY_TENSOR_SUPPORT_DYNAMIC_DIMENSIONS`, from QNN 2.21), but HTP
    support is per-op and narrow (e.g. Argmax: dynamic width only).
  - ONNX Runtime's QNN EP says dynamic shapes are unsupported.
  - Host orchestration between graph calls is trivial. Qualcomm's own LLM stacks run prefill and decode
    graph variants over shared weights [UNVERIFIED in detail].
- **Strongest honest version:** "On static-graph NPUs, adaptivity is allowed only at *graph-boundary
  granularity*, at a cost of a finite graph set (≤64), a host round-trip, and fixed encodings per graph.
  GPU-era methods assume per-op or per-token granularity. The research question is *which methods survive
  coarsening to graph granularity, and at what quality cost*."
  - That is a good organising frame for a position-paper intro or a thesis chapter.
  - **It is not a contribution in itself**, and its most natural instance (per-step graphs) is the vendor's
    shipped feature.
- **I6 reduces to engineering** unless the contribution is the allocation optimisation: steps × candidates
  × verifier under a latency budget, with decisions only at graph boundaries. That optimisation is fine but
  modest.
- **The SeaSkip "nobody has applied it to generative models" claim:** I could not verify SeaSkip.
- **Experiment:** measure the graph-switch overhead between two weight-shared graphs in one context.
  **[HYP] It is sub-millisecond**, which would settle the thesis as engineering.

---

## F7. EdgeDiT teardown, P3, the GDN result, P8

### EdgeDiT teardown [VERIFIED against 2603.28405]
It is mostly fair:
- FID 16.23 vs 12.3. sFID 11.06 → 13.97, IS 80.91 → 75.72, precision 0.93 → 0.92, recall 0.26 → 0.24
  all regress.
- The 400K-iteration DiT-XL/2 baseline (line 399) and 4×A100 are as stated.
- DiT-L/2 68.99 ms vs EdgeDiT-1 70.86 ms is correct (iPhone column). It is also true on the Samsung
  column: 85.00 vs 86.13.

Fix before quoting, or the user is embarrassed:
- (i) "Real DiT-XL/2 is FID 2.27" is at cfg = 1.5 and 7M iterations. EdgeDiT's table is **CFG = 4**, where
  FID is inflated anyway, so that comparison is apples to oranges. Say "undertrained baseline (400K) at
  CFG = 4", not "vs 2.27".
- (ii) The paper claims 1.65× on Samsung and 1.45× on iPhone (line 386). Its own table gives
  129.00 / 86.13 = 1.50× (Samsung) and 118.56 / 70.86 = 1.67× (iPhone) at 256. **The paper is internally
  inconsistent.** That is a fair point to make, gently.
- (iii) "Latency excludes sampling steps / end-to-end": I could **not** find this in the text.
  **[UNVERIFIED], drop it unless sourced.**
- (iv) The paper itself says "Qualcomm 8850 NPU (S25 Ultra)" (line 378). That is odd naming; quote it
  verbatim.

### P3 at S = 1024 [DERIVED-ME]
Linear-vs-attention FLOP ratio per layer is about S/(6D). At D = 1152 attention is about 13% of FLOPs, and
at a 3× penalty about 33% of time. Widening to D = 1536 at constant linear FLOPs (L × 0.5625) cuts
attention time about 25%, so **total step time drops about 8%.**
- The rule holds directionally, but **the gain at S = 1024 is small.** It becomes large only at S ≥ 4096.
- The **head-dim rule (F3)** is a bigger lever at S = 1024 than width/depth.
- For SANA (no softmax) P3 is moot.

### GDN → SANA linear attention: does not legitimately generalise
- GDN is a chunked causal recurrence with many small double-activation GEMMs.
- SANA's ReLU linear attention is non-causal: one ReLU(K)ᵀV (output d×d, reduction over S, one HMX tile per
  head at d = 32) and one Q·(KᵀV). That is two act×act GEMMs, the same count as softmax attention, with
  no exp and no recurrence.
- **R7 is a valid caution, but Finding #3 is not evidence about SANA.** SANA's attention cost is already
  inside FraQAT's 66 ms.

### P8
The corpus already concedes that 6 MiB at INT4 ≈ 12.6 M params is too small. **Dead as a VTCM-resident
model.** The hybrid variant also inherits F2's error, because weight streaming, not residency, is the
issue, and weight DMA is about 7% (C1).

---

## F8. Decoder (P4 / I7 / I8)

- **Tiled VAE decoding is not novel.**
  - diffusers `enable_tiling()` on AutoencoderKL and A1111/ComfyUI tiled VAE ship it [UNVERIFIED version
    details, but certain in substance].
  - Patent claim C "tiling" is dead. Claim C survives only with the **bounded-receptive-field-by-design**
    limitation.
  - Turbo-VAED and Flash-VAED are prior art for mobile decoders. Novelty of the bounded-RF limitation over
    them is [UNVERIFIED].
- **I8's premise is true, and understated.** SD-VAE-style decoders (SDXL, and to my knowledge FLUX's AE)
  contain a **mid-block self-attention at latent resolution**, so the nominal receptive field is the
  **whole image** [UNVERIFIED for AutoencoderKLFlux2 specifically; grep its code]. Conv-only RF for the
  SD-VAE decoder [DERIVED-ME, 3×3 convs, 3 resnets per up-block]: about 11 convs at ×8 (≈176 px) + 7 at
  ×4 (56) + 7 at ×2 (28) + 8 at ×1 (16) ≈ **~280 output pixels.** Tiling works in practice only because the
  *effective* RF is much smaller and the attention mostly carries low frequencies. **That gap between
  nominal and effective RF is I8's actual contribution:** make the decoder exactly tileable by removing
  global attention and bounding the conv RF, then distil.
- **AI Hub SD1.5 numbers aren't apples-to-apples for the corpus's use.**
  - The UNet figure is one call. Real SD1.5 sampling runs CFG (2 calls/step) and 20+ steps.
  - With CFG at 4 steps: 392 / (8 × 255 + 392) ≈ **16%**, not 28% [DERIVED-ME].
  - The decoder-share argument holds only for distilled CFG-free few-step models. Say that.

---

## F9. Paradigms (P5 / P6)

- **MASQ (arXiv 2605.23226) does not void the [GAP]. It is a name collision.** It is a hardware
  accelerator for **masked (inpainting-region) continuous diffusion on U-Nets**, with region-wise
  MXINT8/4/2 activation precision [via search abstract/summary]. It is not masked *discrete* (MaskGIT-style)
  generation. The gap on "does argmax commitment tolerate low activation precision" stands.
- **The counter-argument is serious, and it is the paper.** Commitment is irreversible: a flipped argmax at
  step k is permanent, whereas continuous flows can partly self-correct. Remasking samplers (ReMDM,
  "Remasking Discrete Diffusion Models with Inference-Time Scaling") exist precisely because early commits
  are sticky [title from memory; arXiv ID UNVERIFIED].
  - **Honest framing:** quantisation noise matters only when it flips a low-margin argmax, but flips are
    unrecoverable. The net effect is empirical, and its sign is not obvious.
  - That makes it a better paper than the corpus's one-sided version.
  - **[HYP]** Discrete tolerates A8 better in *average* metrics and is worse in *tail* failures.
- **Normalizing flows:** STARFlow samples by inverting, x = f⁻¹(z) (2506.06276 line 112) [VERIFIED].
  - The inverse of an autoregressive flow is **sequential over tokens**. On an NPU that is LLM-decode-shaped
    (M ≈ 1 rows, the tile-underutilisation regime of C1). That, not "fragile invertibility", is the
    strongest reason NFs fit an integer NPU worst.
  - "Fragile under quantisation" is plausible but unmeasured.

---

## F10. L3 / L2 / I4 / I5 / P7

- **L3:** after ToPi, OminiControl2, KV-Edit and klein-9b-kv, its only residue was "prune to a VTCM budget".
  That residue dies with F2. **One paragraph at most.**
- **I4 (AR video "DRAM-bandwidth-bound on KV"):** wrong for chunk-wise AR video. Queries come in
  frame-sized chunks (~640 tokens), so streaming intensity is about 2·640/b FLOP/B, which is
  compute-bound [DERIVED-ME]. It is true only for token-at-a-time AR. M1's fold also breaks for per-frame
  noise levels (F4). **Concede I4's headline. Keep the VideoMLA d_c sweep only as a capacity question.**
- **I5:**
  - "Weight quantisation is independent of activation precision" is **false as stated.** GPTQ uses the
    input Hessian XXᵀ. AdaRound reconstructs layer outputs given input activations (and in AIMET can use
    quantised upstream activations). QAT weights co-adapt to activation noise.
  - **True as a deployment statement:** one W4 set can serve an A16 graph and an A8 graph via weight
    sharing. Whether per-graph activation precision may differ over shared weights is [UNVERIFIED].
  - The research question becomes **the quality cost of sharing**: calibrate W for the A8 graph, measure
    the A16 graph's loss. That is a modest, honest experiment.
- **P7:** "same model, two NPUs, different image" is an expected consequence. 2609.16085 already shows
  958–965 / 1000 classification agreement across kernels, and diffusion trajectories amplify per-step
  differences. **Publishable only as distributional equivalence** (FID/CLIP equal, per-sample LPIPS
  divergence characterised vs step count), and even then as a workshop measurement.

---

## What I concede

1. **I1 as written is wrong.**
   - Recompute pays at least the same reference-KV traffic plus all the FLOPs.
   - The corpus compared 9.3 ms of streaming to a 66 ms SANA-256-token step, when a Klein step on a phone
     is seconds.
   - Its headline prediction (NPU worst at 512² + 4 refs) should be expected to fail.
   - Replace it with I1′: capacity-budgeted KV, and a lever-transfer study re-predicted from F3, where
     dynamic token selection transfers *worse*.
2. **Fact #3 / R2 is not a capacity law.**
   - Streaming FlashAttention needs under 10% of DRAM bandwidth.
   - dit.xpu, the corpus's own source, schedules 3×-VTCM K/V down to 0.02 ms of data-wait.
   - The "~1–2k token budget" and every idea sized "to VTCM" (L3 residue, I4, P8, R2) must be withdrawn or
     re-based on softmax cost.
3. **"6–7× per FLOP" is a within-kernel latency ratio, not a per-FLOP cost.** The model-level number is
   **~2.5–3.4×** (dit.xpu Fig. 1 + my FLOP count). Kernel-level vs HMX it is ~10×.
4. **The 56% is a point estimate at an assumed r = 2.** The honest range is 45–71% for r ∈ [1.8, 2.5], and
   it collapses if r ≈ 1.5. It was measured at **512² / 256 tokens**, not 1024. I predict the share
   *falls* at higher resolution for SANA.
5. **P1-M1 is weakly novel** (HTG §4.3, TFMQ-DM, QuaRot/FlashNorm) and **memory-dominated** by per-step
   graphs with QNN weight sharing (≤64 graphs). "One static scale is provably sufficient" is false; only a
   √D bound is provable. Patent claim A as drafted is at risk from HTG.
6. **The corpus's §6 "undeployable" verdicts on per-timestep scales are wrong for few-step models**, pending
   confirmation that per-graph activation encodings may differ over shared weights.
7. **The compile-time-adaptivity thesis** is a framing, not a finding. "Forbids" should read "restricts to
   graph granularity". I6 is engineering.
8. **Other minor items:**
   - Tiled decoding: not novel.
   - P8: dead.
   - P7: weak.
   - I5's independence claim: false as stated.
   - EdgeDiT teardown: must drop "vs FID 2.27" and the unsourced "excludes sampling" line.
   - AI Hub decoder share: ignores CFG.

## What I still defend (the programme, re-based)
- **The diagnosis is right, and better evidenced than the corpus knew.**
  - On Hexagon, attention costs ~3× per FLOP at model level, stable over 512²–2048².
  - Attention reaches 60% of SD3.5-M runtime at 1024² and 86% at 2048² (dit.xpu).
  - A large precision-invariant term exists at the best deployed operating point.
  - The vendor is spending silicon on exactly these two items.
- **The best new design rule: softmax cost ∝ S²·H, so fewer, wider heads.** It is cheap to test,
  hardware-specific, and absent from the corpus.
- **Re-centre P1 on the diagnostic atlas + M2 (bounded modulation) + I2 (detimestepped head, which also
  explains FraQAT's A16 last layer).** Benchmark it against the *right* baseline: per-step graphs with
  shared weights.
- **The first paper is a measured cost model on QNN.** Three microbenchmarks (S-sweep, head-dim sweep,
  A8/A16 per-op profile of SANA at two resolutions) settle F1–F3 and supply every number above. It needs
  no training.
