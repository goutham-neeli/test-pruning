
# The corpus under review

Files under /home/gtm/research/ . Read with Read/Bash/Grep. **DO NOT EDIT ANY FILE** - analysis only; the
orchestrator writes the revision.

  HANDOFF.md                 brief, decisions on record, caveats (section 8)
  00_EXECUTIVE_SUMMARY.md    thesis + proposals ranked
  01_npu_cost_model.md       FOUNDATION: "Facts" #1-#8 about Hexagon/Exynos + design rules R1-R7
  02_prior_art_ondevice.md   mobile text-to-image prior art, teardowns, gaps H1-H6
  03_prior_art_paradigms.md  nine generative paradigms + compute-shape table
  04_research_proposals.md   proposals P1-P8
  05_experiment_plan.md      experiments E0-E6
  06_patent_angles.md        patent claim skeletons A-F
  07_lvm_directions.md       wider LVM axes L2-L7
  08_deep_dive_ideas.md      ideas I1-I8 + corrections + "compile-time adaptivity" thesis
  papers/BIBLIOGRAPHY.md     ~70 annotated papers
  papers/<arxiv-id>.txt      pdftotext of 69 papers - GREP THESE TO VERIFY EVERY CITED NUMBER
  papers/hotchips2023_hexagon_npu.txt  Qualcomm's own 2023 Hexagon deck (primary, but v73-era)
  papers/flux2_klein_kv_cache.md       Black Forest Labs' official klein-9b-kv doc

# Audience

An engineer who quantises SDXL / FLUX.2-Klein via Qualcomm AIMET, converts with QNN, deploys on
Qualcomm Hexagon and Samsung Exynos NPUs. Wants papers and patents. Has 4xH100 (cannot pretrain a
T2I model from scratch), phones, both vendor toolchains, and an existing optimisation library
("lvm-optimizer") with FORA / ZEUS / step_cache / cfg_cache / prompt_cache / mod_cache /
controlnet_cache / SDTM token-merging already implemented.

# Tags used in the corpus
[MEASURED] published measurement + citation. [DERIVED] arithmetic from a measured fact.
[HYPOTHESIS] needs the bench. [GAP] claimed absence in the literature.

# ALREADY ESTABLISHED - do not spend effort re-deriving these

The orchestrator has already verified and will fix these; build on them, don't rediscover them:

(a) The claim "the precision ladder is exhausted at A8W4" is WRONG as stated. It came from
    Qualcomm's Hot Chips **2023** deck (A16W16/A16W8/A8W8/A8W4), which is v73-era. Qualcomm's
    current public spec says "Support for INT2, INT4, INT8, FP8 and FP16" and does NOT break out
    activation vs weight precision. A v79 FP8 path exists and is validated for diffusion
    transformers on SM8750, but it is "activation.hf weight.f8" = FP8 WEIGHTS with FP16
    ACTIVATIONS, FP32 accumulate - a weight-side format, not a sub-A8 activation path.
    Careful surviving statement: activations appear to be 8/16-bit; sub-8-bit formats are
    weight-side. The Amdahl argument is precision-INDEPENDENT and in fact strengthens: improving
    GEMM precision never shrinks non-GEMM time, so the non-GEMM share only rises.
(b) Qualcomm's next-gen NPU adds a "50% larger NPU memory subsystem [to keep] more model state,
    activations and intermediate tensors on-chip" - independent vendor corroboration of the
    on-chip-residency thesis (Fact #3).
(c) Qualcomm's next-gen NPU adds an "Element Accelerator, a dedicated block for transformer
    workloads" alongside scalar/vector/matrix units. HVX currently executes softmax, LayerNorm,
    GeLU/SiLU - i.e. exactly the non-GEMM majority. This is a strategic risk: hardware may fix the
    bottleneck the corpus proposes to fix architecturally.
(d) Known caveats already recorded in HANDOFF.md section 8 and 08_deep_dive_ideas.md section 0 are
    LOW VALUE to re-report. Read them first so you don't waste a finding.

# Ground rules

1. VERIFY, don't speculate. The paper texts are on disk. grep them. If the corpus says
   "softmax is 1.87ms of a 2.76ms kernel [arXiv 2610.40039]", open papers/2610.40039.txt and check
   both the number AND whether it means what the corpus claims (same device? same precision? same
   sequence length? measured or projected?).
2. Every prior-art claim MUST carry a specific arXiv ID or venue+title you have ACTUALLY SEEN - in
   the corpus, in a paper's references, or via WebSearch. **Fabricating a citation is the worst
   possible failure here.** If you suspect prior art but cannot confirm it, say exactly that.
3. Re-derive every [DERIVED] number yourself. Arithmetic is where errors hide.
4. Be concrete. "May not be novel" is useless. "Anticipated by arXiv XXXX.XXXXX section 4.2, which
   does exactly the fold in P1-M1" is gold.
5. Codebases and vendor docs count as prior art. Something shipped in diffusers/ComfyUI or by a
   vendor is not novel even if no paper exists.


# Priority order - spend your effort here, in this order

## TIER 1 - load-bearing. If these are wrong, most of the corpus collapses.

**F1. The Amdahl decomposition** (01_npu_cost_model.md section 7.2; also HANDOFF.md section 4).
From FraQAT's 66ms (A8W4) vs 95ms (A16W4) on SANA-600M, the corpus solves G+N=95, 0.5G+N=66 to get
GEMM=29ms (44%) and non-GEMM=37ms (56%), then claims "up to 2.3x" headroom.
 - Verify the 66/95 numbers from papers/2510.14823.txt. SAME model, resolution, step count, device?
   Is activation precision the ONLY difference? The corpus notes the last layer stays W4A16 in both
   - does that break the clean 2x-on-GEMM assumption?
 - The split assumes non-GEMM time is INVARIANT to activation bit-width. Defensible? Requant work,
   HVX vector throughput on 8- vs 16-bit lanes, and DMA volume all plausibly change. Work the
   alternatives. Does 56% survive? What is the honest error bar?

**F2. The VTCM token budget** (Fact #3). "8 MiB TCM vs 24.0 MiB of K/V in SD3.5-Medium" yielding a
"~1-2k token" design budget, and the derived table.
 - Verify the 24.0 MiB figure from papers/2611.19261.txt: per layer? what resolution? precision?
 - **The crux: does K/V actually need to be VTCM-RESIDENT?** Tiled/streaming FlashAttention
   explicitly does not require that - it streams K/V tiles through on-chip memory. dit.xpu
   (papers/2611.19261.txt) schedules around exactly this. If residency is a soft constraint rather
   than a hard one, the "token budget" is a bandwidth statement dressed up as a capacity limit, and
   design rule R2 plus large parts of I1, I4, L2 and L3 inherit the error. Settle this carefully.

**F3. The attention cost ratio** (Fact #1). "A FLOP in attention costs ~6-7x a FLOP in a weight
GEMM", derived from softmax 1.87ms on HVX vs matmul 0.28ms on HMX in one FlashAttention kernel.
 - Is that a legitimate per-FLOP claim, or does it conflate a per-kernel latency ratio with a
   per-FLOP cost ratio? Do the actual FLOP counts of the two parts support the ratio? At what
   sequence length was it measured, and does the ratio hold at S=1024 (SANA-like)?

**F4. P1's folding algebra** (04_research_proposals.md P1-M1; 08 section 3).
"y = W(gamma(t).LN(x) + beta(t)) = (W diag(gamma(t))) LN(x) + W beta(t)", folded per timestep for a
few-step model.
 - Does the identity hold in REAL architectures? Check: is the layer right after modulation always
   a plain linear? What about modulation gating the residual branch OUTPUT rather than the input;
   QK-norm between modulation and the QKV projection; RMSNorm with learned scale; FLUX.2-Klein's
   fused single-block to_qkv_mlp_proj. Enumerate where the fold is INVALID.
 - Memory: K folded weight sets at K=4 and K=8 for a real model. Does the top-K-layer mitigation
   actually hold, or collapse?
 - NOVELTY, search hard: folding conditional modulation into weights; per-timestep weight sets /
   timestep experts (eDiff-I, MoDE, Switch-DiT, T-Stitch); SmoothQuant-style per-input-channel
   folding applied to AdaLN; "quantisation-friendly architecture" for diffusion; bounded/clipped
   modulation. The fold is an obvious enough algebraic observation that it may sit in a paper or a
   codebase already.

## TIER 2 - the flagship new idea.

**F5. I1 "caching is not free"** (08_deep_dive_ideas.md section 2). THE CRUX, and the orchestrator
suspects this idea may be fatally flawed - test it honestly:
Caching reference K/V replaces RECOMPUTING those tokens. The corpus compares caching's DMA cost
(~9.3 ms/step to stream 629MB) against recompute's compute cost. **But recompute also lengthens the
sequence, which means the same K/V must still be materialised and streamed through VTCM that step.**
If recompute pays the same (or a larger) memory-traffic bill, the DMA term largely cancels and the
whole argument evaporates. Build the honest both-sides cost model:
  cache   = DMA(stored KV) + attention over full length
  recompute = DMA(weights, already paid) + extra FLOPs for ref tokens + materialise same KV + attention
Does caching actually lose on an NPU? Also verify S_ref, D and L for the **klein-9b-kv** variant
(the corpus admits it used Klein-base-4B numbers), and check whether the mobile-NPU systems papers
already in the corpus (2611.19261 dit.xpu, 2606.13740, 2610.16244) implicitly answer this.

**F6. The "compile-time adaptivity" thesis** (08 section 1) - the intellectual spine of the corpus.
"Static NPU graphs forbid runtime adaptivity." Is that true in 2026? QNN supports multiple graphs
per context, some dynamic-shape support, and host-side orchestration between graph calls is
trivial. If the constraint is softer than claimed, the thesis is a strawman and I6 reduces to
routine engineering. Investigate what QNN/SNPE/AIMET actually support.

## TIER 3 - cover as budget allows, briefly.

**F7.** P2/P3/P8: is the EdgeDiT teardown (02 section 2.2) FAIR? Verify against
papers/2603.28405.txt - if it overstates, the user gets embarrassed in review. Does P3's
"wider/FFN-heavier/shallower wins at iso-latency" actually follow, worked on a concrete example at
S=1024? Does the GDN negative result in papers/2610.40039.txt legitimately generalise to SANA's
ReLU-linear attention (R7 depends on it)? Is P8 dead on arrival (6 MiB at INT4 = ~12M params)?

**F8.** P4/I7/I8 decoder: is tiled VAE decoding novel AT ALL? It ships in diffusers/ComfyUI/A1111
as "VAE tiling" and in Turbo-VAED / Flash-VAED. Does patent claim C survive? Compute the actual
receptive field of a real decoder (SDXL VAE, SANA DC-AE, AutoencoderKLFlux2) - is I8's
"hundreds of pixels" premise even true? Is the Qualcomm AI Hub SD1.5 component breakdown
(11.371 / 255.354 / 392.074 ms) apples-to-apples?

**F9.** P5/P6 paradigms: the central hypothesis is "masked discrete generation tolerates low
activation precision better than continuous diffusion, because argmax commitment stops error
accumulating." Counter-arguments to develop: masked diffusion commits EARLY and IRREVERSIBLY, so a
flipped argmax is permanent ("error locking" is documented); logit margins may be small precisely
where the model is uncertain; continuous diffusion has self-correcting dynamics. Which way does it
go? Critically: the corpus itself cites MASQ (arXiv 2605.23226, "stage-wise multi-precision
quantization for masked diffusion") - does that paper already answer this and void the [GAP]?
Also: is "normalizing flows are worst for an integer NPU due to fragile invertibility" right? Check
papers/2506.06276.txt - is the inverse actually used at sampling time?

**F10.** L3/L2/I4/I5/P7: after ToPi, OminiControl2, KV-Edit, SpecEdit, SAKURA and BFL's shipped
klein-9b-kv, is anything left of L3 beyond a paragraph? Is P7 ("same model, two NPUs, different
image") publishable or a boring known consequence? Does I5's claim that weight quantisation is
independent of activation precision hold, given AdaRound/GPTQ weight rounding depends on activation
statistics?
