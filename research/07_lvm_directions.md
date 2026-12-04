# Broader LVM Research Directions
### Seven axes beyond the original two, researched 2026-12-02

> ⚠️ **REVISED 2026-12-03 after adversarial debate — see [`09_debate_revision.md`](09_debate_revision.md).** **L3 is demoted to a paragraph**; L2 loses its VTCM framing (demoted); L4 is gated on test N3; L5 may revive via overhead-amortised batching (N1a), not the retracted tile argument.

> `01`–`06` scoped the problem narrowly: **NPU-aware text-to-image diffusion architecture**. This
> file widens it to Large Vision Models generally — video, editing, unified understanding+generation,
> world models — and reports what is open in each. Same tagging convention:
> `[MEASURED]` / `[DERIVED]` / `[HYPOTHESIS]` / `[GAP]`.

---

## 0. Two things the wider search changed

### 0.1 Your direct competitor has a *programme*, not a paper

**Samsung Research Institute Bangalore** has at least two 2026 papers in exactly your space, with
overlapping author lists (Vajrala, Kodavanti, Arveti, Miriyala):

- **EdgeDiT** (`2603.28405`) — hardware-aware DiT for Hexagon + ANE. The architecture piece.
- **QUAD** (`2603.29535`) — *"Quantization with Unified Adaptive Distillation to enable multi-LoRA
  based one-for-all Generative Vision Models on edge"*. The deployment piece. And note the
  abstract's own phrasing: *"deploying **Large Vision Models (LVMs)** for such tasks on
  resource-constrained devices"* — your exact framing.

QUAD's idea: **treat LoRA weights as runtime inputs rather than baking them into the compiled
graph**, so tasks switch without recompilation, plus QAT that aligns multiple LoRA adapters under a
**shared quantisation profile**. Result: **6× memory and 4× latency improvement**, deployed on
**Galaxy S25** NPU across multiple chipsets. `[MEASURED: arXiv 2603.29535]`

**Implication.** The obvious "multi-task LVM serving on mobile NPU" paper is taken, by the team you
are competing with, three months after EdgeDiT. Treat them as fast-moving and pick axes they
haven't covered. Also: QUAD is *good* work (unlike EdgeDiT), so read it properly.

### 0.2 Correction to the Neodragon numbers in `02`

I need to sharpen what I wrote earlier. Neodragon's headline **"49 frames @ 640×1024 in 6.7 s"**
unpacks as: `[MEASURED: arXiv 2511.06055]`

- generation happens at **[49×320×512]**; 640×1024 is the result of **2× supersampling** by
  QuickSRNet at the end (which adds only 5 ms);
- the platform for the 6.7 s figure is **Snapdragon X Elite** — a *laptop*-class part, not a phone;
- the **unoptimised** pipeline took **~3 minutes** for the same 2-second video;
- MMDiT alone accounted for **118.4 s** of end-to-end latency at **480 NFEs** before step
  distillation (and 184.2 s → 118.6 s from block pruning alone);
- the TinyAEHV decoder decodes [49×320×512] in **143 ms**.

So mobile-phone-class video generation is *less* solved than the abstract suggests. Useful when you
position against it — and essential if you ever benchmark against that 6.7 s.

### 0.3 Also now in the picture

- **MobileWan** (`2607.06173`) — Wan2.2 **5B** on a **Snapdragon 8 Gen 5 NPU**. Learned
  self-attention **head pruning** + a **fully recurrent linear/softmax hybrid** self-attention that
  turns the DiT into a chunk-wise autoregressive **RNN** at inference: local softmax attention for
  the current chunk, causal linear attention for long-term context. The most architecturally
  ambitious mobile video work out there.
- **Mobile-O** (`2602.20161`) — unified multimodal understanding **and** generation on a phone,
  **~3 s per 512×512 image on iPhone**.
- **MoI-Bench** (`2610.37599`) — a benchmark for image generation *and editing* **on mobile**:
  64 subtasks, 1150 samples, 16 operations × 8 visual targets, plus **MoI-Eval** and — unusually —
  a **baseline on-device deployment protocol** that scores *deployability*, not just quality.
  **Use this as your evaluation standard**; it saves you inventing one and makes results comparable.
- **LightVAE** (`2610.14726`) / **H3AE** / **Turbo-VAED** — video autoencoders that attack exactly
  the conv3D problem. LightVAE *"reparameterises eligible causal Conv3D layers into an aggregate
  spatial response and a difference-driven temporal correction"* — i.e. the operator-substitution
  trick from P4, already done for video VAEs. Read before proposing P4 for video.
- **MoWorld** (`2607.06216`) — billed as the first real-time NPU world model, **50 FPS**. But the
  NPU is a **Huawei Ascend 910C CloudMatrix384** — a *datacenter* NPU, 14B MoE. **Mobile** world
  models remain open.

---
## 1. L3 — On-device editing and in-context conditioning ⭐ *now the top axis*

### The claim
Editing — object removal, background replacement, prompt-guided transformation — **is the actual
shipping product** (Galaxy AI, iOS photo tools), not text-to-image. And editing has a compute shape
that breaks the NPU budget in a specific, unaddressed way: **reference-image conditioning multiplies
the token count**.

### Why it's distinct from T2I
In-context editing (FLUX.1 Kontext, Qwen-Image-Edit) concatenates the reference image's tokens with
the generation tokens. `[DERIVED]` That **doubles or triples S**, and since the attention working
set scales with `S`, it blows straight through the VTCM envelope derived in
`01_npu_cost_model.md` Fact #3 — the regime where latency goes superlinear. **A model that fits
on-chip for T2I does not fit for editing.** Nobody has stated this, and it reframes editing as a
memory-hierarchy problem rather than a quality problem.

### What's taken, what's open
- Taken: **QUAD** (multi-LoRA task switching on Galaxy S25), **MoI-Bench** (evaluation + a
  deployability protocol), **SpecEdit** (`2605.02152`, training-free acceleration via semantic
  locking, 10×/7× on Qwen-Image-Edit / FLUX-Kontext), **Token Pruning for In-Context Generation in
  DiTs** (`2602.01609`), **SAKURA** (`2610.29733`, KV-state serving under rate adaptation for
  private phone image editing).
- `[GAP]` Open: **nothing is NPU-aware.** Token pruning for in-context generation exists but is
  driven by attention scores, not by an on-chip-memory budget. The obvious synthesis:
  **prune reference tokens until the attention working set is VTCM-resident, and choose which to
  keep by on-chip cost rather than by attention score.** That is a clean, cheap, defensible
  contribution that falls directly out of Fact #3.
- `[GAP]` Also open: editing demands **spatial fidelity in the unedited regions**, which is exactly
  where static A8 produces visible colour shift and banding. GenEval-style metrics don't capture it,
  and `01` Fact #7 predicts it bites hardest in the decoder. **"Quantisation artefacts in
  identity-preserving regions"** is a real, unmeasured failure mode with an obvious metric
  (PSNR/ΔE restricted to the unedited mask).

### Risk / effort
**Low risk, moderate effort, and the most product-relevant axis here.** Natural extension of P1 + P4
rather than a separate programme. Good patent surface, because editing features actually ship.

**Venue.** CVPR/ICCV, or an embedded/MAI workshop plus a patent.

---

## 2. L2 — Streaming / causal video generation on an NPU

### The claim
Autoregressive video diffusion has the **LLM compute shape** — causal attention, per-chunk fixed
graph, rolling KV cache — which is simultaneously the *best* fit for a statically compiled NPU graph
and the *worst* fit for 8 MiB of VTCM. That collision is unstudied.

### State of the art
Self-Forcing (real-time streaming at **17 FPS**, GPU), Causal-rCM, Diagonal Distillation,
Matrix-Game 4.0, Knot Forcing, plus a cluster of KV-cache papers for AR video diffusion
(`2601.21896`, `2609.32540`, `2611.11452`). On mobile: **MobileWan** (Wan2.2 5B on Snapdragon 8
Gen 5, recurrent linear/softmax hybrid), S2DiT, CineMobile, HeteroVDiff.

### The specific openings
- **`[DERIVED]` The KV-cache × VTCM collision.** `01` Fact #3 showed one layer's *image* K/V in
  SD3.5-Medium is 24 MiB against 8 MiB of TCM. A *video* rolling KV cache is far larger. Every
  mobile AR-video design therefore has to answer a question nobody has posed properly: what is the
  **VTCM-feasible chunk size × context length × channel width** envelope? That's the video
  analogue of the token-budget table in Fact #3, it's pure derivation plus microbenchmarking, and it
  would be immediately useful to anyone building in this space.
- **`[MEASURED]` The hidden N+1 cost.** AR video diffusion needs *"an additional clean-context
  encoding pass after the denoising steps of each chunk, so an N-step causal diffusion model
  effectively costs N+1 NFEs per chunk."* On a device where each graph launch has fixed overhead,
  that +1 is proportionally worse than on a GPU. Unaddressed.
- **`[HYPOTHESIS]` MobileWan's recurrent reformulation may fight the hardware.** ⭐ Converting the
  backbone to a chunk-wise RNN with causal linear attention creates exactly the pattern the Hexagon
  measurement study flags: a chunked recurrence whose activations depend on earlier chunks produces
  **double-activation GEMMs**, forcing HVX to transpose and repack operands before every GEMM, with
  **HMX utilisation measured at 3.8–3.9%** `[arXiv 2610.40039, Finding #4]`. Does MobileWan's hybrid
  escape this because its linear-attention state is small (SANA-like, `d×d`), or does it hit the
  wall? **This is the cheapest sharp experiment in this file** — no training, one microbenchmark —
  and either answer is publishable. You are one of very few people who can run it.

### Risk / effort
Medium-high effort if you build a model; **near-zero if you stick to the two measurement
contributions above**, which is what I'd do. Crowded enough that competing on model quality is a
bad trade.

---

## 3. L4 — Unified understanding + generation on one NPU

### The claim
A unified model has **two incompatible compute shapes in one weight set**, and no one has designed
for that. Understanding is **prefill-shaped**: one large parallel pass, GEMM-dominated, fairly
tolerant of A16. Generation is **iterative-shaped**: N passes, different working set, and (per `01`
Fact #5) needs A8 to be fast but is the harder thing to quantise. **One compiled graph cannot be
optimal for both.**

### State of the art
Mobile-O (~3 s per 512² on iPhone), SenseNova-U1, Flash-Unified (`2603.15271`, training-free
task-aware acceleration for native unified models), plus the broader unified-model literature.

### The open questions
- `[GAP]` **Phase-conditional static quantisation.** ⭐ This is the good one. Understanding and
  generation have different activation statistics over a shared backbone, but **the phase is known
  at graph-selection time, not per-step** — so *phase*-conditional static scales are **deployable**,
  unlike the *timestep*-conditional scales that `01` §6 rules out. That makes this a tractable and
  genuinely novel variant of P1, with the same folding algebra and none of the per-step weight
  blow-up.
- `[GAP]` **Two graphs, one weight set.** Can you compile two graphs over shared weights (one
  prefill-shaped at A16, one iterative at A8) without duplicating the weights? Natural sequel to
  QUAD's "LoRA weights as runtime inputs" trick — and a way to build on their result rather than
  compete with it.
- `[HYPOTHESIS]` For a *unified* model the generation side may be better served by the **discrete**
  paradigm (P6), because the understanding side already has a discrete token interface. That would
  make the discrete-generation bet (`03` §4.1) strategically, not just numerically, correct.

### Risk / effort
Medium-high. The most forward-looking axis — it's where the product goes in 2–3 years — but needs
more infrastructure than L3. **The phase-conditional-quantisation sub-problem is extractable and
cheap**, though, and could be done as an extension of P1 without committing to the rest.

---

## 4. L5 — Test-time compute allocation under a *latency* budget

### The claim
All test-time-scaling work for image generation assumes effectively unbounded compute and optimises
*quality per sample*. On-device the budget is a hard **latency** (and peak-memory) ceiling set by
the product. Nobody has asked: **given 1 second on an NPU, what is the optimal allocation between
denoising steps, parallel candidates, and verification?**

### The NPU-specific twist that makes this more than a port
`[DERIVED]` **Batched candidates are disproportionately cheap on an NPU.** HMX computes in 32×32
tiles, and for a single-sequence FP16 GEMM *"the effective size of each compute tile is
[1,32]×[32,32]"* — **31 of 32 rows carry no useful content**, so the matrix unit runs at a fraction
of its roof. Generating N candidates as a batch fills those rows. So on an NPU, best-of-N may cost
far less than N× a single sample — the opposite of the GPU intuition, where a single large sample
already saturates the tensor cores.

That inverts the allocation calculus: **on a GPU you spend your budget on steps; on an NPU you may
be better off spending it on candidates.** If true it's a crisp, surprising, cheaply-demonstrated
result. (Caveat: CFG already gives you batch 2, and peak memory scales with N — both need measuring.)

### What exists
Verifier-Threshold (ICLR 2026, **2–4× compute reduction** at equal GenEval), Flash-BoN
(`2607.04461`), **Tiny Inference-Time Scaling with Latent Verifiers** (`2603.22492` — latent
verifiers are the on-device-feasible kind), PATTS, Inference-Time Compute Scaling for Flow Matching.
`[GAP]` **All GPU-framed; none budget-constrained; none on an NPU.**

### Risk / effort
**Low risk, low effort.** No training, public checkpoints, and the tile-utilisation measurement is
a day's work. Good second paper.

---

## 5. L6 — The video tokenizer / causal-conv3D problem

Keep this, but **narrow it** — the field moved while we were looking at images.

`[MEASURED]` Causal Conv3D is the acknowledged mobile blocker: Neodragon found *"the conv3D
operation is the primary bottleneck — an operation that is indispensable for causal video
auto-encoding"*, and its native 226M decoder could not fit at all. The responses are already
landing: **LightVAE** reparameterises causal Conv3D into an aggregate spatial response plus a
difference-driven temporal correction; **H3AE** targets high-compression mobile video AEs;
**Turbo-VAED** uses 3D depthwise-separable convs; **Flash-VAED** reports 27% end-to-end speedup.

`[GAP]` What's left that's specifically yours: **none of these is quantisation-aware or
VTCM-budgeted.** The decoder is where A8 shows up as visible colour shift and banding, and where
peak live feature-map footprint — not params — decides whether the graph compiles at all. So the
open version is *"a video decoder co-designed for bounded on-chip working set **and** static A8,
with colour fidelity as an explicit constraint"*. **Make this a section of P4, not its own
programme.** It also shares its quality metric with L3's unedited-region fidelity question.

---

## 6. L7 — Mobile world models / interactive generation

### Status: open, but early and expensive
`[MEASURED]` The real-time numbers are all on big iron: ABot-World-0 at 720p/16 FPS on an RTX 5090
(19 GiB VRAM, 1.2 s action-to-first-frame); a 5B latent diffusion model at 20 FPS on a **B200**
(~70 ms/step); **MoWorld at 50 FPS on a Huawei Ascend 910C CloudMatrix384** — a *datacenter* NPU
running a 14B MoE. Closest to the edge: a Doom prototype at ~160 ms backend latency on an M4 Pro.

`[GAP]` **Mobile-NPU world models do not exist.** The framing is attractive because the metric
changes: *"for interactive world models, **action-to-first-frame latency**, sustained throughput and
memory footprint are more meaningful than the number of denoising steps."*

### Honest assessment
High ceiling, high cost, and it depends on L2 being solved first (a world model is a streaming
causal video model with action conditioning). **A 2027 direction.** Worth tracking, not worth
starting.

---

## 7. Ranking, and how these compose

| | Axis | Novelty | Risk | Effort | Composes with |
|---|---|---|---|---|---|
| **L3** | **On-device editing / in-context conditioning** | ★★★★☆ | Low | Med | P1, P4; **most product-relevant** |
| **L5** | Test-time compute under a latency budget | ★★★★☆ | Low | **Low** | Standalone; the tile-utilisation result is a day's work |
| **L2** | Streaming video on NPU (KV × VTCM envelope; MobileWan vs HMX) | ★★★★☆ | Low *if measurement-only* | Low–high | P3; **cheapest sharp experiment in this file** |
| **L4** | Unified understanding + generation — *phase-conditional static scales* | ★★★★☆ | Med | High (sub-problem: low) | **P1 directly** |
| **L6** | Video tokenizer / conv3D | ★★★☆☆ | Low | Low-med | **Fold into P4** |
| **L7** | Mobile world models | ★★★★★ | High | Very high | L2; 2027 |

### The spine

With the energy axis out, the programme is tighter and tells one story:

> **On-device LVMs are bound by three resources — activation precision, vector-unit work, and
> on-chip memory — all three of which are properties of the compiled integer graph, and none of
> which any published architecture search uses as its cost function.**

Every live item above is an instance of that: L3 is on-chip memory under token inflation, L2 is
on-chip memory under KV growth, L4 is activation precision under two compute shapes, L6 is on-chip
memory plus precision in the decoder. P1–P4 remain the core.

### Revised sequence

```
Now         E1 (activation atlas) + E0 (baseline)        — unchanged, from 05_experiment_plan.md
Week 2–3    L2's MobileWan-vs-HMX microbenchmark — folds into E4, ~a day, sharp result either way.
Week 3–6    E2 (P1-M1 training-free fold) — still the first real result.
Month 2–4   E5 + L6 (decoder, incl. video) · L5 (tile utilisation + budgeted allocation — cheap)
Month 3–5   E6 (paradigm shootout) · L3 (editing: VTCM-budgeted reference-token pruning)
Month 6+    L4's phase-conditional quantisation as a P1 extension, or L3 in depth, depending on
            what your product roadmap needs.
```

**One cheap thing to do immediately:** adopt **MoI-Bench** (`2610.37599`) as your evaluation
standard for anything editing-related. It already has the deployability protocol, so your numbers
become comparable to other people's instead of bespoke.

---

## 8. Parked

- **Energy and thermal as an objective function** — researched, written up, then **dropped at your
  direction (2026-12-02): not a research interest.** Not revisited here. The underlying papers stay
  in `papers/BIBLIOGRAPHY.md` §F as context only, because they remain the best available source on
  sustained-load behaviour if a reviewer ever challenges a latency claim.
- **Multi-task / multi-LoRA LVM serving on mobile NPU** — taken by QUAD (§0.1). Build *on* it
  (L4's "two graphs, one weight set") rather than compete.
