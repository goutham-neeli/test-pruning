# Patent Angles
### Claim shapes, ranked by strength; plus the freedom-to-operate picture

> ⚠️ **REVISED 2026-12-03 after adversarial debate — see [`09_debate_revision.md`](09_debate_revision.md).** claim A (modulation folding) is weakened — per-step weight sets break QNN/AI Hub weight sharing and HTG is close prior art; **claim C (tiling) is anticipated** by fused-layer CNN tiling (MICRO-49 2016) and shipped VAE tiling — only a bounded-receptive-field-by-design limitation survives; check US10726330B2.

> Not legal advice — I'm not a patent attorney, and anything here needs a real prior-art search
> through a patent database (USPTO/EPO/Espacenet full-text, not just arXiv) before filing.
> What follows is claim *shaping*: which of the research ideas have the structure that makes a
> defensible claim, and how to phrase them so they read on real products.

---

## 1. What makes a strong claim in this specific space

A patent in on-device generative AI is valuable when it is:

1. **Structural, not statistical.** "A model trained with loss X" is hard to detect and harder to
   enforce. "A compiled graph in which the conditioning-modulation operator is absent and
   conditioning is instead represented in per-step weight tensors" is **inspectable in a shipped
   binary.** Prefer claims that read on the *artefact*, not the training run.
2. **On the deployment path, not the research path.** Claims that read on *compilation* and
   *inference* catch everyone who ships; claims that read on *training* catch only the model
   author.
3. **Independent of the specific model.** Claim the mechanism over "a conditional generative
   neural network", not over "a diffusion transformer with 20 single-stream blocks".
4. **Measurable.** If an examiner (or an opponent) can't tell whether a product practises the
   claim, the claim is weak.

Your three strongest assets are **(a)** the fold/stationarity mechanism, **(b)** bounded-footprint
tiled decoding, and **(c)** the integer-only discrete-generation pipeline. All three are structural,
inspectable, and sit on the deployment path.

---

## 2. Claim skeletons, ranked

### A. Conditioning-invariant quantisation via modulation folding (from P1-M1) — **strongest**

*Independent claim (method, inference/compilation):*
> A method of preparing a conditional generative neural network for fixed-point inference on a
> processor supporting static quantisation, the network comprising at least one layer in which an
> input activation is modulated by an affine transform whose parameters are derived from a
> conditioning value, the method comprising: determining a predetermined finite set of conditioning
> values to be used at inference; for each conditioning value in the set, computing a modified
> weight tensor by combining the weight tensor of a linear layer succeeding the modulation with the
> scale component of the affine transform, and a modified bias from the shift component; replacing
> the modulation operator and its parameter-generating sub-network with a selection among the
> modified weight tensors; and assigning to each activation tensor entering a quantised layer a
> single static quantisation scale.

*Dependent claims to add:*
- …wherein a subset of layers is selected for said combining according to a measure of variation
  of the scale component across the set of conditioning values (**this is your top-K criterion —
  claim it, it's the practical core**).
- …wherein the modified weight tensors are represented as a shared base tensor plus a per-value
  low-rank residual (the memory-feasible variant).
- …wherein the conditioning value is a diffusion/flow timestep and the set has cardinality ≤ 8.
- …wherein the quantisation is per-tensor for activations and per-channel for weights.
- …system/CRM claims mirroring the method; plus a claim on the *compiled graph* itself
  (absence of the modulation operator + presence of per-step weight selection).

**Why it's strong:** structural, inspectable in a shipped model, reads on any few-step on-device
diffusion deployment, and the obvious workaround (keep modulation, use per-timestep scales) is
exactly what the NPU forbids.

### B. Range-constrained conditioning modulation (from P1-M2) — **strong, broader, more attackable**

> …wherein the scale component of the affine modulation is parameterised as a bounded function of
> the conditioning embedding such that its deviation from unity is constrained to a predetermined
> interval, whereby the dynamic range of activations entering quantised layers is invariant to the
> conditioning value within a bound.

Broader than A and cheaper to practise, but closer to known art (bounded activations, ReLU6,
h-swish, weight/activation clipping for quantisation). File it, expect narrowing.

### C. Bounded-working-set tiled latent decoding (from P4) — **strong and very practical**

> A method of decoding a latent representation to an image on a processor having an on-chip memory
> of bounded capacity, comprising: partitioning the latent representation into tiles; selecting the
> tile size such that the tile together with a halo region determined by the receptive field of the
> decoder has a working-set size not exceeding said capacity; decoding each tile independently; and
> compositing, wherein the decoder has been trained by distillation from a reference decoder so as
> to preserve the latent space of said reference decoder.

Dependent claims: halo derived from accumulated receptive field per stage; schedule chosen to keep
peak *live feature-map* footprint (not parameter count) under the bound; selection of upsampling
operators by on-chip-cost criterion; quantisation of the decoder with colour-fidelity constraint.

**Why it's good:** this is a real, recurring product failure (Neodragon's 226 M decoder was
*unrunnable*; Qualcomm's measured VAE decode is 392 ms vs 255 ms per UNet step), and the claim is
an engineering artefact rather than a training trick.

### D. Integer-only discrete generative pipeline (from P6) — **good, speculative**

> Integer-only generative image synthesis wherein a fixed-length field of discrete tokens is
> refined over a predetermined number of passes of a statically compiled graph, each pass
> committing a subset of token positions by an argmax over logits, such that quantisation error in
> a pass does not propagate into the state consumed by subsequent passes.

File only after E6 confirms the robustness hypothesis. The "quantisation error does not propagate"
limitation is the inventive heart — it's a *reason*, which examiners like, and it distinguishes
cleanly from continuous diffusion.

### E. NPU cost-model-driven architecture selection (from P2) — **weak as a standalone**

Hardware-aware NAS has heavy prior art (APQ, BatchQuant, JAQ, SimQ-NAS, S3NAS, EdgeTran, and
EdgeDiT itself). Don't claim "we searched with a latency objective". If you file anything here, claim
the **specific cost function** (vector-unit op count + achievable activation bit-width +
on-chip working-set bytes as joint objectives) and the **resulting architecture**, not the search.

### F. Portability-hardened operator selection (from P7) — **moderate, unusual, possibly valuable**

> Selecting, for a generative network intended for deployment across a plurality of integer
> accelerators having differing kernel implementations, operators whose fixed-point semantics are
> invariant across said accelerators, such that outputs for identical inputs and seeds agree within
> a bound.

Unusual framing, little prior art, and genuinely matters to anyone shipping on both Qualcomm and
Exynos. Worth a provisional.

---

## 3. Freedom-to-operate: who is already filing here

Assume the following are active filers in exactly your space and search them specifically:

- **Qualcomm** — Neodragon (ICLR 2026) is Qualcomm AI Research; they publish *and* patent on-device
  diffusion, Hexagon scheduling, AIMET-adjacent quantisation. Highest overlap risk.
- **Samsung** — two separate groups publishing here: **Samsung RI Bangalore** (EdgeDiT; "Fixed-Size
  Reusable Structures" with IIT Bombay) and **Samsung AI Center Cambridge** (FraQAT, W4A8 SANA on
  HTP). FraQAT is the nearest neighbour to P1 — **read its claims, not just its paper.**
- **Snap** — SnapFusion / SnapGen / SnapGen++ / BitsFusion. Architecture + step-distillation claims.
- **Google** — MobileDiffusion, "Speed Is All You Need" (GPU-aware on-device optimisations).
- **Apple** — STARFlow/TarFlow, ANE deployment, CoreML quantisation.
- **Nota AI** (with Samsung) — EdgeFusion, shipping in Exynos 2600 / Galaxy S26.

**Practical implication for P1:** FraQAT already publicly establishes *"edge devices only support
static quantisation"* as the motivating constraint and solves it by QAT. Your differentiator must
be stated sharply and early: **they change the training; you change the graph.** Make sure your
independent claim recites the *absence of the modulation operator from the compiled graph* and the
*per-conditioning-value weight tensors* — features FraQAT does not have.

---

## 4. Filing strategy

1. **File provisionals on A and C first.** They're the most structural, the most inspectable, and
   the least dependent on experiments you haven't run yet. A provisional buys you 12 months to get
   E2/E5 data in.
2. **A and C can be reduced to practice quickly** (E2 is training-free; E5 is a week), so you can
   convert with real data rather than speculation.
3. **Publish and file in the right order.** A disclosure before filing can sink the patent in
   jurisdictions without a grace period. Co-ordinate with whoever handles IP at your employer
   *before* you put E1/E2 figures on arXiv.
4. **Keep an invention-disclosure log now.** Dated entries for each mechanism, with the reasoning,
   are cheap insurance and useful for inventorship questions later.
5. **Don't over-file on E (NAS) or on anything that's purely a loss function.** Low value, real cost.

---

## 5. One-line summary of the IP position

> The patentable surface is where **architecture meets the compiler**: mechanisms that change what
> the compiled integer graph *contains*. That is precisely the gap between the model-design papers
> (Snap, Samsung RIB) and the quantisation papers (Samsung Cambridge, academia) — and it is the gap
> your job sits in.
