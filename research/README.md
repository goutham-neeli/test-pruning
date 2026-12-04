# Research: NPU-Aware Generative Models
**Started 2026-12-02.** Deep literature review + research directions for on-device-aware diffusion
architectures and new image-generation paradigms, targeting Qualcomm Hexagon and Samsung Exynos NPUs.

> **Starting cold, or handing this to someone else? Read [HANDOFF.md](HANDOFF.md) first.** As of
> 2026-12-04 it is scoped to the two original directions (NPU-aware diffusion architecture, new
> generation paradigm) and folds in the debate verdicts. The previous broader version is in
> [`archive/`](archive/).

## Read in this order

0. **[HANDOFF.md](HANDOFF.md)**: brief, decisions, what the NPU penalises, the programme, run order, caveats.
0. **[09_debate_revision.md](09_debate_revision.md)**: post-debate verdicts; supersedes `00`–`08`. Transcripts in [`debate/`](debate/).
1. **[00_EXECUTIVE_SUMMARY.md](00_EXECUTIVE_SUMMARY.md)** — the thesis, the eight proposals ranked,
   and what to run next week. Pre-debate; its headline numbers are superseded by `09`.
2. **[01_npu_cost_model.md](01_npu_cost_model.md)** — the technical foundation: 8 measured facts
   about what actually costs time on a Hexagon-class NPU, and the 7 design rules that follow.
3. [02_prior_art_ondevice.md](02_prior_art_ondevice.md) — Direction 1: who has done what, teardowns
   of the three closest competitors, 6 ranked gaps.
4. [03_prior_art_paradigms.md](03_prior_art_paradigms.md) — Direction 2: the nine live paradigms,
   their compute shapes, and what's actually unclaimed.
5. **[04_research_proposals.md](04_research_proposals.md)** — the eight concrete paper/patent
   proposals, with the prior art each must beat.
6. [05_experiment_plan.md](05_experiment_plan.md) — E0–E6 in run order, with success criteria.
7. [06_patent_angles.md](06_patent_angles.md) — claim skeletons and freedom-to-operate.
8. **[07_lvm_directions.md](07_lvm_directions.md)** — the wider LVM space: editing, streaming
   video, unified understanding+generation, world models. Six live axes, ranked, plus competitive
   intel on Samsung RIB's two-paper programme.
9. **[08_deep_dive_ideas.md](08_deep_dive_ideas.md)** — second pass: **I1–I8** concrete
   mechanisms, the *compile-time adaptivity* thesis, plus one retracted claim and three ideas
   killed on prior art.
10. [papers/BIBLIOGRAPHY.md](papers/BIBLIOGRAPHY.md) — ~70 annotated papers; PDFs + text
   extractions in `papers/`, plus the Qualcomm Hot Chips deck and the FLUX.2-Klein KV-cache doc.

## The thesis (revised after the debate)

On a mobile NPU, latency is shaped by things FLOP counts can't see:
- a precision-invariant term that is large but must be measured;
- fixed per-op overhead that dominates at small token counts;
- softmax cost that scales with head count;
- an order-of-magnitude penalty for data-dependent structure that isn't fixed at compile time.

The earlier "56% non-GEMM, worth 2.3×" headline is unidentified (≈20–85%); see `09` §2.3.

## Conventions

Facts are tagged `[MEASURED]` (published measurement + citation), `[DERIVED]` (arithmetic from a
measured fact), `[HYPOTHESIS]` (needs the bench), `[GAP]` (claimed absence in the literature).
Keep these tags when editing — the distinction is the whole value of the documents.

## State of the art to beat

**SANA-600M, static A8W4, 66 ms/forward-step, Snapdragon 8 Elite HTP (Samsung S25U), at 512² (256
tokens)**: FraQAT, arXiv 2510.14823. At A16W4 the same model is 95 ms. There is no public QNN INT8
number for a 1024² MMDiT; the researcher's own Klein and SDXL measurements are the reference.
