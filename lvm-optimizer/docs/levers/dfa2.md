# `attention/dfa2`

DiTFastAttnV2 head-wise **arrow attention + cross-timestep caching** for the FLUX.2-Klein
transformer (ICCV 2025, arXiv:2503.22796). Post-training attention compression: per head,
per denoising step, each attention layer runs one of three methods, chosen by a calibrated
plan under an error budget.

## What it does

For each attention head at each step the plan picks one of:

- **full attention** (code `-1`) — no compression;
- **arrow attention** (code `> 0`, the window half-size) — local window for visual↔visual
  tokens, **full attention on every text-involving block**. On Klein the sequence is
  `[text(512), image]`, so the mask is
  `keep(q,k) = |q−k| ≤ w//2  or  q < 512  or  k < 512`;
- **output_share** (code `0`) — reuse the *previous* step's output for that head
  (cross-timestep caching).

A calibration pass measures each candidate's per-head relative squared error (RSE) vs full
attention and a planner selects, per head, the method that maximizes latency saved subject
to `Σ RSE ≤ alpha`. Upstream reports ~1.5× end-to-end on 2K FLUX at ~68% attention-FLOP
reduction.

Config lives in `DiTFastAttn2` (`src/lvm_optimizer/attention/dfa2.py`), registered
`attention/dfa2`, `status="experimental"`.

## Model-aware integration (not a generic SDPA swap)

Arrow attention needs the text/image token split, so — unlike `sageattn2`/`spargeattn2` —
this lever replaces Klein's **attention processors** rather than the global SDPA. It walks
the transformer for `Flux2Attention` (double-stream) and `Flux2ParallelSelfAttention`
(single-stream) modules and installs `Flux2DfaAttnProcessor` /
`Flux2ParallelDfaAttnProcessor`. Those processors mirror the vendored
`transformer_flux2.py` processors line-for-line up to the attention call — fused/split QKV,
RMS-norm, `[encoder(text), image]` concat, RoPE — then swap the single `dispatch_attention_fn`
for the per-head arrow/cache compute. Duplicating the body is safe only because the vendored
diffusers is version-pinned (same rationale as `step_cache`); on a non-Klein pipe the lever
**warns and no-ops**.

Step index (for the per-step plan and AST cache) advances via a pure counter wrapped around
`transformer.forward`, and resets per generation through a chain-safe `scheduler.set_timesteps`
hook — the shared runtime convention. `backbone_calls_per_step=2` accounts for Klein's true
CFG (two forwards per step); set it to 1 under `batched_cfg`.

## Backends (config)

- **`kernel="flex"` (default, in-tree).** Builds the arrow pattern as a FlexAttention
  `BlockMask` (per-head window, text always full) and runs `torch.nn.attention.flex_attention`.
  No external build. Block masks are cached by `(per-head windows, text_len, seq_len)`.
  **Compose with the `compile` lever** for real speed — eager flex materializes scores.
  Limitation: cached (output_share) heads are still *computed* by the one flex call and then
  overwritten from the cache (correct output, but the caching FLOP-saving isn't realized for
  those heads; the `dfav2` kernel skips them).
- **`kernel="dfav2"` (optional).** DiTFastAttnV2's fused FA3 kernel
  (`dfav2.headwise_arrow_attn_trans`), lazily imported; raises `MissingBackendError` if the
  package isn't built. It's a full FlashAttention-3 fork (github.com/changdong1687/dfav2_fused_kernel,
  needs CUTLASS + a ~30-min build) — **built out-of-tree**, not vendored into this repo, and
  it skips cached heads inside the kernel.

## Planner (config)

- **`planner="greedy"` (default, in-tree).** A dependency-free knapsack: sort candidates by
  latency-saved-per-error, take one per head while `Σ RSE ≤ alpha`. Near-optimal for this
  small per-head problem.
- **`planner="ilp"` (optional).** The exact 0/1 ILP (pyomo + a system `glpk` solver),
  matching upstream. `pip install lvm-optimizer[dfa2]` for pyomo; install glpk separately
  (`apt-get install glpk-utils`). Raises `MissingBackendError` if either is absent.

## Config knobs (`DiTFastAttn2`)

```python
@dataclass
class DiTFastAttn2(AttentionConfig):
    alpha: float = 0.05                  # error budget; 0 = no compression (lossless)
    candidates: list[str] = ["output_share", "arrow_attn_8", "arrow_attn_16", "arrow_attn_32"]
    text_seq_len: int = 512              # Klein text-token prefix (fact §1.2)
    kernel: str = "flex"                 # "flex" | "dfav2"
    planner: str = "greedy"              # "greedy" | "ilp"
    plan_path: str | None = None         # load a calibrated plan; calibrate saves here
    backbone_calls_per_step: int = 2     # transformer forwards per denoise step (2 under CFG)
    calibrate: bool = False              # run calibration in apply() (H100 only)
    calibration_prompt: str = "a photo of a cat, high detail"
```

- **`alpha`** is the near-lossless knob: `0` ⇒ every head stays full (no speedup); raise it
  to admit more compression (more speed, more error). Sweep it behind the quality gate.
- **`candidates`** — the search menu; `arrow_attn_<F>` uses window `(S − text)//(2F)` (larger
  `F` ⇒ smaller window ⇒ more saving). Add/remove to taste.

## Calibration lifecycle (runs on the H100)

The plan is model-specific and must be calibrated once:

1. Apply the lever (`calibrate=False`) — installs processors in **full-attention passthrough**
   (correct, no speedup) if no `plan_path` is given.
2. Calibrate: `lvm_optimizer.attention.dfa2.calibrate_and_save(pipe, cfg, prompts=[...],
   save_path="plan.json", num_inference_steps=50, guidance_scale=4.0)`. This drives a
   generation in `mode="calib"`; each layer/step measures per-head RSE and the planner writes
   the per-head codes. Step 0 is always full (seeds the output_share cache).
3. Ship/commit `plan.json` and set `plan_path="plan.json"` (or `calibrate=True` to do steps
   1–2 inside `apply`). Inference then applies the plan — no calibration cost.

Nothing here runs during implementation; calibration touches the model/GPU and is an H100 step.

## Interaction notes

- **Occupies the `attention` slot; exclusive with `sageattn2`/`spargeattn2`** (all replace
  attention) — the orchestrator warns and only the last-installed one takes effect.
- **`aoti`** → hard error: the per-step, per-head arrow/cache control flow and FlexAttention
  aren't `torch.export`-traceable. Use `compile`.
- **`compile`** → recommended: FlexAttention needs it for speed; the regional block compile
  captures the flex call. (No warning is emitted.)
- **`cudagraph`** → warn: the per-step plan + output_share caching are data-dependent;
  validate capture parity first.
- **`fora` / `step_cache`** → warn: `dfa2` already does head-wise cross-timestep caching
  (output_share); stacking block-level caching double-caches the same redundancy — measure
  before combining. The `turbo-dfa` profile therefore drops `StepCache`.

## `turbo-dfa` profile

`profiles.py` adds `turbo-dfa`: the `turbo` recipe with `DiTFastAttn2()` in the attention slot
(and no `StepCache`). It needs a calibrated `plan_path` to actually compress — without one it
runs full attention. Calibrate on the H100 first.

## H100-only validation (do later, not during implementation)

1. Apply `DiTFastAttn2(alpha=0.0)` — must be **bit-identical** to the un-optimized pipe
   (every head full). Confirms the processor rewrite is faithful.
2. Calibrate at a small `alpha` (e.g. 0.02–0.05) and gate PSNR/SSIM vs the bf16 reference
   (`QualityGate(min_psnr=30.0, min_ssim=0.95)`), sweeping `alpha` for the near-lossless knee.
3. Compare latency **and** quality against `sageattn2`/`spargeattn2` on the same schedule with
   the `compile` lever on (FlexAttention needs it) — `dfa2` earns its slot only if it's faster
   at an acceptable gate. Watch for detail loss in busy visual regions (too-small windows) and
   temporal artifacts (too-aggressive output_share).
4. If measuring the `dfav2` kernel, build it out-of-tree first and set `kernel="dfav2"`;
   otherwise stay on `kernel="flex"`.
