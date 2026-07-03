# `cacher/controlnet_cache`

Interval-reuse caching for a Flux2 ControlNet's residual output. Targets the
deployment described in `sub1s_spec.md` §0/§4.C: an `InOutPipeline` (derived from
`Flux2KleinPipeline`) with a ControlNet (4 double-stream + 6 single-stream Flux2
blocks) bolted on — costing **~45% of a base transformer forward**, run **every**
denoising step, and **twice** per step under separate-call CFG (once for the cond
branch, once for uncond). Est. **−0.10 to −0.20s** on the 1.5s H100 baseline
(sub1s_spec.md §1, "Est. budget").

Config lives in `ControlNetCache` (`src/lvm_optimizer/caching/controlnet.py`),
registered as `cacher/controlnet_cache`, `status="experimental"`.

```python
@dataclass
class ControlNetCache(CacherConfig):
    cache_interval: int = 3             # inherited from CacherConfig
    start_step: int = 0                 # inherited
    end_step: int | None = None         # inherited
    backbone_calls_per_step: int = 2    # overridden default: separate-call CFG
```

## What it does

Wraps `pipe.controlnet.forward` with a Python interval-cache: on a **compute**
step it calls straight through and stores the ControlNet's entire return value
(as-is, no cloning — this is typically a tuple of per-block residual tensors, or a
`FluxControlNetOutput`-style dataclass wrapping `controlnet_block_samples` /
`controlnet_single_block_samples`); on a **reuse** step it skips the ControlNet
forward entirely and returns the stored object. The wrapper never inspects the
return value's structure — it's treated as an opaque unit, so this lever needs no
knowledge of the ControlNet's internals and works unmodified if the block count
or output shape changes upstream.

This is the structural sibling of `cacher/fora` (read `caching/fora.py` first) —
same `get_cache_schedule` math, same chained `scheduler.set_timesteps` reset hook,
same call-parity trick for CFG — applied to one opaque module (the ControlNet)
instead of each transformer block.

## Why near-lossless

A ControlNet's job is to inject a conditioning signal (edge map, depth map, pose,
etc.) into the denoise trajectory. That signal is derived from a **fixed control
image** and a **smoothly-changing timestep/guidance embedding** — nothing about it
is high-frequency in the step dimension. Flow-matching trajectories are themselves
smooth (that's the entire premise of every step-interval cache in this tree — FoRA,
`cfg_cache`, `step_cache`), and the ControlNet's residual contribution rides on
top of that same smooth trajectory. Reusing it for 1-2 intermediate steps between
recomputes perturbs the conditioning signal by an amount far below the perceptual
threshold, in exchange for skipping ~45% of a transformer-forward-equivalent cost
on every step it's not recomputed.

## Schedule: recommended `cache_interval` and `start_step`

- **`cache_interval=2` or `3`** is the sweet spot documented in the `"turbo"`
  profile (`profiles.py`: `ControlNetCache(cache_interval=2, start_step=4)`).
  Interval 2 skips ~50% of ControlNet forwards; interval 3 skips ~67% — trade
  latency for headroom based on the quality gate (validation below).
- **`start_step` guard**: the *first* several denoising steps establish the
  coarse structure of the image (composition, large-scale layout) — this is
  exactly where the control signal (edges/pose/depth) needs to be freshest and
  most tightly coupled to the current latent. Set `start_step≈4` (or higher for
  more steps / more conservative deployments) so the early steps always compute,
  and interval-reuse only kicks in once the coarse structure has settled.
- **`end_step`**: optional tail guard — if set, every step from `end_step` to the
  end of the schedule is forced to recompute, so the final detail-refinement
  steps (where drift is most visible in fine control adherence, e.g. edge
  crispness) never run stale. Leave unset unless the quality gate shows tail
  drift; if needed, `end_step≈steps-2` mirrors the `cfg_cache` guard.
- Same schedule math as FoRA, extended with the `end_step` tail: cache_schedule
  is `1` (compute) for the `start_step` prefix and every `cache_interval`-th step
  after it, `0` (reuse) elsewhere, then forced back to `1` for every step
  `>= end_step` if set.

## `backbone_calls_per_step` under batched CFG

The default (`2`) assumes **separate-call CFG** — the documented deployment
makes two sequential `transformer(...)` calls per step (cond, then uncond), and
the ControlNet is invoked once per transformer call, so it's also called twice
per step. Call parity (`call_count % backbone_calls_per_step`) keeps the cond and
uncond ControlNet outputs in **separate caches**, so a reuse step correctly
returns the cond cache for the cond call and the uncond cache for the uncond
call — they never cross-contaminate.

If `pipeline/batched_cfg` is active (one batch-2 forward instead of two batch-1
forwards — sub1s_spec.md §4.B2), there is only **one** ControlNet call per step:
set `backbone_calls_per_step=1`, or `controlnet_cache` will advance its internal
step counter at half the real rate and desync from the schedule (the orchestrator
already emits a `warn`-severity compatibility notice for `batched_cfg` ×
`controlnet_cache`, per sub1s_spec.md §5).

## Multi-ControlNet handling

`pipe.controlnet` may be:

1. **A single ControlNet module** (the documented deployment) — its `forward` is
   wrapped directly.
2. **A Multi-ControlNet wrapper** exposing `.nets` (diffusers'
   `FluxMultiControlNetModel` convention) — each net in `.nets` is wrapped
   *individually*, not the outer wrapper's `forward`.
3. **A bare `list`/`tuple`** of ControlNet modules (some custom pipelines skip the
   Multi-ControlNet wrapper class entirely) — each element is wrapped the same
   way as case 2.

In cases 2 and 3, every net gets its **own independent** step counter, call-parity
counter, and cache — there is no shared/global counter across nets. This works
correctly without any special-case synchronization because every net is called
**exactly once per transformer forward**, regardless of how many nets exist (the
Multi-ControlNet's own `forward` loops over `self.nets` once per invocation) — so
independent per-net counters always stay in lockstep with each other and with the
real denoising step, by construction. This also sidesteps a structural problem: a
bare `list` has no `forward` method to patch in the first place, so wrapping must
happen at the individual-net level regardless.

If `pipe.controlnet` is missing or `None`, `apply_controlnet_cache` emits a
`warnings.warn` and returns `None` (the lever function returns the pipe
unchanged) — this lever is a pure no-op on a non-ControlNet pipeline, never a
hard failure (sub1s_spec.md §2).

## Composability

Independent module from FoRA / `step_cache` (different hook point entirely — it
wraps the ControlNet, not the transformer or its blocks), so it **stacks freely**
with:

- **`cacher/fora`** or **`cacher/step_cache`** — those cache the *transformer's*
  block outputs; this caches the *ControlNet's* output. Orthogonal caches, no
  interaction, no compatibility rule needed between them.
- **`cacher/cfg_cache`** — that reuses the *uncond transformer* prediction across
  steps; this reuses the *ControlNet* output. Both key off the same call-parity
  convention independently; running both together compounds the savings (fewer
  transformer forwards **and** fewer ControlNet forwards) without interacting.
- **`pipeline/batched_cfg`** — compatible, but see the `backbone_calls_per_step`
  note above (must be set to `1`).
- **`fusion/lora_fuse`** — orthogonal (weight-level fusion vs. forward-level
  caching); if the pipeline's ControlNet has fused LoRA adapters, this lever
  still just wraps whatever `forward` exists post-fusion.
- **`quantizer/fp8`** — orthogonal; FP8 quantizes the ControlNet's linears
  in-place, this lever decides whether the (quantized) `forward` runs at all on
  a given step. Category order doesn't matter for correctness here since they
  touch different aspects (weight dtype vs. call skipping), but note the
  savings are **not simply additive** — the FP8 speedup only applies to the
  ~1/`cache_interval` of ControlNet forwards that still execute.
- **`aoti`**: incompatible (pre-wired in the orchestrator, sub1s_spec.md §5) —
  this lever's Python branching (`if self.cache_schedule[step]: ... else: ...`)
  is data-dependent control flow that `torch.export` cannot trace through.
  `compile` (torch.compile / Inductor) is fine; expect graph breaks/recompiles
  at the wrapped `forward` boundary, same caveat as FoRA.

## H100 validation guidance

Per sub1s_spec.md §7 (validation is step 4, after the lossless parity levers and
`fp8`/`step_cache`):

1. Build a reference: base pipeline (no `controlnet_cache`) on a fixed
   prompt/seed/schedule/control-image.
2. Apply `ControlNetCache()` alone (defaults: `cache_interval=3, start_step=0`)
   on the same inputs; compare PSNR/SSIM against the reference.
3. Sweep `cache_interval` (2 and 3) and `start_step` (0, 4, 8) — the schedule
   most sensitive to error is `start_step=0` with a large `cache_interval` (the
   coarse-structure steps get skipped); if that fails the gate, raising
   `start_step` should recover it at a smaller latency win.
4. If control adherence visibly degrades in the *final* image details (e.g. an
   edge-conditioned generation losing crispness at fine edges), try setting
   `end_step≈steps-2` to force the tail to stay fresh, before giving up on a
   larger `cache_interval`.
5. Confirm the two-ControlNet-call-per-step assumption
   (`backbone_calls_per_step=2`) actually matches the deployed pipeline's CFG
   mode — a mismatch here silently desyncs the cond/uncond parity split, which
   shows up as a **structural** quality regression (control signal bleeding
   between the cond and uncond branches), not just staleness, so verify this
   before trusting any interval-only quality numbers.
6. Re-run with the rest of the `"turbo"` stack (`fp8`, `step_cache`/`fora`,
   `cfg_cache`, `sageattn2`, `compile`) to confirm the combination doesn't
   compound error beyond the gate, then record the measured latency delta via
   `Optimizer(cfg, measure=True).report()` against the −0.10 to −0.20s budget
   estimate (sub1s_spec.md §1).
