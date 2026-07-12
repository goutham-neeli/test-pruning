# ZEUS second-order step skipping — `cacher/zeus`

Training-free **trajectory** accelerator implementing *ZEUS: Accelerating
Diffusion Models with Only Second-Order Predictor* (Wang et al., 2026,
arXiv:2604.01552). On a uniform 1:r interleaved schedule, whole denoiser
evaluations are skipped and replaced by a second-order prediction built from the
**observed information set** — the last full output `ψ` and its backward
difference against the output used one solver step earlier (`ψ̂`):

```
reduced step j (odd):   ψ̂_next = 2ψ − ψ̂        # Eq. 1, the BLUE under scarcity
reduced step j (even):  ψ̂_next = ψ             # Eq. 2, interleaved reuse
```

The interleave never chains extrapolations — variance stays bounded as the run of
consecutive reduced steps grows — while keeping second-order accuracy on the
first (most critical) reduced step. Overhead is three latent-sized tensors and
elementwise ops: **no per-layer feature caches** (unlike TaylorSeer/FoRA-style
methods), no architectural changes, solver- and parameterization-agnostic.

Status `experimental`, `supported_torch=">=2.8"`, category `cacher` (order 4).
**Approximate** (near-lossless at r=2; paper on FLUX @ 50 steps: LPIPS 0.047 at
2.09×, 0.079 at 2.47×, 0.171 at 3.22×) — gate with PSNR/SSIM on the H100.

```python
import lvm_optimizer as lvmo

cfg = lvmo.OptimizationConfig(
    caching=lvmo.Zeus(cache_interval=3),   # r = 2 -> "ZEUS-Medium" (~2.1x on FLUX)
    # cache_interval=4 -> Fast (~2.5x), 5 -> Turbo (~3.2x)
)
```

Functional API: `apply_zeus(pipe, cache_interval=3, start_step=0, end_step=None,
start_frac=0.2, end_frac=0.9) -> ZeusHelper | None`, `disable_zeus(pipe)`
(`src/lvm_optimizer/caching/zeus.py`).

## Config

| Field | Default | What it does |
|---|---|---|
| `cache_interval` (base) | `3` | Window size `r+1`: one full evaluation, then `r` reduced steps. |
| `start_frac` / `end_frac` | `0.2` / `0.9` | Fractional skip window (paper: middle 70% — first 20% and last 10% of steps always run full). Resolved per generation from the real step count via the `set_timesteps` hook. |
| `start_step` / `end_step` (base) | `0` / `None` | Absolute overrides for the window; defaults defer to the fractions. |
| `backbone_calls_per_step` (base) | — | **Unused.** Step indexing is driven by `scheduler.step` calls (the single per-step event), so separate-call CFG, no-CFG, and batched CFG all count correctly with no configuration. |

## How it is wired (Flux2-Klein specifics)

The official reference targets guidance-distilled FLUX.1 (one forward per step)
and vendors modified scheduler classes. This lever instead wraps three methods
(store-original / instance-attribute, all restored by `disable_zeus`):

1. **`scheduler.step`** — the substitution point. Klein-base runs true CFG: two
   transformer forwards per step, combined into one guided output *before*
   `scheduler.step`. ZEUS therefore extrapolates the **guided** output trajectory
   (exactly what the reference's `prev_epsilon_guided` does), and the original
   solver runs unmodified on the substituted output — the reference's FlowMatch
   skip branch is mathematically identical to the standard Euler update on the
   predicted output, so black-boxing the solver is exact and version-robust.
2. **`transformer.forward`** — on reduced steps returns the per-stream
   (cond/uncond) output cached at the last full step without computing; its value
   is discarded downstream because the scheduler wrapper substitutes the guided
   prediction. On full steps, compute routes through
   `transformer._lvmo_compute_forward` at call time (compute-path chaining
   contract, sub1s_spec.md §2) so `cudagraph` can swap in a captured replay.
3. **`scheduler.set_timesteps`** — per-generation reset (house convention):
   clears state, resolves the skip window from the real step count. Custom loops
   that bypass `set_timesteps` leave ZEUS inert.

The schedule is a pure function of the step index (window anchor full, next `r`
reduced), so both wrappers always agree; skipping starts only after the observed
information set exists (≥ 2 solver steps — guaranteed by `start ≥ 1`).

Not ported from the reference repo: the Lagrange-interpolation late-stage
schedule (`lagrange_*` knobs) — it is not part of the paper's method (the paper
explicitly argues *against* higher-order predictors under scarcity), and the
reference's FlowMatch path never wires it into skip execution anyway.

## Interactions (rules pre-wired in `orchestrator._COMPAT_RULES`)

| Lever | Severity | Why |
|---|---|---|
| `fora`, `step_cache` | error | All three skip/reuse whole steps along the trajectory; stacking double-skips and corrupts the observed information set. Exactly one trajectory cacher. |
| `aoti` | error | Data-dependent skip branching in the forward wrapper (via `_HOOK_CACHERS`). |
| `cfg_cache` | warn | ZEUS's full-step compute path bypasses cfg_cache's wrapper (inert), and ZEUS already skips both CFG forwards on reduced steps. Pick one. |
| `batched_cfg` | warn | Works by construction (step indexing counts `scheduler.step`), but unvalidated. |
| `sdtm` | warn | SDTM's stage schedule counts only computed steps under ZEUS → structure/detail switch mis-aligns. Set `switch_step` manually and validate. |

Composes freely with: `compile` (full forwards keep constant shapes — the skip
branch lives outside the compiled graph), `cudagraph` (chaining contract),
`sageattn2`/`spargeattn2`, `fp8`, `lora_fuse`, `prompt_cache`, `mod_cache`,
`controlnet_cache` (note: the controlnet still runs on ZEUS-reduced steps unless
its own cache also skips them — align `cache_interval`s if stacking),
`backend_flags`, `vae_tune`.

## Expected magnitude & validation

Each window of `r+1` steps runs 1 full evaluation: with defaults (r=2, middle
70%) a 50-step Klein run drops from 100 to ~54 transformer forwards (~1.85×
end-to-end before other levers; paper reports 2.09× on FLUX.1 at the same
setting because its window placement differs slightly). H100 validation order:
(1) r=2 defaults, PSNR/LPIPS vs baseline; (2) sweep `cache_interval` 3/4/5;
(3) then stack (`fp8`, `compile`, attention levers). Reference implementation:
`/home/gtm/AI-ML/test-pruning/ZEUS-repo/ZEUS` (`zeus/solver.py`,
`PatchedFlowMatchEulerDiscreteScheduler` is the path this lever mirrors).
