# CFG levers: `cacher/cfg_cache` and `pipeline/batched_cfg`

FLUX.2-Klein-base is a **true-CFG** model: `do_classifier_free_guidance =
guidance_scale > 1 and not is_distilled`, and the vanilla
`Flux2KleinPipeline.__call__` makes **two sequential transformer forwards per
step** — cond (~L843) then uncond (~L858) — followed by
`neg + guidance_scale * (pos - neg)`. At 50 steps that is 100 forwards per image,
so the uncond branch is the single largest block of redundant-ish work in the
loop. These two levers attack it in different, **mutually exclusive** ways.

| | `cfg_cache` | `batched_cfg` |
|---|---|---|
| Category / slot | `cacher` (goes in `extras`) | `pipeline` (goes in `extras`) |
| Loss class | near-lossless | **exactly lossless** |
| Mechanism | skip uncond forwards, reuse stale prediction | merge cond+uncond into one batch-2 forward |
| Saving | skips ~`(1 − 1/interval)` of uncond forwards (interval 2 ⇒ 25% of all forwards) | halves kernel launches + Python overhead per step; GEMM M doubles |
| Compute skipped | yes | no (same FLOPs, better utilization) |
| Pick when | you want the bigger win and accept a gated near-lossless lever | you want zero quality risk, or cudagraphs already killed launch overhead is NOT yet in place |

Run one or the other, not both: with `batched_cfg` there is no separate uncond
call left for `cfg_cache` to skip (the orchestrator warns and `cfg_cache`
no-ops).

## `cacher/cfg_cache` — reuse the uncond prediction across steps

`CfgCache(CacherConfig)` — knobs: `cache_interval` (recompute uncond every Nth
step), `start_step` (full cond+uncond before this step; default 0, recommend ~4
so early structure-forming steps stay exact), `end_step` (resume full uncond from
this step; recommend `steps-2`), `backbone_calls_per_step` (default 2),
`uncond_call_index` (default 1 — the pipeline calls cond first, uncond second).

It wraps `transformer.forward` with a call counter (FORA-style, chained
`scheduler.set_timesteps` reset). Cond-parity calls always compute. Uncond-parity
calls compute on schedule steps and otherwise return the cached full result
object without touching the GPU.

**Why near-lossless:** the uncond (`""`) prediction drifts slowly across adjacent
flow-matching steps, and its staleness only enters the output through the CFG
*difference* term `guidance_scale * (pos − neg)` — the cond trajectory itself is
always fresh. Gate it with the standard PSNR/SSIM QualityGate on the H100.

## `pipeline/batched_cfg` — one batch-2 forward per step

`BatchedCfg(PipelineConfig)` — no knobs. Swaps the pipe instance's class for a
generated subclass whose `__call__` mirrors the vanilla denoise loop but issues
a single forward per step:

```python
# before (vanilla, 2 forwards)                # after (batched, 1 forward)
noise_pred = transformer(                     out = transformer(
    hidden_states=latent_model_input,             hidden_states=torch.cat([lmi, lmi]),
    encoder_hidden_states=prompt_embeds,          encoder_hidden_states=torch.cat(
    timestep=timestep / 1000, ...)                    [prompt_embeds, negative_prompt_embeds]),
neg_noise_pred = transformer(                     timestep=timestep.repeat(2) / 1000,
    hidden_states=latent_model_input,             txt_ids=text_ids,      # ids passed once:
    encoder_hidden_states=negative_prompt_embeds,  img_ids=latent_image_ids,  # forward takes ids[0]
    timestep=timestep / 1000, ...)                ...)
noise_pred = neg + g * (pos - neg)            pos, neg = out.chunk(2)
                                              noise_pred = neg + g * (pos - neg)
```

**Why exactly lossless:** the Klein pipeline tokenizes every prompt with
`padding="max_length"` to a fixed 512 tokens, so cond/uncond embeds are
shape-identical and their `txt_ids` are value-identical (verified once per
generation; shape mismatch falls back to the two-call path with a warning). No
attention mask is passed to the transformer in either form, so the batch-2
forward computes bit-for-bit the same math as the two batch-1 forwards — just as
a bigger GEMM. Unsupported/unknown kwargs fall back to the original `__call__`.

## Porting to a custom InOutPipeline

The lever only auto-patches pipes whose class name contains `Flux2Klein`. For a
custom pipeline, apply the same three-line transformation to your denoise loop
(see the diff above): concatenate the two inputs along batch, expand the
timestep, chunk the output. Keep the `noise_pred[:, :latents.size(1)]` slice
per branch if you concatenate conditioning image latents along the sequence dim.

## Interactions

- `batched_cfg` + any counting cacher (`fora`, `step_cache`, `controlnet_cache`,
  `mod_cache`): set `backbone_calls_per_step=1` on the cacher — there is now one
  backbone call per step (orchestrator warns).
- `cfg_cache` composes with `step_cache`/`fora` (they cache different things; the
  intervals multiply — validate the combined fidelity on the H100).
- Apply `batched_cfg` before the compiler lever (category order already
  guarantees it) so the compiled graph sees the batch-2 shape from the start —
  static-shape compile then never sees batch-1 at all.
