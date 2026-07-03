# Micro-caches — `cacher/prompt_cache` + `cacher/mod_cache`

Two small, **exactly lossless** cachers that remove work the current deployment
repeats for no reason: re-encoding the constant `""` uncond prompt on every
generation, and recomputing five tiny step-pure tensors (`time_guidance_embed` +
three modulation projections + `norm_out.linear`) twice per denoise step and again
every generation. Both are `status="stable"`, `supported_torch=">=2.8"`, category
`cacher` (order 3 in `config.py::_CATEGORY_ORDER`). Neither touches the block
math FoRA/`step_cache`/`controlnet_cache` operate on, so they compose freely with
every other lever in this tree, including each other.

```python
import lvm_optimizer as lvmo

cfg = lvmo.OptimizationConfig(
    extras=[lvmo.PromptCache(), lvmo.ModCache()],
    # ... fp8 / lora_fuse / compile / sage / etc.
)
```

Both are already in the pre-wired `"turbo"` profile (`profiles.py`).

---

## `cacher/prompt_cache` — memoize `pipe.encode_prompt`

Config: `PromptCache` (`src/lvm_optimizer/caching/promptcache.py`). Functional
API: `apply_prompt_cache(pipe, max_entries=32) -> PromptCacheHelper | None`,
`disable_prompt_cache(pipe)`.

| Config field | Default | What it does |
|---|---|---|
| `max_entries` | `32` | Cap on distinct cached calls (plain LRU: least-recently-used evicted first). |

### What it caches

Wraps the pipeline's bound `encode_prompt` method (store-original / set-instance-
attribute — the same pattern every wrapping lever in this tree uses) with an LRU
memo keyed on the call's own arguments. A cache hit returns **the exact tuple
`encode_prompt` returned on the matching earlier call** — `(prompt_embeds,
text_ids)` — handed back as-is.

**Cache key.** Built from the call bound to `encode_prompt`'s signature (so
positional and keyword call styles for the same logical arguments produce the
same key):

- `prompt` (`str | list[str]`) is normalized to `tuple[str, ...]` — a bare string
  and the equivalent single-element list are the same request (`encode_prompt`
  does `prompt = [prompt] if isinstance(prompt, str) else prompt` internally), so
  they must — and do — collapse to one key.
- Every other argument (`device`, `num_images_per_prompt`, `max_sequence_length`,
  `text_encoder_out_layers`, ...) is included verbatim if hashable. A
  `torch.device`/`torch.dtype` value is normalized via `str(...)` so equivalent
  devices/dtypes given in different Python representations still key alike.
- **Any unhashable argument** — most importantly `prompt_embeds` when the caller
  already has embeddings it wants passed through untouched — makes the whole call
  **bypass the cache**: forwarded straight to the original method, uncached,
  every time. Tensors aren't hashable, and trying to key on one would be wrong
  even if they were.

### Why exactly lossless

A hit returns the identical object the original `encode_prompt` call produced —
not a clone, not a recomputation with different precision. The only way this
could differ from calling through is if a caller **mutated** the returned
embeddings in place and expected the *next* call (with the same arguments) to see
a fresh, unmutated tensor — the vendored `Flux2KleinPipeline` never does this (it
treats `encode_prompt`'s return value as read-only, feeding it straight into the
transformer forward), so returning the same object on every hit is safe. This is
documented rather than defensively `.clone()`-ing on every hit, which would cost
memory bandwidth for no benefit in the real deployment.

### Expected magnitude

Under true CFG (`sub1s_plan.md`/`sub1s_spec.md` §1.1, §1.3) the pipeline hardcodes
`negative_prompt = ""` and calls `encode_prompt` on it fresh **every single
`pipe(...)` call** — a full 512-token forward pass through the 3-layer-stacked
Qwen3 text encoder (`joint_attention_dim=15360`), even though the string, the
`max_sequence_length`, and every other argument are identical run to run. That
whole encoder pass — the single biggest piece of non-transformer, non-VAE compute
in the pipeline — is eliminated after the first generation. Repeated user prompts
(e.g. a fixed-prompt batch sweep, or a UI that re-renders the same prompt with a
different seed) get the same treatment for free.

### Knobs

- `max_entries`: 32 comfortably covers "one real prompt + the constant uncond
  prompt" for a single-prompt deployment while bounding memory for callers who
  sweep many distinct prompts. Raise it if you deliberately cycle through more
  than 32 prompts and want them to stay warm.

---

## `cacher/mod_cache` — memoize the timestep/modulation prefix

Config: `ModCache` (`src/lvm_optimizer/caching/modcache.py`). Functional API:
`apply_mod_cache(pipe, cache_norm_out=True, backbone_calls_per_step=2) ->
ModCacheHelper | None`, `disable_mod_cache(pipe)`.

| Config field | Default | What it does |
|---|---|---|
| `cache_norm_out` | `True` | Also memoize `transformer.norm_out.linear` (fed `silu(temb)`, itself step-pure). |
| `backbone_calls_per_step` | `2` (overridden from `CacherConfig`'s `1`) | Transformer forward calls per denoise step — 2 under separate-call CFG (this deployment's default), 1 under `BatchedCfg`. |
| `cache_interval` / `start_step` / `end_step` | inherited, unused | Not consulted by this lever's logic (memoization has no schedule/interval — every step gets a memo slot); kept only because they're part of the shared `CacherConfig` base. |

### What it caches

On every `Flux2Transformer2DModel.forward`, the first few lines compute (plan
§1.4):

```python
temb = self.time_guidance_embed(timestep * 1000, guidance)
double_stream_mod_img = self.double_stream_modulation_img(temb)
double_stream_mod_txt = self.double_stream_modulation_txt(temb)
single_stream_mod    = self.single_stream_modulation(temb)
...
hidden_states = self.norm_out(hidden_states, temb)   # AdaLN: linear(silu(temb))
```

All five of the underlying ops — `time_guidance_embed`, the three
`Flux2Modulation` projections, and `norm_out`'s inner `linear` — are **pure
functions of `(timestep, guidance)` alone**; none of them read `hidden_states` or
`encoder_hidden_states`. `mod_cache` wraps each one's `forward` with a memo keyed
on `(schedule_key, step_index, batch_size)`.

`norm_out` as a whole can't be memoized wholesale — its `forward(hidden_states,
temb)` also takes the (very much not step-pure) image tokens — so only its inner
`.linear` submodule is wrapped (see `AdaLayerNormContinuous.forward` in
`diffusers/models/normalization.py`: `linear(silu(conditioning_embedding).to(x.dtype))`).
Wrapping just the `.linear` call is exactly equivalent to memoizing that whole
expression, because `silu` has no learnable state and `x.dtype` is fixed for a
given deployment.

`transformer.forward` itself is wrapped too, but only with a **pass-through call
counter** — it never skips or alters the call, it just turns "call number N" into
`step_index` via `backbone_calls_per_step` (the same counting convention
`CacheHelper`/FoRA use). All the actual memoization happens in the five
submodule wrappers.

### Why exactly lossless

Every memoized wrapper returns the identical tensor object its wrapped module
would have produced for that call — never a clone, never an approximation. This
is safe because nothing downstream mutates `temb` or the modulation tensors in
place: they flow purely as inputs to attention/FFN math inside the transformer
blocks and to `norm_out`'s scale/shift arithmetic. A cache hit is therefore
indistinguishable from a fresh recompute.

Each wrapper also checks `torch.is_grad_enabled()` (imported lazily, inside the
wrapper, guarded by `try/except ImportError` so this module's logic stays
exercisable in torch-free tests) and calls straight through, uncached, whenever
grad is enabled — this cache is an inference-time-only optimization.

### Sync-free design

The memo key's `schedule_key` component is computed **once per generation**, in
the (chained) `scheduler.set_timesteps` hook, from host-visible values available
right after the original call returns:

```python
schedule_key = (len(timesteps), float(timesteps[0]), float(timesteps[-1]))
```

That `float(...)` is one negligible host sync — and it happens **outside** the
denoise loop, before the first transformer call. Nothing inside the per-step hot
path (the `step_index`/`batch_size` parts of the key) ever touches the device;
`step_index` is a plain Python counter and `batch_size` comes from a tensor's
`.shape[0]` (already resident on the host as part of the tensor's Python-level
metadata — no `.item()`/sync involved).

Because the FlowMatch-Euler schedule is a deterministic function of
`(num_inference_steps, shift/mu)`, two generations run with the same
resolution/step-count reuse the *exact same* `schedule_key` and therefore hit the
*exact same* memo entries — this is what makes the cache pay off **across**
generations, not just within one. Changing resolution or step count changes
`schedule_key`, so a stale schedule's memo is simply never looked up again — no
explicit invalidation needed. Memos for up to 4 distinct schedules are kept
simultaneously (oldest evicted first), so a deployment that cycles between a
couple of fixed resolutions/step-counts stays warm on all of them.

### Expected magnitude

Per transformer forward this eliminates ~8-10 small GEMM+SiLU launches (one
`Timesteps` + `TimestepEmbedding` pair inside `time_guidance_embed`, three
`Flux2Modulation` linears, one `norm_out.linear`) — individually cheap, but
launched **twice per step under CFG** (cond and uncond share a timestep, so the
uncond call's launches are pure waste) across **~100 forwards per image** (50
steps × 2), and again identically on every subsequent generation at the same
resolution/step-count. The win here is kernel-launch-overhead and small-GEMM
latency, not FLOPs — exactly the class of cost that a fixed-shape H100 deployment
pays disproportionately for relative to the big block GEMMs.

### Batched-CFG note

Under separate-call CFG (`backbone_calls_per_step=2`, the default here), the cond
and uncond forward of a step present the same `timestep` and the same batch size,
so both calls land on the exact same memo entry — the uncond call is where the
saving is realized. Under `pipeline/batched_cfg` (`BatchedCfg`, sub1s_spec.md
§4.B2), a single transformer call carries a batch-2 tensor (cond+uncond
concatenated); set **`backbone_calls_per_step=1`** in that configuration (the
orchestrator's compatibility rules already do this — sub1s_spec.md §5) so one
call equals one step. No other change is needed: `batch_size` is part of the memo
key precisely so the batch-2 shape gets its own entry transparently, with zero
special-casing for the batched-CFG case.

### Robustness

Apply-time guard: each of the five target submodules is wrapped only if it
exists on `transformer`; a missing one warns individually and is skipped. If
**none** of them exist, `mod_cache` warns once and is a full no-op (the scheduler
and `transformer.forward` are left untouched too — there would be nothing for
their hooks to serve). `disable_mod_cache(pipe)` restores every forward it
wrapped (scheduler, transformer counter, and each memoized submodule).
