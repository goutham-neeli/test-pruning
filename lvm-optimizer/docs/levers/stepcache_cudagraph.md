# `cacher/step_cache` + `compiler/cudagraph`

The "overhead" lever pair (sub1s_spec.md §4.F): two levers designed together
because the second only pays off once the first has removed the obstacle to it.
Est. **−0.10 to −0.15s** on the 1.5s H100 baseline, stacked with the rest of the
`"turbo"` profile.

- `StepCache` (`src/lvm_optimizer/caching/stepcache.py`) — `cacher/step_cache`,
  `status="experimental"`.
- `Cudagraph` (`src/lvm_optimizer/compiler/cudagraph.py`) — `compiler/cudagraph`,
  `status="experimental"`.

## The problem: FoRA's branching lives in the wrong place

`caching/fora.py` (already implemented, `status="experimental"`) reuses transformer
block outputs across denoising steps: after `start_step`, only every
`cache_interval`-th step recomputes; the rest reuse the previous compute step's
block outputs. It does this by wrapping **every double- and single-stream block's**
`forward` with

```python
if self.cache_schedule[self.step]:
    output = self.double_stream_blocks_forward[layer](*args, **kwargs)
    self.double_stream_blocks_cache[cache_key] = output
    return output
else:
    return self.double_stream_blocks_cache[cache_key]
```

That `if` is **data-dependent Python control flow inside the region a compiler or a
CUDA-graph capture needs to treat as one fixed computation** (fact sub1s_spec.md
§1.8):

- Under `torch.compile(fullgraph=True)`: a data-dependent branch on a Python `int`
  (`self.step`, not a tensor) is exactly the kind of thing `fullgraph=True` is
  designed to catch — it graph-breaks (or, without `fullgraph`, silently
  recompiles a fresh graph every time the branch flips, which is worse: the whole
  point of `mode="max-autotune"` is to pay autotuning once).
- Under a CUDA graph (`compiler/cudagraph.py`'s manual `torch.cuda.graph()`
  capture, or Inductor's own `mode="reduce-overhead"`): a captured graph replays
  the **exact sequence of kernels recorded at capture time** — there is no way to
  replay "sometimes this branch, sometimes that one." Whichever branch happened to
  execute during capture is what every replay does, silently wrong on every step
  that should have taken the other branch. This is why the orchestrator makes
  `fora` x `cudagraph` a hard error (`orchestrator.py::_COMPAT_RULES`), not just a
  warning — there's no safe way to combine them.

## The fix: move the decision outside the compiled/captured region

step_cache reuses FoRA's exact schedule and exact numerics, but the compute-vs-reuse
decision is made **once, at `transformer.forward`**, not once per block. Concretely:

- **Compute step**: run the real computation in full (`_full_forward` in
  `stepcache.py`, which mirrors `Flux2Transformer2DModel.forward` — see "The
  mirrored-forward seam" below), and additionally stash the post-blocks,
  pre-`norm_out`, image-token hidden state, keyed by call parity (cond=0 / uncond=1
  under separate-call CFG).
- **Reuse step**: skip the embedders and both block loops entirely. Recompute only
  `temb = time_guidance_embed(timestep*1000, guidance)` (cheap — one sinusoidal
  encode + a small MLP), then `norm_out(cached_hidden, temb)` -> `proj_out`.

The repeated-block region itself — everything from post-embedding hidden states
through both block loops down to the pre-`norm_out` image-token slice — is factored
into `transformer._lvmo_blocks_forward(hidden_states, encoder_hidden_states,
double_mod_img, double_mod_txt, single_mod, rotary, joint_attention_kwargs)`. That
function contains **zero Python branching on cache state** — it is a pure
tensor-in, tensor-out function of its arguments, called unconditionally from
`_full_forward` whenever a compute step happens. `torch.compile(fullgraph=True)`
over it never trips a graph break for cache-related reasons; a CUDA graph capture
of it replays correctly on every call, because every call to that seam *is* a real
compute (the skip decision already happened one level up, before it was ever
called).

## The numerical-equivalence argument

step_cache must produce **exactly** FoRA's output, not merely "a similarly cached"
one — sub1s_spec.md §7's validation order explicitly checks `+step_cache (vs fora:
same output, lower latency)`. The argument:

1. On a FoRA reuse step, every block's branch returns its cached output verbatim
   (`return self.double_stream_blocks_cache[cache_key]` /
   `self.single_stream_blocks_cache[cache_key]`) — so the hidden state entering
   `norm_out` is **byte-identical** to whatever it was at the last compute step for
   that call parity. FoRA does still recompute `temb`/`norm_out`/`proj_out` every
   step (those live outside the block loop it wraps), so those use the *current*
   step's fresh timestep.
2. step_cache's reuse path recomputes the exact same `temb` from the exact same
   `timestep`/`guidance`, applies the exact same `norm_out(cached, temb)`, and the
   exact same `proj_out` — using a hidden state that was stashed, unmodified, at
   the matching call parity's last compute step.
3. Same inputs, same operations, same order, same dtype math => same floating-point
   result. Nothing about *where* the `if` lives changes what gets computed — only
   FoRA's version puts a redundant branch inside 25 block forwards (5 double + 20
   single) every step, while step_cache puts one branch at the top.

The schedule itself (`StepCacheHelper.get_cache_schedule`) is a byte-for-byte
copy of `fora.CacheHelper.get_cache_schedule` — same `[1]*start_step` prefix, same
`range(start_step, num_steps, interval)` overwrite — so a `StepCache(cache_interval=N,
start_step=M)` and a `Fora(cache_interval=N, start_step=M)` compute on exactly the
same steps. (`end_step` is inherited from `CacherConfig` but — matching FoRA, whose
docstring already calls it "unused by FORA" — is not read by the schedule; keeping
both levers ignore it the same way is what keeps them comparable step-for-step.)

They are still mutually exclusive (`orchestrator.py`: `fora` x `step_cache` is a
hard error) — not because combining them is unsafe, but because they'd be two
independent implementations of the identical cache decision on the same
transformer; enable exactly one.

### Known limitation: the `apply_lora_scale` decorator is bypassed

The real `Flux2Transformer2DModel.forward` is decorated with
`@apply_lora_scale("joint_attention_kwargs")` (transformer_flux2.py L783), which
sets up a PEFT LoRA scale context around the body from a
`joint_attention_kwargs`-carried scale entry. `_full_forward`/`_blocks_forward`
call the transformer's submodules directly and never go through that decorator.
This is a no-op difference once `fusion/lora_fuse` has folded adapters into the
base weights (sub1s_spec.md §4.D's recommended deployment order — there is no
PEFT layer left to scale by the time inference actually runs). If `step_cache` is
used with **unfused** LoRA adapters still attached and a non-default per-call
`lora_scale`, that scale will not be honored on either the compute or reuse path —
fuse first.

## The seam contract: `_lvmo_blocks_forward` / `_lvmo_compute_forward`

Two attributes get installed on `pipe.transformer` by `step_cache`, at different
granularities, both **plain callables** (not `nn.Module` submodules, not forward
hooks) so a later lever can swap either one out by simple attribute reassignment:

| Attribute | Installed by | Signature | What it is |
|---|---|---|---|
| `_lvmo_blocks_forward` | `step_cache`, always | `(hidden_states, encoder_hidden_states, double_mod_img, double_mod_txt, single_mod, rotary, joint_attention_kwargs) -> hidden_states` | The blocks-only region (transformer_flux2.py L854-898): double blocks -> concat -> single blocks -> drop txt tokens. Pure tensor function, no branching. |
| `_lvmo_compute_forward` | `step_cache`, only if absent | Same signature as `Flux2Transformer2DModel.forward` | The whole-forward chaining seam (sub1s_spec.md §2): what a compute step actually calls. step_cache installs its own capturing mirror (`_full_forward`) here rather than the bare original forward, since it must also stash the cache — but it is numerically identical to the original. |

The general contract (sub1s_spec.md §2) is: *any* lever that replaces
`transformer.forward` with a sometimes-skips-compute wrapper must route real
compute through `transformer._lvmo_compute_forward`, initializing it if absent, and
must look it up via `getattr(transformer, "_lvmo_compute_forward")` **at call
time** — never bind it to a local variable at wrap-installation time. step_cache's
`wrapped_forward` does exactly this:

```python
if self.cache_schedule[self.step]:
    result = getattr(transformer, "_lvmo_compute_forward")(*args, **kwargs)
else:
    result = _reuse_forward(transformer, self, parity, *args, **kwargs)
```

so if `cudagraph` later replaces `transformer._lvmo_compute_forward` with a
captured-graph replay wrapper, `wrapped_forward` picks it up automatically on its
next compute step — no re-wrapping needed.

### Why cudagraph prefers `_lvmo_blocks_forward` over `_lvmo_compute_forward`

`_lvmo_compute_forward` (= `_full_forward`) has a **Python side effect**: it calls
`helper.stash(parity, hidden_states)` partway through, so a later reuse step has
something to reuse. If `cudagraph` captured *that* seam, the stash would happen
only once — inside the captured region, at capture time — and would never run
again on replay (a CUDA graph replays kernels, not arbitrary Python statements
sitting between them). The cache would freeze after the very first compute step,
silently breaking the schedule.

`_lvmo_blocks_forward` has no such side effect: it is captured, whatever ran during
capture (real block computation) is exactly what replays every time it's called
again — and `step_cache`'s Python bookkeeping (`helper.stash`, the compute/reuse
`if`, `temb`/`norm_out`/`proj_out`) all stays one level up, in ordinary
(uncaptured) Python, called around the replayed graph. This is why
`compiler/cudagraph.py::_resolve_seam` checks `_lvmo_blocks_forward` first,
`_lvmo_compute_forward` second, and plain `forward` last — the fallback order only
actually matters when `step_cache` is *not* applied (no cacher installs
`_lvmo_blocks_forward` at all) but some other forward-wrapping lever has honored
the `_lvmo_compute_forward` contract, or when neither seam exists and `cudagraph`
is applied standalone (capturing plain, unwrapped `transformer.forward`).

## `compiler/cudagraph`: manual capture design

Why not just use `torch.compile(mode="reduce-overhead")` (Inductor's own cudagraph
integration)? This tree's vendored SageAttention2 attention kernel is a custom op
that can break Inductor's cudagraph mode (the orchestrator warns on `sageattn2` x
`compile`/`cudagraph`, sub1s_spec.md §5) — manual stream capture only requires that
the captured region contain no host synchronization, which SageAttention2 (and any
other graph-safe custom kernel) satisfies, without needing Inductor's own
cudagraph bookkeeping to understand the op.

### What `cudagraph_lever` does, in order

1. **Optional regional compile** (`cfg.inner_mode`, default `"max-autotune"`):
   `transformer.compile_repeated_blocks(mode=inner_mode, fullgraph=True,
   dynamic=False)` if available (same mechanism `compiler/compile.py` uses for the
   `compile` lever's `regional=True` path), else a whole-module `torch.compile`
   fallback with a warning. `inner_mode=None` captures the eager blocks directly.
2. **Warmup**: `warmup_components(pipe, ["transformer"], ctx.config.resolve_example_inputs(),
   num_runs=max(cfg.warmup_runs, 3))`. At least 3 runs matter here specifically
   because `max-autotune` picks kernels based on a benchmarking pass that can still
   be settling after 1-2 calls — if capture happens before autotune has converged,
   the graph bakes in a call that still triggers a recompile underneath it, which a
   CUDA graph replay cannot express (it would either crash or silently replay stale
   kernels).
3. **Seam resolution + lazy-capture install**: pick the best available seam
   (`_resolve_seam`, table above), wrap it in a `_CudagraphSeam`, and install that
   wrapper at the same attribute it was resolved from. No capture happens yet.
4. **First real call**: `_CudagraphSeam.__call__` sees `self._graph is None` and
   captures: clones every tensor argument (recursing into the `rotary` 2-tuple)
   into static buffers, records every non-tensor argument (`joint_attention_kwargs`,
   `return_dict`, ...) as a constant, `torch.cuda.synchronize()`s, then runs the
   wrapped callable once inside `torch.cuda.graph(g)`. The tensors the callable
   returns *are* the static output buffers (whatever memory the graph writes into
   on every future replay) — their **structure** (bare tensor / tuple / a
   dict-like `ModelOutput` such as `Transformer2DModelOutput`) is recorded so
   replay can rebuild the same container type from fresh clones
   (`_classify_output` / `_clone_output`).
5. **Every later call**: if the call's shape/dtype/device signature and non-tensor
   constants match what was captured, `copy_` the new tensor data into the static
   buffers, `g.replay()`, and return **clones** of the static output (never the
   live buffer — it gets overwritten by the next replay). If they don't match,
   warn once and fall back to the original (uncaptured) callable **for that call
   only** — the graph stays captured for future calls that do match. This is
   deliberately different from a capture-time failure: v1 captures exactly one
   graph per seam, so a shape mismatch is a "this deployment isn't fixed-shape,
   accept the eager cost for the odd call" situation, not a fatal one.
6. **Capture failure** (no CUDA, an op inside the region that can't be
   stream-captured, ...): warn and **permanently** fall back — this lever must
   never break the pipe (plan §2). Unlike a post-capture mismatch, a failed first
   capture means there is no graph to fall back *to* for other calls, so every
   future call also goes through the original callable.
7. Grad-enabled calls bypass capture/replay entirely (mirrors `step_cache`'s own
   grad-enabled bypass) — a captured graph's kernels are forward-only, calling it
   for a training/grad-check path isn't meaningful.

`disable_cudagraph(pipe)` restores the original callable at whichever attribute was
captured (`pipe._lvmo_cudagraph` records `owner`/`attr`/`original`).

### Guards and failure modes at a glance

| Situation | Behavior |
|---|---|
| First real call | Capture (clone inputs, run once inside `torch.cuda.graph`, record output structure). |
| Later call, same shapes/dtypes/constants | Replay: `copy_` -> `g.replay()` -> cloned output. |
| Later call, different shape/dtype/device | Warn once, fall back to the original callable **for that call**; graph stays captured. |
| Later call, different non-tensor kwarg (e.g. a new `joint_attention_kwargs` dict) | Same as above — the signature check covers non-tensor values too. |
| No CUDA available | Warn, permanent fallback. |
| Exception during capture (op can't be stream-captured, OOM, ...) | Warn, permanent fallback. |
| Grad-enabled call (`torch.is_grad_enabled()`) | Bypass capture/replay, call the original directly — every time, not just once. |

## Recommended usage

```python
OptimizationConfig(
    caching = StepCache(cache_interval=3, start_step=8, backbone_calls_per_step=2),
    compile = Cudagraph(),   # or Compile(mode="max-autotune") — see below
    ...
)
```

- **`StepCache` in the caching slot + `Cudagraph` in the compile slot** is the
  combination this pair is designed for: `step_cache` guarantees
  `_lvmo_blocks_forward` is a clean, branch-free seam; `cudagraph` captures it.
- **`StepCache` + `Compile`** (Inductor's own compile, not manual capture) also
  works and is the safer default when SageAttention2 isn't in the picture — regular
  `torch.compile(fullgraph=True)` over `_lvmo_blocks_forward` has nothing to graph
  around either, for the same reason.
- **`Cudagraph` alone** (no cacher) captures plain `transformer.forward` — valid,
  but gets none of step_cache's compute-skipping latency win; it only removes
  Python/launch overhead around a computation that still runs every call.
- **Never `Fora` + `Cudagraph`** or **`Fora` + `StepCache`** — both are hard errors
  in the orchestrator (see above).
- `Cudagraph`'s fixed-shape assumption (v1 captures one graph) pairs naturally with
  this tree's deployment target: a fixed 1024x1024, fixed batch, fixed
  `joint_attention_kwargs` shape (sub1s_spec.md §0) — exactly the case where a
  shape mismatch should never actually occur at runtime.

## H100 validation order (do later, not during implementation)

Per sub1s_spec.md §7:

1. Build a `Fora()`-only reference and a `StepCache()`-only run on the same
   prompt/seed/schedule; diff the output tensors directly (not just PSNR/SSIM —
   the numerical-equivalence argument above claims **bit-identical**, not just
   near-lossless, so any difference at all is a bug in the mirrored forward, not
   an acceptable approximation). Confirm `step_cache` is faster (fewer/cheaper
   graph breaks, or simply less Python overhead per step).
2. Layer `Cudagraph()` on top of a working `StepCache()` run. Diff against the
   `StepCache()`-without-cudagraph output on the exact same fixed shape/schedule —
   should also be bit-identical (capture+replay of deterministic kernels is not an
   approximation either, modulo the usual float non-associativity caveats of
   changing kernel selection under `inner_mode`).
3. If SageAttention2 is enabled, re-run step 2 specifically with it on — this is
   the one combination with a real, unvalidated risk (custom kernel inside a
   stream-captured region).
4. Only then fold in the rest of the `"turbo"` stack (`fp8`, `sageattn2`,
   `cfg_cache`, `controlnet_cache`, ...) and re-check parity/latency as a whole,
   per `Optimizer(cfg, measure=True).report()`.
5. Deliberately exercise the mismatch-fallback path once (e.g. call the pipe at a
   second resolution) to confirm it warns and degrades to eager rather than
   erroring or silently returning wrong output.
