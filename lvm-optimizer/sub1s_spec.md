# sub1s_spec.md — Implementation spec: FLUX.2-Klein-4B → <1s on H100

> Companion to `sub1s_plan.md` (the analysis). This is the **coordination contract**
> for the implementation: exact modules, class names, config fields, algorithms,
> shared conventions, and interactions. Every lever here is **lossless or
> near-lossless**. Nothing in this tree is executed during implementation — all
> validation happens later on the H100.

**Already implemented elsewhere (DO NOT re-implement):** torch.compile,
SageAttention2, FoRA caching, RoPE caching, QKV GEMM fusion.

**Deployment target:** a custom `InOutPipeline` derived from
`Flux2KleinPipeline` (base model FLUX.2-klein-base-4B) **plus a ControlNet**
(4 double + 6 single Flux2 blocks) **plus LoRA adapters** on both transformer and
controlnet. Current: 1.5s / image @ 1024², 50 steps, guidance 4.0, H100.

---

## 1. Verified model / pipeline facts (basis for every lever)

From `transformer_flux2.py` + `pipeline_flux2_klein.py` (vendored diffusers at
`/home/gtm/2026/mmdit_pruning/diffusers/`) and the Klein-base-4B config:

1. **True CFG**: `do_classifier_free_guidance = guidance_scale > 1 and not is_distilled`.
   The denoise loop makes **two sequential `self.transformer(...)` calls per step**
   (cond at ~L843, uncond at ~L858), then `neg + g*(pos - neg)`. 50 steps → 100 forwards.
2. **Prompts are always padded to a fixed 512 tokens** (`padding="max_length"`,
   `tokenizer_max_length=512`, Qwen3 text encoder, embeds = 3 hidden layers stacked →
   `joint_attention_dim=15360`). Cond/uncond embeds and `txt_ids` are shape-identical
   (and `txt_ids` values identical) → **batching cond+uncond is exactly lossless**.
   No attention mask is passed to the transformer in either form.
3. **Uncond prompt is the constant `""`** (pipeline hardcodes `negative_prompt = ""`),
   re-encoded through the text encoder **every generation** → memoizable, lossless.
4. Transformer forward recomputes per call: `time_guidance_embed(timestep*1000, guidance)`
   (sinusoidal + 2-layer MLP), then 3 modulation projections
   (`double_stream_modulation_img/txt`: Linear 3072→18432, `single_stream_modulation`:
   Linear 3072→9216), plus `norm_out` (AdaLN, Linear on temb inside). All depend
   **only on (timestep, guidance)** — identical across cond/uncond calls of a step and
   across generations with the same schedule. `guidance=None` for Klein base
   (`guidance_embeds=false`).
5. Blocks: **5 double-stream (`transformer_blocks`) + 20 single-stream
   (`single_transformer_blocks`)**, 24 heads × 128 = 3072 hidden, mlp_ratio 3.0.
   Single blocks are ViT-22B-style parallel blocks (`Flux2ParallelSelfAttention`,
   fused qkv+mlp-in projection `to_qkv_mlp_proj`, fused out `to_out`).
   Double blocks: `attn.to_qkv`, `attn.to_added_qkv`, `attn.to_out[0]`, `attn.to_added_out`,
   `ff`/`ff_context` (`Flux2FeedForward` = `linear_1` (SwiGLU, 2× fan-out) + `linear_2`).
   All linears are bias-free.
6. Blocks receive **precomputed modulation tensors** (`temb_mod*`) and rotary embs from
   the top-level forward — block forwards are clean tensor→tensor functions (good for
   compile/capture).
7. `Flux2Modulation.split` is a static chunk; block-level `if dtype==float16: clip`
   branches are dead under bf16.
8. FoRA (this tree) wraps **every block's `forward` with Python branching** on
   `cache_schedule[step]` → graph breaks under `fullgraph`/cudagraphs.
   It resets per generation via a `scheduler.set_timesteps` hook (the reliable
   once-per-generation hook; `pipe.__call__` cannot be instance-patched).
9. The scheduler is FlowMatch-Euler-style; `set_timesteps` is called exactly once per
   `pipe(...)`, before the loop.
10. VAE = Flux2 AutoencoderKL; decode runs once per image. `compile` lever already
    supports dotted extra targets (e.g. `targets=["transformer","vae.decode"]`).

**Est. budget** (stacked, overlapping-aware, from `sub1s_plan.md` §2 + controlnet):
fp8 −0.25–0.35s · cfg-cache −0.15–0.30s · controlnet-cache −0.10–0.20s ·
lora-fuse −0.05–0.15s · stepcache+cudagraph −0.10–0.15s · micro (mod/prompt/flags/vae)
−0.03–0.08s ⇒ **~0.75–0.95s** from 1.5s.

---

## 2. Infra pre-wiring (ALREADY DONE by the coordinator — do not re-do, do not edit)

Shared files are owned by the coordinator and already contain:

- `config.py`: `_CATEGORY_ORDER = {runtime:0, pipeline:1, sampler:2, cacher:3,
  attention:4, fusion:5, quantizer:6, compiler:7}`; new category bases
  `QuantizerConfig`, `FusionConfig`, `RuntimeConfig`, `PipelineConfig`;
  `OptimizationConfig` gains a `quantizer` slot and an `extras: list[LeverConfig]`
  slot (for multiple levers sharing a category); serialization updated.
- `orchestrator.py`: data-driven compatibility rules (see §5).
- `profiles.py`: new `"turbo"` profile (see §6).
- Subpackage `__init__.py` files for `quantizer/`, `fusion/`, `runtime/`,
  `pipeline/`, and updated `caching/__init__.py` + top-level `__init__.py` —
  these **already import the module files this spec asks you to create**, with the
  exact class names below. If your module or class name differs, the package import
  breaks. Match the contract exactly.

**Rules for every implementation agent:**

- Write **only** the files assigned to your lever (module(s) + one test file +
  one `docs/levers/<name>.md`). Never edit `config.py`, `orchestrator.py`,
  `profiles.py`, any `__init__.py`, `README.md`, `docs/CODEBASE.md`, or another
  lever's files.
- Follow the house pattern (read `caching/fora.py` and `compiler/compile.py` first):
  config dataclass co-located with the lever, `@register_lever(...)`, torch/diffusers
  imported **inside** functions only (import-cheap), NumPy-style docstrings, an
  `apply_x(pipe, ...)`/`disable_x(pipe)` functional API next to the lever fn.
- **Never run anything** — no pytest, no python -c imports, no torch execution.
  Code is validated later on the H100.
- Tests: GPU-free, model-free (fake objects), style of `tests/test_smoke.py` —
  registration, config round-trip, wiring/monkeypatch logic with fakes.
- Levers must be **best-effort**: missing component (e.g. no `pipe.controlnet`,
  no LoRA adapters) → `warnings.warn` + no-op, never raise. Missing optional
  backend → raise `MissingBackendError` with a pip hint (orchestrator catches it).

### Shared runtime conventions (levers that wrap the transformer)

- **Per-generation reset**: hook `pipe.scheduler.set_timesteps` exactly like
  `CacheHelper.wrap_scheduler` (chain-safe: keep the previous function and call it).
- **Step/call counting**: count transformer forwards; `backbone_calls_per_step`
  (2 under separate-call CFG, 1 when batched) converts call count → step index,
  and call parity (0=cond, 1=uncond) distinguishes CFG branches. Same math as
  `CacheHelper`.
- **Compute-path chaining contract**: any lever that replaces
  `transformer.forward` with a wrapper that *sometimes skips compute* must route
  the real compute through `transformer._lvmo_compute_forward` (initialize it to
  the pre-wrap `transformer.forward` if absent, and call it via
  `getattr(transformer, "_lvmo_compute_forward")` **at call time, not closure
  time**) so a later lever (cudagraph) can swap in a captured replay. Pure
  pass-through wrappers (counters) are exempt.

---

## 3. Lever contract table

| # | Agent | Lever (category/name) | Module(s) | Config class | Loss class |
|---|-------|----------------------|-----------|--------------|------------|
| A | fp8 | `quantizer/fp8` | `quantizer/fp8.py` | `Fp8(QuantizerConfig)` | near-lossless |
| B | cfg | `cacher/cfg_cache` + `pipeline/batched_cfg` | `caching/cfgcache.py`, `pipeline/batched_cfg.py` | `CfgCache(CacherConfig)`, `BatchedCfg(PipelineConfig)` | near-lossless / lossless |
| C | controlnet | `cacher/controlnet_cache` | `caching/controlnet.py` | `ControlNetCache(CacherConfig)` | near-lossless |
| D | lora | `fusion/lora_fuse` | `fusion/lora.py` | `LoraFuse(FusionConfig)` | lossless |
| E | runtime | `runtime/backend_flags` + `runtime/vae_tune` | `runtime/flags.py`, `runtime/vae.py` | `BackendFlags(RuntimeConfig)`, `VaeTune(RuntimeConfig)` | lossless |
| F | overhead | `cacher/step_cache` + `compiler/cudagraph` | `caching/stepcache.py`, `compiler/cudagraph.py` | `StepCache(CacherConfig)`, `Cudagraph(CompilerConfig)` | lossless (same math as FoRA) / lossless |
| G | microcache | `cacher/prompt_cache` + `cacher/mod_cache` | `caching/promptcache.py`, `caching/modcache.py` | `PromptCache(CacherConfig)`, `ModCache(CacherConfig)` | lossless |

Lever `status`: `"experimental"` for fp8, cfg_cache, batched_cfg, controlnet_cache,
step_cache, cudagraph; `"stable"` for lora_fuse, backend_flags, vae_tune,
prompt_cache, mod_cache. `supported_torch=">=2.8"` everywhere.

---

## 4. Per-lever specs

### A. `quantizer/fp8` — FP8 dynamic-activation / FP8-weight linears (headline)

**Files:** `src/lvm_optimizer/quantizer/fp8.py`, `tests/test_fp8.py`, `docs/levers/fp8.md`.

**Config** (exact fields):
```python
@dataclass
class Fp8(QuantizerConfig):
    lever_name: ClassVar[str] = "fp8"
    targets: list[str] = field(default_factory=lambda: ["transformer", "controlnet"])
    exclude: list[str] = field(default_factory=lambda: [
        "x_embedder", "context_embedder", "time_guidance_embed",
        "modulation", "norm", "proj_out", "embedder",
    ])          # substring match on fully-qualified module name
    granularity: str = "per_row"     # "per_row" | "per_tensor"
    min_dim: int = 1024              # skip linears with in_features or out_features below this
```

**Mechanism:** torchao `quantize_(module, float8_dynamic_activation_float8_weight(...))`
(e4m3, `PerRow()` granularity when `granularity="per_row"`) applied to each named
target component present on the pipe. Use a module-filter function
(`filter_fn(mod, fqn)`) implementing: `isinstance(mod, nn.Linear)`, both dims ≥
`min_dim`, dims divisible by 16 (`torch._scaled_mm` requirement), and no `exclude`
substring in the fqn. Emits `torch._scaled_mm`, which Inductor fuses under
torch.compile (this lever runs **before** the compiler by category order).
Import torchao lazily inside `apply`; if missing → `MissingBackendError`
(`pip install lvm-optimizer[fp8]` hint; also mention `torchao>=0.7`).
Guard hardware: require compute capability ≥ 8.9 via `ctx.hardware` (else warn+no-op).
Handle torchao API drift: try `Float8DynamicActivationFloat8WeightConfig` (new-style
config object) first, fall back to `float8_dynamic_activation_float8_weight()`.

**What stays bf16 (why the exclude list):** embedders and modulation/AdaLN linears
are tiny and precision-critical; `proj_out` maps to latent space (quality-critical,
and its 128-dim output fails `min_dim` anyway).

**Interactions:** must run after `fusion/lora_fuse` (category order guarantees it —
fusing into quantized weights is impossible); composes with compile; `aoti` → warn
(pre-wired in orchestrator).

### B. CFG levers

**Files:** `src/lvm_optimizer/caching/cfgcache.py`, `src/lvm_optimizer/pipeline/batched_cfg.py`,
`tests/test_cfg.py`, `docs/levers/cfg.md`.

**B1. `cacher/cfg_cache`** — reuse the *uncond* prediction across steps.
```python
@dataclass
class CfgCache(CacherConfig):
    lever_name: ClassVar[str] = "cfg_cache"
    # cache_interval: recompute uncond every Nth step (from CacherConfig, default 3 → set 2 here? keep base default)
    # start_step: full cond+uncond before this step (base field)
    # end_step: resume full uncond from this step to the end (base field, default None)
    uncond_call_index: int = 1       # which per-step transformer call is the uncond one
```
Wrap `transformer.forward` (pass-through counting wrapper + conditional skip):
maintain `step` / call-parity via the shared convention (`backbone_calls_per_step`
from config, default 2). On a call whose parity == `uncond_call_index`:
- if `step < start_step` or `step % cache_interval == 0` (schedule says refresh) or
  (`end_step is not None and step >= end_step`): call through
  `_lvmo_compute_forward`, cache the result (the full return value — handle both
  tuple and `Transformer2DModelOutput`, keyed on nothing else; batch/shape is fixed).
- else: **skip the forward entirely** and return the cached result.
Cond calls (parity 0) always compute. Reset cache + counters via the
`set_timesteps` hook. This halves ~(1 − 1/interval) of uncond forwards: interval 2
⇒ 25% of all forwards skipped. Near-lossless: uncond ("") prediction drifts slowly;
the CFG *difference* uses a slightly stale uncond. Document recommended
`start_step≈4`, `end_step≈steps-2` guards.

**B2. `pipeline/batched_cfg`** — one batch-2 forward instead of two batch-1 forwards.
```python
@dataclass
class BatchedCfg(PipelineConfig):
    lever_name: ClassVar[str] = "batched_cfg"
```
Exactly lossless (fact §1.2). Implementation: patch **the denoise-loop callsite**
by swapping the instance's class:
`pipe.__class__ = type(f"Batched{cls.__name__}", (cls,), {"__call__": batched_call})`,
where `batched_call` is a copy of `Flux2KleinPipeline.__call__`'s structure with the
two transformer calls replaced by one:
`hidden_states=torch.cat([latent_model_input]*2)`, `encoder_hidden_states=
torch.cat([prompt_embeds, negative_prompt_embeds])`, `timestep=t.expand(2*B)/1000`,
ids unchanged (transformer takes `ids[0]` when 3-D; cond/uncond ids are identical —
assert shapes equal, fall back to two calls otherwise), then
`noise_pred, neg_noise_pred = chunk(out, 2)`. Read the real
`pipeline_flux2_klein.py` (~L780–L890) and mirror argument handling faithfully,
including the `image_latents` concat and the `noise_pred[:, :latents.size(1)]` slice.
Guard: only patch when `type(pipe).__name__` contains `"Flux2Klein"` or the pipe has
the expected attributes (`transformer`, `scheduler`, `do_classifier_free_guidance`);
otherwise warn + no-op (the user ports the pattern to their custom InOutPipeline —
document this in `docs/levers/cfg.md` with a copy-paste diff of the loop).
Store the original class on the pipe (`pipe._lvmo_orig_class`) and provide
`disable_batched_cfg(pipe)`. Note in docs: any cacher's
`backbone_calls_per_step` must then be 1, and `cfg_cache` becomes a no-op
(orchestrator warns; both pre-wired).

### C. `cacher/controlnet_cache` — interval-reuse controlnet residuals

**Files:** `src/lvm_optimizer/caching/controlnet.py`, `tests/test_controlnet_cache.py`,
`docs/levers/controlnet_cache.md`.

```python
@dataclass
class ControlNetCache(CacherConfig):
    lever_name: ClassVar[str] = "controlnet_cache"
    # cache_interval / start_step / end_step / backbone_calls_per_step from base
```
The user's controlnet (4 double + 6 single Flux2 blocks) costs ~45% of a base
transformer forward and runs every step (×2 under CFG). Control features evolve
smoothly across timesteps → interval caching is near-lossless.

Wrap `pipe.controlnet.forward` (if `pipe.controlnet` missing → warn + no-op; also
support `pipe.controlnet` being a Multi/list — wrap each). Same schedule math as
FoRA (`get_cache_schedule`: recompute on `start_step`-prefix and every
`cache_interval`-th step), keyed by call parity for CFG (cond and uncond get
separate caches). On reuse steps return the cached output object (tuples of block
residual lists — return as-is, do not clone). Reset via `set_timesteps` hook on
`pipe.scheduler`. Counter driven by **controlnet** calls (it's called once per
transformer forward in ControlNet flux pipelines). Provide
`apply_controlnet_cache(pipe, ...)` / `disable_controlnet_cache(pipe)`.
Note: independent from FoRA/step_cache (different module), composes freely.

### D. `fusion/lora_fuse` — fold LoRA weights into base linears

**Files:** `src/lvm_optimizer/fusion/lora.py`, `tests/test_lora_fuse.py`,
`docs/levers/lora_fuse.md`.

```python
@dataclass
class LoraFuse(FusionConfig):
    lever_name: ClassVar[str] = "lora_fuse"
    components: list[str] = field(default_factory=lambda: ["transformer", "controlnet"])
    lora_scale: float = 1.0
    unload: bool = True              # drop adapter modules after fusing
```
Unfused PEFT LoRA adds 2 extra GEMMs + adds per adapted linear per forward
(~5–15% of linear time). Fusing is **mathematically lossless** (W ← W + s·BA) and
also unblocks fp8 (quantizing unfused LoRA wraps ExtractedLinear modules poorly)
and compile (adapter branches cause guard churn).

Mechanism, in order of preference: (1) `pipe.fuse_lora(components=..., lora_scale=...)`
+ `pipe.unload_lora_weights()` when the pipe has the diffusers LoRA mixin **and**
adapters are actually loaded; (2) per-component `module.fuse_lora(lora_scale)` /
peft `merge_and_unload`-style fallback for bare components (e.g. a controlnet not
covered by the pipeline mixin — check `getattr(m, "peft_config", None)`).
Detect "no adapters loaded" (e.g. empty `peft_config` / no `lora_` params) → warn +
no-op. Never raise on partial success: fuse what exists, report what was fused via
the warning text. Category `fusion` (order 5) → guaranteed before quantizer/compiler.

### E. Runtime levers

**Files:** `src/lvm_optimizer/runtime/flags.py`, `src/lvm_optimizer/runtime/vae.py`,
`tests/test_runtime.py`, `docs/levers/runtime.md`.

**E1. `runtime/backend_flags`**
```python
@dataclass
class BackendFlags(RuntimeConfig):
    lever_name: ClassVar[str] = "backend_flags"
    allow_tf32: bool = True
    matmul_precision: str = "high"           # torch.set_float32_matmul_precision
    fp16_reduced_reduction: bool = True      # allow_fp16_reduced_precision_reduction (+bf16 twin)
    cudnn_benchmark: bool = True
    inductor_tweaks: bool = True
```
Sets: `torch.backends.cuda.matmul.allow_tf32`, `torch.backends.cudnn.allow_tf32`,
`torch.set_float32_matmul_precision`, `torch.backends.cuda.matmul.
allow_fp16_reduced_precision_reduction` (and `allow_bf16_...` if present),
`torch.backends.cudnn.benchmark`. When `inductor_tweaks`: guarded
(`try/except AttributeError` per knob, inductor config is private API)
`torch._inductor.config.coordinate_descent_tuning = True`,
`.epilogue_fusion = True`, `.fx_graph_cache`/env `TORCHINDUCTOR_FX_GRAPH_CACHE=1`
(warm-restart compile cache), `.conv_1x1_as_mm = True`. Every set is
best-effort; record what was applied on `pipe._lvmo_backend_flags` for
introspection. Global process-level state — document that.

**E2. `runtime/vae_tune`**
```python
@dataclass
class VaeTune(RuntimeConfig):
    lever_name: ClassVar[str] = "vae_tune"
    channels_last: bool = True
    disable_slicing: bool = True
    disable_tiling: bool = True
```
`pipe.vae.to(memory_format=torch.channels_last)` (conv-heavy decoder → measurable
H100 win), `pipe.vae.disable_slicing()/disable_tiling()` if the methods exist
(latency > memory tradeoff on 80GB). No-op with warning if `pipe.vae` absent.
Docs note: pair with `Compile(targets=[..., "vae.decode"])`.

### F. Overhead levers (design-coupled pair, one agent)

**Files:** `src/lvm_optimizer/caching/stepcache.py`, `src/lvm_optimizer/compiler/cudagraph.py`,
`tests/test_stepcache_cudagraph.py`, `docs/levers/stepcache_cudagraph.md`.

**F1. `cacher/step_cache`** — FoRA math, zero graph breaks.
```python
@dataclass
class StepCache(CacherConfig):
    lever_name: ClassVar[str] = "step_cache"
    # cache_interval / start_step / end_step / backbone_calls_per_step from base
```
Same schedule and same numerics as FoRA, but the cache decision lives **outside**
the blocks, at `transformer.forward` level, so compiled block graphs stay pristine
(FoRA's per-block Python branching is what forces graph breaks/recompiles).

- On **compute** steps: run the full forward via `_lvmo_compute_forward`, but also
  capture the final pre-output hidden state. Implementation without touching block
  code: temporarily-installed lightweight capture = wrap the *call* by re-deriving
  the output path — concretely, replace `transformer.forward` with a wrapper that on
  compute steps calls a `_full_forward_capture(transformer, args, kwargs)` helper
  which duplicates the top-level `Flux2Transformer2DModel.forward` body (embed →
  double blocks → concat → single blocks → slice txt) **by calling the transformer's
  own submodules** (`x_embedder`, `transformer_blocks`, …), stores
  `hidden_states` (post-blocks, pre-`norm_out`, image-token slice) plus static
  extras, then finishes with `norm_out(h, temb)` + `proj_out`. Cache per call
  parity (cond/uncond).
- On **reuse** steps: recompute only `temb = time_guidance_embed(timestep*1000, guidance)`
  → `norm_out(cached_h, temb)` → `proj_out` → return in the caller's expected form
  (`return_dict` handling identical to the real forward). This is exactly what FoRA
  computes on cached steps (blocks return stale outputs; final AdaLN uses fresh temb).
- Duplicating the forward body is acceptable **only** because the vendored
  diffusers is version-pinned; assert the transformer is a
  `Flux2Transformer2DModel` (by class name string) and fall back to warn+no-op
  otherwise. Keep the duplicated body minimal and comment which file/lines it mirrors.
- Reset via `set_timesteps` hook; respect the compute-path chaining contract (§2) —
  the *blocks path* inside `_full_forward_capture` is what cudagraph will capture,
  so factor it as `transformer._lvmo_blocks_forward(hs, ehs, mods, rope)` (a plain
  function attribute) that cudagraph can swap.
- Mutually exclusive with `fora` (orchestrator pre-wired to reject the combo).

**F2. `compiler/cudagraph`** — manual CUDA-graph capture of the block path.
```python
@dataclass
class Cudagraph(CompilerConfig):
    lever_name: ClassVar[str] = "cudagraph"
    inner_mode: str | None = "max-autotune"   # torch.compile the blocks first; None = eager capture
    # warmup / warmup_runs from CompilerConfig
```
Why not `mode="reduce-overhead"`: sageattn2's kernel breaks Inductor's cudagraph
integration (§8 warning in orchestrator). Manual stream capture tolerates any
graph-safe kernel (no host sync inside), including Sage's.

Terminal compiler lever (alternative to `compile`/`aoti` in the `compile` slot):
1. If `inner_mode` is not None: regionally compile the transformer exactly like the
   `compile` lever does (`compile_repeated_blocks(mode=inner_mode, ...)`) — reuse
   `compiler/_common.py` helpers, do not copy code.
2. Warm up (`warmup_components` with `ctx.config.resolve_example_inputs()`,
   ≥3 runs — autotune must be fully settled or capture bakes in a recompile).
3. Capture: allocate static input tensors from the example inputs, run
   `torch.cuda.graph(g)` capture of `transformer._lvmo_compute_forward` (or plain
   `forward` if no cacher installed), keyed by the input shape/dtype tuple. Replay
   path: `copy_` inputs into static buffers → `g.replay()` → return **clones** of
   the static outputs. Non-tensor kwargs (`return_dict`, `joint_attention_kwargs`)
   must be captured as constants; guard: if a later call's non-tensor kwargs differ
   or shapes mismatch → fall back to the original forward (do not error, do not
   capture a second graph in v1 — warn once).
4. Install as `transformer._lvmo_compute_forward` (chaining contract §2) when a
   cacher wrapper is present, else as `transformer.forward`.
`disable_cudagraph(pipe)` restores. Status `experimental`; docs must carry the
"validate on H100 before trusting" caveat and the known sage/capture risk.
Capture happens lazily on the **first real call** if example inputs are absent
(document: first image is slow).

### G. Micro-caches (lossless)

**Files:** `src/lvm_optimizer/caching/promptcache.py`, `src/lvm_optimizer/caching/modcache.py`,
`tests/test_microcache.py`, `docs/levers/microcache.md`.

**G1. `cacher/prompt_cache`**
```python
@dataclass
class PromptCache(CacherConfig):
    lever_name: ClassVar[str] = "prompt_cache"
    max_entries: int = 32
```
Wrap `pipe.encode_prompt` (bound method → store original, set instance attribute)
with an LRU (`collections.OrderedDict`) keyed by
`(tuple(prompts), max_sequence_length, device_str, dtype_str, other hashable kwargs)`;
skip caching entirely (call through) when the call carries unhashable/tensor args
(e.g. `prompt_embeds is not None`). Store the returned tensors detached; return
them directly (callers don't mutate embeds). Biggest win: the constant `""` uncond
prompt (one full 512-token Qwen3 pass saved **every generation**), plus repeated
user prompts. Exactly lossless (same tensors). `disable_prompt_cache(pipe)` restores.

**G2. `cacher/mod_cache`** — timestep-embedding + modulation memoization.
Targets fact §1.4: per transformer forward, `time_guidance_embed` + 3 modulation
projections (+ `norm_out.linear` input) are pure functions of the step. ~100
forwards/image recompute them identically (cond/uncond share t) and every
generation with the same schedule recomputes all of them.

```python
@dataclass
class ModCache(CacherConfig):
    lever_name: ClassVar[str] = "mod_cache"
    cache_norm_out: bool = True
```
Design (lazy memo, **sync-free in the loop**):
- Wrap `transformer.forward` with a pass-through counter (shared convention §2:
  `backbone_calls_per_step`, default 2; parity ignored — cond/uncond share t).
- Wrap `time_guidance_embed.forward`, `double_stream_modulation_img.forward`,
  `double_stream_modulation_txt.forward`, `single_stream_modulation.forward`
  (and `norm_out.linear.forward` when `cache_norm_out` — note `norm_out` applies
  `linear(silu(temb))`; wrap the **linear** and key on step, the silu input is
  step-pure too... simpler and safer: wrap `norm_out.forward` is NOT possible
  (takes hidden states); wrap `norm_out.linear` only): each wrapper keys its memo
  on `(schedule_key, step_index, batch_size)` — on miss compute+store, on hit
  return the stored tensor.
- `schedule_key`: set via the `set_timesteps` hook = `(len(timesteps),
  float(timesteps[0]), float(timesteps[-1]), num_steps-hash)` computed **once per
  generation** (host access at set_timesteps time is one negligible sync outside
  the loop). Changing schedule/resolution (FlowMatch shift depends on seq len)
  changes the key → stale entries never reused. Keep memos across generations
  (that's the point); cap at a few schedules (dict of dicts, evict oldest).
- Batch-size in the key handles BatchedCfg (batch 2) transparently.
- Wrappers must check `torch.is_grad_enabled()` → call through uncached (safety).
- Exactly lossless: returns the identical tensors the modules would produce.
`disable_mod_cache(pipe)` restores all wrapped forwards.

---

## 5. Compatibility rules (pre-wired in orchestrator.py — for reference)

Errors: `aoti` × {`fora`,`step_cache`,`cfg_cache`,`controlnet_cache`,`prompt_cache`,
`mod_cache`,`sageattn2`} · `cudagraph` × `fora` · `fora` × `step_cache`.
Warnings: `aoti` × `fp8` · `cudagraph` × `sageattn2` · `batched_cfg` × `cfg_cache`
(cfg_cache no-ops) · `batched_cfg` × {`fora`,`step_cache`,`controlnet_cache`,
`mod_cache`} (set `backbone_calls_per_step=1`) · existing `fora`/`sage` × `compile`.

## 6. `"turbo"` profile (pre-wired in profiles.py — for reference)

```python
OptimizationConfig(
    caching   = StepCache(cache_interval=3, start_step=8, backbone_calls_per_step=2),
    attention = SageAttention2(),
    quantizer = Fp8(),
    compile   = Compile(mode="max-autotune", targets=["transformer", "vae.decode"]),
    extras    = [BackendFlags(), VaeTune(), LoraFuse(), PromptCache(), ModCache(),
                 CfgCache(cache_interval=2, start_step=4),
                 ControlNetCache(cache_interval=2, start_step=4)],
)
```
Alternatives (documented, not defaulted): `compile=Cudagraph()` instead of
`Compile` when sage × inductor-cudagraphs misbehaves; `extras += [BatchedCfg()]`
*instead of* `CfgCache` (then `backbone_calls_per_step=1` everywhere).

## 7. Validation order on the H100 (user-run, later)

1. parity: `backend_flags`+`vae_tune`+`lora_fuse`+`prompt_cache`+`mod_cache` — must be
   bit-comparable (PSNR ≈ ∞ for lossless levers apart from tf32 flag effects).
2. `+fp8` — gate PSNR≥30/SSIM≥0.95 vs bf16 reference.
3. `+step_cache` (vs fora: same output, lower latency), then `+cudagraph`.
4. `+cfg_cache` / `+batched_cfg` (pick per measurement), `+controlnet_cache`.
5. `Optimizer(cfg, measure=True).report()` per lever for real deltas.
