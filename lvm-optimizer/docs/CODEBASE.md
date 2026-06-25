# Codebase guide

Every file in `lvm-optimizer`: what it does, what it contains, and how to modify it.
Layout is `src/` (import name `lvm_optimizer`, distribution `lvm-optimizer`).

```
src/lvm_optimizer/
├── __init__.py        public API surface; imports lever subpackages so they register
├── py.typed           PEP 561 marker (ships type info)
├── registry.py        @register_lever, Lever dataclass, lookups, MissingBackendError
├── config.py          config infra only: LeverConfig + Sampler/Cacher/CompilerConfig bases, QualityGate, OptimizationConfig (concrete configs live with their levers)
├── hardware.py        detect() -> HardwareInfo; torch/capability stamp helpers
├── profiler.py        Profiler + ProfileResult (latency timing + output capture)
├── warmup.py          warmup() utility
├── orchestrator.py    Orchestrator engine: ordering, gates, rollback, report, compat
├── optimizer.py       Optimizer class + optimize(); recipe save/load
├── profiles.py        "quality"/"balanced"/"max" -> OptimizationConfig
├── sampler/olss.py    OLSS lever (STUB)
├── caching/
│   ├── fora.py        FORA lever (implemented) + CacheHelper
│   └── _base.py       BlockCache — shared hook plumbing for caching levers (scaffold)
└── compiler/
    ├── _common.py     component resolution + warmup driver (preflight helpers removed for now)
    ├── compile.py     torch.compile lever (implemented)
    └── aoti.py        AOTInductor lever (implemented) + AOTIRunner
```

Dependency direction (who imports whom): `registry` and `hardware` are the leaves;
`config` uses `hardware`; `orchestrator` uses `config`/`registry`/`hardware`/`profiler`;
`optimizer` uses `orchestrator`/`config`/`registry`/`profiles`; levers use
`config`/`registry`/`warmup`; `__init__` ties it together and imports the lever
subpackages for their registration side effect. No import cycles.

---

## `__init__.py` — public surface

**Does:** re-exports the public API and triggers lever registration.

**Contains:** imports from `config`, `registry`, `hardware`, `warmup`, `optimizer`,
`orchestrator`, `profiles`; the line `from . import caching, compiler, sampler` that
runs each lever's `@register_lever`; `__version__ = _pkg_version()`; `__all__`.

**Modify when:** you add something users should import directly. Add the import and the
name to `__all__`. If you add a **new lever subpackage**, add it to the
`from . import ...` registration line so it self-registers on import.

---

## `registry.py` — lever registry

**Does:** maps `(category, name)` to a `Lever` and lets levers register themselves.
Dependency-free (no torch) so importing it is cheap.

**Contains:**
- `Lever` (frozen dataclass): `category, name, apply, config_cls, status="stable",
  supported_torch=None, serializable=True`.
- `register_lever(category, name, config_cls, *, status, supported_torch, serializable)`
  — decorator; returns the function unchanged.
- `get_lever(category, name) -> Lever` (clear `KeyError` if absent).
- `available_levers() -> {category: [names]}`, `iter_levers() -> [Lever]`.
- `MissingBackendError(ImportError)` — shared so levers and the orchestrator can raise it.
- Module-global `_REGISTRY: {category: {name: Lever}}`.

**Modify when:**
- New lever metadata field (e.g. `min_capability`) → add to `Lever` and the
  `register_lever` kwargs.
- Change duplicate-registration behavior (currently last-writer-wins via `setdefault`
  + assignment) → edit `register_lever`.

---

## `config.py` — typed configuration + serialization

**Does:** defines the typed per-lever configs, the top-level `OptimizationConfig`, and
versioned JSON save/load.

**Contains:**
- `LeverConfig` (base): `enabled=True`; `category`/`lever_name` ClassVars; `to_dict()`
  → `{"category","lever","params"}`; `from_dict()` (dispatches to the right subclass on
  the base, constructs directly on a subclass; ignores unknown params for
  forward/back-compat). `__init_subclass__` auto-registers each subclass in
  `_CONFIG_REGISTRY` keyed by `(category, lever_name)` — this is how `from_dict`
  rebuilds the right type without importing lever modules.
- **Per-category base configs** — `SamplerConfig`, `CacherConfig`, `CompilerConfig`
  carry the fields shared by every lever in a category (e.g. `CacherConfig`:
  `cache_interval/start_step/backbone_calls_per_step/end_step`; `CompilerConfig`:
  `warmup/warmup_runs`). They
  set `category` but no `lever_name`, so they are **not** registered as concrete
  configs.
- The **concrete configs** (`Olss`, `Fora`, `Compile`, `AOTI`) are **not** defined here
  — they're co-located with their levers (`sampler/olss.py`, `caching/fora.py`,
  `compiler/compile.py`, `compiler/aoti.py`), each subclassing its category base and
  adding only its own fields (fields in USAGE §4), then re-exported by its subpackage's
  `__init__.__all__`. Add another cacher (FOCA/TaylorSeer) as a new `caching/*.py`
  subclassing `CacherConfig` — no repeated shared knobs, and `config.py` is untouched.
- `QualityGate` — `min_psnr/min_ssim/max_latency_ms/reference_prompt` + `to_dict/from_dict`.
- `OptimizationConfig` — slots `sampler/caching/compile/quality_gate/device/
  calibration_data/example_inputs`; `active_levers()` (sorted by `_CATEGORY_ORDER`);
  `resolve_example_inputs()` (returns `example_inputs`, else fills + stores the
  hardcoded `default_example_inputs()`); `to_dict/from_dict/save/load`. `example_inputs`
  and `calibration_data` are runtime fields — **not serialized**.
- `default_example_inputs()` — module-level hardcoded fallback (FLUX.2 transformer at
  1024×1024, bf16); torch imported lazily, so only paid at lever time.
- `SCHEMA_VERSION = 1`; `_CATEGORY_ORDER` (the canonical lever order, §5.1);
  `_CONFIG_REGISTRY`; `_pkg_version()`; `_migrate()` (validates `schema_version`, warns
  on lib/torch/capability drift).

**Modify when:**
- **Add a field to an existing lever config** → add a dataclass field with a default.
  Serialization is automatic (`to_dict` walks `dataclasses.fields`). Old files still
  load (unknown/missing params are tolerated).
- **Add a new lever category** (e.g. `attention`) → (1) ensure `_CATEGORY_ORDER` has it
  (`attention` and `quantizer` are already reserved); (2) add a **slot** to
  `OptimizationConfig` (e.g. `attention: LeverConfig | None = None`); (3) add that slot
  to the `slots` list in `active_levers()`; (4) add it to `to_dict()`/`from_dict()`'s
  `levers` mapping. Then write the lever + config class as usual.
- **Change the serialized format** → bump `SCHEMA_VERSION` and add a migration branch in
  `_migrate()` keyed on the old version (never silently reinterpret old files, §13.2).
- **Change ordering** → edit `_CATEGORY_ORDER` (lower number runs first; compiler must
  stay highest/last).

---

## `hardware.py` — device autodetect

**Does:** detects device/capability/dtype; provides the env stamp helpers used by
serialization. torch imported lazily.

**Contains:**
- `HardwareInfo` (frozen): `device, cc, dtype, name`; `.sm` (`"sm_90"`); `.torch_dtype()`
  (resolves the dtype string to a real `torch.dtype`).
- `detect(device=None) -> HardwareInfo` — respects an explicit `device`, degrades to CPU
  when CUDA/torch absent, recommends bf16 on sm_80+ else fp16.
- `torch_version()`, `capability_string()` — used to stamp configs (§13.2).

**Modify when:**
- Dtype policy (e.g. fp8 on newer GPUs) → edit `detect()`.
- Add a backend (ROCm/XPU) → extend the device branches in `detect()`.

---

## `profiler.py` — latency profiler

**Does:** times `pipe(prompt, ...)` calls (median of N runs, CUDA-synced) and captures
an output for quality comparison. Used by the orchestrator for gates and latency deltas.

**Contains:**
- `ProfileResult`: `latency_ms, output, latencies_ms, num_runs, device`.
- `Profiler(warmup_runs=1, timed_runs=3, prompt, height, width, steps)` with
  `profile(pipe, *, prompt, height, width, steps, warmup_runs, timed_runs,
  capture_output)`.
- Helpers `_try_torch`, `_sync`, `_extract_output` (pulls `.images[0]` if present).

**Modify when:**
- Want VRAM/throughput metrics → extend `ProfileResult` and `Profiler.profile`.
- Different call signature for a non-diffusers pipe → adjust `Profiler._run`
  (it already falls back to `pipe(prompt)` on `TypeError`).

---

## `warmup.py` — pipe-level warmup utility

**Does:** runs throwaway inferences at the deployment shape (calling `pipe(prompt, ...)`)
to absorb compile/autotune/cudagraph cost. This is the public **`lvmo.warmup`** for
manual use. (The compile/aoti levers no longer use this — they warm the compiled
**components** directly via `compiler/_common.warmup_components`, using the inputs in
`config.example_inputs`, with no dependence on the pipeline's call signature.)

**Contains:** `warmup(pipe, *, num_runs=2, prompt="warmup", height=1024, width=1024,
steps=4, ctx=None)`. No-op if `pipe` isn't callable; CUDA-synced between runs.

**Modify when:** you need warmup to pull the shape from `ctx` automatically — currently
callers pass explicit `height/width/steps` (the levers pass `ctx.height/width/steps`).

---

## `orchestrator.py` — the engine

**Does:** applies a config's levers in canonical order with hardware context, §8
compatibility checks, quality gates, rollback, and a structured report. The public
`Optimizer` wraps this.

**Contains:**
- `IncompatibleLeversError(ValueError)`; re-exports `MissingBackendError`.
- `LeverContext`: `device, dtype, hardware, original_pipe, config, height, width, steps`
  — handed to every lever's `apply(pipe, cfg, ctx)`.
- `LeverRecord`: per-lever outcome (`applied, rolled_back, latency_before/after_ms,
  latency_delta_ms, gate, error`).
- `Orchestrator(config, *, on_gate_fail="stop", measure=False)` (deprecated `profile=` alias):
  - `apply(pipe)` — the main loop (compat check → build ctx → reference profile if gated
    → per lever: preflight, profile-before, `lever.apply`, profile-after, gate eval,
    rollback).
  - `report()` — the dict described in USAGE §6.
  - `_check_compatibility()` — §8 rules (fora+aoti error; fora+compile warn; compile slot
    must be category "compiler").
  - `_build_context()` — `hardware.detect(config.device)` → `LeverContext`; resolves a
    real `torch.dtype` when torch is present; derives target `height/width/steps` from
    the AOTI/Olss configs.
  - `_preflight_lever()` — warns on `experimental`/`deprecated` status.
  - `_evaluate_gate()` — latency + PSNR/SSIM comparison.
- `_quality_metrics(...)` — module-level; imports numpy + skimage lazily, raises
  `MissingBackendError` if absent.

**Modify when:**
- **Add a compatibility rule** → `_check_compatibility()`.
- **Change rollback semantics / add per-lever undo** → the loop in `apply()` (it tracks
  `last_good`; in-place mutations aren't reversed in v1).
- **Add `force=`/per-lever override** → do it here, and make sure it still logs the
  exact check bypassed (§13.6 — no silent escape hatch).
- **Richer gate metrics (LPIPS, etc.)** → `_evaluate_gate` + `_quality_metrics`.
- **Pass more to levers** → add fields to `LeverContext` and set them in `_build_context`.

---

## `optimizer.py` — public Optimizer + optimize()

**Does:** the public façade. `optimize()` resolves a profile/config and applies it;
`Optimizer` is the reusable object with `report()` and recipe persistence.

**Contains:**
- `Optimizer(config, *, on_gate_fail="stop", measure=False)` (deprecated `profile=` alias): `apply(pipe)`, `report()`,
  `save_recipe(path)` (refuses if an active lever is non-serializable/unregistered, §13.4),
  `load_recipe(path, **kwargs)` (classmethod → rebuilt `Optimizer`).
- `optimize(pipe, *, profile="balanced", config=None, on_gate_fail="stop", measure=False, return_report=False, **overrides)`
  — returns the pipe, or `(pipe, report)` when `return_report=True`.
  `profile` is the preset **name**; `measure` is the per-lever latency toggle (threaded
  to `Optimizer(..., measure=...)`). Passing `profile=True` raises a clear error. The
  legacy `profile=` *bool* on `Optimizer`/`Orchestrator` still works with a
  `DeprecationWarning`.

**Modify when:**
- Different recipe format / metadata → `save_recipe`/`load_recipe`.

---

## `profiles.py` — presets

**Does:** named functions returning an `OptimizationConfig`.

**Contains:** `_quality`, `_balanced`, `_max`; the `_PROFILES` dict; `get_profile(name)`
and `available_profiles()`.

**Modify when:** **add a profile** → write a `_myprofile() -> OptimizationConfig` and add
`"myprofile": _myprofile` to `_PROFILES`. (Note the current `_max` is `olss+fora+aoti`,
which the orchestrator rejects until FORA is export-safe — see USAGE §3.)

---

## `sampler/olss.py` — STUB lever

**Does:** a registered no-op (`status="experimental"`) that returns the pipe unchanged.

**Contains:** the `Olss` config + a `@register_lever`-decorated function with a
`# TODO(maintainer)` docstring.

**Modify when (maintainer's job):** implement `olss(pipe, cfg, ctx)` — fit the subspace,
install the reduced schedule on `pipe.scheduler` / patch the denoise loop. Must run
*before* caching. Uses `cfg.num_inference_steps`, `cfg.num_basis`.

## `caching/fora.py` — FORA lever (implemented)

**Does:** feature caching across denoising steps — after `start_step`, only every
`cache_interval`-th step recomputes transformer block outputs; the rest reuse a cache.

**Contains:** the `Fora` config (subclassing `CacherConfig`; knobs `cache_interval`,
`start_step`, `backbone_calls_per_step`); the `fora(pipe, cfg, ctx)` lever, which calls
`apply_fora(pipe, ...)`; and the `CacheHelper` class + `apply_fora`/`disable_fora`/
`reset_fora` helpers (pure-Python `forward` wrapping — **no torch import**).

**Notes:** `apply_fora`'s first param is named `transformer` but is actually the **pipe**
(`CacheHelper` reads `pipe.transformer`/`pipe.scheduler` and wraps `pipe.__call__`).
Incompatible with `aoti` (hooks/control flow break `torch.export`, §8); if you make it
export-safe, relax that rule in `orchestrator._check_compatibility`.

---

## `compiler/compile.py` — torch.compile lever (implemented)

**Does:** compiles `pipe.transformer` (and optionally the VAE decoder).

**Contains:** the `Compile` config (subclassing `CompilerConfig`) and
`compile_lever(pipe, cfg, ctx)` (`import torch`; best-effort QKV fusion; regional
compilation via `transformer.compile_repeated_blocks(mode=, fullgraph=, dynamic=)` with
full-module fallback; other `cfg.targets` (`vae.decode`/`vae.encode`/...) via a generic
in-place `torch.compile`; then **component-level warmup** of whatever it compiled).
Shared resolution + the warmup driver (`resolve_callable` / `warmup_components` /
`as_args_kwargs`) live in `compiler/_common.py`. Warmup inputs come from
`config.example_inputs[component]` (via `resolve_example_inputs()`, which falls back to
the hardcoded `default_example_inputs()` for the transformer).

**Modify when:**
- New `Compile` knob (e.g. `compile_text_encoder`) → add the field in `config.py` and
  handle it here.
- Different regional-compilation API in your diffusers version → the regional branch.

---

## `compiler/aoti.py` — AOTInductor lever (implemented)

**Does:** exports the transformer with `torch.export`, AOT-compiles to a `.pt2`, writes a
version sidecar, and swaps in an `AOTIRunner`.

**Contains:**
- the `AOTI` config (subclassing `CompilerConfig`): `package_path`, `max_autotune`,
  `dynamic_shapes`.
- `aoti_lever(pipe, cfg, ctx)` — `import torch` → `config.resolve_example_inputs()["transformer"]`
  (raises if missing) → `torch.export.export(...)` → `aoti_compile_and_package(...)`
  → sidecar write+verify → `aoti_load_package` → wrap in `AOTIRunner` → warmup the
  transformer (via `warmup_components`).
- `AOTIRunner` — plain class (not `nn.Module`); `__getattr__` delegates to the original
  transformer (so `config`/`dtype`/`cache_context`/`.to()` keep working), `__call__`/
  `forward` route the tensor inputs through the loaded package (`_invoke` tries kwargs
  then positional), map output back to `Transformer2DModelOutput`, and `_validate_shapes`
  warns on runtime/export shape mismatch.
- `_write_sidecar`/`_verify_sidecar` (torch+capability stamp; warn on mismatch).
- `SIDECAR_SCHEMA_VERSION`. (Torch/CUDA preflight checks were removed for now — the
  lever just `import torch`; re-add later.)

**Modify when (most likely spots on first GPU run):**
- **Inputs don't match your model** → pass `config.example_inputs["transformer"]`
  explicitly, or edit the hardcoded `config.default_example_inputs()` (a full builder
  module is planned). This same dict drives both export and warmup.
- **Loaded-package call convention differs** → `AOTIRunner._invoke` (the kwargs-vs-
  positional fallback).
- **Dynamic shapes** → currently warns + exports static; implement `dynamic_shapes`
  derivation in `aoti_lever` and pass it to `torch.export.export`.

---

## Common "how do I…" recipes

| Goal | Where |
| --- | --- |
| Add a profile | `profiles.py`: new function + `_PROFILES` entry |
| Add a lever in an existing category | new module under that subpackage holding **both** its config (subclass that category's base, e.g. `CacherConfig`, with only its extra fields) and its `@register_lever` function; then re-export the config + add it to that subpackage's `__init__.__all__`. `config.py` and `__init__.py` are untouched. For cachers, subclass `caching/_base.BlockCache` for the hook plumbing. |
| Add a brand-new category | `config.py`: `_CATEGORY_ORDER` (reserved entries exist), new `OptimizationConfig` slot, update `active_levers()` + `to_dict/from_dict`; then add the lever |
| Change lever order | `config.py`: `_CATEGORY_ORDER` |
| Add a compatibility rule | `orchestrator.py`: `_check_compatibility()` |
| Add a config field | `config.py`: add a dataclass field (serialization is automatic) |
| Bump the save format | `config.py`: `SCHEMA_VERSION` + a branch in `_migrate()` |
| Mark a lever experimental / non-serializable | the `@register_lever(..., status=..., serializable=...)` call |
| New quality metric | `orchestrator.py`: `_evaluate_gate` + `_quality_metrics` |
| Implement OLSS / FORA | `sampler/olss.py` / `caching/fora.py` bodies |
