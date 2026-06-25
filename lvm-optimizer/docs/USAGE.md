# Usage guide

`lvm-optimizer` (`lvmo`) optimizes diffusion pipelines lever-by-lever. You either
pick a named **profile** (one line) or build an explicit **config** of typed
per-lever objects. The orchestrator handles ordering, hardware autodetect, quality
gates, and rollback.

> v1 lever status: `compile`, `aoti`, and `fora` are implemented; `olss` is still a
> registered **no-op stub** (returns the pipe unchanged until its body is filled).

---

## 1. Install

```bash
pip install lvm-optimizer            # light core: torch>=2.8, diffusers, transformers, numpy
pip install lvm-optimizer[quality]   # + scikit-image (needed only for PSNR/SSIM gates)
pip install lvm-optimizer[dev]       # + pytest, build, twine
pip install lvm-optimizer[all]       # compile + quality
```

`import lvm_optimizer` never imports torch/diffusers; each lever imports its backend
inside `apply()`. (The quality gate still raises `MissingBackendError` with a `pip
install` hint for numpy/scikit-image; the compiler levers currently just `import torch`
— a nicer preflight will return later.)

---

## 2. The two entry points

### 2a. `optimize()` — preset-driven (primary path)

```python
import torch
from diffusers import Flux2KleinPipeline
import lvm_optimizer as lvmo

pipe = Flux2KleinPipeline.from_pretrained(
    "black-forest-labs/FLUX.2-klein-4B", torch_dtype=torch.bfloat16).to("cuda")

pipe = lvmo.optimize(pipe, profile="balanced")
img = pipe("a cyberpunk control room", height=1024, width=1024,
           num_inference_steps=50, guidance_scale=4.0).images[0]
```

Signature:

```python
optimize(pipe, *, profile="balanced", config=None, on_gate_fail="stop", measure=False, **overrides)
```

- `profile` — preset **name** (`"quality" | "balanced" | "max"`), a string. Ignored if `config` is given.
- `config` — an explicit `OptimizationConfig`; wins over `profile`.
- `on_gate_fail` — `"stop"` (default) or `"skip"` (see §5).
- `measure` — `True` to profile each lever's before/after latency (extra throwaway
  inferences; off by default). A configured `quality_gate` turns measurement on regardless.
- `**overrides` — set top-level `OptimizationConfig` fields, e.g. `device="cuda"`.

> Note: `profile=` is the preset **name**, not a toggle — for latency profiling use
> `measure=True`. (Passing `profile=True` raises a clear error pointing you to `measure`.)

### 2b. `Optimizer` — explicit, reusable, inspectable

```python
cfg = lvmo.OptimizationConfig(
    sampler=lvmo.Olss(num_inference_steps=8),
    caching=lvmo.Fora(cache_interval=3, start_step=0, backbone_calls_per_step=2),
    compile=lvmo.Compile(mode="max-autotune", regional=True, warmup=True),
    quality_gate=lvmo.QualityGate(min_psnr=25.0),
)
opt = lvmo.Optimizer(cfg, on_gate_fail="stop")
pipe = opt.apply(pipe)
print(opt.report())          # ordering, per-lever latency deltas, gate results, rollbacks
```

Both paths funnel into the same `Orchestrator`.

---

## 3. Profiles (presets)

| Profile | Levers | Notes |
| --- | --- | --- |
| `"quality"` | `Compile(mode="max-autotune")` | Compile only; max fidelity. |
| `"lossless"` | `Fora + Compile` | Feature caching + compile; near-lossless speedup, no step reduction. |
| `"balanced"` (default) | `Olss + Fora + Compile` | `olss` still a no-op stub; `fora`/`compile` are real. |
| `"max"` | `Olss(4 steps) + Fora + AOTI` | **Currently raises** — `fora + aoti` is rejected (§8); see below. |

```python
lvmo.available_profiles()    # ['balanced', 'max', 'quality']
```

> ⚠️ `profile="max"` includes `fora + aoti`, which the compatibility matrix (§8)
> rejects (`torch.export` can't trace FORA's hooks), so `optimize(pipe,
> profile="max")` raises `IncompatibleLeversError`. This is intentional per the spec;
> it becomes usable once FORA is export-compatible or the §8 check is relaxed. Until
> then use `"quality"`/`"balanced"`, or build an explicit config with `Compile`.

---

## 4. The lever configs

Each lever owns a typed config; they live in **category slots** on
`OptimizationConfig`. Every config also has `enabled: bool = True` (set `enabled=False`
to keep it in the config but skip it).

```python
OptimizationConfig(
    sampler=...,          # an Olss (category "sampler")
    caching=...,          # a Fora  (category "cacher")
    compile=...,          # a Compile OR AOTI (category "compiler"; at most one)
    quality_gate=...,     # a QualityGate
    device=None,          # None => autodetect; or "cuda"/"cpu"
    calibration_data=None # reserved for future fit-levers; unused in v1, not serialized
)
```

Per-lever fields (defaults shown):

```python
Olss(num_inference_steps=8, num_basis=4)                       # STUB

Fora(cache_interval=3, start_step=0, backbone_calls_per_step=1)   # implemented
     # cache_interval: recompute every Nth step; backbone_calls_per_step: 2 under CFG

Compile(mode="max-autotune",   # or "reduce-overhead", "default"
        fullgraph=True,
        dynamic=False,         # static shapes => best kernels for fixed H/W
        regional=True,         # compile one repeated block, reuse kernels
        targets=["transformer"],   # which components to compile; e.g. add "vae.decode",
                                   # "vae.encode" (img2img). transformer is special-cased
                                   # (regional); others are a generic torch.compile.
        warmup=True, warmup_runs=2)

AOTI(package_path="transformer.pt2",
     max_autotune=True,
     dynamic_shapes=False,     # static export by default
     warmup=True, warmup_runs=2)
```

> Compiler levers don't build example inputs (yet). You can provide them per component
> via `OptimizationConfig(example_inputs={...})` (a runtime, non-serialized field):
>
> ```python
> example_inputs = {
>     "transformer": {<forward kwargs: hidden_states=..., encoder_hidden_states=..., ...>},
>     "vae.decode": (latent,),     # optional, if you compile vae.decode
> }
> ```
>
> **If you don't pass `example_inputs`, a hardcoded default is used and stored on the
> config** (`config.default_example_inputs()` — standard FLUX.2-Klein transformer at
> 1024×1024, bf16). So `aoti` and `compile` warmup work out-of-the-box for that case;
> override `example_inputs` for any other shape/component (e.g. `vae.decode`,
> `vae.encode`). The default covers only `"transformer"`, so warmup of other compiled
> components is skipped (with a warning) unless you provide their inputs.

Ordering is **fixed for correctness** (`sampler → cacher → compiler`, compiler always
last); you never choose it. `OptimizationConfig.active_levers()` returns the enabled
levers already sorted.

---

## 5. Quality gates and rollback

A `QualityGate` makes the orchestrator measure each lever and roll back if quality or
latency regresses.

```python
QualityGate(
    min_psnr=25.0,                 # vs the pre-optimization reference output
    min_ssim=None,                 # needs scikit-image (the [quality] extra)
    max_latency_ms=None,           # latency-only gates need no extra deps
    reference_prompt="a photo of a cat, high detail",
)
```

How it works: before any lever, a reference output is generated on the pristine pipe
with `reference_prompt`. After each lever, the pipe is re-profiled and compared
(PSNR/SSIM and/or latency). On failure the policy applies:

- `on_gate_fail="stop"` (default) — stop and return the last gate-passing pipe.
- `on_gate_fail="skip"` — revert that lever and continue with the next.

Two error tiers (by design):

- **Config-level incompatibilities (§8)** — hard errors raised *before any lever runs*
  (e.g. `fora + aoti` → `IncompatibleLeversError`).
- **Runtime lever failures** — caught, recorded in `report()`, and rolled back; they do
  **not** raise. So `optimize()` returns a working (possibly unoptimized) pipe even if
  a lever failed — always check `report()` to see what actually happened.

> v1 rollback is whole-pipeline and **reference-based**: levers that *replace*
> `pipe.transformer` (compile/aoti) revert cleanly; levers that mutate in place
> (future olss/fora hooks) cannot be fully undone in v1.

---

## 6. Inspecting what happened — `report()`

**Lever failures are not printed** — they're caught, rolled back, and recorded in the
report. Get the report from either flow:

```python
# explicit cfg flow
opt = lvmo.Optimizer(cfg, measure=True)   # measure=True => also profile latency per lever
pipe = opt.apply(pipe)
report = opt.report()

# one-shot flow — pass return_report=True to get (pipe, report)
pipe, report = lvmo.optimize(pipe, profile="balanced", return_report=True)
```

```python
{
  "device": "cuda", "dtype": "torch.bfloat16",
  "ordering": ["sampler/olss", "cacher/fora", "compiler/compile"],
  "on_gate_fail": "stop",
  "reference_latency_ms": 1234.5,            # only when a quality gate is set
  # quick "did anything fail?" summary:
  "applied": ["sampler/olss", "cacher/fora"],
  "rolled_back": ["compiler/compile"],
  "errors": [{"lever": "compiler/compile", "error": "ModuleNotFoundError: ..."}],
  "levers": [
    {"category": "compiler", "name": "compile", "status": "stable",
     "applied": True, "rolled_back": False,
     "latency_before_ms": 1234.5, "latency_after_ms": 800.1,
     "latency_delta_ms": -434.4, "gate": {...} | None, "error": None},
    ...
  ],
}
```

Quick check for trouble: `if report["rolled_back"]: print(report["errors"])`.
```

`measure=True` (on `Optimizer` or `optimize`) turns on per-lever latency measurement
even without a gate. It runs extra throwaway inferences, so it is off by default.

---

## 7. Saving / loading

Two levels, both JSON, both stamped with `schema_version`, `lvm_optimizer_version`,
`torch_version`, `device_capability` (plan §13.2):

```python
# Config-level
cfg.save("cfg.json")
cfg2 = lvmo.OptimizationConfig.load("cfg.json")     # warns loudly on version/device drift

# Recipe-level (Optimizer): refuses if any active lever is non-reproducible
opt.save_recipe("recipe.json")
opt2 = lvmo.Optimizer.load_recipe("recipe.json")    # rebuild; opt2.apply(pipe) reproduces
```

We persist the **recipe** (config), never a pickled model. The only binary artifact is
the AOTI `.pt2` (plus a `.pt2.meta.json` sidecar recording torch/device for the §6.4
mismatch check).

---

## 8. Warmup

Warmup runs throwaway forwards to absorb `torch.compile` JIT/autotune and cudagraph
capture before real traffic. There are two layers:

- **Inside the compile/aoti levers** (when `cfg.warmup=True`): they warm **whichever
  components they compiled** (`cfg.targets`) — by calling each module **directly** with
  the inputs you supplied in `config.example_inputs[component]`. No pipeline call, so it
  works for any pipeline; a missing entry or a warmup hiccup just warns (never rolls
  back a good compile).

- **Standalone pipe-level utility** for manual use:

  ```python
  lvmo.warmup(pipe, num_runs=2, height=1024, width=1024, steps=4)
  ```

The shape **must match deployment** to hit the size-specialized kernels.

---

## 9. Hardware detection

```python
hw = lvmo.detect()        # respects an explicit arg: lvmo.detect("cpu")
hw.device                 # "cuda" | "mps" | "cpu"
hw.cc                     # (9, 0) for H100, or None
hw.sm                     # "sm_90" or None
hw.dtype                  # "bfloat16" | "float16" | "float32"
hw.torch_dtype()          # the real torch.dtype (imports torch)
```

Used only to fill defaults (e.g. `device`), never to override an explicit setting.
