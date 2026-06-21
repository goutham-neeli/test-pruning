# Usage guide

`lvm-optimizer` (`lvmo`) optimizes diffusion pipelines lever-by-lever. You either
pick a named **profile** (one line) or build an explicit **config** of typed
per-lever objects. The orchestrator handles ordering, hardware autodetect, quality
gates, and rollback.

> v1 lever status: `compile` and `aoti` are implemented; `olss` and `fora` are
> registered **no-op stubs** (they return the pipe unchanged until their algorithm
> bodies are filled). So today the real speedup comes from the compiler levers.

---

## 1. Install

```bash
pip install lvm-optimizer            # light core: torch>=2.8, diffusers, transformers, numpy
pip install lvm-optimizer[quality]   # + scikit-image (needed only for PSNR/SSIM gates)
pip install lvm-optimizer[dev]       # + pytest, build, twine
pip install lvm-optimizer[all]       # compile + quality
```

`import lvm_optimizer` never imports torch/diffusers; each lever imports its backend
inside `apply()`. A missing backend raises `MissingBackendError` with a `pip install`
hint, not a bare `ImportError`.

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
optimize(pipe, *, profile="balanced", config=None, on_gate_fail="stop", **overrides)
```

- `profile` — preset name (`"quality" | "balanced" | "max"`). Ignored if `config` is given.
- `config` — an explicit `OptimizationConfig`; wins over `profile`.
- `on_gate_fail` — `"stop"` (default) or `"skip"` (see §5).
- `**overrides` — set top-level `OptimizationConfig` fields, e.g. `device="cuda"`.

> Note: `optimize()`'s `profile=` is the **preset name** (a string). It is unrelated
> to the `Optimizer(..., profile=True)` boolean that turns on latency measurement
> (§6). `optimize()` does not expose latency profiling — use `Optimizer` for that.

### 2b. `Optimizer` — explicit, reusable, inspectable

```python
cfg = lvmo.OptimizationConfig(
    sampler=lvmo.Olss(num_inference_steps=8),
    caching=lvmo.Fora(threshold=0.08),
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
| `"balanced"` (default) | `Olss + Fora + Compile` | Stubs no-op today, so effectively compile-only until filled. |
| `"max"` | `Olss(4 steps) + Fora + AOTI` | **Currently raises** — see warning below. |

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

Fora(threshold=0.08, cache_interval=3, start_step=0, end_step=None)   # STUB

Compile(mode="max-autotune",   # or "reduce-overhead", "default"
        fullgraph=True,
        dynamic=False,         # static shapes => best kernels for fixed H/W
        regional=True,         # compile one repeated block, reuse kernels
        compile_vae=False,
        warmup=True, warmup_runs=2)

AOTI(package_path="transformer.pt2",
     max_autotune=True,
     dynamic_shapes=False,     # static export by default
     example_height=1024, example_width=1024, example_steps=4)
```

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

```python
opt = lvmo.Optimizer(cfg, profile=True)   # profile=True => measure latency per lever
opt.apply(pipe)
opt.report()
```

```python
{
  "device": "cuda", "dtype": "torch.bfloat16",
  "ordering": ["sampler/olss", "cacher/fora", "compiler/compile"],
  "on_gate_fail": "stop",
  "reference_latency_ms": 1234.5,            # only when a quality gate is set
  "levers": [
    {"category": "compiler", "name": "compile", "status": "stable",
     "applied": True, "rolled_back": False,
     "latency_before_ms": 1234.5, "latency_after_ms": 800.1,
     "latency_delta_ms": -434.4, "gate": {...} | None, "error": None},
    ...
  ],
}
```

`Optimizer(cfg, profile=True)` turns on per-lever latency measurement even without a
gate. (Profiling runs extra inferences, so it is off by default.)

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

## 8. Standalone warmup

```python
lvmo.warmup(pipe, num_runs=2, height=1024, width=1024, steps=4)
```

Runs throwaway inferences to absorb `torch.compile` JIT/autotune and cudagraph capture
before real traffic. The shape **must match deployment** to hit the compiled kernels.
The compile/aoti levers call it automatically when `cfg.warmup=True`.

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
