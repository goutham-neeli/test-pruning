# `lvm_optimizer` — Detailed Build Plan

> Handoff spec for Claude Code. Target: a Pruna-style optimization library for
> latent/diffusion video & image models, first target model
> **`black-forest-labs/FLUX.2-klein-4B`** (base variant). This document is the
> source of truth for the v1 scaffold. Read it fully before generating code.

---

## 0. How to use this document (Claude Code)

- Build the **scaffold + orchestration + registry + config + profiler + compile/AOTI levers fully**.
- Leave the **algorithm bodies of `fora` and `olss` as stubs** (clearly marked `TODO`, return the model unchanged). The maintainer fills these.
- Implement the **`torch.compile` and `AOTI` levers fully** (these are real, not stubs).
- Implement the **warmup utility** fully.
- Do **not** invent levers beyond the v1 set (sampler/olss, cacher/fora, compiler/compile, compiler/aoti). The architecture must *allow* more, but v1 ships only these.
- The Pruna repo is available locally for reference `/home/gtm/2026/mmdit_pruning/pruna`. Mirror its *ergonomics* (algorithm-by-category config, `optimize`≈`smash`), not its internals.
- After scaffolding, run the smoke test in §11 and make it pass.

---

## 1. Scope & goal

**v1 levers**

| Category   | Lever name | Status in v1            |
| ---------- | ---------- | ----------------------- |
| `sampler`  | `olss`     | STUB (maintainer fills) |
| `cacher`   | `fora`     | STUB (maintainer fills) |
| `compiler` | `compile`  | IMPLEMENT FULLY         |
| `compiler` | `aoti`     | IMPLEMENT FULLY         |

**Target model.** `Flux2KleinPipeline` (diffusers). The optimization target inside
the pipeline is `pipe.transformer` — a `Flux2Transformer2DModel` (MMDiT, ~4B params,
bf16). VAE is `AutoencoderKLFlux2`, scheduler `FlowMatchEulerDiscreteScheduler`,
text encoder is Qwen3. The **base** variant runs the standard ~50-step schedule with
a flexible `guidance_scale` (~4.0), which is what makes the `sampler` (OLSS step
reduction) lever meaningful here.

**Non-goals for v1.** No quantization, pruning, attention-backend swap, token-merge,
or step-distillation levers. They must be *addable* later via the registry without
touching the public API — design for them, don't build them.

---

## 2. Architecture (decisions already made)

Three layers, top to bottom:

1. **Public API** — `lvmo.optimize()`, `lvmo.Optimizer`, `lvmo.OptimizationConfig`,
   per-lever config objects (`lvmo.Fora`, `lvmo.Olss`, `lvmo.Compile`, `lvmo.AOTI`),
   `lvmo.QualityGate`, and `lvmo.warmup()`.
2. **Orchestrator** — owns lever **ordering**, **hardware autodetect**,
   **quality gates**, and **rollback on failure**.
3. **Lever registry** — `@register_lever(category=..., name=...)`, levers are
   user-extensible. This is the existing `registry.py` pattern, extended to carry a
   config class per lever.

### 2.1 Config representation — DECISION: typed per-lever objects in category slots

Not flat kwargs (can't be user-extensible), not a raw string→value dict (no
autocomplete / no per-lever validation). Each lever owns a small typed config
object; the top-level `OptimizationConfig` holds them in **category slots**:

```python
cfg = lvmo.OptimizationConfig(
    sampler=lvmo.Olss(num_inference_steps=8),
    caching=lvmo.Fora(threshold=0.08),
    compile=lvmo.Compile(mode="max-autotune", regional=True, warmup=True),
    quality_gate=lvmo.QualityGate(min_psnr=25.0),
)
pipe = lvmo.Optimizer(cfg).apply(pipe)
```

Rationale: keeps autocomplete + per-lever validation, no cross-lever name
collisions, third-party levers slot in by providing their own config dataclass,
and it serializes cleanly (each config knows its lever name + params).

### 2.2 Two entry points

- `lvmo.optimize(pipe, profile="balanced")` — one-shot, preset-driven. **Primary
  path; ~90% of users only touch this.**
- `lvmo.Optimizer(cfg).apply(pipe)` — explicit, reusable, inspectable.

`optimize()` is a thin wrapper that resolves a `profile` (or an explicit `config=`)
into an `OptimizationConfig`, then calls `Optimizer(cfg).apply(pipe)`. One code path.

### 2.3 Profiles (presets)

A profile is a named function that returns an `OptimizationConfig`. Ship three:

- `"quality"` — compile only (`Compile(mode="max-autotune")`), no step reduction, no caching.
- `"balanced"` — `Olss` + `Fora` + `Compile`. Default.
- `"max"` — `Olss` (fewer steps) + `Fora` (aggressive) + `AOTI`.

Profiles live in `profiles.py` and are looked up by string. Adding a profile is
adding a function to a `_PROFILES` dict.

### 2.4 Transform vs fit levers

All four v1 levers are **transform levers**: they edit modules / wrap the model /
build an artifact, with no training data required. Note in code that a future
`fit` lever category (quantization calibration, step-distillation) will need a
data/calibration handle on the config — leave a `calibration_data: Any | None = None`
field on `OptimizationConfig` reserved for that, unused in v1.

---

## 3. Repo / package layout

`src/` layout, distribution name `lvm-optimizer`, import name `lvm_optimizer`,
convention alias `lvmo`.

```
lvm-optimizer/
├── pyproject.toml
├── README.md
├── detailed_plan.md            # this file
└── src/lvm_optimizer/
    ├── __init__.py             # public API surface + alias-friendly exports
    ├── py.typed
    ├── registry.py             # @register_lever, Lever dataclass, lookup
    ├── config.py               # OptimizationConfig, QualityGate, base LeverConfig
    ├── optimizer.py            # Optimizer class + optimize() function
    ├── orchestrator.py         # ordering, autodetect, gates, rollback
    ├── profiles.py             # "quality"/"balanced"/"max" -> OptimizationConfig
    ├── profiler.py             # Profiler + ProfileResult (already written, reuse)
    ├── warmup.py               # warmup() utility
    ├── hardware.py             # detect device/capability/dtype
    ├── sampler/
    │   ├── __init__.py
    │   └── olss.py             # STUB
    ├── caching/
    │   ├── __init__.py
    │   └── fora.py             # STUB
    └── compiler/
        ├── __init__.py
        ├── compile.py          # IMPLEMENT torch.compile lever
        └── aoti.py             # IMPLEMENT AOTI lever
```

> The `registry.py`, `profiler.py`, and the `optimize()` dispatch already exist in
> a working prototype (the maintainer has them). Reuse/adapt rather than rewriting
> from scratch; the only substantive change is that levers now carry a **config
> class** and the config layer moves to typed per-lever objects.

---

## 4. Public API spec

### 4.1 Base lever config

```python
# config.py
@dataclass
class LeverConfig:
    """Base class for every lever's config. Subclasses add typed fields."""
    enabled: bool = True
    # each subclass sets these as class attributes:
    category: ClassVar[str]      # e.g. "compiler"
    lever_name: ClassVar[str]    # e.g. "compile"
    def to_dict(self) -> dict: ...      # {"lever": lever_name, "params": {...}}
    @classmethod
    def from_dict(cls, d: dict) -> "LeverConfig": ...
```

### 4.2 Per-lever configs (v1)

```python
@dataclass
class Olss(LeverConfig):
    category = "sampler"; lever_name = "olss"
    num_inference_steps: int = 8
    num_basis: int = 4

@dataclass
class Fora(LeverConfig):
    category = "cacher"; lever_name = "fora"
    threshold: float = 0.08
    cache_interval: int = 3
    start_step: int = 0
    end_step: int | None = None

@dataclass
class Compile(LeverConfig):
    category = "compiler"; lever_name = "compile"
    mode: str = "max-autotune"      # or "reduce-overhead", "default"
    fullgraph: bool = True
    dynamic: bool = False           # static shapes => best perf for fixed H/W
    regional: bool = True           # compile one transformer block, reuse kernels
    compile_vae: bool = False       # also compile VAE decoder
    warmup: bool = True
    warmup_runs: int = 2

@dataclass
class AOTI(LeverConfig):
    category = "compiler"; lever_name = "aoti"
    package_path: str = "transformer.pt2"
    max_autotune: bool = True
    dynamic_shapes: bool = False
    example_height: int = 1024
    example_width: int = 1024
    example_steps: int = 4          # shape-driving only; not the runtime step count
```

> `Compile` and `AOTI` are both `category="compiler"`. The config holds at most one
> compiler (see §6 ordering). If both are set, that's a config error.

### 4.3 Quality gate

```python
@dataclass
class QualityGate:
    min_psnr: float | None = None    # vs reference output (pre-optimization)
    min_ssim: float | None = None
    max_latency_ms: float | None = None
    reference_prompt: str = "a photo of a cat, high detail"
    # If a gate fails after a lever, the orchestrator rolls back per §5.3.
```

### 4.4 Top-level config + entry points

```python
@dataclass
class OptimizationConfig:
    sampler: LeverConfig | None = None
    caching: LeverConfig | None = None
    compile: LeverConfig | None = None        # holds Compile OR AOTI
    quality_gate: QualityGate | None = None
    device: str | None = None                 # None => autodetect
    calibration_data: Any | None = None       # reserved for future fit-levers
    def active_levers(self) -> list[LeverConfig]: ...   # ordered, enabled only
    def to_dict(self)/from_dict(...)/save(path)/load(path): ...

def optimize(pipe, *, profile: str | None = "balanced",
             config: OptimizationConfig | None = None, **overrides) -> Any: ...

class Optimizer:
    def __init__(self, config: OptimizationConfig): ...
    def apply(self, pipe) -> Any: ...
    def report(self) -> dict: ...   # what ran, timings, gate results, rollbacks
```

---

## 5. Orchestrator responsibilities

### 5.1 Ordering (correctness, not preference)

Canonical category order — **compiler is always terminal**:

```
sampler  ->  cacher  ->  (attention)  ->  (quantizer)  ->  compiler
```

Reason: `torch.compile`/`torch.export` trace the *final* module graph. Any lever
that mutates modules (caching hooks, attention swaps) must run before compilation,
or its changes won't be captured / will trigger recompiles. The orchestrator sorts
active levers by this fixed order regardless of how the config was constructed.
Users do not choose order.

### 5.2 Hardware autodetect (`hardware.py`)

Detect device, CUDA compute capability, and a recommended dtype. Use it only to
**fill defaults**, never to override an explicit user setting. Degrade gracefully
to CPU/eager when CUDA is absent. Expose `detect() -> HardwareInfo(device, cc, dtype, name)`.

### 5.3 Quality gates + rollback

- Default rollback granularity for v1: **whole-pipeline**. Keep a handle to the
  original pipe. Apply levers to the working pipe. After **each** lever, if a gate
  is configured, evaluate it (generate with `reference_prompt`, compare to the
  pre-optimization reference output via PSNR/SSIM, and/or check latency).
- On gate failure: log which lever caused it, **discard the working pipe, restore
  the original**, and either (a) stop and return the last-good pipe, or (b) skip the
  offending lever and continue — make this a policy flag `on_gate_fail="stop"|"skip"`,
  default `"stop"`.
- Record everything in `Optimizer.report()`.
- Note for later: per-lever rollback (drop only the offending lever, keep the rest)
  is more useful but needs reversible levers; out of scope for v1.

---

## 6. Lever specs

### 6.1 `sampler/olss.py` — STUB

```python
@register_lever(category="sampler", name="olss", config_cls=Olss)
def olss(pipe, cfg: Olss, ctx):
    """Optimal Linear Subspace Search — reduce sampling steps.
    TODO(maintainer): fit subspace coeffs, attach optimized schedule to
    pipe.scheduler / patch the denoise loop. For now, no-op."""
    return pipe
```

Notes for the implementer (not Claude Code): OLSS targets the
`FlowMatchEulerDiscreteScheduler` step schedule; the lever should set the effective
step count and install the searched schedule. Runs *before* caching so the cache
interval is computed against the reduced step count.

### 6.2 `caching/fora.py` — STUB

```python
@register_lever(category="cacher", name="fora", config_cls=Fora)
def fora(pipe, cfg: Fora, ctx):
    """FORA feature caching across denoising steps.
    TODO(maintainer): register forward hooks on pipe.transformer blocks to
    reuse cached block outputs every cfg.cache_interval steps. For now, no-op."""
    return pipe
```

**Compatibility flag (important):** FORA installs forward hooks / step-dependent
control flow on the transformer. This is fine with the `compile` lever (may cause a
few graph breaks / recompiles — acceptable) but will likely **break `torch.export`**,
which AOTI requires (export rejects in-place module mutation and data-dependent
control flow). See the compatibility matrix in §8. The orchestrator must raise a
clear error if `fora` + `aoti` are both active.

### 6.3 `compiler/compile.py` — IMPLEMENT FULLY

Target: compile `pipe.transformer` (the hot path; ~all the FLOPs). Optionally also
the VAE decoder when `compile_vae=True`.

```python
@register_lever(category="compiler", name="compile", config_cls=Compile)
def compile_lever(pipe, cfg: Compile, ctx):
    import torch
    transformer = pipe.transformer

    # Optional but recommended for DiT/MMDiT: fuse QKV projections if the model
    # exposes it (diffusers FluxTransformer supports fuse_qkv_projections()).
    if hasattr(pipe, "fuse_qkv_projections"):
        try: pipe.fuse_qkv_projections()
        except Exception: pass

    if cfg.regional:
        # Regional compilation: compile ONE repeated transformer block and reuse
        # kernels across the stack. Slashes cold-start (~7x on H100) while keeping
        # ~all runtime gains. diffusers exposes this via:
        #   transformer.compile_repeated_blocks(fullgraph=cfg.fullgraph)
        # Fall back to full-module compile if the method isn't present.
        if hasattr(transformer, "compile_repeated_blocks"):
            transformer.compile_repeated_blocks(fullgraph=cfg.fullgraph)
        else:
            pipe.transformer = torch.compile(
                transformer, mode=cfg.mode, fullgraph=cfg.fullgraph, dynamic=cfg.dynamic)
    else:
        pipe.transformer = torch.compile(
            transformer, mode=cfg.mode, fullgraph=cfg.fullgraph, dynamic=cfg.dynamic)

    if cfg.compile_vae and hasattr(pipe, "vae"):
        pipe.vae.decode = torch.compile(
            pipe.vae.decode, mode=cfg.mode, fullgraph=cfg.fullgraph, dynamic=cfg.dynamic)

    if cfg.warmup:
        warmup(pipe, num_runs=cfg.warmup_runs, ctx=ctx)   # see §7
    return pipe
```

Implementation requirements:
- Use `mode="max-autotune"` by default; static shapes (`dynamic=False`) since H/W
  are fixed per deployment and give the best kernels.
- Set `fullgraph=True` and let it surface graph breaks; document that the maintainer
  may need to fix breaks in the model code for full benefit.
- The **first compiled call is slow** (JIT compile + autotune, tens of seconds). The
  warmup call (§7) absorbs this so the first *served* request is fast.
- Be robust: wrap optional steps (qkv fusion, vae compile) so failures degrade to a
  working compiled transformer rather than crashing.

### 6.4 `compiler/aoti.py` — IMPLEMENT FULLY

Ahead-of-time compile the transformer to a portable `.pt2` artifact via
`torch.export` + AOTInductor, then swap a thin runner into `pipe.transformer` that
calls the loaded package.

Current API (PyTorch 2.8+/main; treat as prototype, pin torch version):

```python
@register_lever(category="compiler", name="aoti", config_cls=AOTI)
def aoti_lever(pipe, cfg: AOTI, ctx):
    import torch, os

    transformer = pipe.transformer
    device = ctx.device

    # 1. Build example inputs matching the transformer.forward signature for
    #    Flux2Transformer2DModel at the target resolution. Inspect the actual
    #    forward() signature in the local diffusers/model code — names and the
    #    set of tensors (hidden_states, encoder_hidden_states, timestep,
    #    image/text rotary embeds, guidance, etc.) must match exactly.
    example_inputs = build_flux2_example_inputs(
        transformer, height=cfg.example_height, width=cfg.example_width,
        steps=cfg.example_steps, device=device, dtype=ctx.dtype)

    # 2. Export. Static shapes by default; dynamic only if cfg.dynamic_shapes.
    dynamic_shapes = build_dynamic_shapes(...) if cfg.dynamic_shapes else None
    with torch.no_grad():
        exported = torch.export.export(
            transformer, args=(), kwargs=example_inputs,
            dynamic_shapes=dynamic_shapes, strict=False)

    # 3. AOT compile + package to a single .pt2.
    package_path = torch._inductor.aoti_compile_and_package(
        exported,
        package_path=os.path.abspath(cfg.package_path),
        inductor_configs={"max_autotune": cfg.max_autotune},
    )

    # 4. Load the compiled artifact and wrap it so the pipeline can call it like
    #    the original module (same call signature, returns same outputs).
    loaded = torch._inductor.aoti_load_package(package_path)
    pipe.transformer = AOTIRunner(loaded, original=transformer)

    if cfg.warmup:
        warmup(pipe, num_runs=2, ctx=ctx)
    return pipe
```

Implementation requirements & gotchas (document these in the code):
- **Run on a clean transformer.** Because AOTI relies on `torch.export`, it must run
  *before* any module-mutating lever and is **incompatible with `fora`** (hooks +
  data-dependent control flow break export). Enforce in the orchestrator.
- **`forward` signature must match.** `build_flux2_example_inputs` has to produce the
  exact kwargs `Flux2Transformer2DModel.forward` expects. Read the local model code;
  do not guess tensor names/shapes. Known FLUX-family export pitfall: a timestep /
  rotary-embedding tensor that needs a `.clone()` to fix stride/alignment before
  export (otherwise NaNs / export failure) — handle in `build_flux2_example_inputs`.
- **Input invariance.** The runtime inputs must match export inputs in size, dtype,
  and stride. With `dynamic_shapes=False` this means a fixed H/W and batch; expose
  those via the config and validate at call time in `AOTIRunner`.
- **Version pinning.** A `.pt2` is tied to the libtorch/CUDA it was built with.
  Record `torch.__version__` + device capability in a sidecar JSON next to the
  artifact and check on load; warn loudly on mismatch.
- `AOTIRunner` is an `nn.Module`-like wrapper: `__call__`/`forward` adapts the
  pipeline's call into the positional/kw form the loaded package expects and maps
  outputs back. Keep a reference to `original` for rollback.

---

## 7. Warmup (`warmup.py`) — IMPLEMENT FULLY

Why: `torch.compile` compiles+autotunes on first call (slow); `reduce-overhead`
mode captures CUDA graphs that need a warmup; AOTI has no first-call compile but
still benefits from allocator/cudagraph warmup and acts as a correctness check.

```python
def warmup(pipe, *, num_runs: int = 2, prompt: str = "warmup",
           height: int = 1024, width: int = 1024, steps: int = 4, ctx=None) -> None:
    """Run a few throwaway inferences at the target shape to trigger compilation /
    autotuning / cudagraph capture before real traffic. Synchronizes CUDA between
    runs. Swallows output. Safe no-op if pipe isn't callable."""
    import torch
    for _ in range(num_runs):
        _ = pipe(prompt, height=height, width=width, num_inference_steps=steps)
        if torch.cuda.is_available(): torch.cuda.synchronize()
```

Requirements:
- Warmup shape **must match the deployment shape** for compile/AOTI to hit the
  compiled kernels (static shapes specialize on size).
- Make `warmup` callable standalone (`lvmo.warmup(pipe, ...)`) and from the
  compile/aoti levers via `cfg.warmup`.
- Expose `num_runs`; 1 triggers compile, 2 also stabilizes autotune/cudagraphs.

---

## 8. Compatibility & ordering matrix

| Lever A    | Lever B   | Compatible? | Note                                              |
| ---------- | --------- | ----------- | ------------------------------------------------- |
| `olss`     | `fora`    | ✅          | olss first (sets steps), then fora (cache interval) |
| `olss`     | `compile` | ✅          | compile last                                       |
| `fora`     | `compile` | ⚠️          | works; expect graph breaks/recompiles from hooks   |
| `fora`     | `aoti`    | ❌          | export rejects hooks/control flow — **error out**  |
| `compile`  | `aoti`    | ❌          | one compiler only — config error                   |
| `olss`     | `aoti`    | ✅          | aoti last, on clean transformer                    |

Orchestrator enforces: one compiler max; `fora`+`aoti` raises a clear error
pointing the user to use `compile` instead of `aoti` when caching is on.

---

## 9. `pyproject.toml`, versioning, extras, publishing

### 9.1 Packaging

- Build backend: setuptools + `setuptools-scm` (version from git tags).
- If the package lives inside the `model-release` repo subfolder, use prefixed tags
  (`lvm-optimizer-v*`) with `git_describe_command = "... --match 'lvm-optimizer-v*'"`
  and `root = ".."`. If it's its own repo, plain `v*` tags.

### 9.2 Extras (optional dependencies)

Base install stays light; heavy/optional backends go behind extras so
`pip install lvm-optimizer[all]` works:

```toml
[project]
name = "lvm-optimizer"
dynamic = ["version"]
requires-python = ">=3.10"
dependencies = ["torch>=2.8", "diffusers", "transformers", "numpy"]

[project.optional-dependencies]
compile = []                       # torch already required; placeholder for backend pins
quality = ["scikit-image"]         # PSNR/SSIM for the quality gate
dev     = ["pytest", "build", "twine"]
all     = ["lvm-optimizer[compile,quality]"]
```

Each lever should raise a clear `pip install lvm-optimizer[<extra>]` message if a
backend import is missing, not a bare ImportError.

### 9.3 Publish flow

1. `git tag lvm-optimizer-v0.1.0` (or `v0.1.0`) → version is derived automatically.
2. `python -m build` → wheel + sdist in `dist/`.
3. `twine check dist/*`.
4. Upload to **TestPyPI**, install into a clean venv, smoke test.
5. `twine upload dist/*` to PyPI.
6. Preferred CI: GitHub Actions on tag push using **PyPI Trusted Publishing**
   (OIDC, no stored tokens).

---

## 10. Implementation task list (ordered, for Claude Code)

1. [ ] Scaffold the tree in §3; `pyproject.toml` per §9 with setuptools-scm + extras.
2. [ ] `registry.py`: `@register_lever(category, name, config_cls)`, `Lever`
       dataclass (`category`, `name`, `apply`, `config_cls`), lookup + `available_levers()`.
3. [ ] `config.py`: `LeverConfig` base, `Olss`, `Fora`, `Compile`, `AOTI`,
       `QualityGate`, `OptimizationConfig` (slots, `active_levers()`, save/load).
4. [ ] `hardware.py`: `detect() -> HardwareInfo`.
5. [ ] `profiler.py`: reuse existing; ensure `Profiler`/`ProfileResult` import cleanly.
6. [ ] `warmup.py`: implement per §7.
7. [ ] `orchestrator.py`: ordering (§5.1), autodetect wiring, gate eval + rollback
       (§5.3), compatibility enforcement (§8), build a `report()`.
8. [ ] `optimizer.py`: `Optimizer.apply()` + `optimize()` wrapper; `profiles.py`.
9. [ ] `sampler/olss.py`, `caching/fora.py`: registered **stubs** (return pipe).
10. [ ] `compiler/compile.py`: implement fully per §6.3.
11. [ ] `compiler/aoti.py`: implement fully per §6.4, incl. `build_flux2_example_inputs`,
        `AOTIRunner`, version sidecar.
12. [ ] `__init__.py`: export `optimize`, `Optimizer`, `OptimizationConfig`,
        `Olss`, `Fora`, `Compile`, `AOTI`, `QualityGate`, `warmup`,
        `available_levers`, `__version__`.
13. [ ] Tests (§11) + README quickstart.

Mark stub bodies with `# TODO(maintainer)` and a one-line note. Do not implement
olss/fora logic.

---

## 11. Smoke test (must pass before handoff)

Use a fake pipe so it runs without GPU or model weights:

```python
import lvm_optimizer as lvmo

class FakePipe:
    def __init__(self):
        self.transformer = object()
        self.scheduler = object()
    def __call__(self, *a, **k):
        class R: images = ["img"]
        return R()

# registry sees all four levers
assert set(sum(lvmo.available_levers().values(), [])) >= {"olss","fora","compile","aoti"}

# profile path
pipe = lvmo.optimize(FakePipe(), profile="balanced")   # compile lever no-ops on fake

# explicit config + ordering: compiler must be last
cfg = lvmo.OptimizationConfig(
    sampler=lvmo.Olss(num_inference_steps=8),
    caching=lvmo.Fora(threshold=0.08),
    compile=lvmo.Compile(warmup=False),
)
order = [l.lever_name for l in cfg.active_levers()]
assert order.index("compile") == len(order) - 1

# incompatible combo errors
import pytest
with pytest.raises(Exception):
    lvmo.Optimizer(lvmo.OptimizationConfig(
        caching=lvmo.Fora(), compile=lvmo.AOTI())).apply(FakePipe())

# serialization round-trips
cfg.save("cfg.json"); assert lvmo.OptimizationConfig.load("cfg.json").to_dict() == cfg.to_dict()
```

Real-model integration (manual, GPU, not in CI):

```python
import torch
from diffusers import Flux2KleinPipeline
import lvm_optimizer as lvmo

pipe = Flux2KleinPipeline.from_pretrained(
    "black-forest-labs/FLUX.2-klein-4B", torch_dtype=torch.bfloat16).to("cuda")

pipe = lvmo.optimize(pipe, profile="balanced")   # olss/fora no-op until filled; compile real
img = pipe("a cyberpunk control room", height=1024, width=1024,
           num_inference_steps=50, guidance_scale=4.0).images[0]
```

---

## 12. References for Claude Code

- diffusers FLUX.2 pipeline: `Flux2KleinPipeline`, `Flux2Transformer2DModel`
  (`pipe.transformer`), `AutoencoderKLFlux2`, `FlowMatchEulerDiscreteScheduler`.
- torch.compile + diffusers guide (regional compilation, fullgraph, max-autotune,
  fused QKV): pytorch.org blog "torch.compile and Diffusers".
- AOTInductor: `torch.export.export` → `torch._inductor.aoti_compile_and_package`
  → `torch._inductor.aoti_load_package` (PyTorch AOTInductor docs, 2.8/main).
- Pruna repo (local) for config/`smash` ergonomics reference only.

---

## 13. Lessons from Pruna's issue tracker — pitfalls to avoid
`/home/gtm/2026/mmdit_pruning/pruna`
Analysis of the open issues on `PrunaAI/pruna` . Each negative is paired with a
binding design rule for `lvm_optimizer` and the section it reinforces. These are
**requirements**, not suggestions.

### 13.1 Dependency bloat / monolithic install
**Pruna:** open RFC #542 ("Reduce Core Dependencies with Decoupling of Features")
— the core pulls in a large dependency surface; users installing for one algorithm
inherit the whole stack. Slow installs, version conflicts, bigger attack surface.

**Rule for us:**
- Core (`pip install lvm-optimizer`) depends only on `torch`, `numpy`, and the
  pipeline lib it integrates with. Nothing else.
- Every backend-specific dep lives behind an extra (§9.2). `[all]` is opt-in.
- **No top-level import may import a heavy/optional backend.** Lever modules import
  their backends *inside* `apply()`, not at module load, so `import lvm_optimizer`
  is cheap and never fails because an optional backend is absent.
- Missing backend → raise `MissingBackendError("pip install lvm-optimizer[sage]")`,
  never a raw `ImportError`.

### 13.2 Config/artifact serialized without a version stamp
**Pruna:** issue #446 asks to add a `pruna_version` field to `smash_config.json`,
and the codebase carries a `_convert_to_artifact` shim to migrate old config files.
Configs were serialized with no record of what produced them, so format churn
silently breaks loading.

**Rule for us:** every `OptimizationConfig.to_dict()` / `save()` MUST embed:
```json
{
  "schema_version": 1,
  "lvm_optimizer_version": "0.1.0",
  "torch_version": "2.8.1",
  "device_capability": "sm_90",
  "levers": { ... }
}
```
On `load()`, validate `schema_version` and **warn loudly** on a
`lvm_optimizer`/torch/capability mismatch. Provide an explicit migration function
keyed on `schema_version`; never silently reinterpret an old file.

### 13.3 Insecure / fragile model serialization (pickle)
**Pruna:** issue #632 requests Safetensors support for saving smashed models; saves
historically went through pickle. Pickle is an arbitrary-code-execution vector and
is brittle across versions.

**Rule for us:**
- **Never pickle a model.** v1 persists *configuration only* (JSON) plus a
  reference to the original weights — the optimization is re-applied on load.
- The only binary artifact we emit is the AOTI `.pt2`, written by torch's own
  packager, always accompanied by the §13.2 metadata sidecar.
- If we ever persist weights, **safetensors only**.

### 13.4 Persistence inconsistent across levers
**Pruna:** issue #603 ("Implement save/load model after recovering") — some
optimization combinations don't round-trip; save/load coverage is per-algorithm and
incomplete, so users hit "I optimized it but can't reload it."

**Rule for us:**
- Each lever declares a `serializable: bool` and how it persists. The orchestrator
  computes whether the *whole* config is restorable.
- `Optimizer.save_recipe(path)` saves the config + §13.2 metadata; `load_recipe`
  rebuilds the config so `optimize()` reproduces the result. We persist the
  **recipe**, not the mutated object — sidesteps the round-trip gap entirely.
- If a lever is non-reproducible (e.g. a future calibrated quantizer), it must say
  so, and `save_recipe` must refuse rather than emit a recipe that won't reload.

### 13.5 Backends rot under upstream version drift
**Pruna:** issue #448 ("HQQ quantized model inference fails for the latest version")
— left open and marked **stale**. A backend silently broke when an upstream moved,
and the breakage lingered. Issue #557 deprecates the `quanto` backend; backends
accumulate and decay.

**Rule for us:**
- Every lever runs a **preflight** before doing work: check torch version, device
  capability, and required-backend presence/version. Fail fast with an actionable
  message instead of a deep crash mid-optimization.
- Each lever carries a `supported_torch` range and a `status`
  (`stable | experimental | deprecated`). `experimental`/`deprecated` warn on use.
- Keep the lever set **small and owned**. A backend we can't test in CI against the
  target torch is `experimental`. Dead backends are **removed on a deprecation
  schedule**, not left to rot.

### 13.6 "experimental=True" escape hatch → undefined behavior
**Pruna:** `smash(..., experimental=True)` skips compatibility checks and is
documented to "lead to undefined behavior or difficult-to-debug errors." An escape
hatch that disables safety checks produces exactly the opaque failures users can't
diagnose.

**Rule for us:**
- Compatibility checks (§8 matrix) are **always on**. There is no global "skip all
  checks" flag.
- If a `force=True` per-lever override is ever added, it must still **log the precise
  check it bypassed and why**, and must never silently proceed into undefined
  behavior. Prefer a clear hard error over a mysterious one.

### 13.7 Opaque failure when stacking optimizations
**Pruna:** stacking many algorithms makes it hard to attribute a quality drop or
crash to a specific one — the framework optimizes as a black box.

**Rule for us:** this is what §5.3 (per-lever quality-gate eval + rollback) and
`Optimizer.report()` are for. Reinforce: the report records, per lever, the latency
delta, gate result, and any exception, so "which lever hurt PSNR / broke it" is
always answerable from one object. Structured per-lever logging, not a single
end-of-run verdict.

### 13.8 No vendor token, no phone-home
**Pruna:** older `smash(..., api_key=...)` / `token=` paths tie functionality to a
Pruna account. For an optimization library that's friction and a trust problem.

**Rule for us:** `lvm_optimizer` is **fully local and offline**. No token, no
account, no telemetry, no network calls during `optimize()`. The only network
activity is the user's own model download via diffusers/HF, outside our code.

### 13.9 Process note (not code)
Pruna's tracker shows many **stale**-labeled issues and **restricted issue
creation** — a triage-load symptom of a broad surface. Our mitigation is scope
discipline: ship the four v1 levers well, gate new backends behind `experimental`
+ a CI test, and prune dead ones. Breadth is the thing that generated most of the
debt above; we trade breadth for a small, well-tested, well-documented core.