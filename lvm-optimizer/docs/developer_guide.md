# Developer guide

How `lvm_optimizer` is put together, and how to extend it. For a per-file tour see
[CODEBASE.md](CODEBASE.md).

## Basics

Three layers:

1. **Public API** — `optimize()` / `Optimizer`, the typed config objects, `warmup`,
   `detect`. (`src/lvm_optimizer/__init__.py`)
2. **Orchestrator** — the engine: lever **ordering**, hardware autodetect, §8
   **compatibility** checks, **quality gates + rollback**, and `report()`.
   (`orchestrator.py`)
3. **Lever registry** — `@register_lever` maps `(category, name)` → a `Lever`. Levers
   are user-extensible plugins. (`registry.py`)

### Flow

```
optimize(pipe, profile=...)         # resolve profile/overrides -> OptimizationConfig
  └─ Optimizer(cfg).apply(pipe)
       └─ Orchestrator.apply(pipe)
            1. _check_compatibility()           # §8 (e.g. fora+aoti -> error)
            2. _build_context() -> LeverContext # hardware autodetect
            3. for cfg in config.active_levers():        # fixed order: sampler→cacher→compiler
                 lever = registry.get_lever(cfg.category, cfg.lever_name)
                 pipe  = lever.apply(pipe, cfg, ctx)      # caught + rolled back on failure
            4. report()
```

### Conventions (important)

- **`import lvm_optimizer` is torch-free.** Never import torch/diffusers at module top
  in a lever; `import torch` *inside* the lever function. Levers self-register on import
  (cheap side effect), so the import must stay light.
- **Levers are best-effort.** If `apply()` raises, the orchestrator records it in
  `report()["errors"]`, rolls back to the last good pipe, and continues/stops per
  `on_gate_fail`. Nothing is printed — check `report()`.
- **Configs are co-located** with their lever and serialize to JSON; keep runtime-only
  data (tensors, callables) out of serialized fields.

### The lever contract

```python
def my_lever(pipe, cfg, ctx) -> pipe:
    ...
```
- `cfg` — your lever's typed config (a `LeverConfig` subclass).
- `ctx` — `LeverContext(device, dtype, hardware, original_pipe, config, height, width,
  steps)`. `ctx.config` is the top-level `OptimizationConfig` (e.g. `ctx.config.example_inputs`).
- Return the (possibly mutated) pipe.

### Config classes

Each category has a **base config** holding shared fields; each concrete lever subclasses
it and adds only its own:

- `SamplerConfig` (`num_inference_steps`) → `Olss`
- `CacherConfig` (`cache_interval`, `start_step`, `backbone_calls_per_step`, `end_step`) → `Fora`
- `CompilerConfig` (`warmup`, `warmup_runs`) → `Compile`, `AOTI`

The base sets `category` (a `ClassVar`); the concrete config sets `lever_name`. Bases are
**not** registered (no `lever_name`).

---

## Add a new lever (existing category)

Example: a second caching lever `taylorseer`. **Two files touched, `config.py` untouched.**

**1. Create the lever module** `src/lvm_optimizer/caching/taylorseer.py`:

```python
from __future__ import annotations
from dataclasses import dataclass
from typing import ClassVar
from ..config import CacherConfig            # the category base
from ..registry import register_lever

@dataclass
class TaylorSeer(CacherConfig):              # subclass the base; add only your fields
    lever_name: ClassVar[str] = "taylorseer"
    order: int = 1                           # TaylorSeer-specific

@register_lever(category="cacher", name="taylorseer", config_cls=TaylorSeer,
                status="experimental", supported_torch=">=2.8")
def taylorseer(pipe, cfg: TaylorSeer, ctx):
    # import torch here if you need it (keeps package import torch-free)
    ...                                      # do the work; mutate/return pipe
    return pipe
```

**2. Re-export from the subpackage** `src/lvm_optimizer/caching/__init__.py`:

```python
from .fora import Fora            # noqa: F401
from .taylorseer import TaylorSeer  # noqa: F401  (import registers the lever)
__all__ = ["Fora", "TaylorSeer"]
```

Done. `import lvm_optimizer` now exposes `lvmo.TaylorSeer`, `available_levers()` lists it,
`from_dict` can rebuild it, and the top-level `__all__` picks it up automatically.

> Real example to copy from: `caching/fora.py` (config + `@register_lever` lever calling
> `apply_fora(pipe, ...)` + the `CacheHelper` mechanism).

### Checklist
- [ ] Config subclasses the category base; only lever-specific fields; `lever_name` set.
- [ ] `@register_lever(category, name, config_cls, status=, supported_torch=, serializable=)`.
- [ ] Lever signature `fn(pipe, cfg, ctx) -> pipe`; torch imported inside if needed.
- [ ] Re-exported in the subpackage `__init__` + added to its `__all__`.
- [ ] If it can't safely combine with another lever, add a rule in
      `orchestrator._check_compatibility` (see `fora`+`aoti`).

---

## Add a new category

If your lever isn't a sampler/cacher/compiler, e.g. an `attention` lever:

1. `config.py`: ensure the category is in `_CATEGORY_ORDER` (lower = runs earlier;
   `attention`/`quantizer` are reserved). Add an `AttentionConfig(LeverConfig)` base.
2. `config.py`: add a **slot** to `OptimizationConfig` (`attention: LeverConfig | None = None`),
   include it in `active_levers()` and in `to_dict`/`from_dict`'s `levers` mapping.
3. Create the lever subpackage (`attention/__init__.py` + the lever module) as above.

## Add a profile

`profiles.py`: write a function returning an `OptimizationConfig`, add it to `_PROFILES`.

```python
def _lossless() -> OptimizationConfig:
    return OptimizationConfig(caching=Fora(), compile=Compile())

_PROFILES = {"quality": _quality, "lossless": _lossless, "balanced": _balanced, "max": _max}
```

## Ordering & compatibility

- Order is fixed by `config._CATEGORY_ORDER` (`sampler → cacher → … → compiler`);
  compiler is always last (it traces the final graph). Users don't choose order.
- Hard incompatibilities live in `orchestrator._check_compatibility` (raise
  `IncompatibleLeversError`). Soft ones `warnings.warn`. These checks are always on.

## Lever metadata

`@register_lever(..., status=, supported_torch=, serializable=)`:
- `status` — `"stable" | "experimental" | "deprecated"` (orchestrator warns on the latter two).
- `supported_torch` — informational range string.
- `serializable` — set `False` if re-applying from saved config can't reproduce the result;
  `Optimizer.save_recipe` then refuses rather than emit an unloadable recipe.

## Testing

GPU-free smoke lives in `tests/`. Use a fake pipe; lever-apply failures are caught and
surface in `report()["rolled_back"]`/`["errors"]`, so assert on those. Run:

```bash
python -m compileall -q src/lvm_optimizer        # fast syntax check
pip install -e ".[dev]" && pytest -q             # full (needs torch for compile/aoti paths)
```
