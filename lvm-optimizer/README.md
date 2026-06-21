# lvm-optimizer (`lvmo`)

Pruna-style optimization library for latent video & image diffusion models.
First target model: `black-forest-labs/FLUX.2-klein-4B`.

A small, well-tested, **fully local/offline** core: pick optimizations by category,
the orchestrator handles ordering, hardware autodetect, quality gates, and rollback.

## Documentation

- [docs/USAGE.md](docs/USAGE.md) — usage guide (entry points, configs, profiles, gates, recipes)
- [docs/CODEBASE.md](docs/CODEBASE.md) — every file: what it does, contains, and how to modify it
- [docs/COMMANDS.md](docs/COMMANDS.md) — commands for import-checking, testing, profiling, building
- [docs/TODO.md](docs/TODO.md) — what's done and what's pending
- [RELEASING.md](RELEASING.md) — publish flow · [detailed_plan.md](detailed_plan.md) — the design spec

## Install

```bash
pip install lvm-optimizer            # light core: torch, diffusers, transformers, numpy
pip install lvm-optimizer[quality]   # + scikit-image for PSNR/SSIM quality gates
pip install lvm-optimizer[all]       # everything
```

## Quickstart

One-shot, preset-driven (the primary path):

```python
import torch
from diffusers import Flux2KleinPipeline
import lvm_optimizer as lvmo

pipe = Flux2KleinPipeline.from_pretrained(
    "black-forest-labs/FLUX.2-klein-4B", torch_dtype=torch.bfloat16).to("cuda")

pipe = lvmo.optimize(pipe, profile="balanced")   # olss/fora no-op until filled; compile is real
img = pipe("a cyberpunk control room", height=1024, width=1024,
           num_inference_steps=50, guidance_scale=4.0).images[0]
```

Explicit, inspectable config:

```python
cfg = lvmo.OptimizationConfig(
    sampler=lvmo.Olss(num_inference_steps=8),
    caching=lvmo.Fora(threshold=0.08),
    compile=lvmo.Compile(mode="max-autotune", regional=True, warmup=True),
    quality_gate=lvmo.QualityGate(min_psnr=25.0),
)
opt = lvmo.Optimizer(cfg)
pipe = opt.apply(pipe)
print(opt.report())     # ordering, per-lever latency deltas, gate results, rollbacks
```

## Levers (v1)

| Category   | Lever     | Status                      |
| ---------- | --------- | --------------------------- |
| `sampler`  | `olss`    | stub (no-op; maintainer fills) |
| `cacher`   | `fora`    | stub (no-op; maintainer fills) |
| `compiler` | `compile` | implemented (`torch.compile`)  |
| `compiler` | `aoti`    | implemented (AOTInductor `.pt2`) |

Ordering is fixed for correctness (`sampler → cacher → compiler`); the compiler is
always terminal. `fora + aoti` is rejected (`torch.export` can't trace FORA's hooks);
use `compile` when caching is on. See `detailed_plan.md` for the full design.

## Profiles

- `"quality"` — compile only (max fidelity)
- `"balanced"` — olss + fora + compile (default)
- `"max"` — olss (fewer steps) + aoti

## Status

All v1 scaffolding, the registry/config/hardware/orchestrator layers, the
`compile`/`aoti` levers, and `optimize()`/`Optimizer` are implemented; `olss`/`fora`
are registered no-op stubs awaiting their algorithm bodies. Run the smoke test:

```bash
pip install -e ".[dev,quality]"
pytest
```
