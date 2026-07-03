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

## Levers

| Category    | Lever              | Loss class     | What it does |
| ----------- | ------------------ | -------------- | ------------ |
| `runtime`   | `backend_flags`    | lossless       | TF32/matmul-precision/cuDNN/Inductor flags |
| `runtime`   | `vae_tune`         | lossless       | VAE channels_last + slicing/tiling off |
| `pipeline`  | `batched_cfg`      | lossless       | one batch-2 forward instead of 2 CFG calls |
| `sampler`   | `olss`             | lossy          | stub (no-op; maintainer fills) |
| `cacher`    | `fora`             | near-lossless  | per-block interval caching |
| `cacher`    | `step_cache`       | near-lossless  | FORA math, decision outside blocks (graph-break-free) |
| `cacher`    | `cfg_cache`        | near-lossless  | reuse the uncond CFG prediction across steps |
| `cacher`    | `controlnet_cache` | near-lossless  | interval-reuse controlnet residuals |
| `cacher`    | `prompt_cache`     | lossless       | memoize `encode_prompt` (incl. the constant `""` uncond) |
| `cacher`    | `mod_cache`        | lossless       | memoize timestep-embedding + modulation projections |
| `attention` | `sageattn2`        | near-lossless  | vendored sm_90 FP8-PV/INT8-QK SDPA |
| `fusion`    | `lora_fuse`        | lossless       | fold LoRA adapters into base weights |
| `quantizer` | `fp8`              | near-lossless  | torchao FP8 dynamic-quant on the block linears |
| `compiler`  | `compile`          | near-lossless  | `torch.compile` (regional) |
| `compiler`  | `aoti`             | near-lossless  | AOTInductor `.pt2` |
| `compiler`  | `cudagraph`        | lossless       | manual CUDA-graph capture of the block path |

Ordering is fixed for correctness (`runtime → pipeline → sampler → cacher →
attention → fusion → quantizer → compiler`); the compiler is always terminal.
Incompatible combos (e.g. any hook-based cacher + `aoti`, `fora` + `cudagraph`)
are rejected by the orchestrator's rule table. Multiple levers of one category go
in `OptimizationConfig.extras`. See `detailed_plan.md` for the core design and
`sub1s_spec.md` + `docs/levers/` for the sub-1s levers.

## Profiles

- `"quality"` — compile only (max fidelity)
- `"balanced"` — olss + fora + compile (default)
- `"max"` — olss (fewer steps) + aoti
- `"turbo"` — the <1s-on-H100 FLUX.2-Klein recipe: backend flags + VAE tune +
  LoRA fuse + prompt/mod caches + step/CFG/controlnet caching + sageattn2 + fp8 +
  compile (see `sub1s_spec.md`)

## Status

All v1 scaffolding, the registry/config/hardware/orchestrator layers, the
`compile`/`aoti` levers, and `optimize()`/`Optimizer` are implemented; `olss`/`fora`
are registered no-op stubs awaiting their algorithm bodies. Run the smoke test:

```bash
pip install -e ".[dev,quality]"
pytest
```
