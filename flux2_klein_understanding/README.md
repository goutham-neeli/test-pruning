# FLUX.2-Klein-base-4B — understanding & optimization toolkit

End-to-end study of `FLUX.2-klein-base-4B` (the `Flux2KleinPipeline` +
`Flux2Transformer2DModel`), built to support **H100 inference optimization**.

## Contents

```
flux2_klein_understanding/
├── detailed_architecture.md     # the single source of truth (read this first)
├── optimization_plan.md         # ranked, H100-focused latency plan
├── README.md                    # you are here
├── figures/                     # PNGs written by the viz scripts
├── reports/                     # JSON/CSV/txt written by the analysis scripts
└── scripts/
    ├── common.py                # shared: paths, model build, seq-len + FLOP math, formatting
    ├── 05_config_dump.py        # all configs + docstring-vs-checkpoint reconciliation
    ├── 01_print_module_tree.py  # module tree + per-component/per-block param table
    ├── 02_count_params_flops.py # params (empirical) + FLOPs (analytical) + resolution sweep
    ├── 03_shape_trace_hooks.py  # forward hooks -> exact shape/dtype of every module
    ├── 04_trace_pipeline_flow.py# instrument the real pipeline call, log every stage
    └── viz/
        ├── viz_param_distribution.py  # where the params live
        ├── viz_flop_vs_resolution.py  # attention vs linear scaling, the quadratic knee
        ├── viz_block_diagram.py       # double- and single-stream block schematics
        ├── viz_seqlen_attention.py    # seq length + naive-vs-fused attention memory
        └── viz_latency_profile.py     # per-block CUDA-event timing (the empirical hot path)
```

## Setup

Scripts auto-prepend the local diffusers checkout to `sys.path`, so they use the flux2/klein
code in this repo (not a pip-installed diffusers). Override paths via env vars if needed:

```bash
export FLUX2_MODEL_DIR=/home/gtm/2026/hf_hub_models/FLUX.2-klein-base-4B
export FLUX2_DIFFUSERS_SRC=/home/gtm/2026/mmdit_pruning/diffusers/src
```

Needs: `torch`, `diffusers` (local), `transformers`, and `matplotlib` (viz only).

## What needs the GPU vs what is config-only

| script | needs GPU? | needs the 7.75 GB weights? | notes |
|---|---|---|---|
| `05_config_dump.py` | no | no | reads JSON only |
| `01_print_module_tree.py` | no | no (meta build) | `--real-weights` to load ckpt |
| `02_count_params_flops.py` | no | no (meta build) | FLOPs are analytical |
| `viz_param_distribution.py` | no | no | meta build + analytical Qwen3 |
| `viz_flop_vs_resolution.py` | no | no | pure math |
| `viz_block_diagram.py` | no | no | pure drawing |
| `viz_seqlen_attention.py` | no | no | pure math |
| `03_shape_trace_hooks.py` | yes* | no by default (random init) | shapes don't need real weights; `--device cpu` works (slow) |
| `04_trace_pipeline_flow.py` | **yes** | **yes** | runs the real short generation |
| `viz_latency_profile.py` | **yes** | no by default (random init) | timing needs the GPU; `--real-weights` optional |

\* `03` runs one forward; random-init weights on GPU give correct shapes without the checkpoint.

> **Status:** all scripts are written and statically syntax-checked (`python -m py_compile`) and
> cross-checked against the diffusers source. They have **not been executed** — run them on the
> H100. The parameter math is independently verified: the analytical count (3.876 B) matches the
> on-disk checkpoint size (7.751 GB bf16) to within metadata bytes.

## Recommended order

```bash
cd scripts
python 05_config_dump.py --json ../reports/configs.json
python 01_print_module_tree.py --json ../reports/param_report.json
python 02_count_params_flops.py --cfg --csv ../reports/flops.csv
python viz/viz_param_distribution.py
python viz/viz_flop_vs_resolution.py
python viz/viz_block_diagram.py
python viz/viz_seqlen_attention.py
# GPU from here:
python 03_shape_trace_hooks.py --height 1024 --width 1024 --txt-len 512 --out ../reports/shape_trace.txt
python viz/viz_latency_profile.py --height 1024 --width 1024 --iters 20
python 04_trace_pipeline_flow.py --steps 2 --out ../reports/pipeline_trace.txt
```

Then read [detailed_architecture.md](detailed_architecture.md) → [optimization_plan.md](optimization_plan.md).
