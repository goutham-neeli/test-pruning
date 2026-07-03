# Runtime levers — `runtime/backend_flags` + `runtime/vae_tune`

Two small, **lossless** levers that tune global backend state and the VAE decode
path. Category `runtime` is order **0** in the canonical lever order
(`config.py::_CATEGORY_ORDER`), so these run **first** — every later lever
(attention, fusion, quantizer, compiler) sees the tuned backend. Both are
`status="stable"`, `supported_torch=">=2.8"`.

```python
import lvm_optimizer as lvmo

cfg = lvmo.OptimizationConfig(
    extras=[lvmo.BackendFlags(), lvmo.VaeTune()],
    compile=lvmo.Compile(mode="max-autotune", targets=["transformer", "vae.decode"]),
)
```

---

## `runtime/backend_flags` — global PyTorch/cuDNN/Inductor tuning

Config: `BackendFlags` (`src/lvm_optimizer/runtime/flags.py`). Functional API:
`apply_backend_flags(**kwargs) -> dict` of what actually took effect; the lever
also stashes that dict on `pipe._lvmo_backend_flags` for introspection.

### The flags

| Config field | What it sets | Effect |
|---|---|---|
| `allow_tf32=True` | `torch.backends.cuda.matmul.allow_tf32`, `torch.backends.cudnn.allow_tf32` | Lets **fp32** matmuls/convs use TF32 tensor cores (10-bit mantissa internally, fp32 accumulate). |
| `matmul_precision="high"` | `torch.set_float32_matmul_precision("high")` | Same knob at the higher-level API: `"high"` permits TF32/bf16x3 for fp32 matmuls; `"highest"` would force full fp32. |
| `fp16_reduced_reduction=True` | `torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction` (+ `allow_bf16_reduced_precision_reduction` when the running torch has it) | Allows the *reduction* (accumulation) step of fp16/bf16 matmuls to use a reduced-precision accumulator where the kernel supports it — throughput for a rounding-level change in the sum. |
| `cudnn_benchmark=True` | `torch.backends.cudnn.benchmark` | cuDNN autotunes the fastest conv algorithm per input shape. Pays off here because the deployment shape (1024×1024) is fixed — one-time probe, then the best kernel every call. |
| `inductor_tweaks=True` | `torch._inductor.config.{coordinate_descent_tuning, epilogue_fusion, conv_1x1_as_mm, fx_graph_cache}` + `TORCHINDUCTOR_FX_GRAPH_CACHE=1` | Better autotuned kernels, fused epilogues, 1×1 convs lowered as matmuls, and the **on-disk FX graph cache**. |

**FX graph cache / warm restarts:** `fx_graph_cache=True` (plus the env var for
subprocess workers) makes Inductor persist compiled graphs to disk, so a process
restart with the same model/shapes skips re-tracing and re-autotuning —
`torch.compile(mode="max-autotune")` cold starts drop from minutes to seconds on
the second and later launches. Free win for a fixed deployment.

### Why lossless (the TF32 nuance)

This pipeline runs **bf16 end to end**. TF32 (and `matmul_precision`) only changes
the internal precision of **fp32** matmul/conv accumulation — it has *zero* effect
on bf16/fp16 tensor-core math, which is what every transformer/VAE GEMM here
executes in. So for this workload the flags are lossless. The nuance: if any
residual fp32 math exists (a stray fp32 buffer, a CPU/GPU fp32 reference
comparison), that fp32 op trades a small amount of precision for speed — hence
"lossless in practice for bf16 inference", not "exactly lossless in general".
The reduced-precision-reduction flags are the same class of trade, limited to the
reduction step of certain matmuls. In the H100 validation plan (spec §7) these
flags are part of the *bit-comparable* parity stage, modulo exactly those tf32
effects on any fp32 remnants.

### Process-global caveat

Every flag lives on `torch.backends.*` / `torch._inductor.config` module
singletons: this lever mutates **process-global state**, affecting every model and
tensor op in the process for its lifetime — not just the pipe it was applied to.
Apply once at startup; don't expect per-pipeline isolation. (This is also why the
lever runs first: everything after should see the final backend state.)

### Robustness

Every individual set is best-effort inside its own `try/except` — a missing
attribute (no-CUDA build, older torch, Inductor private-API drift) warns and is
skipped; the rest still apply. The returned/stashed `applied` dict tells you
exactly which flags took effect.

---

## `runtime/vae_tune` — VAE decode-path tuning

Config: `VaeTune` (`src/lvm_optimizer/runtime/vae.py`). Functional API:
`apply_vae_tune(pipe, ...) -> dict`. If `pipe` has no `vae`, warns and no-ops
(never raises).

| Config field | What it does | Why |
|---|---|---|
| `channels_last=True` | `vae.to(memory_format=torch.channels_last)` | NHWC is the native layout NVIDIA's Tensor Core conv kernels target; NCHW forces transposes around every conv. The Flux2 VAE decoder is conv-heavy and runs once per image — converting it is a measurable H100 latency win with **identical numerics** (a memory layout change, not a precision change). |
| `disable_slicing=True` | `vae.disable_slicing()` (when the method exists) | diffusers' slicing decodes a batch one image at a time to cap peak memory. On an 80GB H100 the memory headroom is irrelevant and the serialization costs latency — **latency > memory** here. |
| `disable_tiling=True` | `vae.disable_tiling()` (when the method exists) | Same trade for spatial tiling of large images; pointless at the fixed 1024×1024 resolution and only adds seam-handling overhead. |

All three tweaks are lossless: they change *how* the same math runs (layout,
batching granularity), not *what* it computes. Each is individually guarded — a
missing method or a failed conversion warns and skips.

### Pairing with the compiler

For the full decode win, pair with the `compile` lever's dotted extra targets
(already supported by `compiler/compile.py` — `vae_tune` deliberately does not
reimplement compilation):

```python
compile=lvmo.Compile(mode="max-autotune", targets=["transformer", "vae.decode"])
```

`channels_last` + compiled `vae.decode` compose: Inductor autotunes on the NHWC
layout it will actually see at inference (category order guarantees `vae_tune`
runs before the compiler).
