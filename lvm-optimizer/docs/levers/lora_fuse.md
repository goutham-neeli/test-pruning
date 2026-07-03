# `fusion/lora_fuse` — fold LoRA adapters into their base linears

| | |
|---|---|
| Category / name | `fusion` / `lora_fuse` |
| Config class | `LoraFuse` (`src/lvm_optimizer/fusion/lora.py`) |
| Status | `stable` |
| Loss class | **lossless** |
| Functional API | `apply_lora_fuse(pipe, components=..., lora_scale=..., unload=...)` / `disable_lora_fuse(pipe)` |

## What it does

Folds every loaded LoRA adapter's delta directly into the weight of the linear it
adapts, on each requested pipeline component (default: `transformer` and
`controlnet`):

```
W  ←  W + lora_scale · B @ A
```

After fusing, the adapted linears are plain `nn.Linear` modules again — the PEFT
wrapper layers no longer contribute anything, and (with `unload=True`, the
default) `pipe.unload_lora_weights()` removes them entirely.

Mechanism, best-effort and in order of preference:

1. **Pipeline-level** — if the pipe exposes the diffusers `LoraBaseMixin` surface
   and any requested component is both in `pipe._lora_loadable_modules` and
   actually carries a loaded adapter (`peft_config` non-empty):
   `pipe.fuse_lora(components=<that subset>, lora_scale=...)`, then
   `pipe.unload_lora_weights()` when `unload=True`. Older diffusers signatures
   without the `components` kwarg are retried bare.
2. **Component-level fallback** — for requested components the pipeline mixin
   doesn't manage (e.g. a `pipe.controlnet` the pipeline class doesn't register
   as LoRA-loadable): `component.fuse_lora(lora_scale=...)` when available, else
   a duck-typed PEFT merge that walks `component.modules()` and calls `.merge()`
   on every LoRA tuner layer.

Components with no adapters loaded are skipped and reported; a pipe with no
adapters anywhere warns and is returned unchanged. Partial success never raises —
the lever fuses what exists and warns with a per-component summary. The report
dict (`{component: "fused" | "skipped: <reason>"}`) is also returned by
`apply_lora_fuse` for auditing.

## Why it is lossless

An unfused PEFT LoRA layer computes, per forward:

```
y = W x + lora_scale · B (A x)
```

The fused weight computes:

```
y = (W + lora_scale · B A) x
```

These are the same linear map — matrix algebra, not an approximation. Fusing
simply pre-applies the adapter delta once at load time instead of re-deriving it
on every call. Numerical differences are at the level of a single fused
accumulation order (effectively bit-comparable in bf16 practice), which is why
this lever sits in validation stage 1 of the H100 plan (parity group,
`sub1s_spec.md` §7).

## What runtime cost it removes

Unfused PEFT LoRA adds **2 extra GEMMs plus adds per adapted linear per
forward** (`A x`, then `B (·)`, then the residual add), typically ~5–15% of
total linear time. The deployment target runs 50 steps × 2 CFG forwards = 100
transformer forwards **and** 100 controlnet forwards per image, with adapters
loaded on both — so that overhead is paid 200 times per image. Estimated saving
in the stacked budget: **−0.05 to −0.15 s** per image (from 1.5 s).

It also removes the PEFT wrapper *structure*, which matters beyond the raw GEMM
count (see next section).

## Why it must run before fp8 and compile

Category order already enforces this — `fusion` = 5 < `quantizer` = 6 <
`compiler` = 7 in `_CATEGORY_ORDER` (`config.py`) — but the ordering is
load-bearing, not cosmetic:

- **fp8 (`quantizer/fp8`)**: fusing into an already-quantized weight is
  impossible (there is no bf16 `W` left to add `B@A` into), and quantizing
  *around* live PEFT wrapper modules targets the wrong module graph. Fusing
  first means torchao quantizes the final, adapter-inclusive weight directly.
- **compile (`compiler/compile` / `cudagraph`)**: unfused adapters leave extra
  submodules and Python branching in the forward path, causing guard churn and
  recompiles. Fused, the compiler traces a static graph of plain linears.

## Config knobs

```python
LoraFuse(
    components=["transformer", "controlnet"],  # pipe attributes to fuse
    lora_scale=1.0,                            # scale on the delta: W += scale·B@A
    unload=True,                               # drop adapter modules after fusing
)
```

- `components` — attribute names on the pipe. Names covered by the pipe's LoRA
  mixin go through `pipe.fuse_lora`; the rest through the component-level path.
- `lora_scale` — 1.0 reproduces the adapter exactly as trained; other values
  scale its influence at fuse time (matching diffusers' `fuse_lora` semantics).
- `unload` — with `True` (default) the redundant adapter modules are deleted,
  freeing memory and finalizing the graph. Set `False` to keep them resident,
  which preserves the option of `pipe.unfuse_lora()` / `disable_lora_fuse(pipe)`
  at the cost of extra memory.

## Caveat: no adapter hot-swapping after fuse + unload

With `unload=True` the adapter weights are folded in and the adapter modules
deleted: you **cannot** switch to a different LoRA, change `lora_scale`, or
disable the adapter at runtime without calling `pipe.load_lora_weights(...)`
again (and re-running any downstream fp8/compile levers, since they baked the
fused weights in). This lever is intended for **fixed deployments** — like the
target `InOutPipeline`, which loads one adapter set on the transformer and one
on the controlnet and never swaps them — where that trade is pure win. If your
serving path swaps adapters per-request, do not enable this lever (or use
`unload=False` and accept the unfuse/refuse cycle cost).
