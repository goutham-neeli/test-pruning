# `quantizer/fp8`

FP8 dynamic-activation / FP8-weight linear GEMMs for the FLUX.2-Klein transformer
(and controlnet, if present). The headline lever of the `"turbo"` profile
(sub1s_spec.md §4.A) — est. **−0.25 to −0.35s** on the 1.5s H100 baseline.

## What it does

Replaces eligible `nn.Linear` modules in place with a **torchao** e4m3 FP8
dynamic-activation/float8-weight quantized linear: weights are pre-quantized to
FP8 once (at `apply` time), activations are quantized to FP8 on the fly per
forward, and the GEMM itself runs as `torch._scaled_mm` on the H100's FP8 tensor
cores — roughly double the FLOP/s of a bf16 GEMM at the same tile size, plus half
the weight-memory footprint (helps L2/HBM bandwidth, which is often the actual
bottleneck for the small-batch matmuls in a diffusion transformer).

Config lives in `Fp8` (`src/lvm_optimizer/quantizer/fp8.py`), registered as
`quantizer/fp8`, `status="experimental"`. Applying it walks each name in
`targets` (`pipe.transformer`, `pipe.controlnet` by default — dotted paths like
`"transformer.some_submodule"` also resolve) and calls torchao's `quantize_`
with a `filter_fn` implementing the eligibility rule below. A missing target
(e.g. no `pipe.controlnet` on a base-only pipe) warns and is skipped —
best-effort, never a hard failure (sub1s_spec.md §2).

### Eligibility filter

A linear is quantized only if **all** of the following hold (`_should_quantize_linear`
in `fp8.py` — a pure function, unit-tested without torch in `tests/test_fp8.py`):

1. it is an `nn.Linear`;
2. both `in_features` and `out_features` are `>= min_dim` (default 1024);
3. both dims are divisible by 16 — `torch._scaled_mm`'s tensor-core alignment
   requirement (a misaligned dim fails at the kernel, not gracefully);
4. no substring in `exclude` appears in the module's fully-qualified name (fqn).

This lands squarely on the big fused projections: double-stream `attn.to_qkv`
(3072→9216), `attn.to_added_qkv`, `attn.to_out[0]`/`attn.to_added_out`,
`ff`/`ff_context`'s `linear_in`/`linear_out` (SwiGLU, 2x fan-out — 3072→18432→3072);
single-stream `attn.to_qkv_mlp_proj` (3072→27648, fused QKV + MLP-in) and fused
`attn.to_out` (12288→3072). These are >90% of the transformer's linear FLOPs.

## Why near-lossless

Per-row (`PerRow()`) dynamic scaling computes one FP8 scale factor per output
row of activations and per output row of the weight matrix, instead of one
scale for the whole tensor (`per_tensor`) — this is the same accuracy class as
other near-lossless low-bit kernels in this tree (e.g. SageAttention2's
per-thread/per-warp INT8 QK quantization): scale granularity fine enough that
outliers in one row don't blow up the quantization error of every other row.
e4m3 (4 exponent bits are dropped in favor of 3 mantissa bits vs e5m2) keeps
more precision at the magnitude range weights/activations actually occupy
post-LayerNorm/AdaLN. Expect PSNR ≈ 30-40+ / SSIM ≈ 0.97+ vs the bf16 reference
on typical prompts — **gate it** (validation steps below) rather than assume it;
`granularity="per_tensor"` is exposed as a coarser/faster fallback if a
particular deployment needs it, at some accuracy cost.

## What stays bf16 (the `exclude` list) and why

| Excluded (substring match on fqn) | Reason |
|---|---|
| `x_embedder` | Input latent projection (128→3072); also fails `min_dim` on its own — kept for defense in depth if `min_dim` is lowered. |
| `context_embedder` | Text-embedding projection (15360→3072). Both dims **clear** `min_dim`, so this one actually needs the explicit exclusion — feeds every downstream block, one bad quantization here poisons everything. |
| `time_guidance_embed` | The sinusoidal + 2-layer timestep/guidance MLP (fact §1.4). Tiny (compute is negligible either way) and every block's modulation derives from it — precision-critical for a near-zero cost saving. |
| `modulation` | The three AdaLN modulation projections (`double_stream_modulation_img/txt`, `single_stream_modulation`) that drive every block's shift/scale/gate. Same logic as above: cheap to leave in bf16, expensive to get wrong. |
| `norm` | AdaLN norm linears, e.g. `norm_out`'s internal linear. |
| `proj_out` | Maps hidden states to latent space — the last op before the VAE decode sees it. Quality-critical, and its ~128-dim output (`patch_size**2 * out_channels`) fails `min_dim` anyway. |
| `embedder` | Catch-all for any other embedding-style linear. |

Net effect: everything that is either (a) tiny (no meaningful speedup available)
or (b) a single point of failure feeding the whole network stays full precision;
everything else — the bulk of the FLOPs — gets FP8.

## Config knobs (`Fp8`)

```python
@dataclass
class Fp8(QuantizerConfig):
    targets: list[str] = ["transformer", "controlnet"]
    exclude: list[str] = [
        "x_embedder", "context_embedder", "time_guidance_embed",
        "modulation", "norm", "proj_out", "embedder",
    ]
    granularity: str = "per_row"     # "per_row" | "per_tensor"
    min_dim: int = 1024
```

- **`targets`** — which pipe attributes to quantize. Add LoRA-adapted or custom
  submodules by dotted path if your `InOutPipeline` nests them differently.
- **`exclude`** — substring list; extend it for any custom precision-critical
  linear your pipeline adds (e.g. a custom conditioning head).
- **`granularity`** — `"per_row"` (default, most accurate) or `"per_tensor"`
  (faster scale computation, some accuracy cost — use only if profiling shows
  scale computation is a bottleneck, which is unlikely at these matmul sizes).
- **`min_dim`** — raise it to be more conservative (quantize fewer, larger-only
  linears) if a quality gate fails; lower it to sweep more linears in (with
  diminishing/negative returns below ~512, and re-check the exclude list still
  covers everything precision-critical, since some currently-excluded-by-size
  linears might newly clear `min_dim`).

## Hardware guard

`torch._scaled_mm` (the FP8 tensor-core GEMM) needs **compute capability >= 8.9**
(Ada: L4/L40/RTX-4090; Hopper: H100/H200). A100 (8.0) has no FP8 tensor cores.
The lever reads `ctx.hardware.cc` first (set by `hardware.detect()`), falling
back to `torch.cuda.get_device_capability()` directly if hardware info is absent
or didn't carry a capability. Below 8.9 (or no CUDA at all): `warnings.warn` +
return the pipe unchanged (bf16) — never an error, per the best-effort rule
(sub1s_spec.md §2).

## Missing backend

torchao is optional (`pip install lvm-optimizer[fp8]`, pins `torchao>=0.7`) and
imported lazily inside `apply_fp8` — `import lvm_optimizer` never needs it. If
it's absent, the lever raises `MissingBackendError` (not a bare `ImportError`)
with that install hint. This is the one hard failure the lever can produce;
everything else (missing target component, per-target quantization failure,
insufficient hardware) is a warning + no-op/skip.

### torchao API drift

torchao's public quantization surface has changed across releases; the lever
tries both, so either installed version works:

1. **New-style** (typed config object): `Float8DynamicActivationFloat8WeightConfig(granularity=PerRow()|PerTensor())`
   passed to `torchao.quantization.quantize_`.
2. **Older-style** (factory callable, torchao ~0.7): `float8_dynamic_activation_float8_weight(granularity=...)`,
   used identically as `quantize_`'s second argument.

Granularity classes (`PerRow`, `PerTensor`) are imported from
`torchao.quantization.granularity`, falling back to `torchao.quantization`'s
top-level re-export for versions that expose them there instead.

## Interaction notes

- **Ordering is structural, not a suggestion**: category order is
  `fusion(5) < quantizer(6) < compiler(7)` (`config.py::_CATEGORY_ORDER`), so
  `fp8` always runs **after `fusion/lora_fuse`** (fusing LoRA deltas into an
  already-FP8-quantized weight is either impossible or silently wrong — fuse
  first, quantize the fused result) and **before `compiler`** (`compile`/`cudagraph`)
  so autotuning/capture sees the final `torch._scaled_mm` graph, not the
  pre-quantization bf16 one.
- **Composes with `compile`**: `torch._scaled_mm` is a normal Inductor-fusible op;
  expect it to fuse into surrounding epilogues under `mode="max-autotune"` same
  as any other GEMM.
- **`aoti`**: compatible but version-sensitive — `torch.export` of torchao
  FP8-quantized modules depends on the exact torchao/torch pairing. The
  orchestrator emits a `warn`-severity compatibility notice for `fp8` × `aoti`
  (sub1s_spec.md §5); validate the exported program specifically, or prefer
  `compile`/`cudagraph`.
- **Irreversible in place**: unlike the caching/attention levers in this tree,
  there is no `disable_fp8` — torchao replaces each linear's weight tensor with
  a quantized tensor subclass in place (matching the precedent of `compile`/`aoti`,
  the other weight/graph-mutating levers, which also have no `disable_x`). To
  undo it, reload the pipeline from an unquantized checkpoint.

## H100-only validation (do later, not during implementation)

Per sub1s_spec.md §7, this is the "gate it" step (step 2, after the lossless
parity levers):

1. Build a bf16 reference: `Optimizer(OptimizationConfig()).apply(pipe)` (or just
   the un-optimized pipe) on a fixed prompt/seed/schedule.
2. Apply `Fp8()` alone (no other levers) on the same prompt/seed/schedule.
3. Compare PSNR/SSIM via the quality gate: `QualityGate(min_psnr=30.0, min_ssim=0.95)`
   is the sub1s_spec.md §7 target — run
   `Orchestrator(OptimizationConfig(quantizer=Fp8(), quality_gate=QualityGate(min_psnr=30.0, min_ssim=0.95)), measure=True).apply(pipe)`
   and check `.report()`.
4. If it fails the gate: try `granularity="per_row"` (if not already), raise
   `min_dim` to shrink the quantized set, or check the reference/current images
   for a specific failure mode (color banding in flat regions is the classic FP8
   symptom — extend `exclude` for whatever module is implicated).
5. Re-run with the rest of the `"turbo"` stack (`sageattn2`, `step_cache`,
   `compile`) to confirm the combination doesn't compound error beyond the gate.
6. Record the measured latency delta (`report()["levers"]` gives per-lever
   before/after) against the −0.25 to −0.35s budget estimate.
