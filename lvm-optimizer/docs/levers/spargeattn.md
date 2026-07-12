# `attention/spargeattn2`

SpargeAttn's **training-free block-sparse** attention for the FLUX.2-Klein transformer
— a drop-in alternative to `attention/sageattn2` that runs the *same* Hopper INT8-QK /
FP8-PV kernel but **only over the key-blocks that matter**, adding a sparsity win on top
of the Sage2 quantization win (arXiv:2502.18137, ICML 2025).

> **v1 scope:** the *tuning-free* `topk` variant (one global knob, no per-model
> calibration) and the **Hopper sm_90 (H100)** kernel only. The per-layer *tuned*
> meansim mode, the custom-mask `block_sparse` API, and the sm80/sm89 kernels are
> intentionally out of scope for this cut.

## What it does

Replaces `torch.nn.functional.scaled_dot_product_attention` process-wide with an adapter
(`apply_spargeattn` in `src/lvm_optimizer/attention/spargeattn.py`) that routes eligible
attention calls through SpargeAttn's block-sparse CUDA kernel and **transparently falls
back** to PyTorch's own SDPA for anything it can't serve. The original SDPA is saved and a
restore handle attached, so the swap is reversible (`disable_spargeattn`) — matching the
`sageattn2` pattern exactly.

Per attention call the kernel:

1. quantizes Q/K to INT8 per block *and* mean-pools each block, fused in one Triton pass;
2. scores every (query-block, key-block) pair by mean-similarity and keeps, per
   query-block, the **top-`topk` fraction** of key-blocks — a compressed
   `(lut, valid_block_num)` block map;
3. quantizes V to FP8 (e4m3), then runs the Hopper INT8-QK / FP8-PV kernel over **only
   the selected blocks** (TMA + WGMMA, FP32 accumulation).

Steps 1–2 are the tuning-free part: `topk` alone controls the accuracy/speed trade-off, so
no offline calibration or saved per-layer parameters are needed (unlike SpargeAttn's tuned
`meansim` mode).

## Config knobs (`SpargeAttention2`)

```python
@dataclass
class SpargeAttention2(AttentionConfig):
    topk: float = 0.5          # fraction of key-blocks kept per query-block (the quality knob)
    smooth_k: bool = True      # subtract per-head K mean before INT8 quant (accuracy)
    min_seq_len: int = 1024    # only sparsify attention with query seq_len >= this
    # fallback: bool = True    # inherited from AttentionConfig
```

- **`topk`** — SpargeAttn's single tuning-free knob. Higher (→1.0) = denser = more
  accurate; lower = sparser = faster. `0.5` is upstream's default; for a near-lossless
  gate start higher (0.6–0.8) and sweep down. This is the field to move first on the H100.
- **`smooth_k`** — subtract the per-head K mean before quantizing (accuracy; same idea as
  `sageattn2.smooth_k`).
- **`min_seq_len`** — the near-lossless gate (see below). Default `1024`; the kernel floor
  is `128` and the lever clamps up to it.
- **`fallback`** — when `True` (default) calls the kernel can't serve go to the original
  SDPA instead of raising, so the global swap is safe pipeline-wide.

## The `min_seq_len` gate (why it defaults to 1024)

The SDPA swap is process-global, so it also intercepts short attentions — the Qwen3 text
encoder (512 tokens), any low-resolution or cross-attention calls. Block sparsity gives
little benefit there and *can* cost accuracy on short sequences, so `min_seq_len` routes
only attentions whose query length ≥ the gate to SpargeAttn; everything shorter falls back
to **exact** SDPA. At 1024² the Klein joint attention is ~4608 tokens (4096 image + 512
text) — comfortably above `1024` — while the text encoder's 512-token attention is below
it and stays exact. Lower the gate to sparsify more (and re-check the quality gate); raise
it to be more conservative.

The eligibility predicate `_supported` (a pure function, unit-tested without torch in
`tests/test_spargeattn.py`) additionally requires: 4-D CUDA tensors, matching fp16/bf16
dtypes, `dropout_p == 0`, `head_dim` **exactly** 64 or 128 (SpargeAttn asserts this — it
does *not* pad up like Sage), kv length ≥ 128, and a valid GQA head ratio. An explicit
`attn_mask` is always routed to fallback (the kernel does dense/causal only). Klein's
attention (`head_dim=128`, 24 heads, no mask) is served; the pieces that aren't degrade to
exact SDPA rather than erroring.

## Why near-lossless (and where it can lose)

Sparsity here is *content-adaptive*, not fixed: a query-block only drops the key-blocks
whose pooled representation is dissimilar to it, i.e. the ones contributing ~nothing to the
softmax anyway. The kept-block quantization is the same per-block INT8-QK / FP8-PV path as
`sageattn2` (see `docs/levers/fp8.md` and the Sage backend for the accuracy rationale).
Upstream reports "almost no end-to-end metric loss" across Flux / SD3.5 / CogVideoX at
tuned sparsity. **It is still lossier than dense Sage2** — the loss grows as `topk`
drops — so treat it as near-lossless *at a validated `topk`*, and gate it. Classic failure
mode if `topk` is too low: loss of fine high-frequency detail in busy regions. The knobs to
recover: raise `topk`, raise `min_seq_len`, or fall back to `sageattn2` (dense).

## Vendored kernel — no `spas-sage-attn` dependency

Like the Sage backend, the CUDA is **vendored** under `attention/_sparge/` and
JIT-compiled on first use via `torch.utils.cpp_extension.load` (needs `nvcc`); there is no
dependency on the `spas-sage-attn` PyPI package.

- `_sparge/csrc/` — the SpargeAttn CUDA sources (fused helpers + the sm_90 block-sparse
  kernel + shared headers). Only the sm_90 path is compiled: `loader.py` builds a trimmed
  `pybind_sm90.cpp` (one bound symbol) + `qk_int_sv_f8_cuda_sm90.cu` + `fused`, mirroring
  the vendored Sage backend's per-arch `pybind_sm90.cpp`.
- **Instantiations.** Upstream auto-generates the sm_90 kernel's template instantiations at
  build time (`instantiations_sm90/autogen.py`, invoked by its `setup.py`). `loader.py`
  reproduces that generation into a writable temp dir (never the possibly read-only package
  dir), resolving the kernel header via `-I`, then compiles them with the launcher. The
  full instantiation product must be present or a runtime dispatch branch fails to link.
- `_sparge/core.py` — the trimmed sm_90 `topk` entry (`spas_sage2_attn_meansim_topk_cuda`),
  a faithful port of upstream's sm_90 branch with einops swapped for `torch.transpose`.
- `_sparge/utils.py`, `_sparge/quant_per_block.py` — the block-map/quant Triton helpers,
  vendored verbatim (the unused einops import was dropped so no einops dependency is added).

**Runtime requirements:** `nvcc` (CUDA ≥ 12.3 for FP8 on Hopper) and Triton (ships with
CUDA torch — already used by the Sage Triton path). If the build fails, the lever warns and
no-ops (leaving torch SDPA) when `fallback=True`, else raises `MissingBackendError`.

## Hardware guard (Hopper only, v1)

The lever reads `ctx.hardware.cc` (falling back to `torch.cuda.get_device_capability()`).
On anything other than **sm_90 (compute capability 9.0 — H100/H200)** it emits a warning
and **no-ops**, leaving the pipeline unchanged — use `sageattn2` on non-Hopper hardware. No
CUDA at all → `MissingBackendError`. (SpargeAttn also has sm80/sm89 kernels upstream; adding
them is a follow-up. FP4/Blackwell is a separate future path — see SageAttention3.)

## Interaction notes

- **Occupies the `attention` slot; mutually exclusive with `sageattn2`.** `spargeattn2`
  already runs Sage2's quantized kernel *plus* sparsity, so enabling both just swaps SDPA
  twice (last one installed wins). The orchestrator emits a `warn` for `spargeattn2` ×
  `sageattn2` (sub1s_spec.md §5). Pick one.
- **`aoti`** → hard error: `torch.export` can't trace the block-sparse kernel or the global
  SDPA swap (same as `sageattn2`). Use `compile` instead.
- **`compile`** → `warn`: works, but the kernel needs `torch.compile`'s non-cudagraph mode
  and may introduce graph breaks (same caveat as `sageattn2`).
- **`cudagraph`** → `warn`: manual stream capture over the kernel is unvalidated, and the
  per-step block map makes the compute data-dependent — verify parity on the target
  hardware first (sub1s_spec.md §4F).
- **Composes** freely with the quantizer (`fp8`), fusion (`lora_fuse`), caching, and
  runtime levers — it only touches attention.

## `turbo-sparge` profile

`profiles.py` adds `turbo-sparge`: the `turbo` recipe (sub1s_spec.md §6) with `sageattn2`
swapped for `SpargeAttention2()`. Hopper-only; off sm_90 it no-ops, so prefer plain `turbo`
there. `topk`/`min_seq_len` use the near-lossless-leaning defaults — sweep them on the H100
behind the quality gate.

## H100-only validation (do later, not during implementation)

Per sub1s_spec.md §7, gate it after the lossless parity levers and against dense `sageattn2`:

1. Build a bf16 reference on a fixed prompt/seed/schedule (un-optimized pipe).
2. Apply `SpargeAttention2()` alone on the same prompt/seed/schedule.
3. Gate PSNR/SSIM — `QualityGate(min_psnr=30.0, min_ssim=0.95)` (the §7 target): run
   `Orchestrator(OptimizationConfig(attention=SpargeAttention2(), quality_gate=QualityGate(min_psnr=30.0, min_ssim=0.95)), measure=True).apply(pipe)`
   and check `.report()`.
4. If it fails: raise `topk` (0.5 → 0.7 → 0.85) and/or `min_seq_len`, or fall back to
   `sageattn2`. Watch for fine-detail loss in busy regions (the low-`topk` symptom).
5. Compare latency **and** quality against `sageattn2` on the same schedule — SpargeAttn
   only earns its slot if it's faster at an equal-or-acceptable quality gate. Sweep `topk`
   to find the near-lossless knee.
6. Re-run inside the full `turbo-sparge` stack to confirm the combination stays within the
   gate, and record the measured latency delta (`report()["levers"]`).
