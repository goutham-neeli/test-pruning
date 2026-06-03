# 04 · Adapting OBS‑Diff to FLUX.2‑Klein‑base‑4B

**The core deliverable.** What must change, *why* each change is needed, what the risks are, and the
recommended experiment plan. Read [03-code-walkthrough.md](03-code-walkthrough.md) first — every change
below references a specific stock code section.

> Working policy for this repo: make these edits **step‑by‑step**, and defer all real compute to the
> GPU box that runs `infer_klein_base.py`. Nothing here should be CPU‑tested locally.

---

## 1. Architecture diff: SD3‑MMDiT (what OBS‑Diff assumes) vs FLUX.2‑Klein (reality)

FLUX.2‑Klein‑base‑4B real config (`hf_hub_models/FLUX.2-klein-base-4B/transformer/config.json`):

```
num_attention_heads = 24    attention_head_dim = 128   ⇒ inner_dim = 3072  (residual stream)
num_layers          = 5     (double‑stream Flux2TransformerBlock)
num_single_layers   = 20    (single‑stream Flux2SingleTransformerBlock)
mlp_ratio           = 3.0   ⇒ ff inner dim = 9216
joint_attention_dim = 7680  guidance_embeds = false   eps = 1e‑6   in_channels = 128
ALL linear layers: bias = False
```

| Aspect | SD3 / SD3.5 MMDiT (stock OBS‑Diff) | FLUX.2‑Klein‑base‑4B |
|---|---|---|
| Block lists | **one**: `transformer.transformer_blocks` | **two**: `transformer_blocks` (5) **+** `single_transformer_blocks` (20) |
| Param mass | all in `transformer_blocks` | ~**40%** double, ~**60%** single → **must prune single blocks** |
| Block type(s) | dual‑stream JointTransformerBlock | dual‑stream `Flux2TransformerBlock` **and** parallel/fused `Flux2SingleTransformerBlock` |
| Attention head_dim | **64** | **128** (hard‑coded `64`/`headsize=64` in stock code is wrong) |
| FFN | **non‑gated** (`ff.net.0.proj`→GELU→`ff.net.2`), up‑out dim == down‑in dim | **gated SwiGLU** (`ff.linear_in`→SwiGLU→`ff.linear_out`); `linear_in` outputs **2×** inner (gate+value) |
| FFN module names | `ff.net.0.proj`, `ff.net.2`, `ff_context.net.0.proj`, `ff_context.net.2` | `ff.linear_in`, `ff.linear_out`, `ff_context.linear_in`, `ff_context.linear_out` |
| Attn module names (double) | `to_q/k/v`, `to_out.0`, `add_q/k/v_proj`, `to_add_out` | **same names** ✅ (these map 1:1) |
| Single‑block layers | n/a | **fused**: `attn.to_qkv_mlp_proj` `[27648,3072]`, `attn.to_out` `[3072,12288]` |
| Linear bias | present | **absent** (`bias=None`) → `check_size` crashes |
| Pipeline | `StableDiffusion3Pipeline` | `Flux2KleinPipeline` |
| CFG mechanism | single batched forward (2·B) | **two separate forwards** per step (cond, then uncond) → hooks fire **twice per step** |
| `config.num_layers` semantics | total blocks | only the 5 double blocks |
| Guidance | distilled `guidance` embed | `guidance_embeds=false`, `guidance=None`, real CFG |
| dtype | fp16 | bf16 |

### Per‑block parameter map (so you know what you're pruning)
**Double‑stream block ×5** (`inner=3072`, `ff_inner=9216`):
```
attn.to_q/k/v, to_out.0, add_q/k/v_proj, to_add_out : 8 × [3072,3072]  ≈ 75.5M
ff.linear_in  [18432,3072] (=2·9216)  ff.linear_out  [3072,9216]       ≈ 84.9M
ff_context.linear_in/out  (same)                                       ≈ 84.9M
                                                       per block ≈ 245M  → ×5 ≈ 1.23B
```
**Single‑stream block ×20**:
```
attn.to_qkv_mlp_proj [27648,3072]  (= 3·3072 qkv | 2·9216 mlp)         ≈ 84.9M
attn.to_out          [3072,12288]  (= 3072 attn | 9216 mlp)            ≈ 37.7M
                                                       per block ≈ 122.7M → ×20 ≈ 2.45B
```
⇒ **Ignoring the single blocks (as the stock loop does) leaves ~⅔ of the model untouched.**

---

## 2. Why the stock code cannot run on FLUX.2 as‑is (enumerated breakages)

| # | Stock code | Breakage on FLUX.2 | Severity |
|---|---|---|---|
| B1 | `StableDiffusion3Pipeline.from_pretrained` (`main.py`) | wrong class; FLUX.2 needs `Flux2KleinPipeline` | blocker |
| B2 | `blocks = transformer.transformer_blocks` (`prune.py`) | only sees 5 double blocks; misses 20 single blocks | blocker (defeats purpose) |
| B3 | `target_modules` names `ff.net.*` | those modules don't exist; FFN is `ff.linear_in/out` | blocker |
| B4 | `args.maxlayer = config.num_layers` (`main.py`) | =5, can't address single blocks | blocker for single blocks |
| B5 | `check_size` reads `layer.bias.shape` | `bias is None` → `AttributeError` | blocker (structured) |
| B6 | `headsize=64`, `block.attn.heads -= len//64` | head_dim is 128 | wrong result (structured) |
| B7 | structured partner‑layer surgery uses SD3 names + assumes non‑gated FFN | FLUX.2 FFN is gated; single blocks are fused | blocker (structured) |
| B8 | `group_modules_with_parallelism` rule names are SD3 | groups silently empty / mis‑grouped | blocker |
| B9 | CFG fires hooks twice/step | not a crash, but doubles samples (consistent weighting) — fine, just be aware | benign |

---

## 3. Recommended **phased** strategy

Do the easy, high‑value work first; treat fused‑single‑block structured pruning as advanced.

| Phase | Target | Granularity | Difficulty | Why |
|---|---|---|---|---|
| **P1** | all blocks (double + single) | **unstructured**, then **2:4** | low | only weight *values* change → export & inference are trivial (docs 05/06). Biggest, safest first result. |
| **P2** | double‑stream blocks only | **structured** (heads + gated FFN) | medium | reuses the SD3 structured path with name + head_dim + gated‑FFN fixes. |
| **P3** | single‑stream fused blocks | **structured** | high | needs a bespoke fused‑layout pruner (split‑size bookkeeping). Optional; do after P1/P2 prove out. |

This also pairs naturally with the separate **depth‑pruning** track for Klein (dropping whole blocks):
OBS‑Diff width pruning (here) is orthogonal and can be stacked on top of a depth‑pruned model later.

---

## 4. The change set, file by file

Make a **copy** of the OBS‑Diff repo (e.g. `obs_diff_flux2/`) and edit there, so the SD3 path stays
intact for reference. Suggested concrete edits:

### 4.1 `main.py`

**(a) Pipeline + dtype (B1).**
```python
# was: from diffusers import StableDiffusion3Pipeline
from diffusers import Flux2KleinPipeline           # local dev diffusers (0.37.0.dev0)

pipe = Flux2KleinPipeline.from_pretrained(args.model_path, torch_dtype=torch.bfloat16).to("cuda")
pipe.transformer.eval()
```
*Why:* FLUX.2 lives only in the local diffusers checkout; bf16 is its native dtype.

**(b) Block‑range handling across two lists (B2/B4).** Replace the `config.num_layers` clamping with a
notion of "total prunable blocks = double + single", or add a `--block_scope` flag:
```python
n_double = pipe.transformer.config.num_layers          # 5
n_single = pipe.transformer.config.num_single_layers   # 20
# choose what to prune: "double", "single", or "both"
```
Pass this scope down to the pruners (4.2). *Why:* you must be able to address both block lists and to
exclude the first/last blocks (most sensitive) per the paper.

**(c) FLUX.2 target‑module lists (B3).**
```python
# Unstructured / N:M — double-stream blocks:
TARGETS_DOUBLE = [
    "ff.linear_in", "ff.linear_out", "ff_context.linear_in", "ff_context.linear_out",
    "attn.to_q","attn.to_k","attn.to_v","attn.to_out.0",
    "attn.add_q_proj","attn.add_k_proj","attn.add_v_proj","attn.to_add_out",
]
# Unstructured / N:M — single-stream blocks (the two fused linears):
TARGETS_SINGLE = ["attn.to_qkv_mlp_proj", "attn.to_out"]
```
*Why:* these are the actual module names (verified against the safetensors keys). For **unstructured/2:4**,
you can prune the fused single‑block linears directly — no structural bookkeeping needed.

**(d) timestep_weight** — unchanged (already general in `T`). Set `--num_inference_steps` to your
calibration `T` (e.g. 28).

### 4.2 `lib/prune.py`

**(a) Iterate both block lists (B2).** Generalize the driver so it can run over
`transformer.transformer_blocks` and/or `transformer.single_transformer_blocks`:
```python
def iter_blocks(transformer, scope):
    if scope in ("double","both"):
        for i,b in enumerate(transformer.transformer_blocks):        yield ("double", i, b)
    if scope in ("single","both"):
        for i,b in enumerate(transformer.single_transformer_blocks): yield ("single", i, b)
```
Key the pruner dict / hooks by `(stream, block_idx, name)` instead of `(block_idx, name)`. *Why:* the
two lists have overlapping integer indices; the stream tag disambiguates.

**(b) FLUX.2 Basic‑Unit rules in `group_modules_with_parallelism` (B8).**
```python
parallel_sets_rules = [
    {"attn.to_q","attn.to_k","attn.to_v","attn.add_q_proj","attn.add_k_proj","attn.add_v_proj"},
    {"attn.to_out.0","attn.to_add_out"},
    {"ff_context.linear_in","ff.linear_in"},
    {"ff.linear_out","ff_context.linear_out"},
    # single-stream: each fused linear is its own unit (no SD3-style parallel partner)
    {"attn.to_qkv_mlp_proj"}, {"attn.to_out"},
]
```
*Why:* preserves the "independent inputs can be pruned together" grouping under FLUX.2 names; the two
fused single‑block linears are independent singletons.

**(c) Calibration `pipe(...)` call — verify kwargs.** `Flux2KleinPipeline.__call__` accepts
`prompt, height, width, num_inference_steps, guidance_scale, generator, callback_on_step_end,
callback_on_step_end_tensor_inputs`. The stock call works **unchanged**, because:
- it supports `callback_on_step_end` and `_callback_tensor_inputs = ["latents","prompt_embeds"]`
  (so `callback_on_step_end_tensor_inputs=["latents"]` is valid), and
- it ignores `negative_prompt` (uses `""` internally) — fine.
*Be aware (B9):* CFG runs **two** transformer forwards per step, so each hook's `add_batch` is called
twice per step with the **same** `α_t`. This just doubles the sample count; the running‑average Hessian
(C.2) handles it. If you want to halve calibration cost, set `guidance_scale=1.0` during calibration to
disable CFG (slight distribution shift; prefer keeping 4.0 to match inference).

**(d) `check_size` bias guard (B5).**
```python
bias_shape = tuple(layer_module.bias.shape) if layer_module.bias is not None else None
```

### 4.3 Structured path — `lib/prune.py` + `lib/OBS_Diff_Structured.py`

**(a) head_dim = 128 (B6).** Replace every `64` head constant:
```python
HEAD_DIM = pipe.transformer.config.attention_head_dim   # 128
... struct_prune(..., headsize=HEAD_DIM)
... block.attn.heads -= len(idx_1) // HEAD_DIM
```

**(b) Gated‑FFN neuron surgery (B7) — double‑stream `ff`/`ff_context`.** The neuron index `idx` is
scored on `linear_out`'s **input** columns (9216 neurons). But `linear_in` outputs `2·9216`
(`[gate | value]`), so you must drop `idx` **and** `idx + ff_inner` from `linear_in`'s output:
```python
ff_inner = target_layer_in.out_features // 2            # 9216
gate_value_idx = idx.tolist() + [j + ff_inner for j in idx.tolist()]
tp.prune_linear_in_channels(ff.linear_out, idx.tolist())     # shrink down-proj input
tp.prune_linear_out_channels(ff.linear_in, gate_value_idx)   # shrink up-proj output (both halves)
```
*Why:* SwiGLU multiplies the gate half by the value half elementwise; neuron `j` lives at output rows
`j` (gate) and `j+9216` (value) of `linear_in`. Dropping only one half corrupts the activation.

**(c) Structured single‑stream fused blocks (B7, Phase 3 — advanced).** There is **no partner layer**;
both the scoring and the surgery happen inside `attn.to_qkv_mlp_proj` `[27648,3072]` and
`attn.to_out` `[3072,12288]`. Layout you must respect:

```
to_qkv_mlp_proj output (27648) = [ q:3072 | k:3072 | v:3072 | mlp_gate:9216 | mlp_value:9216 ]
to_out          input  (12288) = [ attn:3072 | mlp:9216 ]
```
- **Prune MHA head h (head_dim=128):** remove output rows of `to_qkv_mlp_proj` at
  `{h·128 + d}`, `{3072 + h·128 + d}`, `{6144 + h·128 + d}` for `d∈[0,128)` (q,k,v); and input cols of
  `to_out` at `{h·128 + d}` (the attn region). Then update **`attn.heads`, `attn.inner_dim`** (the
  processor splits by `3·attn.inner_dim`).
- **Prune MLP neuron j (∈[0,9216)):** remove `to_qkv_mlp_proj` output rows `{9216 + j}` and
  `{9216 + 9216 + j}` (gate,value); and `to_out` input col `{3072 + j}` (mlp region). Then update
  **`attn.mlp_hidden_dim`** (used in the processor split).
- **Scoring:** build the Hessian on `to_out`'s input (12288); score the attn region grouped per head
  (Eq. 7, single ranking — **no RRF needed**, single output projection) and the mlp region per neuron
  (Eq. 6). Then physically remove with explicit `tp.prune_linear_*_channels(... index lists ...)`.
- **Sync attributes** after surgery: `attn.heads`, `attn.inner_dim = heads*head_dim`,
  `attn.mlp_hidden_dim`, so `Flux2ParallelSelfAttnProcessor`'s `torch.split([3*inner_dim,
  mlp_hidden_dim*mlp_mult_factor])` stays correct. This is the crux of P3 — get the split sizes wrong
  and you get a runtime shape error.

*Recommendation:* implement P3 as a **new** class `OBS_Diff_Structured_FusedSingle` rather than bending
the joint‑attn class; the geometry is different enough that reuse hurts clarity.

### 4.4 `lib/dataloader.py`
No structural change. Either keep GCC3M (download the tsv + run `data/gcc3m_preprocessing.py`) or point
it at any prompt list (a `.txt`/`.csv` of ~100–200 captions). The prompts just need to be representative.

---

## 5. Risks & mitigations

| Risk | Cause | Mitigation |
|---|---|---|
| **Only ⅔ of model effectively pruned / no speedup** | forgot single blocks (B2/B4) | prune `scope="both"`; verify with `check_sparsity` over both lists. |
| **Garbage images after structured FFN prune** | gated‑SwiGLU half mismatch (B7b) | drop `{idx, idx+9216}` together from `linear_in`. |
| **Runtime shape error in single block** | `attn.inner_dim`/`mlp_hidden_dim`/`heads` not synced (B7c) | update all three attributes; assert `to_qkv_mlp_proj.out == 3*inner+2*mlp_hidden`. |
| **`AttributeError: NoneType.shape`** | `check_size` on bias‑free model (B5) | guard `bias is None`. |
| **OOM during structured calibration** | `to_out` Hessian is 12288² fp32 ≈ 600 MB each; many per group | raise `--num_pruned_groups` (paper: quality ~insensitive); free Hessians promptly. |
| **OOM loading** | 4B transformer + Qwen3 text encoder + VAE on one GPU | use ≥48–80 GB GPU; `enable_model_cpu_offload()` for text encoder/VAE during calibration if needed (transformer must stay on GPU while hooked). |
| **diffusers/torch_pruning incompatibility** | repo pins `diffusers==0.33.1`; FLUX.2 needs 0.37.dev | run in the **infer env** (local editable diffusers); only add `torch_pruning` there; do **not** reinstall diffusers from `requirements.txt`. |
| **Pruning the residual stream by mistake** | mis‑targeting | OBS‑Diff only shrinks FFN inner (9216) and attention heads; never touch `inner_dim=3072`, `x_embedder`, `context_embedder`, `proj_out`, modulation, norms. Keep them out of `target_modules`. |
| **Over‑pruning sensitive blocks** | uniform sparsity | exclude block 0 and the last block (and consider the first single block); use per‑block sparsity list (the code already supports `sparsity_ratio[block_idx]`). |
| **Calibration step/weight off‑by‑one** | `timestep_weight` length ≠ `num_inference_steps` | assert `len(timestep_weight) == num_inference_steps`; the FLUX.2 pipeline fires the callback once per step (verified). |
| **bf16 Cholesky instability** | bf16 has low precision | the engine already casts `W`/`H` to float32 for the math and back to bf16 at the end — keep that; keep `percdamp≥0.01`. |

---

## 6. Recommended experimental settings (calibration)

Anchor to the model's deployment config (`infer_klein_base.py`: 1024², 50 steps, guidance 4.0, bf16):

| Setting | Recommended | Rationale |
|---|---|---|
| Calibration prompts (`--num_samples`) | **100** (sweep 50/100/200) | paper's knee of the curve (Fig. 3). |
| Calibration steps (`--num_inference_steps`) | **28** (try 50) | enough to capture the trajectory; paper shows robustness to step mismatch (Tables 12). |
| `guidance_scale` | **4.0** | match Klein inference; keep CFG on for representative activations. |
| Resolution | **512×512** (optionally 1024) | 4× cheaper; paper shows OOD/resolution robustness. Try 1024 for the final model. |
| `timestep_weight_strategy` | **log_decrease**, `min 0.8 / max 1.2` | best in ablation (Table 6). |
| `num_pruned_groups` | **4** (↑ if OOM) | memory↔time; quality insensitive (Table 7). |
| `percdamp` | **0.01** | default stability. |
| `batch_size` | as VRAM allows (1–4) | throughput only. |
| Block exclusion | exclude double block 0 and last single block (and consider first single block) for structured | first/last most sensitive (paper). |

---

## 7. The experiment list (roadmap to a pruned model)

> Metrics for every run: ImageReward + CLIP score + FID on a held‑out prompt set (e.g. COCO‑5K or a
> 1K subset for fast iteration), plus a fixed‑seed qualitative grid (same prompts across sparsities).
> Always compare against the dense baseline.

**E0 — Plumbing validation (no pruning).** `--sparsity_ratio 0`, scope=both: confirm the adapted code
loads FLUX.2, runs calibration sweeps, hooks fire (log Hessian shapes), `check_sparsity` reports 0%,
and a demo image matches the dense `infer_klein_base.py` output. *Gate before any real pruning.*

**E1 — Unstructured sparsity sweep (P1).** scope=both, `unstructured`,
`sparsity_ratio ∈ {0.2, 0.3, 0.4, 0.5}`. Find the quality knee. Deliverable: the first usable pruned
checkpoint (export per doc 05; runs as‑is per doc 06).

**E2 — N:M semi‑structured (P1).** scope=both, `2:4` (`sparsity_ratio=0.5`); optionally `4:8`. Exclude
block 0 / last block (mirror the paper's "3rd–25th blocks" idea). Deliverable: hardware‑accelerable
checkpoint (2:4 tensor cores).

**E3 — Structured, double‑stream only (P2).** `structured`, double blocks 1..4 (exclude block 0),
`sparsity ∈ {0.10, 0.15, 0.20}`. Validates the head_dim=128 + gated‑FFN fixes. Deliverable: a
genuinely smaller/faster set of double blocks.

**E4 — Structured, single‑stream fused (P3, advanced).** Single blocks (exclude last, maybe first),
`sparsity ∈ {0.10, 0.15, 0.20}`. Highest payoff (single blocks are ⅔ of params) but needs the
fused‑layout pruner. Deliverable: the real‑speedup model.

**E5 — Ablations / tuning.** (a) timestep strategy: `uniform` vs `log_decrease` at one sparsity;
(b) `num_samples` 50/100/200; (c) `num_pruned_groups` 1/4/10 (cost only); (d) calibration resolution
512 vs 1024; (e) **per‑block non‑uniform** sparsity — prune single blocks harder, sensitive double
blocks softer (use the `sparsity_ratio` list feature). Pick the best recipe.

**E6 — Final model.** Apply the winning recipe (likely E1/E2 for a safe ship, or E3+E4 for max speedup),
re‑calibrate at 1024² / 50 steps, export (doc 05), validate in‑pipeline at the deployment config (doc 06),
and benchmark wall‑clock + FLOPs + quality vs dense.

**Optional E7 — light recovery.** OBS‑Diff is training‑free, but the paper notes a pruned model is a
good fine‑tuning checkpoint. If structured quality at the target sparsity is marginal, a short LoRA /
distillation pass can recover it (out of scope for the one‑shot deliverable).

---

Next: [05-export-pruned-model.md](05-export-pruned-model.md) (save back to the original safetensors
format) and [06-inference-pipeline-changes.md](06-inference-pipeline-changes.md) (run the pruned model).
