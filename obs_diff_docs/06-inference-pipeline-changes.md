# 06 · Running the Pruned Model: Inference / Pipeline / Transformer Changes

What you must change in `infer_klein_base.py`, `pipeline_flux2_klein.py`, and
`transformer_flux2.py` to actually **run** a pruned FLUX.2‑Klein model. The answer depends entirely on
the pruning type, and follows directly from doc 05.

**Headline:**
- **Unstructured & 2:4** → **no code changes at all.** Change one path. (Optional kernel work for speed.)
- **Structured** → the **transformer class** needs to build blocks at the pruned dimensions; the
  **pipeline** still needs nothing.

The pipeline `pipeline_flux2_klein.py` is **untouched in every case** — it only calls
`self.transformer(hidden_states, timestep, guidance=None, encoder_hidden_states, txt_ids, img_ids,
joint_attention_kwargs, return_dict=False)` and reads `transformer.config.in_channels`. None of those
change under pruning.

---

## 1. Unstructured & N:M (2:4 / 4:8) — drop‑in, zero code change

The exported model (doc 05 §2) has identical keys/shapes/dtype and an unchanged `config.json`. So:

### `infer_klein_base.py` — only the path changes
```python
import torch
from diffusers import Flux2KleinPipeline

device = "cuda"                # use GPU for a 4B model
dtype  = torch.bfloat16

pipe = Flux2KleinPipeline.from_pretrained(
    "/home/gtm/2026/hf_hub_models/FLUX.2-klein-base-4B-pruned",   # ← pruned folder from doc 05
    torch_dtype=dtype,
).to(device)

image = pipe(
    prompt="A cat holding a sign that says hello world",
    height=1024, width=1024, guidance_scale=4.0, num_inference_steps=50,
    generator=torch.Generator(device=device).manual_seed(0),
).images[0]
image.save("flux-klein-pruned.png")
```
That's it. `from_pretrained` loads the 169‑key safetensors into the standard `Flux2Transformer2DModel`
because the shapes match. The zeros are just zeros in dense weights — **correct output, same speed**.

### (Optional, advanced) make 2:4 actually faster
Eager PyTorch does **not** accelerate a 2:4‑sparse `nn.Linear` automatically — you'd still run a dense
GEMM. To realize the ~1.2–2× from 2:4 tensor cores, convert the pruned weights to PyTorch
**semi‑structured sparse** tensors at load time (cuSPARSELt / CUTLASS backend), e.g.:
```python
from torch.sparse import to_sparse_semi_structured
import torch.nn as nn
torch.backends.cuda.matmul.allow_tf32 = True   # for the sparse path
for m in pipe.transformer.modules():
    if isinstance(m, nn.Linear) and _is_2of4(m.weight):   # weight already satisfies 2:4
        m.weight = nn.Parameter(to_sparse_semi_structured(m.weight), requires_grad=False)
```
Caveats: requires a supported GPU (Ampere+), the weight must *exactly* satisfy the 2:4 pattern per
row‑block, dtype/layout constraints apply, and you should A/B the numerics. This is a perf add‑on, not
needed for correctness. **Unstructured** sparsity has no equivalent dense‑hardware speedup (skip it).

---

## 2. Why the pipeline needs nothing

`Flux2KleinPipeline.__call__` (read in full):
- builds latents/ids, encodes the prompt with Qwen3, computes `mu`/timesteps, then loops calling the
  transformer — all in terms of the transformer's **public forward signature**, which is invariant to
  pruning.
- It already supports `callback_on_step_end` (used during calibration) and reads only
  `transformer.config.in_channels` (128, unchanged) and `transformer.dtype`.

So no edits to `pipeline_flux2_klein.py` for any pruning type. (The same is true of the calibration
runs in doc 04 — they call the *stock* pipeline.)

---

## 3. Structured — transformer class must build pruned dimensions

Structured weights are physically smaller and (usually) **heterogeneous per block** (doc 05 §3). A
vanilla `Flux2Transformer2DModel(**config)` builds every block at the *dense* size, so
`load_state_dict` would hit size mismatches. You need the model to be constructed at the **pruned**
per‑block dimensions *before* loading. Good news from reading `transformer_flux2.py`: **the forward
code already adapts to the layer shapes via runtime attributes**, so you mostly change *construction*,
not *math*:

- **Double‑stream attention** (`Flux2AttnProcessor`): uses `attn.heads` and
  `query.unflatten(-1, (attn.heads, -1))`. With `head_dim=128` fixed and `to_q/k/v` outputs resized to
  `heads·128`, the unflatten yields the right head_dim automatically. RMSNorm `norm_q/k` are on
  `head_dim=128` → unchanged. ⇒ **just set `attn.heads`** to the pruned count.
- **Double‑stream FFN** (`Flux2FeedForward`): `linear_in → SwiGLU(chunk in 2) → linear_out`. Works for
  *any* inner size as long as `linear_in.out_features == 2 · linear_out.in_features`. ⇒ **no forward
  change**, just resized linears.
- **Single‑stream block** (`Flux2ParallelSelfAttnProcessor`): splits the fused output with
  `torch.split(h, [3·attn.inner_dim, attn.mlp_hidden_dim·attn.mlp_mult_factor], dim=-1)` and uses
  `attn.heads`. ⇒ **set `attn.inner_dim`, `attn.mlp_hidden_dim`, `attn.heads`** to the pruned values and
  resize `to_qkv_mlp_proj` / `to_out`.

### 3a. Least‑invasive: a custom loader (no edits to `transformer_flux2.py`)
Build dense from config, **resize each block in‑place** to the sidecar dims, then load:
```python
import json, torch
import torch.nn as nn
from safetensors.torch import load_file
from diffusers import Flux2Transformer2DModel

def load_structured_pruned(model_dir):
    cfg  = json.load(open(f"{model_dir}/transformer/config.json"))
    dims = json.load(open(f"{model_dir}/transformer/prune_dims.json"))
    model = Flux2Transformer2DModel.from_config(cfg)          # dense skeleton
    head_dim = cfg["attention_head_dim"]                      # 128

    def relinear(old, out_f, in_f):                           # new bias-free Linear
        return nn.Linear(in_f, out_f, bias=False).to(old.weight.dtype)

    # --- double-stream blocks ---
    for blk, d in zip(model.transformer_blocks, dims["double"]):
        H, ffi = d["attn_heads"], d["ff_inner"]; ai = H * head_dim
        blk.attn.heads = H; blk.attn.inner_dim = ai
        a = blk.attn
        a.to_q, a.to_k, a.to_v = (relinear(a.to_q, ai, a.to_q.in_features),
                                  relinear(a.to_k, ai, a.to_k.in_features),
                                  relinear(a.to_v, ai, a.to_v.in_features))
        a.add_q_proj, a.add_k_proj, a.add_v_proj = (relinear(a.add_q_proj, ai, a.add_q_proj.in_features),
                                                    relinear(a.add_k_proj, ai, a.add_k_proj.in_features),
                                                    relinear(a.add_v_proj, ai, a.add_v_proj.in_features))
        a.to_out[0]   = relinear(a.to_out[0],   a.to_out[0].out_features, ai)
        a.to_add_out  = relinear(a.to_add_out,  a.to_add_out.out_features, ai)
        blk.ff.linear_in        = relinear(blk.ff.linear_in,        2*ffi, blk.ff.linear_in.in_features)
        blk.ff.linear_out       = relinear(blk.ff.linear_out,       blk.ff.linear_out.out_features, ffi)
        ffci = d["ff_ctx_inner"]
        blk.ff_context.linear_in  = relinear(blk.ff_context.linear_in,  2*ffci, blk.ff_context.linear_in.in_features)
        blk.ff_context.linear_out = relinear(blk.ff_context.linear_out, blk.ff_context.linear_out.out_features, ffci)

    # --- single-stream blocks ---
    for blk, d in zip(model.single_transformer_blocks, dims["single"]):
        H, ai, mlp = d["attn_heads"], d["attn_inner"], d["mlp_hidden"]
        a = blk.attn
        a.heads = H; a.inner_dim = ai; a.mlp_hidden_dim = mlp
        a.to_qkv_mlp_proj = relinear(a.to_qkv_mlp_proj, 3*ai + mlp*a.mlp_mult_factor, a.to_qkv_mlp_proj.in_features)
        a.to_out          = relinear(a.to_out,          a.to_out.out_features, ai + mlp)

    sd = load_file(f"{model_dir}/transformer/diffusion_pytorch_model.safetensors")
    missing, unexpected = model.load_state_dict(sd, strict=True)
    return model
```
Then wire it into inference:
```python
from diffusers import Flux2KleinPipeline
pipe = Flux2KleinPipeline.from_pretrained(model_dir, torch_dtype=torch.bfloat16)
pipe.transformer = load_structured_pruned(model_dir).to("cuda", torch.bfloat16)
pipe.to("cuda")
# ... pipe(prompt=..., height=1024, width=1024, guidance_scale=4.0, num_inference_steps=50) ...
```
*Why this is enough:* the resized linears + updated attributes make every shape the processors read
internally consistent; the forward math is unchanged. (`from_config` then resize wastes some transient
memory by allocating dense first — fine on an 80 GB box; for tight memory, build on `meta` device and
materialize.)

### 3b. Cleaner but invasive: parameterize the block `__init__`
Add optional per‑block overrides to `Flux2TransformerBlock` / `Flux2SingleTransformerBlock` /
`Flux2Attention` / `Flux2ParallelSelfAttention` (e.g. `heads_override`, `ff_inner_override`,
`mlp_hidden_override`) and have `Flux2Transformer2DModel.__init__` read a `block_dims` config list. This
makes `from_pretrained` work directly (no custom loader) but **edits `transformer_flux2.py`** and the
config schema. Prefer 3a unless you're upstreaming.

### 3c. What you do **not** touch even for structured
- `pipeline_flux2_klein.py` — unchanged.
- The forward methods / processors in `transformer_flux2.py` — unchanged (they read attributes/shapes).
- `norm_q/k/added_q/added_k` (RMSNorm on head_dim=128) — unchanged.
- The residual stream width `inner_dim=3072`, `x_embedder`, `context_embedder`, `proj_out`,
  modulation, `norm_out` — never pruned, never resized.

---

## 4. Summary table

| Pruning type | `infer_klein_base.py` | `pipeline_flux2_klein.py` | `transformer_flux2.py` | Notes |
|---|---|---|---|---|
| Unstructured | change path only | none | none | correct; no speedup (dense GEMM over zeros). |
| 2:4 / 4:8 | change path (+ optional sparse convert) | none | none (optional sparse wrap) | speedup only with semi‑structured kernels. |
| Structured | use custom loader (3a) or rely on 3b | none | **3a:** none / **3b:** parameterize blocks | shapes shrink → real dense speedup. |

---

## 5. End‑to‑end validation checklist

1. **Loads:** the chosen path instantiates the pipeline without size‑mismatch errors.
2. **Shapes (structured):** `print(pipe.transformer.transformer_blocks[i].attn.heads)` and the fused
   single‑block `attn.inner_dim/mlp_hidden_dim` match `prune_dims.json`.
3. **Sparsity (unstructured/2:4):** run `check_sparsity` (doc 03 §B.2) over both block lists ≈ target.
4. **Numerics:** generate the canonical prompt at the **deployment config** (1024², 50 steps, guidance
   4.0, bf16, fixed seed) and compare to the dense baseline image side‑by‑side.
5. **Speed/size (structured):** measure latency vs dense and confirm `#params`/file size dropped
   (mirrors the paper's TFLOPs/Params reporting).
6. **Robustness:** sanity‑check a few CFG scales / step counts (paper shows pruned models generalize;
   doc on robustness in the appendix).

This closes the loop: **calibrate & prune (04) → export (05) → run (06).**
