# 05 · Exporting the Pruned Model in the Original Safetensors Format

**Goal:** produce a `diffusion_pytorch_model.safetensors` (+ `config.json`) that matches the layout of
the original
`hf_hub_models/FLUX.2-klein-base-4B/transformer/diffusion_pytorch_model.safetensors`, so the pruned
transformer can be dropped back into the Klein folder and loaded by `Flux2Transformer2DModel`.

The original artifact (verified from its header):
- **169 tensors**, all **BF16**, metadata `{"format": "pt"}`, single file (~7.7 GB).
- Keys like `transformer_blocks.{0..4}.attn.to_q.weight`,
  `transformer_blocks.{0..4}.ff.linear_in.weight`, `single_transformer_blocks.{0..19}.attn.to_qkv_mlp_proj.weight`,
  `single_transformer_blocks.{0..19}.attn.to_out.weight`, plus top‑level
  `x_embedder.weight`, `context_embedder.weight`, `proj_out.weight`, `norm_out.linear.weight`, the three
  `*_modulation.linear.weight`, `time_guidance_embed.*`, and the RMSNorm `norm_q/k/added_q/added_k.weight`.
- **No bias tensors** (all `bias=False`).

---

## 1. Why **not** use the stock save path

`main.py` does:
```python
torch.save(pipe.transformer, args.save_model + "/pruned_model.pth")
```
This **pickles the live `nn.Module` object**, not a state dict. Problems:
- It is *not* the safetensors format; the Klein folder can't load it.
- It embeds the exact `diffusers` class path → brittle across diffusers versions / machines.
- It can't be consumed by `from_pretrained`.

Use a **state‑dict → safetensors** export instead. The recipe depends on the pruning type.

---

## 2. Unstructured & N:M (2:4 / 4:8) — **shapes unchanged** (easy, recommended)

Because only weight *values* change (some set to 0) and **every tensor keeps its original shape and
dtype**, the pruned state dict is key‑for‑key identical to the original. Two equivalent ways:

### 2a. Direct safetensors write (matches the single‑file original exactly)
```python
import shutil
from safetensors.torch import save_file

SRC = "/home/gtm/2026/hf_hub_models/FLUX.2-klein-base-4B"
OUT = "/home/gtm/2026/hf_hub_models/FLUX.2-klein-base-4B-pruned"

# 1. copy the whole model folder (vae, text_encoder, tokenizer, scheduler, model_index.json, config.json)
shutil.copytree(SRC, OUT, dirs_exist_ok=True)

# 2. overwrite ONLY the transformer weights with the pruned ones
sd = pipe.transformer.state_dict()           # 169 keys, BF16, same shapes
sd = {k: v.contiguous().to(torch.bfloat16) for k, v in sd.items()}
save_file(sd, f"{OUT}/transformer/diffusion_pytorch_model.safetensors",
          metadata={"format": "pt"})
# config.json is UNCHANGED for unstructured/2:4 — leave the copied one as-is.
```
*Why this is correct:* unstructured/2:4 do not alter `num_attention_heads`, `mlp_ratio`, etc., so the
copied `config.json` still describes the model exactly. The file ends up the same single‑file shape as
the original.

### 2b. `save_pretrained` (diffusers‑native; may shard)
```python
pipe.transformer.save_pretrained(f"{OUT}/transformer", max_shard_size="20GB", safe_serialization=True)
```
`max_shard_size="20GB"` forces a **single** `diffusion_pytorch_model.safetensors` (default sharding
would split the 7.7 GB into multiple files + an index, which still loads fine but differs from the
original single‑file layout). `save_pretrained` also writes a fresh `config.json` from the model's
config (identical here).

> **Disk size note:** for unstructured/2:4 the on‑disk file is the **same size** as dense — safetensors
> stores zeros explicitly. The win is compute/memory at runtime (with sparse kernels for 2:4), not file
> size. To verify the zeros survived the round‑trip, reload and run `check_sparsity` (doc 03 §B.2).

### Validation (any export)
```python
import json, struct
def header(p):
    with open(p,"rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))
h_old = header(f"{SRC}/transformer/diffusion_pytorch_model.safetensors")
h_new = header(f"{OUT}/transformer/diffusion_pytorch_model.safetensors")
ko = {k for k in h_old if k != "__metadata__"}; kn = {k for k in h_new if k != "__metadata__"}
assert ko == kn, ("key mismatch", ko ^ kn)
for k in ko:
    assert h_old[k]["shape"] == h_new[k]["shape"], (k, h_old[k]["shape"], h_new[k]["shape"])
    assert h_old[k]["dtype"] == h_new[k]["dtype"], (k, h_old[k]["dtype"], h_new[k]["dtype"])
print("OK: 169 keys, shapes & dtypes match the original")
```
For unstructured/2:4 this **passes unchanged** → the pruned model is a true drop‑in (doc 06 §1).

---

## 3. Structured — **shapes change** (needs config/model changes)

Structured pruning physically shrinks tensors, so the exported state dict will **not** match the
original shapes, and the stock uniform `config.json` can no longer describe the model. Three realities:

1. **Per‑tensor shapes differ.** e.g. a double block that lost `n_h` heads has
   `attn.to_q.weight: [3072 − 128·n_h, 3072]`, `attn.to_out.0.weight: [3072, 3072 − 128·n_h]`; a pruned
   FFN has `ff.linear_in: [2·(9216−m), 3072]`, `ff.linear_out: [3072, 9216−m]`.
2. **The config is global, the pruning may be per‑block.** `config.json` has single
   `num_attention_heads`, `mlp_ratio` values shared by *all* blocks (double and single). If different
   blocks keep different head/neuron counts (very likely — sensitivity varies, and you'll exclude block
   0 / last block), **no stock uniform config can represent it.**
3. **FFN inner dim is derived, not stored.** The model computes `ff_inner = int(dim*mlp_ratio)`. After
   neuron pruning, `ff_inner` is arbitrary and no longer `dim*mlp_ratio`.

Therefore structured export requires **model‑code changes** (see [06-inference-pipeline-changes.md](06-inference-pipeline-changes.md) §3)
so the model can be *built with the pruned dimensions* before `load_state_dict`. Recommended format:

### 3a. Save resized weights + a dims sidecar
```python
from safetensors.torch import save_file
import json

sd = {k: v.contiguous().to(torch.bfloat16) for k, v in pipe.transformer.state_dict().items()}
save_file(sd, f"{OUT}/transformer/diffusion_pytorch_model.safetensors", metadata={"format": "pt"})

# Record the per-block pruned dimensions so the (modified) model class can rebuild exact shapes:
prune_dims = {
    "double": [
        {"attn_heads": blk.attn.heads,
         "ff_inner":   blk.ff.linear_out.in_features,
         "ff_ctx_inner": blk.ff_context.linear_out.in_features}
        for blk in pipe.transformer.transformer_blocks
    ],
    "single": [
        {"attn_heads":  blk.attn.heads,
         "attn_inner":  blk.attn.inner_dim,
         "mlp_hidden":  blk.attn.mlp_hidden_dim}
        for blk in pipe.transformer.single_transformer_blocks
    ],
}
json.dump(prune_dims, open(f"{OUT}/transformer/prune_dims.json", "w"), indent=2)
```

### 3b. Two ways the modified model can consume it (pick one)
- **(Preferred) "build‑then‑load".** A small loader reads `prune_dims.json`, constructs a
  `Flux2Transformer2DModel` whose per‑block layers are resized to match (requires the per‑block‑dims
  support added in doc 06 §3), then `model.load_state_dict(safetensors)`. Keep the *original*
  `config.json` for everything else (head_dim, num_layers, etc. unchanged) plus the sidecar for the
  pruned dims.
- **(Uniform special case) regular config.** *Only* if you prune the **exact same** head/neuron count
  in **every** double block and **every** single block (and don't exclude any block), you can write a
  normal `config.json` with reduced `num_attention_heads` and a custom `mlp_ratio`/`ff_inner`. This is
  rarely what you want (you'll usually exclude block 0 / the last block), so prefer the sidecar route.

> **Do not** try to load structurally‑pruned weights into an unmodified `Flux2Transformer2DModel` — the
> shapes won't match and `load_state_dict` will raise size‑mismatch errors. Structured pruning and the
> model‑code changes in doc 06 §3 are a package deal.

---

## 4. Decision table

| Pruning type | Tensor shapes | config.json | Export | Drop‑in to stock model? |
|---|---|---|---|---|
| Unstructured | unchanged | unchanged | §2a `save_file` (or §2b `save_pretrained`) | **Yes** |
| N:M 2:4 / 4:8 | unchanged | unchanged | §2a / §2b | **Yes** (sparse kernels optional) |
| Structured (uniform, no exclusions) | changed (uniform) | reduced uniform config | §3a + reduced `config.json` | only with doc 06 §3 model edits |
| Structured (per‑block / with exclusions) | changed (heterogeneous) | **cannot** (use sidecar) | §3a + `prune_dims.json` | only with doc 06 §3 model edits |

---

## 5. Practical export helper to add to `main.py`

Replace the stock `torch.save(...)` block with a type‑aware exporter:
```python
def export_pruned(transformer, out_dir, sparsity_type):
    import os, shutil, json, torch
    from safetensors.torch import save_file
    os.makedirs(f"{out_dir}/transformer", exist_ok=True)
    sd = {k: v.contiguous().to(torch.bfloat16) for k, v in transformer.state_dict().items()}
    save_file(sd, f"{out_dir}/transformer/diffusion_pytorch_model.safetensors",
              metadata={"format": "pt"})
    if sparsity_type in ("unstructured", "2:4", "4:8"):
        # shapes unchanged → reuse original config.json (copy it in from SRC)
        pass
    else:  # structured → also dump per-block dims sidecar (section 3a)
        ...
    print(f"exported pruned transformer to {out_dir}/transformer")
```
Keep the rest of the Klein folder (`vae/`, `text_encoder/`, `tokenizer/`, `scheduler/`,
`model_index.json`) by copying from the source so the result is a complete, loadable pipeline folder.

Next: [06-inference-pipeline-changes.md](06-inference-pipeline-changes.md) — what (if anything) the
pipeline / transformer / inference script need so the exported model actually runs.
