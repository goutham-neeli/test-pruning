# 03 · Code Walkthrough (every section, what & why)

File map of `open_src_repos/OBS-Diff/`:

```
main.py                      ← entrypoint: arg parsing, model load, dispatch, eval, save
lib/
  prune.py                   ← orchestration: module discovery, packaging, hooks, the calibration loop
  OBS_Diff.py                ← the OBS engine for UNSTRUCTURED & N:M (fasterprune)
  OBS_Diff_Structured.py     ← the OBS engine for STRUCTURED (FFN neurons + MHA heads, w/ RRF)
  dataloader.py              ← reads GCC3M captions as calibration prompts
data/gcc3m_preprocessing.py  ← one-time: add header to the raw GCC3M tsv
scripts/*.sh                 ← thin wrappers over main.py (see doc 02)
```

The data flow is: **`main.py` → `prune.py` (hooks + loop) → `OBS_Diff*.py` (the math)**.

---

## A. `main.py` — entrypoint

### A.1 Argument parsing (lines ~9–35)
Declares every CLI flag (full table in [02-how-to-run.md](02-how-to-run.md)). Notable choices:
`--sparsity_type ∈ {unstructured, 4:8, 2:4, structured}`,
`--prune_method ∈ {magnitude, wanda, OBS-Diff, OBS-Diff-Structured, dsnot, magnitude_structured}`.

### A.2 Seeds + N:M parsing (lines 38–45)
```python
np.random.seed(args.seed); torch.random.manual_seed(args.seed)
prune_n, prune_m = 0, 0
if sparsity_type not in ("unstructured","structured"):
    assert sparsity_ratio == 0.5
    prune_n, prune_m = map(int, sparsity_type.split(":"))   # "2:4" → (2,4)
```
**Why:** reproducibility, and converting the `"N:M"` string into the two integers the OBS engine wants.
`prune_n=prune_m=0` is the sentinel for "not N:M" (i.e. unstructured/structured).

### A.3 Model load (lines 50–55)
```python
pipe = StableDiffusion3Pipeline.from_pretrained(model_path, torch_dtype=torch.float16).to("cuda")
pipe.transformer.eval()
```
**Why:** OBS‑Diff prunes the **transformer (MMDiT)** inside the pipeline. The pipeline is needed
whole because calibration *runs the real denoiser* to get activations. `eval()` disables dropout etc.
**This is the single most SD3‑specific line** — FLUX.2 needs `Flux2KleinPipeline` (doc 04).

### A.4 minlayer/maxlayer normalization (lines 57–74)
Clamps the requested block range into `[0, transformer.config.num_layers]`. For **structured**, it
additionally forces `maxlayer = num_layers - 1`:
```python
if sparsity_type == "structured" and maxlayer == num_layers:
    maxlayer = num_layers - 1     # never structurally prune the LAST block
```
**Why:** the first/last transformer blocks are the most sensitive; the paper excludes them from
structured pruning ("first and last transformer blocks were excluded"). Note it only auto‑excludes
the *last*; excluding the *first* is done by passing `--minlayer 1` (or the scripts' explicit range).
⚠️ `config.num_layers` exists on SD3; on FLUX.2 it = 5 (double‑stream only) and there's a separate
`num_single_layers` — a core adaptation point (doc 04).

### A.5 `target_modules` lists (lines 78–99)
The set of linear‑layer suffixes OBS‑Diff will prune. Two variants:

```python
# unstructured / N:M  → prune ALL 12 linears in each MMDiT block
target_modules = [
  "ff.net.2", "ff_context.net.2", "ff_context.net.0.proj", "ff.net.0.proj",
  "attn.to_q","attn.to_k","attn.to_v","attn.to_out.0",
  "attn.add_k_proj","attn.add_q_proj","attn.add_v_proj","attn.to_add_out",
]
# structured → only the OUTPUT projections (their input dim is what we shrink)
if sparsity_type == "structured":
    target_modules = ["ff.net.2", "ff_context.net.2", "attn.to_out.0"]
```
**Why structured targets only the 3 output projections:** structured pruning removes **input
columns** of these layers (= neurons / heads), and the *matching* output channels of the partner
layers (`ff.net.0.proj`, `to_q/k/v`, etc.) are shrunk automatically by `torch_pruning` afterward (see
`prune.py §structured`). So you only need to *score* the output projections. **These names are pure
SD3 naming** and must be rewritten for FLUX.2 (`ff.linear_out` etc.).

### A.6 Building `timestep_weight` (lines 101–143)
For both OBS‑Diff methods, it constructs the length‑`T` weight array from
`--timestep_weight_strategy`:
```python
linear_space = np.arange(0, num_inference_steps)
# log_increase:
tw = α_min + (α_max-α_min)/ln(T) * np.log(1 + linear_space)
# log_decrease = same curve, reversed:
tw = tw[::-1]
```
This is paper Eq. 4. `uniform` → all ones; `linear_*` → `np.linspace`. Then it calls
`prune_OBS_Diff(...)` or `prune_OBS_Diff_Structured(...)` passing this array. **Why precompute here:**
the schedule depends only on `T` and the two endpoints, so it's built once and indexed per step inside
the hook.

### A.7 Post‑prune checks, demo, save (lines 145–173)
- `check_sparsity` (non‑structured) / `check_size` (structured) — verify the result.
- `--demo_evaluate` → one 1024² image to eyeball.
- `--save_model` → `torch.save(pipe.transformer, ".../pruned_model.pth")` — pickles the **whole
  module object** (not a state_dict, not safetensors). See [05-export-pruned-model.md](05-export-pruned-model.md)
  for why that's not the format you ultimately want.

---

## B. `lib/prune.py` — orchestration (the heart of the data collection)

### B.1 `get_module_by_name` / `find_layers` (lines 14–28)
```python
find_layers(module, layers=[nn.Linear], name='')  # recursive: returns {dotted_name: module}
```
Recursively walks a block and returns every `nn.Linear` keyed by its dotted path
(e.g. `"attn.to_q"`). **Why:** lets the orchestrator turn a name like `"attn.to_q"` into the live
`nn.Linear` object to hook & prune. `get_module_by_name` is the inverse (resolve a dotted name).

### B.2 `check_sparsity` (lines 30–83)
Iterates all linears, keeps those whose name **ends with** a target suffix, and reports per‑layer and
aggregate `% == 0`. Pure reporting; returns the aggregate. **Why "endswith":** target names are
suffixes (`attn.to_q`) but live names are fully qualified (`...block.3.attn.to_q`).

### B.3 `check_size` (lines 85–142)
Structured‑pruning report: prints each target layer's `weight.shape` **and `bias.shape`**. It also
*expands* the target list to include the partner layers (so you see q/k/v and ff.net.0.proj shrink
too):
```python
if "attn.to_out.0" in target_names:
    target_names += ["attn.to_add_out","attn.to_q","attn.to_k","attn.to_v",
                     "attn.add_k_proj","attn.add_q_proj","attn.add_v_proj"]
```
⚠️ **`individual_sparsities_bias[name] = layer_module.bias.shape`** assumes every target has a bias.
**FLUX.2 has `bias=False` ⇒ `layer.bias is None` ⇒ `.shape` raises `AttributeError`.** Must guard
this for FLUX.2 (doc 04).

### B.4 `group_modules_with_parallelism` (lines 145–200) — Module Packages
Turns the flat list of `(block_idx, module_name)` pairs into `num_groups` **Module Packages**, while
keeping "Basic Units" (mutually‑independent layers) intact:
```python
parallel_sets_rules = [
  {to_q,to_k,to_v,add_k_proj,add_q_proj,add_v_proj},  # QKV unit
  {to_out.0, to_add_out},                              # attn-out unit
  {ff_context.net.0.proj, ff.net.0.proj},              # FFN up unit
  {ff.net.2, ff_context.net.2},                        # FFN down unit
]
```
Algorithm: per block, group any present members of each rule into one "parallel unit"; leftover
modules become singleton units. Then chunk the list of units into `num_groups` roughly equal groups
(with `remainder` spread over the first groups). **Why:** this is the paper's §4.2 — units inside a
package can be calibrated together (independent inputs), and packages are processed sequentially. The
`# 排序以保证确定性` comment ("sort to guarantee determinism") ensures a stable order. The `parallel_sets_rules`
names are SD3‑specific.

### B.5 The hook factories (lines 202–246) — where the Hessian gets fed
```python
def create_hook_fn(block_idx, layer_name, pruner_dict, timestep_weight):
    def hook_fn(module, input, output):
        step = step_info["current"]                 # which denoising step we're on
        pruner = pruner_dict[(block_idx, layer_name)]
        input_data = input[0].data
        current_weight = timestep_weight[step]       # α_t
        num_samples = input_data.shape[0]
        W_new = current_weight * num_samples         # effective sample count this call
        input_data = input_data * np.sqrt(current_weight)   # √α_t scaling
        pruner.add_batch(input_data, output.data, W_new)
    return hook_fn
```
This is a **forward hook**: every time the layer runs (i.e. every denoising step, ×2 if CFG), it grabs
the layer's input activation, scales it by `√α_t`, and hands it to that layer's pruner to fold into the
Hessian. `step_info["current"]` is a module‑level mutable dict updated by the pipeline callback (B.6).
**Why `√α_t` on the input:** the Hessian is `X·Xᵀ`, so scaling `X` by `√α_t` injects the factor `α_t`
into `H` — exactly paper Eq. 5.

`create_hook_fn_Joint_Attn` is the structured‑attention variant: `to_out.0` and `to_add_out` share one
joint pruner object, so the hook routes both layers' activations into the same
`OBS_Diff_Structured_Joint_Attn` (passing `layer_name` so it knows which Hessian to update).

### B.6 `step_info` + `callback_on_step_end` (lines 248–252)
```python
step_info = {"current": 0}
def callback_on_step_end(pipeline, step, timestep, callback_kwargs):
    step_info["current"] += 1
    return callback_kwargs
```
A tiny global step counter, incremented after each denoising step by the diffusers pipeline's
`callback_on_step_end` hook. **Why a global dict:** the forward hooks need to know "what timestep are
we at?" to pick `α_t`, but they can't see the pipeline's loop variable — so the pipeline callback
publishes it here. ⚠️ This relies on the pipeline **supporting `callback_on_step_end`** — `Flux2KleinPipeline`
does (verified, doc 04/06), and it fires **once per denoising step** even though the transformer is
called twice (cond+uncond) under CFG. So within a step both forward passes read the same `α_t`. Good.

### B.7 `prune_OBS_Diff` (lines 254–334) — unstructured/semi driver
```python
@torch.no_grad()
def prune_OBS_Diff(args, pipe, target_modules, dev, prune_n, prune_m, timestep_weight):
    dataloader = get_loaders(args.dataset, num_samples=args.num_samples)   # list of prompts
    blocks = pipe.transformer.transformer_blocks                           # ← SD3: ONE list
    # 1. collect target (block_idx, name) pairs over [minlayer, maxlayer)
    # 2. modules_groups = group_modules_with_parallelism(..., num_pruned_groups)
    for group_modules in modules_groups:
        # 3. instantiate one OBS_Diff pruner per layer + register its hook
        for (block_idx, name) in group_modules:
            module = find_layers(blocks[block_idx])[name]
            pruner_dict[(block_idx,name)] = OBS_Diff(module, args)
            hooks.append(module.register_forward_hook(create_hook_fn(...)))
        # 4. CALIBRATE: run the full T-step denoise over all prompts
        for i in range(num_batches):
            step_info["current"] = 0
            pipe(prompt=prompts, height, width, num_inference_steps,
                 guidance_scale, callback_on_step_end=callback_on_step_end,
                 callback_on_step_end_tensor_inputs=["latents"], generator=...)
        # 5. remove hooks
        # 6. PRUNE each layer with OBS
        for (block_idx, name) in group_modules:
            sparsity = args.sparsity_ratio[block_idx] if isinstance(list) else args.sparsity_ratio
            pruner_dict[(block_idx,name)].fasterprune(sparsity, percdamp, prunen, prunem)
            pruner_dict[(block_idx,name)].free()
        torch.cuda.empty_cache()
```
**Why this shape:** it is exactly the Module‑Package loop from §4.2 — *hook a group → one calibration
sweep → prune the group → next group*. The `sparsity_ratio[block_idx]` line is the hook for **per‑block
sparsity schedules** (pass a list instead of a float). Line 261 `blocks = transformer.transformer_blocks`
is the **single‑block‑list assumption** that FLUX.2 breaks.

### B.8 `prune_OBS_Diff_Structured` (lines 337–471) — structured driver
Same package loop, but the pruner objects and the post‑prune surgery differ:

- **Pruner choice per module (lines 374–389):**
  - `ff.net.2` / `ff_context.net.2` → `OBS_Diff_Structured` (FFN neurons).
  - `attn.to_out.0` → `OBS_Diff_Structured_Joint_Attn(to_out.0, to_add_out, ...)` — a *joint* object
    that also hooks `to_add_out` (two hooks registered) so it can RRF‑fuse the two head rankings.
- **Pruning + physical resize (lines 417–469):** after `struct_prune` returns the indices to drop, it
  uses **`torch_pruning` (`tp`)** to actually shrink the partner layers:
  ```python
  if name == "ff.net.2":                       # FFN: prune inner-dim
      tp.prune_linear_in_channels(ff.net.2, idx)      # shrink down-proj INPUT
      tp.prune_linear_out_channels(ff.net.0.proj, idx)# shrink up-proj OUTPUT
  if name == "attn.to_out.0":                  # MHA: prune whole heads (idx_1 = head columns)
      tp.prune_linear_in_channels(to_out.0, idx_1)
      tp.prune_linear_in_channels(to_add_out, idx_1)
      tp.prune_linear_out_channels(to_q/k/v, idx_1)
      tp.prune_linear_out_channels(add_q/k/v_proj, idx_1)
      block.attn.heads -= len(idx_1)//64       # update the head count!  head_dim=64 hard-coded
  ```
  **Why `headsize=64`** in the `struct_prune(headsize=64)` call: SD3's `attention_head_dim = 64`, so a
  "head" = 64 consecutive channels. ⚠️ **FLUX.2 `attention_head_dim = 128`** → this constant is wrong
  for FLUX.2 (doc 04). And the partner‑layer list is again SD3 naming.

---

## C. `lib/OBS_Diff.py` — OBS engine for unstructured & N:M

### C.1 `__init__` (lines 17–31)
Stores the layer, allocates the Hessian accumulator `H = zeros(columns, columns)` where
`columns = in_features`, and `sum_weight = 0` (running total of `α·samples`). `no_compensate` toggles
the OBS update. TF32 is disabled at import (`allow_tf32 = False`) **for numerical accuracy** of the
Cholesky math.

### C.2 `add_batch` (lines 32–54) — Hessian accumulation (running weighted average)
```python
if Linear: inp = inp.reshape(-1, inp.shape[-1]).t()      # [in_features, tokens]
W_old = self.sum_weight
W_total = W_old + W_new
self.H *= W_old / W_total            # down-weight the old Hessian
self.sum_weight = W_total
norm_factor = sqrt(2 / self.sum_weight)
inp = norm_factor * inp.float()
self.H += inp.matmul(inp.t())        # add this batch's contribution
```
This maintains `H ≈ 2·(Σ α_t X Xᵀ)/(Σ α_t·N)` incrementally, so the Hessian is a properly normalized
**weighted average** no matter how many steps/prompts/CFG passes get fed. The factor `2` is the `H=2XXᵀ`
from the squared‑error 2nd derivative. **Why the running renormalization:** keeps `H` numerically
well‑scaled and lets calibration stream in arbitrarily many batches without overflow.

### C.3 `fasterprune` (lines 55–140) — the SparseGPT-style sweep
This is the core. Step by step:
```python
W = layer.weight.data.float()                      # [rows=out, cols=in]
dead = diag(H)==0; H[dead,dead]=1; W[:,dead]=0      # handle never-activated inputs
damp = percdamp * mean(diag(H)); H[diag,diag] += damp   # dampening (stability)
H = cholesky(H); H = cholesky_inverse(H); H = cholesky(H, upper=True)   # Hinv (upper-tri)
for i1 in range(0, cols, blocksize=128):            # process columns in blocks
    for i in block:
        if prunen==0:    # UNSTRUCTURED: threshold by saliency w²/[Hinv]² over the whole block
            mask = (W1² / diag(Hinv1)²) <= thresh
        else:            # N:M: every prunem columns, mask the prunen lowest-saliency
            mask.scatter_(topk(W²/diag², prunen, largest=False))
        q = w; q[mask]=0; Q1[:,i]=q                  # the pruned column
        err1 = (w - q)/d                             # OBS error for this column
        W1[:, i:] -= err1 ⊗ Hinv1[i, i:]             # COMPENSATE remaining cols in block
    W[:, block] = Q1
    W[:, after_block] -= Err1 @ Hinv[block, after_block]   # COMPENSATE later blocks
layer.weight.data = W.reshape(...).to(orig_dtype)
```
Key points:
- **Saliency** `w² / [H⁻¹]²_qq` is paper Eq. 2 (per weight). For **N:M** the same score is computed
  but the mask is chosen *within each group of `prunem`* (the `i % prunem == 0` branch).
- **Compensation** is the two `-=` lines: after zeroing a column, the surviving columns (first within
  the block, then all later blocks) are updated by the OBS `δw`. `--no_compensate` is **not** honored in
  this unstructured path (it's only used in the structured path), so unstructured always compensates.
- **Blocked Cholesky** (`blocksize=128`) is the SparseGPT efficiency trick (doc 01 §3.3).
- The final cast back to the original dtype (fp16/bf16) preserves the model's storage format.

### C.4 `free` (lines 142–147)
Drops `H` and empties CUDA cache. **Why:** Hessians are `in×in` (3072² floats ≈ 36 MB each in fp32);
freeing between layers caps peak memory.

---

## D. `lib/OBS_Diff_Structured.py` — OBS engine for structured pruning

### D.1 `OBS_Diff_Structured` (FFN neurons) — lines 18–170
`__init__`/`add_batch` mirror C.1/C.2. The action is `struct_prune` (lines 62–162):
```python
target_columns = round(cols//headsize * sparsity) * headsize   # how many cols to drop
while pruned_columns < target_columns:
    Hinv = cholesky_inverse(cholesky(H))
    if headsize>1:  # head-grouped diag (for MHA path)
        ... group the inverse-Hessian diagonal per head ...
    else:           # FFN neurons: per-column
        Hinv_diag = Hinv.diag()
    error = Σ_rows W² / Hinv_diag          # paper Eq. 6: neuron saliency
    error[already_pruned] = inf
    column_sort_idx = error.argsort()      # least-salient first
    cnt = min(...)                          # how many to remove this iteration (block)
    # reorder W & Hinv so the to-be-pruned columns come first, Cholesky, then:
    for i in range(cnt):
        Err1[:,i] = W1[:,i]/Hinv1[i,i]
        if not no_compensate: W1[:, i:] -= Err1[:,i] ⊗ Hinv1[i,i:]    # local update
    W[:, :cnt] = 0
    if not no_compensate: W[:, cnt:end] -= Err1 @ Hinv[:, cnt:end]    # global update
    # zero the pruned rows/cols of H, mark them, continue
return pruned_indices    # the column indices that were zeroed
```
**Why iterative blocks:** instead of one fixed order (unstructured), structured re‑scores after each
chunk because removing a neuron changes the remaining saliencies more coarsely. `no_compensate` **is**
honored here (used in ablation). Returns the **indices to physically delete** — `prune.py` then calls
`torch_pruning` to resize.

### D.2 `reciprocal_rank_fusion` (lines 173–181)
```python
fused[item] += 1/(k + rank + 1)      # summed across the two ranking lists, k=60
```
Implements paper Eq. 8. **Why:** MMDiT shared heads get two rankings (image vs text output path); RRF
merges them into one robust order without needing the two saliency *scales* to match.

### D.3 `OBS_Diff_Structured_Joint_Attn` (MHA heads) — lines 190–409
Holds **two** layers (`to_out` = image out, `to_add_out` = text out) and **two** Hessians
(`H_to_out`, `H_to_add_out`). `add_batch` routes by `layer_name` into the right Hessian.
`struct_prune` (lines 273–401):
```python
while pruned < target:
    Hinv_1, Hinv_2 = inverse Hessians for the two output projections
    head_err_1 = per-head saliency from W1,Hinv_1     # image modality
    head_err_2 = per-head saliency from W2,Hinv_2     # text modality
    fused = reciprocal_rank_fusion([argsort(head_err_1), argsort(head_err_2)])
    sorted_heads = sort by fused score                 # unified head order
    cnt = headsize                                     # drop ONE head (64 cols) per iter
    # reorder, Cholesky, OBS local+global compensation on BOTH W1 and W2
return pruned_indices                                  # head-column indices
```
**Why two Hessians but one ranking:** the same physical heads feed both outputs, so you must drop the
*same* head columns from both `to_out` and `to_add_out` (and from q/k/v) — RRF picks which heads, then
both projections are compensated with their own Hessian. `headsize=64` again encodes SD3's head_dim.

---

## E. `lib/dataloader.py` & `data/gcc3m_preprocessing.py`

- **`gcc3m_preprocessing.py`** — one‑time: reads the raw headerless `Train_GCC-training.tsv`, adds
  columns `['caption','url']`, writes `..._with_header.tsv`. Then self‑tests by printing 5 captions.
- **`dataloader.py`** — `get_loaders('gcc3m', num_samples)` → `get_gcc3m` reads the header'd tsv and
  returns the first `num_samples` **captions** as a Python list of strings. That list is what
  `prune.py` slices into batches and feeds to `pipe(prompt=...)`. **Why captions only:** OBS‑Diff
  calibrates on activations generated by the model itself; it never needs the paired images.

---

## F. End‑to‑end trace (unstructured, 1 group, 2 prompts, T steps, CFG on)

```
main.py: load SD3 pipe, target_modules(12), timestep_weight=log_decrease(T)
prune_OBS_Diff:
  blocks = transformer.transformer_blocks
  targets = [(b,name) for b in [min,max) for name in target_modules]
  groups  = group_modules_with_parallelism(targets, 4)
  for group in groups:
    for (b,name): pruner=OBS_Diff(layer); hook=layer.register_forward_hook(...)
    for prompt_batch:
       step_info.current = 0
       pipe(prompt=batch, ..., callback_on_step_end=callback)   # runs T steps
         each step:  transformer(cond) → hooks fire → add_batch(α_t·X)     # CFG pass 1
                     transformer(uncond)→ hooks fire → add_batch(α_t·X)    # CFG pass 2
                     callback → step_info.current += 1
    remove hooks
    for (b,name): pruner.fasterprune(sparsity, percdamp, 0,0); pruner.free()
check_sparsity → ~sparsity%
save_model → torch.save(pipe.transformer)
```

Now you have the full mechanical picture. Continue to
[04-flux2-klein-adaptation.md](04-flux2-klein-adaptation.md) to see exactly which of these pieces must
change for FLUX.2‑Klein and why.
