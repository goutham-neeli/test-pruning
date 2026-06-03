# 02 · How to Run OBS‑Diff (every combination)

This documents the **original** repo as shipped (targets Stable Diffusion 3‑Medium / SD3.5).
For the FLUX.2‑Klein runs, see [04-flux2-klein-adaptation.md](04-flux2-klein-adaptation.md) — but read
this first, because the FLUX.2 command is a superset of these.

Everything runs through one entrypoint: **`main.py`**. The three `scripts/*.sh` files are just
`main.py` invoked with different `--sparsity_type` / `--prune_method` / hyper‑parameters.

---

## 0. Install & prepare data

```bash
cd open_src_repos/OBS-Diff
pip install -r requirements.txt        # datasets, diffusers==0.33.1, torch==2.7.0, torch_pruning==1.6.0, ...
```

Get the two inputs the repo needs:

1. **A model** — SD3‑Medium diffusers folder from HuggingFace
   (`stabilityai/stable-diffusion-3-medium-diffusers`). Its path becomes `--model_path`.
2. **A calibration dataset** — GCC3M (Conceptual Captions). Download
   `Train_GCC-training.tsv` into `data/`, then:
   ```bash
   python data/gcc3m_preprocessing.py
   ```
   This adds a header row (`caption`, `url`) and writes
   `data/Train_GCC-training_with_header.tsv`, which `lib/dataloader.py` reads. Only the **text
   captions** are used (OBS‑Diff calibrates on prompts, not images).

> Calibration only needs prompts because the activations are produced by *running the diffusion model
> itself* on those prompts; no ground‑truth images are required.

---

## 1. The three canonical runs (as shipped)

### Unstructured — `scripts/OBS_Diff_Unstructured.sh`
```bash
python main.py \
    --model_path /your/path/to/model \
    --prune_method OBS-Diff \
    --seed 24432 \
    --sparsity_ratio 0.3 \
    --sparsity_type unstructured \
    --timestep_weight_strategy log_decrease \
    --timestep_min_weight 0.8 --timestep_max_weight 1.2 \
    --dataset gcc3m --num_samples 4 \
    --num_inference_steps 10 --batch_size 4 \
    --height 512 --width 512 --guidance_scale 3.0 \
    --num_pruned_groups 4 \
    --demo_evaluate --demo_dir OBS_Diff_Unstructured_test.png \
    --save_model /your/path/to/save/model
```
(The shipped script uses a tiny `num_samples 4` / `num_inference_steps 10` for a smoke test; the paper
uses **100 prompts / 25 steps** for real results.)

### N:M Semi‑structured — `scripts/OBS_Diff_Semi.sh`
```bash
python main.py \
    --model_path /your/path/to/model \
    --prune_method OBS-Diff \
    --seed 24432 \
    --sparsity_ratio 0.5 \           # MUST be 0.5 for N:M
    --sparsity_type 2:4 \            # or 4:8
    --timestep_weight_strategy log_decrease \
    --timestep_min_weight 0.8 --timestep_max_weight 1.2 \
    --dataset gcc3m --num_samples 100 \
    --num_inference_steps 25 --batch_size 4 \
    --height 512 --width 512 --guidance_scale 7.0 \
    --num_pruned_groups 4 \
    --demo_evaluate --demo_dir OBS_Diff_Semi_test.png \
    --save_model /your/path/to/save/model
```

### Structured — `scripts/OBS_Diff_Structured.sh`
```bash
python main.py \
    --model_path /your/path/to/model \
    --prune_method OBS-Diff-Structured \   # NOTE: different prune_method
    --seed 24432 \
    --sparsity_ratio 0.20 \
    --sparsity_type structured \
    --timestep_weight_strategy log_decrease \
    --timestep_min_weight 0.8 --timestep_max_weight 1.2 \
    --minlayer 0 --maxlayer 23 \           # exclude first/last blocks in practice
    --dataset gcc3m --num_samples 100 \
    --num_inference_steps 25 --batch_size 4 \
    --height 512 --width 512 --guidance_scale 7.0 \
    --num_pruned_groups 4 \
    --save_model /your/path/to/save/model \
    --demo_evaluate --demo_dir OBS_Diff_Structured_test.png
```

---

## 2. The full combination matrix

`main.py` accepts a `--prune_method` × `--sparsity_type` grid. **OBS‑Diff itself** uses these cells:

| Granularity | `--prune_method` | `--sparsity_type` | `--sparsity_ratio` | Notes |
|---|---|---|---|---|
| Unstructured | `OBS-Diff` | `unstructured` | any in (0,1), e.g. `0.3`, `0.5` | finest; shapes unchanged |
| Semi 2:4 | `OBS-Diff` | `2:4` | **must be `0.5`** | hardware‑friendly |
| Semi 4:8 | `OBS-Diff` | `4:8` | **must be `0.5`** | hardware‑friendly |
| Structured | `OBS-Diff-Structured` | `structured` | e.g. `0.15`/`0.20`/`0.25`/`0.30` | heads + FFN neurons; shapes change |

The other `--prune_method` values (`magnitude`, `wanda`, `dsnot`, `magnitude_structured`) are the
**baselines** the paper compares against. ⚠️ In this public snapshot only `OBS-Diff` and
`OBS-Diff-Structured` are wired into `main.py`'s `if args.prune_method == ...` dispatch (see
[03-code-walkthrough.md](03-code-walkthrough.md) §main.py) — the baseline branches are declared as
valid `choices` but not implemented in the released `prune.py`. Treat the two OBS‑Diff methods as the
runnable set.

Key constraint enforced by `main.py`:
```python
if sparsity_type not in ("unstructured", "structured"):
    assert sparsity_ratio == 0.5          # N:M is always 50%
    prune_n, prune_m = map(int, sparsity_type.split(":"))   # "2:4" -> (2,4)
```

---

## 3. Every CLI argument (from `main.py`)

| Argument | Default | Meaning / when to change |
|---|---|---|
| `--model_path` | — | Path to the diffusers model folder (loaded via `StableDiffusion3Pipeline.from_pretrained`). |
| `--seed` | `0` | Seeds numpy + torch; also the generator seed for every calibration denoise (reproducible activations). |
| `--sparsity_ratio` | `0` | Target sparsity. `0` ⇒ skip pruning (just load/eval). Can also be a **per‑block list** (code supports `args.sparsity_ratio[block_idx]`) for non‑uniform sparsity. |
| `--sparsity_type` | — | `unstructured` / `2:4` / `4:8` / `structured`. |
| `--prune_method` | — | `OBS-Diff` (unstructured & N:M) or `OBS-Diff-Structured` (structured). |
| `--save_model` | `None` | If set, saves the pruned transformer to `<dir>/pruned_model.pth` via `torch.save(pipe.transformer)`. See [05-export-pruned-model.md](05-export-pruned-model.md). |
| `--dataset` | `gcc3m` | Calibration dataset name (only `gcc3m` is implemented in `dataloader.py`). |
| `--num_samples` | `50` | Number of calibration **prompts**. Paper: quality rises to ~**100** then plateaus. |
| `--minlayer` / `--maxlayer` | `None` | Restrict pruning to a block index range `[minlayer, maxlayer)`. Defaults to all blocks. For structured, the last block is force‑excluded. |
| `--demo_evaluate` | off | After pruning, generate one 1024×1024 demo image ("A cat holding a sign that says hello world") to eyeball quality. |
| `--demo_dir` | `eval_output.png` | Filename for the demo image (saved under `./eval_output/`). |
| `--num_pruned_groups` | `4` | Number of **Module Packages**. ↑ = less peak memory, more time; quality ~unchanged. |
| `--timestep_weight_strategy` | `uniform` | `uniform`/`linear_increase`/`linear_decrease`/`log_increase`/`log_decrease`. Paper best = **`log_decrease`**. |
| `--timestep_min_weight` | `0.8` | `α_min` in the weighting schedule. |
| `--timestep_max_weight` | `1.2` | `α_max` in the weighting schedule. |
| `--num_inference_steps` | `25` | Denoising steps **`T`** used during calibration. Must equal `len(timestep_weight)`. |
| `--batch_size` | `1` | Calibration prompts per denoise call. |
| `--height` / `--width` | `512` | Calibration image resolution (paper uses 512² for speed). |
| `--guidance_scale` | `7.0` | CFG scale during calibration. |
| `--no_compensate` | off | Ablation: skip the OBS error‑compensation weight update (drops to a pure saliency mask). |
| `--percdamp` | `0.01` | Hessian dampening `λ`: adds `λ·mean(diag(H))` to the diagonal before inversion for numerical stability. |

---

## 4. What actually happens during a run (high level)

```
load model ──► build target_modules list ──► build timestep_weight array
   │
   └─► prune_OBS_Diff(...)  (or prune_OBS_Diff_Structured)
         │
         ├─ collect target (block_idx, module_name) pairs over [minlayer, maxlayer)
         ├─ split them into num_pruned_groups Module Packages
         └─ for each package:
              1. register forward hooks on every layer in the package
              2. run pipe(...) over all calibration prompts for the full T-step denoise
                 (hooks accumulate the Timestep-Aware Hessian per layer)
              3. remove hooks
              4. fasterprune / struct_prune each layer (OBS) at sparsity_ratio
              5. free Hessians, empty CUDA cache
   │
   ├─ check_sparsity (unstructured/semi)  or  check_size (structured)
   ├─ optional demo image
   └─ optional save_model
```

Time/cost anchor from the paper: pruning a **2B** SD3‑Medium takes **< 15 min on one RTX 4090**.
Expect FLUX.2‑Klein‑4B to be a few× that, dominated by the calibration denoising sweeps
(`num_pruned_groups × num_samples × num_inference_steps × (2 if CFG)` forward passes).

---

## 5. Sanity checks the run prints

- **`check_sparsity`** (unstructured/semi): per‑module and aggregate `% zeros` across the target
  modules — verify it ≈ your requested `sparsity_ratio`.
- **`check_size`** (structured): prints each target layer's new `weight.shape` (and bias shape) so you
  can confirm dimensions actually shrank. ⚠️ It reads `.bias.shape`, which assumes biases exist — fine
  for SD3, **crashes on FLUX.2** (bias=False); see doc 04.

Next: [03-code-walkthrough.md](03-code-walkthrough.md) for what each function does internally.
