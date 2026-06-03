# OBS‑Diff → FLUX.2‑Klein Pruning: Documentation Set

This folder is a complete study + engineering guide for the **OBS‑Diff** one‑shot
diffusion‑model pruning method (ICLR 2026) and a concrete plan to apply it to the
**FLUX.2‑Klein‑base‑4B** transformer.

It was produced by reading, end‑to‑end:

- **Paper:** `papers/OBS-DIFF - ACCURATE PRUNING FOR DIFFUSION -  split.pdf` (15 pages, arXiv:2510.06751)
- **Repo:** `open_src_repos/OBS-Diff/` (`main.py`, `lib/prune.py`, `lib/OBS_Diff.py`, `lib/OBS_Diff_Structured.py`, `lib/dataloader.py`, `data/gcc3m_preprocessing.py`, `scripts/*.sh`)
- **Target model:** `hf_hub_models/FLUX.2-klein-base-4B/` (config + safetensors header inspected)
- **Target code:** `diffusers/src/diffusers/models/transformers/transformer_flux2.py`, `.../pipelines/flux2/pipeline_flux2_klein.py`, `infer_klein_base.py`

---

## How to read these docs

| File | What it answers | Read when |
|------|-----------------|-----------|
| [01-pruning-concepts.md](01-pruning-concepts.md) | **What** unstructured / N:M semi‑structured / structured pruning are, and the math behind OBS, the timestep‑aware Hessian, module packages, and joint‑attention RRF. | First — builds vocabulary used everywhere else. |
| [02-how-to-run.md](02-how-to-run.md) | **How to run** every combination (the 3 scripts), every CLI argument, the data‑prep step, and a full matrix of `sparsity_type` × `prune_method`. | When you want to actually launch the original SD3 pipeline. |
| [03-code-walkthrough.md](03-code-walkthrough.md) | **Why each code section exists** and what it does — line‑by‑line over `main.py`, `prune.py`, `OBS_Diff.py`, `OBS_Diff_Structured.py`, dataloader, preprocessing. | When you need to modify the code or debug it. |
| [04-flux2-klein-adaptation.md](04-flux2-klein-adaptation.md) | The **architecture diff** (SD3‑MMDiT vs FLUX.2‑Klein), **every code change** needed, **why** each change is needed, the **risks**, and the **recommended experiment plan** (settings + the list of runs). | The core deliverable for the FLUX.2 goal. |
| [05-export-pruned-model.md](05-export-pruned-model.md) | How to save the pruned transformer **back into the original `diffusion_pytorch_model.safetensors` format** (169‑key state dict) for each pruning type, with the config.json implications. | After a pruning run, to produce a loadable artifact. |
| [06-inference-pipeline-changes.md](06-inference-pipeline-changes.md) | The **changes to the pipeline / transformer class / inference script** needed to actually run the pruned model, per pruning type. | To validate the pruned model end‑to‑end. |

---

## TL;DR of the key findings (so the rest has context)

1. **OBS‑Diff = SparseGPT/SlimGPT‑style layer‑wise OBS pruning, re‑derived for diffusion.**
   Three new ingredients on top of classic OBS:
   - **Timestep‑Aware Hessian** — accumulate the Hessian `H = 2·Σ_t α_t·E[XₜXₜᵀ]` across *all* denoising steps, weighting early steps more (`log_decrease`).
   - **Module Packages** — group target layers and calibrate a whole group with one denoising sweep (amortizes the cost of running a multi‑step trajectory per layer).
   - **Joint‑Attention RRF** — for MMDiT shared heads feeding two modality‑specific output projections, fuse the two head rankings with Reciprocal Rank Fusion.
   It is **training‑free and one‑shot** (no fine‑tuning).

2. **The repo is hard‑wired for the SD3/SD3.5 MMDiT block layout.** It assumes:
   - a single block list `transformer.transformer_blocks`,
   - SD3 module names (`ff.net.0.proj`, `ff.net.2`, `attn.to_q/k/v`, `attn.to_out.0`, `attn.add_*_proj`, `attn.to_add_out`),
   - a non‑gated FFN (so `ff.net.0.proj` out‑dim == `ff.net.2` in‑dim),
   - `StableDiffusion3Pipeline`,
   - linear layers **with bias**.

3. **FLUX.2‑Klein‑base‑4B breaks every one of those assumptions.** From its real config
   (`num_attention_heads=24`, `attention_head_dim=128` ⇒ `inner_dim=3072`, `num_layers=5`,
   `num_single_layers=20`, `mlp_ratio=3.0`, `joint_attention_dim=7680`, `guidance_embeds=false`, **all `bias=False`**):
   - **Two** block lists: `transformer_blocks` (5 dual‑stream) **and** `single_transformer_blocks` (20 single‑stream). The 20 single blocks hold ~60% of the parameters, so ignoring them (as the stock code does) prunes almost nothing useful.
   - **Gated SwiGLU FFN** named `ff.linear_in` / `ff.linear_out` (not `ff.net.0.proj`/`ff.net.2`). `linear_in` outputs `2·inner` (gate+value).
   - **Single blocks fuse** QKV+MLP‑in into one `attn.to_qkv_mlp_proj` and attn‑out+MLP‑out into one `attn.to_out` — a "parallel" (ViT‑22B style) block.
   - `Flux2KleinPipeline` instead of `StableDiffusion3Pipeline`; CFG is run as **two separate forward passes per step** (so activation hooks fire twice per denoising step).
   - **No biases** anywhere → the stock `check_size()` (which reads `.bias.shape`) will crash.

4. **Difficulty by pruning type on FLUX.2:**
   - *Unstructured & N:M semi‑structured* → **straightforward**: only weight *values* change, tensor *shapes* stay identical, so export + inference are trivial. This is the recommended first milestone.
   - *Structured* → **invasive**: shapes change, the fused single‑block layers and gated FFN need bespoke index bookkeeping, and a per‑block‑heterogeneous result cannot be expressed by the stock uniform `config.json` without model‑code changes.

See [04-flux2-klein-adaptation.md](04-flux2-klein-adaptation.md) for the full plan.

> **Environment note.** The OBS‑Diff repo pins `diffusers==0.33.1`, but FLUX.2 requires the
> local dev checkout at `mmdit_pruning/diffusers` (`0.37.0.dev0`, which is where
> `Flux2KleinPipeline` and `Flux2Transformer2DModel` live). Run the adapted pruning inside the
> **same environment that `infer_klein_base.py` uses** (local editable diffusers + `torch_pruning`
> for the structured path). Do not `pip install -r requirements.txt` over that env.
