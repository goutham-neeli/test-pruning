# Fixes for "loss not going down" + "validation images unchanged"

PPCL recovery distillation of FLUX.2-Klein-base-4B. Model facts (from
`transformer/config.json`): **5 double blocks, 20 single blocks**,
`guidance_embeds=false`, `joint_attention_dim=7680`, `inner_dim = 24*128 = 3072`.
The run used `--double_intervals "[]" --single_intervals "[[6,9]]"` (collapse single
blocks 6..9 → 1 student block; net −3 of 20 single blocks).

## Root cause (why the loss was flat)

**The trainable student blocks were stored in bf16, and the optimizer updated those
bf16 weights directly.** With `lr` in the 1e-5..1e-4 range, the AdamW step
`p -= lr * m/(sqrt(v)+eps)` is *much smaller than the gap between adjacent bf16
values* around a typical weight. Every update therefore rounded straight back to the
same bf16 number — the student literally could not move, so the loss stayed flat and
the validation images never changed.

The original Qwen-Image-Pruning run hid this because it trained under **DeepSpeed
ZeRO**, which keeps fp32 master weights internally even with bf16 compute. The CCMD
port dropped DeepSpeed for plain DDP and kept the student in bf16, losing the fp32
masters.

A second, compounding factor: the trainer called `model.module.distill_forward(...)`
directly, **bypassing the DDP wrapper and accelerate's autocast**. On 4 GPUs that
means student gradients were not synchronised across ranks, and the student ran in raw
bf16 with no autocast.

A third factor for "images look the same": validation rendered **only the EMA weights**
with `ema_decay=0.9999` (~10k-step averaging window), so even real progress was hidden
behind a long lag.

## Changes

### `src/transformer_flux2_pruning.py`
1. **`forward()` override + `_distill_mode` flag.** When `_distill_mode` is set and the
   module is in training mode, calling the model (`self(...)`) dispatches to
   `distill_forward` and returns `(loss, loss_list)`. This lets the trainer call the
   **DDP-wrapped** model so gradients all-reduce across ranks and accelerate's
   mixed-precision autocast is applied. *Why:* calling `.module.distill_forward`
   directly broke multi-GPU grad sync and ran the student without autocast.

### `script/train_distill_flux2_klein.py`
2. **fp32 student master weights** (`build_pruning_transformer`). After `init_distill`,
   the student blocks are cast to **float32** (`.float()`) while the frozen teacher
   stays bf16. *Why:* this is THE fix for the flat loss — fp32 masters accumulate the
   tiny AdamW updates; autocast downcasts to bf16 only for the matmuls.
3. **Training step routes through the DDP model under autocast.** Replaced
   `model = transformer.module; model.distill_forward(...)` with
   `with torch.autocast(...): transformer(...)`. *Why:* correct multi-GPU gradient sync
   + bf16 compute on fp32 masters (and avoids an fp32-weight/bf16-activation dtype error).
4. **`mu` aligned with inference** (`compute_empirical_mu`). Replaced the hand-rolled
   `1 + 0.78*log(megapixels)` (gave mu≈1.04 at 1024) with the pipeline's exact empirical
   formula (gives mu≈2.02 at 1024). *Why:* training now feature-matches the teacher at
   the **same noise levels** the pipeline samples at inference, instead of an
   out-of-distribution timestep curve.
5. **Validation renders raw + EMA** into `validation/step-*/raw/` and `.../ema/`. *Why:*
   `raw/` shows live training progress immediately; `ema/` shows the smoothed weights
   that actually get exported. Previously only EMA was rendered, hiding progress.
6. **Default `learning_rate` 1e-5 → 1e-4** (matches the original Qwen run; now that
   masters are fp32 it actually moves the weights).
7. **Default `ema_decay` 0.9999 → 0.999** (~1k-step window so validation tracks progress
   instead of lagging ~10k steps).

### `script/run_distill_flux2_klein.sh` (new)
Tuned 4×H100 launch: global batch 32 (bs 8 × 4 GPUs), `lr 1e-4` cosine + 1k warmup,
40k steps (~1.8 epochs over 700k), `res 1024`, EMA 0.999, raw+EMA validation at 1024.

## What was already correct (verified, not changed)
- The interval-merge distillation mechanism (teacher-forced `_0` path: each student
  block is fed the teacher's interval-input and matched to the teacher's interval-output)
  faithfully mirrors the original Qwen `distill_forward`.
- `feature_match_loss` (per-token L2-normalise → summed-MSE → mean, teacher detached)
  matches the original direction-only recovery loss.
- The single-stream student runs on the concatenated `[txt, img]` stream with
  `encoder_hidden_states=None`, exactly as the base `Flux2Transformer2DModel.forward`
  does — so the distilled feature target matches the real inference path.
- `validate_and_log` builds the contiguously-renumbered **pruned** model via
  `build_pruned_model` and runs it through the pipeline (guidance_scale=4.0,
  50 steps) — i.e. the real inference path, not the unpruned teacher.

## Caveat on expected visual change
`[[6,9]]` single-only removes just 3 of 20 single blocks (~12%). Even a perfectly
recovered student changes the image only modestly, because the residual stream is
dominated by the blocks that are kept. With the fixes the **loss will now decrease**
and `raw/` validation will visibly track the teacher; to see a larger quality delta,
prune harder (add intervals) — the recovery loss should still converge.
