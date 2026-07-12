"""Calibration for DiTFastAttnV2 — the per-head pattern search (Fisher/RSE + planner).

Reproduces DiTFastAttnV2's plan search: for each attention layer at each denoising step
(>0), measure each candidate method's **per-head relative squared error (RSE)** against full
attention, keep the ones under the budget-derived threshold, and let the planner
(:mod:`.planner`, greedy by default) choose one method per head that maximizes latency saved
subject to Σ RSE ≤ ``alpha``. The chosen methods become the per-head codes in the
:class:`~.plan.DfaPlan`.

Step 0 is always full attention (a "raw" step) so its output seeds the output_share cache.

``plan_layer_step`` runs *inside* a calibration forward (the processor calls it in
``mode="calib"``). ``calibrate_dfa2`` drives a few pipeline generations in that mode to fill
the plan. Both touch the GPU/model — they run on the H100, never during implementation.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from .arrow import arrow_attention_dfav2, arrow_attention_flex, full_attention
from .plan import CACHE, FULL
from .planner import solve


def _latency_weight(method: str) -> float:
    """Heuristic latency saving per candidate (planner objective weight).

    output_share skips a head's attention entirely (weight 1.0); a larger arrow factor is a
    smaller window and saves more (``1 - 1/factor``). Plug measured latencies in here if you
    profile them on the target hardware.
    """
    if method == "output_share":
        return 1.0
    if method.startswith("arrow_attn_"):
        factor = int(method.split("_")[-1])
        return max(0.0, 1.0 - 1.0 / factor)
    if method == "cfg_share":
        return 1.0
    return 0.0


def latency_dict(candidates: List[str]) -> Dict[str, float]:
    return {c: _latency_weight(c) for c in candidates}


def _arrow(runtime, q, k, v, window, text_len, scale):
    """Run the arrow backend the runtime is configured for (flex default)."""
    if runtime.kernel == "dfav2":
        return arrow_attention_dfav2(q, k, v, window, text_len)
    return arrow_attention_flex(q, k, v, window, text_len, scale)


def _window_for_factor(factor: int, vision_len: int) -> int:
    """Arrow window half-size for an ``arrow_attn_<factor>`` candidate (upstream formula)."""
    return vision_len // (factor * 2)


def plan_layer_step(runtime, layer_name: str, q, k, v, text_len: int, scale=None) -> Optional[List[int]]:
    """Compute this layer/step's per-head codes by RSE + planner. ``None`` at step 0 (raw).

    ``q,k,v`` are ``[B, H, S, D]``. Returns a length-``H`` code list (``-1`` full, ``0``
    cache, ``>0`` window) or ``None`` for a raw/full step.
    """
    import torch

    if runtime.stepi == 0:
        return None  # raw step; seeds the output_share cache

    H, S = q.shape[1], q.shape[2]
    vision_len = S - int(text_len)
    full_ref = full_attention(q, k, v, scale)  # [B, H, S, D]
    # Per-head variance of the reference (denominator of RSE), reduced over batch/seq/dim.
    var = ((full_ref - full_ref.mean(dim=(0, 2, 3), keepdim=True)) ** 2).mean(dim=(0, 2, 3))
    var = var.clamp_min(1e-12)

    threshold = runtime.alpha / max(H, 1) * 1.5  # upstream per-head keep gate
    influence: Dict[Tuple[int, str], float] = {}

    for candidate in runtime.candidates:
        if candidate.startswith("arrow_attn_"):
            factor = int(candidate.split("_")[-1])
            w = _window_for_factor(factor, vision_len)
            window = torch.full((H,), w, dtype=torch.int32, device=q.device)
            cand_out = _arrow(runtime, q, k, v, window, text_len, scale)
        elif candidate == "output_share":
            prev = runtime.cache.get(layer_name)
            if prev is None or prev.shape != full_ref.shape:
                continue
            cand_out = prev
        else:
            continue  # unknown candidate (e.g. cfg_share) — skip in v1

        rse = ((cand_out - full_ref) ** 2).mean(dim=(0, 2, 3)) / var  # [H]
        for h in range(H):
            if rse[h].item() < threshold:
                influence[(h, candidate)] = rse[h].item()

    if not influence:
        return [FULL] * H

    chosen = solve(influence, latency_dict(runtime.candidates), runtime.alpha, backend=runtime.planner)

    codes = [FULL] * H
    for head, method in chosen:
        if method == "output_share":
            codes[head] = CACHE
        elif method.startswith("arrow_attn_"):
            factor = int(method.split("_")[-1])
            codes[head] = _window_for_factor(factor, vision_len)
    return codes


def calibrate_dfa2(pipe, runtime, prompts, **generate_kwargs):
    """Drive a few generations in calibration mode to fill ``runtime.plan``.

    Runs on the H100 (it invokes the pipeline). Sets ``mode="calib"``, generates once per
    prompt (the processors plan each layer/step inline), then restores ``mode="normal"``.
    Returns the filled :class:`~.plan.DfaPlan`. With multiple prompts the last one wins per
    (layer, step); pass one representative prompt for a stable plan in v1.
    """
    if isinstance(prompts, str):
        prompts = [prompts]
    runtime.mode = "calib"
    try:
        for prompt in prompts:
            runtime.reset()
            pipe(prompt, **generate_kwargs)
    finally:
        runtime.mode = "normal"
        runtime.reset()
    return runtime.plan
