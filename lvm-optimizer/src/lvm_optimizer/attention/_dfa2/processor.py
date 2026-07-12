"""Runtime state + Klein arrow-attention processors for DiTFastAttnV2.

``DfaRuntime`` is the shared, mutable state every processor references: the calibrated
:class:`~.plan.DfaPlan`, the current denoising step index, and the per-layer output cache
used by output_share (cross-timestep) heads. The lever advances ``stepi`` by wrapping the
transformer forward and resets per generation via the ``set_timesteps`` hook (the shared
runtime convention).

``Flux2DfaAttnProcessor`` (double-stream) and ``Flux2ParallelDfaAttnProcessor`` (single-
stream) are drop-in replacements for Klein's ``Flux2AttnProcessor`` /
``Flux2ParallelSelfAttnProcessor``. Their bodies mirror the vendored
``transformer_flux2.py`` processors **exactly** up to the attention call — QKV projection
(fused or split), RMS-norm, ``[encoder(text), image]`` concat, RoPE — then replace the
single ``dispatch_attention_fn`` with the per-head arrow/cache compute
(:func:`_compute_attention`). Duplicating the body is acceptable only because the vendored
diffusers is version-pinned (same rationale as the ``step_cache`` lever); the mirrored
lines are annotated.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .arrow import arrow_attention_dfav2, arrow_attention_flex, full_attention
from .plan import CACHE, DfaPlan

DEFAULT_CANDIDATES = ["output_share", "arrow_attn_8", "arrow_attn_16", "arrow_attn_32"]


@dataclass
class DfaRuntime:
    """Shared state for all DiTFastAttnV2 processors on one pipeline."""

    plan: DfaPlan
    text_len: int = 512
    kernel: str = "flex"                 # "flex" (in-tree) or "dfav2" (optional FA3 kernel)
    planner: str = "greedy"              # "greedy" (in-tree) or "ilp" (pyomo/glpk)
    alpha: float = 0.0                   # calibration error budget
    candidates: List[str] = field(default_factory=lambda: list(DEFAULT_CANDIDATES))
    backbone_calls_per_step: int = 1     # transformer forwards per denoise step (2 under CFG)

    # -- runtime-mutable (not serialized) -- #
    mode: str = "normal"                 # "normal" | "calib"
    stepi: int = 0
    call_count: int = 0
    cache: Dict[str, object] = field(default_factory=dict)   # layer_name -> prev output [B,H,S,D]

    def reset(self) -> None:
        """Per-generation reset (called from the scheduler.set_timesteps hook)."""
        self.stepi = 0
        self.call_count = 0
        self.cache.clear()

    def on_forward_start(self) -> None:
        """Set the step index for the forward about to run (handles CFG's 2 calls/step)."""
        bcps = max(int(self.backbone_calls_per_step), 1)
        self.stepi = self.call_count // bcps

    def on_forward_end(self) -> None:
        self.call_count += 1


# --------------------------------------------------------------------------- #
# Per-head compute (shared by both processors)
# --------------------------------------------------------------------------- #
def _apply_codes(runtime: DfaRuntime, layer_name: str, q, k, v, codes, text_len: int, scale=None):
    """Produce attention output ``[B,H,S,D]`` for a per-head code vector.

    ``codes is None`` ⇒ full attention (a raw step). Otherwise run arrow attention (flex or
    dfav2 backend), then overwrite output_share (code == 0) heads with the cached previous
    output, and refresh the cache with this step's output for next step's cached heads.
    """
    import torch

    if codes is None:
        out = full_attention(q, k, v, scale)
        runtime.cache[layer_name] = out.detach()
        return out

    window = torch.tensor(codes, dtype=torch.int32, device=q.device)
    if runtime.kernel == "dfav2":
        out = arrow_attention_dfav2(q, k, v, window, text_len)
    else:
        out = arrow_attention_flex(q, k, v, window, text_len, scale)

    cache_heads = [h for h, c in enumerate(codes) if c == CACHE]
    if cache_heads:
        prev = runtime.cache.get(layer_name)
        if prev is not None and prev.shape == out.shape:
            idx = torch.tensor(cache_heads, device=out.device)
            out = out.clone()
            out[:, idx] = prev[:, idx]
    runtime.cache[layer_name] = out.detach()
    return out


def _compute_attention(runtime: DfaRuntime, layer_name: str, q, k, v, text_len: int, scale=None):
    """Dispatch the attention for ``(layer_name, runtime.stepi)`` per the plan (or calibrate)."""
    if runtime.mode == "calib":
        from .calibrate import plan_layer_step

        codes = plan_layer_step(runtime, layer_name, q, k, v, text_len, scale)
        runtime.plan.set(layer_name, runtime.stepi, codes)
    else:
        codes = runtime.plan.get(layer_name, runtime.stepi)
    return _apply_codes(runtime, layer_name, q, k, v, codes, text_len, scale)


# --------------------------------------------------------------------------- #
# Projection helper (mirrors transformer_flux2._get_qkv_projections)
# --------------------------------------------------------------------------- #
def _project(attn, hidden_states, encoder_hidden_states):
    if hasattr(attn, "to_qkv"):
        query, key, value = attn.to_qkv(hidden_states).chunk(3, dim=-1)
    else:
        query, key, value = attn.to_q(hidden_states), attn.to_k(hidden_states), attn.to_v(hidden_states)
    encoder_query = encoder_key = encoder_value = None
    if encoder_hidden_states is not None and attn.added_kv_proj_dim is not None:
        if hasattr(attn, "to_added_qkv"):
            encoder_query, encoder_key, encoder_value = attn.to_added_qkv(encoder_hidden_states).chunk(3, dim=-1)
        else:
            encoder_query = attn.add_q_proj(encoder_hidden_states)
            encoder_key = attn.add_k_proj(encoder_hidden_states)
            encoder_value = attn.add_v_proj(encoder_hidden_states)
    return query, key, value, encoder_query, encoder_key, encoder_value


# --------------------------------------------------------------------------- #
# Double-stream processor (mirrors Flux2AttnProcessor)
# --------------------------------------------------------------------------- #
class Flux2DfaAttnProcessor:
    """DiTFastAttnV2 arrow processor for Klein's double-stream ``Flux2Attention``."""

    def __init__(self, runtime: DfaRuntime, layer_name: str):
        self.runtime = runtime
        self.layer_name = layer_name

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, image_rotary_emb=None):
        query, key, value, encoder_query, encoder_key, encoder_value = _project(
            attn, hidden_states, encoder_hidden_states
        )

        query = query.unflatten(-1, (attn.heads, -1))       # [B, S_img, H, D]
        key = key.unflatten(-1, (attn.heads, -1))
        value = value.unflatten(-1, (attn.heads, -1))

        query = attn.norm_q(query)
        key = attn.norm_k(key)

        text_len = 0
        if attn.added_kv_proj_dim is not None and encoder_query is not None:
            encoder_query = encoder_query.unflatten(-1, (attn.heads, -1))
            encoder_key = encoder_key.unflatten(-1, (attn.heads, -1))
            encoder_value = encoder_value.unflatten(-1, (attn.heads, -1))
            encoder_query = attn.norm_added_q(encoder_query)
            encoder_key = attn.norm_added_k(encoder_key)
            # Klein concatenates [encoder(text), image] → text is the prefix.
            text_len = encoder_query.shape[1]
            query = _cat_seq(query, encoder_query)
            key = _cat_seq(key, encoder_key)
            value = _cat_seq(value, encoder_value)

        if image_rotary_emb is not None:
            from diffusers.models.embeddings import apply_rotary_emb

            query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
            key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)

        # [B, S, H, D] -> [B, H, S, D] for the arrow/SDPA compute, then back.
        out = _compute_attention(
            self.runtime, self.layer_name,
            query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2),
            text_len=text_len, scale=None,
        )
        hidden_states = out.transpose(1, 2).flatten(2, 3).to(query.dtype)

        if encoder_hidden_states is not None:
            encoder_hidden_states, hidden_states = hidden_states.split_with_sizes(
                [encoder_hidden_states.shape[1], hidden_states.shape[1] - encoder_hidden_states.shape[1]], dim=1
            )
            encoder_hidden_states = attn.to_add_out(encoder_hidden_states)

        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)

        if encoder_hidden_states is not None:
            return hidden_states, encoder_hidden_states
        return hidden_states


# --------------------------------------------------------------------------- #
# Single-stream processor (mirrors Flux2ParallelSelfAttnProcessor)
# --------------------------------------------------------------------------- #
class Flux2ParallelDfaAttnProcessor:
    """DiTFastAttnV2 arrow processor for Klein's single-stream ``Flux2ParallelSelfAttention``.

    The single-stream sequence is the already-concatenated ``[text, image]``; the text
    prefix length isn't visible here, so it comes from ``runtime.text_len`` (512 for Klein).
    """

    def __init__(self, runtime: DfaRuntime, layer_name: str):
        self.runtime = runtime
        self.layer_name = layer_name

    def __call__(self, attn, hidden_states, attention_mask=None, image_rotary_emb=None):
        import torch

        hidden_states = attn.to_qkv_mlp_proj(hidden_states)
        qkv, mlp_hidden_states = torch.split(
            hidden_states, [3 * attn.inner_dim, attn.mlp_hidden_dim * attn.mlp_mult_factor], dim=-1
        )
        query, key, value = qkv.chunk(3, dim=-1)

        query = query.unflatten(-1, (attn.heads, -1))
        key = key.unflatten(-1, (attn.heads, -1))
        value = value.unflatten(-1, (attn.heads, -1))

        query = attn.norm_q(query)
        key = attn.norm_k(key)

        if image_rotary_emb is not None:
            from diffusers.models.embeddings import apply_rotary_emb

            query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
            key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)

        out = _compute_attention(
            self.runtime, self.layer_name,
            query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2),
            text_len=self.runtime.text_len, scale=None,
        )
        hidden_states = out.transpose(1, 2).flatten(2, 3).to(query.dtype)

        mlp_hidden_states = attn.mlp_act_fn(mlp_hidden_states)
        hidden_states = torch.cat([hidden_states, mlp_hidden_states], dim=-1)
        hidden_states = attn.to_out(hidden_states)
        return hidden_states


def _cat_seq(image_tokens, text_tokens):
    """Concatenate ``[text, image]`` along the sequence dim (mirrors Klein's cat order)."""
    import torch

    return torch.cat([text_tokens, image_tokens], dim=1)
