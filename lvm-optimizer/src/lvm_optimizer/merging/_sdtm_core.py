"""merging/_sdtm_core.py — SDTM token-merging core for Flux2 transformers.

Implements *Attend to Not Attended: Structure-then-Detail Token Merging for
Post-training DiT Acceleration* (CVPR 2025) adapted to `Flux2Transformer2DModel`
(FLUX.2-Klein): SSM window merging in the structure stage (early steps, attention +
MLP), attention-map-free FIDM in the detail stage (later steps, MLP only), cosine
ratio descent (CRA), and optional cached-feature fusion at unmerge time.

Flux2-specific adaptations (vs. the official SD3 reference implementation):

- RoPE is applied per token inside the attention processors, so merged sequences
  gather the rotary cos/sin rows of their kept tokens (a merged window inherits its
  dst token's rows). Because diffusers' ``apply_rotary_emb`` only accepts ``[S, D]``
  tables, merge plans are **batch-shared** (computed on the batch-mean metric) —
  exact for Klein's separate-call CFG where each forward is effectively batch-1.
- Klein-base runs true CFG (two transformer forwards per step). Step boundaries are
  detected from the timestep value; per-token frequency state and unmerge caches are
  keyed per forward stream (0=cond, 1=uncond).
- The single-stream blocks fuse attention and MLP into one parallel module. Stage I
  merges the whole block input. Stage II keeps attention exact by splitting the
  fused projections (concat-linear == sum of split linears) and running only the
  MLP branch on merged tokens; if the fused weights are not plain tensors (e.g.
  fp8-quantized by the ``quantizer/fp8`` lever) the block falls back to unmerged
  compute rather than corrupting the math.

This module imports torch at module level and is therefore imported **lazily** by
``merging/sdtm.py`` (inside the lever function) so ``import lvm_optimizer`` stays
torch-free.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Dict, Optional, Tuple, Type

import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Merge plan: unified representation for SSM and FIDM
# --------------------------------------------------------------------------- #
class TokenMergePlan:
    """A batch-shared token merge plan over N image tokens.

    Parameters
    ----------
    num_tokens : int
        Original image-token count N.
    unm_idx, dst_idx, src_idx : torch.Tensor
        1-D index tensors into the original token axis: untouched tokens, merge
        destinations (one per group, all kept), and tokens merged away.
    bucket_idx : torch.Tensor
        For each src token, the position of its dst within ``dst_idx``.

    Notes
    -----
    ``merge`` outputs tokens ordered ``[unm, dst]``; ``unmerge`` inverts back to N
    tokens (src positions receive a copy of their merged dst).
    """

    def __init__(self, num_tokens, unm_idx, dst_idx, src_idx, bucket_idx):
        self.num_tokens = num_tokens
        self.unm_idx = unm_idx
        self.dst_idx = dst_idx
        self.src_idx = src_idx
        self.bucket_idx = bucket_idx

    @property
    def merged_len(self):
        return self.unm_idx.numel() + self.dst_idx.numel()

    @property
    def reduced(self):
        return self.src_idx.numel()

    def merge(self, x: torch.Tensor) -> torch.Tensor:
        """[B, N, C] -> [B, N', C]; dst rows become the mean of their group."""
        B, _, C = x.shape
        unm = x.index_select(1, self.unm_idx)
        dst = x.index_select(1, self.dst_idx)
        src = x.index_select(1, self.src_idx)
        bucket = self.bucket_idx.view(1, -1, 1).expand(B, -1, C)
        dst = dst.scatter_reduce(1, bucket, src, reduce="mean", include_self=True)
        return torch.cat([unm, dst], dim=1)

    def prune(self, x: torch.Tensor) -> torch.Tensor:
        """Like :meth:`merge` but keeps dst rows as-is (pseudo-merge / pruning)."""
        return torch.cat(
            [x.index_select(1, self.unm_idx), x.index_select(1, self.dst_idx)], dim=1
        )

    def take_rows(self, rows: torch.Tensor) -> torch.Tensor:
        """[N, D] (e.g. rotary cos/sin) -> [N', D], ordered to match :meth:`merge`."""
        return torch.cat(
            [rows.index_select(0, self.unm_idx), rows.index_select(0, self.dst_idx)], dim=0
        )

    def unmerge(
        self,
        x: torch.Tensor,
        cache: Optional[torch.Tensor] = None,
        mcw: float = 1.0,
    ) -> torch.Tensor:
        """[B, N', C] -> [B, N, C]; optionally fuse merged rows with cached features."""
        B, _, C = x.shape
        n_unm = self.unm_idx.numel()
        unm, dst = x[:, :n_unm], x[:, n_unm:]
        bucket = self.bucket_idx.view(1, -1, 1).expand(B, -1, C)
        src = dst.gather(1, bucket)
        if cache is not None and mcw < 1.0:
            cache = cache.to(device=x.device, dtype=x.dtype)
            dst = mcw * dst + (1.0 - mcw) * cache.index_select(1, self.dst_idx)
            src = mcw * src + (1.0 - mcw) * cache.index_select(1, self.src_idx)
        out = x.new_zeros(B, self.num_tokens, C)
        out.index_copy_(1, self.unm_idx, unm)
        out.index_copy_(1, self.dst_idx, dst.contiguous())
        out.index_copy_(1, self.src_idx, src.contiguous())
        return out

    def fuse_rows(self, x_full: torch.Tensor, cache: torch.Tensor, mcw: float) -> torch.Tensor:
        """Blend cached features into the merged (dst+src) rows of a full-length tensor."""
        idx = torch.cat([self.dst_idx, self.src_idx])
        cache = cache.to(device=x_full.device, dtype=x_full.dtype)
        fused = mcw * x_full.index_select(1, idx) + (1.0 - mcw) * cache.index_select(1, idx)
        return x_full.index_copy(1, idx, fused)


def _window_token_ids(grid_hw: Tuple[int, int], window: Tuple[int, int], device) -> torch.Tensor:
    """Token indices grouped per non-overlapping window: [num_windows, K] (row-major grid)."""
    H, W = grid_hw
    wh, ww = window
    ids = torch.arange(H * W, device=device).view(H, W)
    return ids.view(H // wh, wh, W // ww, ww).permute(0, 2, 1, 3).reshape(-1, wh * ww)


@torch.no_grad()
def build_ssm_plan(
    metric: torch.Tensor,
    grid_hw: Tuple[int, int],
    reduce_num: int,
    window: Tuple[int, int],
    last_independent: Optional[torch.Tensor],
    a_s: float,
    use_rand: bool,
    generator: Optional[torch.Generator],
    round_to: int = 16,
) -> Optional[TokenMergePlan]:
    """Similarity-prioritized Structure Merging: merge the most self-similar windows.

    Parameters
    ----------
    metric : torch.Tensor
        [B, N, D] image-token features; the plan is shared across the batch.
    grid_hw, window : tuple[int, int]
        Token grid (H, W) and merge window (wh, ww).
    reduce_num : int
        Target number of tokens to remove (quantized to whole windows).
    last_independent : torch.Tensor | None
        [N] steps-since-last-merged counter (frequency prior), or None.
    a_s : float
        Weight of the frequency prior in the window score.
    """
    B, N, D = metric.shape
    H, W = grid_hw
    wh, ww = window
    K = wh * ww
    if K < 2 or H % wh or W % ww or H * W != N:
        return None

    n_sel = reduce_num // (K - 1)
    num_windows = (H // wh) * (W // ww)
    n_sel = min(n_sel, num_windows)
    n_sel = (n_sel // round_to) * round_to
    if n_sel <= 0:
        return None

    device = metric.device
    win_tok = _window_token_ids(grid_hw, window, device)  # [nW, K]

    m = metric.float().mean(dim=0)  # [N, D]
    feats = F.normalize(m[win_tok], dim=-1)  # [nW, K, D]
    sims = feats @ feats.transpose(1, 2)  # [nW, K, K]
    score = (sims.sum(dim=(-2, -1)) - K) / (K * (K - 1))  # mean pairwise cos, no self-sim

    if last_independent is not None and a_s:
        li = last_independent.float()
        freq = li / li.mean().clamp_min(1e-6)
        score = score + a_s * freq[win_tok].mean(dim=-1)

    sel = score.topk(n_sel, dim=0).indices  # [n_sel]
    keep_mask = torch.ones(num_windows, dtype=torch.bool, device=device)
    keep_mask[sel] = False
    unm_idx = win_tok[keep_mask].reshape(-1)

    sel_tok = win_tok[sel]  # [n_sel, K]
    if use_rand:
        pos = torch.randint(0, K, (n_sel,), device=device, generator=generator)
    else:
        pos = torch.zeros(n_sel, dtype=torch.long, device=device)
    dst_idx = sel_tok.gather(1, pos[:, None]).squeeze(1)

    # For each possible dst position, the K-1 remaining src positions in the window.
    full = torch.arange(K, device=device)
    src_table = full.unsqueeze(0).expand(K, K)[~torch.eye(K, dtype=torch.bool, device=device)]
    src_table = src_table.view(K, K - 1)
    src_idx = sel_tok.gather(1, src_table[pos]).reshape(-1)
    bucket_idx = torch.arange(n_sel, device=device).repeat_interleave(K - 1)

    return TokenMergePlan(N, unm_idx, dst_idx, src_idx, bucket_idx)


@torch.no_grad()
def build_fidm_plan(
    metric: torch.Tensor,
    grid_hw: Tuple[int, int],
    reduce_num: int,
    window: Tuple[int, int],
    last_independent: Optional[torch.Tensor],
    use_rand: bool,
    generator: Optional[torch.Generator],
    round_to: int = 16,
) -> Optional[TokenMergePlan]:
    """(Fake) Inattentive-prioritized Detail Merging, attention-map-free.

    One dst per window (the most attention-worthy token, approximated by the highest
    steps-since-last-merged score); remaining tokens form the src pool. The
    ``reduce_num`` most-similar src tokens are merged into their best-matching dst.
    """
    B, N, D = metric.shape
    H, W = grid_hw
    wh, ww = window
    K = wh * ww
    if K < 2 or H % wh or W % ww or H * W != N:
        return None

    device = metric.device
    win_tok = _window_token_ids(grid_hw, window, device)  # [nW, K]
    num_windows = win_tok.shape[0]

    if last_independent is not None and last_independent.numel() == N:
        dst_pos = last_independent[win_tok].argmax(dim=-1)
    elif use_rand:
        dst_pos = torch.randint(0, K, (num_windows,), device=device, generator=generator)
    else:
        dst_pos = torch.zeros(num_windows, dtype=torch.long, device=device)
    b_idx = win_tok.gather(1, dst_pos[:, None]).squeeze(1)  # dst pool [nW]

    src_mask = torch.ones(N, dtype=torch.bool, device=device)
    src_mask[b_idx] = False
    a_idx = torch.arange(N, device=device)[src_mask]  # src pool [N - nW]

    r = min(reduce_num, a_idx.numel())
    r = (r // round_to) * round_to
    if r <= 0:
        return None

    m = F.normalize(metric.float().mean(dim=0), dim=-1)  # [N, D]
    scores = m[a_idx] @ m[b_idx].T  # [N_src, N_dst]
    node_max, node_idx = scores.max(dim=-1)
    order = node_max.argsort(dim=-1, descending=True)
    src_sel, unm_sel = order[:r], order[r:]

    return TokenMergePlan(
        N,
        unm_idx=a_idx[unm_sel],
        dst_idx=b_idx,
        src_idx=a_idx[src_sel],
        bucket_idx=node_idx[src_sel],
    )


# --------------------------------------------------------------------------- #
# Ratio scheduling (CRA) and shared state helpers
# --------------------------------------------------------------------------- #
def compute_ratio(info: Dict[str, Any]) -> float:
    """Cosine descent from (ratio + deviation) to (ratio - deviation) across steps."""
    args, st = info["args"], info["states"]
    ratio, deviation = args["ratio"], args["deviation"]
    step, steps = st["step_current"], max(st["step_count"], 1)
    layer, layers = st["layer_current"], max(st.get("layer_count", 1), 1)

    freq = args.get("protect_layers_frequency")
    if freq and freq > 0 and (layer % freq == 0 or layer == layers - 1):
        return 0.0

    progress = step / (steps - 1) if steps > 1 else 0.0
    alpha = math.cos(progress * math.pi / 2)
    ratio_current = (ratio - deviation) + 2.0 * deviation * alpha

    if layer < args.get("protect_first_layers", 0):
        ratio_current = max(0.0, ratio - deviation)
    return float(ratio_current)


def _is_protected_step(info: Dict[str, Any]) -> bool:
    args, st = info["args"], info["states"]
    step = st["step_current"]
    if args.get("protect_step_zero", True) and step == 0:
        return True
    freq = args.get("protect_steps_frequency")
    if freq and freq > 0 and step % freq == 0:
        return True
    return False


def _init_generator(device: torch.device) -> torch.Generator:
    if device.type == "cuda":
        return torch.Generator(device=device).set_state(torch.cuda.get_rng_state(device))
    return torch.Generator(device="cpu").set_state(torch.get_rng_state())


def _stream_state(info: Dict[str, Any]) -> Dict[str, Any]:
    key = info["states"].get("call_index", 0)
    return info["streams"].setdefault(key, {})


def _update_last_independent(info: Dict[str, Any], plan: TokenMergePlan) -> None:
    stream = _stream_state(info)
    li = stream.get("last_independent")
    if li is None or li.numel() != plan.num_tokens or li.device != plan.unm_idx.device:
        li = torch.zeros(plan.num_tokens, dtype=torch.int32, device=plan.unm_idx.device)
    li = li + 1
    if info["args"].get("pseudo_merge", False):
        independent = torch.cat([plan.unm_idx, plan.dst_idx])
    else:
        independent = plan.unm_idx
    li.index_fill_(0, independent, 0)
    stream["last_independent"] = li


def _build_plan_for_block(
    info: Dict[str, Any], metric_img: torch.Tensor, layer: int
) -> Optional[TokenMergePlan]:
    """One merge plan per block per forward, computed on pre-attention normed features."""
    args, st = info["args"], info["states"]
    st["layer_current"] = layer
    ratio_current = compute_ratio(info)
    st["ratio_current"] = ratio_current
    N = metric_img.shape[1]
    reduce_num = int(N * ratio_current)
    if reduce_num <= 0:
        return None

    if args["generator"] is None or args["generator"].device != metric_img.device:
        args["generator"] = _init_generator(metric_img.device)

    li = _stream_state(info).get("last_independent")
    if li is not None and (li.numel() != N or li.device != metric_img.device):
        li = None

    common = dict(
        metric=metric_img,
        grid_hw=st["grid_hw"],
        reduce_num=reduce_num,
        window=(args["sx"], args["sy"]),
        last_independent=li,
        use_rand=args["use_rand"],
        generator=args["generator"],
        round_to=args["round_to"],
    )
    if st["is_ssm_stage"]:
        plan = build_ssm_plan(a_s=args["a_s"], **common)
    else:
        plan = build_fidm_plan(**common)

    if plan is not None:
        _update_last_independent(info, plan)
    return plan


def _cache_key(name: str, layer: int, info: Dict[str, Any]) -> str:
    return f"{name}:l{layer}:s{info['states'].get('call_index', 0)}"


def _get_cache(info: Dict[str, Any], name: str, layer: int) -> Optional[torch.Tensor]:
    if info["args"]["mcw"] >= 1.0:
        return None
    return info["features"].get(_cache_key(name, layer, info))


def _store_cache(info: Dict[str, Any], name: str, layer: int, tensor: torch.Tensor) -> None:
    if info["args"]["mcw"] >= 1.0:
        return
    if not (info["args"].get("protect_steps_frequency") or info["args"].get("cache_each_step")):
        return
    info["features"][_cache_key(name, layer, info)] = tensor.detach()


def _reduce_fn(info: Dict[str, Any], plan: TokenMergePlan):
    return plan.prune if info["args"].get("pseudo_merge", False) else plan.merge


def _merge_rope(rope: Tuple[torch.Tensor, torch.Tensor], txt_len: int, plan: TokenMergePlan):
    cos, sin = rope
    return (
        torch.cat([cos[:txt_len], plan.take_rows(cos[txt_len:])], dim=0),
        torch.cat([sin[:txt_len], plan.take_rows(sin[txt_len:])], dim=0),
    )


def _plain_weight(w) -> bool:
    """True when ``w`` is an ordinary tensor/parameter whose slices behave like plain
    tensors — false for quantized tensor subclasses (e.g. torchao fp8), where the
    stage-II weight-split decomposition must not be attempted."""
    data = w.data if isinstance(w, torch.nn.Parameter) else w
    return type(data) is torch.Tensor


# --------------------------------------------------------------------------- #
# Patched double-stream block (Flux2TransformerBlock)
# --------------------------------------------------------------------------- #
def make_sdtm_double_block(block_class: Type[torch.nn.Module]) -> Type[torch.nn.Module]:
    from diffusers.models.transformers.transformer_flux2 import Flux2Modulation

    class Flux2TransformerBlock_SDTM(block_class):
        _parent = block_class

        def forward(
            self,
            hidden_states: torch.Tensor,
            encoder_hidden_states: torch.Tensor,
            temb_mod_img: torch.Tensor,
            temb_mod_txt: torch.Tensor,
            image_rotary_emb=None,
            joint_attention_kwargs=None,
        ):
            info = self._sdtm_info
            st = info["states"]
            layer = self._sdtm_layer_idx

            joint_attention_kwargs = joint_attention_kwargs or {}
            (shift_msa, scale_msa, gate_msa), (shift_mlp, scale_mlp, gate_mlp) = Flux2Modulation.split(
                temb_mod_img, 2
            )
            (c_shift_msa, c_scale_msa, c_gate_msa), (c_shift_mlp, c_scale_mlp, c_gate_mlp) = (
                Flux2Modulation.split(temb_mod_txt, 2)
            )

            norm_hidden_states = self.norm1(hidden_states)
            norm_hidden_states = (1 + scale_msa) * norm_hidden_states + shift_msa
            norm_encoder_hidden_states = self.norm1_context(encoder_hidden_states)
            norm_encoder_hidden_states = (1 + c_scale_msa) * norm_encoder_hidden_states + c_shift_msa

            bypass = st.get("disable_forward", True) or _is_protected_step(info)
            plan = None if bypass else _build_plan_for_block(info, norm_hidden_states, layer)
            txt_len = encoder_hidden_states.shape[1]

            # ---- attention (image stream merged in the SSM stage) ----
            if plan is not None and st["merge_attn"]:
                attn_in = _reduce_fn(info, plan)(norm_hidden_states)
                rope_m = _merge_rope(image_rotary_emb, txt_len, plan) if image_rotary_emb is not None else None
                attn_output, context_attn_output = self.attn(
                    hidden_states=attn_in,
                    encoder_hidden_states=norm_encoder_hidden_states,
                    image_rotary_emb=rope_m,
                    **joint_attention_kwargs,
                )
                attn_output = gate_msa * attn_output
                attn_output = plan.unmerge(
                    attn_output, cache=_get_cache(info, "attn_output", layer), mcw=info["args"]["mcw"]
                )
            else:
                attn_output, context_attn_output = self.attn(
                    hidden_states=norm_hidden_states,
                    encoder_hidden_states=norm_encoder_hidden_states,
                    image_rotary_emb=image_rotary_emb,
                    **joint_attention_kwargs,
                )
                attn_output = gate_msa * attn_output
                if bypass:
                    _store_cache(info, "attn_output", layer, attn_output)

            hidden_states = hidden_states + attn_output

            # ---- feed-forward (image stream merged in both stages) ----
            norm_hidden_states = self.norm2(hidden_states)
            norm_hidden_states = norm_hidden_states * (1 + scale_mlp) + shift_mlp

            if plan is not None and st["merge_mlp"]:
                ff_output = self.ff(_reduce_fn(info, plan)(norm_hidden_states))
                ff_output = gate_mlp * ff_output
                ff_output = plan.unmerge(
                    ff_output, cache=_get_cache(info, "ff_output", layer), mcw=info["args"]["mcw"]
                )
            else:
                ff_output = gate_mlp * self.ff(norm_hidden_states)
                if bypass:
                    _store_cache(info, "ff_output", layer, ff_output)

            hidden_states = hidden_states + ff_output

            # ---- text stream: always full (never merged) ----
            context_attn_output = c_gate_msa * context_attn_output
            encoder_hidden_states = encoder_hidden_states + context_attn_output

            norm_encoder_hidden_states = self.norm2_context(encoder_hidden_states)
            norm_encoder_hidden_states = norm_encoder_hidden_states * (1 + c_scale_mlp) + c_shift_mlp
            context_ff_output = self.ff_context(norm_encoder_hidden_states)
            encoder_hidden_states = encoder_hidden_states + c_gate_mlp * context_ff_output
            if encoder_hidden_states.dtype == torch.float16:
                encoder_hidden_states = encoder_hidden_states.clip(-65504, 65504)

            return encoder_hidden_states, hidden_states

    return Flux2TransformerBlock_SDTM


# --------------------------------------------------------------------------- #
# Patched single-stream block (Flux2SingleTransformerBlock)
# --------------------------------------------------------------------------- #
def _split_parallel_attention(attn, norm_hidden_states, image_rotary_emb, attention_mask=None):
    """Run only the attention branch of ``Flux2ParallelSelfAttention`` at full length.

    Returns
    -------
    tuple
        ``(attn_result, mlp_weight, mlp_bias, out_w_attn, out_w_mlp, out_bias)`` so
        the caller can run the MLP branch on merged tokens. concat-linear == sum of
        split linears, so this decomposition is mathematically exact.
    """
    from diffusers.models.attention_dispatch import dispatch_attention_fn
    from diffusers.models.embeddings import apply_rotary_emb

    W = attn.to_qkv_mlp_proj.weight
    b = attn.to_qkv_mlp_proj.bias
    qkv_rows = 3 * attn.inner_dim
    w_qkv, w_mlp = W[:qkv_rows], W[qkv_rows:]
    b_qkv = b[:qkv_rows] if b is not None else None
    b_mlp = b[qkv_rows:] if b is not None else None

    # Cache contiguous column-splits of the fused output projection.
    cached = getattr(attn, "_sdtm_out_split", None)
    Wout = attn.to_out.weight
    if cached is None or cached[0].device != Wout.device or cached[0].dtype != Wout.dtype:
        cached = (Wout[:, : attn.inner_dim].contiguous(), Wout[:, attn.inner_dim :].contiguous())
        attn._sdtm_out_split = cached
    out_w_attn, out_w_mlp = cached

    qkv = F.linear(norm_hidden_states, w_qkv, b_qkv)
    query, key, value = qkv.chunk(3, dim=-1)
    query = attn.norm_q(query.unflatten(-1, (attn.heads, -1)))
    key = attn.norm_k(key.unflatten(-1, (attn.heads, -1)))
    value = value.unflatten(-1, (attn.heads, -1))

    if image_rotary_emb is not None:
        query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
        key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)

    proc = attn.processor
    attn_res = dispatch_attention_fn(
        query,
        key,
        value,
        attn_mask=attention_mask,
        backend=getattr(proc, "_attention_backend", None),
        parallel_config=getattr(proc, "_parallel_config", None),
    )
    attn_res = attn_res.flatten(2, 3).to(query.dtype)

    return attn_res, w_mlp, b_mlp, out_w_attn, out_w_mlp, attn.to_out.bias


def make_sdtm_single_block(block_class: Type[torch.nn.Module]) -> Type[torch.nn.Module]:
    from diffusers.models.transformers.transformer_flux2 import Flux2Modulation

    class Flux2SingleTransformerBlock_SDTM(block_class):
        _parent = block_class

        def forward(
            self,
            hidden_states: torch.Tensor,
            encoder_hidden_states: Optional[torch.Tensor],
            temb_mod: torch.Tensor,
            image_rotary_emb=None,
            joint_attention_kwargs=None,
            split_hidden_states: bool = False,
            text_seq_len: Optional[int] = None,
        ):
            info = self._sdtm_info
            st = info["states"]
            layer = self._sdtm_layer_idx

            if encoder_hidden_states is not None:
                text_seq_len = encoder_hidden_states.shape[1]
                hidden_states = torch.cat([encoder_hidden_states, hidden_states], dim=1)

            joint_attention_kwargs = joint_attention_kwargs or {}
            mod_shift, mod_scale, mod_gate = Flux2Modulation.split(temb_mod, 1)[0]

            norm_hidden_states = self.norm(hidden_states)
            norm_hidden_states = (1 + mod_scale) * norm_hidden_states + mod_shift

            txt_len = st.get("txt_len") if st.get("txt_len") is not None else text_seq_len
            mode = info["args"]["single_stage2_mode"]
            bypass = (
                st.get("disable_forward", True)
                or txt_len is None
                or _is_protected_step(info)
                or (not st["merge_attn"] and mode == "skip")
            )

            # Stage-II "split" reads raw weights of the fused projections; with
            # quantized weights (e.g. fp8 lever) fall back to unmerged compute.
            if (
                not bypass
                and not st["merge_attn"]
                and mode == "split"
                and not (_plain_weight(self.attn.to_qkv_mlp_proj.weight) and _plain_weight(self.attn.to_out.weight))
            ):
                bypass = True
                if not st.get("_split_fallback_warned"):
                    st["_split_fallback_warned"] = True
                    warnings.warn(
                        "SDTM: single-block fused weights are not plain tensors "
                        "(quantized?); stage-II merging disabled on single blocks. "
                        "Use single_stage2_mode='full'/'skip' or exclude "
                        "'to_qkv_mlp_proj'/'to_out' from quantization.",
                        stacklevel=2,
                    )

            plan = None
            if not bypass:
                plan = _build_plan_for_block(info, norm_hidden_states[:, txt_len:], layer)

            if plan is None:
                attn_output = self.attn(
                    hidden_states=norm_hidden_states,
                    image_rotary_emb=image_rotary_emb,
                    **joint_attention_kwargs,
                )
                gated = mod_gate * attn_output
                if bypass and not st.get("disable_forward", True) and txt_len is not None:
                    _store_cache(info, "single_output", layer, gated[:, txt_len:])
                hidden_states = hidden_states + gated
            elif st["merge_attn"] or mode == "full":
                # Stage I (or forced "full" mode): merge the whole parallel block input.
                reduce = _reduce_fn(info, plan)
                merged = torch.cat(
                    [norm_hidden_states[:, :txt_len], reduce(norm_hidden_states[:, txt_len:])], dim=1
                )
                rope_m = (
                    _merge_rope(image_rotary_emb, txt_len, plan)
                    if image_rotary_emb is not None
                    else None
                )
                attn_output = self.attn(
                    hidden_states=merged, image_rotary_emb=rope_m, **joint_attention_kwargs
                )
                gated = mod_gate * attn_output
                img_out = plan.unmerge(
                    gated[:, txt_len:], cache=_get_cache(info, "single_output", layer), mcw=info["args"]["mcw"]
                )
                hidden_states = hidden_states + torch.cat([gated[:, :txt_len], img_out], dim=1)
            else:
                # Stage II "split": exact full-length attention; MLP branch on merged tokens.
                attention_mask = joint_attention_kwargs.get("attention_mask")
                attn_res, w_mlp, b_mlp, out_w_attn, out_w_mlp, out_b = _split_parallel_attention(
                    self.attn, norm_hidden_states, image_rotary_emb, attention_mask
                )
                reduce = _reduce_fn(info, plan)
                mlp_in = torch.cat(
                    [norm_hidden_states[:, :txt_len], reduce(norm_hidden_states[:, txt_len:])], dim=1
                )
                mlp_h = self.attn.mlp_act_fn(F.linear(mlp_in, w_mlp, b_mlp))

                attn_part = F.linear(attn_res, out_w_attn, out_b)
                mlp_part = F.linear(mlp_h, out_w_mlp)
                mlp_full = torch.cat(
                    [mlp_part[:, :txt_len], plan.unmerge(mlp_part[:, txt_len:])], dim=1
                )
                gated = mod_gate * (attn_part + mlp_full)
                cache = _get_cache(info, "single_output", layer)
                if cache is not None:
                    gated = torch.cat(
                        [
                            gated[:, :txt_len],
                            plan.fuse_rows(gated[:, txt_len:], cache, info["args"]["mcw"]),
                        ],
                        dim=1,
                    )
                hidden_states = hidden_states + gated

            if hidden_states.dtype == torch.float16:
                hidden_states = hidden_states.clip(-65504, 65504)

            if split_hidden_states:
                return hidden_states[:, :text_seq_len], hidden_states[:, text_seq_len:]
            return hidden_states

    return Flux2SingleTransformerBlock_SDTM


# --------------------------------------------------------------------------- #
# Patched transformer
# --------------------------------------------------------------------------- #
def make_sdtm_model(model_class: Type[torch.nn.Module]) -> Type[torch.nn.Module]:
    class Flux2Transformer2DModel_SDTM(model_class):
        _parent = model_class

        def forward(self, *args, **kwargs):
            info = self._sdtm_info
            st = info["states"]

            hidden_states = kwargs.get("hidden_states", args[0] if args else None)
            encoder_hidden_states = kwargs.get("encoder_hidden_states")
            timestep = kwargs.get("timestep")
            img_ids = kwargs.get("img_ids")

            active = st.get("active", False) and st.get("step_count") and timestep is not None
            if not active:
                st["disable_forward"] = True
                return super().forward(*args, **kwargs)

            # Step / CFG-stream bookkeeping: Klein runs cond and uncond as two
            # forwards sharing the same timestep value.
            t_val = float(timestep.flatten()[0])
            if st["last_t"] is None or t_val != st["last_t"]:
                st["step_current"] = (st["step_current"] if st["step_current"] is not None else -1) + 1
                st["call_index"] = 0
                st["last_t"] = t_val
            else:
                st["call_index"] += 1

            st["txt_len"] = encoder_hidden_states.shape[1] if encoder_hidden_states is not None else None
            st["is_ssm_stage"] = st["step_current"] <= st["switch_step"]
            st["merge_attn"] = bool(st["is_ssm_stage"])
            st["merge_mlp"] = True

            # Token-grid geometry from img_ids; disable when the layout is not a
            # plain single-image grid (e.g. reference-image conditioning).
            disable = True
            if img_ids is not None and hidden_states is not None:
                ii = img_ids[0] if img_ids.ndim == 3 else img_ids
                if (ii[:, 0] == 0).all() and (ii[:, 3] == 0).all():
                    H = int(ii[:, 1].max().item()) + 1
                    W = int(ii[:, 2].max().item()) + 1
                    if H * W == hidden_states.shape[1]:
                        st["grid_hw"] = (H, W)
                        disable = False
            st["disable_forward"] = disable

            return super().forward(*args, **kwargs)

    return Flux2Transformer2DModel_SDTM


# --------------------------------------------------------------------------- #
# attach / arm / detach — driven by merging/sdtm.py
# --------------------------------------------------------------------------- #
def attach(transformer: torch.nn.Module, params: Dict[str, Any]) -> Dict[str, Any]:
    """Class-swap the transformer and its blocks; return the shared state dict.

    Merging stays inert (``active=False``) until :func:`arm` is called at the start
    of a generation (the lever hooks ``scheduler.set_timesteps`` for that).
    """
    detach(transformer)

    info: Dict[str, Any] = {
        "type": "SDTM-Flux2",
        "args": dict(params, generator=None),
        "states": {
            "active": False,
            "disable_forward": True,
            "step_count": None,
            "step_current": None,
            "switch_step": None,
            "last_t": None,
            "call_index": 0,
            "layer_count": None,
            "layer_current": 0,
            "txt_len": None,
            "grid_hw": None,
            "is_ssm_stage": True,
            "merge_attn": False,
            "merge_mlp": False,
            "ratio_current": 0.0,
        },
        "streams": {},
        "features": {},
    }

    transformer.__class__ = make_sdtm_model(transformer.__class__)
    transformer._sdtm_info = info

    double_cls = make_sdtm_double_block(type(transformer.transformer_blocks[0]))
    for idx, block in enumerate(transformer.transformer_blocks):
        block.__class__ = double_cls
        block._sdtm_info = info
        block._sdtm_layer_idx = idx

    n_double = len(transformer.transformer_blocks)
    single_cls = make_sdtm_single_block(type(transformer.single_transformer_blocks[0]))
    for idx, block in enumerate(transformer.single_transformer_blocks):
        block.__class__ = single_cls
        block._sdtm_info = info
        block._sdtm_layer_idx = n_double + idx

    info["states"]["layer_count"] = n_double + len(transformer.single_transformer_blocks)
    return info


def arm(info: Dict[str, Any], num_steps: int) -> None:
    """Reset per-generation state; called from the ``set_timesteps`` hook."""
    args, st = info["args"], info["states"]
    st.update(
        active=True,
        step_count=num_steps,
        step_current=None,
        last_t=None,
        call_index=0,
    )
    if args.get("switch_step") is not None:
        st["switch_step"] = args["switch_step"]
    else:
        st["switch_step"] = int(args.get("switch_ratio", 0.4) * num_steps)
    info["streams"].clear()
    info["features"].clear()


def detach(transformer: torch.nn.Module) -> None:
    """Undo :func:`attach` (restores original classes; weights untouched)."""
    modules = [transformer]
    modules += list(getattr(transformer, "transformer_blocks", []) or [])
    modules += list(getattr(transformer, "single_transformer_blocks", []) or [])
    for module in modules:
        if hasattr(module.__class__, "_parent") and hasattr(module, "_sdtm_info"):
            module.__class__ = module.__class__._parent
            del module._sdtm_info
        if hasattr(module, "_sdtm_layer_idx"):
            del module._sdtm_layer_idx
    for module in transformer.modules():
        if hasattr(module, "_sdtm_out_split"):
            del module._sdtm_out_split
