"""
Block-scan diagnostics for FLUX.2-Klein-base-4B (Flux2Transformer2DModel).

Purpose (brief Phase 2a / Phase 3 step 1): produce a per-block redundancy map of
the *unpruned* base model so we can choose which blocks / contiguous intervals to
collapse with PPCL interval-merge depth pruning.

Two independent signals, computed separately for the two block lists:
  * contribution  -- skip one block at a time, regenerate on a fixed prompt set
                     (fixed seeds, gs, steps) and measure the output delta vs the
                     full model. Large delta => important block.
  * cka / fo      -- capture per-block input/output activations on calibration
                     data; report input->output linear CKA (how much the block
                     changes its input), adjacent-block CKA, and the PPCL
                     first-order relative change ||out-in|| / ||in||. Used to find
                     CONTIGUOUS low-change intervals (the merge candidates).

The recorder accumulates RUNNING MEANS across every transformer forward it sees
(i.e. across all denoising steps and both CFG passes), so the signals reflect the
whole trajectory rather than a single timestep.

GPU-FREE NOTE
-------------
This module is pure library code: importing it and constructing its helper
objects allocates nothing and touches no GPU. The functions that actually run a
forward / capture activations are only ever invoked from the runner
(`script/block_scan_flux2_klein.py`) and are marked TODO(GPU). Real numbers come
from the GPU; on CPU we only validate plumbing (meta construction + hook/skip
wiring), see the runner's `--dry-run-meta` mode.

Architecture facts this code depends on (verified against
diffusers/.../transformer_flux2.py and the model config.json):
  * model.transformer_blocks         : 5  double-stream Flux2TransformerBlock
        call:  block(hidden_states, encoder_hidden_states, temb_mod_img,
                     temb_mod_txt, image_rotary_emb, joint_attention_kwargs)
        ret :  (encoder_hidden_states, hidden_states)
  * model.single_transformer_blocks  : 20 single-stream Flux2SingleTransformerBlock
        call:  block(hidden_states, encoder_hidden_states=None, temb_mod,
                     image_rotary_emb, joint_attention_kwargs)   # runs on cat[txt,img]
        ret :  hidden_states                                     # concatenated
  * every block is a pure residual block (x = x + gate * f(x)), so skipping a
    block == identity passthrough and preserves the residual stream.
  * modulation is shared/top-level, so skipping a block does not perturb it.
"""

from __future__ import annotations

import contextlib
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn


# --------------------------------------------------------------------------------------
# Identity passthroughs used to "skip" a block without mutating the ModuleList length.
# Signatures mirror the real Flux2 blocks so the unchanged model forward can call them.
# --------------------------------------------------------------------------------------
class _IdentityDoubleBlock(nn.Module):
    """Stand-in for Flux2TransformerBlock: returns its two streams unchanged."""

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb_mod_img: torch.Tensor = None,
        temb_mod_txt: torch.Tensor = None,
        image_rotary_emb=None,
        joint_attention_kwargs=None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return encoder_hidden_states, hidden_states


class _IdentitySingleBlock(nn.Module):
    """Stand-in for Flux2SingleTransformerBlock: returns the (concatenated) stream unchanged."""

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor = None,
        temb_mod: torch.Tensor = None,
        image_rotary_emb=None,
        joint_attention_kwargs=None,
        split_hidden_states: bool = False,
        text_seq_len: int = None,
    ):
        # The base model only ever calls single blocks with split_hidden_states=False,
        # so a bare passthrough matches the real return contract.
        if split_hidden_states:
            return encoder_hidden_states, hidden_states
        return hidden_states


@contextlib.contextmanager
def skip_blocks(
    model: nn.Module,
    double_idx: Optional[List[int]] = None,
    single_idx: Optional[List[int]] = None,
):
    """Temporarily replace selected blocks with identity passthroughs.

    Restores the originals on exit. The ModuleList lengths are unchanged, so block
    indexing / iteration in the model forward is untouched -- this only neutralises
    the chosen blocks' contribution for the contribution-analysis pass.

    Usage (GPU):
        with skip_blocks(transformer, double_idx=[2], single_idx=[]):
            img = pipe(prompt, ...)
    """
    double_idx = list(double_idx or [])
    single_idx = list(single_idx or [])

    saved: List[Tuple[nn.ModuleList, int, nn.Module]] = []
    try:
        for i in double_idx:
            saved.append((model.transformer_blocks, i, model.transformer_blocks[i]))
            model.transformer_blocks[i] = _IdentityDoubleBlock()
        for i in single_idx:
            saved.append((model.single_transformer_blocks, i, model.single_transformer_blocks[i]))
            model.single_transformer_blocks[i] = _IdentitySingleBlock()
        yield model
    finally:
        for module_list, i, original in saved:
            module_list[i] = original


# --------------------------------------------------------------------------------------
# Linear CKA  (Kornblith et al. 2019) -- similarity of two activation sets.
# X, Y: [n_tokens, dim_x], [n_tokens, dim_y]  (same n_tokens). Returns scalar in [0, 1].
# --------------------------------------------------------------------------------------
def linear_cka(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    x = x.reshape(-1, x.shape[-1]).float()
    y = y.reshape(-1, y.shape[-1]).float()
    x = x - x.mean(dim=0, keepdim=True)
    y = y - y.mean(dim=0, keepdim=True)
    # HSIC via Gram matrices: ||X^T Y||_F^2 / (||X^T X||_F ||Y^T Y||_F)
    xty = x.transpose(0, 1) @ y
    xtx = x.transpose(0, 1) @ x
    yty = y.transpose(0, 1) @ y
    hsic_xy = (xty * xty).sum()
    hsic_xx = (xtx * xtx).sum().sqrt()
    hsic_yy = (yty * yty).sum().sqrt()
    return hsic_xy / (hsic_xx * hsic_yy + eps)


def first_order_change(x_in: torch.Tensor, x_out: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """PPCL first-order signal: relative magnitude of what a block adds to its input.

    Small value => block barely moves its input => strong merge/drop candidate.
    """
    delta = (x_out - x_in).float().norm()
    base = x_in.float().norm() + eps
    return delta / base


# --------------------------------------------------------------------------------------
# Activation recorder: forward hooks on every block of both lists.
# Computes io-CKA, first-order change, and adjacent-block CKA IN the hook and keeps
# running means across every forward call (all denoising steps + CFG passes), so no
# large activation tensors are retained and no single-timestep bias remains.
# --------------------------------------------------------------------------------------
class BlockActivationRecorder:
    def __init__(self, model: nn.Module, text_seq_len: int):
        self.model = model
        self.text_seq_len = text_seq_len
        # running sums keyed by (stream, index)
        self._io: Dict[Tuple[str, int], Dict[str, float]] = {}
        # running sums keyed by (stream, from_index)
        self._adj: Dict[Tuple[str, int], Dict[str, float]] = {}
        # most-recent output per block within the current forward (for adjacency)
        self._last_out: Dict[Tuple[str, int], torch.Tensor] = {}
        self._handles: List[torch.utils.hooks.RemovableHandle] = []

    def _image_part(self, stream: str, t: torch.Tensor) -> torch.Tensor:
        # single-stream tensors are concatenated [txt, img]; compare the image part
        return t if stream == "double" else t[:, self.text_seq_len:, :]

    def _make_hook(self, stream: str, index: int):
        def hook(module, args, kwargs, output):
            x_in = kwargs.get("hidden_states", args[0] if args else None)
            x_out = output[1] if stream == "double" else output
            xi = self._image_part(stream, x_in).detach()
            xo = self._image_part(stream, x_out).detach()

            io = self._io.setdefault((stream, index), {"io_cka": 0.0, "fo": 0.0, "n": 0.0})
            io["io_cka"] += float(linear_cka(xi, xo))
            io["fo"] += float(first_order_change(xi, xo))
            io["n"] += 1.0

            prev = self._last_out.get((stream, index - 1))
            if index > 0 and prev is not None:
                a = self._adj.setdefault((stream, index - 1), {"cka": 0.0, "n": 0.0})
                a["cka"] += float(linear_cka(prev, xo))
                a["n"] += 1.0
            self._last_out[(stream, index)] = xo

        return hook

    def __enter__(self) -> "BlockActivationRecorder":
        for i, block in enumerate(self.model.transformer_blocks):
            self._handles.append(block.register_forward_hook(self._make_hook("double", i), with_kwargs=True))
        for i, block in enumerate(self.model.single_transformer_blocks):
            self._handles.append(block.register_forward_hook(self._make_hook("single", i), with_kwargs=True))
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._last_out.clear()

    def per_block_stats(self) -> Dict[str, List[dict]]:
        out: Dict[str, List[dict]] = {"double": [], "single": []}
        for (stream, index), v in self._io.items():
            if v["n"] == 0:
                continue
            out[stream].append(
                {"index": index, "io_cka": v["io_cka"] / v["n"], "first_order_change": v["fo"] / v["n"]}
            )
        out["double"].sort(key=lambda d: d["index"])
        out["single"].sort(key=lambda d: d["index"])
        return out

    def adjacent_cka(self) -> Dict[str, List[dict]]:
        out: Dict[str, List[dict]] = {"double": [], "single": []}
        for (stream, frm), v in self._adj.items():
            if v["n"] == 0:
                continue
            out[stream].append({"from": frm, "to": frm + 1, "cka": v["cka"] / v["n"]})
        out["double"].sort(key=lambda d: d["from"])
        out["single"].sort(key=lambda d: d["from"])
        return out


# --------------------------------------------------------------------------------------
# Interval finding: contiguous runs of low-change blocks = PPCL merge candidates.
# Pure numeric, GPU-free once the per-block stats exist.
# --------------------------------------------------------------------------------------
def find_redundant_intervals(
    per_block: List[dict],
    fo_threshold: float,
    min_len: int = 2,
    protect_first: int = 1,
    protect_last: int = 1,
    stream_len: Optional[int] = None,
) -> List[List[int]]:
    """Return [start, end] intervals (inclusive) of consecutive blocks whose
    first_order_change is below `fo_threshold`. Endpoints of the stream are
    protected (first/last blocks are conservative keeps).

    An interval [s, e] is a candidate to collapse to one distilled block.
    """
    if stream_len is None:
        stream_len = max((d["index"] for d in per_block), default=-1) + 1
    low = {d["index"] for d in per_block if d["first_order_change"] < fo_threshold}
    low -= set(range(protect_first))
    low -= set(range(stream_len - protect_last, stream_len))

    intervals: List[List[int]] = []
    run: List[int] = []
    for i in range(stream_len):
        if i in low:
            run.append(i)
        else:
            if len(run) >= min_len:
                intervals.append([run[0], run[-1]])
            run = []
    if len(run) >= min_len:
        intervals.append([run[0], run[-1]])
    return intervals


def rank_droppable(per_block: List[dict]) -> List[dict]:
    """Sort blocks most->least droppable (low first-order change, high io CKA)."""
    return sorted(per_block, key=lambda d: (d["first_order_change"], -d["io_cka"]))
