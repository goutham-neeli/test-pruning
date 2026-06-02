"""
PPCL interval-merge depth pruning for FLUX.2-Klein-base-4B.

We SUBCLASS the real diffusers ``Flux2Transformer2DModel`` (the source of truth)
instead of forking its ~900 lines, so the architecture cannot silently drift and
the base model file stays untouched (smallest necessary change, brief guardrail).

PPCL interval-merge (user-confirmed mechanism)
----------------------------------------------
Depth pruning = collapse each *contiguous* interval ``[start, end]`` of N teacher
blocks into ONE trainable student block (initialised as a deepcopy of the
interval's middle block). The student is trained so that, fed the teacher's
interval-INPUT activations, its single-block output matches the teacher's
interval-OUTPUT activations (feature matching, L2-normalised MSE on both streams).

This is *teacher-forced* per-interval distillation: every student block sees pure
teacher activations, so all students train in ONE forward, independently, at a
SAMPLED timestep -- no backprop through the 50-step denoising chain (brief 2b).
(We intentionally omit the experimental cross-interval student-chaining path from
the original PPCL code; the loss it actually uses is the teacher-forced ``_0``
path, which is what we implement.)

Double and single streams are handled separately because Flux2 keeps two block
lists with different signatures and SHARED top-level modulation (verified against
transformer_flux2.py). See memory project_flux2_klein_pruning for the facts.

Width pruning is OUT of scope and not implemented here (brief).

GPU-FREE NOTE: nothing here runs a forward at import. ``distill_forward`` is the
training step (TODO(GPU)). ``build_pruned_model`` / state-dict assembly is pure
surgery (no forward) and is exercised by script/checks/check_roundtrip_flux2_klein.py.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from diffusers.models.transformers.transformer_flux2 import Flux2Transformer2DModel


Interval = Tuple[int, int]  # inclusive [start, end]


def feature_match_loss(student: torch.Tensor, teacher: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """PPCL feature-matching loss: L2-normalise per token, then summed-MSE, mean.

    Teacher is detached. Direction-only matching (magnitude is normalised out),
    which is what the original PPCL recovery loss uses.
    """
    with torch.no_grad():
        t = teacher.float()
        t_unit = t / (t.norm(p=2, dim=-1, keepdim=True) + eps)
    s = student.float()
    s_unit = s / (s.norm(p=2, dim=-1, keepdim=True) + eps)
    return F.mse_loss(s_unit, t_unit, reduction="none").sum(dim=-1).mean()


def plan_survivors(n_blocks: int, intervals: List[Interval]) -> List[Tuple[str, int]]:
    """Map an original block list + merge intervals to the surviving, renumbered list.

    Returns an ordered list of ("keep", original_index) | ("distill", interval_k).
    Blocks inside an interval collapse to a single "distill" entry at the interval's
    position; blocks outside any interval are kept. Order (hence residual flow) is
    preserved, which is what keeps the pruned checkpoint reloadable.
    """
    in_interval: Dict[int, int] = {}
    for k, (s, e) in enumerate(intervals):
        for j in range(s, e + 1):
            in_interval[j] = k

    plan: List[Tuple[str, int]] = []
    emitted: set = set()
    for i in range(n_blocks):
        if i in in_interval:
            k = in_interval[i]
            if k not in emitted:
                plan.append(("distill", k))
                emitted.add(k)
            # subsequent blocks of this interval are merged away
        else:
            plan.append(("keep", i))
    return plan


def _validate_intervals(intervals: List[Interval], n_blocks: int, name: str) -> None:
    last_end = -1
    for s, e in intervals:
        if not (0 <= s <= e < n_blocks):
            raise ValueError(f"{name} interval [{s},{e}] out of range for {n_blocks} blocks")
        if s <= last_end:
            raise ValueError(f"{name} intervals must be sorted and non-overlapping; got start {s} after {last_end}")
        last_end = e


class Flux2KleinPruningTransformer(Flux2Transformer2DModel):
    """Flux2 transformer with PPCL interval-merge distillation hooks."""
    
    _supports_gradient_checkpointing = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.gradient_checkpointing = False
        # When True, calling the module (i.e. self(...) / DDP forward) dispatches to
        # distill_forward and returns (loss, loss_list). This is what lets the trainer
        # call the *DDP-wrapped* model so gradients are synchronised across ranks and
        # accelerate's autocast wrapper is applied (see distill_forward bf16 note).
        self._distill_mode = False

    def forward(self, *args, **kwargs):
        """Dispatch to distill_forward during distillation training, else the base forward.

        The trainer must call the prepared (DDP-wrapped) model so that (a) DDP runs its
        forward pre/post hooks and all-reduces the student gradients, and (b) accelerate's
        mixed-precision autocast (patched onto forward) is active. Calling
        ``model.module.distill_forward`` directly bypasses BOTH, which on multi-GPU breaks
        gradient sync and runs the student in raw bf16 (no autocast) -- see bf16 note below.
        """
        if self._distill_mode and self.training:
            kwargs.pop("return_dict", None)
            return self.distill_forward(*args, **kwargs)
        return super().forward(*args, **kwargs)

    def init_distill(self, double_intervals: List[Interval], single_intervals: List[Interval]) -> None:
        """Create one trainable student block per interval; freeze everything else."""
        _validate_intervals(double_intervals, len(self.transformer_blocks), "double")
        _validate_intervals(single_intervals, len(self.single_transformer_blocks), "single")

        self.double_intervals = [tuple(iv) for iv in double_intervals]
        self.single_intervals = [tuple(iv) for iv in single_intervals]

        self.double_distill_blocks = nn.ModuleList(
            [copy.deepcopy(self.transformer_blocks[(s + e) // 2]) for (s, e) in self.double_intervals]
        )
        self.single_distill_blocks = nn.ModuleList(
            [copy.deepcopy(self.single_transformer_blocks[(s + e) // 2]) for (s, e) in self.single_intervals]
        )

        # freeze teacher, train only students
        self.requires_grad_(False)
        self.eval()
        self.double_distill_blocks.requires_grad_(True).train()
        self.single_distill_blocks.requires_grad_(True).train()

        # quick lookup: interval start -> (k, end)
        self._double_start = {s: (k, e) for k, (s, e) in enumerate(self.double_intervals)}
        self._single_start = {s: (k, e) for k, (s, e) in enumerate(self.single_intervals)}
        self._double_end = {e: k for k, (s, e) in enumerate(self.double_intervals)}
        self._single_end = {e: k for k, (s, e) in enumerate(self.single_intervals)}

    def _gradient_checkpointing_func_double(self, block, *args):
        """Apply gradient checkpointing to double transformer blocks.
        
        Double blocks expect: hidden_states, encoder_hidden_states, temb_mod_img, temb_mod_txt, image_rotary_emb, joint_attention_kwargs
        """
        def custom_forward(hidden_states, encoder_hidden_states, temb_mod_img, temb_mod_txt, image_rotary_emb, joint_attention_kwargs):
            return block(
                hidden_states=hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                temb_mod_img=temb_mod_img,
                temb_mod_txt=temb_mod_txt,
                image_rotary_emb=image_rotary_emb,
                joint_attention_kwargs=joint_attention_kwargs,
            )
        return checkpoint(custom_forward, *args, use_reentrant=False)

    def _gradient_checkpointing_func_single(self, block, *args):
        """Apply gradient checkpointing to single transformer blocks.
        
        Single blocks expect: hidden_states, encoder_hidden_states, temb_mod, image_rotary_emb, joint_attention_kwargs
        (encoder_hidden_states is None for single blocks but still required as positional arg)
        """
        def custom_forward(hidden_states, encoder_hidden_states, temb_mod, image_rotary_emb, joint_attention_kwargs):
            return block(
                hidden_states=hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                temb_mod=temb_mod,
                image_rotary_emb=image_rotary_emb,
                joint_attention_kwargs=joint_attention_kwargs,
            )
        return checkpoint(custom_forward, *args, use_reentrant=False)

    def enable_gradient_checkpointing(self):
        """Enable gradient checkpointing for memory efficiency."""
        self.gradient_checkpointing = True

    def distill_parameters(self):
        return list(self.double_distill_blocks.parameters()) + list(self.single_distill_blocks.parameters())

    def _run_student_double(self, block, hs_in, ehs_in, mod_img, mod_txt, rope, kwargs):
        if torch.is_grad_enabled() and self.gradient_checkpointing:
            return self._gradient_checkpointing_func_double(block, hs_in, ehs_in, mod_img, mod_txt, rope, kwargs)
        return block(
            hidden_states=hs_in, encoder_hidden_states=ehs_in,
            temb_mod_img=mod_img, temb_mod_txt=mod_txt,
            image_rotary_emb=rope, joint_attention_kwargs=kwargs,
        )

    def _run_student_single(self, block, cat_in, mod, rope, kwargs):
        if torch.is_grad_enabled() and self.gradient_checkpointing:
            return self._gradient_checkpointing_func_single(block, cat_in, None, mod, rope, kwargs)
        return block(
            hidden_states=cat_in, encoder_hidden_states=None,
            temb_mod=mod, image_rotary_emb=rope, joint_attention_kwargs=kwargs,
        )

    @torch.no_grad()
    def _embed(self, hidden_states, encoder_hidden_states, timestep, img_ids, txt_ids, guidance):
        """
        Shared front-end (input projections, modulation, rope) -- teacher, no grad.
        
        The time_guidance_embed forward does:
          1. timesteps_proj = self.time_proj(timestep)  # outputs float32
          2. timesteps_emb = self.timestep_embedder(timesteps_proj.to(timestep.dtype))
        
        Since our model weights are in dtype (e.g., bfloat16), we need timestep.dtype == model dtype
        so that timesteps_proj.to(timestep.dtype) converts to the model's dtype.
        """
        # Cast timestep and guidance to the model's dtype (hidden_states.dtype)
        # This ensures time_guidance_embed internal conversion works correctly
        timestep = timestep.to(hidden_states.dtype) * 1000.0
        if guidance is not None:
            guidance = guidance.to(hidden_states.dtype) * 1000.0
        else:
            guidance = None
        
        temb = self.time_guidance_embed(timestep, guidance)
        # temb is now in the model's dtype (e.g., bfloat16)

        mod_img = self.double_stream_modulation_img(temb)
        mod_txt = self.double_stream_modulation_txt(temb)
        single_mod = self.single_stream_modulation(temb)

        hidden_states = self.x_embedder(hidden_states)
        encoder_hidden_states = self.context_embedder(encoder_hidden_states)

        if img_ids.ndim == 3:
            img_ids = img_ids[0]
        if txt_ids.ndim == 3:
            txt_ids = txt_ids[0]
        image_rotary_emb = self.pos_embed(img_ids)
        text_rotary_emb = self.pos_embed(txt_ids)
        rope = (
            torch.cat([text_rotary_emb[0], image_rotary_emb[0]], dim=0),
            torch.cat([text_rotary_emb[1], image_rotary_emb[1]], dim=0),
        )
        return hidden_states, encoder_hidden_states, mod_img, mod_txt, single_mod, rope

    def distill_forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor = None,
        timestep: torch.LongTensor = None,
        img_ids: torch.Tensor = None,
        txt_ids: torch.Tensor = None,
        guidance: torch.Tensor = None,
        joint_attention_kwargs: Optional[Dict[str, Any]] = None,
    ):
        """One distillation step at a sampled timestep. Returns (loss, loss_list).

        Teacher trajectory runs under no_grad; each student block runs WITH grad on
        the teacher's interval-input and is matched to the teacher's interval-output.
        """
        kwargs = joint_attention_kwargs or {}
        hs, ehs, mod_img, mod_txt, single_mod, rope = self._embed(
            hidden_states, encoder_hidden_states, timestep, img_ids, txt_ids, guidance
        )

        loss = hs.new_zeros((), dtype=torch.float32)
        loss_list: List[dict] = []
        pending_double: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}

        # ---- double stream ----
        ehs_t, hs_t = ehs, hs
        for i in range(len(self.transformer_blocks)):
            ehs_in, hs_in = ehs_t, hs_t
            if i in self._double_start:
                k, _ = self._double_start[i]
                ehs_s, hs_s = self._run_student_double(
                    self.double_distill_blocks[k], hs_in, ehs_in, mod_img, mod_txt, rope, kwargs
                )
                pending_double[k] = (ehs_s, hs_s)
            with torch.no_grad():
                ehs_t, hs_t = self.transformer_blocks[i](
                    hidden_states=hs_in, encoder_hidden_states=ehs_in,
                    temb_mod_img=mod_img, temb_mod_txt=mod_txt,
                    image_rotary_emb=rope, joint_attention_kwargs=kwargs,
                )
            if i in self._double_end:
                k = self._double_end[i]
                ehs_s, hs_s = pending_double.pop(k)
                ehs_loss = feature_match_loss(ehs_s, ehs_t)
                hs_loss = feature_match_loss(hs_s, hs_t)
                loss = loss + ehs_loss + hs_loss
                loss_list.append({"stream": "double", "interval": self.double_intervals[k],
                                  "ehs_loss": float(ehs_loss), "hs_loss": float(hs_loss)})

        # ---- single stream (operates on concatenated [txt, img]) ----
        cat_t = torch.cat([ehs_t, hs_t], dim=1)
        pending_single: Dict[int, torch.Tensor] = {}
        for i in range(len(self.single_transformer_blocks)):
            cat_in = cat_t
            if i in self._single_start:
                k, _ = self._single_start[i]
                pending_single[k] = self._run_student_single(
                    self.single_distill_blocks[k], cat_in, single_mod, rope, kwargs
                )
            with torch.no_grad():
                cat_t = self.single_transformer_blocks[i](
                    hidden_states=cat_in, encoder_hidden_states=None,
                    temb_mod=single_mod, image_rotary_emb=rope, joint_attention_kwargs=kwargs,
                )
            if i in self._single_end:
                k = self._single_end[i]
                cat_s = pending_single.pop(k)
                s_loss = feature_match_loss(cat_s, cat_t)
                loss = loss + s_loss
                loss_list.append({"stream": "single", "interval": self.single_intervals[k],
                                  "loss": float(s_loss)})

        return loss, loss_list

    # ----------------------------------------------------------------------------------
    # State-dict surgery (no forward): assemble the pruned, contiguously-renumbered model.
    # ----------------------------------------------------------------------------------
    def assemble_pruned_state_dict(self) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
        """Build the pruned model's state_dict + config (kept teacher blocks + trained
        student blocks, renumbered contiguously). Pure tensor remap, no compute."""
        double_plan = plan_survivors(len(self.transformer_blocks), self.double_intervals)
        single_plan = plan_survivors(len(self.single_transformer_blocks), self.single_intervals)

        sd = self.state_dict()
        block_prefixes = ("transformer_blocks.", "single_transformer_blocks.",
                          "double_distill_blocks.", "single_distill_blocks.")
        new_sd: Dict[str, torch.Tensor] = {
            key: val for key, val in sd.items() if not key.startswith(block_prefixes)
        }

        def remap(plan, kept_prefix, distill_prefix, dst_prefix):
            for new_idx, (kind, ref) in enumerate(plan):
                src = f"{kept_prefix}{ref}." if kind == "keep" else f"{distill_prefix}{ref}."
                for key, val in sd.items():
                    if key.startswith(src):
                        new_sd[f"{dst_prefix}{new_idx}.{key[len(src):]}"] = val

        remap(double_plan, "transformer_blocks.", "double_distill_blocks.", "transformer_blocks.")
        remap(single_plan, "single_transformer_blocks.", "single_distill_blocks.", "single_transformer_blocks.")

        new_config = dict(self.config)
        new_config["num_layers"] = len(double_plan)
        new_config["num_single_layers"] = len(single_plan)
        return new_sd, new_config

    def build_pruned_model(self, dtype: Optional[torch.dtype] = None) -> Tuple[Flux2Transformer2DModel, Dict[str, Any]]:
        """Return a fresh base-class Flux2Transformer2DModel loaded with the pruned
        weights (strict=True => proves no missing/unexpected keys).

        ``from_config`` instantiates in the default float32, and ``load_state_dict``
        copies the (e.g. bf16) source tensors INTO those float32 params -- the
        destination dtype wins, so without this the pruned model would be float32
        (~2x the size on disk). Pass ``dtype`` (e.g. torch.bfloat16) to cast the
        empty model BEFORE loading so the weights stay in the intended dtype.
        """
        new_sd, new_config = self.assemble_pruned_state_dict()
        model = Flux2Transformer2DModel.from_config(new_config)
        if dtype is not None:
            model = model.to(dtype=dtype)
        missing, unexpected = model.load_state_dict(new_sd, strict=False)
        if missing or unexpected:
            raise RuntimeError(f"pruned state-dict mismatch: missing={missing[:5]}... unexpected={unexpected[:5]}...")
        return model, new_config
