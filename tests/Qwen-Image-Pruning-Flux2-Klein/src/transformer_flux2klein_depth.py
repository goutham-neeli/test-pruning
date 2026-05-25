"""
Depth-distillation wrapper for FLUX.2-Klein-base-4B.

Adds init_distill() and distill_forward() to Flux2Transformer2DModel so that
contiguous intervals of double/single blocks can be replaced by single student
blocks via non-sequential feature-alignment distillation (PPCL §3.2).

Architecture recap (Klein-base-4B):
  - transformer_blocks:        5 dual-stream Flux2TransformerBlock
  - single_transformer_blocks: 20 single-stream Flux2SingleTransformerBlock
  - inner_dim: 3072 (24 heads × 128 head_dim)
  - joint_attention_dim: 7680 (Qwen3 layers 9+18+27 stacked)
  - guidance_embeds: False  → guidance=None always
  - Modulation: shared per pass (NOT per-block) via
      double_stream_modulation_img / _txt / single_stream_modulation

State-dict key convention for the base model (unchanged pipeline):
  transformer_blocks.{0-4}.{norm1,norm1_context,attn,norm2,ff,norm2_context,ff_context}.*
  single_transformer_blocks.{0-19}.{norm,attn}.*
"""

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys, os

# Allow importing the local diffusers from the project tree
_DIFFUSERS = os.path.join(os.path.dirname(__file__), "..", "..", "..", "diffusers", "src")
if os.path.isdir(_DIFFUSERS) and _DIFFUSERS not in sys.path:
    sys.path.insert(0, _DIFFUSERS)

from diffusers.models.transformers.transformer_flux2 import Flux2Transformer2DModel


class Flux2KleinDepthDistillModel(Flux2Transformer2DModel):
    """
    Flux2Transformer2DModel subclass for PPCL depth-distillation.

    Extra attributes after init_distill():
        double_distill_blocks  (nn.ModuleList) — one student per double interval
        single_distill_blocks  (nn.ModuleList) — one student per single interval
        layer_indexs_double    list of [start, end] into transformer_blocks
        layer_indexs_single    list of [start, end] into single_transformer_blocks
    """

    # ------------------------------------------------------------------ #
    #  distillation setup                                                  #
    # ------------------------------------------------------------------ #

    def init_distill(self, layer_indexs_double=None, layer_indexs_single=None):
        """
        Prepare for depth distillation.

        Args:
            layer_indexs_double: list of [start, end] (inclusive) intervals
                over self.transformer_blocks (indices 0..num_layers-1).
            layer_indexs_single: list of [start, end] (inclusive) intervals
                over self.single_transformer_blocks (indices 0..num_single_layers-1).

        Each interval [s, e] will be compressed to a SINGLE student block
        initialised from the midpoint block of the interval (matching PPCL
        open-source Qwen-Image convention).
        """
        layer_indexs_double = layer_indexs_double or []
        layer_indexs_single = layer_indexs_single or []

        # Build student blocks for double-stream intervals
        double_students = []
        for start, end in layer_indexs_double:
            mid = (start + end) // 2
            double_students.append(copy.deepcopy(self.transformer_blocks[mid]))
        self.double_distill_blocks = nn.ModuleList(double_students)

        # Build student blocks for single-stream intervals
        single_students = []
        for start, end in layer_indexs_single:
            mid = (start + end) // 2
            single_students.append(copy.deepcopy(self.single_transformer_blocks[mid]))
        self.single_distill_blocks = nn.ModuleList(single_students)

        self.layer_indexs_double = layer_indexs_double
        self.layer_indexs_single = layer_indexs_single

        # Freeze everything, then unfreeze only the student blocks
        self.requires_grad_(False)
        self.double_distill_blocks.requires_grad_(True)
        self.single_distill_blocks.requires_grad_(True)

        self.double_distill_blocks.train()
        self.single_distill_blocks.train()

        n_double = sum(p.numel() for p in self.double_distill_blocks.parameters())
        n_single = sum(p.numel() for p in self.single_distill_blocks.parameters())
        print(
            f"[init_distill] double intervals={layer_indexs_double}, "
            f"single intervals={layer_indexs_single}\n"
            f"  trainable params: {n_double + n_single:,} "
            f"(double {n_double:,}, single {n_single:,})"
        )

    # ------------------------------------------------------------------ #
    #  distillation forward                                                #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _l2_norm_mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """L2-normalised MSE as in PPCL Eq. 6-7 (sum over last dim, mean over rest)."""
        target_norm = target.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        pred_norm = pred.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        return F.mse_loss(
            pred / pred_norm,
            (target / target_norm).detach(),
            reduction="none",
        ).sum(dim=-1).mean()

    def distill_forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        img_ids: torch.Tensor,
        txt_ids: torch.Tensor,
        guidance: torch.Tensor | None = None,
        joint_attention_kwargs: dict | None = None,
        return_dict: bool = False,
    ):
        """
        Non-sequential PPCL distillation forward pass.

        All teacher blocks run under torch.no_grad().  Only student blocks
        (double_distill_blocks / single_distill_blocks) participate in the
        computation graph so that their parameters receive gradients.

        Loss: sum of per-interval L2-normalised MSE between student output
              and teacher's output at the END of each interval.

        Returns:
            output      — tensor of shape (B, img_seq_len, in_channels);
                          not used for backprop (only loss matters for training).
            loss        — scalar tensor; the total distillation loss.
            loss_list   — list of (ehs_loss, hs_loss) float tuples per interval
                          (ehs = encoder/text stream; only present for double
                          intervals — single intervals return (hs_loss,)).
        """
        joint_attention_kwargs = joint_attention_kwargs or {}

        # ---------------------------------------------------------------- #
        # Preamble — all frozen, no grad needed                             #
        # ---------------------------------------------------------------- #
        with torch.no_grad():
            num_txt_tokens = encoder_hidden_states.shape[1]

            timestep_scaled = timestep.to(hidden_states.dtype) * 1000
            if guidance is not None:
                guidance = guidance.to(hidden_states.dtype) * 1000

            temb = self.time_guidance_embed(timestep_scaled, guidance)

            double_mod_img = self.double_stream_modulation_img(temb)
            double_mod_txt = self.double_stream_modulation_txt(temb)
            single_mod = self.single_stream_modulation(temb)

            hidden_states = self.x_embedder(hidden_states)
            encoder_hidden_states = self.context_embedder(encoder_hidden_states)

            if img_ids.ndim == 3:
                img_ids = img_ids[0]
            if txt_ids.ndim == 3:
                txt_ids = txt_ids[0]

            img_rotary = self.pos_embed(img_ids)
            txt_rotary = self.pos_embed(txt_ids)
            concat_rotary = (
                torch.cat([txt_rotary[0], img_rotary[0]], dim=0),
                torch.cat([txt_rotary[1], img_rotary[1]], dim=0),
            )

        loss = torch.tensor(0.0, device=hidden_states.device, dtype=hidden_states.dtype)
        loss_list = []

        # ---------------------------------------------------------------- #
        # Double-stream blocks                                              #
        # ---------------------------------------------------------------- #
        distill_idx = 0
        # student outputs for the current in-progress interval
        enc_hs_student: torch.Tensor | None = None
        hs_student: torch.Tensor | None = None

        for block_idx, block in enumerate(self.transformer_blocks):
            # Once all double intervals are processed, run remaining teacher
            # blocks normally so the concatenated input to single blocks is
            # correct.
            if distill_idx >= len(self.layer_indexs_double):
                with torch.no_grad():
                    encoder_hidden_states, hidden_states = block(
                        hidden_states=hidden_states,
                        encoder_hidden_states=encoder_hidden_states,
                        temb_mod_img=double_mod_img,
                        temb_mod_txt=double_mod_txt,
                        image_rotary_emb=concat_rotary,
                        joint_attention_kwargs=joint_attention_kwargs,
                    )
                continue

            interval = self.layer_indexs_double[distill_idx]

            with torch.no_grad():
                input_enc = encoder_hidden_states
                input_hs = hidden_states
                encoder_hidden_states, hidden_states = block(
                    hidden_states=input_hs,
                    encoder_hidden_states=input_enc,
                    temb_mod_img=double_mod_img,
                    temb_mod_txt=double_mod_txt,
                    image_rotary_emb=concat_rotary,
                    joint_attention_kwargs=joint_attention_kwargs,
                )

            # At the START of an interval: launch the student on teacher input
            if interval[0] == block_idx:
                student = self.double_distill_blocks[distill_idx]
                enc_hs_student, hs_student = student(
                    hidden_states=input_hs,
                    encoder_hidden_states=input_enc,
                    temb_mod_img=double_mod_img,
                    temb_mod_txt=double_mod_txt,
                    image_rotary_emb=concat_rotary,
                    joint_attention_kwargs=joint_attention_kwargs,
                )

            # At the END of an interval: compute the distillation loss
            if interval[1] == block_idx:
                ehs_loss = self._l2_norm_mse(enc_hs_student, encoder_hidden_states)
                hs_loss = self._l2_norm_mse(hs_student, hidden_states)
                interval_loss = ehs_loss + hs_loss
                loss = loss + interval_loss
                loss_list.append((ehs_loss.item(), hs_loss.item()))
                enc_hs_student = None
                hs_student = None
                distill_idx += 1

        # ---------------------------------------------------------------- #
        # Concatenate text + image streams for single blocks                #
        # ---------------------------------------------------------------- #
        with torch.no_grad():
            hidden_states = torch.cat([encoder_hidden_states, hidden_states], dim=1)

        # ---------------------------------------------------------------- #
        # Single-stream blocks                                              #
        # ---------------------------------------------------------------- #
        distill_idx = 0
        hs_student_single: torch.Tensor | None = None

        for block_idx, block in enumerate(self.single_transformer_blocks):
            if distill_idx >= len(self.layer_indexs_single):
                with torch.no_grad():
                    hidden_states = block(
                        hidden_states=hidden_states,
                        encoder_hidden_states=None,
                        temb_mod=single_mod,
                        image_rotary_emb=concat_rotary,
                        joint_attention_kwargs=joint_attention_kwargs,
                    )
                continue

            interval = self.layer_indexs_single[distill_idx]

            with torch.no_grad():
                input_hs = hidden_states
                hidden_states = block(
                    hidden_states=input_hs,
                    encoder_hidden_states=None,
                    temb_mod=single_mod,
                    image_rotary_emb=concat_rotary,
                    joint_attention_kwargs=joint_attention_kwargs,
                )

            if interval[0] == block_idx:
                student = self.single_distill_blocks[distill_idx]
                hs_student_single = student(
                    hidden_states=input_hs,
                    encoder_hidden_states=None,
                    temb_mod=single_mod,
                    image_rotary_emb=concat_rotary,
                    joint_attention_kwargs=joint_attention_kwargs,
                )

            if interval[1] == block_idx:
                hs_loss = self._l2_norm_mse(hs_student_single, hidden_states)
                loss = loss + hs_loss
                loss_list.append((hs_loss.item(),))
                hs_student_single = None
                distill_idx += 1

        # ---------------------------------------------------------------- #
        # Output (not used for training loss; included for API consistency) #
        # ---------------------------------------------------------------- #
        with torch.no_grad():
            hidden_states = hidden_states[:, num_txt_tokens:, :]
            hidden_states = self.norm_out(hidden_states, temb)
            output = self.proj_out(hidden_states)

        if not return_dict:
            return (output,), loss, loss_list
        return output, loss, loss_list

    # ------------------------------------------------------------------ #
    #  checkpoint save helpers                                             #
    # ------------------------------------------------------------------ #

    def save_distill_blocks(self, path: str):
        """Save only the student block state-dicts (double + single)."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        state = {
            "double_distill_blocks": self.double_distill_blocks.state_dict(),
            "single_distill_blocks": self.single_distill_blocks.state_dict(),
            "layer_indexs_double": self.layer_indexs_double,
            "layer_indexs_single": self.layer_indexs_single,
        }
        torch.save(state, path)

    @classmethod
    def load_distill_blocks(cls, model: "Flux2KleinDepthDistillModel", path: str):
        """Reload student block weights into an already-init_distill()-ed model."""
        state = torch.load(path, map_location="cpu")
        model.double_distill_blocks.load_state_dict(state["double_distill_blocks"])
        model.single_distill_blocks.load_state_dict(state["single_distill_blocks"])
        return model
