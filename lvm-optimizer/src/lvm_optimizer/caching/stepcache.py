"""caching/stepcache.py — step_cache lever + its config (sub1s_spec.md §4.F1).

Same math, same numerics as ``fora`` (``caching/fora.py``): an interval schedule
decides, per denoising step, whether to recompute the transformer or reuse the
previous compute step's output. The difference is *where* that decision lives.

FoRA wraps **every block's** ``forward`` with a Python ``if cache_schedule[step]:
... else: ...`` branch (fact sub1s_spec.md §1.8) — under ``torch.compile`` or a
CUDA-graph capture, that data-dependent branch *inside* the compiled/captured region
is either a graph break (``fullgraph=True`` raises) or gets silently baked into
whichever branch was taken during capture (cudagraph — wrong on the steps that take
the other branch). step_cache moves the *entire* skip/compute decision to the single
``transformer.forward`` call boundary, so the repeated-block region called through
``transformer._lvmo_blocks_forward`` is a **pure tensor function** with zero Python
branching inside it — safe to ``torch.compile(fullgraph=True)`` or CUDA-graph-capture
(``compiler/cudagraph.py``) once and reuse the same graph for every call.

Numerical equivalence with FoRA: on a reuse step, FoRA's block-level branches return
each block's *stale* (cached) output verbatim, so the concatenated post-blocks hidden
state used by the top-level forward is byte-identical to whatever it was at the last
compute step; only ``norm_out``/``proj_out`` (which depend on the *current* step's
fresh ``temb``) are recomputed. step_cache reproduces exactly that: it stashes the
post-blocks, pre-``norm_out``, image-token hidden state on every compute step and,
on a reuse step, recomputes only ``temb`` -> ``norm_out(cached, temb)`` -> ``proj_out``.
Same inputs, same ops, same order => same floats.

The duplicated-forward-body approach (``_full_forward`` / ``_blocks_forward`` below)
is acceptable only because the vendored diffusers tree
(``/home/gtm/2026/mmdit_pruning/diffusers``) is version-pinned; the apply-time guard
in :func:`step_cache` asserts the transformer's class name before any of this runs,
and falls back to a warn + no-op otherwise.

torch/diffusers are imported inside functions only (plan §13.1) — this module (and
installing the lever) never needs torch; the mirrored-forward helpers import it
lazily, right before use, exactly like the real ``Flux2Transformer2DModel.forward``
would.
"""

from __future__ import annotations

import functools
import warnings
from dataclasses import dataclass
from typing import Any, Callable, ClassVar, Dict, List, Optional

from ..config import CacherConfig
from ..registry import register_lever


@dataclass
class StepCache(CacherConfig):
    lever_name: ClassVar[str] = "step_cache"
    # cache_interval / start_step / end_step inherited from CacherConfig unchanged
    # (end_step stays unused by the schedule, exactly like FoRA — see
    # get_cache_schedule below — so the two levers stay numerically comparable,
    # sub1s_spec.md §7 validation step 3: "vs fora: same output, lower latency").
    # Only the CFG call-count default differs: Klein's separate-call CFG makes 2
    # transformer forwards/denoise step the common case (fact sub1s_spec.md §1.1).
    backbone_calls_per_step: int = 2


@register_lever(
    category="cacher",
    name="step_cache",
    config_cls=StepCache,
    status="experimental",
    supported_torch=">=2.8",
)
def step_cache(pipe, cfg: StepCache, ctx):
    """Install step_cache on ``pipe`` (see :func:`apply_step_cache`).

    Same schedule/numerics as ``fora`` (mutually exclusive with it — the
    orchestrator rejects the combo, sub1s_spec.md §5), but the compute/reuse
    decision lives at ``transformer.forward`` instead of inside every block, so the
    block region stays a graph-break-free tensor function — see the module
    docstring and ``docs/levers/stepcache_cudagraph.md`` for the full argument.
    Composes with ``compile`` (regional block compile sees a clean graph) and is
    the intended caching partner for the ``cudagraph`` lever, which prefers to
    capture the ``_lvmo_blocks_forward`` seam this lever installs.

    Apply-time guard: duplicating ``Flux2Transformer2DModel.forward``'s body (see
    ``_full_forward``/``_blocks_forward`` below) is only valid for that exact class
    (the vendored diffusers tree is version-pinned, sub1s_spec.md §4F1) — a
    different transformer class warns and is left untouched (best-effort, plan §2).
    """
    transformer = getattr(pipe, "transformer", None)
    if transformer is None:
        warnings.warn(
            "step_cache: pipe has no 'transformer' attribute; skipping (no-op).",
            stacklevel=2,
        )
        return pipe
    if type(transformer).__name__ != "Flux2Transformer2DModel":
        warnings.warn(
            "step_cache duplicates Flux2Transformer2DModel.forward's body "
            "(sub1s_spec.md §4F1) via the transformer's own submodules, so it only "
            f"knows that class's structure; got {type(transformer).__name__!r}. "
            "Skipping (no-op).",
            stacklevel=2,
        )
        return pipe

    apply_step_cache(
        pipe,
        interval=cfg.cache_interval,
        start_step=cfg.start_step,
        backbone_calls_per_step=cfg.backbone_calls_per_step,
    )
    return pipe


def apply_step_cache(
    pipe, interval: int, start_step: int, backbone_calls_per_step: int = 2
) -> "StepCacheHelper":
    """
    Apply step_cache to the given diffusion pipeline.

    Parameters
    ----------
    pipe : Any
        The diffusers pipeline. :class:`StepCacheHelper` reads ``pipe.transformer``
        and ``pipe.scheduler`` from it and wraps their methods.
    interval : int
        The interval at which the transformer is recomputed.
    start_step : int
        The step at which interval caching starts (steps before it always compute).
    backbone_calls_per_step : int
        Number of backbone forward passes per diffusion step (2 under separate-call
        CFG, 1 when batched — sub1s_spec.md §2).

    Returns
    -------
    StepCacheHelper
        The helper managing the caching behavior. Also stashed on
        ``pipe.step_cache_helper``.

    Notes
    -----
    Callers using this directly (bypassing the registered ``cacher/step_cache``
    lever) are responsible for the class-name guard the lever performs — this
    function assumes ``pipe.transformer`` is a ``Flux2Transformer2DModel``.
    """
    helper = StepCacheHelper(pipe, interval, start_step, backbone_calls_per_step)
    helper.enable()
    pipe.step_cache_helper = helper
    return helper


def disable_step_cache(pipe) -> None:
    """
    Disable step_cache for the given pipeline, restoring the original forward.

    Parameters
    ----------
    pipe : Any
        The diffusers pipeline step_cache was applied to.
    """
    if hasattr(pipe, "step_cache_helper"):
        pipe.step_cache_helper.disable()
        del pipe.step_cache_helper


def reset_step_cache(pipe) -> None:
    """
    Reset step_cache (clear the hidden-state cache + step counter) for ``pipe``.

    Normally unnecessary — :class:`StepCacheHelper` auto-resets at the start of
    every generation via the ``scheduler.set_timesteps`` hook. Exposed for manual
    control (e.g. custom denoise loops that bypass ``set_timesteps``).

    Parameters
    ----------
    pipe : Any
        The diffusers pipeline step_cache was applied to.
    """
    if hasattr(pipe, "step_cache_helper"):
        pipe.step_cache_helper.reset()


class StepCacheHelper:
    """
    Cache helper for step_cache — FoRA-style scheduling, transformer-level seam.

    Parameters
    ----------
    pipe : Any
        The diffusers pipeline to wrap.
    interval : int
        The interval at which the transformer is recomputed.
    start_step : int
        The step at which interval caching starts.
    backbone_calls_per_step : int
        Number of backbone forward passes per diffusion step (e.g. 2 for CFG).
    """

    def __init__(
        self, pipe: Any, interval: int, start_step: int, backbone_calls_per_step: int = 2
    ) -> None:
        self.pipe = pipe
        self.transformer = pipe.transformer
        self.interval = interval
        self.start_step = start_step
        self.backbone_calls_per_step = backbone_calls_per_step

        # 1 = compute this step, 0 = reuse the last compute step's hidden state.
        self.cache_schedule: List[int] = []
        self.step: int = 0
        self._forward_call_count: int = 0
        # The call-parity (0=cond, 1=uncond under separate-call CFG) of whichever
        # call is currently in flight — set by wrapped_forward right before it
        # invokes `_lvmo_compute_forward`, so `_full_forward` (which has no other way
        # to learn the parity, since it must keep `_lvmo_compute_forward`'s call
        # signature identical to the original `transformer.forward`) can read it.
        self.current_parity: int = 0

        # Original methods, for disable()/restore.
        self.transformer_forward: Optional[Callable] = None
        self.scheduler_set_timesteps: Optional[Callable] = None
        # Whether this helper installed `_lvmo_compute_forward` itself (vs. it
        # already being present from an earlier lever) — only what we installed
        # gets torn down on disable().
        self._installed_compute_forward: bool = False

        # Post-blocks, pre-norm_out, image-token hidden state, keyed by call parity.
        self._hidden_cache: Dict[int, Any] = {}

    def get_cache_schedule(self, num_steps: int) -> list[int]:
        """
        Get the cache schedule for the given number of steps.

        Identical to ``fora.CacheHelper.get_cache_schedule`` (byte-for-byte the same
        algorithm) so the two levers are numerically comparable per step
        (sub1s_spec.md §7 validation order: "+step_cache (vs fora: same output,
        lower latency)"). ``end_step`` is intentionally not used here, matching
        FoRA and the ``CacherConfig.end_step`` docstring ("unused by FORA").

        Parameters
        ----------
        num_steps : int
            The number of inference steps.

        Returns
        -------
        List[int]
            Cache schedule (1=compute step, 0=reuse cached step).
        """
        cache_schedule = [1] * min(self.start_step, num_steps)
        num_remaining_steps = num_steps - self.start_step
        cache_schedule += [0] * num_remaining_steps
        for i in range(self.start_step, num_steps, self.interval):
            cache_schedule[i] = 1
        return cache_schedule

    def enable(self) -> None:
        """Enable caching by wrapping the scheduler and the transformer."""
        self.reset()
        self.wrap_scheduler(self.pipe)
        self.wrap_transformer(self.transformer)

    def disable(self) -> None:
        """Disable caching by restoring the scheduler/transformer and removing the
        seams this helper installed (``_lvmo_blocks_forward``, and
        ``_lvmo_compute_forward`` only if this helper was the one that set it)."""
        if self.scheduler_set_timesteps:
            self.pipe.scheduler.set_timesteps = self.scheduler_set_timesteps
        if self.transformer_forward:
            self.transformer.forward = self.transformer_forward
        if hasattr(self.transformer, "_lvmo_blocks_forward"):
            del self.transformer._lvmo_blocks_forward
        if self._installed_compute_forward and hasattr(self.transformer, "_lvmo_compute_forward"):
            del self.transformer._lvmo_compute_forward
        self.reset()

    def wrap_scheduler(self, pipe: Any) -> None:
        """
        Wrap ``scheduler.set_timesteps`` to reset the cache and (re)build the
        schedule at the start of every generation.

        Chain-safe (keeps and calls the previous ``set_timesteps``) and otherwise
        identical to ``fora.CacheHelper.wrap_scheduler`` — see that docstring for
        why this hook (rather than ``pipe.__call__``) is the reliable
        per-generation reset point (sub1s_spec.md §2).

        Parameters
        ----------
        pipe : Any
            The diffusers pipeline whose scheduler is wrapped.
        """
        scheduler = pipe.scheduler
        set_timesteps = scheduler.set_timesteps
        self.scheduler_set_timesteps = set_timesteps

        @functools.wraps(set_timesteps)
        def wrapped_set_timesteps(*args, **kwargs):  # noqa: ANN201
            result = set_timesteps(*args, **kwargs)
            self.reset()
            self.cache_schedule = self.get_cache_schedule(len(scheduler.timesteps))
            return result

        scheduler.set_timesteps = wrapped_set_timesteps

    def wrap_transformer(self, transformer: Any) -> None:
        """
        Install the block seam + the compute-path seam, then replace
        ``transformer.forward`` with the compute/reuse dispatcher.

        Parameters
        ----------
        transformer : Any
            The ``Flux2Transformer2DModel`` instance (asserted by the caller).
        """
        transformer_forward = transformer.forward
        self.transformer_forward = transformer_forward

        # The seam cudagraph prefers to capture (sub1s_spec.md §4F2): a pure
        # tensor->tensor function, no Python branching, built fresh on every
        # apply so it always reflects *this* helper's cache stashing.
        transformer._lvmo_blocks_forward = _make_blocks_forward(transformer)

        # Compute-path chaining contract (sub1s_spec.md §2): initialize the
        # whole-forward seam if no earlier lever already installed one. step_cache
        # is the primary implementer of this contract — its own capturing mirror
        # (`_full_forward`) *is* "the pre-wrap forward" here: it reproduces the
        # original computation exactly (mirrors transformer_flux2.py's forward
        # 1:1, see `_full_forward`'s docstring) and additionally stashes the
        # post-blocks hidden state, which is what makes a later reuse step
        # possible. Numerically nothing differs from calling the untouched
        # original. Called via getattr() at call time (not closed over) so a later
        # lever (cudagraph) can swap this attribute for a captured-graph replay.
        if not hasattr(transformer, "_lvmo_compute_forward"):
            def _compute_forward(*args, **kwargs):  # noqa: ANN202
                return _full_forward(transformer, self, self.current_parity, *args, **kwargs)

            transformer._lvmo_compute_forward = _compute_forward
            self._installed_compute_forward = True

        @functools.wraps(transformer_forward)
        def wrapped_forward(*args, **kwargs):  # noqa: ANN201
            import torch

            if torch.is_grad_enabled():
                # Safety: never serve/store cache entries for a grad-enabled call
                # (training/grad-check paths) — run the real, uncached forward.
                return transformer_forward(*args, **kwargs)

            # The schedule is normally built/reset by the scheduler.set_timesteps
            # hook; this is a fallback for custom loops that bypass it (mirrors
            # fora.CacheHelper.wrap_transformer).
            if not self.cache_schedule:
                self.cache_schedule = self.get_cache_schedule(len(self.pipe.scheduler.timesteps))

            parity = self._forward_call_count
            self.current_parity = parity

            if self.cache_schedule[self.step]:
                result = getattr(transformer, "_lvmo_compute_forward")(*args, **kwargs)
            else:
                result = _reuse_forward(transformer, self, parity, *args, **kwargs)

            self._forward_call_count += 1
            if self._forward_call_count >= self.backbone_calls_per_step:
                self._forward_call_count = 0
                self.step += 1
            return result

        transformer.forward = wrapped_forward

    def stash(self, parity: int, hidden_states: Any) -> None:
        """Store the post-blocks, pre-norm_out, image-token hidden state for this
        call's parity (called from ``_full_forward`` on every compute step)."""
        self._hidden_cache[parity] = hidden_states

    def cached_hidden(self, parity: int) -> Optional[Any]:
        """Return the last-stashed hidden state for ``parity``, or ``None``."""
        return self._hidden_cache.get(parity)

    def reset(self) -> None:
        """Clear the hidden-state cache and reset step/call counters."""
        self._hidden_cache.clear()
        self.step = 0
        self._forward_call_count = 0
        self.current_parity = 0


# --------------------------------------------------------------------------- #
# The mirrored forward body (sub1s_spec.md §4F1). Mirrors
# Flux2Transformer2DModel.forward, transformer_flux2.py L784-L907, by calling the
# transformer's own submodules directly. Acceptable only because the vendored
# diffusers tree is version-pinned (see the module docstring and the class-name
# guard in `step_cache()` above).
# --------------------------------------------------------------------------- #
def _make_blocks_forward(transformer: Any) -> Callable:
    """Build the ``_lvmo_blocks_forward`` closure installed on ``transformer``."""

    def _lvmo_blocks_forward(
        hidden_states,
        encoder_hidden_states,
        double_mod_img,
        double_mod_txt,
        single_mod,
        rotary,
        joint_attention_kwargs,
    ):
        return _blocks_forward(
            transformer,
            hidden_states,
            encoder_hidden_states,
            double_mod_img,
            double_mod_txt,
            single_mod,
            rotary,
            joint_attention_kwargs,
        )

    return _lvmo_blocks_forward


def _blocks_forward(
    transformer,
    hidden_states,
    encoder_hidden_states,
    double_mod_img,
    double_mod_txt,
    single_mod,
    rotary,
    joint_attention_kwargs,
):
    """The blocks-only portion of the forward body (transformer_flux2.py
    L854-L898): double-stream blocks -> concat text+image streams -> single-stream
    blocks -> drop the text tokens back off. A pure tensor->tensor function of its
    arguments (no cache/step state touched) — this is exactly the seam
    ``compiler/cudagraph.py`` prefers to capture (sub1s_spec.md §4F2), and the seam
    ``torch.compile`` sees no Python branching in either.

    Skips the ``gradient_checkpointing`` branch of the original: this seam is only
    ever reached with ``torch.is_grad_enabled() is False`` (``wrapped_forward``
    above routes grad-enabled calls straight to the real, uncached
    ``transformer.forward``).
    """
    import torch

    num_txt_tokens = encoder_hidden_states.shape[1]

    # transformer_flux2.py L854-874
    for block in transformer.transformer_blocks:
        encoder_hidden_states, hidden_states = block(
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            temb_mod_img=double_mod_img,
            temb_mod_txt=double_mod_txt,
            image_rotary_emb=rotary,
            joint_attention_kwargs=joint_attention_kwargs,
        )

    # transformer_flux2.py L876
    hidden_states = torch.cat([encoder_hidden_states, hidden_states], dim=1)

    # transformer_flux2.py L879-896
    for block in transformer.single_transformer_blocks:
        hidden_states = block(
            hidden_states=hidden_states,
            encoder_hidden_states=None,
            temb_mod=single_mod,
            image_rotary_emb=rotary,
            joint_attention_kwargs=joint_attention_kwargs,
        )

    # transformer_flux2.py L898
    return hidden_states[:, num_txt_tokens:, ...]


def _full_forward(
    transformer,
    helper: "StepCacheHelper",
    parity: int,
    hidden_states,
    encoder_hidden_states=None,
    timestep=None,
    img_ids=None,
    txt_ids=None,
    guidance=None,
    joint_attention_kwargs=None,
    return_dict=True,
):
    """Compute-step path: mirrors ``Flux2Transformer2DModel.forward`` in full
    (transformer_flux2.py L819-L907), calling the transformer's own submodules,
    then stashes the post-blocks image-token hidden state on ``helper`` under
    ``parity`` before finishing with ``norm_out``/``proj_out``. Installed as
    ``transformer._lvmo_compute_forward`` (see ``wrap_transformer`` above).

    Known limitation: the real ``forward`` is decorated with
    ``@apply_lora_scale("joint_attention_kwargs")`` (transformer_flux2.py L783),
    which sets up a PEFT LoRA scale context around the body from a
    ``joint_attention_kwargs["lora_scale"]``-style entry. Calling the submodules
    directly here bypasses that decorator. This is a no-op difference once
    ``fusion/lora_fuse`` has folded adapters into the base weights (the deployment
    target's recommended order, sub1s_spec.md §4.D) — there is no PEFT layer left
    to scale. If step_cache is used with **unfused** LoRA adapters still attached,
    a non-default per-call ``lora_scale`` will not be honored; fuse first.
    """
    import torch
    from diffusers.models.modeling_outputs import Transformer2DModelOutput

    # L821: text-token count, needed to slice the concatenated stream back apart.
    num_txt_tokens = encoder_hidden_states.shape[1]

    # L823-829: timestep/guidance embedding + the 3 modulation projections. These
    # depend only on (timestep, guidance) (fact sub1s_spec.md §1.4).
    timestep = timestep.to(hidden_states.dtype) * 1000
    if guidance is not None:
        guidance = guidance.to(hidden_states.dtype) * 1000
    temb = transformer.time_guidance_embed(timestep, guidance)
    double_mod_img = transformer.double_stream_modulation_img(temb)
    double_mod_txt = transformer.double_stream_modulation_txt(temb)
    single_mod = transformer.single_stream_modulation(temb)

    # L836-837: input projections.
    hidden_states = transformer.x_embedder(hidden_states)
    encoder_hidden_states = transformer.context_embedder(encoder_hidden_states)

    # L842-852: RoPE (txt first, then image, per the real forward's concat order).
    if img_ids.ndim == 3:
        img_ids = img_ids[0]
    if txt_ids.ndim == 3:
        txt_ids = txt_ids[0]
    image_rotary_emb = transformer.pos_embed(img_ids)
    text_rotary_emb = transformer.pos_embed(txt_ids)
    rotary = (
        torch.cat([text_rotary_emb[0], image_rotary_emb[0]], dim=0),
        torch.cat([text_rotary_emb[1], image_rotary_emb[1]], dim=0),
    )

    # L854-898, factored out as the cudagraph capture seam.
    blocks_forward = getattr(transformer, "_lvmo_blocks_forward")
    hidden_states = blocks_forward(
        hidden_states,
        encoder_hidden_states,
        double_mod_img,
        double_mod_txt,
        single_mod,
        rotary,
        joint_attention_kwargs,
    )

    # Stash the pre-norm_out image hidden state for this call's parity so a later
    # reuse step can finish with a fresh AdaLN instead of recomputing embed+blocks.
    helper.stash(parity, hidden_states)

    # L900-907: output layers + return_dict handling, identical to the real forward.
    hidden_states = transformer.norm_out(hidden_states, temb)
    output = transformer.proj_out(hidden_states)
    if not return_dict:
        return (output,)
    return Transformer2DModelOutput(sample=output)


def _reuse_forward(
    transformer,
    helper: "StepCacheHelper",
    parity: int,
    hidden_states,
    encoder_hidden_states=None,
    timestep=None,
    img_ids=None,
    txt_ids=None,
    guidance=None,
    joint_attention_kwargs=None,
    return_dict=True,
):
    """Reuse-step path: recompute only ``temb`` (transformer_flux2.py L823-829),
    then finish with a fresh ``norm_out``/``proj_out`` (L900-907) over the *stale*
    cached hidden state from this parity's last compute step. Exactly what FoRA
    produces on a cached step: blocks return stale outputs; the final AdaLN uses
    this step's fresh temb (sub1s_spec.md §4F1).
    """
    from diffusers.models.modeling_outputs import Transformer2DModelOutput

    cached_hidden = helper.cached_hidden(parity)
    if cached_hidden is None:
        # Defensive only: the schedule always computes step 0 (and every step
        # before start_step) for every call parity before any reuse step is
        # possible, so this should never trigger. Never crash — fall back to a
        # full compute instead (also (re)populates the cache for this parity).
        return _full_forward(
            transformer,
            helper,
            parity,
            hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            timestep=timestep,
            img_ids=img_ids,
            txt_ids=txt_ids,
            guidance=guidance,
            joint_attention_kwargs=joint_attention_kwargs,
            return_dict=return_dict,
        )

    timestep = timestep.to(hidden_states.dtype) * 1000
    if guidance is not None:
        guidance = guidance.to(hidden_states.dtype) * 1000
    temb = transformer.time_guidance_embed(timestep, guidance)

    hidden_states = transformer.norm_out(cached_hidden, temb)
    output = transformer.proj_out(hidden_states)
    if not return_dict:
        return (output,)
    return Transformer2DModelOutput(sample=output)
