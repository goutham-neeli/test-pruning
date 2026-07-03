"""caching/cfgcache.py — CFG uncond-reuse caching lever (sub1s_spec.md §4.B1).

Under separate-call classifier-free guidance the denoise loop makes **two**
sequential ``self.transformer(...)`` calls per step — cond, then uncond — and
combines them as ``neg + guidance_scale * (pos - neg)`` (sub1s_spec.md §1.1). The
uncond branch is always the constant ``""`` prompt (fact §1.3): its prediction is a
smooth, slowly evolving function of the timestep alone, so reusing it across a
handful of adjacent steps introduces only a small, well-understood error.

**Why this is near-lossless, not lossless**: the CFG combine only ever *uses* the
uncond prediction through the difference term ``guidance_scale * (pos - neg)``.
Freezing ``neg`` for a few steps means that difference is computed against a
slightly stale uncond estimate instead of a fresh one — the stale-uncond error
enters the final noise prediction **only** through that difference term, scaled by
``1/guidance_scale`` relative to the (always freshly computed) cond term. It never
touches the cond branch, the schedule, or anything else in the loop. This is the
same accuracy argument as FoRA/ControlNetCache reuse, applied to one specific
branch of one specific call.

Structural sibling of :mod:`caching.controlnet` and :mod:`caching.fora` (read those
first): the same chained ``scheduler.set_timesteps`` reset hook and the same
call-parity trick (``call_count % backbone_calls_per_step``) to tell cond and
uncond calls apart. It differs in two ways:

1. **Only the uncond branch is ever skipped.** The cond call (parity != the
   configured ``uncond_call_index``) always calls through — there is nothing to
   cache there because losslessly nothing would be saved by caching a call that
   changes prompt/content every generation.
2. **The compute-path chaining contract** (sub1s_spec.md §2): this is the first
   lever in this tree to *sometimes skip* a transformer forward entirely rather
   than always compute-and-maybe-discard, so it routes real compute through
   ``transformer._lvmo_compute_forward`` (initialized to the pre-wrap ``forward``
   if no earlier lever installed one), resolved via ``getattr`` **at call time** —
   never captured in the wrapper's closure — so a later lever (e.g. a manual
   cudagraph capture) can swap in a replay-based compute path underneath this
   wrapper without cfg_cache needing to know about it.

Recommended guard rails (documented in ``docs/levers/cfg.md``): ``start_step≈4``
(don't cache before the trajectory has settled) and ``end_step≈steps-2`` (always
recompute uncond fresh for the last couple of steps, where fine detail is decided).

torch is not imported here — the caching wraps a module's ``forward`` method in pure
Python — so this module stays import-cheap (plan §13.1).
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Any, Callable, ClassVar, Optional

from ..config import CacherConfig
from ..registry import register_lever


@dataclass
class CfgCache(CacherConfig):
    lever_name: ClassVar[str] = "cfg_cache"
    # cache_interval / start_step / end_step come from CacherConfig unchanged.
    # Override only the CFG call-arity default: this lever is designed against the
    # documented deployment (separate-call CFG -> 2 transformer calls per step).
    backbone_calls_per_step: int = 2
    uncond_call_index: int = 1     # which per-step transformer call is the uncond one


@register_lever(
    category="cacher",
    name="cfg_cache",
    config_cls=CfgCache,
    status="experimental",
    supported_torch=">=2.8",
)
def cfg_cache(pipe, cfg: CfgCache, ctx):
    """Install uncond-reuse CFG caching on ``pipe.transformer`` (see
    :func:`apply_cfg_cache`).

    Near-lossless: reuses the uncond (``""``) branch's prediction across steps —
    the stale-uncond error enters the final noise prediction only through the CFG
    difference term (module docstring). No-op with ``batched_cfg`` installed (there
    is no separate uncond call left to skip; the orchestrator warns, sub1s_spec.md
    §5).
    """
    apply_cfg_cache(
        pipe,
        interval=cfg.cache_interval,
        start_step=cfg.start_step,
        end_step=cfg.end_step,
        backbone_calls_per_step=cfg.backbone_calls_per_step,
        uncond_call_index=cfg.uncond_call_index,
    )
    return pipe


def apply_cfg_cache(
    pipe: Any,
    interval: int = 3,
    start_step: int = 0,
    end_step: Optional[int] = None,
    backbone_calls_per_step: int = 2,
    uncond_call_index: int = 1,
) -> "CfgCacheHelper":
    """
    Apply uncond-reuse CFG caching to the given diffusion pipeline.

    Parameters
    ----------
    pipe : Any
        The diffusers pipeline. :class:`CfgCacheHelper` reads ``pipe.transformer``
        and ``pipe.scheduler`` from it and wraps their methods.
    interval : int
        Recompute the uncond branch every Nth step; reuse the cached prediction
        otherwise.
    start_step : int
        Always recompute uncond before this step (the trajectory hasn't settled
        yet — caching here would compound error over many later steps).
    end_step : Optional[int]
        If set, always recompute uncond from this step to the end of the schedule
        (guards the final steps, where fine detail is decided, from ever being
        stale).
    backbone_calls_per_step : int
        Number of transformer forward calls per diffusion step (2 under
        separate-call CFG, the only configuration this lever affects — with 1 call
        per step there is no separate uncond call to skip).
    uncond_call_index : int
        Which of the ``backbone_calls_per_step`` calls (0-indexed) is the uncond
        one; the real pipeline calls cond first, uncond second (index 1).

    Returns
    -------
    CfgCacheHelper
        The helper managing the cache.
    """
    cache_helper = CfgCacheHelper(
        pipe, interval, start_step, end_step, backbone_calls_per_step, uncond_call_index
    )
    cache_helper.enable()
    pipe.cfg_cache_helper = cache_helper  # Attach for later access/disable
    return cache_helper


def disable_cfg_cache(pipe: Any) -> None:
    """
    Disable CFG uncond-reuse caching for the given pipeline.

    Parameters
    ----------
    pipe : Any
        The diffusers pipeline ``cfg_cache`` was applied to.
    """
    if hasattr(pipe, "cfg_cache_helper"):
        pipe.cfg_cache_helper.disable()
        del pipe.cfg_cache_helper


def reset_cfg_cache(pipe: Any) -> None:
    """
    Reset CFG caching (clear the cached uncond prediction + step counters) for the
    given pipeline.

    Normally unnecessary — :class:`CfgCacheHelper` auto-resets at the start of every
    generation via the ``scheduler.set_timesteps`` hook. Exposed for manual control
    (e.g. custom denoise loops that bypass ``set_timesteps``).

    Parameters
    ----------
    pipe : Any
        The diffusers pipeline ``cfg_cache`` was applied to.
    """
    if hasattr(pipe, "cfg_cache_helper"):
        pipe.cfg_cache_helper.reset()


class CfgCacheHelper:
    """
    Cache helper for uncond-reuse CFG caching.

    Parameters
    ----------
    pipe : Any
        The diffusers pipeline to wrap.
    interval : int
        Recompute the uncond branch every Nth step.
    start_step : int
        Always recompute uncond before this step.
    end_step : Optional[int]
        If set, always recompute uncond from this step onward.
    backbone_calls_per_step : int
        Number of transformer forward calls per diffusion step (e.g., 2 for CFG).
    uncond_call_index : int
        Which per-step call (0-indexed, by call order) is the uncond one.
    """

    def __init__(
        self,
        pipe: Any,
        interval: int,
        start_step: int,
        end_step: Optional[int] = None,
        backbone_calls_per_step: int = 2,
        uncond_call_index: int = 1,
    ) -> None:
        self.pipe = pipe
        self.transformer = pipe.transformer
        self.interval = interval
        self.start_step = start_step
        self.end_step = end_step
        self.backbone_calls_per_step = backbone_calls_per_step
        self.uncond_call_index = uncond_call_index

        self.step: int = 0
        self._call_count: int = 0
        # The single cached uncond return value (whatever shape the transformer
        # returns it in — tuple or Transformer2DModelOutput — never inspected).
        self._uncond_cache: Any = None

        self._orig_forward: Optional[Callable] = None
        self.scheduler_set_timesteps: Optional[Callable] = None
        # Whether *this* helper installed `_lvmo_compute_forward` (vs. it already
        # being present from an earlier lever) — only clean it up on disable if we
        # own it, so we never clobber another lever's chaining state.
        self._owns_compute_forward: bool = False

    def should_refresh(self, step: int) -> bool:
        """
        Decide whether the uncond branch should be recomputed at ``step`` (True) or
        reused from cache (False).

        Refresh when: ``step < start_step`` (trajectory hasn't settled), or
        ``step % interval == 0`` (the periodic refresh point), or ``end_step`` is
        set and ``step >= end_step`` (always-fresh tail). A non-positive
        ``interval`` degrades safely to "always refresh" rather than raising.

        Parameters
        ----------
        step : int
            The current denoising step index (0-based).

        Returns
        -------
        bool
            ``True`` if the uncond branch should be recomputed this step.
        """
        if step < self.start_step:
            return True
        if self.interval <= 0 or step % self.interval == 0:
            return True
        if self.end_step is not None and step >= self.end_step:
            return True
        return False

    def enable(self) -> None:
        """Enable caching by wrapping the scheduler and the transformer."""
        self.reset()
        self.wrap_scheduler(self.pipe)
        self.wrap_transformer(self.transformer)

    def disable(self) -> None:
        """Disable caching by restoring the scheduler and transformer forward."""
        if self.scheduler_set_timesteps is not None:
            self.pipe.scheduler.set_timesteps = self.scheduler_set_timesteps
        if self._orig_forward is not None:
            self.transformer.forward = self._orig_forward
        if self._owns_compute_forward and hasattr(self.transformer, "_lvmo_compute_forward"):
            del self.transformer._lvmo_compute_forward
        self.reset()

    def wrap_scheduler(self, pipe: Any) -> None:
        """
        Wrap ``scheduler.set_timesteps`` to reset the cache and step/call counters
        at the start of every generation. Chain-safe: the previous
        ``set_timesteps`` (which may itself already be wrapped by another lever) is
        kept and called through, exactly like :meth:`caching.fora.CacheHelper.wrap_scheduler`.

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
            # A new generation is starting: clear the cached uncond prediction and
            # step/call counters.
            self.reset()
            return result

        scheduler.set_timesteps = wrapped_set_timesteps

    def wrap_transformer(self, transformer: Any) -> None:
        """
        Wrap ``transformer.forward``: cond calls always compute; uncond calls
        compute-and-cache on refresh steps, or return the cached prediction and
        skip the forward entirely otherwise.

        Parameters
        ----------
        transformer : Any
            The transformer module of the Flux pipeline.
        """
        transformer_forward = transformer.forward
        self._orig_forward = transformer_forward

        # Compute-path chaining contract (sub1s_spec.md §2): initialize
        # `_lvmo_compute_forward` to the pre-wrap forward only if no earlier lever
        # already installed one, so a later lever (e.g. cudagraph) can swap in a
        # replay-based compute path underneath this wrapper.
        if not hasattr(transformer, "_lvmo_compute_forward"):
            transformer._lvmo_compute_forward = transformer_forward
            self._owns_compute_forward = True

        @functools.wraps(transformer_forward)
        def wrapped_forward(*args, **kwargs):  # noqa: ANN201
            parity = self._call_count
            step = self.step

            if parity == self.uncond_call_index and not self.should_refresh(step):
                # Skip the forward entirely; reuse the cached uncond prediction.
                result = self._uncond_cache
            else:
                # Cond calls always land here (always compute); uncond calls land
                # here only on refresh steps. Resolve the compute path AT CALL TIME
                # (never in this closure) so a later lever can swap it out.
                compute_forward = getattr(transformer, "_lvmo_compute_forward")
                result = compute_forward(*args, **kwargs)
                if parity == self.uncond_call_index:
                    self._uncond_cache = result

            self._call_count += 1
            if self._call_count >= self.backbone_calls_per_step:
                self._call_count = 0
                self.step += 1
            return result

        transformer.forward = wrapped_forward

    def reset(self) -> None:
        """Clear the cached uncond prediction and reset step/call counters."""
        self._uncond_cache = None
        self.step = 0
        self._call_count = 0
