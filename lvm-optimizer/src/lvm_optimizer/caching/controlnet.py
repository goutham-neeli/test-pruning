"""caching/controlnet.py — ControlNet residual caching lever (sub1s_spec.md §4.C).

The user's deployment adds a Flux2 ControlNet (4 double-stream + 6 single-stream
blocks) alongside the base transformer — costing ~45% of a base transformer forward,
run **every** denoising step, **twice** under separate-call CFG (once for the cond
branch, once for uncond). Near-lossless: the ControlNet's job is to inject a slowly
varying control signal (edges/depth/pose/etc.) into the denoise trajectory — those
control features evolve smoothly across adjacent flow-matching steps, so reusing the
ControlNet's residual output for a handful of consecutive steps costs negligible
quality for a large latency win.

Structural sibling of :mod:`caching.fora` (read that file first): same
``get_cache_schedule`` math (recompute on the ``start_step`` prefix and every
``cache_interval``-th step thereafter; extended here with the ``end_step`` force-
compute tail), the same chained ``scheduler.set_timesteps`` reset hook, and the same
call-parity trick (``call_count % backbone_calls_per_step``) to keep the cond and
uncond CFG branches in separate caches. It differs only in *where* it hooks: FoRA
wraps each transformer block; this lever wraps ``pipe.controlnet.forward`` (or, for a
Multi-ControlNet, each individual net) — the ControlNet is treated as a single opaque
unit and its entire return value (tuples of per-block residual tensors, or a
dataclass wrapping them) is cached/reused as-is, never inspected or cloned.

torch is not imported here — the caching wraps a module's ``forward`` method in pure
Python — so this module stays import-cheap (plan §13.1).
"""

from __future__ import annotations

import functools
import warnings
from dataclasses import dataclass
from typing import Any, Callable, ClassVar, Dict, List, Optional

from ..config import CacherConfig
from ..registry import register_lever


@dataclass
class ControlNetCache(CacherConfig):
    lever_name: ClassVar[str] = "controlnet_cache"
    # cache_interval / start_step / end_step come from CacherConfig unchanged.
    # Override only the CFG call-arity default: this lever is designed against the
    # documented deployment (separate-call CFG -> 2 controlnet calls per step).
    backbone_calls_per_step: int = 2


@register_lever(
    category="cacher",
    name="controlnet_cache",
    config_cls=ControlNetCache,
    status="experimental",
    supported_torch=">=2.8",
)
def controlnet_cache(pipe, cfg: ControlNetCache, ctx):
    """Install interval-reuse caching on ``pipe.controlnet`` (see
    :func:`apply_controlnet_cache`).

    Near-lossless: control features evolve smoothly across adjacent flow-matching
    steps, so reusing the ControlNet's residual output between recompute steps costs
    negligible quality for a large latency win (the ControlNet is ~45% of a base
    transformer forward, run twice per step under separate-call CFG). Best-effort:
    a pipe with no ``controlnet`` attribute (or ``None``) warns and is returned
    unchanged — never raises (sub1s_spec.md §2).
    """
    apply_controlnet_cache(
        pipe,
        interval=cfg.cache_interval,
        start_step=cfg.start_step,
        end_step=cfg.end_step,
        backbone_calls_per_step=cfg.backbone_calls_per_step,
    )
    return pipe


def apply_controlnet_cache(
    pipe: Any,
    interval: int = 3,
    start_step: int = 0,
    end_step: Optional[int] = None,
    backbone_calls_per_step: int = 2,
) -> Optional["ControlNetCacheHelper"]:
    """
    Apply ControlNet residual caching to the given diffusion pipeline.

    Parameters
    ----------
    pipe : Any
        The diffusers pipeline. :class:`ControlNetCacheHelper` reads
        ``pipe.controlnet`` and ``pipe.scheduler`` from it and wraps their methods.
    interval : int
        The interval at which the ControlNet output is recomputed.
    start_step : int
        The step at which interval caching starts (steps before this always compute).
    end_step : Optional[int]
        If set, force full recompute from this step to the end of the schedule (guard
        against caching through the final denoising steps, where control adherence
        matters most for the last details).
    backbone_calls_per_step : int
        Number of ControlNet forward calls per diffusion step (2 under separate-call
        CFG, 1 under batched CFG).

    Returns
    -------
    Optional[ControlNetCacheHelper]
        The helper managing the cache, or ``None`` if ``pipe.controlnet`` is missing
        (a warning is emitted and the pipe is returned unchanged by the caller).
    """
    controlnet = getattr(pipe, "controlnet", None)
    if controlnet is None:
        warnings.warn(
            "controlnet_cache: pipe has no `controlnet` attribute (or it is None); "
            "this lever only applies to ControlNet pipelines — skipping (no-op).",
            stacklevel=2,
        )
        return None

    cache_helper = ControlNetCacheHelper(pipe, interval, start_step, end_step, backbone_calls_per_step)
    cache_helper.enable()
    pipe.controlnet_cache_helper = cache_helper  # Attach for later access/disable
    return cache_helper


def disable_controlnet_cache(pipe: Any) -> None:
    """
    Disable ControlNet residual caching for the given pipeline.

    Parameters
    ----------
    pipe : Any
        The diffusers pipeline ``controlnet_cache`` was applied to.
    """
    if hasattr(pipe, "controlnet_cache_helper"):
        pipe.controlnet_cache_helper.disable()
        del pipe.controlnet_cache_helper


def reset_controlnet_cache(pipe: Any) -> None:
    """
    Reset ControlNet caching (clear caches + step counters) for the given pipeline.

    Normally unnecessary — :class:`ControlNetCacheHelper` auto-resets at the start of
    every generation via the ``scheduler.set_timesteps`` hook. Exposed for manual
    control (e.g. custom denoise loops that bypass ``set_timesteps``).

    Parameters
    ----------
    pipe : Any
        The diffusers pipeline ``controlnet_cache`` was applied to.
    """
    if hasattr(pipe, "controlnet_cache_helper"):
        pipe.controlnet_cache_helper.reset()


class ControlNetCacheHelper:
    """
    Cache helper for interval-reuse ControlNet caching.

    Handles both a single ControlNet (the documented deployment: 4 double + 6
    single Flux2 blocks) and a Multi-ControlNet — anything exposing a ``.nets``
    sequence (diffusers' ``FluxMultiControlNetModel`` convention), or a bare
    ``list``/``tuple`` of ControlNet modules. In the multi case, each net is wrapped
    *individually* rather than wrapping the outer multi-controlnet's ``forward``:
    every net is called exactly once per transformer forward regardless of how many
    nets there are, so each net gets its own independent step/parity/cache state and
    they naturally stay in lockstep — no shared counter needed, and no reliance on
    the outer wrapper object supporting attribute assignment (a plain ``list`` has no
    ``forward`` to patch in the first place).

    Parameters
    ----------
    pipe : Any
        The diffusers pipeline to wrap.
    interval : int
        The interval at which the ControlNet output is recomputed.
    start_step : int
        The step at which interval caching starts.
    end_step : Optional[int]
        If set, force full recompute from this step onward.
    backbone_calls_per_step : int
        Number of ControlNet forward calls per diffusion step (e.g., 2 for CFG).
    """

    def __init__(
        self,
        pipe: Any,
        interval: int,
        start_step: int,
        end_step: Optional[int] = None,
        backbone_calls_per_step: int = 2,
    ) -> None:
        self.pipe = pipe
        self.controlnet = pipe.controlnet
        self.interval = interval
        self.start_step = start_step
        self.end_step = end_step
        self.backbone_calls_per_step = backbone_calls_per_step

        # The individual modules whose `.forward` gets wrapped: either the single
        # controlnet itself, or each net of a Multi-ControlNet.
        self.targets: List[Any] = self._resolve_targets(self.controlnet)

        # The cache schedule contains the caching decision for each step:
        # 1 = compute output for step, 0 = reuse cached output.
        self.cache_schedule: List[int] = []

        # Per-target mutable state, keyed by index into `self.targets`.
        self._step: Dict[int, int] = {}
        self._call_count: Dict[int, int] = {}
        self._cache: Dict[int, Dict[int, Any]] = {}   # target_idx -> {parity: output}
        self._orig_forward: Dict[int, Callable] = {}

        self.scheduler_set_timesteps: Optional[Callable] = None

    @staticmethod
    def _resolve_targets(controlnet: Any) -> List[Any]:
        """Resolve the module(s) whose ``forward`` should be wrapped.

        Parameters
        ----------
        controlnet : Any
            ``pipe.controlnet`` — a single ControlNet module, a Multi-ControlNet
            wrapper (exposing ``.nets``), or a bare ``list``/``tuple`` of ControlNet
            modules.

        Returns
        -------
        List[Any]
            The concrete modules to wrap (length 1 for the single-controlnet case).
        """
        nets = getattr(controlnet, "nets", None)
        if nets is not None:
            return list(nets)
        if isinstance(controlnet, (list, tuple)):
            return list(controlnet)
        return [controlnet]

    def get_cache_schedule(self, num_steps: int) -> List[int]:
        """
        Get the cache schedule for the given number of steps.

        Same math as :meth:`caching.fora.CacheHelper.get_cache_schedule` (compute on
        the ``start_step`` prefix and every ``cache_interval``-th step thereafter),
        extended with an ``end_step`` tail: if set, every step from ``end_step`` to
        the end of the schedule is forced to compute (guards the final steps, where
        control adherence matters most, from ever going stale).

        Parameters
        ----------
        num_steps : int
            The number of inference steps.

        Returns
        -------
        List[int]
            Cache schedule (1=compute step, 0=use cache).
        """
        cache_schedule = [1] * min(self.start_step, num_steps)
        num_remaining_steps = num_steps - self.start_step
        cache_schedule += [0] * max(num_remaining_steps, 0)
        for i in range(self.start_step, num_steps, self.interval):
            cache_schedule[i] = 1
        if self.end_step is not None:
            for i in range(max(self.end_step, 0), num_steps):
                cache_schedule[i] = 1
        return cache_schedule

    def enable(self) -> None:
        """Enable caching by wrapping the scheduler and each ControlNet target."""
        self.reset()
        self.wrap_scheduler(self.pipe)
        for idx, target in enumerate(self.targets):
            self.wrap_target(target, idx)

    def disable(self) -> None:
        """Disable caching by restoring the scheduler and target forward methods."""
        if self.scheduler_set_timesteps is not None:
            self.pipe.scheduler.set_timesteps = self.scheduler_set_timesteps
        for idx, target in enumerate(self.targets):
            if idx in self._orig_forward:
                target.forward = self._orig_forward[idx]
        self.reset()

    def wrap_scheduler(self, pipe: Any) -> None:
        """
        Wrap ``scheduler.set_timesteps`` to reset the cache and (re)build the
        schedule at the start of every generation. Chain-safe: the previous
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
            # A new generation is starting: clear caches/counters and rebuild the
            # schedule now that scheduler.timesteps reflects this run's step count.
            self.reset()
            self.cache_schedule = self.get_cache_schedule(len(scheduler.timesteps))
            return result

        scheduler.set_timesteps = wrapped_set_timesteps

    def wrap_target(self, target: Any, idx: int) -> None:
        """
        Wrap the ``forward`` method of one ControlNet target (the single controlnet,
        or one net of a Multi-ControlNet).

        Parameters
        ----------
        target : Any
            The ControlNet module whose ``forward`` is wrapped.
        idx : int
            Index of this target within ``self.targets`` (keys this target's private
            step/call-count/cache state).
        """
        target_forward = target.forward
        self._orig_forward[idx] = target_forward

        @functools.wraps(target_forward)
        def wrapped_forward(*args, **kwargs):  # noqa: ANN201
            # The schedule is normally built/reset by the scheduler.set_timesteps
            # hook; this is a fallback for custom loops that bypass set_timesteps.
            if not self.cache_schedule:
                self.cache_schedule = self.get_cache_schedule(len(self.pipe.scheduler.timesteps))

            step = self._step[idx]
            parity = self._call_count[idx]
            # Use (idx, parity) as cache key to separate cond/uncond caches for CFG,
            # same convention as FoRA's (layer, call_idx) block cache key.
            if self.cache_schedule[step]:
                output = target_forward(*args, **kwargs)
                self._cache[idx][parity] = output
            else:
                output = self._cache[idx][parity]

            self._call_count[idx] += 1
            if self._call_count[idx] >= self.backbone_calls_per_step:
                self._call_count[idx] = 0
                self._step[idx] += 1
            return output

        target.forward = wrapped_forward

    def reset(self) -> None:
        """Clear all per-target caches and reset every target's step/call counters."""
        for idx in range(len(self.targets)):
            self._step[idx] = 0
            self._call_count[idx] = 0
            self._cache[idx] = {}
