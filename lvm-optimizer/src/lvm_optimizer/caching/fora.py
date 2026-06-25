"""caching/fora.py — FORA feature-caching lever + its config (plan §6.2).

Reuses transformer block outputs across denoising steps: after ``start_step``, only
every ``cache_interval``-th step recomputes; the others reuse the cache. The ``Fora``
config is co-located here (subclasses :class:`..config.CacherConfig`) and re-exported
by ``caching/__init__``. Still ``experimental`` (implemented, not yet GPU-validated).

torch is not imported here — the caching wraps module ``forward`` methods in pure
Python — so this module stays import-cheap.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Any, Callable, ClassVar, Dict, List, Optional, Tuple

from ..config import CacherConfig
from ..registry import register_lever


@dataclass
class Fora(CacherConfig):
    lever_name: ClassVar[str] = "fora"
    # FORA's knobs (cache_interval, start_step, backbone_calls_per_step) all come from
    # CacherConfig; no FORA-specific fields.


@register_lever(
    category="cacher",
    name="fora",
    config_cls=Fora,
    status="experimental",
    supported_torch=">=2.8",
)
def fora(pipe, cfg: Fora, ctx):
    """Install FORA feature caching on ``pipe`` (see :func:`apply_fora`).

    The **pipe** (not the bare transformer) is required: :class:`CacheHelper` reads
    ``pipe.transformer`` *and* ``pipe.scheduler`` and hooks ``scheduler.set_timesteps``
    to auto-reset the cache at the start of every generation. Incompatible with the
    'aoti' lever (the hooks/control flow break ``torch.export``, §8); works with
    'compile' (may cause graph breaks/recompiles).
    """
    apply_fora(
        pipe,
        interval=cfg.cache_interval,
        start_step=cfg.start_step,
        backbone_calls_per_step=cfg.backbone_calls_per_step,
    )
    return pipe


def apply_fora(pipe, interval: int, start_step: int, backbone_calls_per_step: int = 1) -> CacheHelper:
    """
    Apply FORA caching to the given diffusion pipeline.

    Parameters
    ----------
    pipe : Any
        The diffusers pipeline. :class:`CacheHelper` reads ``pipe.transformer`` and
        ``pipe.scheduler`` from it and wraps their methods.
    interval : int
        The interval at which the transformer outputs are recomputed.
    start_step : int
        The step at which caching starts.
    backbone_calls_per_step : int
        Number of backbone forward passes per diffusion step (e.g., 2 for classifier-free guidance).

    Returns
    -------
    CacheHelper
        An instance of CacheHelper that manages the caching behavior.
    """
    cache_helper = CacheHelper(pipe, interval, start_step, backbone_calls_per_step)
    cache_helper.enable()
    pipe.cache_helper = cache_helper  # Attach the cache helper to the pipe for later access
    return cache_helper

def disable_fora(pipe) -> None:
    """
    Disable FORA caching for the given pipeline.

    Parameters
    ----------
    pipe : Any
        The diffusers pipeline FORA was applied to.
    """
    if hasattr(pipe, "cache_helper"):
        pipe.cache_helper.disable()
        del pipe.cache_helper  # Remove the cache helper from the pipe

def reset_fora(pipe) -> None:
    """
    Reset FORA caching (clear caches + step counter) for the given pipeline.

    Normally unnecessary — :class:`CacheHelper` auto-resets at the start of every
    generation via the ``scheduler.set_timesteps`` hook. Exposed for manual control
    (e.g. custom denoise loops that bypass ``set_timesteps``).

    Parameters
    ----------
    pipe : Any
        The diffusers pipeline FORA was applied to.
    """
    if hasattr(pipe, "cache_helper"):
        pipe.cache_helper.reset()

class CacheHelper:
    """
    Cache helper for FORA.

    Parameters
    ----------
    pipe : Any
        The diffusers pipeline to wrap.
    interval : int
        The interval at which the transformer outputs are computed.
    start_step : int
        The step at which the interval caching starts.
    backbone_calls_per_step : int
        Number of backbone forward passes per diffusion step (e.g., 2 for classifier-free guidance).
    """

    def __init__(self, pipe: Any, interval: int, start_step: int, backbone_calls_per_step: int = 1) -> None:
        self.pipe = pipe
        self.transformer = pipe.transformer
        self.interval = interval
        self.start_step = start_step
        self.backbone_calls_per_step = backbone_calls_per_step

        # the cache schedule contains the caching decision for each step
        # 1 = compute outputs for step, 0 = reuse cached outputs
        self.cache_schedule: List[int] = []
        self.step: int = 0
        self._forward_call_count: int = 0
        # Store original methods to be able to restore them later
        self.transformer_forward: Optional[Callable] = None
        self.scheduler_set_timesteps: Optional[Callable] = None
        self.double_stream_blocks_forward: Dict[int, Callable] = {}
        self.single_stream_blocks_forward: Dict[int, Callable] = {}

        # Use seperate caches for the two different transformer block types
        self.double_stream_blocks_cache: Dict[Tuple[int, int], Tuple[Any, Any]] = {}
        self.single_stream_blocks_cache: Dict[Tuple[int, int], Any] = {}

    def get_cache_schedule(self, num_steps: int) -> list[int]:
        """
        Get the cache schedule for the given number of steps.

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
        cache_schedule += [0] * num_remaining_steps
        for i in range(self.start_step, num_steps, self.interval):
            cache_schedule[i] = 1
        return cache_schedule

    def enable(self) -> None:
        """Enable caching by wrapping the scheduler, transformer, and blocks."""
        self.reset()
        self.wrap_scheduler(self.pipe)
        self.wrap_transformer(self.transformer)
        for idx, block in enumerate(self.transformer.transformer_blocks):
            self.wrap_double_stream_block(block, idx)
        for idx, block in enumerate(self.transformer.single_transformer_blocks):
            self.wrap_single_stream_block(block, idx)

    def disable(self) -> None:
        """Disable caching by restoring the scheduler, transformer, and block methods."""
        if self.scheduler_set_timesteps:
            self.pipe.scheduler.set_timesteps = self.scheduler_set_timesteps
        if self.transformer_forward:
            self.transformer.forward = self.transformer_forward
        for idx, block in enumerate(self.transformer.transformer_blocks):
            block.forward = self.double_stream_blocks_forward[idx]
        for idx, block in enumerate(self.transformer.single_transformer_blocks):
            block.forward = self.single_stream_blocks_forward[idx]
        self.reset()

    def set_params(
        self,
        interval: Optional[int] = None,
        start_step: Optional[int] = None,
        backbone_calls_per_step: Optional[int] = None,
    ) -> None:
        """
        Set caching parameters.

        Parameters
        ----------
        interval : Optional[int]
            The interval at which the transformer outputs are computed.
        start_step : Optional[int]
            The step at which caching starts.
        backbone_calls_per_step : Optional[int]
            Number of backbone forward passes per diffusion step (e.g., 2 for CFG).
        """
        if interval is not None:
            if not isinstance(interval, int):
                raise ValueError("Interval must be an integer.")
            if interval < 1:
                raise ValueError("Interval must be at least 1.")
            self.interval = interval
        if start_step is not None:
            if not isinstance(start_step, int):
                raise ValueError("start_step must be an integer.")
            if start_step < 0:
                raise ValueError("start_step must be non-negative.")
            self.start_step = start_step
        if backbone_calls_per_step is not None:
            if not isinstance(backbone_calls_per_step, int):
                raise ValueError("backbone_calls_per_step must be an integer.")
            if backbone_calls_per_step < 1:
                raise ValueError("backbone_calls_per_step must be at least 1.")
            self.backbone_calls_per_step = backbone_calls_per_step

    def wrap_scheduler(self, pipe: Any) -> None:
        """
        Wrap ``scheduler.set_timesteps`` to reset the cache and (re)build the schedule
        at the start of every generation.

        diffusers pipelines call ``scheduler.set_timesteps(...)`` exactly once per
        ``pipe(...)`` call, right before the denoising loop — so this is the reliable
        per-generation reset hook. NOTE: wrapping ``pipe.__call__`` does **not** work,
        because ``pipe(...)`` resolves ``__call__`` on the *type*, not on an instance
        attribute, so an instance-level override is silently ignored.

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
            # A new generation is starting: clear caches/step and rebuild the schedule
            # now that scheduler.timesteps reflects this run's step count.
            self.reset()
            self.cache_schedule = self.get_cache_schedule(len(scheduler.timesteps))
            return result

        scheduler.set_timesteps = wrapped_set_timesteps

    def wrap_transformer(self, transformer: Any) -> None:
        """
        Wrap the forward method of the transformer to manage timestep and to adjust schedule.

        Parameters
        ----------
        transformer : Any
            The transformer module of the Flux pipeline.
        """
        transformer_forward = transformer.forward
        self.transformer_forward = transformer_forward

        @functools.wraps(transformer_forward)
        def wrapped_forward(*args, **kwargs):  # noqa: ANN201
            # The schedule is normally built/reset by the scheduler.set_timesteps hook;
            # this is a fallback for custom loops that bypass set_timesteps.
            if not self.cache_schedule:
                self.cache_schedule = self.get_cache_schedule(len(self.pipe.scheduler.timesteps))
            result = transformer_forward(*args, **kwargs)
            self._forward_call_count += 1
            if self._forward_call_count >= self.backbone_calls_per_step:
                self._forward_call_count = 0
                self.step += 1
            return result

        transformer.forward = wrapped_forward

    def wrap_double_stream_block(self, block: Any, layer: int) -> None:
        """
        Wrap the forward method of a double stream transformer block.

        Parameters
        ----------
        block : Any
            The double stream transformer block to wrap.
        layer : int
            The layer of the double stream transformer block.
        """
        block_forward = block.forward
        self.double_stream_blocks_forward[layer] = block_forward

        @functools.wraps(block_forward)
        def wrapped_forward(*args, **kwargs):  # noqa: ANN201
            # Use (layer, call_idx) as cache key to separate cond/uncond caches for CFG
            cache_key = (layer, self._forward_call_count)
            if self.cache_schedule[self.step]:
                output = self.double_stream_blocks_forward[layer](*args, **kwargs)
                self.double_stream_blocks_cache[cache_key] = output
                return output
            else:
                return self.double_stream_blocks_cache[cache_key]

        block.forward = wrapped_forward

    def wrap_single_stream_block(self, block: Any, layer: int) -> None:
        """
        Wrap the forward method of a single stream transformer block.

        Parameters
        ----------
        block : Any
            The single stream transformer block to wrap.
        layer : int
            The layer of the single stream transformer block.
        """
        block_forward = block.forward
        self.single_stream_blocks_forward[layer] = block_forward

        @functools.wraps(block_forward)
        def wrapped_forward(*args, **kwargs):  # noqa: ANN201
            # Use (layer, call_idx) as cache key to separate cond/uncond caches for CFG
            cache_key = (layer, self._forward_call_count)
            if self.cache_schedule[self.step]:
                result = self.single_stream_blocks_forward[layer](*args, **kwargs)
                self.single_stream_blocks_cache[cache_key] = result
                return result
            else:
                return self.single_stream_blocks_cache[cache_key]

        block.forward = wrapped_forward

    def reset(self) -> None:
        """Clear the caches and reset the timestep."""
        self.double_stream_blocks_cache.clear()
        self.single_stream_blocks_cache.clear()
        self.step = 0
        self._forward_call_count = 0

