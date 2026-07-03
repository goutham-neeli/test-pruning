"""caching/modcache.py — timestep-embedding + modulation micro-cache
(sub1s_spec.md §4.G2).

Targets plan §1.4: on every ``Flux2Transformer2DModel.forward`` call, the top of
the forward computes

    temb = time_guidance_embed(timestep * 1000, guidance)
    double_stream_mod_img = double_stream_modulation_img(temb)
    double_stream_mod_txt = double_stream_modulation_txt(temb)
    single_stream_mod    = single_stream_modulation(temb)
    ...
    hidden_states = norm_out(hidden_states, temb)   # AdaLN: linear(silu(temb))

and every one of those five small ops (``time_guidance_embed``, the three
``Flux2Modulation`` projections, and ``norm_out``'s internal ``linear``) is a
**pure function of ``(timestep, guidance)`` alone** — it does not depend on
``hidden_states``/``encoder_hidden_states``. Under true CFG the cond and uncond
calls of a step share the same ``timestep`` (only the token streams differ), so
today these five ops run **twice per step** for identical inputs; 50 steps ⇒ ~100
redundant recomputations per image. And because the FlowMatch-Euler schedule is a
deterministic function of ``(num_inference_steps, shift/mu)``, two generations run
with the same schedule recompute the *exact same* five tensors all over again.
Memoizing them is exactly lossless: a hit returns the identical tensor object the
wrapped module would have produced, not an approximation.

Design (lazy memo, sync-free inside the denoise loop)
------------------------------------------------------
- ``transformer.forward`` is wrapped with a **pass-through counter only** — it
  never skips or alters the call, it just turns "call number N" into "step index"
  via ``backbone_calls_per_step`` (2 under separate-call CFG: cond then uncond
  share a step; 1 under ``BatchedCfg``, where a single call carries a batch-2
  tensor with both). This is the same call-counting math ``CacheHelper``/FoRA use
  (sub1s_spec.md §2), just without a skip decision.
- ``transformer.time_guidance_embed``, ``.double_stream_modulation_img``,
  ``.double_stream_modulation_txt``, ``.single_stream_modulation``, and (when
  ``cache_norm_out``) ``.norm_out.linear`` each get their ``forward`` wrapped with
  a memo keyed on ``(schedule_key, step_index, batch_size)``. ``norm_out`` itself
  can't be wrapped wholesale — its forward also takes ``hidden_states``, which is
  *not* step-pure — so only its inner ``.linear`` (fed ``silu(temb)``, itself
  step-pure) is memoized; see ``AdaLayerNormContinuous.forward`` in
  ``diffusers/models/normalization.py``.
- ``schedule_key`` is computed **once per generation**, in the (chained)
  ``scheduler.set_timesteps`` hook, from host-visible values available right after
  ``set_timesteps`` returns: ``(len(timesteps), float(timesteps[0]),
  float(timesteps[-1]))``. That's one negligible host sync, and it happens
  *outside* the denoise loop — nothing inside the per-step hot path ever syncs.
  Changing resolution/step-count/shift changes this key, so a stale schedule's
  memo is simply never looked up again (not explicitly invalidated — memos for up
  to 4 distinct schedules are kept simultaneously, oldest evicted, so repeated
  generations at a couple of fixed resolutions stay warm).
- Every wrapper checks ``torch.is_grad_enabled()`` first (imported lazily, inside
  the wrapper, in a ``try/except ImportError`` — if torch isn't even installed,
  that's treated as "grad disabled" so this module's logic is exercisable in
  pure-Python tests) and calls straight through, uncached, whenever grad is
  enabled — this cache is an inference-time optimization only.

CFG subtlety
------------
Under separate-call CFG (``backbone_calls_per_step=2``, the default here), both
the cond and uncond forward of a step present the *same* ``timestep`` (and hence
the same ``step_index``) and the *same* batch size, so both calls hit the exact
same memo entry — the second call of the pair is where the cache actually pays
off. Under ``BatchedCfg`` (``backbone_calls_per_step=1``), the single call's
tensors already carry a batch-2 shape (cond and uncond concatenated); ``batch_size``
is part of the memo key precisely so this transparently gets its own entry — no
special-casing needed, it just naturally differs from the separate-call shape.

Losslessness
------------
Every memoized wrapper returns the exact tensor object its wrapped module would
have produced for that call — never a clone, never an approximation. This is safe
because nothing downstream (the transformer blocks, ``norm_out``) mutates
``temb``/the modulation tensors in place; they are pure inputs to attention/FFN
math. Returning the same object on a hit is therefore indistinguishable from
recomputing it.

torch is not imported at module scope — only lazily, inside the grad-check — so
``import lvm_optimizer`` stays torch-free (plan §13.1).
"""

from __future__ import annotations

import functools
import warnings
from dataclasses import dataclass
from typing import Any, Callable, ClassVar, Dict, List, Optional, Tuple

from ..config import CacherConfig
from ..registry import register_lever

# Attribute names on Flux2Transformer2DModel that are pure functions of
# (timestep, guidance) alone (sub1s_spec.md §1.4 / §4.G2). ``norm_out.linear`` is
# handled separately (nested attribute, gated by cfg.cache_norm_out).
_MOD_TARGET_ATTRS: Tuple[str, ...] = (
    "time_guidance_embed",
    "double_stream_modulation_img",
    "double_stream_modulation_txt",
    "single_stream_modulation",
)

# Keep memos for at most this many distinct (num_steps, t_first, t_last) schedules
# simultaneously; the oldest is evicted to make room for a new one.
_MAX_SCHEDULES = 4


@dataclass
class ModCache(CacherConfig):
    lever_name: ClassVar[str] = "mod_cache"
    cache_norm_out: bool = True
    # Under separate-call CFG (the deployment default) cond+uncond of a step share
    # a timestep, so a step is 2 transformer.forward calls; BatchedCfg needs 1.
    backbone_calls_per_step: int = 2


@register_lever(
    category="cacher",
    name="mod_cache",
    config_cls=ModCache,
    status="stable",
    supported_torch=">=2.8",
)
def mod_cache(pipe, cfg: ModCache, ctx):
    """Install timestep/modulation memoization on ``pipe.transformer`` (see
    :func:`apply_mod_cache`).

    The **pipe** (not the bare transformer) is required: :class:`ModCacheHelper`
    reads ``pipe.transformer`` *and* ``pipe.scheduler``, hooking
    ``scheduler.set_timesteps`` (chain-safe — the previous function is kept and
    called) to key the memo to the current generation's schedule, exactly like
    ``CacheHelper``/FoRA's per-generation reset (sub1s_spec.md §2). Best-effort: if
    none of the target submodules exist on the transformer, this warns and is a
    full no-op. Composes freely with every other lever in this tree.
    """
    apply_mod_cache(
        pipe,
        cache_norm_out=cfg.cache_norm_out,
        backbone_calls_per_step=cfg.backbone_calls_per_step,
    )
    return pipe


def apply_mod_cache(
    pipe: Any, cache_norm_out: bool = True, backbone_calls_per_step: int = 2
) -> Optional["ModCacheHelper"]:
    """Apply timestep/modulation memoization to the given diffusion pipeline.

    Parameters
    ----------
    pipe : Any
        The diffusers pipeline. :class:`ModCacheHelper` reads ``pipe.transformer``
        and ``pipe.scheduler`` from it.
    cache_norm_out : bool
        Also memoize ``transformer.norm_out.linear`` (fed ``silu(temb)``, itself
        step-pure) — see the module docstring for why only the ``.linear``
        submodule (not ``norm_out`` as a whole) is wrappable.
    backbone_calls_per_step : int
        Transformer forward calls per denoise step (2 under separate-call CFG, 1
        under ``BatchedCfg`` — sub1s_spec.md §2).

    Returns
    -------
    Optional[ModCacheHelper]
        The installed helper (also stashed on ``pipe._lvmo_mod_cache``), or
        ``None`` if ``pipe`` lacks ``transformer``/``scheduler`` (warn + no-op).
    """
    if not hasattr(pipe, "transformer") or not hasattr(pipe, "scheduler"):
        warnings.warn(
            "mod_cache: pipe has no 'transformer'/'scheduler'; skipping (no-op).",
            stacklevel=2,
        )
        return None
    helper = ModCacheHelper(
        pipe, cache_norm_out=cache_norm_out, backbone_calls_per_step=backbone_calls_per_step
    )
    helper.enable()
    pipe._lvmo_mod_cache = helper
    return helper


def disable_mod_cache(pipe: Any) -> None:
    """Restore every forward ``mod_cache`` wrapped (transformer, scheduler, and
    the modulation submodules).

    Parameters
    ----------
    pipe : Any
        The diffusers pipeline ``mod_cache`` was applied to. No-op if the lever was
        never applied (or already disabled), including the "no cacheable submodule
        found" no-op case.
    """
    helper = getattr(pipe, "_lvmo_mod_cache", None)
    if helper is not None:
        helper.disable()
        del pipe._lvmo_mod_cache


class ModCacheHelper:
    """Memoizes ``transformer``'s step-pure timestep/modulation submodules.

    Parameters
    ----------
    pipe : Any
        The diffusers pipeline to wrap.
    cache_norm_out : bool
        Also memoize ``transformer.norm_out.linear``.
    backbone_calls_per_step : int
        Transformer forward calls per denoise step.

    Attributes
    ----------
    schedule_key : Optional[tuple]
        ``(len(timesteps), float(timesteps[0]), float(timesteps[-1]))`` for the
        generation in progress; set once per ``scheduler.set_timesteps`` call.
        ``None`` before the first ``set_timesteps`` call (module wrappers pass
        through uncached in that state — there's nothing to key the memo on yet).
    step_index : int
        Current denoise step, derived from the transformer-forward call counter.
    """

    def __init__(
        self, pipe: Any, cache_norm_out: bool = True, backbone_calls_per_step: int = 2
    ) -> None:
        self.pipe = pipe
        self.transformer = pipe.transformer
        self.cache_norm_out = cache_norm_out
        self.backbone_calls_per_step = backbone_calls_per_step

        self.schedule_key: Optional[tuple] = None
        self.step_index: int = 0
        self._forward_call_count: int = 0

        # schedule_key -> {module_name: {(step_index, batch_size): tensor}}. A plain
        # dict preserves insertion order (Python 3.7+); combined with the
        # _MAX_SCHEDULES eviction in _wrap_scheduler's hook this behaves as a small
        # oldest-in-first-out cache of schedules.
        self._memo: Dict[tuple, Dict[str, Dict[tuple, Any]]] = {}

        self._orig_transformer_forward: Optional[Callable] = None
        self._orig_scheduler_set_timesteps: Optional[Callable] = None
        # (module, orig_forward) pairs, in wrap order, for disable().
        self._wrapped_modules: List[Tuple[Any, Callable]] = []
        # Names actually wrapped (subset of _MOD_TARGET_ATTRS + "norm_out.linear"),
        # exposed for introspection/tests.
        self.wrapped_names: List[str] = []

    def enable(self) -> None:
        """Wire the scheduler hook, the transformer call counter, and a memo
        wrapper on every modulation submodule that exists.

        Apply-time guard (sub1s_spec.md §4.G2): submodules that don't exist warn
        individually and are skipped; if *none* of them exist this is a full
        no-op (the scheduler/transformer are left untouched — there would be
        nothing for their hooks to serve).
        """
        targets: List[Tuple[str, Any]] = []
        for attr in _MOD_TARGET_ATTRS:
            module = getattr(self.transformer, attr, None)
            if module is None:
                warnings.warn(
                    f"mod_cache: transformer has no '{attr}'; skipping this target.",
                    stacklevel=2,
                )
                continue
            targets.append((attr, module))

        if self.cache_norm_out:
            norm_out = getattr(self.transformer, "norm_out", None)
            linear = getattr(norm_out, "linear", None) if norm_out is not None else None
            if linear is None:
                warnings.warn(
                    "mod_cache: transformer has no 'norm_out.linear'; "
                    "cache_norm_out has nothing to wrap.",
                    stacklevel=2,
                )
            else:
                targets.append(("norm_out.linear", linear))

        if not targets:
            warnings.warn(
                "mod_cache: none of the expected modulation submodules "
                f"({', '.join(_MOD_TARGET_ATTRS)}, norm_out.linear) were found on "
                "the transformer; mod_cache is a full no-op.",
                stacklevel=2,
            )
            return

        self._wrap_scheduler()
        self._wrap_transformer_counter()
        for name, module in targets:
            self._wrap_module(name, module)

    def disable(self) -> None:
        """Restore every wrapped forward (scheduler, transformer, submodules)."""
        if self._orig_scheduler_set_timesteps is not None:
            self.pipe.scheduler.set_timesteps = self._orig_scheduler_set_timesteps
            self._orig_scheduler_set_timesteps = None
        if self._orig_transformer_forward is not None:
            self.transformer.forward = self._orig_transformer_forward
            self._orig_transformer_forward = None
        for module, orig_forward in self._wrapped_modules:
            module.forward = orig_forward
        self._wrapped_modules.clear()
        self.wrapped_names.clear()
        self.schedule_key = None
        self.step_index = 0
        self._forward_call_count = 0

    # -- wiring --------------------------------------------------------------- #
    def _wrap_scheduler(self) -> None:
        """Chain ``pipe.scheduler.set_timesteps`` to (re)key the memo once per
        generation — the one host-visible read of the schedule, taken right after
        the original call returns and well before the denoise loop starts."""
        scheduler = self.pipe.scheduler
        orig_set_timesteps = scheduler.set_timesteps
        self._orig_scheduler_set_timesteps = orig_set_timesteps

        @functools.wraps(orig_set_timesteps)
        def wrapped_set_timesteps(*args, **kwargs):  # noqa: ANN202
            result = orig_set_timesteps(*args, **kwargs)
            timesteps = scheduler.timesteps
            # One negligible host sync (float() on the first/last timestep),
            # outside the loop — never repeated per-step.
            schedule_key = (len(timesteps), float(timesteps[0]), float(timesteps[-1]))
            self.schedule_key = schedule_key
            self.step_index = 0
            self._forward_call_count = 0
            if schedule_key not in self._memo:
                self._memo[schedule_key] = {}
                if len(self._memo) > _MAX_SCHEDULES:
                    # dict preserves insertion order -> first key is the oldest.
                    oldest = next(iter(self._memo))
                    del self._memo[oldest]
            return result

        scheduler.set_timesteps = wrapped_set_timesteps

    def _wrap_transformer_counter(self) -> None:
        """Wrap ``transformer.forward`` with a pure pass-through call counter:
        it never skips or alters the call, it only turns call count into
        ``step_index`` (shared convention, sub1s_spec.md §2)."""
        transformer = self.transformer
        orig_forward = transformer.forward
        self._orig_transformer_forward = orig_forward

        @functools.wraps(orig_forward)
        def wrapped_forward(*args, **kwargs):  # noqa: ANN202
            # step_index reflects the step *this* call belongs to (submodule
            # wrappers invoked inside orig_forward read self.step_index before
            # it's bumped below) — cond and uncond of a step therefore see the
            # same step_index and hit the same memo entry.
            result = orig_forward(*args, **kwargs)
            self._forward_call_count += 1
            if self._forward_call_count >= self.backbone_calls_per_step:
                self._forward_call_count = 0
                self.step_index += 1
            return result

        transformer.forward = wrapped_forward

    def _wrap_module(self, name: str, module: Any) -> None:
        """Wrap one step-pure submodule's ``forward`` with the memo."""
        orig_forward = module.forward
        self._wrapped_modules.append((module, orig_forward))
        self.wrapped_names.append(name)

        @functools.wraps(orig_forward)
        def wrapped_forward(*args, **kwargs):  # noqa: ANN202
            if self.schedule_key is None or _grad_is_enabled():
                # No generation in progress yet, or autograd is on (e.g. training/
                # gradient-checkpointing use) -> safety: always compute fresh.
                return orig_forward(*args, **kwargs)
            memo = self._memo[self.schedule_key]
            per_module = memo.setdefault(name, {})
            cache_key = (self.step_index, _infer_batch_size(args, kwargs))
            if cache_key in per_module:
                return per_module[cache_key]
            # Flux2's forward never mutates temb/modulation tensors in place (they
            # flow purely as inputs to block math), so storing and later handing
            # back this exact object is exactly lossless.
            result = orig_forward(*args, **kwargs)
            per_module[cache_key] = result
            return result

        module.forward = wrapped_forward


def _grad_is_enabled() -> bool:
    """``torch.is_grad_enabled()``, or ``False`` if torch isn't importable.

    Lazy/guarded import per the module docstring: this keeps every memo wrapper
    exercisable in pure-Python (no-torch) tests, where "grad enabled" is simply
    never the reason to skip the cache.
    """
    try:
        import torch
    except ImportError:
        return False
    return torch.is_grad_enabled()


def _infer_batch_size(args: tuple, kwargs: Dict[str, Any]) -> Any:
    """Best-effort batch-size extraction from a wrapped forward's call, used as
    part of the memo key so ``BatchedCfg``'s batch-2 shapes (sub1s_spec.md §4.G2
    CFG subtlety) get their own entry transparently, without any special-casing
    here. Looks at the first positional/keyword argument that exposes a ``.shape``
    (a tensor) or a ``len()`` (a plain sequence); returns ``None`` if neither
    applies (a scalar-only call has no meaningful "batch" to key on, but the
    ``(schedule_key, step_index)`` prefix is already enough to disambiguate it)."""
    for value in (*args, *kwargs.values()):
        shape = getattr(value, "shape", None)
        if shape is not None and len(shape) > 0:
            return int(shape[0])
        try:
            return len(value)
        except TypeError:
            continue
    return None


__all__ = ["ModCache", "ModCacheHelper", "apply_mod_cache", "disable_mod_cache"]
