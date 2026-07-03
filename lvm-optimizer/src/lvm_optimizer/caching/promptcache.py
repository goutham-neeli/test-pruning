"""caching/promptcache.py — prompt-embedding micro-cache (sub1s_spec.md §4.G1).

Wraps ``pipe.encode_prompt`` with a small LRU memo keyed on the call's own
(hashable) arguments. Exactly lossless: a cache hit returns the *same* tensors
``encode_prompt`` would have produced for an identical call — nothing is
approximated, nothing is recomputed with reduced precision.

**Headline win** (plan §1.3): under true CFG the pipeline hardcodes
``negative_prompt = ""`` and re-encodes it through the full 512-token Qwen3 text
encoder on **every** ``pipe(...)`` call — a fixed, non-trivial cost that is 100%
redundant after the first generation (the string, ``max_sequence_length``, and
every other argument are identical run to run). This lever memoizes that call (and
any other repeated ``(prompt, ...)`` call, e.g. batch generation over a fixed
prompt list) for free.

**Cache key** — built from the call's *bound* arguments (``inspect.signature(...).
bind(...)``, so positional and keyword call styles collapse to the same key):

- ``prompt`` (``str | list[str]``): normalized to a ``tuple[str, ...]`` — a bare
  string and a single-element list of the same string are the same request to
  ``encode_prompt`` (it does ``prompt = [prompt] if isinstance(prompt, str) else
  prompt`` internally), so they must hit the same cache entry.
- Every other argument (``device``, ``num_images_per_prompt``,
  ``max_sequence_length``, ``text_encoder_out_layers``, ...): included verbatim if
  hashable; a ``torch.device``/``torch.dtype`` value is normalized via ``str(...)``
  so equivalent devices given in different Python representations still collapse
  to one key.
- **Any unhashable argument** (most importantly ``prompt_embeds`` — a tensor, when
  the caller already has embeddings and wants ``encode_prompt`` to pass them
  through untouched) makes the whole call **bypass the cache**: it is forwarded to
  the original method directly, uncached, every time. This is deliberate — trying
  to hash/key on a tensor would be wrong (and tensors aren't hashable anyway).

Eviction is a plain LRU (``collections.OrderedDict`` + ``move_to_end``/
``popitem``), capped at ``max_entries`` (default 32) — comfortably more than the
"one real prompt + the constant uncond prompt" working set of a single-prompt
deployment, while bounding memory for callers who sweep many prompts.

Returned tensors are **not cloned**: the stored tuple is handed back as-is on a
hit. This is safe as long as callers treat ``encode_prompt``'s return value as
read-only (the diffusers pipelines do — they feed it straight into the transformer
forward) — documented here rather than paying a defensive `.clone()` on every hit.

torch is not imported here — this module only stores/returns whatever
``encode_prompt`` returns (opaque objects to us) and normalizes cache-key values
with duck typing — so it stays import-cheap (plan §13.1).
"""

from __future__ import annotations

import collections
import functools
import inspect
import warnings
from dataclasses import dataclass
from typing import Any, Callable, ClassVar, Dict, List, Optional

from ..config import CacherConfig
from ..registry import register_lever

# Sentinel returned by ``_normalize_value`` for anything that can't safely become
# part of a cache key (unhashable objects — tensors chief among them).
_UNHASHABLE = object()


@dataclass
class PromptCache(CacherConfig):
    lever_name: ClassVar[str] = "prompt_cache"
    max_entries: int = 32


@register_lever(
    category="cacher",
    name="prompt_cache",
    config_cls=PromptCache,
    status="stable",
    supported_torch=">=2.8",
)
def prompt_cache(pipe, cfg: PromptCache, ctx):
    """Install an LRU cache in front of ``pipe.encode_prompt`` (see
    :func:`apply_prompt_cache`).

    Best-effort like every lever in this tree: if ``pipe`` has no ``encode_prompt``
    method this warns and no-ops rather than raising (sub1s_spec.md §2). Composes
    freely with every other lever — this only touches the prompt-encoding call, not
    the transformer or scheduler.
    """
    apply_prompt_cache(pipe, max_entries=cfg.max_entries)
    return pipe


def apply_prompt_cache(pipe: Any, max_entries: int = 32) -> Optional["PromptCacheHelper"]:
    """Wrap ``pipe.encode_prompt`` with an LRU memo cache.

    Parameters
    ----------
    pipe : Any
        The diffusers pipeline. ``pipe.encode_prompt`` is read once (the original
        bound method is kept both for cache-miss/bypass calls and for
        :func:`disable_prompt_cache`) and then replaced by an instance attribute
        that shadows the class method — the same "store original, set instance
        attribute" pattern used by every wrapping lever in this tree.
    max_entries : int
        Maximum number of distinct calls kept in the LRU (default 32).

    Returns
    -------
    Optional[PromptCacheHelper]
        The installed helper (also stashed on ``pipe._lvmo_prompt_cache`` for
        introspection/disable), or ``None`` if ``pipe`` has no ``encode_prompt``
        (warns instead of raising).
    """
    if not hasattr(pipe, "encode_prompt"):
        warnings.warn(
            "prompt_cache: pipe has no 'encode_prompt' method; skipping (no-op).",
            stacklevel=2,
        )
        return None
    helper = PromptCacheHelper(pipe, max_entries=max_entries)
    helper.enable()
    pipe._lvmo_prompt_cache = helper
    return helper


def disable_prompt_cache(pipe: Any) -> None:
    """Restore ``pipe.encode_prompt`` to its pre-cache implementation.

    Parameters
    ----------
    pipe : Any
        The diffusers pipeline ``prompt_cache`` was applied to. No-op if the lever
        was never applied (or applied and already disabled).
    """
    helper = getattr(pipe, "_lvmo_prompt_cache", None)
    if helper is not None:
        helper.disable()
        del pipe._lvmo_prompt_cache


class PromptCacheHelper:
    """LRU memo cache installed in front of a pipeline's ``encode_prompt``.

    Parameters
    ----------
    pipe : Any
        The diffusers pipeline whose ``encode_prompt`` is wrapped.
    max_entries : int
        Maximum number of distinct calls kept in the LRU cache.

    Attributes
    ----------
    hits, misses, bypassed : int
        Running counters exposed for introspection/reporting: ``hits`` — calls
        served from the cache; ``misses`` — calls that computed and stored a new
        entry; ``bypassed`` — calls with an unhashable argument (e.g.
        ``prompt_embeds``) that always call through uncached.
    """

    def __init__(self, pipe: Any, max_entries: int = 32) -> None:
        self.pipe = pipe
        self.max_entries = max_entries
        self._cache: "collections.OrderedDict[tuple, Any]" = collections.OrderedDict()
        self._orig_encode_prompt: Optional[Callable] = None
        self.hits = 0
        self.misses = 0
        self.bypassed = 0

    def enable(self) -> None:
        """Wrap ``self.pipe.encode_prompt`` with the memo cache."""
        orig = self.pipe.encode_prompt
        self._orig_encode_prompt = orig

        @functools.wraps(orig)
        def wrapped_encode_prompt(*args, **kwargs):  # noqa: ANN202
            key = _make_key(orig, args, kwargs)
            if key is None:
                # Unhashable/tensor argument present (e.g. prompt_embeds) or a call
                # shape the signature can't bind: never cache, always call through.
                self.bypassed += 1
                return orig(*args, **kwargs)
            if key in self._cache:
                self.hits += 1
                self._cache.move_to_end(key)
                return self._cache[key]
            result = orig(*args, **kwargs)
            self.misses += 1
            self._cache[key] = result
            self._cache.move_to_end(key)
            if len(self._cache) > self.max_entries:
                self._cache.popitem(last=False)  # evict least-recently-used
            return result

        self.pipe.encode_prompt = wrapped_encode_prompt

    def disable(self) -> None:
        """Restore the original ``encode_prompt`` and drop the cache."""
        if self._orig_encode_prompt is not None:
            self.pipe.encode_prompt = self._orig_encode_prompt
            self._orig_encode_prompt = None
        self._cache.clear()

    def reset(self) -> None:
        """Clear cached entries (counters are left alone — they're cumulative
        introspection stats, not cache state). Not wired to any automatic hook:
        unlike the transformer-wrapping cachers, prompt encoding isn't tied to the
        denoise schedule, so there is no natural "reset every generation" moment —
        exposed for callers who want to bound memory/staleness manually."""
        self._cache.clear()


# --------------------------------------------------------------------------- #
# Cache-key construction
# --------------------------------------------------------------------------- #
def _make_key(orig: Callable, args: tuple, kwargs: Dict[str, Any]) -> Optional[tuple]:
    """Build a hashable cache key from an ``encode_prompt`` call, or ``None`` if the
    call should bypass the cache (unhashable argument, or a call shape that doesn't
    bind to ``orig``'s signature).

    Binding via ``inspect.signature(orig).bind(...)`` means positional and keyword
    call styles for the same logical arguments produce the same key (the vendored
    pipeline always calls ``encode_prompt(prompt=..., prompt_embeds=..., device=...,
    num_images_per_prompt=..., max_sequence_length=..., text_encoder_out_layers=...)``
    by keyword, but this doesn't assume that).
    """
    try:
        bound = inspect.signature(orig).bind(*args, **kwargs)
    except TypeError:
        return None
    bound.apply_defaults()

    key_items: List[tuple] = []
    for name, value in bound.arguments.items():
        if name == "prompt":
            try:
                key_items.append((name, _normalize_prompt(value)))
            except TypeError:
                return None
            continue
        normalized = _normalize_value(value)
        if normalized is _UNHASHABLE:
            return None
        key_items.append((name, normalized))
    return tuple(key_items)


def _normalize_prompt(value: Any) -> tuple:
    """Normalize the ``prompt`` argument (``str | list[str]``) to ``tuple[str,
    ...]`` so a bare string and an equivalent single-element list key identically.
    Raises ``TypeError`` for anything else (caught by :func:`_make_key`, which then
    bypasses the cache for that call)."""
    if isinstance(value, str):
        return (value,)
    if isinstance(value, (list, tuple)) and all(isinstance(v, str) for v in value):
        return tuple(value)
    raise TypeError(f"prompt_cache: unsupported 'prompt' type {type(value)!r}")


def _normalize_value(value: Any) -> Any:
    """Normalize one non-``prompt`` argument/kwarg value into a hashable key
    component, or return the ``_UNHASHABLE`` sentinel when it can't be (tensors,
    dicts, and anything else without a stable ``hash()`` — those calls bypass the
    cache entirely, per :func:`_make_key`)."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, tuple)):
        normalized = []
        for item in value:
            n = _normalize_value(item)
            if n is _UNHASHABLE:
                return _UNHASHABLE
            normalized.append(n)
        return tuple(normalized)
    # torch.device / torch.dtype (and anything else duck-typed the same way):
    # collapse to their string form so equivalent values given in different Python
    # representations (e.g. a device object vs. its string form) still key alike.
    # Checked by name, not isinstance, so this module never imports torch.
    if type(value).__module__ == "torch" and type(value).__name__ in ("device", "dtype"):
        return str(value)
    try:
        hash(value)
    except TypeError:
        return _UNHASHABLE
    return value


__all__ = ["PromptCache", "PromptCacheHelper", "apply_prompt_cache", "disable_prompt_cache"]
