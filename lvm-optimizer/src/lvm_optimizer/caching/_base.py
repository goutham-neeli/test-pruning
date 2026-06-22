"""caching/_base.py — shared mechanism for caching levers (template).

Caching levers (FORA today; FOCA / TaylorSeer / DeepCache later) share the same
plumbing: walk the transformer's repeated blocks, install forward hooks, track the
denoise step index, and store/reuse per-block outputs within a [start_step,
end_step] window. They differ only in *policy*: when to reuse a cached output and how
to produce the output from the cache (verbatim reuse vs. Taylor extrapolation, ...).

To add a cacher: subclass :class:`BlockCache`, override the two policy hooks
(:meth:`should_reuse`, :meth:`combine`), and call ``install()`` from the lever. That
keeps each lever down to its policy instead of re-implementing the hook plumbing.

This is a scaffold — ``install()`` is intentionally left as a TODO because the hook
wiring depends on the model's block structure. torch is imported lazily (plan §13.1).
"""

from __future__ import annotations

from typing import Any, List

from ..config import CacherConfig


class BlockCache:
    """Base for block-output caches. Subclasses supply only the policy."""

    def __init__(self, cfg: CacherConfig) -> None:
        self.cfg = cfg
        self.step = 0
        self._cache: dict[int, Any] = {}     # block index -> last computed output
        self._handles: List[Any] = []        # hook handles, for remove()

    # -- shared plumbing ---------------------------------------------------- #
    def install(self, transformer) -> None:
        """Register forward hooks on the transformer's repeated blocks.

        TODO(maintainer): iterate the cacheable blocks (e.g. modules whose class name
        is in ``transformer._repeated_blocks``) and register a forward hook that, when
        :meth:`in_window` and :meth:`should_reuse`, returns :meth:`combine` of the
        cached output instead of recomputing; otherwise stores the fresh output. Bump
        :attr:`step` once per denoise step and keep handles in ``self._handles``.
        """
        raise NotImplementedError("BlockCache.install: wire hooks for your model")

    def remove(self) -> None:
        """Detach all installed hooks (for rollback / teardown)."""
        for handle in self._handles:
            try:
                handle.remove()
            except Exception:
                pass
        self._handles.clear()

    def in_window(self, step: int) -> bool:
        """Whether caching is active at ``step`` (respects start_step/end_step)."""
        if step < self.cfg.start_step:
            return False
        if self.cfg.end_step is not None and step >= self.cfg.end_step:
            return False
        return True

    # -- policy hooks (override per lever) ---------------------------------- #
    def should_reuse(self, step: int) -> bool:
        """Reuse cached features at ``step`` instead of recomputing?

        e.g. FORA: reuse when ``step % cfg.cache_interval != 0`` within the window;
        TaylorSeer / FOCA apply their own criteria.
        """
        raise NotImplementedError

    def combine(self, cached: Any, step: int) -> Any:
        """Produce this step's block output from the cache.

        e.g. FORA returns ``cached`` verbatim; TaylorSeer extrapolates from cached
        derivatives.
        """
        raise NotImplementedError
