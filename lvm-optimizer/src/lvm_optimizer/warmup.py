"""Warmup utility (plan §7).

``torch.compile`` compiles + autotunes on the first call (slow); ``reduce-overhead``
captures CUDA graphs that need a warmup; AOTI has no first-call compile but still
benefits from allocator/cudagraph warmup and acts as a correctness check. Running a
few throwaway inferences at the deployment shape absorbs that cost so the first
*served* request is fast.

Public API: ``lvmo.warmup(pipe, ...)``. Also called by the compile/aoti levers via
their ``cfg.warmup`` flag (plan §6.3/§6.4).
"""

from __future__ import annotations

from typing import Any


def warmup(
    pipe,
    *,
    num_runs: int = 2,
    prompt: str = "warmup",
    height: int = 1024,
    width: int = 1024,
    steps: int = 4,
    ctx: Any = None,
) -> None:
    """Run a few throwaway inferences to trigger compilation/autotune/cudagraph capture.

    The warmup shape **must match the deployment shape** for compile/AOTI to hit the
    size-specialized kernels — pass the real ``height``/``width``/``steps``.

    ``num_runs=1`` triggers compilation; ``2`` also stabilizes autotune/cudagraphs.
    CUDA is synchronized between runs, output is swallowed, and this is a safe no-op
    if ``pipe`` is not callable. ``ctx`` is accepted for forward-compatibility and is
    currently unused (callers pass the explicit target shape).
    """
    if not callable(pipe):
        return

    try:
        import torch
    except Exception:
        torch = None

    for _ in range(max(0, num_runs)):
        try:
            _ = pipe(prompt, height=height, width=width, num_inference_steps=steps)
        except TypeError:
            # pipe may not accept these kwargs (e.g. a fake/minimal pipe).
            _ = pipe(prompt)
        if torch is not None and torch.cuda.is_available():
            torch.cuda.synchronize()
