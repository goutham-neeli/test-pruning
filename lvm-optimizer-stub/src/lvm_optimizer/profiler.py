"""Lightweight inference profiler (plan §10.5).

Measures wall-clock latency and captures a representative output so the
orchestrator can evaluate quality gates (PSNR/SSIM) and report per-lever latency
deltas (plan §5.3, §13.7).

The plan notes a profiler "already exists in a working prototype" — none was
present in the tree, so this is a clean, minimal implementation with the
``Profiler`` / ``ProfileResult`` surface the orchestrator depends on.

torch is imported lazily; importing this module never requires it.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, List, Optional

# Sentinel so callers can pass ``steps=None`` (meaning "don't override the pipe's
# default") distinctly from "not provided".
_UNSET = object()


@dataclass
class ProfileResult:
    """Outcome of a profiling run.

    Attributes:
        latency_ms: representative (median) per-run latency in milliseconds.
        output: a captured output (e.g. the generated image/array) for quality
            comparison; ``None`` when ``capture_output=False``.
        latencies_ms: all timed-run latencies (sorted).
        num_runs: number of timed runs.
        device: ``"cuda"`` when CUDA timing/sync was used, else ``None``.
    """

    latency_ms: float
    output: Any = None
    latencies_ms: List[float] = field(default_factory=list)
    num_runs: int = 0
    device: Optional[str] = None


class Profiler:
    """Times ``pipe(prompt, ...)`` calls and captures an output.

    Defaults can be set on the instance and overridden per :meth:`profile` call so
    the orchestrator can profile the reference and each post-lever pipe identically.
    """

    def __init__(
        self,
        *,
        warmup_runs: int = 1,
        timed_runs: int = 3,
        prompt: str = "a photo of a cat, high detail",
        height: int = 1024,
        width: int = 1024,
        steps: Optional[int] = None,
    ) -> None:
        self.warmup_runs = warmup_runs
        self.timed_runs = timed_runs
        self.prompt = prompt
        self.height = height
        self.width = width
        self.steps = steps

    def profile(
        self,
        pipe,
        *,
        prompt: Optional[str] = None,
        height: Optional[int] = None,
        width: Optional[int] = None,
        steps: Any = _UNSET,
        warmup_runs: Optional[int] = None,
        timed_runs: Optional[int] = None,
        capture_output: bool = True,
    ) -> ProfileResult:
        prompt = self.prompt if prompt is None else prompt
        height = self.height if height is None else height
        width = self.width if width is None else width
        steps = self.steps if steps is _UNSET else steps
        warmup_runs = self.warmup_runs if warmup_runs is None else warmup_runs
        timed_runs = self.timed_runs if timed_runs is None else timed_runs

        torch = _try_torch()
        device = "cuda" if (torch is not None and torch.cuda.is_available()) else None

        for _ in range(max(0, warmup_runs)):
            self._run(pipe, prompt, height, width, steps)
            _sync(torch)

        latencies: List[float] = []
        last_output = None
        for _ in range(max(1, timed_runs)):
            t0 = time.perf_counter()
            result = self._run(pipe, prompt, height, width, steps)
            _sync(torch)
            latencies.append((time.perf_counter() - t0) * 1000.0)
            if capture_output:
                last_output = _extract_output(result)

        latencies.sort()
        median = latencies[len(latencies) // 2]
        return ProfileResult(
            latency_ms=median,
            output=last_output,
            latencies_ms=latencies,
            num_runs=len(latencies),
            device=device,
        )

    @staticmethod
    def _run(pipe, prompt, height, width, steps):
        kwargs = {}
        if height is not None:
            kwargs["height"] = height
        if width is not None:
            kwargs["width"] = width
        if steps is not None:
            kwargs["num_inference_steps"] = steps
        try:
            return pipe(prompt, **kwargs)
        except TypeError:
            # pipe may not accept these kwargs (e.g. a fake/minimal pipe).
            return pipe(prompt)


def _try_torch():
    try:
        import torch

        return torch
    except Exception:
        return None


def _sync(torch) -> None:
    if torch is not None and torch.cuda.is_available():
        torch.cuda.synchronize()


def _extract_output(result):
    images = getattr(result, "images", None)
    if images:
        return images[0]
    return result
