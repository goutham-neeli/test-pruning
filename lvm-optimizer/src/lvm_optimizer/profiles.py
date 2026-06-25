"""profiles.py — named presets that return an OptimizationConfig (plan §2.3).

A profile is just a function returning an :class:`OptimizationConfig`; adding one is
adding an entry to ``_PROFILES``. Looked up by string by ``optimize()``.
"""

from __future__ import annotations

from typing import Callable, Dict, List

from .caching import Fora
from .compiler import AOTI, Compile
from .config import OptimizationConfig
from .sampler import Olss


def _quality() -> OptimizationConfig:
    # Compile only; no step reduction, no caching — maximize fidelity.
    return OptimizationConfig(compile=Compile(mode="max-autotune"))


def _lossless() -> OptimizationConfig:
    # Near-lossless speedup: feature caching (FORA) + compile, no step reduction.
    return OptimizationConfig(caching=Fora(), compile=Compile())


def _balanced() -> OptimizationConfig:
    # Step reduction + caching + compile. The default.
    return OptimizationConfig(sampler=Olss(), caching=Fora(), compile=Compile())


def _max() -> OptimizationConfig:
    # Most aggressive (plan §2.3): olss (fewer steps) + fora (aggressive) + aoti.
    # NOTE: the orchestrator's §8 check rejects fora + aoti at apply() time
    # (torch.export can't trace FORA's hooks/control flow), so profile="max" raises
    # IncompatibleLeversError until FORA is made export-compatible (or that check is
    # relaxed). Kept as the plan specifies, per maintainer's instruction.
    return OptimizationConfig(
        sampler=Olss(num_inference_steps=4),
        caching=Fora(cache_interval=4),
        compile=AOTI(max_autotune=True),
    )


_PROFILES: Dict[str, Callable[[], OptimizationConfig]] = {
    "quality": _quality,
    "lossless": _lossless,
    "balanced": _balanced,
    "max": _max,
}


def get_profile(name: str) -> OptimizationConfig:
    try:
        return _PROFILES[name]()
    except KeyError:
        raise KeyError(
            f"Unknown profile {name!r}; available: {sorted(_PROFILES)}"
        ) from None


def available_profiles() -> List[str]:
    return sorted(_PROFILES)
