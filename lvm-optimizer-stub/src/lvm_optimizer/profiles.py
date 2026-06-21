"""profiles.py — named presets that return an OptimizationConfig (plan §2.3).

A profile is just a function returning an :class:`OptimizationConfig`; adding one is
adding an entry to ``_PROFILES``. Looked up by string by ``optimize()``.
"""

from __future__ import annotations

from typing import Callable, Dict, List

from .config import AOTI, Compile, Fora, Olss, OptimizationConfig


def _quality() -> OptimizationConfig:
    # Compile only; no step reduction, no caching — maximize fidelity.
    return OptimizationConfig(compile=Compile(mode="max-autotune"))


def _balanced() -> OptimizationConfig:
    # Step reduction + caching + compile. The default.
    return OptimizationConfig(sampler=Olss(), caching=Fora(), compile=Compile())


def _max() -> OptimizationConfig:
    # Most aggressive (plan §2.3): olss (fewer steps) + fora (aggressive) + aoti.
    # Most aggressive: olss (fewer steps) + fora + aoti. NOTE: in the full
    # lvm-optimizer the §8 compatibility check rejects fora + aoti; this stub's
    # minimal engine does not enforce it, so "max" applies (no-op) without error.
    return OptimizationConfig(
        sampler=Olss(num_inference_steps=4),
        caching=Fora(threshold=0.12, cache_interval=4),
        compile=AOTI(max_autotune=True),
    )


_PROFILES: Dict[str, Callable[[], OptimizationConfig]] = {
    "quality": _quality,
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
