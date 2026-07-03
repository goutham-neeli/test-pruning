"""profiles.py — named presets that return an OptimizationConfig (plan §2.3).

A profile is just a function returning an :class:`OptimizationConfig`; adding one is
adding an entry to ``_PROFILES``. Looked up by string by ``optimize()``.
"""

from __future__ import annotations

from typing import Callable, Dict, List

from .attention import SageAttention2
from .caching import CfgCache, ControlNetCache, Fora, ModCache, PromptCache, StepCache
from .compiler import AOTI, Compile
from .config import OptimizationConfig
from .fusion import LoraFuse
from .quantizer import Fp8
from .runtime import BackendFlags, VaeTune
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


def _turbo() -> OptimizationConfig:
    # The <1s-on-H100 recipe for FLUX.2-Klein-4B (sub1s_spec.md §6): every lever is
    # lossless or near-lossless — no step reduction. Lossless: backend flags, VAE
    # tuning, LoRA fusion, prompt/modulation caching. Near-lossless (gate on the
    # H100): sageattn2, fp8 linears, step/CFG/controlnet interval caching.
    # Alternatives (documented, not defaulted): compile=Cudagraph() when sage x
    # inductor-cudagraphs misbehaves; extras += [BatchedCfg()] *instead of* CfgCache
    # (then set backbone_calls_per_step=1 on every cacher).
    return OptimizationConfig(
        caching=StepCache(cache_interval=3, start_step=8, backbone_calls_per_step=2),
        attention=SageAttention2(),
        quantizer=Fp8(),
        compile=Compile(mode="max-autotune", targets=["transformer", "vae.decode"]),
        extras=[
            BackendFlags(),
            VaeTune(),
            LoraFuse(),
            PromptCache(),
            ModCache(),
            CfgCache(cache_interval=2, start_step=4),
            ControlNetCache(cache_interval=2, start_step=4),
        ],
    )


_PROFILES: Dict[str, Callable[[], OptimizationConfig]] = {
    "quality": _quality,
    "lossless": _lossless,
    "balanced": _balanced,
    "max": _max,
    "turbo": _turbo,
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
