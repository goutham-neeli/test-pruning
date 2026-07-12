"""profiles.py — named presets that return an OptimizationConfig (plan §2.3).

A profile is just a function returning an :class:`OptimizationConfig`; adding one is
adding an entry to ``_PROFILES``. Looked up by string by ``optimize()``.
"""

from __future__ import annotations

from typing import Callable, Dict, List

from .attention import DiTFastAttn2, SageAttention2, SpargeAttention2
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


def _turbo_sparge() -> OptimizationConfig:
    # Variant of "turbo" that swaps SageAttention2 for SpargeAttn's block-sparse kernel
    # (spargeattn2 = Sage2 INT8-QK/FP8-PV quantization *plus* tuning-free top-k sparsity
    # in one kernel). Hopper-only: on non-sm_90 hardware spargeattn2 warns and no-ops
    # (leaving torch SDPA), so prefer "turbo" off Hopper. topk / min_seq_len are
    # near-lossless-leaning defaults — sweep them on the H100 behind the quality gate.
    cfg = _turbo()
    cfg.attention = SpargeAttention2()
    return cfg


def _turbo_dfa() -> OptimizationConfig:
    # Variant of "turbo" using DiTFastAttnV2 head-wise arrow attention + caching in the
    # attention slot instead of sageattn2/spargeattn2. NOTE: dfa2 needs a *calibrated plan*
    # to compress — without one it runs full attention (no speedup). Calibrate on the H100
    # and set plan_path (see docs/levers/dfa2.md); alpha is the near-lossless knob. Because
    # dfa2 already does head-wise cross-timestep caching, this variant drops the separate
    # StepCache to avoid double-caching the same redundancy.
    cfg = _turbo()
    cfg.attention = DiTFastAttn2(alpha=0.05)
    cfg.caching = None
    return cfg


_PROFILES: Dict[str, Callable[[], OptimizationConfig]] = {
    "quality": _quality,
    "lossless": _lossless,
    "balanced": _balanced,
    "max": _max,
    "turbo": _turbo,
    "turbo-sparge": _turbo_sparge,
    "turbo-dfa": _turbo_dfa,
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
