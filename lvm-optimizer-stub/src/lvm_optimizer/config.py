"""Typed configuration layer (stub skeleton).

Each lever owns a typed config; the top-level ``OptimizationConfig`` holds them in
category slots and returns them in canonical order. Serialization (save/load),
versioning, and migration are intentionally omitted from this stub.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar, Dict, List

# Canonical category order — compiler is always terminal.
_CATEGORY_ORDER: Dict[str, int] = {
    "sampler": 0,
    "cacher": 1,
    "attention": 2,   # reserved
    "quantizer": 3,   # reserved
    "compiler": 4,
}


@dataclass
class LeverConfig:
    """Base class for every lever's config. Subclasses add typed fields."""

    enabled: bool = True

    # Set by each subclass:
    category: ClassVar[str]
    lever_name: ClassVar[str]


@dataclass
class Olss(LeverConfig):
    category: ClassVar[str] = "sampler"
    lever_name: ClassVar[str] = "olss"
    num_inference_steps: int = 8
    num_basis: int = 4


@dataclass
class Fora(LeverConfig):
    category: ClassVar[str] = "cacher"
    lever_name: ClassVar[str] = "fora"
    threshold: float = 0.08
    cache_interval: int = 3
    start_step: int = 0
    end_step: int | None = None


@dataclass
class Compile(LeverConfig):
    category: ClassVar[str] = "compiler"
    lever_name: ClassVar[str] = "compile"
    mode: str = "max-autotune"
    fullgraph: bool = True
    dynamic: bool = False
    regional: bool = True
    compile_vae: bool = False
    warmup: bool = True
    warmup_runs: int = 2


@dataclass
class AOTI(LeverConfig):
    category: ClassVar[str] = "compiler"
    lever_name: ClassVar[str] = "aoti"
    package_path: str = "transformer.pt2"
    max_autotune: bool = True
    dynamic_shapes: bool = False
    example_height: int = 1024
    example_width: int = 1024
    example_steps: int = 4


@dataclass
class QualityGate:
    min_psnr: float | None = None
    min_ssim: float | None = None
    max_latency_ms: float | None = None
    reference_prompt: str = "a photo of a cat, high detail"


@dataclass
class OptimizationConfig:
    sampler: LeverConfig | None = None
    caching: LeverConfig | None = None
    compile: LeverConfig | None = None        # holds Compile OR AOTI
    quality_gate: QualityGate | None = None
    device: str | None = None
    calibration_data: Any | None = None       # reserved for future fit-levers

    def active_levers(self) -> List[LeverConfig]:
        """Enabled lever configs, sorted into canonical category order."""
        slots = [self.sampler, self.caching, self.compile]
        active = [s for s in slots if s is not None and getattr(s, "enabled", True)]
        return sorted(active, key=lambda c: _CATEGORY_ORDER.get(c.category, 99))
