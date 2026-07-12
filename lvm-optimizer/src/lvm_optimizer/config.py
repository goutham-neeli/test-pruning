"""Typed configuration layer (plan §4).

Each lever owns a small typed config object (a :class:`LeverConfig` subclass). The
top-level :class:`OptimizationConfig` holds them in **category slots** rather than
flat kwargs, which keeps autocomplete + per-lever validation, avoids cross-lever
name collisions, lets third-party levers slot in their own dataclass, and
serializes cleanly (plan §2.1).

Serialization embeds a version/env stamp and validates it on load (plan §13.2):
configs are never reinterpreted silently across schema/library/torch drift.

This module imports torch only lazily (via :mod:`hardware`) when *serializing*, so
``import lvm_optimizer`` stays cheap and works without torch (plan §13.1).
"""

from __future__ import annotations

import dataclasses
import json
import warnings
from dataclasses import dataclass, fields
from typing import Any, ClassVar, Dict, List, Optional

from . import hardware

# Bump when the serialized layout changes; gate migrations on it (plan §13.2).
SCHEMA_VERSION = 1

# Canonical category order (plan §5.1, extended by sub1s_spec.md §2). compiler is
# always terminal because torch.compile / torch.export trace the *final* module
# graph; fusion folds weights (LoRA) so it must precede quantizer, which must
# precede the compiler so autotuning sees the quantized GEMMs. merging swaps block
# classes, so it must precede cachers (they capture block/transformer forwards at
# apply time and would otherwise cache the un-merged path).
_CATEGORY_ORDER: Dict[str, int] = {
    "runtime": 0,     # process/backend flags — first, they affect everything after
    "pipeline": 1,    # pipeline-structure rewrites (e.g. batched CFG)
    "sampler": 2,
    "merging": 3,     # token-merging block rewrites (e.g. SDTM) — before cachers
    "cacher": 4,
    "attention": 5,
    "fusion": 6,      # weight-level fusion (LoRA fold-in) — before quantizer
    "quantizer": 7,
    "compiler": 8,
}

# (category, lever_name) -> LeverConfig subclass. Populated by __init_subclass__ so
# from_dict can rebuild the right concrete config without importing lever modules.
_CONFIG_REGISTRY: Dict[tuple[str, str], type] = {}


# --------------------------------------------------------------------------- #
# Base lever config
# --------------------------------------------------------------------------- #
@dataclass
class LeverConfig:
    """Base class for every lever's config. Subclasses add typed fields.

    Subclasses must set the class attributes ``category`` and ``lever_name``; doing
    so auto-registers the subclass for deserialization.
    """

    enabled: bool = True

    # Set by each subclass (class-level, not dataclass fields):
    category: ClassVar[str]
    lever_name: ClassVar[str]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        category = getattr(cls, "category", None)
        lever_name = getattr(cls, "lever_name", None)
        if category is not None and lever_name is not None:
            _CONFIG_REGISTRY[(category, lever_name)] = cls

    def to_dict(self) -> dict:
        """Serialize to ``{"category", "lever", "params": {...}}``."""
        params = {f.name: getattr(self, f.name) for f in fields(self)}
        return {"category": self.category, "lever": self.lever_name, "params": params}

    @classmethod
    def from_dict(cls, d: dict) -> "LeverConfig":
        """Rebuild a lever config.

        Called on the base class it dispatches to the concrete subclass via
        ``(category, lever)``; called on a subclass it constructs that subclass.
        Unknown params are ignored so old/forward configs still load (plan §13.2).
        """
        target = cls
        if cls is LeverConfig:
            key = (d.get("category"), d.get("lever"))
            target = _CONFIG_REGISTRY.get(key)
            if target is None:
                raise ValueError(
                    f"Unknown lever config {key!r}; registered: {sorted(_CONFIG_REGISTRY)}"
                )
        valid = {f.name for f in fields(target)}
        params = {k: v for k, v in d.get("params", {}).items() if k in valid}
        return target(**params)


# --------------------------------------------------------------------------- #
# Per-category base configs (shared fields live here)
# --------------------------------------------------------------------------- #
# Each category gets a base config carrying the fields common to *every* lever in
# that category. A concrete lever subclasses its category base and adds only its
# own fields, so adding e.g. another cacher (FOCA, TaylorSeer) doesn't repeat the
# shared knobs. The bases set ``category`` but no ``lever_name``, so __init_subclass__
# does NOT register them as concrete configs — only the leaf subclasses register.
@dataclass
class SamplerConfig(LeverConfig):
    """Common config for sampler levers (step-count reducers)."""

    category: ClassVar[str] = "sampler"
    num_inference_steps: int = 8        # target step count (subclasses may override default)


@dataclass
class CacherConfig(LeverConfig):
    """Common config for caching levers (feature reuse across denoising steps)."""

    category: ClassVar[str] = "cacher"
    cache_interval: int = 3             # recompute every Nth step; reuse cached outputs otherwise
    start_step: int = 0                 # don't cache before this step
    backbone_calls_per_step: int = 1    # transformer forward passes per denoise step (2 under CFG)
    end_step: int | None = None         # (unused by FORA; kept for the BlockCache template)


@dataclass
class AttentionConfig(LeverConfig):
    """Common config for attention-backend levers (drop-in SDPA replacements).

    Attention levers swap the model's scaled-dot-product attention for a faster
    backend (quantized / fused kernels). ``fallback`` is shared by every such lever:
    when an individual attention call has a shape/dtype the backend can't handle, it
    transparently defers to PyTorch's own SDPA instead of erroring — so the swap is
    safe to install pipeline-wide.
    """

    category: ClassVar[str] = "attention"
    fallback: bool = True               # defer to torch SDPA on unsupported shapes/dtypes


@dataclass
class CompilerConfig(LeverConfig):
    """Common config for compiler levers (torch.compile / AOTInductor)."""

    category: ClassVar[str] = "compiler"
    warmup: bool = True                 # run throwaway inferences to absorb JIT/autotune
    warmup_runs: int = 2


@dataclass
class QuantizerConfig(LeverConfig):
    """Common config for quantizer levers (low-precision weight/activation GEMMs)."""

    category: ClassVar[str] = "quantizer"


@dataclass
class FusionConfig(LeverConfig):
    """Common config for fusion levers (weight-level graph simplification, e.g.
    folding LoRA adapters into their base linears)."""

    category: ClassVar[str] = "fusion"


@dataclass
class MergingConfig(LeverConfig):
    """Common config for token-merging levers (dynamic token-count reducers that
    merge redundant tokens inside the backbone and unmerge them after each
    sub-block, e.g. SDTM/ToMe-style methods)."""

    category: ClassVar[str] = "merging"
    ratio: float = 0.5                  # basic fraction of image tokens to merge


@dataclass
class RuntimeConfig(LeverConfig):
    """Common config for runtime levers (process/backend/global tuning flags)."""

    category: ClassVar[str] = "runtime"


@dataclass
class PipelineConfig(LeverConfig):
    """Common config for pipeline levers (denoise-loop structure rewrites)."""

    category: ClassVar[str] = "pipeline"


# --------------------------------------------------------------------------- #
# Concrete per-lever configs  — plan §4.2
# --------------------------------------------------------------------------- #
# These are *co-located with their levers*, not defined here: each lever module
# (e.g. ``sampler/olss.py``, ``caching/fora.py``, ``compiler/compile.py``) defines
# its own config subclassing the category base above, registers itself, and its
# subpackage ``__init__`` re-exports the config. The top-level package aggregates
# those. So adding a lever touches one module + its subpackage __init__ — never this
# file. (They are still registered for ``from_dict`` via __init_subclass__ when the
# lever module is imported, which happens at package import.)


# --------------------------------------------------------------------------- #
# Quality gate  — plan §4.3
# --------------------------------------------------------------------------- #
@dataclass
class QualityGate:
    min_psnr: float | None = None       # vs reference output (pre-optimization)
    min_ssim: float | None = None
    max_latency_ms: float | None = None
    reference_prompt: str = "a photo of a cat, high detail"

    def to_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, d: dict) -> "QualityGate":
        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in valid})


# --------------------------------------------------------------------------- #
# Top-level config  — plan §4.4
# --------------------------------------------------------------------------- #
@dataclass
class OptimizationConfig:
    sampler: LeverConfig | None = None
    caching: LeverConfig | None = None
    attention: LeverConfig | None = None      # holds an attention-backend lever (e.g. SageAttention2)
    quantizer: LeverConfig | None = None      # holds a quantizer lever (e.g. Fp8)
    compile: LeverConfig | None = None        # holds Compile OR AOTI (one compiler)
    # Levers that don't fit (or would collide in) the named slots above — e.g.
    # several cacher-category levers at once (CfgCache + ControlNetCache), runtime
    # flags, LoRA fusion. Sorted into canonical category order together with the
    # named slots; relative order within a category is preserved (sub1s_spec.md §2).
    extras: List[LeverConfig] = dataclasses.field(default_factory=list)
    quality_gate: QualityGate | None = None
    device: str | None = None                 # None => autodetect (hardware.detect)
    calibration_data: Any | None = None       # reserved for future fit-levers; not serialized
    # Runtime example inputs per compiled component, e.g.
    #   {"transformer": {<forward kwargs>}, "vae.decode": (latent,)}
    # Used by compile/aoti for warmup and by aoti for export. Not serialized.
    example_inputs: Any | None = None

    def active_levers(self) -> List[LeverConfig]:
        """Enabled lever configs, sorted into canonical category order (§5.1)."""
        slots = [self.sampler, self.caching, self.attention, self.quantizer, self.compile]
        slots += list(self.extras or [])
        active = [s for s in slots if s is not None and getattr(s, "enabled", True)]
        # sorted() is stable: extras keep their relative order within a category.
        return sorted(active, key=lambda c: _CATEGORY_ORDER.get(c.category, 99))

    def resolve_example_inputs(self) -> Any:
        """Return ``example_inputs``, filling in (and storing) the hardcoded default
        when none was provided. Called by the compiler levers at apply time."""
        if self.example_inputs is None:
            self.example_inputs = default_example_inputs()
        return self.example_inputs

    # -- serialization (plan §13.2: stamped + validated) -------------------- #
    def to_dict(self) -> dict:
        return {
            "schema_version": SCHEMA_VERSION,
            "lvm_optimizer_version": _pkg_version(),
            "torch_version": hardware.torch_version(),
            "device_capability": hardware.capability_string(),
            "device": self.device,
            "levers": {
                "sampler": self.sampler.to_dict() if self.sampler else None,
                "caching": self.caching.to_dict() if self.caching else None,
                "attention": self.attention.to_dict() if self.attention else None,
                "quantizer": self.quantizer.to_dict() if self.quantizer else None,
                "compile": self.compile.to_dict() if self.compile else None,
                "extras": [e.to_dict() for e in (self.extras or [])],
            },
            "quality_gate": self.quality_gate.to_dict() if self.quality_gate else None,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "OptimizationConfig":
        d = _migrate(d)
        levers = d.get("levers", {})

        def _slot(name: str) -> LeverConfig | None:
            sd = levers.get(name)
            return LeverConfig.from_dict(sd) if sd else None

        qg = d.get("quality_gate")
        return cls(
            sampler=_slot("sampler"),
            caching=_slot("caching"),
            attention=_slot("attention"),
            quantizer=_slot("quantizer"),
            compile=_slot("compile"),
            extras=[LeverConfig.from_dict(sd) for sd in (levers.get("extras") or []) if sd],
            quality_gate=QualityGate.from_dict(qg) if qg else None,
            device=d.get("device"),
        )

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "OptimizationConfig":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def default_example_inputs() -> dict:
    """Hardcoded fallback example inputs, used when ``OptimizationConfig.example_inputs``
    is not provided (see :meth:`OptimizationConfig.resolve_example_inputs`).

    Standard FLUX.2-Klein transformer at 1024x1024, bf16. torch is imported lazily, so
    this is only paid at lever time — never at ``import lvm_optimizer``. This is a
    placeholder until the input-builder module lands; replace/extend as needed.
    """
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16
    img_seq, in_channels = 4096, 128          # 64x64 packed latent grid for 1024x1024
    txt_seq, joint_attention_dim = 512, 15360
    h = w = 64
    img_ids = torch.cartesian_prod(
        torch.arange(1), torch.arange(h), torch.arange(w), torch.arange(1)
    ).to(device).contiguous()                 # (img_seq, 4)
    txt_ids = torch.cartesian_prod(
        torch.arange(1), torch.arange(1), torch.arange(1), torch.arange(txt_seq)
    ).to(device).contiguous()                 # (txt_seq, 4)
    return {
        "transformer": dict(
            hidden_states=torch.randn(1, img_seq, in_channels, device=device, dtype=dtype),
            encoder_hidden_states=torch.randn(
                1, txt_seq, joint_attention_dim, device=device, dtype=dtype
            ),
            timestep=torch.full((1,), 0.5, device=device, dtype=dtype),
            img_ids=img_ids,
            txt_ids=txt_ids,
            guidance=None,
            return_dict=False,
        ),
    }


def _pkg_version() -> str:
    """Installed package version (setuptools-scm), or a sentinel if not installed."""
    try:
        from importlib.metadata import PackageNotFoundError, version

        try:
            return version("lvm-optimizer")
        except PackageNotFoundError:
            return "0.0.0+unknown"
    except Exception:
        return "0.0.0+unknown"


def _migrate(d: dict) -> dict:
    """Validate the schema version and warn loudly on env drift (plan §13.2).

    Future schema bumps add real migrations here, keyed on ``schema_version``; a
    config is never silently reinterpreted.
    """
    sv = d.get("schema_version")
    if sv is None:
        warnings.warn(
            "OptimizationConfig has no schema_version; assuming current "
            f"({SCHEMA_VERSION}).",
            stacklevel=2,
        )
    elif sv != SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported config schema_version={sv} (this build understands "
            f"{SCHEMA_VERSION}). No migration is registered for it."
        )

    # Warn — do not fail — when the config was produced by a different
    # library/torch/capability than the current environment.
    for label, saved, current in (
        ("lvm_optimizer", d.get("lvm_optimizer_version"), _pkg_version()),
        ("torch", d.get("torch_version"), hardware.torch_version()),
        ("device capability", d.get("device_capability"), hardware.capability_string()),
    ):
        if saved is not None and current is not None and saved != current:
            warnings.warn(
                f"Config was produced with {label}={saved!r} but the current "
                f"environment has {label}={current!r}; results may differ.",
                stacklevel=2,
            )
    return d


# Public surface of this module: the config *infrastructure* only. Concrete lever
# configs (Olss/Fora/Compile/AOTI/...) are co-located with their levers and exported
# by their subpackages — see each lever module. The top-level package aggregates this
# list plus each subpackage's ``__all__``.
__all__ = [
    "LeverConfig",
    # per-category bases (subclass these when adding a lever)
    "SamplerConfig",
    "CacherConfig",
    "AttentionConfig",
    "CompilerConfig",
    "QuantizerConfig",
    "FusionConfig",
    "MergingConfig",
    "RuntimeConfig",
    "PipelineConfig",
    # other public config types
    "QualityGate",
    "OptimizationConfig",
]
