"""quantizer/fp8.py — FP8 dynamic-activation / FP8-weight linear quantization
(sub1s_spec.md §4.A, the headline lever of the "turbo" profile).

Swaps eligible ``nn.Linear`` modules on the transformer (and controlnet, if present)
for **torchao** float8 dynamic-activation / float8-weight GEMMs (e4m3, per-row or
per-tensor scaling). This emits ``torch._scaled_mm`` calls, which Inductor fuses
under ``torch.compile`` — the ``quantizer`` category runs *after* ``fusion``
(LoRA folding) and *before* ``compiler`` by canonical category order
(``config.py::_CATEGORY_ORDER``), so autotuning always sees the final, quantized
GEMM shapes.

Only "big enough, not precision-critical" linears are touched — see
:func:`_should_quantize_linear` and the module docstring on :class:`Fp8` for the
exact predicate and the rationale for what stays bf16 (embedders, modulation/AdaLN
linears, ``proj_out``).

torchao is imported lazily inside :func:`apply_fp8` (plan §13.1) — missing torchao
raises :class:`..registry.MissingBackendError` with a pip hint, never at module
import time — so this module stays import-cheap.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, ClassVar, List, Optional

from ..config import QuantizerConfig
from ..registry import MissingBackendError, register_lever

# torch._scaled_mm (Ada/Hopper FP8 tensor cores) needs compute capability >= 8.9.
# A100 (8.0) has no FP8 tensor cores; L4/L40/RTX-4090 (8.9) and H100/H200 (9.0) do.
_MIN_CC = (8, 9)


@dataclass
class Fp8(QuantizerConfig):
    """Config for the ``quantizer/fp8`` lever.

    Attributes
    ----------
    targets : list[str]
        Pipe attribute names to quantize in place (e.g. ``pipe.transformer``,
        ``pipe.controlnet``). Missing components are skipped with a warning
        (best-effort, sub1s_spec.md §2).
    exclude : list[str]
        Substrings matched against each candidate linear's fully-qualified module
        name (``fqn``, as handed to torchao's ``filter_fn``); any match excludes it.
        Defaults cover the precision-critical linears that must stay bf16:
        ``x_embedder``/``context_embedder`` (input projections — small and/or feed
        every token, `context_embedder` alone is 15360->3072 so it clears
        ``min_dim`` and needs the name exclusion), ``time_guidance_embed`` (tiny
        timestep/guidance MLP), ``modulation`` (the three AdaLN modulation
        projections driving every block), ``norm`` (AdaLN norm linears, e.g.
        ``norm_out``), ``proj_out`` (maps to latent space — quality-critical, and
        its ~128-dim output fails ``min_dim`` anyway), ``embedder`` (catch-all for
        embedding-style linears).
    granularity : str
        ``"per_row"`` (default — per-output-row scaling, the accurate choice used
        by e.g. SageAttention2-class near-lossless kernels) or ``"per_tensor"``
        (coarser, faster to compute scales, slightly less accurate).
    min_dim : int
        Skip any linear whose ``in_features`` or ``out_features`` is below this.
        Small linears don't amortize the FP8 quant/dequant overhead and are more
        sensitive to the reduced mantissa.
    """

    lever_name: ClassVar[str] = "fp8"
    targets: List[str] = field(default_factory=lambda: ["transformer", "controlnet"])
    exclude: List[str] = field(
        default_factory=lambda: [
            "x_embedder",
            "context_embedder",
            "time_guidance_embed",
            "modulation",
            "norm",
            "proj_out",
            "embedder",
        ]
    )
    granularity: str = "per_row"     # "per_row" | "per_tensor"
    min_dim: int = 1024              # skip linears with in_features or out_features below this


@register_lever(
    category="quantizer",
    name="fp8",
    config_cls=Fp8,
    status="experimental",
    supported_torch=">=2.8",
)
def fp8(pipe, cfg: Fp8, ctx):
    """Install FP8 dynamic-activation/weight linears on ``pipe`` (see :func:`apply_fp8`).

    Runs after 'fusion/lora_fuse' (category order guarantees it — fusing LoRA
    weights into already-quantized FP8 tensors would be lossy/broken) and before
    the 'compiler' category (torch.compile/Inductor fuses the resulting
    ``torch._scaled_mm`` calls). ``aoti`` is compatible but version-sensitive
    (orchestrator warns, sub1s_spec.md §5); prefer 'compile'.
    """
    apply_fp8(
        pipe,
        targets=cfg.targets,
        exclude=cfg.exclude,
        granularity=cfg.granularity,
        min_dim=cfg.min_dim,
        hardware=getattr(ctx, "hardware", None),
    )
    return pipe


def apply_fp8(
    pipe,
    *,
    targets: Optional[List[str]] = None,
    exclude: Optional[List[str]] = None,
    granularity: str = "per_row",
    min_dim: int = 1024,
    hardware: Any = None,
) -> Any:
    """Quantize eligible linears on ``targets`` components of ``pipe`` to FP8.

    Best-effort per sub1s_spec.md §2: a missing component (e.g. no ``pipe.controlnet``)
    warns and is skipped, never raises; the only hard failure is a missing torchao
    install (:class:`..registry.MissingBackendError`).

    Parameters
    ----------
    pipe : Any
        The diffusers pipeline. Each name in ``targets`` is resolved as a (possibly
        dotted) attribute of ``pipe`` and quantized in place.
    targets : list[str], optional
        Defaults to ``["transformer", "controlnet"]`` (:class:`Fp8`'s default).
    exclude : list[str], optional
        Substring exclusion list matched against each linear's fqn. Defaults to
        :class:`Fp8`'s default (empty list here — callers going through the lever
        function always pass ``cfg.exclude`` explicitly).
    granularity : str
        ``"per_row"`` or ``"per_tensor"`` — see :class:`Fp8`.
    min_dim : int
        Minimum ``in_features``/``out_features`` to be eligible — see :class:`Fp8`.
    hardware : Any, optional
        A :class:`..hardware.HardwareInfo`-like object (duck-typed: only ``.cc`` is
        read). When absent or its ``cc`` is ``None``, compute capability is queried
        from torch directly.

    Returns
    -------
    Any
        ``pipe`` (mutated in place; components are quantized in place by torchao,
        no module is replaced).
    """
    targets = list(targets) if targets is not None else ["transformer", "controlnet"]
    exclude = list(exclude) if exclude is not None else []

    import torch
    import torch.nn as nn

    cc = _compute_capability(torch, hardware)
    if cc is None or cc < _MIN_CC:
        warnings.warn(
            f"fp8 lever needs CUDA compute capability >= {_MIN_CC[0]}.{_MIN_CC[1]} "
            f"(Ada/Hopper+, e.g. H100) for torch._scaled_mm; detected "
            f"{cc if cc is not None else 'no CUDA device'}. Leaving the pipe "
            "unquantized (bf16) — no-op.",
            stacklevel=2,
        )
        return pipe

    quantize_, quant_config = _resolve_torchao_api(granularity)

    def filter_fn(mod: Any, fqn: str) -> bool:
        return _should_quantize_linear(
            isinstance(mod, nn.Linear),
            getattr(mod, "in_features", 0),
            getattr(mod, "out_features", 0),
            fqn,
            exclude,
            min_dim,
        )

    applied: List[str] = []
    for target in targets:
        component = _resolve_component(pipe, target)
        if component is None:
            warnings.warn(f"fp8 target {target!r} not found on pipe; skipping.", stacklevel=2)
            continue
        try:
            quantize_(component, quant_config, filter_fn=filter_fn)
            applied.append(target)
        except Exception as e:  # never let a partial failure take down the whole lever
            warnings.warn(
                f"fp8 quantization of {target!r} failed ({type(e).__name__}: {e}); skipping.",
                stacklevel=2,
            )

    if applied:
        try:
            pipe._lvmo_fp8_targets = applied
        except Exception:
            pass  # some pipes forbid arbitrary attrs; quantization itself already landed
    else:
        warnings.warn(
            "fp8 lever applied to no components (every target in `targets` was "
            "missing or failed to quantize).",
            stacklevel=2,
        )
    return pipe


# --------------------------------------------------------------------------- #
# torchao API resolution (handles the new config-object API vs the older
# factory-callable API — both are used identically as ``quantize_``'s 2nd arg).
# --------------------------------------------------------------------------- #
def _resolve_torchao_api(granularity: str):
    """Return ``(quantize_, quant_config)`` for the installed torchao version.

    torchao's public quantization API has churned across releases: newer releases
    expose a typed config *object* (``Float8DynamicActivationFloat8WeightConfig``),
    older ones (torchao ~0.7) expose a factory *callable*
    (``float8_dynamic_activation_float8_weight()``) that returns an equivalent
    config. Both are passed to ``quantize_(module, config, filter_fn=...)``
    identically, so callers of this helper don't need to know which one they got.
    """
    try:
        from torchao.quantization import quantize_
    except ImportError as e:
        raise MissingBackendError(
            "fp8 lever needs torchao (pip install lvm-optimizer[fp8], "
            f"requires torchao>=0.7): {type(e).__name__}: {e}"
        ) from e

    granularity_obj = _resolve_granularity(granularity)

    # New-style: a config object (torchao's AOBaseWorkflowConfig-derived classes).
    try:
        from torchao.quantization import Float8DynamicActivationFloat8WeightConfig

        return quantize_, Float8DynamicActivationFloat8WeightConfig(granularity=granularity_obj)
    except ImportError:
        pass

    # Older-style: a factory callable (torchao ~0.7's quant_api surface).
    try:
        from torchao.quantization import float8_dynamic_activation_float8_weight

        return quantize_, float8_dynamic_activation_float8_weight(granularity=granularity_obj)
    except ImportError as e:
        raise MissingBackendError(
            "fp8 lever needs a torchao version exposing "
            "Float8DynamicActivationFloat8WeightConfig or "
            "float8_dynamic_activation_float8_weight (pip install "
            f"lvm-optimizer[fp8], requires torchao>=0.7): {type(e).__name__}: {e}"
        ) from e


def _resolve_granularity(granularity: str):
    """Resolve ``"per_row"``/``"per_tensor"`` to a torchao ``Granularity`` instance."""
    try:
        from torchao.quantization.granularity import PerRow, PerTensor
    except ImportError:
        # Some versions re-export the granularity classes at the package top level.
        from torchao.quantization import PerRow, PerTensor

    if granularity == "per_row":
        return PerRow()
    if granularity == "per_tensor":
        return PerTensor()
    raise ValueError(f"Unknown fp8 granularity {granularity!r}; expected 'per_row' or 'per_tensor'.")


# --------------------------------------------------------------------------- #
# Pure helpers (no torch import — testable without a GPU or torch modules)
# --------------------------------------------------------------------------- #
def _should_quantize_linear(
    is_linear: bool,
    in_features: int,
    out_features: int,
    fqn: str,
    exclude: List[str],
    min_dim: int,
) -> bool:
    """The fp8 eligibility predicate, as a pure function (no torch dependency).

    Implements sub1s_spec.md §4.A's filter exactly:

    1. must be an ``nn.Linear`` (``is_linear``);
    2. both ``in_features`` and ``out_features`` must be ``>= min_dim``;
    3. both dims must be divisible by 16 (``torch._scaled_mm``'s tensor-core
       alignment requirement);
    4. no substring in ``exclude`` may appear anywhere in ``fqn``.

    Factored out of the torchao ``filter_fn`` closure so it's unit-testable with
    plain Python values (see ``tests/test_fp8.py``) — no ``nn.Module``/torch needed.
    """
    if not is_linear:
        return False
    if in_features < min_dim or out_features < min_dim:
        return False
    if in_features % 16 != 0 or out_features % 16 != 0:
        return False
    if any(token in fqn for token in exclude):
        return False
    return True


def _compute_capability(torch, hardware: Any):
    """(major, minor) compute capability: prefer ``hardware.cc``, falling back to
    torch's own CUDA query when hardware info is absent or didn't carry it."""
    cc = getattr(hardware, "cc", None)
    if cc is not None:
        return cc
    try:
        return torch.cuda.get_device_capability()
    except Exception:
        return None


def _resolve_component(pipe: Any, dotted: str) -> Any:
    """Resolve a (possibly dotted) attribute path off ``pipe``, e.g. ``"controlnet"``
    or ``"transformer.some_submodule"``. Returns ``None`` if any hop is missing."""
    obj = pipe
    for part in dotted.split("."):
        obj = getattr(obj, part, None)
        if obj is None:
            return None
    return obj
