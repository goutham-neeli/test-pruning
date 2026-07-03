"""fusion/lora.py — LoRA fusion lever (sub1s_spec.md §4.D).

Folds LoRA adapter deltas into their base linears: ``W <- W + lora_scale * B @ A``.
This is **mathematically lossless** — it is the exact same linear map the unfused
PEFT wrapper computes at every forward (``base(x) + lora_scale * lora_B(lora_A(x))``
vs. the fused ``(base_W + lora_scale * B @ A)(x)``), just pre-applied once instead
of re-derived via two extra GEMMs + an add on every adapted linear on every forward.

The user's deployment (``InOutPipeline``) loads LoRA adapters on **both** the
transformer and a controlnet and never hot-swaps them at runtime, so there is
nothing to give up by fusing — this lever exists to remove that per-forward cost
for good. Category ``fusion`` (order 5 in ``_CATEGORY_ORDER``) guarantees this runs
*before* the ``quantizer`` (fp8) and ``compiler`` (compile/cudagraph) levers: fp8
quantizes the fused weight directly (quantizing around a live PEFT wrapper is not
sane), and the compiler sees a static module graph with no adapter branch to guard.

Mechanism, best-effort and in order of preference:

1. Pipeline-level: if ``pipe`` exposes the diffusers ``LoraBaseMixin.fuse_lora``
   (i.e. ``hasattr(pipe, "fuse_lora")``) *and* at least one requested component is
   both one of the pipe's ``_lora_loadable_modules`` and actually carries a loaded
   adapter, call ``pipe.fuse_lora(components=<that subset>, lora_scale=...)``. Older
   diffusers signatures without a ``components`` kwarg are handled by retrying the
   bare call. On success, ``pipe.unload_lora_weights()`` runs afterward when
   ``cfg.unload`` is set (the default) — this frees the now-redundant adapter
   modules; from then on adapters cannot be hot-swapped without reloading them.
2. Component-level fallback: any requested component not covered above (e.g. a
   bare ``pipe.controlnet`` that the pipeline class doesn't register as a
   LoRA-loadable module) is fused directly: ``component.fuse_lora(lora_scale=...)``
   when that method exists and the component actually has adapters loaded
   (``getattr(component, "peft_config", None)`` non-empty); otherwise a duck-typed
   PEFT fallback walks ``component.modules()`` and calls ``.merge()`` on anything
   that looks like a LoRA tuner layer (``hasattr(m, "merge") and hasattr(m,
   "lora_A")``).

Nothing here ever raises on a partial result: components with no adapters loaded
are skipped and reported; if *no* component anywhere has an adapter loaded, this
is a no-op and warns rather than fusing garbage. torch/diffusers/peft are never
touched directly — everything goes through duck-typed attribute access — so this
module needs no lazy imports and stays import-cheap.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, List, Optional

from ..config import FusionConfig
from ..registry import register_lever


@dataclass
class LoraFuse(FusionConfig):
    lever_name: ClassVar[str] = "lora_fuse"
    components: List[str] = field(default_factory=lambda: ["transformer", "controlnet"])
    lora_scale: float = 1.0
    unload: bool = True              # drop adapter modules after fusing


@register_lever(
    category="fusion",
    name="lora_fuse",
    config_cls=LoraFuse,
    status="stable",
    supported_torch=">=2.8",
)
def lora_fuse(pipe, cfg: LoraFuse, ctx):
    """Fuse LoRA adapters into ``pipe``'s base linears (see :func:`apply_lora_fuse`).

    Best-effort: components with no adapters loaded are skipped and reported via a
    warning; a pipe with no adapters loaded anywhere is left completely unchanged.
    Never raises — a failure to fuse one component doesn't block the others.
    """
    apply_lora_fuse(
        pipe,
        components=cfg.components,
        lora_scale=cfg.lora_scale,
        unload=cfg.unload,
    )
    return pipe


def apply_lora_fuse(
    pipe: Any,
    components: Optional[List[str]] = None,
    lora_scale: float = 1.0,
    unload: bool = True,
) -> Dict[str, str]:
    """
    Fold LoRA adapter weights into their base linears on ``pipe``.

    Parameters
    ----------
    pipe : Any
        The diffusers pipeline (or any duck-typed object exposing the components
        named in ``components``, e.g. ``pipe.transformer`` / ``pipe.controlnet``).
    components : Optional[List[str]]
        Attribute names on ``pipe`` to fuse LoRA into. Defaults to
        ``["transformer", "controlnet"]``.
    lora_scale : float
        Scale applied to the LoRA delta before folding it in
        (``W <- W + lora_scale * B @ A``); 1.0 reproduces the adapter as trained.
    unload : bool
        Whether to call ``pipe.unload_lora_weights()`` after a successful
        pipeline-level fuse, dropping the now-redundant adapter modules. Set
        ``False`` to keep them resident (e.g. to inspect ``num_fused_loras``, or to
        retain the option of ``pipe.unfuse_lora()`` later) at the cost of the extra
        memory footprint.

    Returns
    -------
    Dict[str, str]
        ``{component: "fused"}`` or ``{component: "skipped: <reason>"}`` for every
        name in ``components`` — a small audit trail of what actually happened.
    """
    if components is None:
        components = ["transformer", "controlnet"]

    report: Dict[str, str] = {}
    handled: set = set()

    # -- (1) pipeline-level: diffusers LoraBaseMixin.fuse_lora ------------------ #
    loadable = list(getattr(pipe, "_lora_loadable_modules", []) or [])
    pipeline_targets = [
        name
        for name in components
        if name in loadable and _has_adapters(getattr(pipe, name, None))
    ]

    if pipeline_targets and hasattr(pipe, "fuse_lora"):
        try:
            try:
                pipe.fuse_lora(components=pipeline_targets, lora_scale=lora_scale)
            except TypeError:
                # Older diffusers signature without the `components` kwarg.
                pipe.fuse_lora(lora_scale=lora_scale)
        except Exception as e:
            for name in pipeline_targets:
                report[name] = f"skipped: pipe.fuse_lora failed ({e})"
        else:
            for name in pipeline_targets:
                report[name] = "fused"
                handled.add(name)
            # Remember what we fused via the mixin so disable_lora_fuse can offer
            # pipe.unfuse_lora(components=...) later (only meaningful if unload=False).
            pipe._lvmo_lora_fuse_components = list(pipeline_targets)
            if unload and hasattr(pipe, "unload_lora_weights"):
                try:
                    pipe.unload_lora_weights()
                except Exception as e:
                    warnings.warn(
                        f"lora_fuse: fused via pipe.fuse_lora but "
                        f"pipe.unload_lora_weights() failed: {e}",
                        stacklevel=2,
                    )

    # -- (2) component-level fallback for anything not handled above ----------- #
    for name in components:
        if name in handled:
            continue
        component = getattr(pipe, name, None)
        if component is None:
            report[name] = "skipped: component not found on pipe"
            continue
        if not _has_adapters(component):
            report[name] = "skipped: no adapters loaded"
            continue
        try:
            if hasattr(component, "fuse_lora") and getattr(component, "peft_config", None):
                component.fuse_lora(lora_scale=lora_scale)
                report[name] = "fused"
                handled.add(name)
            else:
                merged = _merge_peft_layers(component)
                if merged:
                    report[name] = "fused"
                    handled.add(name)
                else:
                    report[name] = "skipped: no mergeable LoRA layers found"
        except Exception as e:
            report[name] = f"skipped: fuse failed ({e})"

    if not handled:
        warnings.warn(
            "lora_fuse: no LoRA adapters found on any requested component "
            f"({components!r}); pipe left unchanged.",
            stacklevel=2,
        )
    elif len(handled) < len(components):
        warnings.warn(f"lora_fuse: partial fuse — {report}", stacklevel=2)

    return report


def disable_lora_fuse(pipe: Any) -> None:
    """
    Best-effort reversal of :func:`apply_lora_fuse` for the pipeline-level path.

    Fusing is intentionally close to irreversible: once ``unload=True`` (the
    default) has run, ``pipe.unload_lora_weights()`` has already deleted the
    adapter modules, so there is no delta left to subtract back out — you must
    reload the LoRA weights instead. If ``apply_lora_fuse`` was applied with
    ``unload=False``, the fused components are recorded on
    ``pipe._lvmo_lora_fuse_components`` and this calls
    ``pipe.unfuse_lora(components=...)`` to unmerge them. No-ops with a warning
    when there is nothing recorded or the pipe lacks ``unfuse_lora``.

    Parameters
    ----------
    pipe : Any
        The diffusers pipeline ``apply_lora_fuse``/``lora_fuse`` was applied to.
    """
    components = getattr(pipe, "_lvmo_lora_fuse_components", None)
    if not components or not hasattr(pipe, "unfuse_lora"):
        warnings.warn(
            "lora_fuse: nothing to reverse (either lora_fuse wasn't applied via "
            "the pipeline mixin, or pipe has no unfuse_lora()); no-op.",
            stacklevel=2,
        )
        return
    try:
        pipe.unfuse_lora(components=components)
        del pipe._lvmo_lora_fuse_components
    except Exception as e:
        warnings.warn(
            f"lora_fuse: unfuse_lora(components={components}) failed (likely "
            f"already unloaded, since unload=True deletes the adapters): {e}",
            stacklevel=2,
        )


def _has_adapters(module: Any) -> bool:
    """Best-effort check: does ``module`` have at least one LoRA adapter loaded?

    Checks the diffusers/PEFT convention first (``peft_config`` is populated by
    ``PeftAdapterMixin`` as soon as an adapter is injected), then falls back to a
    duck-typed scan for bare PEFT tuner layers (``lora_A`` + ``merge``) for modules
    that carry LoRA weights without the diffusers mixin attached.
    """
    if module is None:
        return False
    if getattr(module, "peft_config", None):
        return True
    modules_fn = getattr(module, "modules", None)
    if callable(modules_fn):
        for m in modules_fn():
            if hasattr(m, "lora_A") and hasattr(m, "merge"):
                return True
    return False


def _merge_peft_layers(component: Any) -> int:
    """Duck-typed PEFT fallback for components with no ``fuse_lora`` method.

    Walks ``component.modules()`` (falling back to treating ``component`` itself
    as the only candidate if it has no ``.modules()``) and calls ``.merge()`` on
    every module that looks like a LoRA tuner layer (``hasattr(m, "merge") and
    hasattr(m, "lora_A")`` — the shape PEFT's ``BaseTunerLayer``/``LoraLayer``
    always has). Returns the number of layers merged.
    """
    modules_fn = getattr(component, "modules", None)
    candidates = list(modules_fn()) if callable(modules_fn) else [component]
    merged = 0
    for m in candidates:
        if hasattr(m, "merge") and hasattr(m, "lora_A"):
            m.merge()
            merged += 1
    return merged


__all__ = ["LoraFuse", "apply_lora_fuse", "disable_lora_fuse"]
