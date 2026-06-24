"""compiler/aoti.py — AOTInductor lever (IMPLEMENTED, plan §6.4).

Ahead-of-time compiles ``pipe.transformer`` to a portable ``.pt2`` via
``torch.export`` + AOTInductor, writes a version sidecar, then swaps an
:class:`AOTIRunner` into ``pipe.transformer`` that calls the loaded package.

Export needs example inputs for the transformer: ``config.example_inputs["transformer"]``
(a ``forward`` kwargs dict), falling back to ``config.default_example_inputs()`` when not
provided. For ``Flux2Transformer2DModel`` the kwargs are ``hidden_states (B, img_seq,
128)``, ``encoder_hidden_states (B, 512, 15360)``, ``timestep (B,)``, ``img_ids/txt_ids
(B, S, 4)``, ``guidance=None``, ``return_dict=False``.

torch is imported inside the functions (plan §13.1); :class:`AOTIRunner` is a plain
class (not an ``nn.Module`` subclass) so importing this module never needs torch.
"""

from __future__ import annotations

import json
import os
import warnings
from dataclasses import dataclass
from typing import ClassVar

from ..config import CompilerConfig
from ..registry import register_lever
from ._common import as_args_kwargs, warmup_components

SIDECAR_SCHEMA_VERSION = 1


@dataclass
class AOTI(CompilerConfig):
    lever_name: ClassVar[str] = "aoti"
    package_path: str = "transformer.pt2"
    max_autotune: bool = True
    dynamic_shapes: bool = False


@register_lever(
    category="compiler",
    name="aoti",
    config_cls=AOTI,
    status="experimental",
    supported_torch=">=2.8",
)
def aoti_lever(pipe, cfg: AOTI, ctx):
    """Export + AOT-compile the transformer, then run via the loaded ``.pt2``.

    Must run on a **clean** transformer (before any module-mutating lever); it is
    incompatible with 'fora' — enforced by the orchestrator (§8). A ``.pt2`` is tied
    to the libtorch/CUDA it was built with, so a version sidecar is written and
    checked on load.
    """
    import torch  # lazy (plan §13.1)

    transformer = pipe.transformer

    # 1. Example inputs for the transformer (caller-provided, else hardcoded default).
    spec = ctx.config.resolve_example_inputs().get("transformer")
    if spec is None:
        raise ValueError(
            "The 'aoti' lever needs example inputs for the transformer to export, but "
            "config.example_inputs has no 'transformer' entry."
        )
    args, kwargs = as_args_kwargs(spec)
    example_shapes = {k: tuple(v.shape) for k, v in kwargs.items() if hasattr(v, "shape")}

    # 2. Export. Static shapes by default; dynamic only if requested.
    dynamic_shapes = None
    if cfg.dynamic_shapes:
        warnings.warn(
            "AOTI dynamic_shapes=True is not auto-derived in v1; exporting with "
            "static shapes. Supply dynamic_shapes manually if you need them.",
            stacklevel=2,
        )
    with torch.no_grad():
        exported = torch.export.export(
            transformer,
            args=args,
            kwargs=kwargs,
            dynamic_shapes=dynamic_shapes,
            strict=False,
        )

    # 3. AOT compile + package to a single .pt2.
    package_path = os.path.abspath(cfg.package_path)
    package_path = torch._inductor.aoti_compile_and_package(
        exported,
        package_path=package_path,
        inductor_configs={"max_autotune": cfg.max_autotune},
    )

    # 3b. Version sidecar (plan §13.2 / §6.4) + immediate self-check.
    _write_sidecar(package_path, torch, ctx, cfg, example_shapes)
    _verify_sidecar(package_path, torch, ctx)

    # 4. Load the compiled artifact and wrap it so the pipeline can call it like the
    #    original module (same call signature, returns the same output type).
    loaded = torch._inductor.aoti_load_package(package_path)
    pipe.transformer = AOTIRunner(
        loaded,
        original=transformer,
        package_path=package_path,
        example_shapes=example_shapes,
    )

    if cfg.warmup:
        # Warm the compiled transformer directly (pipeline-call-agnostic); for AOTI
        # this also validates the AOTIRunner call path and matches the export shapes.
        warmup_components(pipe, ["transformer"], ctx.config.resolve_example_inputs(), num_runs=cfg.warmup_runs)
    return pipe


# --------------------------------------------------------------------------- #
# Runner that wraps the loaded AOTI package
# --------------------------------------------------------------------------- #
class AOTIRunner:
    """``nn.Module``-like wrapper around a loaded AOTInductor package (§6.4).

    Routes ``__call__`` through the compiled package and delegates every other
    attribute (``config``, ``dtype``, ``cache_context``, ``.to(...)``, ...) to the
    original transformer so the pipeline keeps working unchanged. Kept a plain class
    so importing this module never requires torch.
    """

    # Tensor inputs the exported graph consumes, in forward-signature order.
    _TENSOR_INPUTS = ("hidden_states", "encoder_hidden_states", "timestep", "img_ids", "txt_ids")

    def __init__(self, loaded, *, original, package_path=None, example_shapes=None):
        object.__setattr__(self, "_loaded", loaded)
        object.__setattr__(self, "_original", original)
        object.__setattr__(self, "_package_path", package_path)
        object.__setattr__(self, "_example_shapes", dict(example_shapes or {}))

    def __getattr__(self, name):
        # Only reached when normal attribute lookup fails -> delegate to original.
        return getattr(object.__getattribute__(self, "_original"), name)

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def forward(
        self,
        hidden_states,
        encoder_hidden_states=None,
        timestep=None,
        img_ids=None,
        txt_ids=None,
        guidance=None,
        joint_attention_kwargs=None,
        return_dict=True,
        **extra,
    ):
        if guidance is not None:
            warnings.warn(
                "AOTIRunner: 'guidance' was provided but the package was exported with "
                "guidance=None (Klein CFG path); it will be ignored.",
                stacklevel=2,
            )
        tensor_kwargs = {
            "hidden_states": hidden_states,
            "encoder_hidden_states": encoder_hidden_states,
            "timestep": timestep,
            "img_ids": img_ids,
            "txt_ids": txt_ids,
        }
        self._validate_shapes(tensor_kwargs)

        out = self._invoke(tensor_kwargs)
        sample = out[0] if isinstance(out, (tuple, list)) else out

        if return_dict:
            from diffusers.models.modeling_outputs import Transformer2DModelOutput

            return Transformer2DModelOutput(sample=sample)
        return (sample,)

    def _invoke(self, tensor_kwargs):
        # The loaded-package calling convention is version-sensitive: try keywords
        # first, then positional in signature order.
        try:
            return self._loaded(**tensor_kwargs)
        except TypeError:
            return self._loaded(*[tensor_kwargs[k] for k in self._TENSOR_INPUTS])

    def _validate_shapes(self, tensor_kwargs) -> None:
        # Static-shape export: runtime shapes must match export shapes (§6.4).
        exp = self._example_shapes
        if not exp:
            return
        for name, t in tensor_kwargs.items():
            if t is None or name not in exp:
                continue
            if tuple(getattr(t, "shape", ())) != tuple(exp[name]):
                warnings.warn(
                    f"AOTI runtime {name} shape {tuple(t.shape)} != export shape "
                    f"{tuple(exp[name])}; this static-shape package may error or "
                    "return wrong results. Re-export at the runtime height/width or "
                    "use dynamic_shapes.",
                    stacklevel=2,
                )


# --------------------------------------------------------------------------- #
# Version sidecar (plan §13.2 / §6.4)
# --------------------------------------------------------------------------- #
def _sidecar_path(package_path: str) -> str:
    return package_path + ".meta.json"


def _write_sidecar(package_path, torch, ctx, cfg: AOTI, example_shapes) -> None:
    meta = {
        "schema_version": SIDECAR_SCHEMA_VERSION,
        "torch_version": torch.__version__,
        "device": ctx.device,
        "device_capability": ctx.hardware.sm,
        "device_name": ctx.hardware.name,
        "dtype": str(ctx.dtype),
        "max_autotune": cfg.max_autotune,
        "dynamic_shapes": cfg.dynamic_shapes,
        "input_shapes": {k: list(v) for k, v in example_shapes.items()},
    }
    with open(_sidecar_path(package_path), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def _verify_sidecar(package_path, torch, ctx) -> None:
    """Warn loudly if a ``.pt2`` was built with a different torch/capability (§6.4)."""
    path = _sidecar_path(package_path)
    if not os.path.exists(path):
        return
    try:
        with open(path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    except Exception as e:
        warnings.warn(f"Could not read AOTI sidecar {path}: {e}", stacklevel=2)
        return

    for label, saved, current in (
        ("torch", meta.get("torch_version"), torch.__version__),
        ("device capability", meta.get("device_capability"), ctx.hardware.sm),
    ):
        if saved is not None and current is not None and saved != current:
            warnings.warn(
                f"AOTI package at {package_path} was built with {label}={saved!r} but "
                f"the current environment has {label}={current!r}; the .pt2 may fail "
                "to load or produce wrong results. Rebuild it on this environment.",
                stacklevel=2,
            )
