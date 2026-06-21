"""compiler/aoti.py — AOTInductor lever (IMPLEMENTED, plan §6.4).

Ahead-of-time compiles ``pipe.transformer`` to a portable ``.pt2`` via
``torch.export`` + AOTInductor, writes a version sidecar, then swaps an
:class:`AOTIRunner` into ``pipe.transformer`` that calls the loaded package.

Built against ``Flux2Transformer2DModel`` (diffusers 0.37 / FLUX.2-klein). The
example inputs mirror the real ``forward`` signature and the Klein pipeline's call:
``hidden_states (B, img_seq, 128)``, ``encoder_hidden_states (B, 512, 15360)``,
``timestep (B,)``, ``img_ids/txt_ids (B, S, 4)``, ``guidance=None`` (Klein does CFG
via two passes), ``return_dict=False``.

torch is imported inside the functions (plan §13.1); :class:`AOTIRunner` is a plain
class (not an ``nn.Module`` subclass) so importing this module never needs torch.
"""

from __future__ import annotations

import inspect
import json
import os
import warnings
from typing import Any

from ..config import AOTI
from ..registry import MissingBackendError, register_lever
from ..warmup import warmup

SIDECAR_SCHEMA_VERSION = 1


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
    torch = _require_torch()
    _warn_if_old_torch(torch)
    _warn_if_not_cuda(ctx)

    transformer = pipe.transformer
    device = ctx.device
    dtype = ctx.dtype if not isinstance(ctx.dtype, str) else ctx.hardware.torch_dtype()

    # 1. Example inputs matching Flux2Transformer2DModel.forward at target resolution.
    example_inputs = build_flux2_example_inputs(
        transformer,
        height=cfg.example_height,
        width=cfg.example_width,
        steps=cfg.example_steps,
        device=device,
        dtype=dtype,
    )
    example_shapes = {
        k: tuple(v.shape) for k, v in example_inputs.items() if hasattr(v, "shape")
    }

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
            args=(),
            kwargs=example_inputs,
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
        warmup(
            pipe,
            num_runs=2,
            height=cfg.example_height,
            width=cfg.example_width,
            steps=ctx.steps or 4,
            ctx=ctx,
        )
    return pipe


# --------------------------------------------------------------------------- #
# Example inputs for Flux2Transformer2DModel.forward
# --------------------------------------------------------------------------- #
def build_flux2_example_inputs(
    transformer,
    *,
    height: int,
    width: int,
    steps: int,
    device,
    dtype,
    batch_size: int = 1,
    max_sequence_length: int = 512,
    vae_scale_factor: int = 8,
):
    """Build the exact kwargs ``Flux2Transformer2DModel.forward`` expects.

    Shapes are derived from the transformer ``config`` and the FLUX.2 latent packing
    (mirrors the Klein pipeline). ``steps`` is accepted for API symmetry but does not
    affect the per-call input shapes (it drives the denoise loop, not the graph).
    """
    import torch

    cfg = getattr(transformer, "config", None)

    def conf(name, default):
        return getattr(cfg, name, default) if cfg is not None else default

    in_channels = conf("in_channels", 128)
    joint_attention_dim = conf("joint_attention_dim", 15360)
    axes_dims_rope = conf("axes_dims_rope", (32, 32, 32, 32))
    num_axes = len(axes_dims_rope)  # id columns (4 for FLUX.2)

    # Image sequence length from H/W: VAE compression (vae_scale_factor) + 2x2 patch
    # packing, mirroring Flux2KleinPipeline.prepare_latents.
    latent_h = 2 * (int(height) // (vae_scale_factor * 2))
    latent_w = 2 * (int(width) // (vae_scale_factor * 2))
    packed_h, packed_w = latent_h // 2, latent_w // 2
    img_seq_len = packed_h * packed_w

    hidden_states = torch.randn(batch_size, img_seq_len, in_channels, device=device, dtype=dtype)
    encoder_hidden_states = torch.randn(
        batch_size, max_sequence_length, joint_attention_dim, device=device, dtype=dtype
    )
    # Pipeline passes timestep/1000 (a small float in ~[0,1]); shape (B,).
    timestep = torch.full((batch_size,), 0.5, device=device, dtype=dtype)

    # Position ids (T, H, W, L). Built via expand() like the pipeline, which yields a
    # stride-0 batch dim — call .contiguous() to fix the stride/alignment that would
    # otherwise break torch.export (the known FLUX-family pitfall, §6.4).
    img_ids = _latent_ids(packed_h, packed_w, num_axes, batch_size, device).contiguous()
    txt_ids = _text_ids(max_sequence_length, num_axes, batch_size, device).contiguous()

    example: dict[str, Any] = {
        "hidden_states": hidden_states,
        "encoder_hidden_states": encoder_hidden_states,
        "timestep": timestep,
        "img_ids": img_ids,
        "txt_ids": txt_ids,
        # Klein runs CFG via two passes; the transformer is called with guidance=None
        # (the distilled-guidance embedder is unused). Export that exact path.
        "guidance": None,
        "joint_attention_kwargs": None,
        "return_dict": False,
    }
    # Keep only kwargs the actual forward accepts (robust to model variants).
    accepted = set(inspect.signature(transformer.forward).parameters)
    return {k: v for k, v in example.items() if k in accepted}


def _latent_ids(h: int, w: int, num_axes: int, batch_size: int, device):
    import torch

    ids = torch.cartesian_prod(
        torch.arange(1), torch.arange(h), torch.arange(w), torch.arange(1)
    )  # (h*w, 4): T=0, H, W, L=0
    if num_axes != 4:
        ids = ids[:, :num_axes]
    return ids.unsqueeze(0).expand(batch_size, -1, -1).to(device)


def _text_ids(seq_len: int, num_axes: int, batch_size: int, device):
    import torch

    coords = torch.cartesian_prod(
        torch.arange(1), torch.arange(1), torch.arange(1), torch.arange(seq_len)
    )  # (seq_len, 4): T=H=W=0, L=arange
    if num_axes != 4:
        coords = coords[:, :num_axes]
    return coords.unsqueeze(0).expand(batch_size, -1, -1).to(device)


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
        "example_height": cfg.example_height,
        "example_width": cfg.example_width,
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


def _require_torch():
    try:
        import torch

        return torch
    except Exception as e:
        raise MissingBackendError(
            "The 'aoti' lever requires PyTorch (>=2.8): pip install lvm-optimizer"
        ) from e


def _warn_if_old_torch(torch) -> None:
    try:
        major, minor = (int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
        if (major, minor) < (2, 8):
            warnings.warn(
                f"torch {torch.__version__} < 2.8; AOTInductor packaging APIs may "
                "differ. Pin torch>=2.8.",
                stacklevel=2,
            )
    except Exception:
        pass


def _warn_if_not_cuda(ctx) -> None:
    # Device-capability preflight (plan §13.5): AOTI packaging is validated on CUDA.
    device = getattr(ctx, "device", None)
    if device != "cuda":
        warnings.warn(
            f"aoti lever: device is {device!r}, not 'cuda'. AOTInductor packaging here "
            "targets CUDA; CPU export/packaging is untested and a .pt2 is tied to the "
            "device it was built on.",
            stacklevel=2,
        )
