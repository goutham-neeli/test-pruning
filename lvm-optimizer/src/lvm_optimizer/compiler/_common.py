"""Shared preflight helpers for compiler levers (plan §13.5).

Both ``compile`` and ``aoti`` need the same checks before doing work: torch present,
torch new enough, and a CUDA device. Kept here so the levers don't each re-implement
them. torch is imported lazily (plan §13.1).
"""

from __future__ import annotations

import warnings

from ..registry import MissingBackendError


def require_torch(lever: str):
    """Return the torch module, or raise ``MissingBackendError`` with an install hint."""
    try:
        import torch

        return torch
    except Exception as e:
        raise MissingBackendError(
            f"The {lever!r} lever requires PyTorch (>=2.8): pip install lvm-optimizer"
        ) from e


def warn_if_old_torch(torch) -> None:
    """Warn if torch < 2.8 (the compile/aoti levers target >=2.8)."""
    try:
        major, minor = (int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
        if (major, minor) < (2, 8):
            warnings.warn(
                f"torch {torch.__version__} < 2.8; the compile/aoti levers target "
                ">=2.8 and may behave differently.",
                stacklevel=2,
            )
    except Exception:
        pass


def warn_if_not_cuda(ctx, lever: str, detail: str = "") -> None:
    """Device-capability preflight: warn when not running on CUDA."""
    device = getattr(ctx, "device", None)
    if device != "cuda":
        msg = f"{lever} lever: device is {device!r}, not 'cuda'."
        if detail:
            msg = f"{msg} {detail}"
        warnings.warn(msg, stacklevel=2)
