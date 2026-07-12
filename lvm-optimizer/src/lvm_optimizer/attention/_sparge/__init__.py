"""Vendored **SpargeAttn** sm_90 (Hopper / H100) block-sparse CUDA backend.

JIT-built from the bundled ``csrc/`` sources (see :mod:`.loader`) — no ``setup.py``, no
dependency on the ``spas-sage-attn`` package. Only the tuning-free ``topk`` sm_90 path is
vendored (see :mod:`.core`); the per-layer *tuned* meansim / block-mask modes and the
sm80/sm89 kernels are intentionally omitted from v1.

Not import-cheap: :mod:`.core` / :mod:`.utils` import torch + triton at module top, so
this package is imported **lazily** — only from inside the attention lever's ``apply``.
"""

from __future__ import annotations

from .core import spas_sage2_attn_meansim_topk_cuda
from .loader import load

__all__ = ["load", "spas_sage2_attn_meansim_topk_cuda"]
