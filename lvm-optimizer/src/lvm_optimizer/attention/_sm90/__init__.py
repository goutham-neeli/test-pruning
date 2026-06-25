"""Vendored SageAttention sm_90 (Hopper / H100) CUDA backend.

JIT-built from the bundled ``csrc/`` sources (see :mod:`.loader`) — no ``setup.py``,
no ``sageattention`` dependency. Import-cheap: torch/triton are only touched when the
functions here are called (from inside the attention lever's ``apply``).
"""

from __future__ import annotations

from .loader import load
from .sm90 import sageattn_qk_int8_pv_fp8_cuda_sm90

__all__ = ["load", "sageattn_qk_int8_pv_fp8_cuda_sm90"]
