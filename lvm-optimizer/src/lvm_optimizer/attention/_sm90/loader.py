"""JIT build of the vendored SageAttention **sm_90 (Hopper)** CUDA extensions.

Compiles two extensions on first use via :func:`torch.utils.cpp_extension.load`
(needs ``nvcc`` on the box — present in any source-build CUDA environment):

* ``_qattn_sm90`` — the Hopper INT8-QK / **FP8-PV** attention kernel (TMA + WGMMA).
* ``_fused``      — quantization / transpose-permute helpers the sm_90 path calls.

There is **no** ``setup.py install`` and **no** dependency on the ``sageattention``
PyPI package: the ``.cu`` / ``.cuh`` sources are vendored under ``csrc/`` and built
into torch's per-user extension cache the first time the lever runs. Compile flags
mirror SageAttention's ``setup.py`` for the sm_90 targets — in particular the
architecture-specific ``sm_90a`` gencode (WGMMA/TMA) and linking the CUDA driver
(``-lcuda``) for ``cuTensorMapEncodeTiled``.
"""

from __future__ import annotations

import functools
import os
from pathlib import Path

_CSRC = Path(__file__).parent / "csrc"


def _flags():
    """(cxx, nvcc) compile flags matching SageAttention's setup.py for sm_90."""
    import torch

    abi = 1 if torch._C._GLIBCXX_USE_CXX11_ABI else 0
    cxx = ["-O3", "-std=c++17", "-DENABLE_BF16", f"-D_GLIBCXX_USE_CXX11_ABI={abi}"]
    nvcc = [
        "-O3",
        "-std=c++17",
        "-U__CUDA_NO_HALF_OPERATORS__",
        "-U__CUDA_NO_HALF_CONVERSIONS__",
        "--use_fast_math",
        "-diag-suppress=174",
        f"-D_GLIBCXX_USE_CXX11_ABI={abi}",
    ]
    return cxx, nvcc


@functools.lru_cache(maxsize=1)
def load():
    """Compile (once per process) and return ``(qattn_sm90, fused)`` extension modules.

    Raises ``RuntimeError`` if the current device isn't Hopper (cc 9.0); the kernel
    targets ``sm_90a`` specifically.
    """
    import torch
    from torch.utils.cpp_extension import load as _load

    cc = torch.cuda.get_device_capability()
    if cc != (9, 0):
        raise RuntimeError(
            f"sm_90 CUDA kernels require compute capability 9.0 (Hopper/H100); "
            f"got {cc[0]}.{cc[1]}."
        )

    cxx, nvcc = _flags()
    include = [str(_CSRC)]

    # Hopper WGMMA/TMA need the architecture-specific 'sm_90a' target. Setting
    # TORCH_CUDA_ARCH_LIST makes cpp_extension emit `-gencode arch=compute_90a,
    # code=sm_90a` (a plain '9.0' would miss the 'a' features the kernel uses).
    prev_arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
    os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
    try:
        fused = _load(
            name="lvmo_sage_fused",
            sources=[
                str(_CSRC / "fused" / "pybind.cpp"),
                str(_CSRC / "fused" / "fused.cu"),
            ],
            extra_include_paths=include,
            extra_cflags=cxx,
            extra_cuda_cflags=nvcc,
            verbose=True,
        )
        qattn = _load(
            name="lvmo_sage_qattn_sm90",
            sources=[
                str(_CSRC / "qattn" / "pybind_sm90.cpp"),
                str(_CSRC / "qattn" / "qk_int_sv_f8_cuda_sm90.cu"),
            ],
            extra_include_paths=include,
            extra_cflags=cxx,
            extra_cuda_cflags=nvcc,
            extra_ldflags=["-lcuda"],  # cuTensorMapEncodeTiled (CUDA driver API, TMA)
            verbose=True,
        )
    finally:
        if prev_arch is None:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            os.environ["TORCH_CUDA_ARCH_LIST"] = prev_arch

    return qattn, fused
