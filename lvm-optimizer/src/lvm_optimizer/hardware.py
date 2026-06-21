"""Hardware autodetect (plan §5.2).

Detects the device, CUDA compute capability, and a recommended dtype. The
orchestrator uses this only to *fill defaults*, never to override an explicit user
setting, and degrades gracefully to CPU/eager when CUDA (or torch itself) is absent.

torch is imported lazily inside the functions so that ``import lvm_optimizer`` stays
cheap and never fails when torch is not installed (plan §13.1).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class HardwareInfo:
    """Result of :func:`detect`.

    Attributes:
        device: ``"cuda"`` | ``"mps"`` | ``"cpu"``.
        cc: CUDA compute capability as ``(major, minor)``, e.g. ``(9, 0)`` for
            H100; ``None`` when not on CUDA.
        dtype: recommended dtype as a string (``"bfloat16"`` | ``"float16"`` |
            ``"float32"``). Kept as a string so :class:`HardwareInfo` is
            serialization-friendly and importable without torch; resolve to a real
            ``torch.dtype`` via :meth:`torch_dtype`.
        name: human-readable device name (e.g. the GPU model, or ``"cpu"``).
    """

    device: str
    cc: tuple[int, int] | None
    dtype: str
    name: str

    @property
    def sm(self) -> str | None:
        """CUDA capability as an ``sm_XY`` string (e.g. ``"sm_90"``), or ``None``."""
        if self.cc is None:
            return None
        return f"sm_{self.cc[0]}{self.cc[1]}"

    def torch_dtype(self):
        """Resolve :attr:`dtype` to a real ``torch.dtype`` (imports torch lazily)."""
        import torch

        return {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }[self.dtype]


def detect(device: str | None = None) -> HardwareInfo:
    """Detect the active device, capability, and a recommended dtype.

    Args:
        device: if given (e.g. ``"cuda"`` / ``"cpu"``), it is respected rather than
            autodetected — defaults must never override an explicit user setting.

    Returns:
        :class:`HardwareInfo`. Falls back to a CPU/float32 description when torch is
        unavailable or CUDA is absent.
    """
    try:
        import torch
    except Exception:
        return HardwareInfo(
            device=device or "cpu",
            cc=None,
            dtype="float32",
            name="cpu (torch unavailable)",
        )

    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    if device == "cuda" and torch.cuda.is_available():
        idx = torch.cuda.current_device()
        major, minor = torch.cuda.get_device_capability(idx)
        # bf16 is well supported on Ampere+ (sm_80+); older cards prefer fp16.
        dtype = "bfloat16" if major >= 8 else "float16"
        return HardwareInfo(
            device="cuda",
            cc=(int(major), int(minor)),
            dtype=dtype,
            name=torch.cuda.get_device_name(idx),
        )

    if device == "mps":
        return HardwareInfo(device="mps", cc=None, dtype="float16", name="mps")

    return HardwareInfo(device="cpu", cc=None, dtype="float32", name="cpu")


def torch_version() -> str | None:
    """Return the installed torch version string, or ``None`` if torch is absent.

    Used to stamp serialized configs (plan §13.2)."""
    try:
        import torch

        return torch.__version__
    except Exception:
        return None


def capability_string() -> str | None:
    """Return the current CUDA capability as ``sm_XY``, or ``None``.

    Used to stamp serialized configs (plan §13.2)."""
    return detect().sm
