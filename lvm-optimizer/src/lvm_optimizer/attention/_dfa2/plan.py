"""The calibrated DiTFastAttnV2 compression plan (serializable).

A plan maps ``(layer_name, step) -> per-head codes``, where each head's code is:

* ``-1`` — full attention (no compression),
* ``0``  — output_share / cross-timestep cache (reuse the previous step's output),
* ``> 0`` — arrow attention with that visual-window half-size (in tokens).

A plan is produced by the calibration pass (:mod:`.calibrate`) and consumed by the arrow
processors (:mod:`.processor`). It is plain data (ints/lists) so it round-trips through JSON
and can be committed / shipped, decoupling the expensive per-model calibration from
inference. ``None`` for a ``(layer, step)`` means "full attention for every head" (a raw
step), which is also the implicit default for anything absent from the plan.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional

FULL = -1        # full attention
CACHE = 0        # output_share (cross-timestep cache)


@dataclass
class DfaPlan:
    """Per-layer, per-step, per-head compression codes for DiTFastAttnV2."""

    text_len: int = 512
    n_steps: int = 0
    # layer_name -> [ per-step: (list[int] per-head codes) | None ]
    windows: Dict[str, List[Optional[List[int]]]] = field(default_factory=dict)

    # -- access -------------------------------------------------------------- #
    def get(self, layer_name: str, step: int) -> Optional[List[int]]:
        """Per-head codes for ``(layer_name, step)``, or ``None`` for a full/raw step."""
        steps = self.windows.get(layer_name)
        if not steps or step < 0 or step >= len(steps):
            return None
        return steps[step]

    def set(self, layer_name: str, step: int, codes: Optional[List[int]]) -> None:
        """Record per-head codes for ``(layer_name, step)`` (``None`` = full/raw step)."""
        steps = self.windows.setdefault(layer_name, [None] * max(self.n_steps, step + 1))
        if step >= len(steps):
            steps.extend([None] * (step + 1 - len(steps)))
        steps[step] = list(codes) if codes is not None else None
        self.n_steps = max(self.n_steps, step + 1)

    def layers(self) -> List[str]:
        return list(self.windows.keys())

    @property
    def is_empty(self) -> bool:
        return not self.windows

    # -- serialization ------------------------------------------------------- #
    def to_dict(self) -> dict:
        return {"text_len": self.text_len, "n_steps": self.n_steps, "windows": self.windows}

    @classmethod
    def from_dict(cls, d: dict) -> "DfaPlan":
        return cls(
            text_len=int(d.get("text_len", 512)),
            n_steps=int(d.get("n_steps", 0)),
            windows={k: list(v) for k, v in d.get("windows", {}).items()},
        )

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "DfaPlan":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))
