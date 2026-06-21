"""Orchestrator (stub skeleton).

Minimal engine: applies each enabled lever in canonical category order. The full
version adds hardware autodetect, §8 compatibility checks, quality gates, rollback,
and a structured report() — all omitted here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from . import registry
from .config import OptimizationConfig


class IncompatibleLeversError(ValueError):
    """Raised when active levers cannot be combined. (Not enforced in this stub.)"""


@dataclass
class LeverContext:
    """Context handed to each lever's ``apply(pipe, cfg, ctx)``."""

    config: OptimizationConfig
    device: Optional[str] = None
    height: int = 1024
    width: int = 1024
    steps: Optional[int] = None


class Orchestrator:
    def __init__(self, config: OptimizationConfig) -> None:
        self.config = config

    def apply(self, pipe):
        ctx = LeverContext(config=self.config, device=self.config.device)
        for lever_cfg in self.config.active_levers():
            lever = registry.get_lever(lever_cfg.category, lever_cfg.lever_name)
            pipe = lever.apply(pipe, lever_cfg, ctx)
        return pipe
