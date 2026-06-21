"""sampler/olss.py — OLSS step-reduction lever (STUB, plan §6.1).

Marked ``experimental`` so the orchestrator warns that it is not yet functional.
"""

from __future__ import annotations

from ..config import Olss
from ..registry import register_lever


@register_lever(
    category="sampler",
    name="olss",
    config_cls=Olss,
    status="experimental",
    supported_torch=">=2.8",
)
def olss(pipe, cfg: Olss, ctx):
    """Optimal Linear Subspace Search — reduce sampling steps.

    TODO(maintainer): fit subspace coeffs, attach the searched schedule to
    ``pipe.scheduler`` / patch the denoise loop. Targets the
    ``FlowMatchEulerDiscreteScheduler`` step schedule; runs *before* caching so the
    cache interval is computed against the reduced step count. For now, no-op.
    """
    return pipe
