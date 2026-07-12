"""attention/dfa2.py — DiTFastAttnV2 head-wise arrow attention + caching lever.

Post-training attention compression for the FLUX.2-Klein transformer (DiTFastAttnV2,
ICCV 2025, arXiv:2503.22796). Per head, per denoising step, each attention layer picks one
of: **full attention**, **arrow attention** (visual-local window + full attention on all
text-involving blocks), or **output_share** (reuse the previous step's output). A
calibration pass (Fisher/RSE + a planner) chooses the per-head plan under an error budget
``alpha``; inference then applies it.

Unlike ``sageattn2`` / ``spargeattn2`` (generic SDPA swaps), this lever is **model-aware**:
it replaces Klein's attention *processors* (``Flux2Attention`` / ``Flux2ParallelSelfAttention``)
because the arrow mask needs the text/image token split. On a non-Klein pipeline it warns
and no-ops.

Backends (chosen by config): the **FlexAttention** arrow path is in-tree and needs no
external build (compose it with the ``compile`` lever for real speed); the **dfav2** FA3
fused kernel is an optional backend imported lazily. The per-head planner is an in-tree
**greedy** knapsack by default, with the exact **pyomo/glpk ILP** available optionally.

torch / diffusers / the ``_dfa2`` machinery are imported only inside ``apply`` (and the
processors), so ``import lvm_optimizer`` stays torch-free.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, ClassVar, List, Optional

from ..config import AttentionConfig
from ..registry import register_lever

# Attributes used to stash reversal state on the transformer / pipe / scheduler.
_RUNTIME_ATTR = "_lvmo_dfa2_runtime"
_ORIG_PROC_ATTR = "_lvmo_dfa2_orig_processors"
_ORIG_FWD_ATTR = "_lvmo_dfa2_orig_forward"
_ORIG_SETT_ATTR = "_lvmo_dfa2_orig_set_timesteps"

_DOUBLE_CLS = "Flux2Attention"
_SINGLE_CLS = "Flux2ParallelSelfAttention"


@dataclass
class DiTFastAttn2(AttentionConfig):
    """Config for the DiTFastAttnV2 arrow-attention lever (category ``attention``)."""

    lever_name: ClassVar[str] = "dfa2"
    alpha: float = 0.05                  # calibration error budget (0 = no compression / lossless)
    candidates: List[str] = field(
        default_factory=lambda: ["output_share", "arrow_attn_8", "arrow_attn_16", "arrow_attn_32"]
    )
    text_seq_len: int = 512              # Klein text-token prefix length (fact §1.2)
    kernel: str = "flex"                 # "flex" (in-tree FlexAttention) | "dfav2" (optional FA3 kernel)
    planner: str = "greedy"              # "greedy" (in-tree) | "ilp" (pyomo/glpk)
    plan_path: Optional[str] = None      # load a calibrated plan here; calibrate saves to it
    backbone_calls_per_step: int = 2     # transformer forwards per denoise step (2 under true CFG)
    calibrate: bool = False              # run calibration in apply() (H100 only; needs data)
    calibration_prompt: str = "a photo of a cat, high detail"


@register_lever(
    category="attention",
    name="dfa2",
    config_cls=DiTFastAttn2,
    status="experimental",
    supported_torch=">=2.8",
)
def dfa2(pipe, cfg: DiTFastAttn2, ctx):
    """Install DiTFastAttnV2 arrow processors on ``pipe`` (see :func:`apply_dfa2`).

    Best-effort: on a non-Klein pipe (no ``Flux2Attention`` modules) it warns and no-ops.
    Without a calibrated plan (no ``plan_path`` and ``calibrate=False``) it installs the
    processors in a **full-attention passthrough** — correct but no speedup — until you
    calibrate on the H100. Incompatible with 'aoti'; composes with 'compile' (recommended —
    FlexAttention wants it); redundant with 'sageattn2'/'spargeattn2' (all replace attention).
    """
    apply_dfa2(pipe, cfg, hardware=getattr(ctx, "hardware", None))
    return pipe


def apply_dfa2(pipe, cfg: DiTFastAttn2, *, hardware: Any = None):
    """Replace Klein's attention processors with DiTFastAttnV2 arrow processors.

    Returns the :class:`~._dfa2.DfaRuntime` (also stored on the transformer), or ``None`` on
    a no-op. Call :func:`disable_dfa2` to revert.
    """
    import torch  # noqa: F401  (ensures torch present; also used by the machinery)

    from ._dfa2 import DfaPlan, DfaRuntime, Flux2DfaAttnProcessor, Flux2ParallelDfaAttnProcessor

    transformer = getattr(pipe, "transformer", None)
    if transformer is None:
        warnings.warn("dfa2: pipe has no `.transformer`; no-op.", stacklevel=2)
        return None

    # Find Klein attention modules by class name (import-cheap; no diffusers import).
    doubles = [(n, m) for n, m in transformer.named_modules() if type(m).__name__ == _DOUBLE_CLS]
    singles = [(n, m) for n, m in transformer.named_modules() if type(m).__name__ == _SINGLE_CLS]
    if not doubles and not singles:
        warnings.warn(
            "dfa2: no Flux2Attention / Flux2ParallelSelfAttention modules found — this lever "
            "targets FLUX.2-Klein. Leaving attention unchanged (no-op).",
            stacklevel=2,
        )
        return None

    if cfg.kernel == "flex":
        try:
            from torch.nn.attention.flex_attention import flex_attention  # noqa: F401
        except Exception as e:
            warnings.warn(
                f"dfa2: torch FlexAttention unavailable ({type(e).__name__}: {e}); needs torch>=2.5. "
                "No-op. (Use kernel='dfav2' with the FA3 kernel installed, or upgrade torch.)",
                stacklevel=2,
            )
            return None

    # Load a calibrated plan if given (else an empty plan → full-attention passthrough).
    plan = DfaPlan(text_len=cfg.text_seq_len)
    if cfg.plan_path:
        try:
            plan = DfaPlan.load(cfg.plan_path)
        except FileNotFoundError:
            warnings.warn(
                f"dfa2: plan_path {cfg.plan_path!r} not found; installing full-attention "
                "passthrough until calibrated (calibrate=True on the H100 to build it).",
                stacklevel=2,
            )

    runtime = DfaRuntime(
        plan=plan, text_len=cfg.text_seq_len, kernel=cfg.kernel, planner=cfg.planner,
        alpha=cfg.alpha, candidates=list(cfg.candidates),
        backbone_calls_per_step=cfg.backbone_calls_per_step,
    )

    # Swap processors, remembering the originals for restore.
    orig_processors = {}
    for name, module in doubles:
        orig_processors[name] = _get_processor(module)
        _set_processor(module, Flux2DfaAttnProcessor(runtime, name))
    for name, module in singles:
        orig_processors[name] = _get_processor(module)
        _set_processor(module, Flux2ParallelDfaAttnProcessor(runtime, name))

    _install_step_counter(transformer, runtime)
    _install_reset_hook(pipe, runtime)

    setattr(transformer, _RUNTIME_ATTR, runtime)
    setattr(transformer, _ORIG_PROC_ATTR, orig_processors)

    if plan.is_empty and not cfg.calibrate:
        warnings.warn(
            "dfa2: no calibrated plan — running full attention (correct, no speedup). "
            "Calibrate on the H100 (Optimizer/apply with calibrate=True, or call "
            "lvm_optimizer.attention.dfa2.calibrate_and_save) and pass plan_path.",
            stacklevel=2,
        )
    elif cfg.calibrate and plan.is_empty:
        calibrate_and_save(
            pipe, cfg, prompts=[cfg.calibration_prompt], runtime=runtime, save_path=cfg.plan_path
        )

    return runtime


def calibrate_and_save(pipe, cfg: DiTFastAttn2, prompts, *, runtime=None, save_path=None, **generate_kwargs):
    """Run the DiTFastAttnV2 calibration pass (H100) and optionally save the plan.

    If ``runtime`` is ``None`` the lever must already be applied (reads it off the
    transformer). Drives ``pipe(prompt, **generate_kwargs)`` in calibration mode; the
    processors fill the per-head plan inline. Saves to ``save_path`` (or ``cfg.plan_path``).
    """
    from ._dfa2 import calibrate_dfa2

    if runtime is None:
        transformer = getattr(pipe, "transformer", None)
        runtime = getattr(transformer, _RUNTIME_ATTR, None)
        if runtime is None:
            raise RuntimeError("dfa2: apply the lever before calibrating (no runtime on the transformer).")

    plan = calibrate_dfa2(pipe, runtime, prompts, **generate_kwargs)
    path = save_path or cfg.plan_path
    if path:
        plan.save(path)
    return plan


def disable_dfa2(pipe) -> None:
    """Restore the original attention processors and remove the DiTFastAttnV2 wiring."""
    transformer = getattr(pipe, "transformer", None)
    if transformer is None:
        return
    orig_processors = getattr(transformer, _ORIG_PROC_ATTR, None)
    if orig_processors:
        for name, module in transformer.named_modules():
            if name in orig_processors:
                _set_processor(module, orig_processors[name])
    # Restore transformer.forward and scheduler.set_timesteps.
    orig_fwd = getattr(transformer, _ORIG_FWD_ATTR, None)
    if orig_fwd is not None:
        try:
            transformer.forward = orig_fwd
        except Exception:
            pass
        delattr(transformer, _ORIG_FWD_ATTR)
    sched = getattr(pipe, "scheduler", None)
    orig_set = getattr(sched, _ORIG_SETT_ATTR, None) if sched is not None else None
    if orig_set is not None:
        try:
            sched.set_timesteps = orig_set
        except Exception:
            pass
        delattr(sched, _ORIG_SETT_ATTR)
    for attr in (_RUNTIME_ATTR, _ORIG_PROC_ATTR):
        if hasattr(transformer, attr):
            delattr(transformer, attr)


# --------------------------------------------------------------------------- #
# Wiring helpers
# --------------------------------------------------------------------------- #
def _get_processor(module):
    if hasattr(module, "get_processor"):
        try:
            return module.get_processor()
        except Exception:
            pass
    return getattr(module, "processor", None)


def _set_processor(module, processor):
    if hasattr(module, "set_processor"):
        module.set_processor(processor)
    else:
        module.processor = processor


def _install_step_counter(transformer, runtime) -> None:
    """Wrap transformer.forward to advance the step index (pure counter — §2 exempt)."""
    if hasattr(transformer, _ORIG_FWD_ATTR):
        return
    orig_forward = transformer.forward
    setattr(transformer, _ORIG_FWD_ATTR, orig_forward)

    def counting_forward(*args, **kwargs):
        runtime.on_forward_start()
        try:
            return orig_forward(*args, **kwargs)
        finally:
            runtime.on_forward_end()

    transformer.forward = counting_forward


def _install_reset_hook(pipe, runtime) -> None:
    """Reset per generation via a chain-safe scheduler.set_timesteps hook (shared convention §2)."""
    sched = getattr(pipe, "scheduler", None)
    if sched is None or hasattr(sched, _ORIG_SETT_ATTR):
        return
    orig_set = sched.set_timesteps
    setattr(sched, _ORIG_SETT_ATTR, orig_set)

    def wrapped_set_timesteps(*args, **kwargs):
        out = orig_set(*args, **kwargs)
        runtime.reset()
        return out

    sched.set_timesteps = wrapped_set_timesteps
