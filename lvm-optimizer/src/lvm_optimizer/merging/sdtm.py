"""merging/sdtm.py — SDTM token-merging lever + its config.

SDTM (*Attend to Not Attended: Structure-then-Detail Token Merging for
Post-training DiT Acceleration*, CVPR 2025) dynamically merges redundant **image
tokens** inside the Flux2 transformer blocks and unmerges them after each
sub-block, cutting attention + MLP cost without fine-tuning:

- structure stage (first ``switch_ratio`` of steps): window merging (SSM) before
  attention *and* MLP;
- detail stage (remaining steps): bipartite merging (FIDM) before MLP only —
  attention stays exact (single-stream blocks achieve this by splitting their fused
  parallel projections, a mathematically exact decomposition);
- merge ratio follows a cosine descent from ``ratio+deviation`` to
  ``ratio-deviation`` across steps (CRA).

Approximate (near-lossless at defaults, quality degrades as ``ratio`` grows) —
gate with PSNR/SSIM on the H100 before trusting a setting. See
``docs/levers/sdtm.md``. The heavy implementation lives in ``_sdtm_core.py``
(imported lazily so ``import lvm_optimizer`` stays torch-free).
"""

from __future__ import annotations

import functools
import warnings
from dataclasses import dataclass, fields
from typing import Any, ClassVar, Optional

from ..config import MergingConfig
from ..registry import register_lever


@dataclass
class SdtmMerge(MergingConfig):
    """Config for the SDTM token-merging lever.

    Attributes
    ----------
    ratio, deviation : float
        CRA basic merge ratio and max deviation (paper defaults 0.5 / 0.2); the
        per-step ratio descends ``ratio+deviation -> ratio-deviation`` (cosine).
        ``ratio`` comes from :class:`MergingConfig`.
    switch_step : int | None
        Last step index of the structure (SSM) stage; ``None`` derives it as
        ``int(switch_ratio * num_inference_steps)`` per generation.
    sx, sy : int
        Merge window (2x2 default; the token grid must be divisible by it).
    a_s : float
        Weight of the merge-frequency prior in the SSM window score.
    use_rand : bool
        Randomize the kept token inside each merged window (paper default).
    pseudo_merge : bool
        Prune instead of average (ablation knob).
    mcw : float
        Unmerge fusion weight: merged rows become ``mcw*new + (1-mcw)*cached``.
        Only active when caches exist (``protect_steps_frequency`` or
        ``cache_each_step``).
    protect_steps_frequency, protect_layers_frequency : int | None
        Every k-th step / layer (and the last layer) runs unmerged.
    protect_first_layers : int
        First k layers run at the minimum ratio.
    protect_step_zero : bool
        Bypass merging at step 0 (low token redundancy right after noise init).
    single_stage2_mode : str
        Detail-stage handling of the fused single-stream blocks: ``"split"``
        (default, exact attention + merged MLP), ``"full"`` (merge the whole
        block; faster, riskier), ``"skip"`` (no merging in single blocks).
    round_to : int
        Merge-count quantization (multiples keep GEMM shapes friendly and bound
        the number of distinct shapes seen by torch.compile).
    """

    lever_name: ClassVar[str] = "sdtm"

    deviation: float = 0.2
    switch_step: Optional[int] = None
    switch_ratio: float = 0.4
    sx: int = 2
    sy: int = 2
    a_s: float = 0.05
    use_rand: bool = True
    pseudo_merge: bool = False
    mcw: float = 0.2
    cache_each_step: bool = False
    protect_steps_frequency: Optional[int] = None
    protect_layers_frequency: Optional[int] = None
    protect_first_layers: int = 0
    protect_step_zero: bool = True
    single_stage2_mode: str = "split"
    round_to: int = 16


@register_lever(
    category="merging",
    name="sdtm",
    config_cls=SdtmMerge,
    status="experimental",
    supported_torch=">=2.8",
)
def sdtm(pipe, cfg: SdtmMerge, ctx):
    """Install SDTM token merging on ``pipe`` (see :func:`apply_sdtm`).

    Requires a Flux2-family pipe (``pipe.transformer`` is a
    ``Flux2Transformer2DModel`` with ``transformer_blocks`` +
    ``single_transformer_blocks``) and ``pipe.scheduler`` (per-generation arming
    hooks ``scheduler.set_timesteps``); anything else warns + no-ops.
    Incompatible with 'aoti'/'cudagraph' (per-step token counts change shapes);
    'compile' works but expects recompiles (see orchestrator rules).
    """
    apply_sdtm(
        pipe,
        ratio=cfg.ratio,
        deviation=cfg.deviation,
        switch_step=cfg.switch_step,
        switch_ratio=cfg.switch_ratio,
        sx=cfg.sx,
        sy=cfg.sy,
        a_s=cfg.a_s,
        use_rand=cfg.use_rand,
        pseudo_merge=cfg.pseudo_merge,
        mcw=cfg.mcw,
        cache_each_step=cfg.cache_each_step,
        protect_steps_frequency=cfg.protect_steps_frequency,
        protect_layers_frequency=cfg.protect_layers_frequency,
        protect_first_layers=cfg.protect_first_layers,
        protect_step_zero=cfg.protect_step_zero,
        single_stage2_mode=cfg.single_stage2_mode,
        round_to=cfg.round_to,
    )
    return pipe


def _is_flux2_pipe(pipe) -> bool:
    transformer = getattr(pipe, "transformer", None)
    if transformer is None or getattr(pipe, "scheduler", None) is None:
        return False
    if "Flux2Transformer2DModel" not in type(transformer).__name__:
        return False
    return bool(getattr(transformer, "transformer_blocks", None)) and bool(
        getattr(transformer, "single_transformer_blocks", None)
    )


def apply_sdtm(pipe: Any, **params: Any) -> Optional["SdtmHelper"]:
    """Apply SDTM token merging to a Flux2 pipeline.

    Parameters
    ----------
    pipe : Any
        The diffusers pipeline. ``pipe.transformer`` (a Flux2Transformer2DModel)
        gets its block classes swapped; ``pipe.scheduler.set_timesteps`` is hooked
        (chain-safe) to arm/reset per-generation state.
    **params : Any
        SDTM knobs — see :class:`SdtmMerge` for names, defaults and semantics.

    Returns
    -------
    SdtmHelper | None
        The installed helper (also attached as ``pipe._sdtm_helper``), or ``None``
        when the pipe is unsupported (warned, no-op).
    """
    if not _is_flux2_pipe(pipe):
        warnings.warn(
            "SDTM lever: pipe has no Flux2Transformer2DModel transformer (with "
            "double + single stream blocks) and a scheduler; skipping.",
            stacklevel=2,
        )
        return None

    if getattr(pipe, "_sdtm_helper", None) is not None:
        pipe._sdtm_helper.disable()

    reference = SdtmMerge()
    defaults = {f.name: getattr(reference, f.name) for f in fields(SdtmMerge) if f.name != "enabled"}
    unknown = set(params) - set(defaults)
    if unknown:
        raise TypeError(f"apply_sdtm() got unexpected parameters: {sorted(unknown)}")
    defaults.update(params)

    mode = defaults.get("single_stage2_mode")
    if mode not in ("split", "full", "skip"):
        raise ValueError(f"single_stage2_mode must be split|full|skip, got {mode!r}")

    helper = SdtmHelper(pipe, defaults)
    helper.enable()
    pipe._sdtm_helper = helper
    return helper


def disable_sdtm(pipe: Any) -> None:
    """Disable SDTM merging on ``pipe`` (restores classes and the scheduler hook)."""
    helper = getattr(pipe, "_sdtm_helper", None)
    if helper is not None:
        helper.disable()
        del pipe._sdtm_helper


class SdtmHelper:
    """Owns the SDTM installation on one pipe.

    Class-swaps the transformer + blocks via ``_sdtm_core.attach`` and hooks
    ``pipe.scheduler.set_timesteps`` (the reliable once-per-generation hook, same
    convention as FoRA's ``CacheHelper``) to arm/reset state with the real step
    count of each run. Custom denoise loops that bypass ``set_timesteps`` can call
    :meth:`arm` manually; until armed, merging is inert and the pipe behaves
    exactly like the unpatched original.
    """

    def __init__(self, pipe: Any, params: dict) -> None:
        self.pipe = pipe
        self.params = params
        self.info: Optional[dict] = None
        self._prev_set_timesteps = None

    # -- lifecycle ---------------------------------------------------------- #
    def enable(self) -> None:
        """Patch the transformer and install the scheduler hook."""
        from . import _sdtm_core as core

        self.info = core.attach(self.pipe.transformer, self.params)
        self._hook_scheduler()

    def disable(self) -> None:
        """Restore the transformer classes and the scheduler hook."""
        from . import _sdtm_core as core

        core.detach(self.pipe.transformer)
        if self._prev_set_timesteps is not None:
            self.pipe.scheduler.set_timesteps = self._prev_set_timesteps
            self._prev_set_timesteps = None
        self.info = None

    def arm(self, num_steps: int) -> None:
        """Reset per-generation state for a run of ``num_steps`` denoising steps."""
        from . import _sdtm_core as core

        if self.info is not None:
            core.arm(self.info, num_steps)

    # -- internals ---------------------------------------------------------- #
    def _hook_scheduler(self) -> None:
        scheduler = self.pipe.scheduler
        prev = scheduler.set_timesteps
        self._prev_set_timesteps = prev

        @functools.wraps(prev)
        def wrapped_set_timesteps(*args, **kwargs):
            result = prev(*args, **kwargs)
            self.arm(len(scheduler.timesteps))
            return result

        scheduler.set_timesteps = wrapped_set_timesteps


__all__ = ["SdtmMerge", "apply_sdtm", "disable_sdtm", "SdtmHelper"]
