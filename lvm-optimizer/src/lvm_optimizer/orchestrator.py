"""Orchestrator (plan §5).

Owns lever **ordering** (§5.1), **hardware autodetect** wiring (§5.2),
**compatibility enforcement** (§8), **quality gates + rollback** (§5.3), and a
structured **report()** (§13.7). Levers are looked up from the registry by
category/name; the orchestrator never imports lever modules directly.

This is the internal engine; the public ``Optimizer`` / ``optimize()`` wrappers
(Phase 3) sit on top of it. torch/numpy/skimage are imported lazily (only when
profiling or evaluating a quality gate), so importing this module stays cheap.

Rollback note (v1): granularity is **whole-pipeline** (plan §5.3). Levers may
mutate the pipe in place, so a fully reversible undo is out of scope for v1; the
orchestrator tracks the last gate-passing pipe reference and restores *that* on
failure. Per-lever reversible rollback is a documented future improvement.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, List, Optional

from . import hardware, registry
from .config import OptimizationConfig, QualityGate
from .profiler import Profiler, ProfileResult
from .registry import MissingBackendError  # re-exported for callers/levers

__all__ = [
    "Orchestrator",
    "LeverContext",
    "IncompatibleLeversError",
    "MissingBackendError",
]


class IncompatibleLeversError(ValueError):
    """Raised when the active levers cannot be combined (plan §8)."""


# The Python-hook-based cachers: all wrap module forwards / pipeline methods with
# data-dependent control flow that torch.export (AOTI) rejects (plan §8,
# sub1s_spec.md §5).
_HOOK_CACHERS = (
    "fora",
    "step_cache",
    "cfg_cache",
    "controlnet_cache",
    "prompt_cache",
    "mod_cache",
    "zeus",
)

# Pairwise compatibility rules, checked against the *names* of all active levers
# (named slots + extras). severity "error" raises IncompatibleLeversError; "warn"
# emits a warning. Extend this table when adding a lever (sub1s_spec.md §5).
_COMPAT_RULES: List[tuple] = (
    [
        (
            cacher,
            "aoti",
            "error",
            f"Levers {cacher!r} (cacher) and 'aoti' (compiler) are incompatible: "
            "torch.export (required by AOTI) rejects the forward hooks and "
            "data-dependent control flow it installs. Use the 'compile' lever "
            "instead of 'aoti' when caching is enabled (plan §8).",
        )
        for cacher in _HOOK_CACHERS
    ]
    + [
        (
            "sageattn2",
            "aoti",
            "error",
            "Levers 'sageattn2' (attention) and 'aoti' (compiler) are "
            "incompatible: torch.export (required by AOTI) can't trace the "
            "low-bit attention kernel or the global SDPA swap it installs. Use "
            "the 'compile' lever instead of 'aoti' when SageAttention2 is "
            "enabled (plan §8).",
        ),
        (
            "fora",
            "compile",
            "warn",
            "Combining 'fora' with 'compile' works but may cause graph "
            "breaks / recompiles from the caching hooks (plan §8). Consider "
            "'step_cache', whose cache decision lives outside the compiled blocks.",
        ),
        (
            "sageattn2",
            "compile",
            "warn",
            "Combining 'sageattn2' with 'compile' works but the SageAttention "
            "kernel needs torch.compile's non-cudagraph mode and may introduce "
            "graph breaks (plan §8).",
        ),
        (
            "fp8",
            "aoti",
            "warn",
            "torch.export of torchao FP8-quantized modules is version-sensitive; "
            "validate the exported program or use the 'compile' lever instead.",
        ),
        (
            "fora",
            "cudagraph",
            "error",
            "Lever 'fora' wraps every block with data-dependent Python branching, "
            "which cannot be stream-captured; use 'step_cache' with 'cudagraph' "
            "(sub1s_spec.md §4F).",
        ),
        (
            "sageattn2",
            "cudagraph",
            "warn",
            "Manual CUDA-graph capture over the SageAttention kernel is "
            "unvalidated; verify output parity on the target hardware before "
            "trusting it (sub1s_spec.md §4F).",
        ),
        (
            "spargeattn2",
            "aoti",
            "error",
            "Levers 'spargeattn2' (attention) and 'aoti' (compiler) are "
            "incompatible: torch.export (required by AOTI) can't trace the "
            "block-sparse attention kernel or the global SDPA swap it installs. Use "
            "the 'compile' lever instead of 'aoti' when SpargeAttention2 is enabled.",
        ),
        (
            "spargeattn2",
            "compile",
            "warn",
            "Combining 'spargeattn2' with 'compile' works but the SpargeAttn kernel "
            "needs torch.compile's non-cudagraph mode and may introduce graph breaks "
            "(same caveat as 'sageattn2').",
        ),
        (
            "spargeattn2",
            "cudagraph",
            "warn",
            "Manual CUDA-graph capture over the SpargeAttn kernel is unvalidated and "
            "its per-step block map is data-dependent; verify output parity on the "
            "target hardware before trusting it (sub1s_spec.md §4F).",
        ),
        (
            "spargeattn2",
            "sageattn2",
            "warn",
            "'spargeattn2' already runs SageAttention2's quantized kernel *plus* block "
            "sparsity, so enabling both swaps SDPA twice and only the last one installed "
            "takes effect. Enable exactly one attention lever.",
        ),
        (
            "dfa2",
            "aoti",
            "error",
            "Levers 'dfa2' (attention) and 'aoti' (compiler) are incompatible: "
            "torch.export (required by AOTI) can't trace DiTFastAttnV2's per-step, "
            "per-head data-dependent arrow/cache control flow or FlexAttention. Use the "
            "'compile' lever instead of 'aoti' when dfa2 is enabled.",
        ),
        (
            "dfa2",
            "cudagraph",
            "warn",
            "DiTFastAttnV2's per-step plan and output_share caching are data-dependent; "
            "manual CUDA-graph capture over them is unvalidated — verify parity on the "
            "target hardware before trusting it.",
        ),
        (
            "dfa2",
            "sageattn2",
            "warn",
            "'dfa2' and 'sageattn2' both replace the transformer's attention; only one "
            "takes effect. Enable exactly one attention lever.",
        ),
        (
            "dfa2",
            "spargeattn2",
            "warn",
            "'dfa2' and 'spargeattn2' both replace the transformer's attention; only one "
            "takes effect. Enable exactly one attention lever.",
        ),
        (
            "dfa2",
            "fora",
            "warn",
            "'dfa2' does its own head-wise cross-timestep caching (output_share); combining "
            "it with 'fora' block caching double-caches the same redundancy — measure before "
            "stacking.",
        ),
        (
            "dfa2",
            "step_cache",
            "warn",
            "'dfa2' does its own head-wise cross-timestep caching (output_share); combining "
            "it with 'step_cache' double-caches the same redundancy — measure before stacking.",
        ),
        (
            "fora",
            "step_cache",
            "error",
            "Levers 'fora' and 'step_cache' both interval-cache the transformer "
            "per step (same math); enable exactly one.",
        ),
        (
            "batched_cfg",
            "cfg_cache",
            "warn",
            "With 'batched_cfg' there is no separate uncond transformer call, so "
            "'cfg_cache' will never skip anything (no-op). Pick one CFG lever.",
        ),
    ]
    + [
        (
            "batched_cfg",
            cacher,
            "warn",
            f"'batched_cfg' merges cond+uncond into one forward per step: set "
            f"backbone_calls_per_step=1 on {cacher!r} or its step counting will "
            "run at half speed.",
        )
        for cacher in ("fora", "step_cache", "controlnet_cache", "mod_cache")
    ]
    + [
        (
            "zeus",
            other,
            "error",
            f"Levers 'zeus' and {other!r} both skip/reuse whole transformer steps "
            "along the trajectory; stacking them double-skips and corrupts ZEUS's "
            "observed information set. Enable exactly one trajectory cacher.",
        )
        for other in ("fora", "step_cache")
    ]
    + [
        (
            "zeus",
            "cfg_cache",
            "warn",
            "'zeus' routes its full-step compute through _lvmo_compute_forward, "
            "bypassing 'cfg_cache''s forward wrapper (it becomes inert), and zeus "
            "already skips both CFG forwards on reduced steps. Pick one.",
        ),
        (
            "zeus",
            "batched_cfg",
            "warn",
            "'zeus' works under 'batched_cfg' (step indexing is driven by "
            "scheduler.step, not forward counting), but the combination is "
            "unvalidated on the target hardware — verify parity first.",
        ),
        (
            "zeus",
            "sdtm",
            "warn",
            "'sdtm' detects steps from timestep changes inside transformer "
            "forwards; under 'zeus' it only sees the non-skipped steps, so its "
            "structure/detail stage schedule mis-aligns with the real trajectory. "
            "Set sdtm's switch_step manually and validate, or use one of the two.",
        ),
    ]
    + [
        (
            "sdtm",
            "aoti",
            "error",
            "Levers 'sdtm' (merging) and 'aoti' (compiler) are incompatible: "
            "SDTM changes the token count per step and per layer with "
            "data-dependent index selection, which torch.export rejects. Drop "
            "one of the two.",
        ),
        (
            "sdtm",
            "cudagraph",
            "error",
            "Levers 'sdtm' (merging) and 'cudagraph' (compiler) are incompatible: "
            "CUDA-graph capture bakes in one sequence length, but SDTM's merged "
            "token count changes every step (CRA cosine schedule). Drop one of "
            "the two.",
        ),
        (
            "sdtm",
            "compile",
            "warn",
            "Combining 'sdtm' with 'compile' works but the merged sequence length "
            "changes across steps, causing recompiles/dynamic-shape graphs; "
            "expect long warmup and measure before trusting the win.",
        ),
        (
            "sdtm",
            "step_cache",
            "warn",
            "'step_cache' computes via a duplicated forward body that bypasses the "
            "SDTM-wrapped transformer.forward, so SDTM's per-step state never "
            "advances and merging stays inert. Use 'fora' (block-level cache) "
            "with 'sdtm' instead.",
        ),
        (
            "sdtm",
            "batched_cfg",
            "warn",
            "With 'batched_cfg' each forward carries cond+uncond in one batch; "
            "SDTM merge plans are batch-shared (computed on the batch mean), so "
            "cond and uncond share one plan — quality impact unvalidated.",
        ),
        (
            "sdtm",
            "fp8",
            "warn",
            "'fp8' quantizes the fused single-block projections that SDTM's "
            "stage-II 'split' mode decomposes; SDTM auto-falls back to unmerged "
            "single blocks in that stage (reduced speedup). Exclude "
            "'to_qkv_mlp_proj'/'to_out' from fp8 or set "
            "single_stage2_mode='full'/'skip' to avoid the fallback.",
        ),
    ]
)


@dataclass
class LeverContext:
    """Read-only context handed to each lever's ``apply(pipe, cfg, ctx)``."""

    device: str
    dtype: Any                       # torch.dtype if torch is importable, else a string
    hardware: hardware.HardwareInfo
    original_pipe: Any
    config: OptimizationConfig
    height: int = 1024
    width: int = 1024
    steps: Optional[int] = None


@dataclass
class LeverRecord:
    """Per-lever outcome captured for :meth:`Orchestrator.report`."""

    category: str
    name: str
    status: str
    applied: bool = False
    rolled_back: bool = False
    latency_before_ms: Optional[float] = None
    latency_after_ms: Optional[float] = None
    gate: Optional[dict] = None
    error: Optional[str] = None

    @property
    def latency_delta_ms(self) -> Optional[float]:
        if self.latency_before_ms is None or self.latency_after_ms is None:
            return None
        return self.latency_after_ms - self.latency_before_ms


class Orchestrator:
    """Applies a config's levers in canonical order with gates + rollback."""

    def __init__(
        self,
        config: OptimizationConfig,
        *,
        on_gate_fail: str = "stop",
        measure: bool = False,
        profile: Optional[bool] = None,   # deprecated alias for `measure`
    ) -> None:
        if on_gate_fail not in ("stop", "skip"):
            raise ValueError(
                f"on_gate_fail must be 'stop' or 'skip', got {on_gate_fail!r}"
            )
        if profile is not None:
            warnings.warn(
                "Orchestrator(profile=...) is deprecated; use measure=... "
                "(turns on per-lever latency profiling).",
                DeprecationWarning,
                stacklevel=2,
            )
            measure = profile
        self.config = config
        self.on_gate_fail = on_gate_fail
        # When True, profile each lever's before/after latency even without a gate.
        # A quality_gate forces measurement regardless (it needs the comparison).
        self.measure = measure

        self._records: List[LeverRecord] = []
        self._ctx: Optional[LeverContext] = None
        self._reference: Optional[ProfileResult] = None
        self._ordering: List[str] = []
        self._final_pipe: Any = None

    # -- main entry --------------------------------------------------------- #
    def apply(self, pipe):
        self._check_compatibility()
        ctx = self._build_context(pipe)
        self._ctx = ctx

        levers = self.config.active_levers()
        self._ordering = [f"{l.category}/{l.lever_name}" for l in levers]

        gate = self.config.quality_gate
        measure = self.measure or gate is not None
        profiler = (
            Profiler(
                prompt=gate.reference_prompt if gate else "a photo of a cat, high detail",
                height=ctx.height,
                width=ctx.width,
                steps=ctx.steps,
            )
            if measure
            else None
        )

        # Reference output captured on the pristine pipe, before any lever (§5.3).
        if gate is not None:
            self._reference = profiler.profile(pipe)

        working = pipe
        last_good = pipe
        for lever_cfg in levers:
            lever = registry.get_lever(lever_cfg.category, lever_cfg.lever_name)
            rec = LeverRecord(category=lever.category, name=lever.name, status=lever.status)
            self._records.append(rec)
            self._preflight_lever(lever)

            if measure:
                rec.latency_before_ms = profiler.profile(
                    working, capture_output=False
                ).latency_ms

            try:
                working = lever.apply(working, lever_cfg, ctx)
                rec.applied = True
            except Exception as e:  # lever blew up while applying
                rec.error = f"{type(e).__name__}: {e}"
                rec.rolled_back = True
                working = last_good
                if self.on_gate_fail == "stop":
                    self._final_pipe = working
                    return working
                continue

            post: Optional[ProfileResult] = None
            if measure:
                post = profiler.profile(working, capture_output=gate is not None)
                rec.latency_after_ms = post.latency_ms

            if gate is not None:
                result = self._evaluate_gate(gate, self._reference, post)
                rec.gate = result
                if not result["passed"]:
                    rec.rolled_back = True
                    working = last_good
                    if self.on_gate_fail == "stop":
                        self._final_pipe = working
                        return working
                    continue

            last_good = working

        self._final_pipe = working
        return working

    def report(self) -> dict:
        """Structured record of what ran: ordering, per-lever timings/gates/errors.

        Top-level ``applied`` / ``rolled_back`` / ``errors`` give a quick "did anything
        fail?" view (lever failures are caught + rolled back, not printed).
        """
        return {
            "device": self._ctx.device if self._ctx else None,
            "dtype": str(self._ctx.dtype) if self._ctx else None,
            "ordering": self._ordering,
            "on_gate_fail": self.on_gate_fail,
            "reference_latency_ms": self._reference.latency_ms if self._reference else None,
            # quick summary
            "applied": [f"{r.category}/{r.name}" for r in self._records if r.applied and not r.rolled_back],
            "rolled_back": [f"{r.category}/{r.name}" for r in self._records if r.rolled_back],
            "errors": [
                {"lever": f"{r.category}/{r.name}", "error": r.error}
                for r in self._records
                if r.error
            ],
            "levers": [
                {
                    "category": r.category,
                    "name": r.name,
                    "status": r.status,
                    "applied": r.applied,
                    "rolled_back": r.rolled_back,
                    "latency_before_ms": r.latency_before_ms,
                    "latency_after_ms": r.latency_after_ms,
                    "latency_delta_ms": r.latency_delta_ms,
                    "gate": r.gate,
                    "error": r.error,
                }
                for r in self._records
            ],
        }

    # -- internals ---------------------------------------------------------- #
    def _check_compatibility(self) -> None:
        """Enforce the §8 compatibility matrix. Always on (no escape hatch, §13.6).

        Pairwise rules live in the module-level ``_COMPAT_RULES`` table and are
        evaluated against every active lever (named slots *and* extras).
        """
        cfg = self.config
        compiler = cfg.compile if cfg.compile and getattr(cfg.compile, "enabled", True) else None

        # The single `compile` slot structurally enforces "one compiler max"; verify
        # it actually holds a compiler-category lever.
        if compiler is not None and compiler.category != "compiler":
            raise IncompatibleLeversError(
                f"The 'compile' slot must hold a compiler lever, got "
                f"category={compiler.category!r} (lever {compiler.lever_name!r})."
            )
        # Same structural guarantee for the quantizer slot.
        quantizer = cfg.quantizer if cfg.quantizer and getattr(cfg.quantizer, "enabled", True) else None
        if quantizer is not None and quantizer.category != "quantizer":
            raise IncompatibleLeversError(
                f"The 'quantizer' slot must hold a quantizer lever, got "
                f"category={quantizer.category!r} (lever {quantizer.lever_name!r})."
            )

        # A compiler-category lever smuggled in via extras would break the
        # "compiler is terminal and unique" invariant.
        for lever_cfg in cfg.active_levers():
            if lever_cfg.category == "compiler" and lever_cfg is not compiler:
                raise IncompatibleLeversError(
                    "Compiler-category levers must go in the 'compile' slot, not 'extras'."
                )

        active = {l.lever_name for l in cfg.active_levers()}
        for a, b, severity, message in _COMPAT_RULES:
            if a in active and b in active:
                if severity == "error":
                    raise IncompatibleLeversError(message)
                warnings.warn(message, stacklevel=2)

    def _build_context(self, pipe) -> LeverContext:
        # detect() respects an explicit device and only fills defaults (§5.2).
        hw = hardware.detect(self.config.device)
        dtype: Any = hw.dtype
        try:
            dtype = hw.torch_dtype()
        except Exception:
            pass  # torch unavailable: leave dtype as a string; levers validate later

        # Shape hints for the profiler/quality-gate reference run (warmup/export now use
        # config.example_inputs, not these).
        height, width, steps = 1024, 1024, None
        samp = self.config.sampler
        if samp is not None and getattr(samp, "lever_name", None) == "olss":
            steps = getattr(samp, "num_inference_steps", None)

        return LeverContext(
            device=hw.device,
            dtype=dtype,
            hardware=hw,
            original_pipe=pipe,
            config=self.config,
            height=height,
            width=width,
            steps=steps,
        )

    def _preflight_lever(self, lever: registry.Lever) -> None:
        """Per-lever preflight: surface experimental/deprecated status (plan §13.5)."""
        if lever.status == "experimental":
            warnings.warn(
                f"Lever {lever.category}/{lever.name} is experimental; behavior may "
                "change or break under version drift.",
                stacklevel=2,
            )
        elif lever.status == "deprecated":
            warnings.warn(
                f"Lever {lever.category}/{lever.name} is deprecated and scheduled for "
                "removal.",
                stacklevel=2,
            )
        # Detailed supported_torch range checks are left to each lever's own
        # preflight (it knows its backend); the range string is informational here.

    def _evaluate_gate(
        self, gate: QualityGate, reference: Optional[ProfileResult], current: Optional[ProfileResult]
    ) -> dict:
        result: dict = {
            "passed": True,
            "psnr": None,
            "ssim": None,
            "latency_ms": current.latency_ms if current else None,
            "failures": [],
        }

        if gate.max_latency_ms is not None and current is not None:
            if current.latency_ms > gate.max_latency_ms:
                result["passed"] = False
                result["failures"].append(
                    f"latency {current.latency_ms:.1f}ms > max {gate.max_latency_ms:.1f}ms"
                )

        if gate.min_psnr is not None or gate.min_ssim is not None:
            ref_img = reference.output if reference else None
            cur_img = current.output if current else None
            if ref_img is None or cur_img is None:
                result["passed"] = False
                result["failures"].append(
                    "quality gate set but no comparable output was captured"
                )
            else:
                psnr, ssim = _quality_metrics(
                    ref_img,
                    cur_img,
                    want_psnr=gate.min_psnr is not None,
                    want_ssim=gate.min_ssim is not None,
                )
                result["psnr"], result["ssim"] = psnr, ssim
                if gate.min_psnr is not None and (psnr is None or psnr < gate.min_psnr):
                    result["passed"] = False
                    result["failures"].append(f"psnr {psnr} < min {gate.min_psnr}")
                if gate.min_ssim is not None and (ssim is None or ssim < gate.min_ssim):
                    result["passed"] = False
                    result["failures"].append(f"ssim {ssim} < min {gate.min_ssim}")

        return result


# --------------------------------------------------------------------------- #
# Quality metric helpers (lazy backends, plan §13.1)
# --------------------------------------------------------------------------- #
def _quality_metrics(ref, cur, *, want_psnr: bool, want_ssim: bool):
    try:
        import numpy as np
    except Exception as e:  # numpy is a core dep, but fail with a clear hint anyway
        raise MissingBackendError(
            "numpy is required for quality gates: pip install lvm-optimizer"
        ) from e
    try:
        from skimage.metrics import peak_signal_noise_ratio, structural_similarity
    except Exception as e:
        raise MissingBackendError(
            "PSNR/SSIM quality gates need scikit-image: pip install lvm-optimizer[quality]"
        ) from e

    a = np.asarray(ref)
    b = np.asarray(cur)
    if a.shape != b.shape:
        return None, None

    data_range = 255 if np.issubdtype(a.dtype, np.integer) else 1.0
    psnr = (
        float(peak_signal_noise_ratio(a, b, data_range=data_range)) if want_psnr else None
    )
    ssim = (
        float(
            structural_similarity(
                a, b, channel_axis=-1 if a.ndim == 3 else None, data_range=data_range
            )
        )
        if want_ssim
        else None
    )
    return psnr, ssim
