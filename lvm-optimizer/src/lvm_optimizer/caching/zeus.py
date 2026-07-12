"""caching/zeus.py — ZEUS second-order step skipping + its config.

Implements *ZEUS: Accelerating Diffusion Models with Only Second-Order Predictor*
(Wang et al., 2026): a training-free trajectory accelerator that skips whole
denoiser evaluations on a uniform 1:r interleaved schedule and replaces them with
a second-order prediction built from the *observed information set* — the last
full output ``psi`` and its backward difference against the output used one solver
step earlier (``psi_hat``):

- reduced step, odd  position in the window:  ``2*psi - psi_hat``   (Eq. 1)
- reduced step, even position in the window:  ``psi``               (Eq. 2)

This interleave never chains extrapolations (variance stays bounded) yet keeps
second-order accuracy where it matters (the first reduced step). It adds
essentially zero overhead — three latent-sized tensors, elementwise ops only, no
per-layer feature caches — and is parameterization- and solver-agnostic: the
substitution happens on the model output right before ``scheduler.step`` consumes
it, so the solver runs unmodified. On FLUX at 50 steps the paper reports 2.09x /
2.47x / 3.22x for r = 2 / 3 / 4 (Medium / Fast / Turbo) with LPIPS 0.047-0.171.

Flux2-Klein adaptation (vs. the official FLUX.1 reference, which patches a
guidance-distilled single-forward pipeline): Klein-base runs true CFG — two
transformer forwards per solver step, combined *before* ``scheduler.step``. The
prediction therefore operates on the **guided** output trajectory (exactly like
the reference's ``prev_epsilon_guided``), and the transformer wrapper skips both
per-step forwards on reduced steps, returning per-stream cached outputs whose
values are irrelevant downstream (the scheduler wrapper substitutes the combined
output anyway). Step indexing is driven by ``scheduler.step`` calls — the single
per-step event — so cond/uncond parity and batched-CFG all work without a
``backbone_calls_per_step`` guess.

Everything here is duck-typed tensor arithmetic — no torch import, package import
stays cheap.
"""

from __future__ import annotations

import functools
import warnings
from dataclasses import dataclass
from typing import Any, ClassVar, Dict, Optional

from ..config import CacherConfig
from ..registry import register_lever


@dataclass
class Zeus(CacherConfig):
    """Config for the ZEUS second-order step-skipping lever.

    Attributes
    ----------
    cache_interval : int
        (From :class:`CacherConfig`.) Window size ``r + 1``: one full denoiser
        evaluation followed by ``r = cache_interval - 1`` reduced (skipped) steps.
        Paper presets on FLUX: 3 = Medium (~2.1x), 4 = Fast (~2.5x),
        5 = Turbo (~3.2x).
    start_step / end_step : int | None
        (From base.) Absolute step window overrides. When ``start_step`` is 0 and
        ``end_step`` is None (defaults), the window is derived per generation from
        the fractions below and the real step count.
    start_frac / end_frac : float
        Fractional skip window. Paper default: middle 70% — the first 20% and the
        last 10% of steps always run full evaluations.
    backbone_calls_per_step : int
        (From base.) **Unused** — ZEUS counts ``scheduler.step`` calls instead, so
        cond/uncond parity and batched CFG are handled automatically.
    """

    lever_name: ClassVar[str] = "zeus"

    start_frac: float = 0.2
    end_frac: float = 0.9


@register_lever(
    category="cacher",
    name="zeus",
    config_cls=Zeus,
    status="experimental",
    supported_torch=">=2.8",
)
def zeus(pipe, cfg: Zeus, ctx):
    """Install ZEUS step skipping on ``pipe`` (see :func:`apply_zeus`).

    Needs ``pipe.transformer`` and ``pipe.scheduler`` (with ``step`` and
    ``set_timesteps``); anything else warns + no-ops. Mutually exclusive with the
    other trajectory cachers ('fora', 'step_cache'); composes with 'cudagraph'
    via the compute-path chaining contract (sub1s_spec.md §2) and with 'compile'
    (full forwards keep constant shapes — no recompiles).
    """
    apply_zeus(
        pipe,
        cache_interval=cfg.cache_interval,
        start_step=cfg.start_step,
        end_step=cfg.end_step,
        start_frac=cfg.start_frac,
        end_frac=cfg.end_frac,
    )
    return pipe


def apply_zeus(
    pipe: Any,
    cache_interval: int = 3,
    start_step: int = 0,
    end_step: Optional[int] = None,
    start_frac: float = 0.2,
    end_frac: float = 0.9,
) -> Optional["ZeusHelper"]:
    """Apply ZEUS second-order step skipping to a diffusers pipeline.

    Parameters
    ----------
    pipe : Any
        The diffusers pipeline; ``pipe.transformer.forward`` and
        ``pipe.scheduler.step`` / ``set_timesteps`` are wrapped (store-original,
        instance-attribute — restored by :func:`disable_zeus`).
    cache_interval : int
        Window size ``r + 1`` (>= 2): 1 full evaluation + ``r`` reduced steps.
    start_step, end_step : int | None
        Absolute skip-window bounds; ``start_step=0`` / ``end_step=None`` defer to
        the fractional bounds below, resolved per generation.
    start_frac, end_frac : float
        Fractional skip-window bounds (defaults: paper's middle 70%).

    Returns
    -------
    ZeusHelper | None
        The installed helper (also attached as ``pipe._zeus_helper``), or ``None``
        when the pipe is unsupported (warned, no-op).
    """
    if cache_interval < 2:
        raise ValueError(f"cache_interval must be >= 2 (got {cache_interval}); it is the window size r+1")
    if not 0.0 <= start_frac < end_frac <= 1.0:
        raise ValueError(f"need 0 <= start_frac < end_frac <= 1 (got {start_frac}, {end_frac})")

    transformer = getattr(pipe, "transformer", None)
    scheduler = getattr(pipe, "scheduler", None)
    if (
        transformer is None
        or scheduler is None
        or not callable(getattr(scheduler, "step", None))
        or not callable(getattr(scheduler, "set_timesteps", None))
    ):
        warnings.warn(
            "ZEUS lever: pipe needs a `transformer` and a `scheduler` with "
            "step/set_timesteps; skipping.",
            stacklevel=2,
        )
        return None

    if getattr(pipe, "_zeus_helper", None) is not None:
        pipe._zeus_helper.disable()

    helper = ZeusHelper(
        pipe,
        reduced_per_window=cache_interval - 1,
        start_step=start_step,
        end_step=end_step,
        start_frac=start_frac,
        end_frac=end_frac,
    )
    helper.enable()
    pipe._zeus_helper = helper
    return helper


def disable_zeus(pipe: Any) -> None:
    """Disable ZEUS on ``pipe`` (restores every wrapped method)."""
    helper = getattr(pipe, "_zeus_helper", None)
    if helper is not None:
        helper.disable()
        del pipe._zeus_helper


def _clone(x: Any) -> Any:
    """Best-effort tensor clone; falls back to the object itself (test fakes)."""
    clone = getattr(x, "clone", None)
    return clone() if callable(clone) else x


class ZeusHelper:
    """Owns the ZEUS installation on one pipe.

    Wraps three methods (store-original / set-instance-attribute, all restored by
    :meth:`disable`):

    - ``scheduler.set_timesteps`` — per-generation reset (house convention): clears
      state and resolves the skip window from the real step count.
    - ``scheduler.step`` — the single per-step event. Advances the step index,
      maintains the observed information set on the **guided** output trajectory,
      and on reduced steps substitutes the interleaved prediction for
      ``model_output`` before calling the original step (solver-agnostic).
    - ``transformer.forward`` — on reduced steps returns the per-stream (cond /
      uncond) output cached at the last full step *without computing* (its value
      only flows into the CFG combination that the scheduler wrapper replaces);
      on full steps routes through ``transformer._lvmo_compute_forward`` at call
      time (compute-path chaining contract, sub1s_spec.md §2, so `cudagraph` can
      swap in a captured replay).

    The skip schedule is a pure function of the step index — window anchor runs
    full, the next ``r`` steps are reduced — so the two wrappers always agree.
    Custom loops that bypass ``set_timesteps`` leave ZEUS inert (unarmed).
    """

    def __init__(
        self,
        pipe: Any,
        reduced_per_window: int,
        start_step: int,
        end_step: Optional[int],
        start_frac: float,
        end_frac: float,
    ) -> None:
        self.pipe = pipe
        self.r = reduced_per_window
        self.cfg_start_step = start_step
        self.cfg_end_step = end_step
        self.start_frac = start_frac
        self.end_frac = end_frac

        # originals
        self._orig_set_timesteps = None
        self._orig_sched_step = None
        self._orig_forward = None

        # per-generation state
        self.armed = False
        self.window: Optional[tuple] = None      # (start, end) in step indices
        self.step_index = 0                      # solver steps completed
        self.calls_this_step = 0                 # transformer forwards since last step()
        self.cons_skip = 0                       # position j within the reduced run
        self.ready = False                       # observed information set complete
        self.psi_full: Any = None                # last full (guided) output
        self.e_interp: Any = None                # 2*psi - psi_hat, fixed per window
        self.last_used: Any = None               # output used at the previous solver step
        self.stream_outputs: Dict[int, Any] = {} # per-parity full transformer returns
        self.reduced_steps: list = []            # log of skipped step indices

    # -- schedule ------------------------------------------------------------ #
    def is_reduced(self, step_index: int) -> bool:
        """True when ``step_index`` is approximated instead of computed."""
        if not self.armed or not self.ready or self.window is None:
            return False
        start, end = self.window
        if not start <= step_index < end:
            return False
        return (step_index - start) % (self.r + 1) != 0

    def _resolve_window(self, num_steps: int) -> tuple:
        start = self.cfg_start_step if self.cfg_start_step and self.cfg_start_step > 0 else int(
            self.start_frac * num_steps
        )
        end = self.cfg_end_step if self.cfg_end_step is not None else int(self.end_frac * num_steps)
        start = max(start, 1)  # the predictor needs one prior step's used output
        return (start, min(end, num_steps))

    def reset(self, num_steps: Optional[int] = None) -> None:
        """Clear per-generation state; arm when ``num_steps`` is known."""
        self.step_index = 0
        self.calls_this_step = 0
        self.cons_skip = 0
        self.ready = False
        self.psi_full = None
        self.e_interp = None
        self.last_used = None
        self.stream_outputs.clear()
        self.reduced_steps = []
        if num_steps is not None and num_steps > 0:
            self.window = self._resolve_window(num_steps)
            self.armed = True
        else:
            self.window = None
            self.armed = False

    # -- lifecycle ------------------------------------------------------------ #
    def enable(self) -> None:
        self.reset()
        self._wrap_set_timesteps()
        self._wrap_scheduler_step()
        self._wrap_transformer()

    def disable(self) -> None:
        if self._orig_set_timesteps is not None:
            self.pipe.scheduler.set_timesteps = self._orig_set_timesteps
            self._orig_set_timesteps = None
        if self._orig_sched_step is not None:
            self.pipe.scheduler.step = self._orig_sched_step
            self._orig_sched_step = None
        if self._orig_forward is not None:
            self.pipe.transformer.forward = self._orig_forward
            self._orig_forward = None
        self.reset()

    # -- wrappers ------------------------------------------------------------- #
    def _wrap_set_timesteps(self) -> None:
        scheduler = self.pipe.scheduler
        prev = scheduler.set_timesteps
        self._orig_set_timesteps = prev

        @functools.wraps(prev)
        def wrapped_set_timesteps(*args, **kwargs):
            result = prev(*args, **kwargs)
            self.reset(num_steps=len(scheduler.timesteps))
            return result

        scheduler.set_timesteps = wrapped_set_timesteps

    def _wrap_scheduler_step(self) -> None:
        scheduler = self.pipe.scheduler
        prev = scheduler.step
        self._orig_sched_step = prev

        @functools.wraps(prev)
        def wrapped_step(*args, **kwargs):
            if args:
                model_output, args = args[0], args[1:]
                put_back = lambda used: ((used,) + args, kwargs)  # noqa: E731
            else:
                model_output = kwargs["model_output"]
                put_back = lambda used: (args, {**kwargs, "model_output": used})  # noqa: E731

            i = self.step_index
            if self.is_reduced(i):
                # Interleaved second-order prediction (paper Eq. 2): the window's
                # single extrapolation on odd positions, the fresh output on even —
                # never chained, so variance stays bounded.
                self.cons_skip += 1
                used = self.e_interp if self.cons_skip % 2 == 1 else self.psi_full
                self.reduced_steps.append(i)
            else:
                self.cons_skip = 0
                psi = _clone(model_output)
                if self.last_used is not None:
                    # Observed information set {psi, psi - last_used} -> Eq. 1.
                    self.e_interp = 2 * psi - self.last_used
                    self.ready = self.armed
                self.psi_full = psi
                used = psi
            self.last_used = used
            self.step_index = i + 1
            self.calls_this_step = 0
            out_args, out_kwargs = put_back(used)
            return prev(*out_args, **out_kwargs)

        scheduler.step = wrapped_step

    def _wrap_transformer(self) -> None:
        transformer = self.pipe.transformer
        prev = transformer.forward
        self._orig_forward = prev

        # Compute-path chaining contract (sub1s_spec.md §2): route real compute
        # through _lvmo_compute_forward, resolved at call time.
        if not hasattr(transformer, "_lvmo_compute_forward"):
            transformer._lvmo_compute_forward = prev

        @functools.wraps(prev)
        def wrapped_forward(*args, **kwargs):
            parity = self.calls_this_step  # 0=cond, 1=uncond under separate-call CFG
            self.calls_this_step += 1
            if self.is_reduced(self.step_index) and self.stream_outputs:
                # Value is discarded downstream (the scheduler wrapper substitutes
                # the guided prediction) — return the matching-shape cached output.
                cached = self.stream_outputs.get(parity)
                if cached is None:
                    cached = next(iter(self.stream_outputs.values()))
                return cached
            out = getattr(transformer, "_lvmo_compute_forward")(*args, **kwargs)
            self.stream_outputs[parity] = out
            return out

        transformer.forward = wrapped_forward


__all__ = ["Zeus", "apply_zeus", "disable_zeus", "ZeusHelper"]
