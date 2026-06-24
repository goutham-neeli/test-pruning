"""Shared helpers for compiler levers (plan §7).

Component-level warmup — driving each compiled module (transformer, VAE decoder, ...)
directly with caller-provided example inputs rather than calling the whole pipeline.
Inputs come from ``config.example_inputs`` (a ``{component: inputs}`` dict), falling
back to ``config.default_example_inputs()`` when not provided. A general input-builder
module is planned.

(Preflight checks — torch presence / version / CUDA — were removed for now; the levers
just ``import torch`` directly. TODO: re-add preflight.)
"""

from __future__ import annotations

import warnings


# --------------------------------------------------------------------------- #
# Component resolution + warmup (plan §7)
# --------------------------------------------------------------------------- #
def resolve_callable(pipe, component: str):
    """Resolve a dotted ``component`` name to ``(owner, attr, target)``.

    ``"transformer"`` -> ``(pipe, "transformer", pipe.transformer)``;
    ``"vae.decode"``  -> ``(pipe.vae, "decode", pipe.vae.decode)``.
    Returns ``(None, None, None)`` if any part is missing.
    """
    parts = component.split(".")
    owner = pipe
    for p in parts[:-1]:
        owner = getattr(owner, p, None)
        if owner is None:
            return None, None, None
    attr = parts[-1]
    return owner, attr, getattr(owner, attr, None)


def as_args_kwargs(spec):
    """Normalize an example-input spec to ``(args, kwargs)``.

    ``dict`` -> kwargs; ``tuple``/``list`` -> positional args; anything else -> a single
    positional arg. (So ``{"hidden_states": ...}`` calls ``fn(**kwargs)`` and
    ``(latent,)`` calls ``fn(latent)``.)
    """
    if isinstance(spec, dict):
        return (), spec
    if isinstance(spec, (tuple, list)):
        return tuple(spec), {}
    return (spec,), {}


def warmup_components(pipe, components, example_inputs, *, num_runs: int) -> None:
    """Warm each named compiled component by calling it directly with caller-provided
    inputs from ``example_inputs`` (a ``{component: inputs}`` dict).

    Pipeline-call-agnostic. **Best-effort**: a missing entry or a run failure warns and
    is skipped — it never rolls back an otherwise-successful compile (L4).
    """
    import torch

    example_inputs = example_inputs or {}
    for component in components:
        spec = example_inputs.get(component)
        if spec is None:
            warnings.warn(
                f"no example_inputs for component {component!r}; skipping its warmup.",
                stacklevel=2,
            )
            continue
        _owner, _attr, target = resolve_callable(pipe, component)
        if target is None:
            continue
        args, kwargs = as_args_kwargs(spec)
        try:
            with torch.no_grad():
                for _ in range(max(1, num_runs)):
                    target(*args, **kwargs)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
        except Exception as e:
            warnings.warn(
                f"warmup of {component!r} was skipped ({type(e).__name__}: {e}); the "
                "compile was still applied.",
                stacklevel=2,
            )
