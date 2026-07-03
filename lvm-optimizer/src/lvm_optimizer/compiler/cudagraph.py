"""compiler/cudagraph.py — manual CUDA-graph capture lever (sub1s_spec.md §4.F2).

Terminal compiler lever: an alternative to ``compile``/``aoti`` in the single
``compile`` config slot, not a layer on top of them. Where ``compile``
(``compiler/compile.py``) hands the transformer's repeated block to Inductor with
``mode="reduce-overhead"``-style cudagraph integration, this lever does the graph
capture **by hand**: allocate static input tensors once, ``torch.cuda.graph()``-capture
a single call, then on every later call ``copy_`` fresh data into the static buffers
and ``replay()``. Manual capture tolerates any graph-safe kernel with no host sync
inside it — including this tree's vendored SageAttention2 kernel, whose custom op
can trip up Inductor's own cudagraph mode (orchestrator warns on that combo,
sub1s_spec.md §5).

Capture seam: prefers ``transformer._lvmo_blocks_forward`` (installed by
``caching/stepcache.py``) — a pure tensor->tensor function with the cache/step
Python branching kept outside it — over ``transformer._lvmo_compute_forward`` (the
whole-forward chaining seam, sub1s_spec.md §2) over plain ``transformer.forward``.
See ``docs/levers/stepcache_cudagraph.md`` for the full seam-selection argument and
why the ``_lvmo_compute_forward`` fallback only matters when no cacher is installed.

torch is imported inside functions only (plan §13.1): this module (and applying the
lever's config/registration/attribute wiring) never needs torch; only capture/replay
does, right at the point of use.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Callable, ClassVar

from ..config import CompilerConfig
from ..registry import register_lever
from ._common import warmup_components


@dataclass
class Cudagraph(CompilerConfig):
    lever_name: ClassVar[str] = "cudagraph"
    # torch.compile the repeated blocks first (regional, same mechanism as the
    # `compile` lever) so the graph CUDA-graph-captures is already kernel-fused;
    # None = capture the eager (uncompiled) blocks directly.
    inner_mode: str | None = "max-autotune"
    # warmup / warmup_runs inherited from CompilerConfig.


@register_lever(
    category="compiler",
    name="cudagraph",
    config_cls=Cudagraph,
    status="experimental",
    supported_torch=">=2.8",
)
def cudagraph_lever(pipe, cfg: Cudagraph, ctx):
    """Regionally compile (optional) + install lazy CUDA-graph capture/replay.

    **Experimental — validate output parity on H100 before trusting it.**
    Capturing over the vendored SageAttention2 kernel is unvalidated (the
    orchestrator emits a compatibility warning for ``sageattn2`` x ``cudagraph``,
    sub1s_spec.md §5); confirm parity specifically for that combination. The first
    real call after this lever runs is slow (capture happens lazily on it, not
    during ``apply`` — see :class:`_CudagraphSeam`), and v1 captures **one** graph
    per seam: it is only a net win for a fixed-shape deployment (static H/W, fixed
    batch, ``joint_attention_kwargs`` that don't vary call-to-call) — a later call
    with a different shape/dtype/non-tensor-kwarg combination falls back to the
    uncaptured callable for that call rather than capturing a second graph.

    Mutually exclusive with ``fora`` (its per-block Python branching cannot be
    stream-captured; enforced by the orchestrator, sub1s_spec.md §5) — pair this
    with ``step_cache`` instead, whose block seam has no such branching.
    """
    transformer = getattr(pipe, "transformer", None)
    if transformer is None:
        warnings.warn("cudagraph: pipe has no 'transformer'; skipping (no-op).", stacklevel=2)
        return pipe

    if cfg.inner_mode is not None:
        import torch  # lazy (plan §13.1)

        try:
            _compile_transformer_blocks(pipe, transformer, cfg.inner_mode, torch)
        except Exception as e:
            warnings.warn(
                f"cudagraph: inner_mode={cfg.inner_mode!r} regional compile failed "
                f"({type(e).__name__}: {e}); continuing with the eager blocks.",
                stacklevel=2,
            )
        # _compile_transformer_blocks may have replaced pipe.transformer wholesale
        # (full-module torch.compile fallback) — re-resolve before picking a seam.
        transformer = getattr(pipe, "transformer", None)

    if cfg.warmup:
        # >=3 runs: autotune/guards must be fully settled before capture, or the
        # captured graph bakes in a call that still triggers a recompile
        # (sub1s_spec.md §4F2).
        warmup_components(
            pipe, ["transformer"], ctx.config.resolve_example_inputs(),
            num_runs=max(cfg.warmup_runs, 3),
        )

    owner, attr, original = _resolve_seam(transformer)
    seam = _CudagraphSeam(original, name=attr)
    setattr(owner, attr, seam)
    pipe._lvmo_cudagraph = _CudagraphHandle(owner=owner, attr=attr, original=original, seam=seam)
    return pipe


def disable_cudagraph(pipe) -> None:
    """Restore the original (uncaptured) callable at whichever seam was captured.

    Parameters
    ----------
    pipe : Any
        The diffusers pipeline the ``cudagraph`` lever was applied to.
    """
    handle = getattr(pipe, "_lvmo_cudagraph", None)
    if handle is None:
        return
    setattr(handle.owner, handle.attr, handle.original)
    del pipe._lvmo_cudagraph


def _compile_transformer_blocks(pipe, transformer, mode: str, torch) -> None:
    """Regionally compile the transformer's repeated blocks (mirrors the
    ``compile`` lever's mechanism, ``compiler/compile.py::_compile_component`` —
    reused as a pattern, not imported, since that helper is tightly coupled to
    ``Compile``'s own config fields)."""
    if hasattr(transformer, "compile_repeated_blocks"):
        transformer.compile_repeated_blocks(mode=mode, fullgraph=True, dynamic=False)
    else:
        warnings.warn(
            "cudagraph: transformer has no compile_repeated_blocks(); falling back "
            "to whole-module torch.compile for inner_mode (regional compilation "
            "unavailable).",
            stacklevel=2,
        )
        pipe.transformer = torch.compile(transformer, mode=mode, fullgraph=True, dynamic=False)


def _resolve_seam(transformer):
    """Pick the best available capture seam (sub1s_spec.md §4F2, in preference
    order): the block-only seam ``step_cache`` installs, else the whole-forward
    chaining seam (sub1s_spec.md §2), else plain ``forward``.

    Returns
    -------
    (owner, attr, original) : tuple
        ``owner`` is always ``transformer`` here (all three seams are attributes
        of it), ``attr`` the attribute name captured, ``original`` the callable
        found there right now.
    """
    for attr in ("_lvmo_blocks_forward", "_lvmo_compute_forward"):
        if hasattr(transformer, attr):
            return transformer, attr, getattr(transformer, attr)
    return transformer, "forward", transformer.forward


# --------------------------------------------------------------------------- #
# Bookkeeping for disable_cudagraph()
# --------------------------------------------------------------------------- #
@dataclass
class _CudagraphHandle:
    owner: Any
    attr: str
    original: Callable
    seam: "_CudagraphSeam"


# --------------------------------------------------------------------------- #
# Lazy capture-and-replay wrapper
# --------------------------------------------------------------------------- #
class _CudagraphSeam:
    """Callable that lazily CUDA-graph-captures ``original`` on its first real
    (non-grad) call, then replays that graph on subsequent calls whose
    args/kwargs match the captured shapes/dtypes/constants.

    v1 captures exactly **one** graph per seam (sub1s_spec.md §4F2): a call whose
    tensor shapes/dtypes or non-tensor kwargs differ from the captured call falls
    back to ``original`` for *that call only* (warns once, keeps the graph for
    later matching calls); a capture-time failure (no CUDA, an op that can't be
    stream-captured, ...) falls back **permanently** — this lever must never break
    the pipe (plan §2).

    Parameters
    ----------
    original : Callable
        The callable this wraps (whatever was found at the chosen seam attribute).
    name : str
        The seam's attribute name, for warning messages.
    """

    def __init__(self, original: Callable, *, name: str) -> None:
        self._original = original
        self._name = name
        self._graph = None
        self._static_args: tuple = ()
        self._static_kwargs: dict = {}
        self._signature: Any = None
        self._output_spec: Any = None
        self._static_output: Any = None
        self._fallback = False
        self._warned: set = set()

    def __call__(self, *args, **kwargs):
        import torch

        if self._fallback or torch.is_grad_enabled():
            # Grad-enabled calls are never captured/replayed (a captured graph's
            # forward-only ops aren't meant to be autograd-traced); best-effort
            # safety net mirroring step_cache's own grad-enabled bypass.
            return self._original(*args, **kwargs)

        if self._graph is None:
            return self._capture(args, kwargs, torch)

        sig = _signature(args, kwargs, torch)
        if sig != self._signature:
            self._warn_once(
                "mismatch",
                f"cudagraph[{self._name}]: call shape/dtype/kwargs changed after "
                "capture; falling back to the uncaptured callable for calls that "
                "don't match the captured signature (v1 captures a single graph "
                "per seam — fixed-shape deployments only, sub1s_spec.md §4F2).",
            )
            return self._original(*args, **kwargs)

        return self._replay(args, kwargs, torch)

    def _capture(self, args, kwargs, torch):
        if not torch.cuda.is_available():
            self._warn_once(
                "no-cuda",
                f"cudagraph[{self._name}]: CUDA is not available; permanently "
                "falling back to the uncaptured callable.",
            )
            self._fallback = True
            return self._original(*args, **kwargs)
        try:
            static_args = tuple(_clone_value(a, torch) for a in args)
            static_kwargs = {k: _clone_value(v, torch) for k, v in kwargs.items()}
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                static_output = self._original(*static_args, **static_kwargs)

            self._graph = graph
            self._static_args = static_args
            self._static_kwargs = static_kwargs
            self._signature = _signature(args, kwargs, torch)
            self._output_spec = _classify_output(static_output, torch)
            self._static_output = static_output
            return _clone_output(static_output, self._output_spec)
        except Exception as e:
            self._warn_once(
                "capture-failed",
                f"cudagraph[{self._name}]: capture failed ({type(e).__name__}: {e}); "
                "permanently falling back to the uncaptured callable.",
            )
            self._fallback = True
            self._graph = None
            return self._original(*args, **kwargs)

    def _replay(self, args, kwargs, torch):
        for dst, src in zip(self._static_args, args):
            _copy_into(dst, src, torch)
        for key, dst in self._static_kwargs.items():
            _copy_into(dst, kwargs[key], torch)
        self._graph.replay()
        return _clone_output(self._static_output, self._output_spec)

    def _warn_once(self, key: str, message: str) -> None:
        if key not in self._warned:
            warnings.warn(message, stacklevel=3)
            self._warned.add(key)


# --------------------------------------------------------------------------- #
# Structure-preserving clone / copy / signature helpers.
#
# The three seams this lever can capture pass a small, fixed set of shapes:
# plain tensors, a 2-tuple of tensors (the RoPE `rotary` pair), and a dict/None
# non-tensor blob (`joint_attention_kwargs`) alongside plain constants
# (`return_dict`). These helpers handle exactly that (tensor / tuple / list /
# dict / opaque constant) recursively — deliberately not a general pytree
# implementation, since the seam signatures here are small and fixed.
# --------------------------------------------------------------------------- #
def _clone_value(value, torch):
    """Deep-clone tensors found in ``value`` (recursing into tuple/list); anything
    else (dict, None, bool, ...) is kept as-is and treated as a constant."""
    if isinstance(value, torch.Tensor):
        return value.clone()
    if isinstance(value, tuple):
        return tuple(_clone_value(v, torch) for v in value)
    if isinstance(value, list):
        return [_clone_value(v, torch) for v in value]
    return value


def _copy_into(dst, src, torch) -> None:
    """In-place ``copy_`` of ``src`` into the static buffer ``dst`` (mirrors
    ``_clone_value``'s structure). Non-tensor constants are skipped — the guard in
    ``_CudagraphSeam.__call__`` already verified ``src``'s signature matches what
    was captured, so it is (by construction) equal to what's already in ``dst``.
    """
    if isinstance(dst, torch.Tensor):
        dst.copy_(src)
    elif isinstance(dst, (tuple, list)):
        for d, s in zip(dst, src):
            _copy_into(d, s, torch)


def _signature(args, kwargs, torch):
    """A hashable-ish fingerprint of ``args``/``kwargs`` for guard-checking:
    tensors -> (shape, dtype, device); tuples/lists/dicts recurse; anything else
    compares by value (falling back to ``repr`` if unhashable)."""
    return (
        tuple(_sig_value(a, torch) for a in args),
        tuple(sorted((k, _sig_value(v, torch)) for k, v in kwargs.items())),
    )


def _sig_value(value, torch):
    if isinstance(value, torch.Tensor):
        return ("tensor", tuple(value.shape), str(value.dtype), str(value.device))
    if isinstance(value, (tuple, list)):
        return (type(value).__name__, tuple(_sig_value(v, torch) for v in value))
    if isinstance(value, dict):
        try:
            return ("dict", tuple(sorted((k, _sig_value(v, torch)) for k, v in value.items())))
        except TypeError:
            return ("dict", repr(sorted(value.items(), key=repr)))
    try:
        hash(value)
        return ("const", value)
    except TypeError:
        return ("const", repr(value))


def _classify_output(output, torch):
    """Classify the captured call's return value so replay can rebuild the same
    container type from fresh clones (sub1s_spec.md §4F2: "record the output
    STRUCTURE (single tensor / tuple / dataclass) and rebuild it with clone()s on
    replay")."""
    if isinstance(output, torch.Tensor):
        return ("tensor", None)
    if isinstance(output, tuple):
        return ("tuple", None)
    # diffusers ModelOutput (e.g. Transformer2DModelOutput) — dict-like/dataclass
    # container keyed by field name -> tensor; rebuild the same class on replay.
    if hasattr(output, "keys") and hasattr(output, "items"):
        return ("mapping", type(output))
    return ("opaque", None)


def _clone_output(output, spec):
    """Rebuild ``output``'s container from fresh ``clone()``s, per ``spec`` from
    :func:`_classify_output`. Called both right after capture (the first call's
    return value) and on every replay (the static output buffer(s) get overwritten
    in place by ``graph.replay()``, so the caller must get a clone, never the
    live static tensor)."""
    kind, cls = spec
    if kind == "tensor":
        return output.clone()
    if kind == "tuple":
        return tuple(v.clone() if hasattr(v, "clone") else v for v in output)
    if kind == "mapping":
        return cls(**{k: (v.clone() if hasattr(v, "clone") else v) for k, v in output.items()})
    return output
