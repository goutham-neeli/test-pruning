"""Tests for the ``cacher/step_cache`` + ``compiler/cudagraph`` lever pair
(sub1s_spec.md §4.F). GPU-free, model-free (style of ``tests/test_smoke.py``): pure
Python fakes, no torch import, no CUDA, no diffusers.

Covers: both levers are registered; ``OptimizationConfig`` round-trips
``StepCache`` (caching slot) + ``Cudagraph`` (compile slot); step_cache's schedule
math is byte-identical to FoRA's; the apply-time transformer-class-name guard
(wrong class -> warn + no wrap); and the ``fora`` x ``step_cache`` /
``fora`` x ``cudagraph`` incompatibilities raise through the Orchestrator, exactly
like ``test_smoke.py::test_incompatible_combo_errors``.

Nothing here calls a wrapped ``forward`` / seam callable, so no path ever imports
torch (each lever module only imports it lazily, deep inside functions that are
never invoked by these tests).
"""

from __future__ import annotations

import pytest

import lvm_optimizer as lvmo
from lvm_optimizer.caching.stepcache import StepCacheHelper, apply_step_cache, disable_step_cache


# --------------------------------------------------------------------------- #
# Fakes
# --------------------------------------------------------------------------- #
class FakePipe:
    """Mirrors test_smoke.py's FakePipe: enough surface for the orchestrator's
    compatibility check (which never touches these attributes) to run."""

    def __init__(self):
        self.transformer = object()
        self.scheduler = object()

    def __call__(self, *a, **k):
        class R:
            images = ["img"]

        return R()


class _WrongTransformer:
    """Any class whose name isn't 'Flux2Transformer2DModel'."""

    def __init__(self):
        self.forward = lambda *a, **k: "orig"


class FakePipeWrongTransformer:
    def __init__(self):
        self.transformer = _WrongTransformer()
        self.scheduler = object()


class FakeScheduler:
    """Enough of a diffusers scheduler for the set_timesteps reset hook: a plain
    ``set_timesteps(n)`` that records ``timesteps`` (pure Python, no torch)."""

    def __init__(self):
        self.timesteps = []

    def set_timesteps(self, n):
        self.timesteps = list(range(n))


class FakePipeForStepCache:
    def __init__(self, transformer, scheduler):
        self.transformer = transformer
        self.scheduler = scheduler


class _FakePipeForHelper:
    """Just enough for StepCacheHelper.__init__ (reads pipe.transformer only)."""

    def __init__(self):
        self.transformer = object()


def _make_flux2_fake():
    """A class literally named 'Flux2Transformer2DModel' (the apply-time guard
    checks the class name string, sub1s_spec.md §4F1), with a plain ``forward``
    so we can tell whether it got replaced."""
    Flux2Fake = type("Flux2Transformer2DModel", (), {"forward": lambda self, *a, **k: "orig"})
    return Flux2Fake()


# --------------------------------------------------------------------------- #
# Registration
# --------------------------------------------------------------------------- #
def test_step_cache_and_cudagraph_registered():
    levers = lvmo.available_levers()
    assert "step_cache" in levers.get("cacher", [])
    assert "cudagraph" in levers.get("compiler", [])


def test_lever_metadata_matches_spec():
    sc = lvmo.get_lever("cacher", "step_cache")
    assert sc.config_cls is lvmo.StepCache
    assert sc.status == "experimental"
    assert sc.supported_torch == ">=2.8"

    cg = lvmo.get_lever("compiler", "cudagraph")
    assert cg.config_cls is lvmo.Cudagraph
    assert cg.status == "experimental"
    assert cg.supported_torch == ">=2.8"


# --------------------------------------------------------------------------- #
# Config defaults
# --------------------------------------------------------------------------- #
def test_step_cache_config_defaults():
    cfg = lvmo.StepCache()
    assert cfg.cache_interval == 3          # inherited from CacherConfig
    assert cfg.start_step == 0              # inherited from CacherConfig
    assert cfg.end_step is None             # inherited, unused (parity with FoRA)
    assert cfg.backbone_calls_per_step == 2  # step_cache's override
    assert cfg.enabled is True
    assert cfg.category == "cacher"
    assert cfg.lever_name == "step_cache"


def test_cudagraph_config_defaults():
    cfg = lvmo.Cudagraph()
    assert cfg.inner_mode == "max-autotune"
    assert cfg.warmup is True               # inherited from CompilerConfig
    assert cfg.warmup_runs == 2             # inherited from CompilerConfig
    assert cfg.category == "compiler"
    assert cfg.lever_name == "cudagraph"


# --------------------------------------------------------------------------- #
# Config round-trip: StepCache in the caching slot, Cudagraph in the compile slot.
# --------------------------------------------------------------------------- #
def test_config_round_trips_stepcache_and_cudagraph(tmp_path):
    cfg = lvmo.OptimizationConfig(
        caching=lvmo.StepCache(cache_interval=2, start_step=4),
        compile=lvmo.Cudagraph(inner_mode=None, warmup=False),
    )
    path = tmp_path / "cfg.json"
    cfg.save(str(path))
    reloaded = lvmo.OptimizationConfig.load(str(path))

    assert reloaded.to_dict() == cfg.to_dict()
    assert isinstance(reloaded.caching, lvmo.StepCache)
    assert isinstance(reloaded.compile, lvmo.Cudagraph)
    assert reloaded.caching.cache_interval == 2
    assert reloaded.caching.start_step == 4
    assert reloaded.compile.inner_mode is None


def test_cudagraph_is_terminal_and_after_step_cache():
    cfg = lvmo.OptimizationConfig(caching=lvmo.StepCache(), compile=lvmo.Cudagraph())
    order = [lv.lever_name for lv in cfg.active_levers()]
    assert order.index("cudagraph") == len(order) - 1
    assert order.index("step_cache") < order.index("cudagraph")


# --------------------------------------------------------------------------- #
# step_cache schedule math: byte-identical to fora.CacheHelper.get_cache_schedule
# (sub1s_spec.md §4F1 / §7 validation order: "+step_cache (vs fora: same output)").
# --------------------------------------------------------------------------- #
def test_get_cache_schedule_matches_fora_semantics():
    helper = StepCacheHelper(_FakePipeForHelper(), interval=3, start_step=2, backbone_calls_per_step=2)
    assert helper.get_cache_schedule(10) == [1, 1, 1, 0, 0, 1, 0, 0, 1, 0]
    assert helper.get_cache_schedule(3) == [1, 1, 1]


def test_get_cache_schedule_start_step_zero_still_computes_step_zero():
    # start_step=0 -> the prefix is empty, but range(0, num_steps, interval) always
    # includes 0, so step 0 is always a compute step regardless of start_step.
    helper = StepCacheHelper(_FakePipeForHelper(), interval=4, start_step=0, backbone_calls_per_step=2)
    schedule = helper.get_cache_schedule(9)
    assert schedule[0] == 1
    assert schedule == [1, 0, 0, 0, 1, 0, 0, 0, 1]


# --------------------------------------------------------------------------- #
# Apply-time class-name guard.
# --------------------------------------------------------------------------- #
def test_step_cache_guards_wrong_transformer_class():
    lever = lvmo.get_lever("cacher", "step_cache")
    pipe = FakePipeWrongTransformer()
    with pytest.warns(UserWarning, match="Flux2Transformer2DModel"):
        result = lever.apply(pipe, lvmo.StepCache(), ctx=None)

    assert result is pipe
    assert not hasattr(pipe, "step_cache_helper")
    assert not hasattr(pipe.transformer, "_lvmo_blocks_forward")
    assert not hasattr(pipe.transformer, "_lvmo_compute_forward")


def test_step_cache_guards_missing_transformer_attribute():
    class NoTransformerPipe:
        pass

    lever = lvmo.get_lever("cacher", "step_cache")
    pipe = NoTransformerPipe()
    with pytest.warns(UserWarning, match="no 'transformer'"):
        result = lever.apply(pipe, lvmo.StepCache(), ctx=None)
    assert result is pipe
    assert not hasattr(pipe, "step_cache_helper")


# --------------------------------------------------------------------------- #
# Happy-path wiring: a correctly-named fake transformer gets wrapped, the
# scheduler reset hook rebuilds the schedule, and disable() restores everything —
# all without ever calling the wrapped forward (so torch is never imported).
# --------------------------------------------------------------------------- #
def test_apply_step_cache_wraps_matching_transformer_without_touching_torch():
    transformer = _make_flux2_fake()
    original_forward = transformer.forward
    scheduler = FakeScheduler()
    pipe = FakePipeForStepCache(transformer, scheduler)

    helper = apply_step_cache(pipe, interval=3, start_step=1, backbone_calls_per_step=2)

    assert pipe.step_cache_helper is helper
    assert hasattr(transformer, "_lvmo_blocks_forward")
    assert hasattr(transformer, "_lvmo_compute_forward")
    assert transformer.forward is not original_forward

    # The set_timesteps reset hook rebuilds the schedule purely in Python.
    scheduler.set_timesteps(6)
    assert scheduler.timesteps == [0, 1, 2, 3, 4, 5]
    assert helper.cache_schedule == helper.get_cache_schedule(6)
    assert helper.step == 0

    disable_step_cache(pipe)
    assert not hasattr(pipe, "step_cache_helper")
    # `==`, not `is`: a bound method is a fresh wrapper object on every attribute
    # access (`a.m is a.m` is False in CPython), so identity isn't the right check
    # here — bound-method equality (same __self__ and __func__) is.
    assert transformer.forward == original_forward
    assert not hasattr(transformer, "_lvmo_blocks_forward")
    assert not hasattr(transformer, "_lvmo_compute_forward")


# --------------------------------------------------------------------------- #
# Incompatibility: fora x step_cache / fora x cudagraph both raise through the
# Orchestrator before any lever's apply() runs (mirrors
# test_smoke.py::test_incompatible_combo_errors).
# --------------------------------------------------------------------------- #
def test_fora_step_cache_combo_raises_via_orchestrator():
    with pytest.raises(Exception):
        lvmo.Optimizer(
            lvmo.OptimizationConfig(caching=lvmo.Fora(), extras=[lvmo.StepCache()])
        ).apply(FakePipe())


def test_fora_cudagraph_combo_raises_via_orchestrator():
    with pytest.raises(Exception):
        lvmo.Optimizer(
            lvmo.OptimizationConfig(caching=lvmo.Fora(), compile=lvmo.Cudagraph())
        ).apply(FakePipe())
