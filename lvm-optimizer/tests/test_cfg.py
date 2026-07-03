"""Tests for cacher/cfg_cache + pipeline/batched_cfg (sub1s_spec.md §4.B). GPU-free,
model-free — style of ``tests/test_smoke.py``: registration, config round-trip, and
behavior wired up against fake pipes/components (no torch, no diffusers, no real
weights).
"""

from __future__ import annotations

import pytest

import lvm_optimizer as lvmo
from lvm_optimizer.caching.cfgcache import (
    CfgCacheHelper,
    apply_cfg_cache,
    disable_cfg_cache,
    reset_cfg_cache,
)
from lvm_optimizer.pipeline.batched_cfg import apply_batched_cfg, disable_batched_cfg


# --------------------------------------------------------------------------- #
# Fakes: cfg_cache (wraps transformer.forward + scheduler.set_timesteps)
# --------------------------------------------------------------------------- #
class FakeTransformer:
    """Duck-typed Flux2 transformer: ``forward`` returns a fresh sentinel object
    (identity-comparable, no ``__eq__`` override) on every real call, and counts
    how many times it was actually invoked (i.e. NOT skipped by the cache)."""

    def __init__(self):
        self.call_count = 0

    def forward(self, *args, **kwargs):
        self.call_count += 1
        return object()


class FakeScheduler:
    """Stand-in for a FlowMatch-Euler-style scheduler: ``set_timesteps`` populates
    ``timesteps`` with one entry per inference step, called exactly once per
    generation (the reliable per-generation reset hook)."""

    def __init__(self):
        self.timesteps = []

    def set_timesteps(self, num_inference_steps, *args, **kwargs):
        self.timesteps = list(range(num_inference_steps))


class FakePipe:
    def __init__(self):
        self.transformer = FakeTransformer()
        self.scheduler = FakeScheduler()


# --------------------------------------------------------------------------- #
# Fakes: batched_cfg (class-swap on a Flux2Klein-shaped pipe)
# --------------------------------------------------------------------------- #
class FakeFlux2KleinPipeline:
    """Class name contains ``Flux2Klein`` -> passes the apply-time guard directly."""

    def __init__(self):
        self.transformer = object()
        self.scheduler = object()
        self.call_log = []

    @property
    def do_classifier_free_guidance(self):
        return True

    def __call__(self, *args, **kwargs):
        self.call_log.append((args, kwargs))
        return "orig-call-result"


class DuckTypedPipe:
    """No 'Flux2Klein' in the class name, but exposes the expected attributes ->
    passes the apply-time guard via duck-typing."""

    def __init__(self):
        self.transformer = object()
        self.scheduler = object()

    @property
    def do_classifier_free_guidance(self):
        return True

    def __call__(self, *args, **kwargs):
        return "orig-result"


class UnrelatedPipe:
    """Neither name nor attributes match -> guard must reject it."""

    def __call__(self, *args, **kwargs):
        return "unrelated"


# --------------------------------------------------------------------------- #
# Registration
# --------------------------------------------------------------------------- #
def test_cfg_cache_is_registered():
    assert "cfg_cache" in lvmo.available_levers().get("cacher", [])


def test_batched_cfg_is_registered():
    assert "batched_cfg" in lvmo.available_levers().get("pipeline", [])


def test_cfg_cache_lever_metadata():
    lever = lvmo.get_lever("cacher", "cfg_cache")
    assert lever.config_cls is lvmo.CfgCache
    assert lever.status == "experimental"
    assert lever.supported_torch == ">=2.8"


def test_batched_cfg_lever_metadata():
    lever = lvmo.get_lever("pipeline", "batched_cfg")
    assert lever.config_cls is lvmo.BatchedCfg
    assert lever.status == "experimental"
    assert lever.supported_torch == ">=2.8"


# --------------------------------------------------------------------------- #
# Config defaults + round-trip
# --------------------------------------------------------------------------- #
def test_cfg_cache_config_defaults():
    cfg = lvmo.CfgCache()
    assert cfg.category == "cacher"
    assert cfg.lever_name == "cfg_cache"
    assert cfg.backbone_calls_per_step == 2   # overridden default (separate-call CFG)
    assert cfg.uncond_call_index == 1
    assert cfg.cache_interval == 3            # inherited from CacherConfig
    assert cfg.start_step == 0
    assert cfg.end_step is None


def test_batched_cfg_config_defaults():
    cfg = lvmo.BatchedCfg()
    assert cfg.category == "pipeline"
    assert cfg.lever_name == "batched_cfg"


def test_cfg_cache_config_round_trips_via_optimization_config(tmp_path):
    cfg = lvmo.OptimizationConfig(extras=[lvmo.CfgCache()])
    path = tmp_path / "cfg.json"
    cfg.save(str(path))
    reloaded = lvmo.OptimizationConfig.load(str(path))
    assert reloaded.to_dict() == cfg.to_dict()
    assert isinstance(reloaded.extras[0], lvmo.CfgCache)
    assert reloaded.extras[0].cache_interval == 3
    assert reloaded.extras[0].backbone_calls_per_step == 2
    assert reloaded.extras[0].uncond_call_index == 1


def test_cfg_cache_config_round_trips_with_overrides(tmp_path):
    cfg = lvmo.OptimizationConfig(
        extras=[lvmo.CfgCache(cache_interval=2, start_step=4, end_step=48)]
    )
    d = cfg.to_dict()
    reloaded = lvmo.OptimizationConfig.from_dict(d)
    assert reloaded.to_dict() == d
    assert reloaded.extras[0].cache_interval == 2
    assert reloaded.extras[0].start_step == 4
    assert reloaded.extras[0].end_step == 48


def test_batched_cfg_config_round_trips_via_optimization_config(tmp_path):
    cfg = lvmo.OptimizationConfig(extras=[lvmo.BatchedCfg()])
    path = tmp_path / "cfg.json"
    cfg.save(str(path))
    reloaded = lvmo.OptimizationConfig.load(str(path))
    assert reloaded.to_dict() == cfg.to_dict()
    assert isinstance(reloaded.extras[0], lvmo.BatchedCfg)


def test_both_cfg_levers_coexist_as_extras():
    cfg = lvmo.OptimizationConfig(extras=[lvmo.CfgCache(), lvmo.BatchedCfg()])
    d = cfg.to_dict()
    reloaded = lvmo.OptimizationConfig.from_dict(d)
    assert reloaded.to_dict() == d
    assert {e.lever_name for e in reloaded.extras} == {"cfg_cache", "batched_cfg"}


def test_pipeline_category_runs_before_cacher():
    # category order: pipeline=1 < cacher=3 (config.py _CATEGORY_ORDER) -- batched_cfg
    # must be applied before any cacher lever regardless of extras ordering.
    cfg = lvmo.OptimizationConfig(extras=[lvmo.CfgCache(), lvmo.BatchedCfg()])
    order = [(lv.category, lv.lever_name) for lv in cfg.active_levers()]
    assert order.index(("pipeline", "batched_cfg")) < order.index(("cacher", "cfg_cache"))


# --------------------------------------------------------------------------- #
# cfg_cache behavior: cond always computes, uncond follows the refresh schedule
# --------------------------------------------------------------------------- #
def test_uncond_skipped_on_reuse_steps_cond_never_skipped():
    pipe = FakePipe()
    apply_cfg_cache(pipe, interval=2, start_step=0, backbone_calls_per_step=2, uncond_call_index=1)
    pipe.scheduler.set_timesteps(4)

    rounds = []
    for _step in range(4):
        cond = pipe.transformer.forward()
        uncond = pipe.transformer.forward()
        rounds.append((cond, uncond))

    # Cond is never cached: every call produces a fresh, distinct sentinel.
    conds = [c for c, _ in rounds]
    assert len(set(id(c) for c in conds)) == 4

    # Uncond refreshes at steps 0, 2 (step % interval == 0) and reuses at 1, 3.
    assert rounds[1][1] is rounds[0][1]
    assert rounds[3][1] is rounds[2][1]
    assert rounds[0][1] is not rounds[2][1]

    # Real forward() calls: 4 cond (always) + 2 uncond (only the refresh steps).
    assert pipe.transformer.call_count == 6


def test_should_refresh_start_step_prefix_always_true():
    pipe = FakePipe()
    helper = apply_cfg_cache(pipe, interval=10, start_step=3, backbone_calls_per_step=2)
    pipe.scheduler.set_timesteps(5)
    assert [helper.should_refresh(s) for s in range(5)] == [True, True, True, False, False]


def test_should_refresh_end_step_forces_tail():
    pipe = FakePipe()
    helper = apply_cfg_cache(pipe, interval=10, start_step=0, end_step=3, backbone_calls_per_step=1)
    pipe.scheduler.set_timesteps(5)
    assert [helper.should_refresh(s) for s in range(5)] == [True, False, False, True, True]


def test_uncond_call_index_zero_flips_which_branch_is_cached():
    # If uncond were called first (index 0), cond (index 1) must be the one that
    # always computes, and index-0 calls follow the refresh schedule instead.
    pipe = FakePipe()
    apply_cfg_cache(pipe, interval=2, start_step=0, backbone_calls_per_step=2, uncond_call_index=0)
    pipe.scheduler.set_timesteps(4)

    rounds = []
    for _step in range(4):
        first = pipe.transformer.forward()   # parity 0 -> now the "uncond" slot
        second = pipe.transformer.forward()  # parity 1 -> always computes
        rounds.append((first, second))

    assert rounds[1][0] is rounds[0][0]   # parity-0 slot reused at step 1
    assert rounds[3][0] is rounds[2][0]   # and at step 3
    seconds = [s for _, s in rounds]
    assert len(set(id(s) for s in seconds)) == 4  # parity-1 slot never cached


# --------------------------------------------------------------------------- #
# Reset on set_timesteps (new generation)
# --------------------------------------------------------------------------- #
def test_reset_on_set_timesteps():
    pipe = FakePipe()
    apply_cfg_cache(pipe, interval=2, start_step=0, backbone_calls_per_step=2)
    pipe.scheduler.set_timesteps(6)

    pipe.transformer.forward()  # step 0, parity 0 (cond, compute)
    pipe.transformer.forward()  # step 0, parity 1 (uncond, compute) -> step -> 1
    pipe.transformer.forward()  # step 1, parity 0 (cond, compute)

    helper = pipe.cfg_cache_helper
    assert helper.step == 1
    assert helper._call_count == 1
    assert helper._uncond_cache is not None

    # A new generation starts -> set_timesteps must reset counters/cache.
    pipe.scheduler.set_timesteps(8)
    assert helper.step == 0
    assert helper._call_count == 0
    assert helper._uncond_cache is None


def test_manual_reset_helper():
    pipe = FakePipe()
    apply_cfg_cache(pipe, interval=2, start_step=0, backbone_calls_per_step=1)
    pipe.scheduler.set_timesteps(4)
    pipe.transformer.forward()
    pipe.transformer.forward()
    helper = pipe.cfg_cache_helper
    assert helper.step == 2
    reset_cfg_cache(pipe)
    assert helper.step == 0
    assert helper._call_count == 0
    assert helper._uncond_cache is None


# --------------------------------------------------------------------------- #
# disable restores the original forward + chaining state
# --------------------------------------------------------------------------- #
def test_disable_restores_original_forward():
    pipe = FakePipe()
    orig_forward = pipe.transformer.forward
    apply_cfg_cache(pipe, interval=2, start_step=0)
    assert pipe.transformer.forward != orig_forward
    assert pipe.transformer._lvmo_compute_forward == orig_forward

    disable_cfg_cache(pipe)
    assert pipe.transformer.forward == orig_forward
    assert not hasattr(pipe, "cfg_cache_helper")
    assert not hasattr(pipe.transformer, "_lvmo_compute_forward")


def test_disable_does_not_clobber_preexisting_compute_forward():
    # If another lever already installed `_lvmo_compute_forward` before cfg_cache
    # was applied, cfg_cache must not delete it on disable (chaining contract:
    # only the lever that created it owns cleanup).
    pipe = FakePipe()
    sentinel_compute = pipe.transformer.forward
    pipe.transformer._lvmo_compute_forward = sentinel_compute

    apply_cfg_cache(pipe, interval=2, start_step=0)
    disable_cfg_cache(pipe)
    assert pipe.transformer._lvmo_compute_forward == sentinel_compute


# --------------------------------------------------------------------------- #
# Lever fn wires cfg -> CfgCacheHelper end to end
# --------------------------------------------------------------------------- #
def test_cfg_cache_lever_fn_applies_via_config():
    pipe = FakePipe()
    cfg = lvmo.CfgCache(cache_interval=2, start_step=0, backbone_calls_per_step=2)
    result = lvmo.get_lever("cacher", "cfg_cache").apply(pipe, cfg, ctx=None)
    assert result is pipe
    helper = pipe.cfg_cache_helper
    assert isinstance(helper, CfgCacheHelper)
    assert helper.interval == 2
    assert helper.backbone_calls_per_step == 2
    assert helper.uncond_call_index == 1


# --------------------------------------------------------------------------- #
# batched_cfg: class-swap mechanism
# --------------------------------------------------------------------------- #
def test_apply_batched_cfg_swaps_class_by_name_match():
    pipe = FakeFlux2KleinPipeline()
    orig_cls = type(pipe)
    result = apply_batched_cfg(pipe)
    assert result is pipe
    assert type(pipe) is not orig_cls
    assert type(pipe).__name__ == f"Batched{orig_cls.__name__}"
    assert type(pipe).__bases__ == (orig_cls,)
    assert pipe._lvmo_orig_class is orig_cls


def test_apply_batched_cfg_accepts_duck_typed_pipe():
    pipe = DuckTypedPipe()
    result = apply_batched_cfg(pipe)
    assert result is pipe
    assert hasattr(pipe, "_lvmo_orig_class")
    assert pipe._lvmo_orig_class is DuckTypedPipe


def test_apply_batched_cfg_is_idempotent():
    pipe = FakeFlux2KleinPipeline()
    apply_batched_cfg(pipe)
    cls_after_first = type(pipe)
    orig_cls = pipe._lvmo_orig_class

    apply_batched_cfg(pipe)  # second call must be a no-op, not double-wrap
    assert type(pipe) is cls_after_first
    assert pipe._lvmo_orig_class is orig_cls


def test_apply_batched_cfg_noops_on_unrelated_pipe():
    pipe = UnrelatedPipe()
    with pytest.warns(UserWarning, match="does not look like a Flux2KleinPipeline"):
        result = apply_batched_cfg(pipe)
    assert result is pipe
    assert type(pipe) is UnrelatedPipe
    assert not hasattr(pipe, "_lvmo_orig_class")


def test_disable_batched_cfg_restores_original_class():
    pipe = FakeFlux2KleinPipeline()
    orig_cls = type(pipe)
    apply_batched_cfg(pipe)
    assert type(pipe) is not orig_cls

    disable_batched_cfg(pipe)
    assert type(pipe) is orig_cls
    assert not hasattr(pipe, "_lvmo_orig_class")


def test_disable_batched_cfg_noops_when_never_applied():
    pipe = FakeFlux2KleinPipeline()
    disable_batched_cfg(pipe)  # must not raise
    assert type(pipe) is FakeFlux2KleinPipeline


def test_batched_cfg_lever_fn_applies_via_config():
    pipe = FakeFlux2KleinPipeline()
    cfg = lvmo.BatchedCfg()
    result = lvmo.get_lever("pipeline", "batched_cfg").apply(pipe, cfg, ctx=None)
    assert result is pipe
    assert hasattr(pipe, "_lvmo_orig_class")
    assert type(pipe).__name__ == "BatchedFakeFlux2KleinPipeline"
