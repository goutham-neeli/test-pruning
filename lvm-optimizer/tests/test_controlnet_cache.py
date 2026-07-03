"""Tests for cacher/controlnet_cache (sub1s_spec.md §4.C). GPU-free, model-free —
style of ``tests/test_smoke.py``: registration, config round-trip, and behavior
wired up against fake pipes/components (no torch, no diffusers, no real weights).
"""

from __future__ import annotations

import pytest

import lvm_optimizer as lvmo
from lvm_optimizer.caching.controlnet import (
    ControlNetCacheHelper,
    apply_controlnet_cache,
    disable_controlnet_cache,
    reset_controlnet_cache,
)


# --------------------------------------------------------------------------- #
# Fakes
# --------------------------------------------------------------------------- #
class FakeControlNet:
    """Duck-typed Flux ControlNet: ``forward`` returns a fresh sentinel object
    (identity-comparable, no ``__eq__`` override) on every real call, and counts
    how many times it was actually invoked (i.e. NOT skipped by the cache)."""

    def __init__(self):
        self.call_count = 0

    def forward(self, *args, **kwargs):
        self.call_count += 1
        return object()


class FakeMultiControlNet:
    """Stand-in for diffusers' ``FluxMultiControlNetModel``: exposes ``.nets``."""

    def __init__(self, n=2):
        self.nets = [FakeControlNet() for _ in range(n)]


class FakeScheduler:
    """Stand-in for a FlowMatch-Euler-style scheduler: ``set_timesteps`` populates
    ``timesteps`` with one entry per inference step, called exactly once per
    generation (the reliable per-generation reset hook)."""

    def __init__(self):
        self.timesteps = []

    def set_timesteps(self, num_inference_steps, *args, **kwargs):
        self.timesteps = list(range(num_inference_steps))


class FakePipe:
    def __init__(self, controlnet=None):
        self.controlnet = FakeControlNet() if controlnet is None else controlnet
        self.scheduler = FakeScheduler()


class FakePipeNoControlnetAttr:
    """No ``controlnet`` attribute whatsoever (a base, non-ControlNet pipeline)."""

    def __init__(self):
        self.scheduler = FakeScheduler()


# --------------------------------------------------------------------------- #
# Registration
# --------------------------------------------------------------------------- #
def test_controlnet_cache_is_registered():
    assert "controlnet_cache" in lvmo.available_levers().get("cacher", [])


def test_controlnet_cache_lever_metadata():
    lever = lvmo.get_lever("cacher", "controlnet_cache")
    assert lever.config_cls is lvmo.ControlNetCache
    assert lever.status == "experimental"
    assert lever.supported_torch == ">=2.8"


# --------------------------------------------------------------------------- #
# Config defaults + round-trip
# --------------------------------------------------------------------------- #
def test_config_defaults():
    cfg = lvmo.ControlNetCache()
    assert cfg.category == "cacher"
    assert cfg.lever_name == "controlnet_cache"
    assert cfg.backbone_calls_per_step == 2   # overridden default (separate-call CFG)
    assert cfg.cache_interval == 3            # inherited from CacherConfig
    assert cfg.start_step == 0
    assert cfg.end_step is None


def test_config_round_trips_via_optimization_config(tmp_path):
    cfg = lvmo.OptimizationConfig(
        extras=[lvmo.ControlNetCache(cache_interval=2, start_step=4)]
    )
    path = tmp_path / "cfg.json"
    cfg.save(str(path))
    reloaded = lvmo.OptimizationConfig.load(str(path))
    assert reloaded.to_dict() == cfg.to_dict()
    assert isinstance(reloaded.extras[0], lvmo.ControlNetCache)
    assert reloaded.extras[0].cache_interval == 2
    assert reloaded.extras[0].start_step == 4
    assert reloaded.extras[0].backbone_calls_per_step == 2


# --------------------------------------------------------------------------- #
# Behavior: single ControlNet — compute on schedule, reuse otherwise
# --------------------------------------------------------------------------- #
def test_computed_on_schedule_steps_reused_otherwise():
    pipe = FakePipe()
    apply_controlnet_cache(pipe, interval=2, start_step=0, backbone_calls_per_step=2)
    pipe.scheduler.set_timesteps(6)  # schedule = [1,0,1,0,1,0]

    rounds = []
    for _step in range(6):
        cond = pipe.controlnet.forward()
        uncond = pipe.controlnet.forward()
        rounds.append((cond, uncond))

    # Compute steps 0, 2, 4 each produce a fresh (distinct) pair.
    assert rounds[0][0] is not rounds[2][0]
    assert rounds[2][0] is not rounds[4][0]
    # cond and uncond are always distinct from each other (separate parity caches).
    for cond, uncond in rounds:
        assert cond is not uncond
    # Reuse steps 1, 3, 5 return exactly the preceding compute step's objects.
    assert rounds[1] == rounds[0]
    assert rounds[3] == rounds[2]
    assert rounds[5] == rounds[4]
    # Only the 3 compute steps actually called through (2 parities each = 6 calls).
    assert pipe.controlnet.call_count == 6


def test_end_step_forces_recompute_tail():
    pipe = FakePipe()
    apply_controlnet_cache(pipe, interval=5, start_step=0, end_step=3, backbone_calls_per_step=1)
    pipe.scheduler.set_timesteps(5)
    helper = pipe.controlnet_cache_helper
    assert helper.cache_schedule == [1, 0, 0, 1, 1]


def test_start_step_prefix_always_computes():
    pipe = FakePipe()
    apply_controlnet_cache(pipe, interval=10, start_step=3, backbone_calls_per_step=1)
    pipe.scheduler.set_timesteps(6)
    helper = pipe.controlnet_cache_helper
    # steps 0,1,2 (the start_step prefix) always compute; interval=10 keeps 3..5 stale
    # except index 3 itself (loop starts the interval scan at start_step).
    assert helper.cache_schedule == [1, 1, 1, 1, 0, 0]


# --------------------------------------------------------------------------- #
# Reset on set_timesteps (new generation)
# --------------------------------------------------------------------------- #
def test_reset_on_set_timesteps():
    pipe = FakePipe()
    apply_controlnet_cache(pipe, interval=2, start_step=0, backbone_calls_per_step=2)
    pipe.scheduler.set_timesteps(6)

    pipe.controlnet.forward()  # step 0, parity 0 (compute)
    pipe.controlnet.forward()  # step 0, parity 1 (compute) -> step advances to 1
    pipe.controlnet.forward()  # step 1, parity 0 (reuse)

    helper = pipe.controlnet_cache_helper
    assert helper._step[0] == 1
    assert helper._call_count[0] == 1
    assert helper._cache[0]  # populated

    # A new generation starts -> set_timesteps must reset counters/caches and
    # rebuild the schedule for the new step count.
    pipe.scheduler.set_timesteps(8)
    assert helper._step[0] == 0
    assert helper._call_count[0] == 0
    assert helper._cache[0] == {}
    assert helper.cache_schedule == helper.get_cache_schedule(8)


def test_manual_reset_helper():
    pipe = FakePipe()
    apply_controlnet_cache(pipe, interval=2, start_step=0, backbone_calls_per_step=1)
    pipe.scheduler.set_timesteps(4)
    pipe.controlnet.forward()
    pipe.controlnet.forward()
    helper = pipe.controlnet_cache_helper
    assert helper._step[0] == 2
    reset_controlnet_cache(pipe)
    assert helper._step[0] == 0
    assert helper._call_count[0] == 0
    assert helper._cache[0] == {}


# --------------------------------------------------------------------------- #
# disable restores the original forward
# --------------------------------------------------------------------------- #
def test_disable_restores_original_forward():
    pipe = FakePipe()
    orig_forward = pipe.controlnet.forward
    apply_controlnet_cache(pipe, interval=2, start_step=0)
    assert pipe.controlnet.forward != orig_forward

    disable_controlnet_cache(pipe)
    assert pipe.controlnet.forward == orig_forward
    assert not hasattr(pipe, "controlnet_cache_helper")


# --------------------------------------------------------------------------- #
# Missing controlnet -> warn + no-op
# --------------------------------------------------------------------------- #
def test_missing_controlnet_attr_noops_with_warning():
    pipe = FakePipeNoControlnetAttr()
    with pytest.warns(UserWarning, match="no `controlnet`"):
        result = apply_controlnet_cache(pipe)
    assert result is None
    assert not hasattr(pipe, "controlnet_cache_helper")


def test_controlnet_none_noops_with_warning():
    pipe = FakePipe()
    pipe.controlnet = None
    with pytest.warns(UserWarning, match="no `controlnet`"):
        result = apply_controlnet_cache(pipe)
    assert result is None
    assert not hasattr(pipe, "controlnet_cache_helper")


def test_lever_fn_noops_via_registry_when_controlnet_missing():
    pipe = FakePipeNoControlnetAttr()
    cfg = lvmo.ControlNetCache()
    with pytest.warns(UserWarning, match="no `controlnet`"):
        result = lvmo.get_lever("cacher", "controlnet_cache").apply(pipe, cfg, ctx=None)
    assert result is pipe
    assert not hasattr(pipe, "controlnet_cache_helper")


# --------------------------------------------------------------------------- #
# Lever fn wires cfg -> ControlNetCacheHelper end to end
# --------------------------------------------------------------------------- #
def test_lever_fn_applies_via_config():
    pipe = FakePipe()
    cfg = lvmo.ControlNetCache(cache_interval=2, start_step=0, backbone_calls_per_step=2)
    result = lvmo.get_lever("cacher", "controlnet_cache").apply(pipe, cfg, ctx=None)
    assert result is pipe
    helper = pipe.controlnet_cache_helper
    assert isinstance(helper, ControlNetCacheHelper)
    assert helper.interval == 2
    assert helper.backbone_calls_per_step == 2


# --------------------------------------------------------------------------- #
# Multi-ControlNet handling: each net wrapped independently
# --------------------------------------------------------------------------- #
def test_multi_controlnet_nets_attribute_wraps_each_net_independently():
    multi = FakeMultiControlNet(n=2)
    pipe = FakePipe(controlnet=multi)
    apply_controlnet_cache(pipe, interval=2, start_step=0, backbone_calls_per_step=2)
    pipe.scheduler.set_timesteps(4)  # schedule = [1,0,1,0]

    for _step in range(4):
        for _parity in range(2):
            for net in multi.nets:
                net.forward()

    # Each net follows the same schedule in lockstep (called once per transformer
    # forward regardless of how many nets exist): 2 compute steps * 2 parities.
    assert multi.nets[0].call_count == 4
    assert multi.nets[1].call_count == 4


def test_list_controlnet_wraps_each_element():
    nets = [FakeControlNet(), FakeControlNet()]
    pipe = FakePipe(controlnet=nets)
    apply_controlnet_cache(pipe, interval=3, start_step=0, backbone_calls_per_step=1)
    pipe.scheduler.set_timesteps(3)  # schedule = [1,0,0]

    for _step in range(3):
        for net in nets:
            net.forward()

    assert nets[0].call_count == 1
    assert nets[1].call_count == 1


def test_multi_controlnet_disable_restores_each_net():
    multi = FakeMultiControlNet(n=2)
    orig_forwards = [net.forward for net in multi.nets]
    pipe = FakePipe(controlnet=multi)
    apply_controlnet_cache(pipe, interval=2, start_step=0)
    disable_controlnet_cache(pipe)
    for net, orig in zip(multi.nets, orig_forwards):
        assert net.forward == orig
