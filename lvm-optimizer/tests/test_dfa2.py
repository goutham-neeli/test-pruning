"""Tests for the ``attention/dfa2`` lever (DiTFastAttnV2 arrow attention + caching).

GPU-free, model-free (style of ``tests/test_fp8.py``): registration, config round-trip, the
greedy planner and plan data structure as pure functions/objects, runtime step-counting,
the orchestrator compatibility rules, and the ``turbo-dfa`` profile. No torch, no CUDA, no
FlexAttention/pyomo/dfav2 required (the compute paths import torch lazily and are validated
on the H100).
"""

from __future__ import annotations

import pytest

import lvm_optimizer as lvmo
from lvm_optimizer.attention.dfa2 import DiTFastAttn2
from lvm_optimizer.attention._dfa2.calibrate import _latency_weight, latency_dict
from lvm_optimizer.attention._dfa2.plan import CACHE, FULL, DfaPlan
from lvm_optimizer.attention._dfa2.planner import solve, solve_greedy
from lvm_optimizer.attention._dfa2.processor import DfaRuntime


class FakePipe:
    def __init__(self):
        self.transformer = object()
        self.scheduler = object()

    def __call__(self, *a, **k):
        class R:
            images = ["img"]

        return R()


# --------------------------------------------------------------------------- #
# Registration + export
# --------------------------------------------------------------------------- #
def test_dfa2_registered_under_attention():
    assert "dfa2" in lvmo.available_levers().get("attention", [])
    lever = lvmo.get_lever("attention", "dfa2")
    assert lever.category == "attention"
    assert lever.config_cls is DiTFastAttn2
    assert lever.status == "experimental"
    assert lever.supported_torch == ">=2.8"


def test_dfa2_exported_from_package():
    assert lvmo.DiTFastAttn2 is DiTFastAttn2


# --------------------------------------------------------------------------- #
# Config defaults + serialization
# --------------------------------------------------------------------------- #
def test_dfa2_config_defaults():
    cfg = DiTFastAttn2()
    assert cfg.alpha == 0.05
    assert cfg.candidates == ["output_share", "arrow_attn_8", "arrow_attn_16", "arrow_attn_32"]
    assert cfg.text_seq_len == 512
    assert cfg.kernel == "flex"
    assert cfg.planner == "greedy"
    assert cfg.plan_path is None
    assert cfg.backbone_calls_per_step == 2
    assert cfg.calibrate is False


def test_dfa2_config_round_trips(tmp_path):
    cfg = lvmo.OptimizationConfig(
        attention=DiTFastAttn2(alpha=0.1, kernel="dfav2", planner="ilp", plan_path="p.json")
    )
    path = tmp_path / "cfg.json"
    cfg.save(str(path))
    reloaded = lvmo.OptimizationConfig.load(str(path))
    assert reloaded.to_dict() == cfg.to_dict()
    assert isinstance(reloaded.attention, DiTFastAttn2)
    assert reloaded.attention.alpha == 0.1
    assert reloaded.attention.kernel == "dfav2"
    assert reloaded.attention.planner == "ilp"


# --------------------------------------------------------------------------- #
# Greedy planner (pure function)
# --------------------------------------------------------------------------- #
def test_greedy_one_method_per_head_within_budget():
    influence = {(0, "a"): 0.01, (0, "b"): 0.02, (1, "a"): 0.01}
    latency = {"a": 0.9, "b": 0.5}
    chosen = solve_greedy(influence, latency, alpha=0.03)
    heads = [h for h, _ in chosen]
    assert sorted(heads) == [0, 1]          # one method per head
    assert len(set(heads)) == len(heads)    # no head twice
    assert sum(influence[c] for c in chosen) <= 0.03


def test_greedy_respects_budget():
    influence = {(0, "a"): 0.01, (1, "a"): 0.01}
    latency = {"a": 0.9}
    chosen = solve_greedy(influence, latency, alpha=0.015)
    assert len(chosen) == 1                  # only one fits under 0.015
    assert sum(influence[c] for c in chosen) <= 0.015


def test_greedy_empty_when_no_budget():
    assert solve_greedy({(0, "a"): 0.01}, {"a": 1.0}, alpha=0.0) == []
    assert solve_greedy({}, {}, alpha=0.5) == []


def test_greedy_prefers_higher_latency_per_error():
    # Same error, method 'b' saves more latency → picked for the head.
    chosen = solve_greedy({(0, "a"): 0.01, (0, "b"): 0.01}, {"a": 0.5, "b": 0.9}, alpha=0.02)
    assert chosen == [(0, "b")]


def test_solve_dispatch_and_bad_backend():
    assert solve({(0, "a"): 0.01}, {"a": 1.0}, 0.02, backend="greedy") == [(0, "a")]
    with pytest.raises(ValueError):
        solve({}, {}, 0.1, backend="nope")


# --------------------------------------------------------------------------- #
# Plan data structure
# --------------------------------------------------------------------------- #
def test_plan_set_get_and_defaults():
    p = DfaPlan(text_len=512)
    p.set("blocks.0.attn", 2, [FULL, CACHE, 8])
    assert p.get("blocks.0.attn", 2) == [-1, 0, 8]
    assert p.get("blocks.0.attn", 0) is None      # unset step
    assert p.get("missing", 0) is None            # unknown layer
    assert p.n_steps == 3


def test_plan_round_trips(tmp_path):
    p = DfaPlan(text_len=512)
    p.set("a", 1, [FULL, CACHE, 16])
    p.set("b", 2, None)
    path = tmp_path / "plan.json"
    p.save(str(path))
    q = DfaPlan.load(str(path))
    assert q.to_dict() == p.to_dict()
    assert q.get("a", 1) == [-1, 0, 16]


# --------------------------------------------------------------------------- #
# Runtime step counting + reset
# --------------------------------------------------------------------------- #
def test_runtime_step_counting_under_cfg():
    rt = DfaRuntime(plan=DfaPlan(), backbone_calls_per_step=2)
    seen = []
    for _ in range(4):
        rt.on_forward_start()
        seen.append(rt.stepi)
        rt.on_forward_end()
    assert seen == [0, 0, 1, 1]     # 2 forwards per denoise step


def test_runtime_reset_clears_state():
    rt = DfaRuntime(plan=DfaPlan())
    rt.call_count = 5
    rt.stepi = 3
    rt.cache["x"] = object()
    rt.reset()
    assert rt.stepi == 0 and rt.call_count == 0 and rt.cache == {}


# --------------------------------------------------------------------------- #
# Latency heuristic
# --------------------------------------------------------------------------- #
def test_latency_weights():
    assert _latency_weight("output_share") == 1.0
    assert _latency_weight("arrow_attn_8") == pytest.approx(1 - 1 / 8)
    assert _latency_weight("arrow_attn_16") == pytest.approx(1 - 1 / 16)
    d = latency_dict(["output_share", "arrow_attn_32"])
    assert set(d) == {"output_share", "arrow_attn_32"}


# --------------------------------------------------------------------------- #
# Orchestrator compatibility rules
# --------------------------------------------------------------------------- #
def test_dfa2_incompatible_with_aoti():
    cfg = lvmo.OptimizationConfig(attention=DiTFastAttn2(), compile=lvmo.AOTI())
    with pytest.raises(lvmo.IncompatibleLeversError):
        lvmo.Optimizer(cfg).apply(FakePipe())


def test_dfa2_and_sageattn2_together_warns():
    cfg = lvmo.OptimizationConfig(attention=lvmo.SageAttention2(), extras=[DiTFastAttn2()])
    with pytest.warns(UserWarning, match="Enable exactly one attention lever"):
        lvmo.Optimizer(cfg).apply(FakePipe())


# --------------------------------------------------------------------------- #
# Profile
# --------------------------------------------------------------------------- #
def test_turbo_dfa_profile():
    from lvm_optimizer.profiles import get_profile

    assert "turbo-dfa" in lvmo.available_profiles()
    cfg = get_profile("turbo-dfa")
    assert isinstance(cfg.attention, DiTFastAttn2)
    assert cfg.caching is None      # dfa2 does its own head-wise caching; no separate StepCache
