"""Tests for the ``attention/spargeattn2`` lever (SpargeAttn tuning-free topk).

GPU-free, model-free (style of ``tests/test_smoke.py`` / ``tests/test_fp8.py``):
registration, config round-trip, the SDPA-eligibility predicate and hardware guard as
pure functions against tiny fakes, the orchestrator compatibility rules, and the
``turbo-sparge`` profile. No torch, no CUDA, no vendored kernel build required.
"""

from __future__ import annotations

import pytest

import lvm_optimizer as lvmo
from lvm_optimizer.attention.spargeattn import (
    SpargeAttention2,
    _compute_capability,
    _supported,
)


class FakePipe:
    def __init__(self):
        self.transformer = object()
        self.scheduler = object()

    def __call__(self, *a, **k):
        class R:
            images = ["img"]

        return R()


# A minimal stand-in for a torch tensor: only the attributes `_supported` reads.
class FakeT:
    def __init__(self, shape, dtype="bf16", is_cuda=True):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.is_cuda = is_cuda

    def dim(self):
        return len(self.shape)


# Klein joint attention at 1024²: B=1, H=24, N≈4608 (4096 image + 512 text), D=128.
FP_DTYPES = ("fp16", "bf16")


def _qkv(shape, **kw):
    return FakeT(shape, **kw), FakeT(shape, **kw), FakeT(shape, **kw)


# --------------------------------------------------------------------------- #
# Registration
# --------------------------------------------------------------------------- #
def test_spargeattn2_registered_under_attention():
    assert "spargeattn2" in lvmo.available_levers().get("attention", [])
    lever = lvmo.get_lever("attention", "spargeattn2")
    assert lever.category == "attention"
    assert lever.name == "spargeattn2"
    assert lever.config_cls is SpargeAttention2
    assert lever.status == "experimental"
    assert lever.supported_torch == ">=2.8"


def test_spargeattn2_exported_from_package():
    assert lvmo.SpargeAttention2 is SpargeAttention2


def test_spargeattn2_runs_before_compiler_by_category_order():
    cfg = lvmo.OptimizationConfig(
        attention=SpargeAttention2(), compile=lvmo.Compile(warmup=False)
    )
    order = [l.lever_name for l in cfg.active_levers()]
    assert order.index("spargeattn2") < order.index("compile")


# --------------------------------------------------------------------------- #
# Config: defaults + serialization round-trip
# --------------------------------------------------------------------------- #
def test_spargeattn2_config_defaults():
    cfg = SpargeAttention2()
    assert cfg.topk == 0.5
    assert cfg.smooth_k is True
    assert cfg.min_seq_len == 1024
    assert cfg.fallback is True  # inherited from AttentionConfig
    assert cfg.enabled is True


def test_spargeattn2_config_round_trips_through_optimization_config(tmp_path):
    cfg = lvmo.OptimizationConfig(
        attention=SpargeAttention2(topk=0.7, smooth_k=False, min_seq_len=2048, fallback=False)
    )
    path = tmp_path / "cfg.json"
    cfg.save(str(path))
    reloaded = lvmo.OptimizationConfig.load(str(path))

    assert reloaded.to_dict() == cfg.to_dict()
    assert isinstance(reloaded.attention, SpargeAttention2)
    assert reloaded.attention.topk == 0.7
    assert reloaded.attention.smooth_k is False
    assert reloaded.attention.min_seq_len == 2048
    assert reloaded.attention.fallback is False


def test_spargeattn2_bare_config_to_dict_round_trips_via_lever_config():
    cfg = SpargeAttention2(topk=0.6)
    d = cfg.to_dict()
    assert d["category"] == "attention"
    assert d["lever"] == "spargeattn2"
    rebuilt = lvmo.LeverConfig.from_dict(d)
    assert isinstance(rebuilt, SpargeAttention2)
    assert rebuilt.topk == 0.6


# --------------------------------------------------------------------------- #
# SDPA eligibility predicate `_supported`: head_dim in {64,128}, seq floors,
# dtype/device/shape checks. (attn_mask is gated by the caller, not here.)
# --------------------------------------------------------------------------- #
def test_supported_accepts_klein_joint_attention():
    q, k, v = _qkv((1, 24, 4608, 128))
    assert _supported(q, k, v, 0.0, FP_DTYPES, 1024) is True


def test_supported_accepts_head_dim_64():
    q, k, v = _qkv((1, 24, 4608, 64))
    assert _supported(q, k, v, 0.0, FP_DTYPES, 1024) is True


def test_supported_rejects_head_dim_not_64_or_128():
    q, k, v = _qkv((1, 24, 4608, 80))
    assert _supported(q, k, v, 0.0, FP_DTYPES, 1024) is False


def test_supported_rejects_query_seq_below_min_seq_len():
    # 512-token text-encoder self-attention must fall back to exact SDPA at the default gate.
    q, k, v = _qkv((1, 24, 512, 128))
    assert _supported(q, k, v, 0.0, FP_DTYPES, 1024) is False
    # ...but is served once the gate is lowered below the sequence length.
    assert _supported(q, k, v, 0.0, FP_DTYPES, 256) is True


def test_supported_rejects_kv_seq_below_kernel_floor():
    q = FakeT((1, 24, 4608, 128))
    k = FakeT((1, 24, 64, 128))  # kv < 128 kernel floor
    v = FakeT((1, 24, 64, 128))
    assert _supported(q, k, v, 0.0, FP_DTYPES, 1024) is False


def test_supported_rejects_non_4d():
    q, k, v = _qkv((24, 4608, 128))
    assert _supported(q, k, v, 0.0, FP_DTYPES, 1024) is False


def test_supported_rejects_dropout():
    q, k, v = _qkv((1, 24, 4608, 128))
    assert _supported(q, k, v, 0.1, FP_DTYPES, 1024) is False


def test_supported_rejects_non_fp_or_mismatched_dtype():
    q, k, v = _qkv((1, 24, 4608, 128), dtype="fp32")
    assert _supported(q, k, v, 0.0, FP_DTYPES, 1024) is False
    q2 = FakeT((1, 24, 4608, 128), dtype="bf16")
    k2 = FakeT((1, 24, 4608, 128), dtype="fp16")
    v2 = FakeT((1, 24, 4608, 128), dtype="bf16")
    assert _supported(q2, k2, v2, 0.0, FP_DTYPES, 1024) is False


def test_supported_rejects_non_cuda():
    q, k, v = _qkv((1, 24, 4608, 128), is_cuda=False)
    assert _supported(q, k, v, 0.0, FP_DTYPES, 1024) is False


def test_supported_rejects_bad_gqa_head_ratio():
    q = FakeT((1, 24, 4608, 128))
    k = FakeT((1, 5, 4608, 128))  # 24 % 5 != 0
    v = FakeT((1, 5, 4608, 128))
    assert _supported(q, k, v, 0.0, FP_DTYPES, 1024) is False


# --------------------------------------------------------------------------- #
# Hardware guard: prefer torch.cuda.get_device_capability, fall back to hardware.cc.
# --------------------------------------------------------------------------- #
class _FakeHardware:
    def __init__(self, cc):
        self.cc = cc


def test_compute_capability_prefers_torch():
    class _FakeCuda:
        @staticmethod
        def get_device_capability():
            return (9, 0)

    class _FakeTorch:
        cuda = _FakeCuda()

    assert _compute_capability(_FakeTorch(), _FakeHardware((8, 0))) == (9, 0)


def test_compute_capability_falls_back_to_hardware_when_torch_has_no_cuda():
    class _FakeCuda:
        @staticmethod
        def get_device_capability():
            raise RuntimeError("no CUDA device")

    class _FakeTorch:
        cuda = _FakeCuda()

    assert _compute_capability(_FakeTorch(), _FakeHardware((9, 0))) == (9, 0)


# --------------------------------------------------------------------------- #
# Orchestrator compatibility rules (sub1s_spec.md §5, mirroring sageattn2).
# --------------------------------------------------------------------------- #
def test_spargeattn2_incompatible_with_aoti():
    cfg = lvmo.OptimizationConfig(attention=SpargeAttention2(), compile=lvmo.AOTI())
    with pytest.raises(lvmo.IncompatibleLeversError):
        lvmo.Optimizer(cfg).apply(FakePipe())


def test_spargeattn2_and_sageattn2_together_warns_last_wins():
    # Both swap SDPA; the orchestrator warns and the last-installed lever wins.
    cfg = lvmo.OptimizationConfig(
        attention=lvmo.SageAttention2(), extras=[SpargeAttention2()]
    )
    with pytest.warns(UserWarning, match="Enable exactly one attention lever"):
        lvmo.Optimizer(cfg).apply(FakePipe())


# --------------------------------------------------------------------------- #
# Profile
# --------------------------------------------------------------------------- #
def test_turbo_sparge_profile_registered_and_uses_spargeattn2():
    from lvm_optimizer.profiles import get_profile

    assert "turbo-sparge" in lvmo.available_profiles()
    cfg = get_profile("turbo-sparge")
    assert isinstance(cfg.attention, SpargeAttention2)
    # It is otherwise the turbo recipe (quantizer + compile + the same extras).
    assert cfg.quantizer is not None
    assert cfg.compile is not None
