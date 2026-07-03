"""Tests for the ``quantizer/fp8`` lever (sub1s_spec.md §4.A).

GPU-free, model-free (style of ``tests/test_smoke.py``): registration, config
round-trip, and the eligibility-filter/hardware-guard logic exercised directly as
pure functions or against tiny fake objects — no torch modules, no CUDA, no
torchao required.
"""

from __future__ import annotations

import lvm_optimizer as lvmo
from lvm_optimizer.quantizer.fp8 import (
    Fp8,
    _compute_capability,
    _resolve_component,
    _should_quantize_linear,
)

# The real default exclude list, so filter tests stay in sync with the config.
DEFAULT_EXCLUDE = Fp8().exclude


# --------------------------------------------------------------------------- #
# Registration
# --------------------------------------------------------------------------- #
def test_fp8_registered_under_quantizer():
    assert "fp8" in lvmo.available_levers().get("quantizer", [])
    lever = lvmo.get_lever("quantizer", "fp8")
    assert lever.category == "quantizer"
    assert lever.name == "fp8"
    assert lever.config_cls is Fp8
    assert lever.status == "experimental"
    assert lever.supported_torch == ">=2.8"


def test_fp8_runs_before_compiler_by_category_order():
    cfg = lvmo.OptimizationConfig(quantizer=Fp8(), compile=lvmo.Compile(warmup=False))
    order = [l.lever_name for l in cfg.active_levers()]
    assert order.index("fp8") < order.index("compile")


# --------------------------------------------------------------------------- #
# Config: defaults + serialization round-trip
# --------------------------------------------------------------------------- #
def test_fp8_config_defaults():
    cfg = Fp8()
    assert cfg.targets == ["transformer", "controlnet"]
    assert cfg.exclude == [
        "x_embedder",
        "context_embedder",
        "time_guidance_embed",
        "modulation",
        "norm",
        "proj_out",
        "embedder",
    ]
    assert cfg.granularity == "per_row"
    assert cfg.min_dim == 1024
    assert cfg.enabled is True


def test_fp8_config_round_trips_through_optimization_config(tmp_path):
    cfg = lvmo.OptimizationConfig(
        quantizer=Fp8(targets=["transformer"], granularity="per_tensor", min_dim=512)
    )
    path = tmp_path / "cfg.json"
    cfg.save(str(path))
    reloaded = lvmo.OptimizationConfig.load(str(path))

    assert reloaded.to_dict() == cfg.to_dict()
    assert isinstance(reloaded.quantizer, Fp8)
    assert reloaded.quantizer.targets == ["transformer"]
    assert reloaded.quantizer.granularity == "per_tensor"
    assert reloaded.quantizer.min_dim == 512


def test_fp8_bare_config_to_dict_round_trips_via_lever_config():
    cfg = Fp8(granularity="per_tensor")
    d = cfg.to_dict()
    assert d["category"] == "quantizer"
    assert d["lever"] == "fp8"
    rebuilt = lvmo.LeverConfig.from_dict(d)
    assert isinstance(rebuilt, Fp8)
    assert rebuilt.granularity == "per_tensor"


# --------------------------------------------------------------------------- #
# Filter predicate (sub1s_spec.md §4.A): isinstance Linear, both dims >= min_dim,
# both dims % 16 == 0, no exclude substring in the fqn.
# --------------------------------------------------------------------------- #
def test_filter_rejects_non_linear():
    assert not _should_quantize_linear(False, 4096, 4096, "transformer_blocks.0.ff.linear_in", [], 1024)


def test_filter_rejects_below_min_dim():
    assert not _should_quantize_linear(True, 512, 4096, "transformer_blocks.0.ff.linear_in", [], 1024)
    assert not _should_quantize_linear(True, 4096, 512, "transformer_blocks.0.ff.linear_in", [], 1024)


def test_filter_rejects_dims_not_divisible_by_16():
    # 1030 clears min_dim (1024) but is not a multiple of 16.
    assert not _should_quantize_linear(True, 1030, 4096, "x", [], 1024)
    assert not _should_quantize_linear(True, 4096, 1030, "x", [], 1024)


def test_filter_rejects_excluded_fqn_substring():
    assert not _should_quantize_linear(
        True, 15360, 3072, "transformer.context_embedder", ["context_embedder"], 1024
    )


def test_filter_accepts_eligible_double_stream_linear():
    # Mirrors Flux2TransformerBlock's attn.to_qkv (3072->9216, fused QKV) and
    # ff.linear_in (3072->18432, SwiGLU 2x fan-out over mult=3.0) shapes: well
    # above min_dim and 16-aligned.
    assert _should_quantize_linear(
        True, 3072, 9216, "transformer_blocks.0.attn.to_qkv", DEFAULT_EXCLUDE, 1024
    )
    assert _should_quantize_linear(
        True, 3072, 18432, "transformer_blocks.0.ff.linear_in", DEFAULT_EXCLUDE, 1024
    )


def test_filter_accepts_single_stream_parallel_linear():
    # Flux2ParallelSelfAttention's fused to_qkv_mlp_proj (3072 -> 3*3072 + 2*9216
    # = 27648, mlp_ratio=3.0/mlp_mult_factor=2) / fused to_out (3072+9216=12288 -> 3072).
    assert _should_quantize_linear(
        True, 3072, 27648, "single_transformer_blocks.0.attn.to_qkv_mlp_proj", DEFAULT_EXCLUDE, 1024
    )
    assert _should_quantize_linear(
        True, 12288, 3072, "single_transformer_blocks.0.attn.to_out", DEFAULT_EXCLUDE, 1024
    )


def test_filter_rejects_modulation_and_norm_out_and_proj_out_by_default_excludes():
    assert not _should_quantize_linear(
        True, 3072, 18432, "double_stream_modulation_img.linear", DEFAULT_EXCLUDE, 1024
    )
    assert not _should_quantize_linear(True, 3072, 3072, "norm_out.linear", DEFAULT_EXCLUDE, 1024)
    # proj_out also fails min_dim on its own (patch_size**2 * out_channels is tiny),
    # but the name exclusion is the belt-and-suspenders reason (docs/levers/fp8.md).
    assert not _should_quantize_linear(True, 3072, 128, "proj_out", DEFAULT_EXCLUDE, 1024)


def test_filter_rejects_x_embedder_and_time_guidance_embed_by_default_excludes():
    # x_embedder: in_channels=128 also fails min_dim; context_embedder passes
    # min_dim (15360->3072) and needs the explicit name exclusion.
    assert not _should_quantize_linear(True, 128, 3072, "x_embedder", DEFAULT_EXCLUDE, 1024)
    assert not _should_quantize_linear(
        True, 15360, 3072, "context_embedder", DEFAULT_EXCLUDE, 1024
    )
    assert not _should_quantize_linear(
        True, 3072, 3072, "time_guidance_embed.timestep_embedder.linear_1", DEFAULT_EXCLUDE, 1024
    )


# --------------------------------------------------------------------------- #
# Hardware guard: prefer ctx.hardware.cc, fall back to torch.cuda.get_device_capability.
# --------------------------------------------------------------------------- #
class _FakeHardware:
    def __init__(self, cc):
        self.cc = cc


def test_compute_capability_prefers_hardware_cc():
    # torch isn't even consulted when hardware carries a capability.
    assert _compute_capability(torch=None, hardware=_FakeHardware((9, 0))) == (9, 0)


def test_compute_capability_falls_back_to_torch_when_hardware_missing_or_none():
    class _FakeCuda:
        @staticmethod
        def get_device_capability():
            return (8, 9)

    class _FakeTorch:
        cuda = _FakeCuda()

    assert _compute_capability(_FakeTorch(), _FakeHardware(None)) == (8, 9)
    assert _compute_capability(_FakeTorch(), None) == (8, 9)


def test_compute_capability_returns_none_when_torch_has_no_cuda():
    class _FakeCuda:
        @staticmethod
        def get_device_capability():
            raise RuntimeError("no CUDA device")

    class _FakeTorch:
        cuda = _FakeCuda()

    assert _compute_capability(_FakeTorch(), None) is None


# --------------------------------------------------------------------------- #
# Dotted component resolution (used to resolve `targets` off the pipe).
# --------------------------------------------------------------------------- #
def test_resolve_component_dotted_path():
    class _Obj:
        pass

    root = _Obj()
    root.a = _Obj()
    root.a.b = "leaf"

    assert _resolve_component(root, "a.b") == "leaf"
    assert _resolve_component(root, "a.c") is None
    assert _resolve_component(root, "missing") is None


def test_resolve_component_simple_attribute():
    class _Pipe:
        def __init__(self):
            self.transformer = object()

    pipe = _Pipe()
    assert _resolve_component(pipe, "transformer") is pipe.transformer
    assert _resolve_component(pipe, "controlnet") is None
