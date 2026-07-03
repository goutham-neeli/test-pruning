"""Tests for fusion/lora_fuse (sub1s_spec.md §4.D). GPU-free, model-free — style of
``tests/test_smoke.py``: registration, config round-trip, and behavior wired up
against fake pipes/components (no torch, no diffusers, no real weights).
"""

from __future__ import annotations

import pytest

import lvm_optimizer as lvmo
from lvm_optimizer.fusion.lora import apply_lora_fuse, disable_lora_fuse


# --------------------------------------------------------------------------- #
# Fakes
# --------------------------------------------------------------------------- #
class FakeModelWithAdapters:
    """Stand-in for a diffusers ModelMixin with a PEFT adapter injected: the
    ``PeftAdapterMixin`` convention populates ``peft_config`` as soon as an
    adapter is loaded."""

    def __init__(self):
        self.peft_config = {"default": object()}


class FakeLoraLayer:
    """Duck-typed bare PEFT tuner layer (no diffusers mixin at all)."""

    def __init__(self):
        self.lora_A = object()
        self.merged = False

    def merge(self):
        self.merged = True


class FakeBareControlnet:
    """A component with LoRA layers but neither ``fuse_lora`` nor ``peft_config`` —
    exercises the duck-typed peft-merge fallback path."""

    def __init__(self, n_layers=2):
        self._layers = [FakeLoraLayer() for _ in range(n_layers)]

    def modules(self):
        yield self
        yield from self._layers


class FakeComponentWithFuseLora:
    """A component exposing its own ``fuse_lora`` (module-level PeftAdapterMixin
    style), with adapters loaded."""

    def __init__(self):
        self.peft_config = {"default": object()}
        self.fuse_calls = []

    def fuse_lora(self, lora_scale=1.0):
        self.fuse_calls.append(lora_scale)


class FakePipe:
    """Pipeline exposing the diffusers ``LoraBaseMixin`` surface: ``fuse_lora``,
    ``unload_lora_weights``, ``_lora_loadable_modules``."""

    _lora_loadable_modules = ["transformer", "controlnet"]

    def __init__(self, with_adapters=True):
        self.transformer = FakeModelWithAdapters() if with_adapters else object()
        self.controlnet = FakeModelWithAdapters() if with_adapters else object()
        self.fuse_lora_calls = []
        self.unload_calls = 0

    def fuse_lora(self, components=None, lora_scale=1.0):
        self.fuse_lora_calls.append({"components": list(components or []), "lora_scale": lora_scale})

    def unload_lora_weights(self):
        self.unload_calls += 1


class FakePipeNoControlnetMixin:
    """Pipeline mixin only manages 'transformer'; 'controlnet' is a bare
    component the pipeline class doesn't know is LoRA-loadable."""

    _lora_loadable_modules = ["transformer"]

    def __init__(self):
        self.transformer = FakeModelWithAdapters()
        self.controlnet = FakeBareControlnet()
        self.fuse_lora_calls = []
        self.unload_calls = 0

    def fuse_lora(self, components=None, lora_scale=1.0):
        self.fuse_lora_calls.append({"components": list(components or []), "lora_scale": lora_scale})

    def unload_lora_weights(self):
        self.unload_calls += 1


class FakePipeNoMixinAtAll:
    """No LoraBaseMixin surface whatsoever — both components must go through the
    component-level path."""

    def __init__(self):
        self.transformer = FakeComponentWithFuseLora()
        self.controlnet = FakeBareControlnet()


# --------------------------------------------------------------------------- #
# Registration
# --------------------------------------------------------------------------- #
def test_lora_fuse_is_registered():
    assert "lora_fuse" in lvmo.available_levers().get("fusion", [])


def test_lora_fuse_lever_metadata():
    lever = lvmo.get_lever("fusion", "lora_fuse")
    assert lever.config_cls is lvmo.LoraFuse
    assert lever.status == "stable"
    assert lever.supported_torch == ">=2.8"


# --------------------------------------------------------------------------- #
# Config round-trip
# --------------------------------------------------------------------------- #
def test_config_defaults():
    cfg = lvmo.LoraFuse()
    assert cfg.components == ["transformer", "controlnet"]
    assert cfg.lora_scale == 1.0
    assert cfg.unload is True
    assert cfg.category == "fusion"
    assert cfg.lever_name == "lora_fuse"


def test_config_round_trips_via_optimization_config(tmp_path):
    cfg = lvmo.OptimizationConfig(extras=[lvmo.LoraFuse(lora_scale=0.8, unload=False)])
    path = tmp_path / "cfg.json"
    cfg.save(str(path))
    reloaded = lvmo.OptimizationConfig.load(str(path))
    assert reloaded.to_dict() == cfg.to_dict()
    assert isinstance(reloaded.extras[0], lvmo.LoraFuse)
    assert reloaded.extras[0].lora_scale == 0.8
    assert reloaded.extras[0].unload is False


def test_fusion_category_runs_before_quantizer_and_compiler():
    cfg = lvmo.OptimizationConfig(
        quantizer=lvmo.Fp8(),
        compile=lvmo.Compile(warmup=False),
        extras=[lvmo.LoraFuse()],
    )
    order = [l.lever_name for l in cfg.active_levers()]
    assert order.index("lora_fuse") < order.index("fp8")
    assert order.index("lora_fuse") < order.index("compile")


# --------------------------------------------------------------------------- #
# Behavior: no adapters loaded anywhere -> warn + no-op
# --------------------------------------------------------------------------- #
def test_no_adapters_warns_and_noops():
    pipe = FakePipe(with_adapters=False)
    with pytest.warns(UserWarning, match="no LoRA adapters found"):
        report = apply_lora_fuse(pipe)
    assert report == {
        "transformer": "skipped: no adapters loaded",
        "controlnet": "skipped: no adapters loaded",
    }
    # pipe.fuse_lora must never have been called: nothing was eligible.
    assert pipe.fuse_lora_calls == []
    assert pipe.unload_calls == 0


# --------------------------------------------------------------------------- #
# Behavior: pipeline-level fuse + unload
# --------------------------------------------------------------------------- #
def test_pipeline_level_fuse_then_unload():
    pipe = FakePipe(with_adapters=True)
    report = apply_lora_fuse(pipe)
    assert report == {"transformer": "fused", "controlnet": "fused"}
    assert pipe.fuse_lora_calls == [
        {"components": ["transformer", "controlnet"], "lora_scale": 1.0}
    ]
    assert pipe.unload_calls == 1
    assert pipe._lvmo_lora_fuse_components == ["transformer", "controlnet"]


def test_unload_false_skips_unload():
    pipe = FakePipe(with_adapters=True)
    report = apply_lora_fuse(pipe, unload=False)
    assert report == {"transformer": "fused", "controlnet": "fused"}
    assert pipe.unload_calls == 0
    assert len(pipe.fuse_lora_calls) == 1


def test_lora_scale_forwarded():
    pipe = FakePipe(with_adapters=True)
    apply_lora_fuse(pipe, lora_scale=0.5)
    assert pipe.fuse_lora_calls[0]["lora_scale"] == 0.5


def test_lever_fn_applies_via_config():
    pipe = FakePipe(with_adapters=True)
    cfg = lvmo.LoraFuse(lora_scale=1.0, unload=True)
    result = lvmo.get_lever("fusion", "lora_fuse").apply(pipe, cfg, ctx=None)
    assert result is pipe
    assert pipe.unload_calls == 1


# --------------------------------------------------------------------------- #
# Behavior: component-level fallback (bare controlnet not pipeline-managed)
# --------------------------------------------------------------------------- #
def test_component_level_fallback_merges_bare_controlnet():
    pipe = FakePipeNoControlnetMixin()
    report = apply_lora_fuse(pipe)
    # transformer goes through the pipeline mixin (it's in _lora_loadable_modules)
    assert report["transformer"] == "fused"
    assert pipe.fuse_lora_calls == [{"components": ["transformer"], "lora_scale": 1.0}]
    assert pipe.unload_calls == 1
    # controlnet is not pipeline-managed -> duck-typed peft merge fallback
    assert report["controlnet"] == "fused"
    assert all(layer.merged for layer in pipe.controlnet._layers)


def test_component_level_fuse_lora_method_used_when_available():
    pipe = FakePipeNoMixinAtAll()
    report = apply_lora_fuse(pipe)
    assert report["transformer"] == "fused"
    assert pipe.transformer.fuse_calls == [1.0]
    assert report["controlnet"] == "fused"
    assert all(layer.merged for layer in pipe.controlnet._layers)


def test_missing_component_is_skipped_without_raising():
    class BarePipe:
        _lora_loadable_modules = []

        def __init__(self):
            self.transformer = FakeComponentWithFuseLora()

    pipe = BarePipe()
    with pytest.warns(UserWarning, match="partial fuse"):
        report = apply_lora_fuse(pipe)
    assert report["transformer"] == "fused"
    assert report["controlnet"] == "skipped: component not found on pipe"


# --------------------------------------------------------------------------- #
# disable_lora_fuse
# --------------------------------------------------------------------------- #
def test_disable_lora_fuse_calls_unfuse_when_recorded():
    class UnfuseablePipe(FakePipe):
        def __init__(self):
            super().__init__(with_adapters=True)
            self.unfuse_calls = []

        def unfuse_lora(self, components=None):
            self.unfuse_calls.append(list(components or []))

    pipe = UnfuseablePipe()
    apply_lora_fuse(pipe, unload=False)
    disable_lora_fuse(pipe)
    assert pipe.unfuse_calls == [["transformer", "controlnet"]]
    assert not hasattr(pipe, "_lvmo_lora_fuse_components")


def test_disable_lora_fuse_noops_with_warning_when_nothing_recorded():
    pipe = FakePipe(with_adapters=False)
    with pytest.warns(UserWarning, match="nothing to reverse"):
        disable_lora_fuse(pipe)
