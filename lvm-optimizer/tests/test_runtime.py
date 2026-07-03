"""Runtime-lever tests (sub1s_spec.md §4.E). GPU-free, model-free — style of
tests/test_smoke.py: fake pipe/vae objects, no real weights, no GPU, no
torch.compile/CUDA execution.

Covers: both levers are registered; ``OptimizationConfig`` round-trips them as
``extras``; ``vae_tune``'s wiring logic (disable_slicing/disable_tiling calls, the
no-vae warn+no-op path) via a fake pipe/vae; ``backend_flags``' functional API is
exercised only if torch is importable (attribute sets only — no GPU/compile paths).
"""

from __future__ import annotations

import pytest

import lvm_optimizer as lvmo
from lvm_optimizer.runtime.vae import apply_vae_tune


class FakeVae:
    def __init__(self):
        self.to_calls = []
        self.slicing_disabled = False
        self.tiling_disabled = False

    def to(self, **kwargs):
        self.to_calls.append(kwargs)
        return self

    def disable_slicing(self):
        self.slicing_disabled = True

    def disable_tiling(self):
        self.tiling_disabled = True


class FakePipeWithVae:
    def __init__(self):
        self.vae = FakeVae()


class FakePipeNoVae:
    """No ``vae`` attribute at all — exercises the warn + no-op path."""


# --------------------------------------------------------------------------- #
# Registration
# --------------------------------------------------------------------------- #
def test_backend_flags_and_vae_tune_registered():
    levers = lvmo.available_levers()
    assert "backend_flags" in levers.get("runtime", [])
    assert "vae_tune" in levers.get("runtime", [])


def test_lever_metadata_matches_spec():
    bf = lvmo.get_lever("runtime", "backend_flags")
    vt = lvmo.get_lever("runtime", "vae_tune")
    assert bf.config_cls is lvmo.BackendFlags
    assert bf.status == "stable"
    assert bf.supported_torch == ">=2.8"
    assert vt.config_cls is lvmo.VaeTune
    assert vt.status == "stable"
    assert vt.supported_torch == ">=2.8"


# --------------------------------------------------------------------------- #
# Config round-trip
# --------------------------------------------------------------------------- #
def test_config_round_trips_with_both_levers_as_extras():
    cfg = lvmo.OptimizationConfig(extras=[lvmo.BackendFlags(), lvmo.VaeTune()])
    d = cfg.to_dict()
    reloaded = lvmo.OptimizationConfig.from_dict(d)
    assert reloaded.to_dict() == d
    assert {e.lever_name for e in reloaded.extras} == {"backend_flags", "vae_tune"}


def test_both_runtime_levers_run_before_other_categories():
    # runtime is category order 0 (config.py _CATEGORY_ORDER) — must precede a
    # cacher lever regardless of extras ordering.
    cfg = lvmo.OptimizationConfig(
        caching=lvmo.Fora(),
        extras=[lvmo.BackendFlags(), lvmo.VaeTune()],
    )
    order = [(lv.category, lv.lever_name) for lv in cfg.active_levers()]
    assert order.index(("runtime", "backend_flags")) < order.index(("cacher", "fora"))
    assert order.index(("runtime", "vae_tune")) < order.index(("cacher", "fora"))


# --------------------------------------------------------------------------- #
# vae_tune wiring (fake pipe/vae)
# --------------------------------------------------------------------------- #
def test_vae_tune_calls_disable_slicing_and_tiling():
    pipe = FakePipeWithVae()
    applied = apply_vae_tune(pipe, channels_last=False)
    assert pipe.vae.slicing_disabled is True
    assert pipe.vae.tiling_disabled is True
    assert applied.get("disable_slicing") is True
    assert applied.get("disable_tiling") is True


def test_vae_tune_respects_disabled_flags():
    pipe = FakePipeWithVae()
    applied = apply_vae_tune(
        pipe, channels_last=False, disable_slicing=False, disable_tiling=False
    )
    assert pipe.vae.slicing_disabled is False
    assert pipe.vae.tiling_disabled is False
    assert pipe.vae.to_calls == []
    assert applied == {}


def test_vae_tune_no_vae_warns_and_noops():
    pipe = FakePipeNoVae()
    with pytest.warns(UserWarning, match="no 'vae' attribute"):
        applied = apply_vae_tune(pipe)
    assert applied == {}


def test_vae_tune_missing_methods_warn_but_do_not_raise():
    class BareVae:
        pass

    pipe = FakePipeWithVae()
    pipe.vae = BareVae()
    with pytest.warns(UserWarning):
        applied = apply_vae_tune(pipe, channels_last=False)
    assert applied == {}


def test_vae_tune_lever_via_registry():
    lever = lvmo.get_lever("runtime", "vae_tune")
    pipe = FakePipeWithVae()
    result = lever.apply(pipe, lvmo.VaeTune(channels_last=False), ctx=None)
    assert result is pipe
    assert pipe.vae.slicing_disabled is True
    assert pipe.vae.tiling_disabled is True


# --------------------------------------------------------------------------- #
# backend_flags (torch-optional)
# --------------------------------------------------------------------------- #
def test_backend_flags_functional_api():
    pytest.importorskip("torch")
    from lvm_optimizer.runtime.flags import apply_backend_flags

    applied = apply_backend_flags()
    assert isinstance(applied, dict)


def test_backend_flags_lever_via_registry_stashes_applied_on_pipe():
    pytest.importorskip("torch")
    lever = lvmo.get_lever("runtime", "backend_flags")

    class FakePipe:
        pass

    pipe = FakePipe()
    result = lever.apply(pipe, lvmo.BackendFlags(), ctx=None)
    assert result is pipe
    assert isinstance(pipe._lvmo_backend_flags, dict)
