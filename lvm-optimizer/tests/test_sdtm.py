"""Tests for merging/sdtm (SDTM token merging for Flux2).

GPU-free. The first sections are model-free/torch-free (registration, config
round-trip, ordering, best-effort no-op) in the style of ``tests/test_smoke.py``;
the last sections gate on torch (+diffusers) to exercise the numeric core with
tiny tensors / a tiny randomly-initialized Flux2 transformer.
"""

from __future__ import annotations

import warnings

import pytest

import lvm_optimizer as lvmo
from lvm_optimizer.config import LeverConfig, OptimizationConfig
from lvm_optimizer.merging.sdtm import SdtmMerge, apply_sdtm, disable_sdtm


# --------------------------------------------------------------------------- #
# Registration + config round-trip (torch-free)
# --------------------------------------------------------------------------- #
def test_lever_registered():
    levers = lvmo.available_levers()
    assert "merging" in levers and "sdtm" in levers["merging"]
    lever = lvmo.get_lever("merging", "sdtm")
    assert lever.config_cls is SdtmMerge
    assert lever.status == "experimental"


def test_config_roundtrip():
    cfg = SdtmMerge(ratio=0.6, deviation=0.1, switch_step=12, single_stage2_mode="full")
    rebuilt = LeverConfig.from_dict(cfg.to_dict())
    assert isinstance(rebuilt, SdtmMerge)
    assert rebuilt.ratio == 0.6
    assert rebuilt.deviation == 0.1
    assert rebuilt.switch_step == 12
    assert rebuilt.single_stage2_mode == "full"
    assert rebuilt.protect_step_zero is True  # default preserved


def test_category_order_merging_before_cacher():
    """Cachers capture block forwards at apply time, so merging must sort first."""
    from lvm_optimizer.caching.fora import Fora

    cfg = OptimizationConfig(caching=Fora(), extras=[SdtmMerge()])
    order = [c.category for c in cfg.active_levers()]
    assert order.index("merging") < order.index("cacher")


def test_top_level_export():
    assert lvmo.SdtmMerge is SdtmMerge
    assert "SdtmMerge" in lvmo.__all__


# --------------------------------------------------------------------------- #
# Best-effort no-op on unsupported pipes (torch-free, fake objects)
# --------------------------------------------------------------------------- #
class FakeScheduler:
    def __init__(self):
        self.timesteps = []

    def set_timesteps(self, n, **kwargs):
        self.timesteps = list(range(n))


class FakeNonFluxPipe:
    """Has a transformer + scheduler, but not a Flux2 one."""

    def __init__(self):
        self.transformer = object()
        self.scheduler = FakeScheduler()


def test_noop_on_non_flux2_pipe():
    pipe = FakeNonFluxPipe()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        helper = apply_sdtm(pipe)
    assert helper is None
    assert any("Flux2" in str(x.message) for x in w)
    assert getattr(pipe, "_sdtm_helper", None) is None
    disable_sdtm(pipe)  # must not raise


def test_noop_on_pipe_without_transformer():
    class Bare:
        scheduler = FakeScheduler()

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        assert apply_sdtm(Bare()) is None
    assert w


def test_apply_rejects_unknown_params_and_bad_mode():
    pipe = FakeNonFluxPipe()  # validation errors should not depend on pipe type
    with pytest.raises(TypeError):
        # unknown knob on a real-looking call path: validated before patching
        apply_sdtm_strict(pipe, bogus_knob=1)
    with pytest.raises(ValueError):
        apply_sdtm_strict(pipe, single_stage2_mode="nope")


def apply_sdtm_strict(pipe, **params):
    """apply_sdtm validates params only for supported pipes; force validation by
    faking the support check."""
    import lvm_optimizer.merging.sdtm as mod

    orig = mod._is_flux2_pipe
    mod._is_flux2_pipe = lambda p: True
    try:
        return mod.apply_sdtm(pipe, **params)
    finally:
        mod._is_flux2_pipe = orig


def test_lever_fn_returns_pipe_on_unsupported():
    lever = lvmo.get_lever("merging", "sdtm")
    pipe = FakeNonFluxPipe()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = lever.apply(pipe, SdtmMerge(), ctx=None)
    assert out is pipe


# --------------------------------------------------------------------------- #
# Numeric core: merge-plan invariants (needs torch, CPU tiny tensors)
# --------------------------------------------------------------------------- #
def test_plan_invariants():
    torch = pytest.importorskip("torch")
    from lvm_optimizer.merging._sdtm_core import build_fidm_plan, build_ssm_plan, _window_token_ids

    torch.manual_seed(0)
    H = W = 8
    N, B, D = H * W, 2, 16
    x = torch.randn(B, N, D)
    win = _window_token_ids((H, W), (2, 2), x.device)
    for w in (0, 5):  # make two windows internally identical -> top SSM picks
        x[:, win[w]] = x[:, win[w][0:1]].expand(-1, 4, -1).clone()

    plan = build_ssm_plan(
        metric=x, grid_hw=(H, W), reduce_num=6, window=(2, 2),
        last_independent=None, a_s=0.0, use_rand=False, generator=None, round_to=1,
    )
    assert plan is not None and plan.reduced == 6
    all_idx = torch.cat([plan.unm_idx, plan.dst_idx, plan.src_idx]).sort().values
    assert torch.equal(all_idx, torch.arange(N))
    assert set(plan.dst_idx.tolist()) == {win[0][0].item(), win[5][0].item()}

    merged = plan.merge(x)
    out = plan.unmerge(merged)
    assert torch.allclose(out[:, plan.unm_idx], x[:, plan.unm_idx])
    for w in (0, 5):
        want = x[:, win[w]].mean(dim=1, keepdim=True)
        assert torch.allclose(out[:, win[w]], want.expand(-1, 4, -1), atol=1e-5)

    rope = torch.randn(N, 8)
    taken = plan.take_rows(rope)
    assert torch.equal(taken[: plan.unm_idx.numel()], rope[plan.unm_idx])
    assert torch.equal(taken[plan.unm_idx.numel():], rope[plan.dst_idx])

    li = torch.randint(0, 10, (N,), dtype=torch.int32)
    fplan = build_fidm_plan(
        metric=x, grid_hw=(H, W), reduce_num=16, window=(2, 2),
        last_independent=li, use_rand=False, generator=None, round_to=1,
    )
    assert fplan is not None and fplan.reduced == 16
    assert fplan.dst_idx.numel() == (H // 2) * (W // 2)  # one dst per window, all kept
    expect_dst = win.gather(1, li[win].argmax(-1, keepdim=True)).squeeze(1)
    assert torch.equal(fplan.dst_idx, expect_dst)
    fout = fplan.unmerge(fplan.merge(x))
    assert torch.allclose(fout[:, fplan.unm_idx], x[:, fplan.unm_idx])
    assert torch.allclose(fout[:, fplan.src_idx], fout[:, fplan.dst_idx][:, fplan.bucket_idx])


# --------------------------------------------------------------------------- #
# End-to-end wiring on a tiny random Flux2 transformer (needs torch + diffusers)
# --------------------------------------------------------------------------- #
class FakeFluxPipe:
    def __init__(self, transformer):
        self.transformer = transformer
        self.scheduler = FakeScheduler()


def _tiny_flux2():
    from diffusers.models.transformers.transformer_flux2 import Flux2Transformer2DModel

    return Flux2Transformer2DModel(
        patch_size=1, in_channels=16, num_layers=2, num_single_layers=2,
        attention_head_dim=32, num_attention_heads=2, joint_attention_dim=48,
        axes_dims_rope=(8, 8, 8, 8), rope_theta=2000, guidance_embeds=False,
    ).eval()


def test_end_to_end_tiny_model():
    torch = pytest.importorskip("torch")
    pytest.importorskip("diffusers.models.transformers.transformer_flux2")

    torch.manual_seed(0)
    model = _tiny_flux2()
    TXT, H, W = 6, 8, 8
    N = H * W
    img_ids = torch.cartesian_prod(
        torch.arange(1), torch.arange(H), torch.arange(W), torch.arange(1)
    ).unsqueeze(0)
    txt_ids = torch.cartesian_prod(
        torch.arange(1), torch.arange(1), torch.arange(1), torch.arange(TXT)
    ).unsqueeze(0)
    hidden = torch.randn(1, N, 16)
    prompt = torch.randn(1, TXT, 48)

    def run(t):
        with torch.no_grad():
            return model(
                hidden_states=hidden, encoder_hidden_states=prompt,
                timestep=torch.tensor([t]), img_ids=img_ids, txt_ids=txt_ids,
                guidance=None, return_dict=False,
            )[0]

    baseline = run(0.9)

    pipe = FakeFluxPipe(model)
    helper = apply_sdtm(pipe, ratio=0.5, deviation=0.2, round_to=1, use_rand=False)
    assert helper is not None and pipe._sdtm_helper is helper

    # merging is inert until set_timesteps arms it
    assert torch.allclose(run(0.9), baseline, atol=1e-5)

    pipe.scheduler.set_timesteps(10)
    st = helper.info["states"]
    assert st["active"] and st["step_count"] == 10 and st["switch_step"] == 4

    for i, t in enumerate([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2]):
        for call in range(2):  # CFG-style: two forwards per timestep
            out = run(t)
            assert out.shape == (1, N, 16)
            assert torch.isfinite(out).all()
            assert st["step_current"] == i and st["call_index"] == call
        if i == 0:  # protected step 0 -> exact
            assert torch.allclose(out, baseline, atol=1e-5)
        assert st["is_ssm_stage"] == (i <= 4)
    assert st["ratio_current"] > 0  # merging actually engaged
    assert helper.info["streams"][0]["last_independent"] is not None

    # re-arming resets per-generation state
    pipe.scheduler.set_timesteps(10)
    assert st["step_current"] is None and not helper.info["streams"]

    disable_sdtm(pipe)
    assert type(model).__name__ == "Flux2Transformer2DModel"
    assert not hasattr(pipe, "_sdtm_helper")
    with torch.no_grad():
        assert torch.allclose(run(0.9), baseline, atol=1e-6)
