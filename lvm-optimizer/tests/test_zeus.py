"""Tests for cacher/zeus (ZEUS second-order step skipping).

GPU-free. The core interleave math is duck-typed (no torch import in the lever),
so the exact predictor sequence from the paper (Eq. 1/2) is verified with plain
floats against a fake pipe; a final test gates on torch+diffusers to run a tiny
random Flux2 transformer through a real FlowMatchEulerDiscreteScheduler loop
with true CFG.
"""

from __future__ import annotations

import warnings

import pytest

import lvm_optimizer as lvmo
from lvm_optimizer.config import LeverConfig
from lvm_optimizer.caching.zeus import Zeus, ZeusHelper, apply_zeus, disable_zeus


# --------------------------------------------------------------------------- #
# Fakes
# --------------------------------------------------------------------------- #
class FakeScheduler:
    """Records the model_output actually consumed by each step() call."""

    def __init__(self):
        self.timesteps = []
        self.used = []

    def set_timesteps(self, n, **kwargs):
        self.timesteps = list(range(n, 0, -1))

    def step(self, model_output, timestep, sample, return_dict=True):
        self.used.append(model_output)
        return (sample,)


class FakeTransformer:
    """Returns preset float 'outputs'; counts real computes."""

    def __init__(self, values):
        self.values = list(values)
        self.computes = 0

    def forward(self, *args, **kwargs):
        self.computes += 1
        return self.values.pop(0)

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)


class FakePipe:
    def __init__(self, values=()):
        self.transformer = FakeTransformer(values)
        self.scheduler = FakeScheduler()


def run_loop(pipe, steps, calls_per_step=1):
    """Mimic the Klein denoise loop: N forwards then one scheduler.step per step."""
    pipe.scheduler.set_timesteps(steps)
    per_step_returns = []
    for t in pipe.scheduler.timesteps:
        outs = [pipe.transformer.forward() for _ in range(calls_per_step)]
        per_step_returns.append(outs)
        pipe.scheduler.step(outs[-1], t, sample=0.0, return_dict=False)
    return per_step_returns


# --------------------------------------------------------------------------- #
# Registration + config round-trip
# --------------------------------------------------------------------------- #
def test_lever_registered():
    levers = lvmo.available_levers()
    assert "zeus" in levers["cacher"]
    lever = lvmo.get_lever("cacher", "zeus")
    assert lever.config_cls is Zeus
    assert lever.status == "experimental"
    assert lvmo.Zeus is Zeus


def test_config_roundtrip():
    cfg = Zeus(cache_interval=4, start_frac=0.1, end_frac=0.8, start_step=5)
    rebuilt = LeverConfig.from_dict(cfg.to_dict())
    assert isinstance(rebuilt, Zeus)
    assert rebuilt.cache_interval == 4
    assert rebuilt.start_frac == 0.1
    assert rebuilt.end_frac == 0.8
    assert rebuilt.start_step == 5


def test_param_validation():
    with pytest.raises(ValueError):
        apply_zeus(FakePipe(), cache_interval=1)
    with pytest.raises(ValueError):
        apply_zeus(FakePipe(), start_frac=0.9, end_frac=0.2)


def test_noop_on_unsupported_pipe():
    class Bare:
        pass

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        assert apply_zeus(Bare()) is None
    assert any("scheduler" in str(x.message) for x in w)
    disable_zeus(Bare())  # must not raise


# --------------------------------------------------------------------------- #
# The interleaved second-order predictor (paper Eq. 1/2), exact float trace
# --------------------------------------------------------------------------- #
def test_interleave_sequence_matches_paper():
    # 10 steps, r=2 (cache_interval=3), window = [max(int(0.2*10),1), int(0.9*10)) = [2, 9)
    # full: 0 1 2 . . 5 . . 8 9   (anchors at (i-2)%3==0 inside the window)
    pipe = FakePipe(values=[1.0, 2.0, 4.0, 8.0, 16.0, 32.0])
    helper = apply_zeus(pipe, cache_interval=3)
    run_loop(pipe, steps=10)

    # e at a full step = 2*psi - (output used one step earlier); odd j -> e, even j -> psi
    assert pipe.scheduler.used == [1.0, 2.0, 4.0, 6.0, 4.0, 8.0, 12.0, 8.0, 16.0, 32.0]
    assert pipe.transformer.computes == 6
    assert helper.reduced_steps == [3, 4, 6, 7]


def test_reduced_forwards_return_cached_stream_outputs():
    # Two calls per step (cond, uncond): on reduced steps both forwards must return
    # the matching stream's cached output without computing.
    values = []
    for k in range(6):  # 6 full steps x 2 calls
        values += [100.0 + k, 200.0 + k]
    pipe = FakePipe(values=values)
    apply_zeus(pipe, cache_interval=3)
    returns = run_loop(pipe, steps=10, calls_per_step=2)

    assert pipe.transformer.computes == 12  # 6 full steps x 2 streams
    # step 3 and 4 are reduced: forwards return step-2's cond/uncond outputs
    assert returns[3] == returns[2] and returns[4] == returns[2]
    # step 6 and 7 reduced: return step-5's outputs
    assert returns[6] == returns[5] and returns[7] == returns[5]


def test_window_overrides_and_min_start():
    pipe = FakePipe(values=[float(i) for i in range(20)])
    helper = apply_zeus(pipe, cache_interval=2, start_step=4, end_step=8)
    pipe.scheduler.set_timesteps(10)
    assert helper.window == (4, 8)
    # r=1: anchors at 4, 6; reduced at 5, 7
    assert [i for i in range(10) if helper.is_reduced(i)] == []  # not ready yet
    run_loop(pipe, steps=10)
    assert helper.reduced_steps == [5, 7]

    # fractional path clamps start to >= 1
    helper2 = apply_zeus(FakePipe(), cache_interval=3, start_frac=0.0, end_frac=1.0)
    assert helper2._resolve_window(10) == (1, 10)


def test_reset_between_generations():
    pipe = FakePipe(values=[float(2**i) for i in range(12)])
    helper = apply_zeus(pipe, cache_interval=3)
    run_loop(pipe, steps=10)
    first = list(helper.reduced_steps)
    run_loop(pipe, steps=10)  # set_timesteps re-arms; state must not leak
    assert helper.reduced_steps == first
    assert helper.step_index == 10


def test_disable_restores_everything():
    pipe = FakePipe(values=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    orig_forward = pipe.transformer.forward
    orig_step = pipe.scheduler.step
    orig_set = pipe.scheduler.set_timesteps

    apply_zeus(pipe, cache_interval=3)
    assert pipe.transformer.forward != orig_forward
    disable_zeus(pipe)
    # == not `is`: bound methods are fresh objects per attribute access
    assert pipe.transformer.forward == orig_forward
    assert pipe.scheduler.step == orig_step
    assert pipe.scheduler.set_timesteps == orig_set
    assert not hasattr(pipe, "_zeus_helper")

    run_loop(pipe, steps=10)
    assert pipe.transformer.computes == 10  # no skipping after removal


def test_compute_path_chaining_contract():
    # cudagraph swaps _lvmo_compute_forward; zeus must resolve it at call time.
    pipe = FakePipe(values=[float(i) for i in range(10)])
    apply_zeus(pipe, cache_interval=3)
    assert pipe.transformer._lvmo_compute_forward is not None

    swapped = []
    pipe.transformer._lvmo_compute_forward = lambda *a, **k: swapped.append(1) or 7.0
    run_loop(pipe, steps=6)
    assert len(swapped) > 0  # replay path was used for full steps
    assert pipe.transformer.computes == 0  # original compute fully bypassed


# --------------------------------------------------------------------------- #
# End-to-end: tiny Flux2 transformer + real FlowMatchEulerDiscreteScheduler
# --------------------------------------------------------------------------- #
def test_end_to_end_tiny_flux2():
    torch = pytest.importorskip("torch")
    pytest.importorskip("diffusers.models.transformers.transformer_flux2")
    from diffusers import FlowMatchEulerDiscreteScheduler
    from diffusers.models.transformers.transformer_flux2 import Flux2Transformer2DModel

    torch.manual_seed(0)
    model = Flux2Transformer2DModel(
        patch_size=1, in_channels=16, num_layers=1, num_single_layers=1,
        attention_head_dim=32, num_attention_heads=2, joint_attention_dim=48,
        axes_dims_rope=(8, 8, 8, 8), rope_theta=2000, guidance_embeds=False,
    ).eval()

    TXT, H, W = 6, 8, 8
    img_ids = torch.cartesian_prod(
        torch.arange(1), torch.arange(H), torch.arange(W), torch.arange(1)
    ).unsqueeze(0)
    txt_ids = torch.cartesian_prod(
        torch.arange(1), torch.arange(1), torch.arange(1), torch.arange(TXT)
    ).unsqueeze(0)
    pos = torch.randn(1, TXT, 48)
    neg = torch.randn(1, TXT, 48)

    class Pipe:
        transformer = model
        scheduler = FlowMatchEulerDiscreteScheduler()

    pipe = Pipe()

    def denoise(steps=10, guidance=4.0, seed=3):
        latents = torch.randn(1, H * W, 16, generator=torch.Generator().manual_seed(seed))
        pipe.scheduler.set_timesteps(steps)
        with torch.no_grad():
            for t in pipe.scheduler.timesteps:
                ts = t.expand(1) / 1000
                out_p = pipe.transformer(
                    hidden_states=latents, encoder_hidden_states=pos, timestep=ts,
                    img_ids=img_ids, txt_ids=txt_ids, guidance=None, return_dict=False,
                )[0]
                out_n = pipe.transformer(
                    hidden_states=latents, encoder_hidden_states=neg, timestep=ts,
                    img_ids=img_ids, txt_ids=txt_ids, guidance=None, return_dict=False,
                )[0]
                noise = out_n + guidance * (out_p - out_n)
                latents = pipe.scheduler.step(noise, t, latents, return_dict=False)[0]
        return latents

    baseline = denoise()

    helper = apply_zeus(pipe, cache_interval=3)
    computes = []
    real = model._lvmo_compute_forward
    model._lvmo_compute_forward = lambda *a, **k: computes.append(1) or real(*a, **k)

    accelerated = denoise()
    # window [2, 9), anchors 2/5/8 -> reduced 3,4,6,7 => 6 full steps x 2 CFG calls
    assert helper.reduced_steps == [3, 4, 6, 7]
    assert len(computes) == 12
    assert torch.isfinite(accelerated).all()
    assert not torch.allclose(accelerated, baseline)  # it did approximate

    disable_zeus(pipe)
    restored = denoise()
    assert torch.allclose(restored, baseline, atol=1e-6)
