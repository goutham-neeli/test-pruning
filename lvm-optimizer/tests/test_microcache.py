"""Tests for cacher/prompt_cache and cacher/mod_cache (sub1s_spec.md §4.G). GPU-free,
model-free, torch-free — style of ``tests/test_smoke.py``/``tests/test_controlnet_cache.py``:
registration, config round-trip, and behavior wired up against fake pipes/components
(no torch, no diffusers, no real weights).
"""

from __future__ import annotations

import pytest

import lvm_optimizer as lvmo
from lvm_optimizer.caching.modcache import (
    ModCacheHelper,
    apply_mod_cache,
    disable_mod_cache,
)
from lvm_optimizer.caching.promptcache import (
    PromptCacheHelper,
    apply_prompt_cache,
    disable_prompt_cache,
)


# --------------------------------------------------------------------------- #
# Fakes: prompt_cache
# --------------------------------------------------------------------------- #
class FakeUnhashableEmbeds:
    """Stand-in for a ``torch.Tensor`` passed as ``prompt_embeds``: explicitly
    unhashable (real tensors disable ``__hash__`` because they override ``__eq__``
    elementwise) — exactly what should make ``prompt_cache`` bypass the cache."""

    __hash__ = None

    def __init__(self, tag):
        self.tag = tag


class FakePipeForPromptCache:
    """Stand-in pipeline exposing the real Flux2Klein ``encode_prompt`` signature
    (sub1s_spec.md §1.2/§4.G1): ``encode_prompt(prompt, device=None,
    num_images_per_prompt=1, prompt_embeds=None, max_sequence_length=512,
    text_encoder_out_layers=(9, 18, 27))``. Each *real* call returns a fresh,
    identity-comparable tuple so tests can tell a cache hit (same object) from a
    miss (new object) apart."""

    def __init__(self):
        self.calls = 0

    def encode_prompt(
        self,
        prompt,
        device=None,
        num_images_per_prompt=1,
        prompt_embeds=None,
        max_sequence_length=512,
        text_encoder_out_layers=(9, 18, 27),
    ):
        self.calls += 1
        if prompt_embeds is not None:
            return (prompt_embeds, object())
        return (object(), object())


class FakePipeNoEncodePrompt:
    """No ``encode_prompt`` at all -> exercises the warn + no-op path."""


# --------------------------------------------------------------------------- #
# Fakes: mod_cache
# --------------------------------------------------------------------------- #
class FakeTensor:
    """Minimal duck-typed stand-in for a torch tensor: exposes only ``.shape``
    (all ``_infer_batch_size`` needs), plus identity, so tests can tell a real
    compute (fresh object) from a cache hit (same object) apart."""

    def __init__(self, shape):
        self.shape = shape


class FakeModTarget:
    """Duck-typed stand-in for one of Flux2's step-pure submodules
    (``time_guidance_embed`` / ``*_modulation_*`` / ``norm_out.linear``): each real
    call returns a *fresh* ``FakeTensor`` (propagating the input's batch dim, so
    downstream fakes keep exercising the batch-size part of the memo key) and
    counts real invocations (i.e. NOT served from the memo)."""

    def __init__(self):
        self.call_count = 0

    def forward(self, x, *args, **kwargs):
        self.call_count += 1
        batch = x.shape[0] if getattr(x, "shape", None) else 1
        return FakeTensor(shape=(batch, 16))


class FakeNormOut:
    def __init__(self):
        self.linear = FakeModTarget()


class FakeTransformer:
    """Duck-typed stand-in mirroring the step-pure prefix of
    ``Flux2Transformer2DModel.forward`` (sub1s_spec.md §1.4): computes temb + the
    three modulation projections + ``norm_out.linear`` from ``(timestep,
    batch_size)`` alone, exactly like the real model."""

    def __init__(self):
        self.time_guidance_embed = FakeModTarget()
        self.double_stream_modulation_img = FakeModTarget()
        self.double_stream_modulation_txt = FakeModTarget()
        self.single_stream_modulation = FakeModTarget()
        self.norm_out = FakeNormOut()
        self.call_count = 0

    def forward(self, timestep, batch_size=1):
        self.call_count += 1
        t = FakeTensor(shape=(batch_size, 4))
        temb = self.time_guidance_embed.forward(t)
        img_mod = self.double_stream_modulation_img.forward(temb)
        txt_mod = self.double_stream_modulation_txt.forward(temb)
        single_mod = self.single_stream_modulation.forward(temb)
        out = self.norm_out.linear.forward(temb)
        return (temb, img_mod, txt_mod, single_mod, out)


class FakeTransformerBare:
    """No step-pure submodules at all -> mod_cache must be a full no-op."""

    def forward(self, *args, **kwargs):
        return object()


class FakeScheduler:
    """Stand-in for a FlowMatch-Euler-style scheduler: ``set_timesteps`` populates
    ``timesteps`` with one entry per inference step, called exactly once per
    generation (the reliable per-generation reset hook — sub1s_spec.md §2)."""

    def __init__(self):
        self.timesteps = []

    def set_timesteps(self, num_inference_steps, *args, **kwargs):
        self.timesteps = list(range(num_inference_steps))


class FakePipe:
    def __init__(self):
        self.transformer = FakeTransformer()
        self.scheduler = FakeScheduler()


class FakePipeBareTransformer:
    def __init__(self):
        self.transformer = FakeTransformerBare()
        self.scheduler = FakeScheduler()


def _advance_steps(pipe, num_steps, batch_size=1):
    """Run ``num_steps`` denoise steps (cond+uncond pair each) through the wrapped
    ``transformer.forward``, mirroring ``backbone_calls_per_step=2`` (separate-call
    CFG, sub1s_spec.md §1.1)."""
    results = []
    for _ in range(num_steps):
        cond = pipe.transformer.forward(timestep=0.5, batch_size=batch_size)
        uncond = pipe.transformer.forward(timestep=0.5, batch_size=batch_size)
        results.append((cond, uncond))
    return results


# --------------------------------------------------------------------------- #
# Registration
# --------------------------------------------------------------------------- #
def test_prompt_cache_is_registered():
    assert "prompt_cache" in lvmo.available_levers().get("cacher", [])


def test_mod_cache_is_registered():
    assert "mod_cache" in lvmo.available_levers().get("cacher", [])


def test_prompt_cache_lever_metadata():
    lever = lvmo.get_lever("cacher", "prompt_cache")
    assert lever.config_cls is lvmo.PromptCache
    assert lever.status == "stable"
    assert lever.supported_torch == ">=2.8"


def test_mod_cache_lever_metadata():
    lever = lvmo.get_lever("cacher", "mod_cache")
    assert lever.config_cls is lvmo.ModCache
    assert lever.status == "stable"
    assert lever.supported_torch == ">=2.8"


# --------------------------------------------------------------------------- #
# Config defaults + round-trip
# --------------------------------------------------------------------------- #
def test_prompt_cache_config_defaults():
    cfg = lvmo.PromptCache()
    assert cfg.category == "cacher"
    assert cfg.lever_name == "prompt_cache"
    assert cfg.max_entries == 32


def test_mod_cache_config_defaults():
    cfg = lvmo.ModCache()
    assert cfg.category == "cacher"
    assert cfg.lever_name == "mod_cache"
    assert cfg.cache_norm_out is True
    assert cfg.backbone_calls_per_step == 2   # overridden default (separate-call CFG)
    assert cfg.cache_interval == 3             # inherited from CacherConfig
    assert cfg.start_step == 0
    assert cfg.end_step is None


def test_config_round_trips_with_both_levers_as_extras(tmp_path):
    cfg = lvmo.OptimizationConfig(
        extras=[lvmo.PromptCache(max_entries=16), lvmo.ModCache(cache_norm_out=False)]
    )
    path = tmp_path / "cfg.json"
    cfg.save(str(path))
    reloaded = lvmo.OptimizationConfig.load(str(path))
    assert reloaded.to_dict() == cfg.to_dict()
    assert {e.lever_name for e in reloaded.extras} == {"prompt_cache", "mod_cache"}
    pc = next(e for e in reloaded.extras if e.lever_name == "prompt_cache")
    mc = next(e for e in reloaded.extras if e.lever_name == "mod_cache")
    assert isinstance(pc, lvmo.PromptCache) and pc.max_entries == 16
    assert isinstance(mc, lvmo.ModCache) and mc.cache_norm_out is False


# --------------------------------------------------------------------------- #
# Behavior: prompt_cache
# --------------------------------------------------------------------------- #
def test_prompt_cache_same_args_hit_cache_once():
    pipe = FakePipeForPromptCache()
    apply_prompt_cache(pipe)
    r1 = pipe.encode_prompt("", device="cuda", max_sequence_length=512)
    r2 = pipe.encode_prompt("", device="cuda", max_sequence_length=512)
    assert pipe.calls == 1
    assert r1 is r2  # identical returned object, not just equal


def test_prompt_cache_str_and_single_element_list_share_a_key():
    # encode_prompt does `prompt = [prompt] if isinstance(prompt, str) else prompt`
    # internally, so a bare string and the equivalent 1-element list are the same
    # logical request and must hit the same cache entry (sub1s_spec.md §4.G1).
    pipe = FakePipeForPromptCache()
    apply_prompt_cache(pipe)
    r1 = pipe.encode_prompt("a cat")
    r2 = pipe.encode_prompt(["a cat"])
    assert pipe.calls == 1
    assert r1 is r2


def test_prompt_cache_different_args_miss_cache():
    pipe = FakePipeForPromptCache()
    apply_prompt_cache(pipe)
    pipe.encode_prompt("a cat", device="cuda")
    pipe.encode_prompt("a dog", device="cuda")
    assert pipe.calls == 2

    pipe.encode_prompt("a cat", device="cuda", max_sequence_length=256)
    assert pipe.calls == 3  # same prompt, different max_sequence_length -> new key


def test_prompt_cache_unhashable_prompt_embeds_bypasses_cache():
    pipe = FakePipeForPromptCache()
    helper = apply_prompt_cache(pipe)
    embeds = FakeUnhashableEmbeds("x")

    pipe.encode_prompt("", prompt_embeds=embeds)
    pipe.encode_prompt("", prompt_embeds=embeds)

    assert pipe.calls == 2          # never cached: both were real calls
    assert helper.misses == 0
    assert helper.hits == 0
    assert helper.bypassed == 2


def test_prompt_cache_lru_eviction_drops_least_recently_used():
    pipe = FakePipeForPromptCache()
    apply_prompt_cache(pipe, max_entries=2)

    pipe.encode_prompt("a")
    pipe.encode_prompt("b")
    assert pipe.calls == 2  # cache: [a, b]

    pipe.encode_prompt("c")  # cache full -> evicts least-recently-used "a"
    assert pipe.calls == 3  # cache: [b, c]

    pipe.encode_prompt("a")  # "a" was evicted -> recompute; evicts "b" now
    assert pipe.calls == 4  # cache: [c, a]

    pipe.encode_prompt("c")  # "c" still cached -> hit
    assert pipe.calls == 4

    pipe.encode_prompt("b")  # "b" was evicted -> recompute
    assert pipe.calls == 5


def test_prompt_cache_missing_encode_prompt_warns_and_noops():
    pipe = FakePipeNoEncodePrompt()
    with pytest.warns(UserWarning, match="no 'encode_prompt'"):
        helper = apply_prompt_cache(pipe)
    assert helper is None


def test_disable_prompt_cache_restores_original_behavior():
    pipe = FakePipeForPromptCache()
    apply_prompt_cache(pipe)
    pipe.encode_prompt("a")
    pipe.encode_prompt("a")
    assert pipe.calls == 1  # cached

    disable_prompt_cache(pipe)
    assert not hasattr(pipe, "_lvmo_prompt_cache")

    pipe.encode_prompt("a")
    pipe.encode_prompt("a")
    assert pipe.calls == 3  # caching wrapper is gone -> both are real calls


def test_prompt_cache_lever_via_registry():
    pipe = FakePipeForPromptCache()
    lever = lvmo.get_lever("cacher", "prompt_cache")
    result = lever.apply(pipe, lvmo.PromptCache(max_entries=4), ctx=None)
    assert result is pipe
    assert isinstance(pipe._lvmo_prompt_cache, PromptCacheHelper)
    pipe.encode_prompt("x")
    pipe.encode_prompt("x")
    assert pipe.calls == 1


# --------------------------------------------------------------------------- #
# Behavior: mod_cache
# --------------------------------------------------------------------------- #
def test_mod_cache_cond_and_uncond_share_the_same_step_memo():
    pipe = FakePipe()
    apply_mod_cache(pipe, backbone_calls_per_step=2)
    pipe.scheduler.set_timesteps(4)
    tgt = pipe.transformer.time_guidance_embed

    results = _advance_steps(pipe, num_steps=4)

    # One real compute per step (4), not per call (8) -- cond/uncond of a step
    # share a timestep and therefore a memo entry.
    assert tgt.call_count == 4
    for cond, uncond in results:
        assert cond[0] is uncond[0]  # temb: identical object
        assert cond[1] is uncond[1]  # double_stream_mod_img: identical object
        assert cond[4] is uncond[4]  # norm_out.linear output: identical object


def test_mod_cache_same_schedule_second_generation_is_all_hits():
    pipe = FakePipe()
    apply_mod_cache(pipe, backbone_calls_per_step=2)
    tgt = pipe.transformer.time_guidance_embed

    pipe.scheduler.set_timesteps(4)
    gen1 = _advance_steps(pipe, num_steps=4)
    assert tgt.call_count == 4

    pipe.scheduler.set_timesteps(4)  # identical schedule -> a new "generation"
    gen2 = _advance_steps(pipe, num_steps=4)
    assert tgt.call_count == 4  # unchanged: every call this generation was a hit

    # Memos persist across generations by design (sub1s_spec.md §4.G2) -> the
    # exact same objects from generation 1 are handed back in generation 2.
    for (c1, u1), (c2, u2) in zip(gen1, gen2):
        assert c1[0] is c2[0]
        assert u1[0] is u2[0]


def test_mod_cache_changed_schedule_recomputes():
    pipe = FakePipe()
    apply_mod_cache(pipe, backbone_calls_per_step=2)
    tgt = pipe.transformer.time_guidance_embed

    pipe.scheduler.set_timesteps(4)
    _advance_steps(pipe, num_steps=4)
    assert tgt.call_count == 4

    pipe.scheduler.set_timesteps(6)  # different (num_steps, endpoints) -> new key
    _advance_steps(pipe, num_steps=6)
    assert tgt.call_count == 4 + 6  # every step of the new schedule is a fresh compute


def test_mod_cache_batch_size_is_part_of_the_memo_key():
    pipe = FakePipe()
    apply_mod_cache(pipe, backbone_calls_per_step=2)
    pipe.scheduler.set_timesteps(2)
    tgt = pipe.transformer.time_guidance_embed

    # Same step_index (0, since backbone_calls_per_step=2 keeps both calls in the
    # same step), different batch_size -> must be distinct entries. This is what
    # lets BatchedCfg's batch-2 shapes get their own entry transparently, with no
    # special-casing (sub1s_spec.md §4.G2 CFG subtlety).
    pipe.transformer.forward(timestep=0.5, batch_size=1)
    pipe.transformer.forward(timestep=0.5, batch_size=2)
    assert tgt.call_count == 2  # both were real computes, not a hit


def test_mod_cache_schedule_memo_cap_evicts_oldest():
    pipe = FakePipe()
    apply_mod_cache(pipe, backbone_calls_per_step=1)
    tgt = pipe.transformer.time_guidance_embed

    # 5 distinct schedules; the memo cap is 4 -> the first is evicted.
    for n in (2, 3, 4, 5, 6):
        pipe.scheduler.set_timesteps(n)
        pipe.transformer.forward(timestep=0.1, batch_size=1)
    calls_before = tgt.call_count
    assert calls_before == 5

    pipe.scheduler.set_timesteps(2)  # oldest schedule -> was evicted -> recompute
    pipe.transformer.forward(timestep=0.1, batch_size=1)
    assert tgt.call_count == calls_before + 1

    pipe.scheduler.set_timesteps(6)  # most recent schedule -> still warm -> hit
    pipe.transformer.forward(timestep=0.1, batch_size=1)
    assert tgt.call_count == calls_before + 1  # unchanged


def test_mod_cache_no_targets_warns_and_full_noops():
    pipe = FakePipeBareTransformer()
    with pytest.warns(UserWarning, match="full no-op"):
        helper = apply_mod_cache(pipe)
    assert isinstance(helper, ModCacheHelper)
    assert helper.wrapped_names == []
    # Nothing was wrapped: the transformer's own forward is untouched.
    assert pipe.transformer.forward.__func__ is FakeTransformerBare.forward


def test_disable_mod_cache_restores_all_forwards():
    pipe = FakePipe()
    apply_mod_cache(pipe, backbone_calls_per_step=2)
    pipe.scheduler.set_timesteps(4)
    _advance_steps(pipe, num_steps=2)

    disable_mod_cache(pipe)
    assert not hasattr(pipe, "_lvmo_mod_cache")

    tgt = pipe.transformer.time_guidance_embed
    before = tgt.call_count

    # After disable, every call is real again -- no more memoization.
    pipe.transformer.forward(timestep=0.5, batch_size=1)
    pipe.transformer.forward(timestep=0.5, batch_size=1)
    assert tgt.call_count == before + 2
    assert pipe.transformer.forward.__func__ is FakeTransformer.forward


def test_mod_cache_lever_via_registry():
    pipe = FakePipe()
    lever = lvmo.get_lever("cacher", "mod_cache")
    result = lever.apply(pipe, lvmo.ModCache(backbone_calls_per_step=2), ctx=None)
    assert result is pipe
    assert isinstance(pipe._lvmo_mod_cache, ModCacheHelper)
