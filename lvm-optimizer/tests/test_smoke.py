"""Smoke test (plan §11). Runs without a GPU or model weights via a fake pipe.

Lever *application* failures (e.g. torch missing, or torch.compile on a fake module)
are caught by the orchestrator, recorded in report(), and rolled back — so
``optimize()`` returns a working pipe. Config-level incompatibilities (§8) are hard
errors raised before any lever runs.
"""

from __future__ import annotations

import pytest

import lvm_optimizer as lvmo


class FakePipe:
    def __init__(self):
        self.transformer = object()
        self.scheduler = object()

    def __call__(self, *a, **k):
        class R:
            images = ["img"]

        return R()


def test_registry_sees_all_four_levers():
    names = set(sum(lvmo.available_levers().values(), []))
    assert names >= {"olss", "fora", "compile", "aoti"}


def test_profiles_available():
    assert set(lvmo.available_profiles()) >= {"quality", "balanced", "max"}


def test_profile_path_returns_pipe():
    # compile lever no-ops / rolls back on the fake pipe; optimize returns a pipe.
    pipe = lvmo.optimize(FakePipe(), profile="balanced")
    assert pipe is not None


def test_ordering_compiler_is_terminal():
    cfg = lvmo.OptimizationConfig(
        sampler=lvmo.Olss(num_inference_steps=8),
        caching=lvmo.Fora(threshold=0.08),
        compile=lvmo.Compile(warmup=False),
    )
    order = [l.lever_name for l in cfg.active_levers()]
    assert order.index("compile") == len(order) - 1


def test_incompatible_combo_errors():
    with pytest.raises(Exception):
        lvmo.Optimizer(
            lvmo.OptimizationConfig(caching=lvmo.Fora(), compile=lvmo.AOTI())
        ).apply(FakePipe())


def test_config_serialization_round_trips(tmp_path):
    cfg = lvmo.OptimizationConfig(
        sampler=lvmo.Olss(num_inference_steps=8),
        caching=lvmo.Fora(threshold=0.08),
        compile=lvmo.Compile(warmup=False),
        quality_gate=lvmo.QualityGate(min_psnr=25.0),
    )
    path = tmp_path / "cfg.json"
    cfg.save(str(path))
    assert lvmo.OptimizationConfig.load(str(path)).to_dict() == cfg.to_dict()


def test_save_recipe_round_trips(tmp_path):
    opt = lvmo.Optimizer(
        lvmo.OptimizationConfig(
            sampler=lvmo.Olss(num_inference_steps=8), compile=lvmo.Compile(warmup=False)
        )
    )
    path = tmp_path / "recipe.json"
    opt.save_recipe(str(path))
    reloaded = lvmo.Optimizer.load_recipe(str(path))
    assert reloaded.config.to_dict() == opt.config.to_dict()


def test_report_records_levers():
    opt = lvmo.Optimizer(
        lvmo.OptimizationConfig(
            sampler=lvmo.Olss(), compile=lvmo.Compile(warmup=False)
        )
    )
    opt.apply(FakePipe())
    report = opt.report()
    assert report["ordering"] == ["sampler/olss", "compiler/compile"]
    assert {r["name"] for r in report["levers"]} == {"olss", "compile"}
