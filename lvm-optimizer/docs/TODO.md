# To-Do

Status as of 2026-06-21. The maintainer owns the remaining items ("I will take care
of remaining action items"). `detailed_plan.md` is the spec; section refs are to it.

## Status summary

- ✅ `detailed_plan.md` §10 tasks **1–13** implemented (scaffold → registry → config →
  hardware → profiler → warmup → orchestrator → optimizer/profiles → stubs →
  compile → aoti → `__init__` → tests).
- ✅ §13.4 recipe persistence (`Optimizer.save_recipe`/`load_recipe`, `Lever.serializable`).
- ✅ compile regional path forwards `mode`/`dynamic`. (§13.5 torch/CUDA preflight was
  added then **removed for now** — levers just `import torch`; re-add later.)
- ✅ Release tooling (`Makefile`, `RELEASING.md`), docs (`docs/`).
- ⏳ Validated **torch-free only** (no torch/GPU on the build box). Everything below
  needs a GPU box or maintainer algorithm work.

---

## 1. Maintainer algorithm work (the real remaining engineering)

- [ ] **Implement OLSS** — `src/lvm_optimizer/sampler/olss.py` (§6.1). Fit subspace
      coeffs, install the reduced schedule on `pipe.scheduler`/patch the denoise loop;
      use `cfg.num_inference_steps`, `cfg.num_basis`. Runs before caching. Remove the
      `# TODO(maintainer)` and consider flipping `status` from `experimental` to `stable`.
- [ ] **Implement FORA** — `src/lvm_optimizer/caching/fora.py` (§6.2). Forward hooks on
      `pipe.transformer` blocks reusing cached outputs every `cfg.cache_interval` steps.

## 2. GPU validation (can't run on the build box — no torch/diffusers/GPU)

- [ ] **compile lever** end-to-end on a real Klein pipe: regional compile, `fullgraph=True`
      graph breaks, VAE compile, warmup. (`lvmo.optimize(pipe, profile="quality")`.)
- [ ] **aoti lever** end-to-end: `torch.export` → `aoti_compile_and_package` → load →
      `AOTIRunner`. Most likely tweak spots:
  - [ ] the `config.example_inputs["transformer"]` kwargs you pass match the **live**
        `Flux2Transformer2DModel.forward` (shapes/dtypes; `guidance=None`,
        `return_dict=False`; the id tensors `.contiguous()`).
  - [ ] **Input-builder module** (deferred): re-add automatic example-input building so
        callers don't hand-write `example_inputs`.
  - [ ] `AOTIRunner._invoke` call convention (kwargs vs positional for the loaded package).
  - [ ] `.pt2` + `.pt2.meta.json` sidecar written and the mismatch check fires as intended.
- [ ] **Run `pytest`** in a torch env (`pip install -e ".[dev]" && pytest -q`).
- [ ] (Optional) Real-model integration smoke from §11 / `docs/COMMANDS.md` §8.

## 3. Packaging / release (maintainer does the run)

- [ ] `git init` + first tag (`v0.1.0`) so setuptools-scm yields a real version.
- [ ] `make build` → `make check` → `make testpypi` → clean-venv smoke → `make pypi`.
      (Full sequence in `../RELEASING.md`.)

## 4. Open design decisions (deferred)

- [ ] **`profile="max"` currently hard-errors** (it's `olss+fora+aoti`; §8 forbids
      `fora+aoti`). Decide: keep §8 enforcement (max stays unusable until FORA is
      `torch.export`-safe), make FORA export-compatible, or relax the §8 rule. If FORA
      becomes export-safe, also update `orchestrator._check_compatibility`.

## 5. Nice-to-have / not requested (left out by decision)

- [ ] AOTI `dynamic_shapes` auto-derivation (currently warns + exports static).
- [ ] Re-add compiler **preflight** (torch presence → `MissingBackendError`, torch
      `<2.8` warning, off-CUDA warning) — removed for now; levers just `import torch`.
- [ ] Automatic **example-input building** so callers don't hand-write `config.example_inputs`.
- [ ] Per-lever reversible rollback (v1 rollback is whole-pipeline, reference-based —
      in-place mutations from future olss/fora hooks aren't undone; §5.3 note).
- [ ] GitHub Actions trusted-publishing workflow (explicitly skipped for now).
- [ ] Extend `tests/` beyond the smoke stub (GPU/integration tests) once on hardware.

---

## Known limitations (documented behavior, not bugs)

- Lever **apply** failures are caught → recorded in `report()` → rolled back (not
  re-raised); only config-level incompatibilities (§8) hard-error. So `optimize()` can
  return an unoptimized pipe — check `report()`.
- `import lvm_optimizer` is torch-free; the levers need torch/diffusers at `apply()` time.
- A `.pt2` is tied to the torch/CUDA it was built with (sidecar records this and warns).
