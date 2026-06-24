# Commands — testing, profiling, building

All commands assume you're in the repo root (`/home/gtm/2026/lvm-optimizer`).
The package uses a `src/` layout, so for uninstalled runs prefix with `PYTHONPATH=src`.

---

## 1. Import-check (no install, no torch needed)

```bash
PYTHONPATH=src python3 -c "import lvm_optimizer as lvmo; \
  print(lvmo.__version__); print(lvmo.available_levers()); print(lvmo.available_profiles())"
```

Expected: a version string, all four levers
(`{'cacher': ['fora'], 'compiler': ['aoti', 'compile'], 'sampler': ['olss']}`), and
`['balanced', 'max', 'quality']`.

## 2. Byte-compile everything (catch syntax errors fast)

```bash
python3 -m compileall -q src/lvm_optimizer tests && echo OK
```

## 3. Editable install

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev,quality]"        # dev: pytest/build/twine; quality: scikit-image
python -c "import lvm_optimizer as lvmo; print(lvmo.__version__)"
```

> Without a git tag the version is the setuptools-scm `fallback_version` (`0.0.0`).
> Tag first (`git init && git tag v0.1.0`) for a real version — see ../RELEASING.md.

---

## 4. Tests

Full suite (needs `pytest`, and torch for the lever-application paths):

```bash
pip install -e ".[dev]"
pytest -q                              # or: PYTHONPATH=src python -m pytest tests/ -q
pytest -q tests/test_smoke.py::test_incompatible_combo_errors    # one test
pytest -q -k "serial or recipe"        # by keyword
```

The smoke test (`tests/test_smoke.py`) uses a fake pipe and runs **without a GPU**:
lever-application failures (e.g. torch missing, or compiling a fake module) are caught,
recorded in `report()`, and rolled back, so `optimize()` still returns a pipe.

No-pytest fallback (torch-free sanity of the same assertions):

```bash
PYTHONPATH=src python3 - <<'PY'
import warnings; warnings.simplefilter("ignore")
import lvm_optimizer as lvmo
class FakePipe:
    def __init__(self): self.transformer=object(); self.scheduler=object()
    def __call__(self,*a,**k):
        class R: images=["img"]
        return R()
assert set(sum(lvmo.available_levers().values(),[])) >= {"olss","fora","compile","aoti"}
assert set(lvmo.available_profiles()) >= {"quality","balanced","max"}
assert lvmo.optimize(FakePipe(), profile="balanced") is not None
try:
    lvmo.Optimizer(lvmo.OptimizationConfig(caching=lvmo.Fora(), compile=lvmo.AOTI())).apply(FakePipe())
    raise SystemExit("FAIL")
except lvmo.IncompatibleLeversError: pass
print("smoke OK")
PY
```

---

## 5. Profiling

### 5a. Per-lever latency via the orchestrator report

```python
import torch
from diffusers import Flux2KleinPipeline
import lvm_optimizer as lvmo

pipe = Flux2KleinPipeline.from_pretrained(
    "black-forest-labs/FLUX.2-klein-4B", torch_dtype=torch.bfloat16).to("cuda")

opt = lvmo.Optimizer(lvmo.OptimizationConfig(compile=lvmo.Compile()), measure=True)
pipe = opt.apply(pipe)
import json; print(json.dumps(opt.report(), indent=2))   # latency_before/after/delta per lever
```

### 5b. Ad-hoc timing with the Profiler directly

```python
from lvm_optimizer.profiler import Profiler
pr = Profiler(warmup_runs=2, timed_runs=5).profile(
    pipe, prompt="a cyberpunk control room", height=1024, width=1024, steps=50)
print(pr.latency_ms, "ms (median);", pr.latencies_ms)
```

### 5c. Before/after A-B comparison

```python
base = Profiler(warmup_runs=1, timed_runs=5).profile(pipe).latency_ms
pipe = lvmo.optimize(pipe, profile="quality")          # compile-only
fast = Profiler(warmup_runs=2, timed_runs=5).profile(pipe).latency_ms
print(f"{base:.0f}ms -> {fast:.0f}ms  ({base/fast:.2f}x)")
```

> Always warmup before timing compiled/AOTI pipes — the first call pays JIT/autotune.
> `Profiler(warmup_runs>=1)` and `lvmo.warmup(pipe, ...)` both do this.

---

## 6. Quality gates (needs the `[quality]` extra for PSNR/SSIM)

```python
cfg = lvmo.OptimizationConfig(
    compile=lvmo.Compile(),
    quality_gate=lvmo.QualityGate(min_psnr=30.0, max_latency_ms=1500),
)
opt = lvmo.Optimizer(cfg, on_gate_fail="stop")   # or "skip"
pipe = opt.apply(pipe)
print(opt.report()["levers"])                    # see each lever's "gate" result
```

Latency-only gates (`max_latency_ms`) need no extra deps.

---

## 7. Save / load

```bash
# round-trip a config from the shell
PYTHONPATH=src python3 - <<'PY'
import lvm_optimizer as lvmo
cfg = lvmo.OptimizationConfig(sampler=lvmo.Olss(8), compile=lvmo.Compile(warmup=False))
cfg.save("cfg.json")
assert lvmo.OptimizationConfig.load("cfg.json").to_dict() == cfg.to_dict()
print("config round-trip OK")

opt = lvmo.Optimizer(cfg); opt.save_recipe("recipe.json")
print("recipe saved:", lvmo.Optimizer.load_recipe("recipe.json").config.active_levers())
PY
```

---

## 8. Real-model AOTI build (GPU)

```python
import torch
from diffusers import Flux2KleinPipeline
import lvm_optimizer as lvmo

pipe = Flux2KleinPipeline.from_pretrained(
    "black-forest-labs/FLUX.2-klein-4B", torch_dtype=torch.bfloat16).to("cuda")

# AOTI needs the transformer's forward kwargs to export (you provide them for now):
example_inputs = {"transformer": { ... forward kwargs: hidden_states=..., ... }}
cfg = lvmo.OptimizationConfig(
    compile=lvmo.AOTI(package_path="flux2_transformer.pt2"),
    example_inputs=example_inputs)
pipe = lvmo.Optimizer(cfg).apply(pipe)          # writes flux2_transformer.pt2 (+ .meta.json)
img = pipe("a cyberpunk control room", height=1024, width=1024,
           num_inference_steps=50, guidance_scale=4.0).images[0]
```

Artifacts: `flux2_transformer.pt2` and `flux2_transformer.pt2.meta.json` (records
torch/device for the load-time mismatch check). Both are git-ignored (`*.pt2`).

---

## 9. Build & publish (after your verification)

```bash
make version      # what setuptools-scm will use (tag first!)
make build        # python -m build -> dist/
make check        # twine check dist/*
make testpypi     # upload to TestPyPI
make pypi         # upload to PyPI
```

Full sequence (git init, tag, clean-venv smoke test) is in ../RELEASING.md.

---

## 10. Housekeeping

```bash
make clean                                              # rm dist/ build/ *.egg-info
find . -name __pycache__ -type d -prune -exec rm -rf {} +
rm -f *.pt2 *.pt2.meta.json cfg.json recipe.json        # stray local artifacts
```
