# lvm-optimizer-stub

API **skeleton** of `lvm-optimizer` (`lvmo`). The public surface is intact, but the
four levers are no-ops and the engine is minimal — no quality gates, rollback,
report, serialization, or hardware autodetect. Use it as a starting template.

```python
import lvm_optimizer as lvmo

lvmo.available_levers()      # {'cacher': ['fora'], 'compiler': ['aoti', 'compile'], 'sampler': ['olss']}
lvmo.available_profiles()    # ['balanced', 'max', 'quality']

pipe = lvmo.optimize(pipe, profile="balanced")   # applies levers in order; all no-op
# or:
cfg = lvmo.OptimizationConfig(sampler=lvmo.Olss(8), compile=lvmo.Compile())
pipe = lvmo.Optimizer(cfg).apply(pipe)
```

## What's here

```
src/lvm_optimizer/
├── __init__.py        public API surface
├── registry.py        @register_lever, Lever, get_lever, available_levers
├── config.py          LeverConfig + Olss/Fora/Compile/AOTI, QualityGate, OptimizationConfig
├── orchestrator.py    minimal apply-in-order engine (+ IncompatibleLeversError, LeverContext)
├── optimizer.py       Optimizer + optimize()
├── profiles.py        quality / balanced / max
├── profiler.py        Profiler / ProfileResult (timing utility)
├── warmup.py          warmup() utility
├── sampler/olss.py    STUB lever
├── caching/fora.py    STUB lever
└── compiler/{compile,aoti}.py   STUB levers
```

## To implement

Fill in `return pipe` bodies in the lever files, and flesh out
`orchestrator.py`/`config.py` (gates, rollback, report, serialization) as needed. See
the full `lvm-optimizer` repo for a complete reference implementation.

## Import-check

```bash
PYTHONPATH=src python3 -c "import lvm_optimizer as lvmo; print(lvmo.available_levers())"
```
