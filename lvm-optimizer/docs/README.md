# lvm-optimizer documentation

Documentation index for `lvm-optimizer` (import `lvm_optimizer`, alias `lvmo`).
The binding design spec is `../detailed_plan.md` (section-numbered §1–§13); these
docs describe what was actually built on top of it.

| Doc | What it covers |
| --- | --- |
| [USAGE.md](USAGE.md) | How to use the library — entry points, configs, profiles, gates, recipes, warmup. |
| [CODEBASE.md](CODEBASE.md) | Every file: what it does, what it contains, and how to modify it. |
| [COMMANDS.md](COMMANDS.md) | Copy-paste commands for import-checking, testing, profiling, building. |
| [TODO.md](TODO.md) | What is done and what is still pending (with owners). |

Other top-level docs: [../README.md](../README.md) (quickstart),
[../RELEASING.md](../RELEASING.md) (publish flow), [../detailed_plan.md](../detailed_plan.md) (spec).

## 30-second mental model

```
optimize(pipe, profile="balanced")          # 90% path: preset name -> config -> apply
        │
        ▼
Optimizer(config).apply(pipe)               # explicit path; same code underneath
        │
        ▼
Orchestrator                                 # the engine
  1. _check_compatibility()                  # §8 rules (e.g. fora+aoti -> error)
  2. _build_context()                        # hardware autodetect -> LeverContext
  3. for lever in config.active_levers():    # fixed order: sampler -> cacher -> compiler
        registry.get_lever(...).apply(pipe, cfg, ctx)
        (profile latency, evaluate quality gate, roll back on failure)
  4. report()                                # per-lever timings / gates / errors
```

Levers self-register via `@register_lever` when their module is imported (the
top-level `__init__` imports the `sampler`/`caching`/`compiler` subpackages). Each
lever imports its heavy backend (torch/diffusers) **inside** `apply()`, so
`import lvm_optimizer` stays cheap and torch-free.
