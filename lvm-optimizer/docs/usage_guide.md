# Usage guide — API calls

Concise call reference for `lvm_optimizer` (`lvmo`). For prose/explanations see
[USAGE.md](USAGE.md).

```python
import lvm_optimizer as lvmo
```

## Optimize (one-shot)

```python
pipe = lvmo.optimize(pipe)                                   # default profile "balanced"
pipe = lvmo.optimize(pipe, profile="quality")               # "quality"|"lossless"|"balanced"|"max"
pipe = lvmo.optimize(pipe, config=cfg)                       # explicit config (wins over profile)
pipe = lvmo.optimize(pipe, profile="quality", device="cuda")# **overrides set OptimizationConfig fields
pipe = lvmo.optimize(pipe, profile="quality", measure=True) # also profile per-lever latency
pipe, report = lvmo.optimize(pipe, profile="quality", return_report=True)
pipe = lvmo.optimize(pipe, on_gate_fail="skip")             # "stop" (default) | "skip"
```

## Optimize (explicit, reusable)

```python
opt = lvmo.Optimizer(cfg)                                   # *, on_gate_fail="stop", measure=False
pipe = opt.apply(pipe)
report = opt.report()
opt.save_recipe("recipe.json")
opt2 = lvmo.Optimizer.load_recipe("recipe.json")           # **kwargs forwarded to ctor
```

## Config

```python
cfg = lvmo.OptimizationConfig(
    sampler=lvmo.Olss(num_inference_steps=8, num_basis=4),                  # STUB (no-op)
    caching=lvmo.Fora(cache_interval=3, start_step=0, backbone_calls_per_step=1),
    compile=lvmo.Compile(mode="max-autotune", fullgraph=True, dynamic=False,
                         regional=True, targets=["transformer"],
                         warmup=True, warmup_runs=2),
    # compile=lvmo.AOTI(package_path="transformer.pt2", max_autotune=True,
    #                   dynamic_shapes=False, warmup=True, warmup_runs=2),
    quality_gate=lvmo.QualityGate(min_psnr=25.0, min_ssim=None,
                                  max_latency_ms=None,
                                  reference_prompt="a photo of a cat, high detail"),
    device=None,                                                            # None => autodetect
    example_inputs=None,                                                    # see below
)

cfg.active_levers()                 # enabled levers, in run order
cfg.resolve_example_inputs()        # example_inputs, else the hardcoded default (stored)
cfg.to_dict(); lvmo.OptimizationConfig.from_dict(d)
cfg.save("cfg.json"); lvmo.OptimizationConfig.load("cfg.json")
```

Any config field also takes `enabled=False` to keep it but skip it.

## Example inputs (warmup / AOTI export)

```python
example_inputs = {
    "transformer": {"hidden_states": ..., "encoder_hidden_states": ..., "timestep": ...,
                    "img_ids": ..., "txt_ids": ..., "guidance": None, "return_dict": False},
    "vae.decode": (latent,),        # only if you compile "vae.decode"
}
lvmo.optimize(pipe, profile="quality", example_inputs=example_inputs)
# If omitted, lvmo.config.default_example_inputs() (FLUX.2 transformer, 1024², bf16) is used.
```

## Profiles

```python
lvmo.available_profiles()           # ['balanced', 'lossless', 'max', 'quality']
```

## Report (dict)

```python
report["ordering"]      # ["sampler/olss", "cacher/fora", "compiler/compile"]
report["applied"]       # levers kept
report["rolled_back"]   # levers that failed and were reverted
report["errors"]        # [{"lever": ..., "error": ...}]
report["levers"]        # full per-lever detail (timings, gate, error)
```

## Registry / levers

```python
lvmo.available_levers()             # {category: [names]}
lvmo.get_lever("cacher", "fora")    # -> Lever(category, name, apply, config_cls, status, ...)

@lvmo.register_lever(category="cacher", name="myc", config_cls=MyConfig,
                     status="stable", supported_torch=">=2.8", serializable=True)
def my_lever(pipe, cfg, ctx):
    return pipe
```

## Hardware / warmup / errors

```python
hw = lvmo.detect()                  # HardwareInfo(device, cc, dtype, name); hw.sm; hw.torch_dtype()
lvmo.warmup(pipe, num_runs=2, height=1024, width=1024, steps=4)   # pipe-level manual warmup

lvmo.MissingBackendError            # missing optional backend (quality gate)
lvmo.IncompatibleLeversError        # §8 combo rejected (e.g. fora + aoti)
lvmo.__version__
```
