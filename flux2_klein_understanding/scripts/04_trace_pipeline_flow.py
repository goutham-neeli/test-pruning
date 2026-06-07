#!/usr/bin/env python
"""
04_trace_pipeline_flow.py — instrument Flux2KleinPipeline.__call__ and run a
real (short) generation, logging every stage with tensor shapes/dtypes/devices:

    prompt -> _get_qwen3_prompt_embeds -> encode_prompt -> prepare_latents
           -> [per step: transformer(cond) (+ transformer(uncond) if CFG)
                         -> scheduler.step] -> unpack -> vae.decode -> image

This needs the real weights and (realistically) the GPU. Keep steps small; we
only want the control-flow + shape map, not a pretty image.

Usage:
    python 04_trace_pipeline_flow.py
    python 04_trace_pipeline_flow.py --height 512 --width 512 --steps 2 --guidance-scale 4.0
    python 04_trace_pipeline_flow.py --steps 1 --guidance-scale 1.0 --out reports/pipeline_trace.txt
"""

from __future__ import annotations

import argparse

import common

EVENTS: list[str] = []


def log(stage: str, msg: str) -> None:
    line = f"[{stage}] {msg}"
    EVENTS.append(line)
    print(line)


def wrap_method(obj, attr, stage, log_in=True):
    """Wrap a bound method so its kwargs (and output) shapes get logged."""
    orig = getattr(obj, attr)

    def wrapper(*args, **kwargs):
        if log_in and kwargs:
            shown = {k: common.shape_repr(v) for k, v in kwargs.items() if not k.startswith("_")}
            log(stage, f"call {attr}({shown})")
        out = orig(*args, **kwargs)
        log(stage, f"-> {attr} returned {common.shape_repr(out)}")
        return out

    setattr(obj, attr, wrapper)
    return orig


def install_transformer_hooks(transformer):
    counter = {"n": 0}

    def pre_hook(module, args, kwargs):
        counter["n"] += 1
        shown = {k: common.shape_repr(v) for k, v in kwargs.items() if k != "joint_attention_kwargs"}
        log("transformer", f"forward #{counter['n']} inputs: {shown}")

    def post_hook(module, args, kwargs, output):
        log("transformer", f"forward #{counter['n']} output: {common.shape_repr(output)}")

    h1 = transformer.register_forward_pre_hook(pre_hook, with_kwargs=True)
    h2 = transformer.register_forward_hook(post_hook, with_kwargs=True)
    return [h1, h2]


def main() -> None:
    import torch

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompt", type=str, default="a red fox in a snowy forest, cinematic")
    ap.add_argument("--height", type=int, default=512)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--guidance-scale", type=float, default=4.0, help=">1 triggers CFG = 2 transformer calls/step")
    ap.add_argument("--max-seq-len", type=int, default=512)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    dtype = getattr(torch, args.dtype)
    log("setup", f"loading Flux2KleinPipeline on {args.device} ({args.dtype}) ...")
    pipe = common.build_pipeline(dtype=dtype, device=args.device)
    log("setup", f"is_distilled={getattr(pipe.config, 'is_distilled', None)}  "
                 f"vae_scale_factor={pipe.vae_scale_factor}")

    # Wrap stage methods (instance-level so we don't touch other pipelines).
    wrap_method(pipe, "encode_prompt", "text")
    wrap_method(pipe, "prepare_latents", "latents")
    wrap_method(pipe, "_unpack_latents_with_ids", "unpack", log_in=False)
    wrap_method(pipe.scheduler, "step", "scheduler", log_in=False)
    wrap_method(pipe.vae, "decode", "vae", log_in=False)
    # _get_qwen3_prompt_embeds is a staticmethod; shadow it with an instance attr.
    wrap_method(pipe, "_get_qwen3_prompt_embeds", "qwen3")
    handles = install_transformer_hooks(pipe.transformer)

    log("run", f"prompt={args.prompt!r}  {args.height}x{args.width}  steps={args.steps}  "
               f"guidance_scale={args.guidance_scale}")

    def cb(pipe_, i, t, kw):
        log("loop", f"after step {i}: latents={common.shape_repr(kw.get('latents'))}  t={float(t):.4f}")
        return kw

    out = pipe(
        prompt=args.prompt,
        height=args.height,
        width=args.width,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance_scale,
        max_sequence_length=args.max_seq_len,
        output_type="pil",
        callback_on_step_end=cb,
        callback_on_step_end_tensor_inputs=["latents"],
    )

    for h in handles:
        h.remove()

    img = out.images[0]
    log("done", f"final image: {img.size} ({img.mode})")

    if args.out:
        path = common.Path(args.out)
        common.ensure_dir(path.parent if str(path.parent) not in ("", ".") else common.REPORTS_DIR)
        with open(path, "w") as f:
            f.write("\n".join(EVENTS) + "\n")
        print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
