"""pipeline/batched_cfg.py — batch cond+uncond into one transformer call
(sub1s_spec.md §4.B2).

Under separate-call classifier-free guidance the Flux2-Klein denoise loop makes
**two** sequential ``self.transformer(...)`` calls per step: cond (batch B), then
uncond (batch B), combined as ``neg + guidance_scale * (pos - neg)``
(``pipeline_flux2_klein.py`` L842-869). Because prompts are always padded to a
fixed 512 tokens (``tokenizer_max_length=512``) and the uncond prompt is always the
constant ``""``, cond and uncond embeds/``txt_ids`` are always **shape-identical**,
and ``txt_ids`` (purely positional — ``arange(seq_len)``, no prompt content) are
**value-identical** too (sub1s_spec.md §1.2). That means stacking cond and uncond
into a single batch-2B forward computes the exact same two forwards the original
loop computes, just launched once instead of twice: **no approximation, no
numerical difference** (beyond ordinary batch-dim-invariant kernel behavior) —
exactly lossless, unlike :mod:`caching.cfgcache`'s near-lossless uncond reuse.

Mechanism (patch the denoise-loop callsite, not any single module): swap the
pipe *instance's* class to a dynamically created subclass whose only override is
``__call__`` = :func:`_batched_call`, a copy of ``Flux2KleinPipeline.__call__``'s
structure (comments below mark which source line range each block mirrors) with
the two per-step transformer calls merged into one. Instance-level monkeypatching
of ``__call__`` does not work here — ``pipe(...)`` resolves special methods on the
*type*, so only a class-level swap is visible (the same reason
:mod:`caching.fora` hooks ``scheduler.set_timesteps`` instead of ``pipe.__call__``).

Two independent safety nets, per sub1s_spec.md §4.B2:

1. **At apply time** (:func:`apply_batched_cfg`): only patch pipes that look like
   a ``Flux2KleinPipeline`` (class name contains ``"Flux2Klein"``, or duck-typed
   ``transformer``/``scheduler``/``do_classifier_free_guidance``) — else warn and
   no-op. This still lets the guard pass for a structurally-similar custom
   pipeline (e.g. the deployment target's ``InOutPipeline``, which *is* a
   ``Flux2KleinPipeline`` subclass) whose ``__call__`` has actually been extended
   with new parameters (e.g. ControlNet inputs) this mirror doesn't know about —
   which is exactly what the second safety net catches:
2. **At call time** (:func:`_batched_call`): the *original* class's ``__call__``
   signature is introspected on every call; if it carries any parameter this
   module doesn't mirror, the call transparently falls back to the original
   (unbatched, but feature-complete) implementation, with a warning. This is why
   ``docs/levers/cfg.md`` documents a copy-paste porting guide instead of
   promising this lever auto-upgrades a custom ``InOutPipeline`` — it won't
   silently drop ControlNet/LoRA-adapter arguments, it'll just stop batching for
   that call.

Duplicating pipeline source is acceptable only because the vendored diffusers tree
is version-pinned (same rationale as ``caching/stepcache.py``, sub1s_spec.md
§4.F1). torch/diffusers are imported only inside :func:`_batched_call`, never at
module top, so importing this module stays cheap (plan §13.1).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, ClassVar

from ..config import PipelineConfig
from ..registry import register_lever

# The Flux2KleinPipeline.__call__ parameters this module knows how to mirror
# (pipeline_flux2_klein.py L609-629). Any call whose *original* signature carries a
# parameter outside this set falls back to the unbatched original (module
# docstring, safety net 2).
_SUPPORTED_CALL_KWARGS = frozenset(
    {
        "image",
        "prompt",
        "height",
        "width",
        "num_inference_steps",
        "sigmas",
        "guidance_scale",
        "num_images_per_prompt",
        "generator",
        "latents",
        "prompt_embeds",
        "negative_prompt_embeds",
        "output_type",
        "return_dict",
        "attention_kwargs",
        "callback_on_step_end",
        "callback_on_step_end_tensor_inputs",
        "max_sequence_length",
        "text_encoder_out_layers",
    }
)


@dataclass
class BatchedCfg(PipelineConfig):
    lever_name: ClassVar[str] = "batched_cfg"
    # No extra fields: this lever is a pure denoise-loop-structure rewrite, not a
    # tunable knob (unlike cfg_cache, its near-lossless sibling).


@register_lever(
    category="pipeline",
    name="batched_cfg",
    config_cls=BatchedCfg,
    status="experimental",
    supported_torch=">=2.8",
)
def batched_cfg(pipe, cfg: BatchedCfg, ctx):
    """Install the batched cond+uncond CFG denoise loop on ``pipe`` (see
    :func:`apply_batched_cfg`).

    Exactly lossless (module docstring). No-op (warn) with ``cfg_cache`` installed —
    there is no separate uncond call left for it to skip (orchestrator pre-wired
    warning, sub1s_spec.md §5); any other active cacher's ``backbone_calls_per_step``
    must be set to 1 once this lever is active (docs/levers/cfg.md documents this).
    """
    apply_batched_cfg(pipe)
    return pipe


def _looks_like_flux2_klein(pipe: Any) -> bool:
    """Best-effort structural check (sub1s_spec.md §4.B2 guard).

    Checks the *class* for ``do_classifier_free_guidance`` (a ``@property``)
    rather than the instance, so this never triggers the property getter itself
    (which reads ``self._guidance_scale`` — unset before the first ``__call__``,
    so an instance-level ``hasattr`` probe would spuriously return ``False``).
    """
    if "Flux2Klein" in type(pipe).__name__:
        return True
    return (
        hasattr(pipe, "transformer")
        and hasattr(pipe, "scheduler")
        and hasattr(type(pipe), "do_classifier_free_guidance")
    )


def apply_batched_cfg(pipe: Any) -> Any:
    """
    Patch ``pipe``'s denoise loop to batch cond+uncond into one transformer call
    per step.

    Best-effort: pipes that don't look like a ``Flux2KleinPipeline`` (module-level
    :func:`_looks_like_flux2_klein`) are returned unchanged with a warning — never
    raises (sub1s_spec.md §2). Idempotent: calling this twice on an
    already-patched pipe is a no-op.

    Parameters
    ----------
    pipe : Any
        The diffusers pipeline to patch in place.

    Returns
    -------
    Any
        ``pipe`` (patched in place when eligible; unchanged otherwise).
    """
    if not _looks_like_flux2_klein(pipe):
        warnings.warn(
            "batched_cfg: pipe does not look like a Flux2KleinPipeline (class "
            f"name {type(pipe).__name__!r} doesn't contain 'Flux2Klein', and it "
            "is missing one of `transformer`/`scheduler`/"
            "`do_classifier_free_guidance`); skipping (no-op). Port the pattern in "
            "docs/levers/cfg.md to your custom pipeline instead.",
            stacklevel=2,
        )
        return pipe

    if hasattr(pipe, "_lvmo_orig_class"):
        return pipe  # already applied

    cls = type(pipe)
    pipe._lvmo_orig_class = cls
    batched_cls = type(f"Batched{cls.__name__}", (cls,), {"__call__": _batched_call})
    pipe.__class__ = batched_cls
    return pipe


def disable_batched_cfg(pipe: Any) -> None:
    """
    Restore ``pipe``'s original class (undoes :func:`apply_batched_cfg`).

    Parameters
    ----------
    pipe : Any
        The diffusers pipeline ``batched_cfg`` was applied to.
    """
    orig_cls = getattr(pipe, "_lvmo_orig_class", None)
    if orig_cls is None:
        return
    pipe.__class__ = orig_cls
    del pipe._lvmo_orig_class


def _batched_call(self, *args: Any, **kwargs: Any):
    """Drop-in replacement for ``Flux2KleinPipeline.__call__``
    (``pipeline_flux2_klein.py`` L609-918), batching the cond+uncond CFG forward.

    Every block below is commented with the source line range it mirrors, so this
    can be re-diffed against the vendored file if it's ever updated. Only the CFG
    transformer-call section (original L842-869) actually changes: one batch-2B
    forward replaces the two batch-B forwards, when cond/uncond ``txt_ids`` agree
    in shape (module docstring safety net 2 covers signature drift; this covers a
    per-generation shape mismatch, which fact sub1s_spec.md §1.2 says never
    happens for this pipeline, but is checked rather than assumed). Everything
    else — argument handling, ``image``/``image_latents`` prep, the timesteps loop
    shell, the final decode/postprocess — is copied faithfully.
    """
    import inspect

    import numpy as np
    import torch

    orig_call = self._lvmo_orig_class.__call__

    # Bind against the ORIGINAL __call__'s signature (not a hardcoded copy) so
    # positional/keyword calls resolve exactly like the real pipeline, and so a
    # signature change (new parameter on a diffusers upgrade, or a custom
    # subclass like InOutPipeline extending __call__) is detected below instead
    # of being silently mis-parsed.
    try:
        sig = inspect.signature(orig_call)
        bound = sig.bind(self, *args, **kwargs)
        bound.apply_defaults()
    except TypeError:
        warnings.warn(
            "batched_cfg: could not bind call arguments against "
            f"{self._lvmo_orig_class.__name__}.__call__; falling back to the "
            "unbatched implementation for this call.",
            stacklevel=2,
        )
        return orig_call(self, *args, **kwargs)

    param_names = set(sig.parameters) - {"self"}
    if not param_names <= _SUPPORTED_CALL_KWARGS:
        warnings.warn(
            f"batched_cfg: {self._lvmo_orig_class.__name__}.__call__ has "
            f"parameter(s) {sorted(param_names - _SUPPORTED_CALL_KWARGS)} this "
            "batched loop does not mirror; falling back to the unbatched "
            "implementation for this call. Port the batching pattern by hand "
            "(docs/levers/cfg.md) if you need both.",
            stacklevel=2,
        )
        return orig_call(self, *args, **kwargs)

    a = dict(bound.arguments)
    a.pop("self", None)
    image = a["image"]
    prompt = a["prompt"]
    height = a["height"]
    width = a["width"]
    num_inference_steps = a["num_inference_steps"]
    sigmas = a["sigmas"]
    guidance_scale = a["guidance_scale"]
    num_images_per_prompt = a["num_images_per_prompt"]
    generator = a["generator"]
    latents = a["latents"]
    prompt_embeds = a["prompt_embeds"]
    negative_prompt_embeds = a["negative_prompt_embeds"]
    output_type = a["output_type"]
    return_dict = a["return_dict"]
    attention_kwargs = a["attention_kwargs"]
    callback_on_step_end = a["callback_on_step_end"]
    callback_on_step_end_tensor_inputs = a["callback_on_step_end_tensor_inputs"]
    max_sequence_length = a["max_sequence_length"]
    text_encoder_out_layers = a["text_encoder_out_layers"]

    # Vendored, pinned helpers this __call__ needs beyond bound methods on self
    # (pipeline_flux2_klein.py module-level functions, not pipeline methods) —
    # reused rather than duplicated since they're pure math with no CFG coupling.
    from diffusers.pipelines.flux2.pipeline_flux2_klein import (
        compute_empirical_mu,
        retrieve_timesteps,
    )
    from diffusers.pipelines.flux2.pipeline_output import Flux2PipelineOutput
    from diffusers.utils import is_torch_xla_available

    xla_available = is_torch_xla_available()
    if xla_available:
        import torch_xla.core.xla_model as xm

    with torch.no_grad():
        # L707-715: check inputs
        self.check_inputs(
            prompt=prompt,
            height=height,
            width=width,
            prompt_embeds=prompt_embeds,
            callback_on_step_end_tensor_inputs=callback_on_step_end_tensor_inputs,
            guidance_scale=guidance_scale,
        )

        # L717-720
        self._guidance_scale = guidance_scale
        self._attention_kwargs = attention_kwargs
        self._current_timestep = None
        self._interrupt = False

        # L722-730: call parameters
        if prompt is not None and isinstance(prompt, str):
            batch_size = 1
        elif prompt is not None and isinstance(prompt, list):
            batch_size = len(prompt)
        else:
            batch_size = prompt_embeds.shape[0]

        device = self._execution_device

        # L732-753: text embeddings (cond, then uncond if CFG)
        prompt_embeds, text_ids = self.encode_prompt(
            prompt=prompt,
            prompt_embeds=prompt_embeds,
            device=device,
            num_images_per_prompt=num_images_per_prompt,
            max_sequence_length=max_sequence_length,
            text_encoder_out_layers=text_encoder_out_layers,
        )

        negative_text_ids = None
        if self.do_classifier_free_guidance:
            negative_prompt = ""
            if prompt is not None and isinstance(prompt, list):
                negative_prompt = [negative_prompt] * len(prompt)
            negative_prompt_embeds, negative_text_ids = self.encode_prompt(
                prompt=negative_prompt,
                prompt_embeds=negative_prompt_embeds,
                device=device,
                num_images_per_prompt=num_images_per_prompt,
                max_sequence_length=max_sequence_length,
                text_encoder_out_layers=text_encoder_out_layers,
            )

        # L755-777: process conditioning image(s)
        if image is not None and not isinstance(image, list):
            image = [image]

        condition_images = None
        if image is not None:
            for img in image:
                self.image_processor.check_image_input(img)

            condition_images = []
            for img in image:
                image_width, image_height = img.size
                if image_width * image_height > 1024 * 1024:
                    img = self.image_processor._resize_to_target_area(img, 1024 * 1024)
                    image_width, image_height = img.size

                multiple_of = self.vae_scale_factor * 2
                image_width = (image_width // multiple_of) * multiple_of
                image_height = (image_height // multiple_of) * multiple_of
                img = self.image_processor.preprocess(
                    img, height=image_height, width=image_width, resize_mode="crop"
                )
                condition_images.append(img)
                height = height or image_height
                width = width or image_width

        height = height or self.default_sample_size * self.vae_scale_factor
        width = width or self.default_sample_size * self.vae_scale_factor

        # L782-793: latents
        num_channels_latents = self.transformer.config.in_channels // 4
        latents, latent_ids = self.prepare_latents(
            batch_size=batch_size * num_images_per_prompt,
            num_latents_channels=num_channels_latents,
            height=height,
            width=width,
            dtype=prompt_embeds.dtype,
            device=device,
            generator=generator,
            latents=latents,
        )

        # L795-804: image_latents (image-conditioning concat)
        image_latents = None
        image_latent_ids = None
        if condition_images is not None:
            image_latents, image_latent_ids = self.prepare_image_latents(
                images=condition_images,
                batch_size=batch_size * num_images_per_prompt,
                generator=generator,
                device=device,
                dtype=self.vae.dtype,
            )

        # L806-820: timesteps
        sigmas = (
            np.linspace(1.0, 1 / num_inference_steps, num_inference_steps)
            if sigmas is None
            else sigmas
        )
        if hasattr(self.scheduler.config, "use_flow_sigmas") and self.scheduler.config.use_flow_sigmas:
            sigmas = None
        image_seq_len = latents.shape[1]
        mu = compute_empirical_mu(image_seq_len=image_seq_len, num_steps=num_inference_steps)
        timesteps, num_inference_steps = retrieve_timesteps(
            self.scheduler,
            num_inference_steps,
            device,
            sigmas=sigmas,
            mu=mu,
        )
        num_warmup_steps = max(len(timesteps) - num_inference_steps * self.scheduler.order, 0)
        self._num_timesteps = len(timesteps)

        # Safety net 2b: cond/uncond txt_ids must be shape-identical to batch (fact
        # sub1s_spec.md §1.2 — always true for this pipeline; checked once per
        # generation rather than per step since neither tensor changes across
        # steps, so this never costs anything in the hot loop).
        use_batched_step = False
        if self.do_classifier_free_guidance:
            if text_ids.shape == negative_text_ids.shape:
                use_batched_step = True
            else:
                warnings.warn(
                    "batched_cfg: cond/negative txt_ids shapes differ "
                    f"({tuple(text_ids.shape)} vs {tuple(negative_text_ids.shape)}); "
                    "falling back to the two-call (unbatched) CFG path for this "
                    "generation.",
                    stacklevel=2,
                )

        # L822-825
        self.scheduler.set_begin_index(0)
        with self.progress_bar(total=num_inference_steps) as progress_bar:
            for i, t in enumerate(timesteps):
                if self.interrupt:
                    continue

                self._current_timestep = t
                # L832-833
                timestep = t.expand(latents.shape[0]).to(latents.dtype)

                # L835-840
                latent_model_input = latents.to(self.transformer.dtype)
                latent_image_ids = latent_ids
                if image_latents is not None:
                    latent_model_input = torch.cat([latents, image_latents], dim=1).to(
                        self.transformer.dtype
                    )
                    latent_image_ids = torch.cat([latent_ids, image_latent_ids], dim=1)

                if not self.do_classifier_free_guidance:
                    # L842-854: cond-only call (nothing to batch with when CFG is off).
                    with self.transformer.cache_context("cond"):
                        noise_pred = self.transformer(
                            hidden_states=latent_model_input,
                            timestep=timestep / 1000,
                            guidance=None,
                            encoder_hidden_states=prompt_embeds,
                            txt_ids=text_ids,
                            img_ids=latent_image_ids,
                            joint_attention_kwargs=self.attention_kwargs,
                            return_dict=False,
                        )[0]
                    noise_pred = noise_pred[:, : latents.size(1) :]
                elif use_batched_step:
                    # Batched replacement for L842-869: one batch-2B forward
                    # instead of a cond batch-B forward + an uncond batch-B forward.
                    batched_hidden_states = torch.cat(
                        [latent_model_input, latent_model_input], dim=0
                    )
                    batched_encoder_hidden_states = torch.cat(
                        [prompt_embeds, negative_prompt_embeds], dim=0
                    )
                    batched_timestep = timestep.repeat(2)
                    with self.transformer.cache_context("cfg_batched"):
                        batched_noise_pred = self.transformer(
                            hidden_states=batched_hidden_states,
                            timestep=batched_timestep / 1000,
                            guidance=None,
                            encoder_hidden_states=batched_encoder_hidden_states,
                            # ids passed once: the transformer takes ids[0] when
                            # ids is 3-D (sub1s_spec.md §4.B2), and cond/uncond
                            # ids are identical anyway (checked above), so there
                            # is nothing to gain from doubling them too.
                            txt_ids=text_ids,
                            img_ids=latent_image_ids,
                            joint_attention_kwargs=self.attention_kwargs,
                            return_dict=False,
                        )[0]
                    noise_pred, neg_noise_pred = batched_noise_pred.chunk(2, dim=0)
                    noise_pred = noise_pred[:, : latents.size(1) :]
                    neg_noise_pred = neg_noise_pred[:, : latents.size(1) :]
                    noise_pred = neg_noise_pred + guidance_scale * (noise_pred - neg_noise_pred)
                else:
                    # L842-869 unchanged: per-generation shape-mismatch fallback
                    # (warned once above, not per step).
                    with self.transformer.cache_context("cond"):
                        noise_pred = self.transformer(
                            hidden_states=latent_model_input,
                            timestep=timestep / 1000,
                            guidance=None,
                            encoder_hidden_states=prompt_embeds,
                            txt_ids=text_ids,
                            img_ids=latent_image_ids,
                            joint_attention_kwargs=self.attention_kwargs,
                            return_dict=False,
                        )[0]
                    noise_pred = noise_pred[:, : latents.size(1) :]
                    with self.transformer.cache_context("uncond"):
                        neg_noise_pred = self.transformer(
                            hidden_states=latent_model_input,
                            timestep=timestep / 1000,
                            guidance=None,
                            encoder_hidden_states=negative_prompt_embeds,
                            txt_ids=negative_text_ids,
                            img_ids=latent_image_ids,
                            joint_attention_kwargs=self._attention_kwargs,
                            return_dict=False,
                        )[0]
                    neg_noise_pred = neg_noise_pred[:, : latents.size(1) :]
                    noise_pred = neg_noise_pred + guidance_scale * (noise_pred - neg_noise_pred)

                # L871-878
                latents_dtype = latents.dtype
                latents = self.scheduler.step(noise_pred, t, latents, return_dict=False)[0]
                if latents.dtype != latents_dtype:
                    if torch.backends.mps.is_available():
                        latents = latents.to(latents_dtype)

                # L880-887
                if callback_on_step_end is not None:
                    callback_kwargs = {}
                    for k in callback_on_step_end_tensor_inputs:
                        callback_kwargs[k] = locals()[k]
                    callback_outputs = callback_on_step_end(self, i, t, callback_kwargs)
                    latents = callback_outputs.pop("latents", latents)
                    prompt_embeds = callback_outputs.pop("prompt_embeds", prompt_embeds)

                # L889-894
                if i == len(timesteps) - 1 or (
                    (i + 1) > num_warmup_steps and (i + 1) % self.scheduler.order == 0
                ):
                    progress_bar.update()

                if xla_available:
                    xm.mark_step()

        self._current_timestep = None

        # L898-910: unpack + decode
        latents = self._unpack_latents_with_ids(latents, latent_ids)

        latents_bn_mean = self.vae.bn.running_mean.view(1, -1, 1, 1).to(
            latents.device, latents.dtype
        )
        latents_bn_std = torch.sqrt(
            self.vae.bn.running_var.view(1, -1, 1, 1) + self.vae.config.batch_norm_eps
        ).to(latents.device, latents.dtype)
        latents = latents * latents_bn_std + latents_bn_mean
        latents = self._unpatchify_latents(latents)
        if output_type == "latent":
            image = latents
        else:
            image = self.vae.decode(latents, return_dict=False)[0]
            image = self.image_processor.postprocess(image, output_type=output_type)

        # L912-913
        self.maybe_free_model_hooks()

        # L915-918
        if not return_dict:
            return (image,)
        return Flux2PipelineOutput(images=image)
