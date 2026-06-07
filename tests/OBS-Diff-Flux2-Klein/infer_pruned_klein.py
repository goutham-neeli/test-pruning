"""Run a pruned Flux2-Klein transformer produced by main.py.

Works for unstructured, N:M, and structured exports — load_pruned_transformer
auto-detects which (via prune_dims.json) and rebuilds the model if needed.

Edit BASE_MODEL / PRUNED_DIR (and the diffusers path) for your machine, then:
    python infer_pruned_klein.py
"""
import sys
import torch

# Make the Flux2-capable diffusers importable (same as main.py; edit for your machine).
sys.path.insert(0, "/home/gtm/2026/mmdit_pruning/diffusers/src")
from diffusers import Flux2KleinPipeline  # noqa: E402

from lib.load_pruned import load_pruned_transformer  # noqa: E402

# --- configure -------------------------------------------------------------
BASE_MODEL = "/home/gtm/2026/hf_hub_models/FLUX.2-klein-base-4B"   # vae/text_encoder/scheduler/tokenizer
PRUNED_DIR = "./output/klein_unstructured_50pct"                   # transformer folder from main.py
DTYPE = torch.bfloat16

# Deployment recipe — MATCH whatever the calibration used:
#   base model      -> num_inference_steps=50, guidance_scale=4.0
#   distilled few-step -> num_inference_steps=4, guidance_scale=1.0
NUM_STEPS = 50
GUIDANCE = 4.0
# ---------------------------------------------------------------------------

pipe = Flux2KleinPipeline.from_pretrained(BASE_MODEL, torch_dtype=DTYPE)

# Swap in the pruned transformer.
# (For an UNSTRUCTURED/N:M export you could instead just do:
#     from safetensors.torch import load_file
#     pipe.transformer.load_state_dict(load_file(PRUNED_DIR + "/diffusion_pytorch_model.safetensors"))
#  which avoids building a second model. The loader below works for all three types.)
pipe.transformer = load_pruned_transformer(PRUNED_DIR, dtype=DTYPE)

pipe.to("cuda")

image = pipe(
    prompt="A cat holding a sign that says hello world",
    height=1024,
    width=1024,
    guidance_scale=GUIDANCE,
    num_inference_steps=NUM_STEPS,
    generator=torch.Generator("cuda").manual_seed(0),
).images[0]
image.save("flux-klein-pruned.png")
print("saved flux-klein-pruned.png")
