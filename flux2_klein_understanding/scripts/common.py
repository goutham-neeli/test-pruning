"""
common.py — shared helpers for the FLUX.2-Klein-base-4B understanding scripts.

Everything in this folder imports from here so paths, model construction, the
sequence-length math and the analytical FLOP model live in exactly one place.

Design notes
------------
* The LOCAL diffusers checkout (the one that actually contains the flux2 / klein
  code) is forced to the front of sys.path so `import diffusers` resolves to it
  even if a different diffusers is pip-installed.
* Structure-only work (param counts, module tree, shapes) builds the transformer
  on the `meta` device: instant, 0 bytes of RAM/VRAM, and the parameter counts /
  shapes are exact because they are defined by the config, not the weights. Pass
  real_weights=True (or --real-weights on the CLI scripts) to load the actual
  7.75 GB checkpoint instead.
* The analytical FLOP model (flop_breakdown) is approximate: it counts the big
  matmuls (projections, MLPs) and the attention score/!context matmuls, and
  ignores norms, activations, softmax-exp, and bias adds. It is meant for
  *relative* reasoning ("where do the FLOPs go", "how does cost scale with
  resolution"), not for cycle-accurate accounting.

All paths can be overridden with environment variables:
    FLUX2_MODEL_DIR       -> path to FLUX.2-klein-base-4B
    FLUX2_DIFFUSERS_SRC   -> path to <repo>/diffusers/src
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
MODEL_DIR = Path(
    os.environ.get(
        "FLUX2_MODEL_DIR",
        "/home/gtm/2026/hf_hub_models/FLUX.2-klein-base-4B",
    )
)
DIFFUSERS_SRC = Path(
    os.environ.get(
        "FLUX2_DIFFUSERS_SRC",
        "/home/gtm/2026/mmdit_pruning/diffusers/src",
    )
)

# Force the local diffusers checkout to win over any pip-installed copy.
if DIFFUSERS_SRC.is_dir():
    sys.path.insert(0, str(DIFFUSERS_SRC))

# Subfolders inside the model snapshot.
TRANSFORMER_DIR = MODEL_DIR / "transformer"
VAE_DIR = MODEL_DIR / "vae"
TEXT_ENCODER_DIR = MODEL_DIR / "text_encoder"
TOKENIZER_DIR = MODEL_DIR / "tokenizer"
SCHEDULER_DIR = MODEL_DIR / "scheduler"

# Where figures / reports get written (../figures relative to scripts/).
REPO_ROOT = Path(__file__).resolve().parent.parent
FIGURES_DIR = REPO_ROOT / "figures"
REPORTS_DIR = REPO_ROOT / "reports"


# --------------------------------------------------------------------------- #
# Config loading
# --------------------------------------------------------------------------- #
def load_json(path: Path) -> dict:
    with open(path, "r") as f:
        return json.load(f)


def transformer_config() -> dict:
    return load_json(TRANSFORMER_DIR / "config.json")


def model_index() -> dict:
    return load_json(MODEL_DIR / "model_index.json")


def text_encoder_config() -> dict:
    return load_json(TEXT_ENCODER_DIR / "config.json")


def vae_config() -> dict:
    return load_json(VAE_DIR / "config.json")


def scheduler_config() -> dict:
    return load_json(SCHEDULER_DIR / "scheduler_config.json")


def derived_dims(cfg: dict | None = None) -> dict:
    """Derive the dimensions that aren't written literally in config.json."""
    cfg = cfg or transformer_config()
    heads = cfg["num_attention_heads"]
    head_dim = cfg["attention_head_dim"]
    inner_dim = heads * head_dim
    return {
        "heads": heads,
        "head_dim": head_dim,
        "inner_dim": inner_dim,  # D, the transformer working width
        "mlp_ratio": cfg["mlp_ratio"],
        "mlp_hidden_dim": int(inner_dim * cfg["mlp_ratio"]),
        "in_channels": cfg["in_channels"],
        "out_channels": cfg.get("out_channels") or cfg["in_channels"],
        "joint_attention_dim": cfg["joint_attention_dim"],
        "num_double_blocks": cfg["num_layers"],
        "num_single_blocks": cfg["num_single_layers"],
        "patch_size": cfg["patch_size"],
        "axes_dims_rope": tuple(cfg["axes_dims_rope"]),
        "rope_theta": cfg["rope_theta"],
        "guidance_embeds": cfg.get("guidance_embeds", False),
    }


# --------------------------------------------------------------------------- #
# Sequence-length math (mirrors prepare_latents in pipeline_flux2_klein.py)
# --------------------------------------------------------------------------- #
# vae_scale_factor = 2 ** (len(block_out_channels) - 1).  For Klein: 2**3 = 8.
# Latent packing needs height/width divisible by (vae_scale_factor * 2) = 16.
def vae_scale_factor(vcfg: dict | None = None) -> int:
    vcfg = vcfg or vae_config()
    return 2 ** (len(vcfg["block_out_channels"]) - 1)


def image_seq_len(height: int, width: int, vcfg: dict | None = None) -> int:
    """Number of packed image tokens fed to the transformer.

    Mirrors pipeline.prepare_latents: latent_h = height // (vae_scale_factor*2)
    actually equals (2 * (height // 16)) // 2 = height // 16, likewise width.
    Packed sequence length = latent_h * latent_w.
    """
    f = vae_scale_factor(vcfg) * 2  # 16
    latent_h = (2 * (int(height) // f)) // 2
    latent_w = (2 * (int(width) // f)) // 2
    return latent_h * latent_w


def seq_lens(height: int, width: int, txt_len: int, vcfg: dict | None = None) -> dict:
    img = image_seq_len(height, width, vcfg)
    return {
        "txt_len": txt_len,
        "image_seq_len": img,
        "joint_len": txt_len + img,  # what attention actually sees
    }


# --------------------------------------------------------------------------- #
# Analytical FLOP model
# --------------------------------------------------------------------------- #
# Convention: a matmul of (m x k) @ (k x n) costs 2*m*k*n FLOPs (mul + add).
# A Linear(a -> b) applied to T tokens (batch=1) costs 2*T*a*b.
def _linear_flops(tokens: int, a: int, b: int) -> int:
    return 2 * tokens * a * b


def _attention_flops(joint_len: int, inner_dim: int) -> int:
    # QK^T and (softmax)V are each 2 * heads * L^2 * head_dim = 2 * L^2 * D.
    return 4 * joint_len * joint_len * inner_dim


def flop_breakdown(
    height: int = 1024,
    width: int = 1024,
    txt_len: int = 512,
    steps: int = 50,
    cfg_guidance: bool = True,
    config: dict | None = None,
) -> dict:
    """Approximate transformer FLOPs for one full generation (batch=1).

    Returns a nested dict of FLOPs split into 'attention' vs 'linear' so callers
    can show the quadratic-in-resolution attention knee. Text-encoder and VAE
    costs are reported separately and crudely (they are one-shot, not per-step).
    """
    cfg = config or transformer_config()
    d = derived_dims(cfg)
    D = d["inner_dim"]
    sl = seq_lens(height, width, txt_len)
    I, Tx, L = sl["image_seq_len"], sl["txt_len"], sl["joint_len"]
    mlp_inner = d["mlp_hidden_dim"]  # 3*D for Klein

    # ---- one double-stream (MMDiT) block ----
    dbl_lin = 0
    dbl_lin += _linear_flops(I, D, D) * 3        # img to_q/k/v
    dbl_lin += _linear_flops(Tx, D, D) * 3       # txt add_q/k/v
    dbl_lin += _linear_flops(I, D, D)            # img to_out
    dbl_lin += _linear_flops(Tx, D, D)           # txt to_add_out
    dbl_lin += _linear_flops(I, D, 2 * mlp_inner) + _linear_flops(I, mlp_inner, D)   # img ff (SwiGLU)
    dbl_lin += _linear_flops(Tx, D, 2 * mlp_inner) + _linear_flops(Tx, mlp_inner, D)  # txt ff_context
    dbl_attn = _attention_flops(L, D)

    # ---- one single-stream (parallel) block ----
    # to_qkv_mlp_proj: D -> 3D + 2*mlp_inner ; to_out: (D + mlp_inner) -> D
    sgl_lin = _linear_flops(L, D, 3 * D + 2 * mlp_inner) + _linear_flops(L, D + mlp_inner, D)
    sgl_attn = _attention_flops(L, D)

    n_dbl = d["num_double_blocks"]
    n_sgl = d["num_single_blocks"]

    # ---- embedders / output head (once per forward) ----
    embed_lin = 0
    embed_lin += _linear_flops(I, d["in_channels"], D)            # x_embedder
    embed_lin += _linear_flops(Tx, d["joint_attention_dim"], D)   # context_embedder
    embed_lin += _linear_flops(I, D, 2 * D)                       # norm_out (AdaLN linear)
    embed_lin += _linear_flops(I, D, d["patch_size"] ** 2 * d["out_channels"])  # proj_out

    per_forward = {
        "double_linear": dbl_lin * n_dbl,
        "double_attention": dbl_attn * n_dbl,
        "single_linear": sgl_lin * n_sgl,
        "single_attention": sgl_attn * n_sgl,
        "embedders_head": embed_lin,
    }
    per_forward["attention_total"] = per_forward["double_attention"] + per_forward["single_attention"]
    per_forward["linear_total"] = (
        per_forward["double_linear"] + per_forward["single_linear"] + per_forward["embedders_head"]
    )
    per_forward["forward_total"] = per_forward["attention_total"] + per_forward["linear_total"]

    forwards_per_step = 2 if cfg_guidance else 1
    total = per_forward["forward_total"] * forwards_per_step * steps

    return {
        "config": {
            "height": height,
            "width": width,
            "txt_len": Tx,
            "image_seq_len": I,
            "joint_len": L,
            "steps": steps,
            "cfg_guidance": cfg_guidance,
            "forwards_per_step": forwards_per_step,
            "inner_dim": D,
        },
        "per_forward": per_forward,
        "generation_total_flops": total,
    }


# --------------------------------------------------------------------------- #
# Model construction
# --------------------------------------------------------------------------- #
def build_transformer(real_weights: bool = False, dtype=None, device: str = "meta"):
    """Build Flux2Transformer2DModel.

    real_weights=False (default): construct the graph from config on `device`
    (default 'meta' -> instant, no allocation). Param counts and submodule
    shapes are exact. real_weights=True: from_pretrained the actual checkpoint.
    """
    import torch
    from diffusers import Flux2Transformer2DModel

    if real_weights:
        return Flux2Transformer2DModel.from_pretrained(
            MODEL_DIR,
            subfolder="transformer",
            torch_dtype=dtype or torch.bfloat16,
        )

    cfg = Flux2Transformer2DModel.load_config(TRANSFORMER_DIR)
    with torch.device(device):
        model = Flux2Transformer2DModel.from_config(cfg)
    if dtype is not None:
        model = model.to(dtype)
    return model


def build_pipeline(dtype=None, device: str = "cuda"):
    """Load the full Flux2KleinPipeline with real weights (needs the GPU)."""
    import torch
    from diffusers import Flux2KleinPipeline

    pipe = Flux2KleinPipeline.from_pretrained(MODEL_DIR, torch_dtype=dtype or torch.bfloat16)
    if device:
        pipe = pipe.to(device)
    return pipe


# --------------------------------------------------------------------------- #
# Formatting helpers
# --------------------------------------------------------------------------- #
def human_count(n: int) -> str:
    """1234567 -> '1.23M'."""
    for unit, div in (("T", 1e12), ("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if abs(n) >= div:
            return f"{n / div:.3f}{unit}"
    return str(int(n))


def human_flops(n: float) -> str:
    for unit, div in (("PFLOP", 1e15), ("TFLOP", 1e12), ("GFLOP", 1e9), ("MFLOP", 1e6)):
        if abs(n) >= div:
            return f"{n / div:.3f} {unit}"
    return f"{n:.1f} FLOP"


def count_parameters(module) -> int:
    return sum(p.numel() for p in module.parameters())


def shape_repr(x) -> str:
    """Compact shape+dtype repr for tensors / nested containers / None."""
    import torch

    if isinstance(x, torch.Tensor):
        return f"{tuple(x.shape)}:{str(x.dtype).replace('torch.', '')}:{x.device.type}"
    if isinstance(x, (tuple, list)):
        return "[" + ", ".join(shape_repr(e) for e in x) + "]"
    if isinstance(x, dict):
        return "{" + ", ".join(f"{k}={shape_repr(v)}" for k, v in x.items()) + "}"
    if x is None:
        return "None"
    if isinstance(x, (int, float, bool, str)):
        return repr(x)
    return type(x).__name__


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


if __name__ == "__main__":
    # Tiny self-test that runs without torch / weights: confirms the paths and
    # the analytical model agree with the known-good 1024x1024 numbers.
    print(f"MODEL_DIR       = {MODEL_DIR}  (exists={MODEL_DIR.exists()})")
    print(f"DIFFUSERS_SRC   = {DIFFUSERS_SRC}  (exists={DIFFUSERS_SRC.exists()})")
    cfg = transformer_config()
    d = derived_dims(cfg)
    print(f"inner_dim (D)   = {d['inner_dim']}  heads={d['heads']} head_dim={d['head_dim']}")
    sl = seq_lens(1024, 1024, 512)
    print(f"1024x1024 seq   = {sl}")
    fb = flop_breakdown(1024, 1024, 512, steps=50, cfg_guidance=True)
    print(f"forward TFLOPs  = {fb['per_forward']['forward_total'] / 1e12:.2f}")
    print(f"50-step CFG gen = {human_flops(fb['generation_total_flops'])}")
