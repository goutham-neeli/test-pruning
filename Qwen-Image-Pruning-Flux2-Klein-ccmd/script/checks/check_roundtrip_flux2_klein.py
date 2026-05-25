"""
GPU-FREE round-trip check (brief Phase 3, the most important pre-GPU check).

Validates the depth-pruning surgery WITHOUT any forward pass:
  1. construct a Flux2 transformer,
  2. init_distill with sample double+single intervals,
  3. assemble the pruned, contiguously-renumbered state-dict,
  4. save it as `.safetensors`,
  5. reload through the UNCHANGED base `Flux2Transformer2DModel` (from config.json +
     safetensors, exactly as the pipeline would),
  6. assert: no missing/unexpected keys, block counts == expected, and every
     `transformer_blocks.{i}` / `single_transformer_blocks.{i}` index is contiguous.

By default it uses a TINY config (cheap, weak-CPU friendly) so the renumbering /
key logic is proven without allocating the 4B model. Pass --real-config to run the
identical check against the actual Klein config on the GPU box.

  # cheap, runs anywhere with torch:
  python script/checks/check_roundtrip_flux2_klein.py
  # full-size, on the GPU box:
  python script/checks/check_roundtrip_flux2_klein.py --real-config \
      --model_path /home/gtm/2026/hf_hub_models/FLUX.2-klein-base-4B
"""

import argparse
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch  # noqa: E402
from diffusers import Flux2Transformer2DModel  # noqa: E402
from diffusers.utils import logging as df_logging  # noqa: E402

from src.transformer_flux2_pruning import Flux2KleinPruningTransformer  # noqa: E402

df_logging.set_verbosity_error()

TINY_CONFIG = dict(
    patch_size=1, in_channels=128, out_channels=None,
    num_layers=5, num_single_layers=20,          # same depth as Klein, tiny width
    attention_head_dim=8, num_attention_heads=2, # inner_dim = 16 (cheap)
    joint_attention_dim=64, timestep_guidance_channels=16,
    mlp_ratio=3.0, axes_dims_rope=(2, 2, 2, 2), rope_theta=2000, eps=1e-6,
    guidance_embeds=False,
)

# sample merge intervals (single-stream is the primary target per the brief)
DOUBLE_INTERVALS = [[1, 2]]                 # 5 double -> 4
SINGLE_INTERVALS = [[3, 5], [9, 11], [14, 16]]  # 20 single -> 14


def _assert_contiguous(model, n_double, n_single):
    d = sorted(int(k.split(".")[1]) for k in model.state_dict() if k.startswith("transformer_blocks."))
    s = sorted(int(k.split(".")[1]) for k in model.state_dict() if k.startswith("single_transformer_blocks."))
    assert set(d) == set(range(n_double)), f"double indices not contiguous 0..{n_double-1}: {sorted(set(d))}"
    assert set(s) == set(range(n_single)), f"single indices not contiguous 0..{n_single-1}: {sorted(set(s))}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-config", action="store_true")
    ap.add_argument("--model_path", type=str, default="/home/gtm/2026/hf_hub_models/FLUX.2-klein-base-4B")
    args = ap.parse_args()

    if args.real_config:
        with open(os.path.join(args.model_path, "transformer", "config.json")) as f:
            cfg = json.load(f)
        print(f"[roundtrip] real config: {cfg['num_layers']} double / {cfg['num_single_layers']} single")
    else:
        cfg = dict(TINY_CONFIG)
        print("[roundtrip] tiny config (set --real-config for full size)")

    n_double_in, n_single_in = cfg["num_layers"], cfg["num_single_layers"]

    model = Flux2KleinPruningTransformer.from_config(cfg)
    model.init_distill(DOUBLE_INTERVALS, SINGLE_INTERVALS)

    n_params = sum(p.numel() for p in model.distill_parameters())
    print(f"[roundtrip] distill blocks: {len(model.double_distill_blocks)} double + "
          f"{len(model.single_distill_blocks)} single ({n_params:,} trainable params)")

    new_sd, new_config = model.assemble_pruned_state_dict()
    exp_double = n_double_in - sum(e - s for s, e in DOUBLE_INTERVALS)
    exp_single = n_single_in - sum(e - s for s, e in SINGLE_INTERVALS)
    assert new_config["num_layers"] == exp_double, (new_config["num_layers"], exp_double)
    assert new_config["num_single_layers"] == exp_single, (new_config["num_single_layers"], exp_single)
    print(f"[roundtrip] pruned counts: {exp_double} double / {exp_single} single")

    with tempfile.TemporaryDirectory() as tmp:
        # build a fresh base model from pruned weights, save as a real model dir, reload
        pruned, _ = model.build_pruned_model()
        pruned.save_pretrained(tmp)  # writes config.json + diffusion_pytorch_model.safetensors
        assert os.path.exists(os.path.join(tmp, "config.json"))

        reloaded = Flux2Transformer2DModel.from_pretrained(tmp)
        assert len(reloaded.transformer_blocks) == exp_double
        assert len(reloaded.single_transformer_blocks) == exp_single
        _assert_contiguous(reloaded, exp_double, exp_single)

        # the deciding assertion: the saved state-dict loads with NO key errors
        missing, unexpected = reloaded.load_state_dict(reloaded.state_dict(), strict=False)
        ref_missing, ref_unexpected = Flux2Transformer2DModel.from_config(new_config).load_state_dict(
            new_sd, strict=False
        )
        assert not ref_missing and not ref_unexpected, f"key mismatch missing={ref_missing} unexpected={ref_unexpected}"

    print("[roundtrip] OK: pruned model saved + reloaded through the unchanged base class, "
          "contiguous indexing, zero missing/unexpected keys.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
