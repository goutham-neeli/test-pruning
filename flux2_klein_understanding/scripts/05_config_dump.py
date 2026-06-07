#!/usr/bin/env python
"""
05_config_dump.py — pretty-print every config in the FLUX.2-Klein-base-4B
snapshot and reconcile the transformer DOCSTRING defaults against the ACTUAL
checkpoint config.

Why this exists
---------------
transformer_flux2.py advertises defaults that DO NOT match this checkpoint:
    docstring: num_layers=8,  num_single_layers=48, num_attention_heads=48, joint_attention_dim=15360
    klein-4B : num_layers=5,  num_single_layers=20, num_attention_heads=24, joint_attention_dim=7680
Anyone who trusts the docstring will mis-size every downstream calculation, so
this script flags every mismatch loudly.

This script reads JSON only (no torch, no weights, no GPU). Run it first.

Usage:
    python 05_config_dump.py
    python 05_config_dump.py --json reports/configs.json
"""

from __future__ import annotations

import argparse
import inspect
import json

import common


def _print_kv(d: dict, indent: int = 2) -> None:
    pad = " " * indent
    for k, v in d.items():
        print(f"{pad}{k}: {v}")


def get_transformer_docstring_defaults() -> dict:
    """Read the *declared __init__ defaults* from the local Flux2Transformer2DModel.

    We pull these from the actual function signature (inspect), which is the most
    honest source of "what the class defaults to" — this is what bites people who
    instantiate the model without passing the klein config explicitly.
    """
    from diffusers import Flux2Transformer2DModel

    sig = inspect.signature(Flux2Transformer2DModel.__init__)
    defaults = {}
    for name, p in sig.parameters.items():
        if name in ("self",):
            continue
        if p.default is not inspect.Parameter.empty:
            defaults[name] = p.default
    return defaults


# Keys we care about reconciling (declared default vs this checkpoint).
RECONCILE_KEYS = [
    "patch_size",
    "in_channels",
    "out_channels",
    "num_layers",
    "num_single_layers",
    "attention_head_dim",
    "num_attention_heads",
    "joint_attention_dim",
    "mlp_ratio",
    "axes_dims_rope",
    "rope_theta",
    "guidance_embeds",
]


def reconcile(defaults: dict, ckpt: dict) -> list[dict]:
    rows = []
    for k in RECONCILE_KEYS:
        dv = defaults.get(k, "<not in signature>")
        cv = ckpt.get(k, "<not in config>")
        # normalize tuples/lists for comparison
        dv_n = tuple(dv) if isinstance(dv, (list, tuple)) else dv
        cv_n = tuple(cv) if isinstance(cv, (list, tuple)) else cv
        rows.append({"key": k, "declared_default": dv, "checkpoint": cv, "match": dv_n == cv_n})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", type=str, default=None, help="optional path to dump all configs as JSON")
    ap.add_argument(
        "--no-docstring-check",
        action="store_true",
        help="skip importing diffusers (JSON-only mode, no torch needed)",
    )
    args = ap.parse_args()

    cfgs = {
        "model_index.json": common.model_index(),
        "transformer/config.json": common.transformer_config(),
        "text_encoder/config.json": common.text_encoder_config(),
        "vae/config.json": common.vae_config(),
        "scheduler/scheduler_config.json": common.scheduler_config(),
    }

    print("=" * 78)
    print(f"FLUX.2-Klein-base-4B config dump   ({common.MODEL_DIR})")
    print("=" * 78)
    for name, cfg in cfgs.items():
        print(f"\n### {name}")
        _print_kv(cfg)

    # Derived numbers that aren't literally in any config file.
    d = common.derived_dims()
    sl = common.seq_lens(1024, 1024, 512)
    print("\n### derived (not stored in config)")
    _print_kv(
        {
            "inner_dim (D = heads*head_dim)": d["inner_dim"],
            "mlp_hidden_dim (D*mlp_ratio)": d["mlp_hidden_dim"],
            "vae_scale_factor": common.vae_scale_factor(),
            "image_seq_len @1024x1024": sl["image_seq_len"],
            "txt_len (default max_sequence_length)": sl["txt_len"],
            "joint attention seq @1024x1024": sl["joint_len"],
            "joint_attention_dim == 3 * Qwen3 hidden?": (
                d["joint_attention_dim"] == 3 * common.text_encoder_config()["hidden_size"]
            ),
        }
    )

    # Docstring/default reconciliation.
    if not args.no_docstring_check:
        print("\n" + "=" * 78)
        print("RECONCILIATION: declared __init__ defaults  vs  this checkpoint")
        print("=" * 78)
        try:
            defaults = get_transformer_docstring_defaults()
        except Exception as e:  # pragma: no cover - import/env issues
            print(f"  (could not import diffusers to read defaults: {e})")
            defaults = {}
        rows = reconcile(defaults, common.transformer_config())
        wkey = max(len(r["key"]) for r in rows)
        print(f"  {'key':<{wkey}}  {'declared':>16}  {'checkpoint':>16}  match")
        print(f"  {'-' * wkey}  {'-' * 16}  {'-' * 16}  -----")
        for r in rows:
            flag = "ok" if r["match"] else "MISMATCH <<<"
            print(
                f"  {r['key']:<{wkey}}  {str(r['declared_default']):>16}  "
                f"{str(r['checkpoint']):>16}  {flag}"
            )
        n_bad = sum(1 for r in rows if not r["match"])
        print(f"\n  {n_bad} mismatch(es). Always pass the klein config explicitly; never rely on defaults.")

    if args.json:
        out = {"configs": cfgs, "derived": d, "seq_lens_1024": sl}
        path = common.Path(args.json)
        common.ensure_dir(path.parent if str(path.parent) not in ("", ".") else common.REPORTS_DIR)
        with open(path, "w") as f:
            json.dump(out, f, indent=2, default=str)
        print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
