"""
Minimal image+caption dataset for FLUX.2-Klein recovery distillation.

The distillation teacher is conditioned on a prompt, so captions are REQUIRED
(brief 2a note: flag, don't assume). Two accepted layouts:

  1. a manifest .jsonl, one object per line: {"image": "<path>", "text": "<caption>"}
     (paths may be absolute or relative to --data_root)
  2. an image folder containing a `metadata.jsonl` with the same fields
     (HuggingFace imagefolder convention)

If captions are absent, this raises with an explicit message rather than
silently training on empty prompts -- run a captioner first.

Returns raw PIL images + caption strings; VAE/text encoding is done in the
training loop (so it can reuse the pipeline's exact preprocessing). GPU-free:
construction only reads the manifest; no tensors are created here.
"""

from __future__ import annotations

import json
import os
from typing import List

from PIL import Image
from torch.utils.data import Dataset


class ImageCaptionDataset(Dataset):
    def __init__(self, manifest: str, data_root: str = "", caption_key: str = "text", image_key: str = "image"):
        if os.path.isdir(manifest):
            data_root = data_root or manifest
            manifest = os.path.join(manifest, "metadata.jsonl")
        if not os.path.exists(manifest):
            raise FileNotFoundError(f"manifest not found: {manifest}")

        self.data_root = data_root or os.path.dirname(manifest)
        self.records: List[dict] = []
        with open(manifest) as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                rec = json.loads(ln)
                if caption_key not in rec or not str(rec[caption_key]).strip():
                    raise ValueError(
                        f"record missing non-empty '{caption_key}': {rec}. "
                        "Captions are required for distillation -- run a captioner first."
                    )
                self.records.append(rec)
        if not self.records:
            raise ValueError(f"no records in manifest {manifest}")

        self.caption_key = caption_key
        self.image_key = image_key

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, i: int) -> dict:
        rec = self.records[i]
        path = rec[self.image_key]
        if not os.path.isabs(path):
            path = os.path.join(self.data_root, path)
        image = Image.open(path).convert("RGB")
        return {"image": image, "caption": str(rec[self.caption_key])}


def collate(batch: List[dict]) -> dict:
    return {"image": [b["image"] for b in batch], "caption": [b["caption"] for b in batch]}
