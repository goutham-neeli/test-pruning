"""
Webdataset-based data loader for FLUX.2-Klein depth-distillation training.

Text encoder: Qwen3ForCausalLM — uses Qwen2TokenizerFast with chat template.
Tokenisation mirrors pipeline_flux2_klein.py:encode_prompt().

Each sample yields:
    pixel_values    (3, H, W) float32 image in [-1, 1]
    input_ids       (1, max_seq_len) long
    attention_mask  (1, max_seq_len) long
"""

import glob
import os
import random

import braceexpand
import numpy as np
import torch
import webdataset as wds
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from transformers import Qwen2TokenizerFast

# ------------------------------------------------------------------ #
# Bucket / aspect-ratio config (single square bucket for simplicity)  #
# ------------------------------------------------------------------ #
BUCKETS = [[1024, 1024]]
BUCKET_PROBS = [1.0]
MAX_AR_ERROR = 1.5
ASPECTS = np.array([b[0] / b[1] for b in BUCKETS])

USED_KEYS = {"1.0.jpg": "instance_images", "json": "instance_prompt_ids"}


# ------------------------------------------------------------------ #
# URL helpers                                                          #
# ------------------------------------------------------------------ #

def expand_urls(urls):
    if isinstance(urls, str):
        result = []
        for url in urls.split("::"):
            result.extend(braceexpand.braceexpand(url))
        return result
    return list(urls)


def expand_urls_glob(urls):
    result = []
    for url in urls:
        if "*" in url:
            result.extend(glob.glob(url))
        else:
            result.append(url)
    return result


# ------------------------------------------------------------------ #
# Sample verification                                                  #
# ------------------------------------------------------------------ #

def verify_keys(samples, required_keys, handler=wds.handlers.warn_and_continue):
    for sample in samples:
        try:
            sample_json = sample["json"]
            if "jpg" in sample:
                sample["1.0.jpg"] = sample["jpg"]
            w, h = sample["1.0.jpg"].size
        except Exception:
            continue

        aspect = float(w) / float(h)
        bucket_id = int(np.abs(ASPECTS - aspect).argmin())
        if abs(ASPECTS[bucket_id] - aspect) >= MAX_AR_ERROR:
            continue

        sample["bucket_id"] = bucket_id

        missing = [k for k in required_keys if k not in sample]
        if missing:
            continue

        yield {key: sample[key] for key in required_keys}


key_verifier = wds.filters.pipelinefilter(verify_keys)


# ------------------------------------------------------------------ #
# Dataset                                                              #
# ------------------------------------------------------------------ #

class Flux2KleinDataset(wds.DataPipeline, wds.compat.FluidInterface):
    """
    Webdataset pipeline that yields batches compatible with train_phase_klein.py.

    Args:
        urls              : list of webdataset shard URLs / paths.
        tokenizer         : Qwen2TokenizerFast instance.
        max_sequence_length: tokeniser max length (default 512, matches pipeline).
        resolution        : square crop size for images.
        shuffle_shards    : whether to shuffle shard order.
        resample          : use ResampledShards (infinite stream).
    """

    def __init__(
        self,
        urls,
        tokenizer: Qwen2TokenizerFast,
        max_sequence_length: int = 512,
        resolution: int = 1024,
        shuffle_shards: bool = True,
        resample: bool = False,
        handler=wds.handlers.warn_and_continue,
    ):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_sequence_length = max_sequence_length

        self.image_transforms = transforms.Compose([
            transforms.Resize(resolution, interpolation=transforms.InterpolationMode.LANCZOS),
            transforms.CenterCrop(resolution),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])

        keys = list(USED_KEYS.keys()) + ["bucket_id"]

        if resample:
            self.append(wds.ResampledShards(urls))
        else:
            self.append(wds.SimpleShardList(urls))
            if shuffle_shards:
                self.append(wds.shuffle(100))

        self.append(wds.tarfile_to_samples(handler=handler))
        self.append(wds.decode("pilrgb", handler=handler))
        self.append(key_verifier(required_keys=keys, handler=handler))
        self.append(wds.map(self.preproc))

    def preproc(self, sample: dict) -> dict:
        example = {}

        img = sample["1.0.jpg"]
        if img.mode != "RGB":
            img = img.convert("RGB")
        example["pixel_values"] = self.image_transforms(img)

        meta = sample["json"]
        caption = (
            meta.get("prompt_en")
            or meta.get("caption_en")
            or meta.get("prompt_zh")
            or ""
        )

        # Tokenise using chat template (matches Flux2KleinPipeline.encode_prompt)
        messages = [{"role": "user", "content": caption}]
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        tokens = self.tokenizer(
            text,
            max_length=self.max_sequence_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        example["input_ids"] = tokens.input_ids          # (1, L)
        example["attention_mask"] = tokens.attention_mask  # (1, L)

        return example


def collate_fn(examples):
    pixel_values = torch.stack([e["pixel_values"] for e in examples]).float()
    input_ids = torch.cat([e["input_ids"] for e in examples])
    attention_mask = torch.cat([e["attention_mask"] for e in examples])
    return {
        "pixel_values": pixel_values,
        "input_ids": input_ids,
        "attention_mask": attention_mask,
    }


# ------------------------------------------------------------------ #
# DataModule wrapper (mirrors DataModuleCustom from Qwen-Image)        #
# ------------------------------------------------------------------ #

class DataModuleKlein:
    @staticmethod
    def add_data_specific_args(parser):
        g = parser.add_argument_group("Klein DataModule")
        g.add_argument("--webdataset_base_urls", type=str, nargs="+")
        g.add_argument("--num_workers", default=2, type=int)
        g.add_argument("--batch_size", default=1, type=int)
        g.add_argument("--shard_width", default=5, type=int)
        g.add_argument("--train_split", default=1.0, type=float)
        g.add_argument("--val_split", default=0.0, type=float)
        g.add_argument("--test_split", default=0.0, type=float)
        g.add_argument("--shuffle_train", default=False, action="store_true")
        g.add_argument("--resample_train", default=False, action="store_true")
        g.add_argument("--shuffle_num", default=None, type=int)
        g.add_argument("--resolution", type=int, default=1024)
        g.add_argument("--max_sequence_length", type=int, default=512)
        return parser

    def __init__(self, args, tokenizer: Qwen2TokenizerFast):
        self.args = args
        self.tokenizer = tokenizer
        self.batch_size = args.batch_size
        self.num_workers = args.num_workers

        all_urls = expand_urls_glob(args.webdataset_base_urls)

        splits = {"train": args.train_split, "val": args.val_split, "test": args.test_split}
        num_train = round(splits["train"] * len(all_urls))
        num_test = round(splits["test"] * len(all_urls))
        num_val = len(all_urls) - num_train - num_test
        train_urls, _, _ = random_split(all_urls, [num_train, num_test, num_val])
        self.train_urls = list(train_urls)

        self.datasets = {
            "train": Flux2KleinDataset(
                self.train_urls,
                tokenizer=self.tokenizer,
                max_sequence_length=getattr(args, "max_sequence_length", 512),
                resolution=args.resolution,
                shuffle_shards=args.shuffle_train,
                resample=args.resample_train,
            )
        }

    def _train_dataloader(self):
        return DataLoader(
            dataset=self.datasets["train"],
            num_workers=self.num_workers,
            batch_size=self.batch_size,
            prefetch_factor=2,
            pin_memory=True,
            shuffle=False,
            collate_fn=collate_fn,
        )
