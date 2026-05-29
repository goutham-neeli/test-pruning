"""
Shutterstock subset dataset for FLUX.2-Klein recovery distillation.

This dataset reads the Shutterstock subset format:
- Each image has associated files: .jpg (image), .desc/.json (caption), .id (image id)
- Directory structure: /path/to/SSTK_XXXXXX/*.jpg, *.desc, *.json, *.id

Supports:
- Multi-GPU distributed training with Accelerate
- Batched data loading with proper collation
- Mixed resolution handling with dynamic bucketing
- Image augmentation (random flip, resize)
- Caption extraction from .desc or .json files

Returns: dict with "image" (PIL), "caption" (str), "image_path" (str)
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import List, Dict, Optional, Tuple

from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


def find_shutterstock_images(data_dir: str) -> List[str]:
    """
    Find all .jpg files in the Shutterstock subset directory.
    
    Args:
        data_dir: Path to SSTK_XXXXXX directory
        
    Returns:
        List of image paths (without extension)
    """
    data_path = Path(data_dir)
    if not data_path.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")
    
    # Find all .jpg files
    jpg_files = list(data_path.glob("*.jpg"))
    
    # Extract base names (without extension)
    base_names = [f.stem for f in jpg_files]
    
    if len(base_names) == 0:
        raise ValueError(f"No .jpg files found in {data_dir}")
    
    return sorted(base_names)


def read_caption(data_dir: str, base_name: str) -> str:
    """
    Read caption from .desc or .json file.
    
    Priority: .desc > .json > raise error
    
    Args:
        data_dir: Path to SSTK_XXXXXX directory
        base_name: Image base name (without extension)
        
    Returns:
        Caption string
    """
    data_path = Path(data_dir)
    
    # Try .desc file first (simpler format)
    desc_file = data_path / f"{base_name}.desc"
    if desc_file.exists():
        with open(desc_file, 'r', encoding='utf-8') as f:
            caption = f.read().strip()
            if caption:
                return caption
    
    # Try .json file
    json_file = data_path / f"{base_name}.json"
    if json_file.exists():
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
            caption = data.get('caption', '').strip()
            if caption:
                return caption
    
    raise ValueError(f"No caption found for {base_name} (missing .desc and .json)")


class ShutterstockDataset(Dataset):
    """
    Dataset for Shutterstock subset format.
    
    Each data point has:
    - {name}.jpg: image file
    - {name}.desc or {name}.json: caption
    - {name}.id: image ID (optional)
    - {name}.tags: tags (optional)
    """
    
    def __init__(
        self,
        data_dir: str,
        caption_key: str = "caption",
        image_key: str = "image",
        random_flip: bool = True,
        resolution: int = 1024,
        center_crop: bool = False,
    ):
        """
        Args:
            data_dir: Path to Shutterstock subset directory (SSTK_XXXXXX)
            caption_key: Key for caption in records
            image_key: Key for image in records
            random_flip: Whether to apply random horizontal flip
            resolution: Target resolution for images
            center_crop: Whether to center crop images
        """
        super().__init__()
        
        self.data_dir = data_dir
        self.caption_key = caption_key
        self.image_key = image_key
        self.resolution = resolution
        
        # Find all images
        self.base_names = find_shutterstock_images(data_dir)
        
        if len(self.base_names) == 0:
            raise ValueError(f"No valid image-caption pairs found in {data_dir}")
        
        print(f"Loaded {len(self.base_names)} images from {data_dir}")
        
        # Image transforms
        self.center_crop = center_crop
        self.random_flip = random_flip
        
        # Build transforms
        transform_list = []
        
        if center_crop:
            transform_list.append(transforms.CenterCrop(resolution))
        
        transform_list.append(transforms.Resize(
            (resolution, resolution),
            interpolation=transforms.InterpolationMode.BILINEAR,
            antialias=True
        ))
        
        if random_flip:
            transform_list.append(transforms.RandomHorizontalFlip(p=0.5))
        
        transform_list.extend([
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])
        
        self.transform = transforms.Compose(transform_list)
        
        # Cache for failed images
        self._failed_indices: set = set()
    
    def __len__(self) -> int:
        return len(self.base_names) - len(self._failed_indices)
    
    def __getitem__(self, idx: int) -> dict:
        # Adjust index for failed images
        actual_idx = idx
        while actual_idx in self._failed_indices:
            actual_idx += 1
            if actual_idx >= len(self.base_names):
                actual_idx = 0
        
        base_name = self.base_names[actual_idx]
        
        try:
            # Load image
            image_path = Path(self.data_dir) / f"{base_name}.jpg"
            image = Image.open(image_path).convert("RGB")
            
            # Load caption
            caption = read_caption(self.data_dir, base_name)
            
            # Apply transforms
            image = self.transform(image)
            
            return {
                self.image_key: image,
                self.caption_key: caption,
                "image_path": str(image_path),
                "image_id": base_name,
            }
            
        except Exception as e:
            # Mark as failed and retry
            self._failed_indices.add(actual_idx)
            print(f"Failed to load {base_name}: {e}")
            return self.__getitem__(idx)


class ImageCaptionDataset(Dataset):
    """
    Backward-compatible dataset class that supports multiple formats:
    
    1. Shutterstock subset directory (auto-detected if contains .jpg + .desc/.json)
    2. Manifest .jsonl file: {"image": "<path>", "text": "<caption>"}
    3. ImageFolder with metadata.jsonl
    """
    
    def __init__(
        self,
        data_source: str,
        data_root: str = "",
        caption_key: str = "caption",
        image_key: str = "image",
        random_flip: bool = True,
        resolution: int = 1024,
        center_crop: bool = False,
    ):
        """
        Args:
            data_source: Either a directory path (Shutterstock format) or manifest file
            data_root: Root directory for relative paths
            caption_key: Key for caption in records (default: "caption" for training compatibility)
            image_key: Key for image in records
            random_flip: Whether to apply random horizontal flip
            resolution: Target resolution for images
            center_crop: Whether to center crop images
        """
        super().__init__()
        
        self._is_shutterstock = False
        self._shutterstock_dataset = None
        
        # Auto-detect Shutterstock format
        data_path = Path(data_source)
        
        if data_path.is_dir():
            # Check if it's Shutterstock format
            has_jpg = len(list(data_path.glob("*.jpg"))) > 0
            has_desc_or_json = (
                len(list(data_path.glob("*.desc"))) > 0 or
                len(list(data_path.glob("*.json"))) > 0
            )
            
            if has_jpg and has_desc_or_json:
                # Shutterstock format - delegate to ShutterstockDataset
                self._is_shutterstock = True
                self._shutterstock_dataset = ShutterstockDataset(
                    data_dir=str(data_path),
                    caption_key=caption_key,
                    image_key=image_key,
                    random_flip=random_flip,
                    resolution=resolution,
                    center_crop=center_crop,
                )
                return
        
        # Fall back to manifest-based loading
        if data_path.is_dir():
            data_root = data_root or str(data_path)
            manifest_path = data_path / "metadata.jsonl"
        else:
            manifest_path = data_path
            data_root = data_root or str(data_path.parent)
        
        if not manifest_path.exists():
            raise FileNotFoundError(f"Manifest not found: {manifest_path}")
        
        self.data_root = data_root
        self.caption_key = caption_key
        self.image_key = image_key
        self.resolution = resolution
        self.random_flip = random_flip
        self.center_crop = center_crop
        
        self.records: List[dict] = []
        with open(manifest_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                # Support multiple caption keys for compatibility
                caption = rec.get('caption', rec.get('text', ''))
                if not str(caption).strip():
                    print(f"Warning: record missing caption: {rec}")
                    continue
                self.records.append(rec)
        
        if not self.records:
            raise ValueError(f"No valid records in manifest {manifest_path}")
        
        print(f"Loaded {len(self.records)} records from {manifest_path}")
        
        # Build transforms
        transform_list = []
        
        if center_crop:
            transform_list.append(transforms.CenterCrop(resolution))
        
        transform_list.append(transforms.Resize(
            (resolution, resolution),
            interpolation=transforms.InterpolationMode.BILINEAR,
            antialias=True
        ))
        
        if random_flip:
            transform_list.append(transforms.RandomHorizontalFlip(p=0.5))
        
        transform_list.extend([
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])
        
        self.transform = transforms.Compose(transform_list)
        self._failed_indices: set = set()
    
    def __len__(self) -> int:
        if self._is_shutterstock:
            return len(self._shutterstock_dataset)
        return len(self.records) - len(self._failed_indices)
    
    def __getitem__(self, idx: int) -> dict:
        # Delegate to ShutterstockDataset if using that format
        if self._is_shutterstock:
            return self._shutterstock_dataset[idx]
        
        # Manifest-based loading
        actual_idx = idx
        while actual_idx in self._failed_indices:
            actual_idx += 1
            if actual_idx >= len(self.records):
                actual_idx = 0
        
        rec = self.records[actual_idx]
        
        try:
            path = rec[self.image_key]
            if not os.path.isabs(path):
                path = os.path.join(self.data_root, path)
            
            image = Image.open(path).convert("RGB")
            image = self.transform(image)
            
            # Support multiple caption keys
            caption = rec.get('caption', rec.get('text', ''))
            
            return {
                self.image_key: image,
                "caption": str(caption),  # Always use "caption" key for training compatibility
                "image_path": path,
            }
            
        except Exception as e:
            self._failed_indices.add(actual_idx)
            print(f"Failed to load {rec.get(self.image_key, 'unknown')}: {e}")
            return self.__getitem__(idx)


def collate(batch: List[dict]) -> dict:
    """
    Collate function for batching.
    
    Args:
        batch: List of dicts from dataset
        
    Returns:
        Batched dict with tensors
    """
    images = torch.stack([b["image"] for b in batch])
    captions = [b.get("caption", b.get("text", "")) for b in batch]
    
    result = {
        "image": images,
        "caption": captions,
    }
    
    # Add optional fields if present
    if "image_path" in batch[0]:
        result["image_path"] = [b["image_path"] for b in batch]
    if "image_id" in batch[0]:
        result["image_id"] = [b["image_id"] for b in batch]
    
    return result


def create_dataloader(
    dataset: Dataset,
    batch_size: int = 1,
    num_workers: int = 2,
    shuffle: bool = True,
    drop_last: bool = True,
    pin_memory: bool = True,
    use_distributed: bool = False,
    accelerator=None,
) -> DataLoader:
    """
    Create a DataLoader. Sharding across GPUs is delegated to ``accelerator.prepare``.

    IMPORTANT: do NOT add a ``DistributedSampler`` here. The trainer always passes the
    returned loader through ``accelerator.prepare(dataloader)``, and accelerate
    unconditionally wraps the loader's ``batch_sampler`` in a ``BatchSamplerShard`` that
    slices batches by ``process_index`` (see accelerate ``prepare_data_loader``). If we
    ALSO put a ``DistributedSampler`` inside, the data gets sharded twice: with N GPUs
    each rank ends up seeing only ~1/N^2 of the dataset per epoch (e.g. 10k imgs, bs=8,
    4 GPUs -> ~624 imgs/rank, ~25% of the data total) and the epoch length is N x too
    short. Handing accelerate a plain shuffled loader gives correct, disjoint, full
    coverage (global batch = batch_size x num_processes).

    Args:
        dataset: The dataset to load
        batch_size: Batch size PER GPU
        num_workers: Number of worker processes
        shuffle: Whether to shuffle data (accelerate keeps this deterministic per-epoch)
        drop_last: Whether to drop last incomplete batch
        pin_memory: Whether to pin memory for faster GPU transfer
        use_distributed: Accepted for backwards compatibility; sharding is handled by
            accelerate.prepare regardless of this flag.
        accelerator: Accepted for backwards compatibility; unused here.

    Returns:
        Configured DataLoader (single-rank view; prepare() shards it)
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate,
        drop_last=drop_last,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
    )
