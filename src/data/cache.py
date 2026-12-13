"""Batches for training and validation (tuned for Apple MPS).

Two interchangeable sources with the same interface, used by src/train.py:

`CachedBatches` (default, `data.cache: true`): the whole split part is read
once into RAM as uint8 (a LOCO training set is ~1.5 GB with masks), batches
are sliced from it in the main process (`num_workers` is not used) and
augmented on the device with `BatchAugment`. No worker processes, no PNG
decoding per epoch.

`LoaderBatches` (`data.cache: false`, and synthetic test datasets): wraps the
per-image DataLoader pipeline (src/data/dataset.py) with CPU augmentation in
workers.

Interface: `batches(epoch)` yields batch dicts already on the device;
`prepare(batch)` returns (normalized image, float 0/1 mask), augmenting if
this is a training source. Each epoch's order and augmentations depend only
on (seed, epoch), which is what makes resuming exact.
"""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.data.dataset import PolypDataset
from src.data.gpu_augment import BatchAugment, normalize

AUG_SEED_OFFSET = 7919  # augmentation stream != shuffle stream for the same epoch seed


def epoch_seed(seed: int, epoch: int) -> int:
    """Seed for an epoch's shuffle and augmentation streams."""
    return seed * 100_003 + epoch


def read_part(ds: PolypDataset, threads: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    """uint8 images (N, 3, H, W) and 0/1 uint8 masks (N, 1, H, W) of a dataset."""
    def one(i: int) -> tuple[np.ndarray, np.ndarray]:
        iid = ds.ids[i]
        img = np.asarray(Image.open(ds.processed_dir / "images" / f"{iid}.png").convert("RGB"))
        mask = np.asarray(Image.open(ds.processed_dir / "masks" / f"{iid}.png")) > 127
        return img, mask

    with ThreadPoolExecutor(threads) as pool:
        items = list(pool.map(one, range(len(ds))))
    images = torch.from_numpy(np.stack([a for a, _ in items])).permute(0, 3, 1, 2).contiguous()
    masks = torch.from_numpy(np.stack([m for _, m in items]).astype(np.uint8))[:, None].contiguous()
    return images, masks


class CachedBatches:
    def __init__(self, images: torch.Tensor, masks: torch.Tensor, batch_size: int, device: torch.device,
                 seed: int = 0, train: bool = False, augment: BatchAugment | None = None) -> None:
        if images.dtype != torch.uint8 or masks.dtype != torch.uint8:
            raise TypeError("the cache holds uint8 images and masks")
        self.images, self.masks = images, masks
        self.batch_size, self.device, self.seed = batch_size, device, seed
        self.train, self.augment = train, augment   # train: shuffle + drop_last
        self._gen: torch.Generator | None = None
        self._device_gen: torch.Generator | None = None

    @property
    def n_images(self) -> int:
        return len(self.images)

    def __len__(self) -> int:
        n, b = len(self.images), self.batch_size
        return n // b if self.train else -(-n // b)

    def batches(self, epoch: int = 1) -> Iterator[dict[str, Any]]:
        s = epoch_seed(self.seed, epoch)
        if self.train:
            order = torch.randperm(len(self.images), generator=torch.Generator().manual_seed(s))
        else:
            order = torch.arange(len(self.images))
        self._gen = torch.Generator().manual_seed(s + AUG_SEED_OFFSET)
        for k in range(len(self)):
            idx = order[k * self.batch_size:(k + 1) * self.batch_size]
            yield {"image": self.images[idx].to(self.device, non_blocking=True),
                   "mask": self.masks[idx].to(self.device, non_blocking=True), "index": idx}

    def prepare(self, batch: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        if self.augment is not None:
            if self._device_gen is None and self.device.type != "cpu":
                self._device_gen = torch.Generator(device=self.device)
            return self.augment(batch["image"], batch["mask"], batch["index"], self._gen, self._device_gen)
        return normalize(batch["image"].float() / 255), batch["mask"].float()


class LoaderBatches:
    """The DataLoader pipeline behind the same interface."""

    def __init__(self, loader: DataLoader, device: torch.device, seed: int = 0) -> None:
        self.loader, self.device, self.seed = loader, device, seed
        self.augment = None

    @property
    def n_images(self) -> int:
        return len(self.loader.dataset)

    def __len__(self) -> int:
        return len(self.loader)

    def batches(self, epoch: int = 1) -> Iterator[dict[str, Any]]:
        self.loader.generator.manual_seed(epoch_seed(self.seed, epoch))
        for b in self.loader:
            yield {"image": b["image"].to(self.device, non_blocking=True),
                   "mask": b["mask"].to(self.device, non_blocking=True)}

    def prepare(self, batch: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        return batch["image"], batch["mask"]
