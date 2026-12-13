"""Dataset over one part of a split.

Each item is a dict:
    image     float32 (3, 352, 352), ImageNet-normalized
    mask      float32 (1, 352, 352), values 0/1
    image_id  str, e.g. "PolypGen__C4__seq6__2_endocv2021_positive_1086"
    source    str, the domain label for Fourier pairing: the center for
              PolypGen (C1..C6, or C2orC5), Kvasir/ClinicDB for the PraNet train
              set, the test-set name for PraNet tests

Images are read from data/processed (already 352x352, see scripts/preprocess.py), so only the
augmentation happens here.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import tv_tensors

from src.data.fourier_mix import FourierMix
from src.data.transforms import build_train_transform, to_model_input

JointTransform = Callable[[tv_tensors.Image, tv_tensors.Mask], tuple[torch.Tensor, torch.Tensor]]
StyleMix = Callable[[torch.Tensor, str], torch.Tensor]


def load_split(splits_dir: Path, split: str) -> dict[str, Any]:
    return json.loads((Path(splits_dir) / f"{split}.json").read_text())


def part_ids(split_doc: dict[str, Any], part: str) -> list[str]:
    """`train`, `val`, or `test:<name>` (e.g. `test:C3`, `test:ETIS`)."""
    if part in ("train", "val"):
        return list(split_doc[part])
    if part.startswith("test:"):
        name = part.split(":", 1)[1]
        if name not in split_doc["test"]:
            raise KeyError(f"{split_doc['split']} has no test set {name!r}; it has {list(split_doc['test'])}")
        return list(split_doc["test"][name])
    raise ValueError(f"unknown part {part!r}; use train, val or test:<name>")


class PolypDataset(Dataset):
    """Images and masks of one split part, with an optional joint augmentation."""

    def __init__(self, ids: list[str], processed_dir: Path, transform: JointTransform | None = None,
                 metadata: pd.DataFrame | None = None, style_mix: StyleMix | None = None) -> None:
        """`style_mix(image, source)` runs on the raw image before `transform`
        (the Fourier step, which needs the source label and the training pool)."""
        self.ids = list(ids)
        self.processed_dir = Path(processed_dir)
        self.transform = transform
        self.style_mix = style_mix
        meta = metadata if metadata is not None else pd.read_csv(self.processed_dir / "metadata.csv")
        source = meta.set_index("image_id")["source"]
        missing = [i for i in self.ids if i not in source.index]
        if missing:
            raise KeyError(f"{len(missing)} IDs not in metadata.csv, e.g. {missing[:3]}")
        self.sources = [str(source[i]) for i in self.ids]

    def __len__(self) -> int:
        return len(self.ids)

    def load_raw(self, idx: int) -> tuple[tv_tensors.Image, tv_tensors.Mask]:
        """uint8 image (3,H,W) and uint8 mask (1,H,W) with values 0/1, no augmentation."""
        iid = self.ids[idx]
        img = np.asarray(Image.open(self.processed_dir / "images" / f"{iid}.png").convert("RGB"))
        mask = np.asarray(Image.open(self.processed_dir / "masks" / f"{iid}.png")) > 127
        return (tv_tensors.Image(torch.from_numpy(img.copy()).permute(2, 0, 1)),
                tv_tensors.Mask(torch.from_numpy(mask.astype(np.uint8))[None]))

    def __getitem__(self, idx: int) -> dict[str, Any]:
        image, mask = self.load_raw(idx)
        if self.style_mix is not None:
            image = self.style_mix(image, self.sources[idx])
        if self.transform is not None:
            image, mask = self.transform(image, mask)
        image, mask = to_model_input(image, mask)
        return {"image": image, "mask": mask, "image_id": self.ids[idx], "source": self.sources[idx]}


def build_dataset(cfg: dict[str, Any], part: str, augment: bool | None = None) -> PolypDataset:
    """Dataset for `cfg["split"]`. Augmentation defaults to on for train only."""
    doc = load_split(cfg["paths"]["splits"], cfg["split"])
    augment = (part == "train") if augment is None else augment
    transform = build_train_transform(cfg) if augment else None
    ds = PolypDataset(part_ids(doc, part), cfg["paths"]["data_processed"], transform)
    fourier = cfg["augment"]["fourier"]
    if augment and fourier["enabled"]:
        # Partners come from this part only (the training set), never from val/test.
        ds.style_mix = FourierMix(ds.ids, ds.sources, ds.processed_dir, fourier["prob"], fourier["beta"])
    return ds


def build_loader(cfg: dict[str, Any], part: str, seed: int | None = None, batch_size: int | None = None,
                 persistent_workers: bool = True, dataset: Dataset | None = None) -> DataLoader:
    """DataLoader: shuffled with a seeded generator and drop_last for train;
    in order for val/test. `pin_memory` only helps (and only works) with CUDA.

    `persistent_workers=False` restarts the workers every epoch, so they are
    re-seeded from `loader.generator` each epoch; the training script relies
    on this to make each epoch's shuffle and augmentations depend only on
    (seed, epoch), which makes a resumed run match an uninterrupted one.
    `dataset` replaces the split's dataset (tests use small synthetic ones).
    """
    train = part == "train"
    gen = torch.Generator().manual_seed(cfg["seed"] if seed is None else seed)
    workers = cfg["data"]["num_workers"]
    return DataLoader(
        dataset if dataset is not None else build_dataset(cfg, part),
        batch_size=batch_size or cfg["train"]["batch_size"],
        shuffle=train, drop_last=train, generator=gen,
        num_workers=workers, persistent_workers=persistent_workers and workers > 0,
        pin_memory=torch.cuda.is_available(),
    )
