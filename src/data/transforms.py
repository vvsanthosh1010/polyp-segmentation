"""Augmentations for the training setups.

`plain`: horizontal flip, vertical flip, rotation up to ±15°, scale
0.9-1.1. Built with torchvision.transforms.v2, which transforms the image and
its `tv_tensors.Mask` together with the same random parameters, and always
uses nearest-neighbour interpolation for the mask (so it stays binary).
Pixels uncovered by rotation/scaling are filled with 0 (black, like the
endoscope's own border; background in the mask).

`photometric` (src/data/photometric.py) runs `plain`, then an image-only
photometric step. `fourier` (src/data/fourier_mix.py) mixes amplitudes on the raw frame
(attached in `build_dataset`), then runs `plain`.
Normalization (ImageNet mean/std) is the last step for every setup.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from torchvision import tv_tensors
from torchvision.transforms import v2

from src.data.photometric import Photometric

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def geometric(cfg_geom: dict[str, Any]) -> v2.Transform:
    """Joint image+mask geometry from `augment.geometric` in the config."""
    lo, hi = cfg_geom["scale"]
    return v2.Compose([
        v2.RandomHorizontalFlip(p=cfg_geom["hflip_p"]),
        v2.RandomVerticalFlip(p=cfg_geom["vflip_p"]),
        v2.RandomAffine(degrees=cfg_geom["rotate_deg"], scale=(lo, hi),
                        interpolation=v2.InterpolationMode.BILINEAR,
                        fill={tv_tensors.Image: 0, tv_tensors.Mask: 0}),
    ])


def to_model_input(image: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """uint8 image (3,H,W) -> normalized float; uint8 0/1 mask (1,H,W) -> float 0/1."""
    img = v2.functional.to_dtype(image, torch.float32, scale=True)
    img = v2.functional.normalize(img, IMAGENET_MEAN, IMAGENET_STD)
    return img.as_subclass(torch.Tensor), mask.to(torch.float32).as_subclass(torch.Tensor)


def denormalize(image: torch.Tensor) -> torch.Tensor:
    """Inverse of the normalization, for figures and checks: back to [0, 1]."""
    mean = torch.tensor(IMAGENET_MEAN, device=image.device).view(-1, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=image.device).view(-1, 1, 1)
    return (image * std + mean).clamp(0, 1)


class GeometricThenImageOnly:
    """Joint geometry on (image, mask), then an image-only step; the mask
    leaves the geometric step and is never touched again."""

    def __init__(self, geom: v2.Transform, image_only: Callable[[torch.Tensor], torch.Tensor]) -> None:
        self.geom, self.image_only = geom, image_only

    def __call__(self, image: tv_tensors.Image, mask: tv_tensors.Mask) -> tuple[torch.Tensor, torch.Tensor]:
        image, mask = self.geom(image, mask)
        return self.image_only(image), mask


def build_train_transform(cfg: dict[str, Any]) -> Callable:
    """Joint image+mask augmentation for the run's setup (before normalization)."""
    aug = cfg["augment"]
    if aug["photometric"]["enabled"] and aug["fourier"]["enabled"]:
        raise ValueError("photometric and fourier are separate setups; enable only one")
    # fourier: the amplitude mixing needs the training pool and source labels,
    # so `build_dataset` attaches it as the dataset's `style_mix` (it runs
    # before this geometric step); the joint transform is plain geometry.
    if aug["photometric"]["enabled"]:
        return GeometricThenImageOnly(geometric(aug["geometric"]), Photometric(aug["photometric"]))
    return geometric(aug["geometric"])
