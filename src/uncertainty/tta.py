"""Test-time augmentation transforms and their inverses.

Six views: identity, h-flip, v-flip, both flips, scale 0.75, scale 1.25.
Each view transforms the *input image*; its inverse maps the model's
*logits* back onto the original 352x352 pixel grid before averaging, so
every pass predicts the same pixel at the same place.

Flips are their own inverse and exact. The scales resize the image
bilinearly to round(352 * s) = 264 or 440 px and run the U-Net directly on
that size (no padding: smp's decoder upsamples to each skip
connection's exact size, so sides not divisible by 32 work); the logits are resized back to
the input size bilinearly. Resizing loses detail finer than the smaller grid,
so the inverse of a scale is exact only up to interpolation error (tested
with a tolerance). Bilinear with align_corners=False, antialias off: the
same convention both ways.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

TTA_VIEWS = ("identity", "hflip", "vflip", "hvflip", "scale0.75", "scale1.25")
SCALES = {"scale0.75": 0.75, "scale1.25": 1.25}


def _resize(x: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


def _flip(x: torch.Tensor, view: str) -> torch.Tensor:
    dims = {"identity": [], "hflip": [-1], "vflip": [-2], "hvflip": [-2, -1]}[view]
    return x.flip(dims) if dims else x


def apply_view(x: torch.Tensor, view: str) -> torch.Tensor:
    """Transform a batch of images (B, C, H, W) for one TTA view."""
    if view in SCALES:
        h, w = x.shape[-2:]
        s = SCALES[view]
        return _resize(x, (round(h * s), round(w * s)))
    return _flip(x, view)


def invert_view(logits: torch.Tensor, view: str, size: tuple[int, int]) -> torch.Tensor:
    """Map logits (B, 1, h, w) of one view back to the original (H, W) = `size`."""
    if view in SCALES:
        return _resize(logits, size)
    return _flip(logits, view)
