"""Photometric augmentation, the `photometric` control setup.

Applied after the geometric step, to the *image only*: the mask is never
touched (tested). Steps, each switched on independently with its own
probability, in this order:

1. color jitter: brightness, contrast, saturation and hue in one
   `v2.ColorJitter` (covers "color jitter, hue/saturation shift, contrast");
2. gamma: γ drawn log-uniformly from [gamma_lo, gamma_hi], I' = I^γ;
3. specular highlights: a few small, saturated white ellipses with a soft
   rim, placed on the tissue (not on the black border). Endoscope light
   reflects off wet mucosa as such spots; their position varies between
   centers and devices, so this simulates a shift unrelated to the polyp.
   The mask is unchanged: a reflection on a polyp is still polyp;
4. Gaussian blur (defocus / motion softness);
5. Gaussian noise (sensor noise), added last.

All randomness comes from the global torch RNG, which the DataLoader seeds
per worker, so runs stay reproducible and resumable (src/train.py).
Input and output: uint8 image (3, H, W); work happens in float [0, 1].
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torchvision import tv_tensors
from torchvision.transforms import v2


def _uniform(lo: float, hi: float) -> float:
    return lo + (hi - lo) * float(torch.rand(()))


def _happens(p: float) -> bool:
    return p > 0 and float(torch.rand(())) < p


def random_gamma(img: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    """I^γ with log γ uniform in [log lo, log hi] (so γ and 1/γ are equally likely when lo = 1/hi)."""
    gamma = math.exp(_uniform(math.log(lo), math.log(hi)))
    return img.clamp(0, 1) ** gamma


def add_specular_highlights(img: torch.Tensor, count: tuple[int, int], radius: tuple[float, float],
                            min_luminance: float = 0.15) -> torch.Tensor:
    """Blend `count` (inclusive range) white ellipses into a float [0,1] image.

    Each spot: centre on a pixel brighter than `min_luminance` (tissue, not the
    black border), semi-axes `radius * U(0.6, 1.4)` each, so spots are slightly
    elongated. Opacity alpha = min(1, 1.5 * exp(-d^2 / 2)), with d the
    normalized elliptical distance: a saturated core and a soft rim, like a
    real reflection.
    """
    _, h, w = img.shape
    valid = (img.mean(0) > min_luminance).nonzero()
    if len(valid) == 0:
        return img
    n = int(torch.randint(count[0], count[1] + 1, ()))
    yy = torch.arange(h, dtype=img.dtype).view(-1, 1)
    xx = torch.arange(w, dtype=img.dtype).view(1, -1)
    alpha = torch.zeros(h, w, dtype=img.dtype)
    for _ in range(n):
        cy, cx = valid[int(torch.randint(len(valid), ()))].tolist()
        r = _uniform(*radius)
        sy, sx = r * _uniform(0.6, 1.4), r * _uniform(0.6, 1.4)
        d2 = ((yy - cy) / sy) ** 2 + ((xx - cx) / sx) ** 2
        alpha = torch.maximum(alpha, (1.5 * torch.exp(-d2 / 2)).clamp(max=1))
    return img * (1 - alpha) + alpha  # blend towards white (1.0)


class Photometric:
    """Image-only photometric augmentation; parameters from `augment.photometric`."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self.jitter = v2.ColorJitter(brightness=cfg["brightness"], contrast=cfg["contrast"],
                                     saturation=cfg["saturation"], hue=cfg["hue"])

    def __call__(self, image: torch.Tensor) -> tv_tensors.Image:
        c = self.cfg
        img = v2.functional.to_dtype(image.as_subclass(torch.Tensor), torch.float32, scale=True)
        if _happens(c["jitter_p"]):
            img = self.jitter(img)
        if _happens(c["gamma_p"]):
            img = random_gamma(img, *c["gamma"])
        if _happens(c["specular_p"]):
            img = add_specular_highlights(img, tuple(c["specular_count"]), tuple(c["specular_radius"]))
        if _happens(c["blur_p"]):
            s = _uniform(*c["blur_sigma"])
            img = v2.functional.gaussian_blur(img, kernel_size=[c["blur_kernel"]] * 2, sigma=[s, s])
        if _happens(c["noise_p"]):
            img = img + torch.randn_like(img) * _uniform(*c["noise_std"])
        out = (img.clamp(0, 1) * 255).round().to(torch.uint8)
        return tv_tensors.Image(out)
