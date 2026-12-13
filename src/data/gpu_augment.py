"""Batched training augmentation on the training device (tuned for Apple MPS).

The same three setups as the per-image CPU pipeline (src/data/transforms.py,
photometric.py, fourier_mix.py) with the same parameters, applied to a whole
batch at once on the GPU:

    fourier      amplitude mixing on the raw frames (before geometry)
    geometric    h/v flip, rotation, scale: one affine warp per image
    photometric  colour jitter, gamma, specular highlights, blur, noise
                 (after geometry, image only)
    normalize    ImageNet mean/std

Every image still gets its own random parameters, drawn from the same
distributions as the CPU pipeline (tested). Differences from it, none of which
changes what the augmentation does:
  * one CPU generator per epoch draws all parameters (seeded from (seed,
    epoch), src/train.py), so an epoch's augmentations are reproducible and a
    resumed run repeats them; Gaussian noise comes from a device generator
    seeded from that CPU generator;
  * no rounding to uint8 between steps (the CPU code rounds after Fourier
    mixing, after photometric and inside the uint8 affine warp);
  * the Fourier FFT runs in float32 (MPS has no float64); the result differs
    from the float64 CPU version by far less than one grey level (tested);
  * the affine warp uses `grid_sample` (bilinear for the image, nearest for
    the mask, zeros outside) instead of torchvision's `affine`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torchvision.transforms.v2.functional._color import _hsv_to_rgb, _rgb_to_hsv

from src.data.fourier_mix import different_source, window_bounds
from src.data.transforms import IMAGENET_MEAN, IMAGENET_STD

N_SPOTS_MAX = 4  # upper bound of specular_count in base.yaml; checked in __init__


def _u(gen: torch.Generator, n: int, lo: float, hi: float) -> torch.Tensor:
    return lo + (hi - lo) * torch.rand(n, generator=gen)


def _happens(gen: torch.Generator, n: int, p: float) -> torch.Tensor:
    return torch.rand(n, generator=gen) < p


def normalize(img: torch.Tensor) -> torch.Tensor:
    """float [0, 1] (B, 3, H, W) -> ImageNet-normalized."""
    mean = torch.tensor(IMAGENET_MEAN, device=img.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=img.device).view(1, 3, 1, 1)
    return (img - mean) / std


# ------------------------------------------------------------------ Fourier

def mix_amplitude_batch(img: torch.Tensor, other: torch.Tensor, lam: torch.Tensor, beta: float) -> torch.Tensor:
    """`fourier_mix.mix_amplitude` for a batch (B, C, H, W), one lambda per image,
    in the input dtype (float32); returns the unclipped real image."""
    f_img = torch.fft.fftshift(torch.fft.fft2(img), dim=(-2, -1))
    f_oth = torch.fft.fftshift(torch.fft.fft2(other), dim=(-2, -1))
    amp, phase = f_img.abs(), f_img.angle()
    r0, r1, c0, c1 = window_bounds(img.shape[-2], img.shape[-1], beta)
    lam = lam.view(-1, 1, 1, 1).to(amp)
    amp[..., r0:r1, c0:c1] = (1 - lam) * amp[..., r0:r1, c0:c1] + lam * f_oth.abs()[..., r0:r1, c0:c1]
    return torch.fft.ifft2(torch.fft.ifftshift(torch.polar(amp, phase), dim=(-2, -1))).real


# ------------------------------------------------------------------ geometry

def affine_theta(hflip: torch.Tensor, vflip: torch.Tensor, angle_deg: torch.Tensor, scale: torch.Tensor,
                 h: int, w: int) -> torch.Tensor:
    """(B, 2, 3) matrices for `F.affine_grid`: output pixel -> input pixel, in
    normalized coordinates. Forward map: flip, then rotate by `angle` and scale
    by `scale` about the image centre (as `v2.RandomAffine` after the flips)."""
    a = torch.deg2rad(angle_deg)
    cos, sin = torch.cos(a), torch.sin(a)
    # Inverse of (rotate(a) * scale) in pixel units: rotate(-a) / scale.
    inv = torch.stack([torch.stack([cos, sin], -1), torch.stack([-sin, cos], -1)], -2) / scale.view(-1, 1, 1)
    # A flip is its own inverse; it is applied first in the forward map, so last here.
    flip = torch.diag_embed(torch.stack([1 - 2 * hflip.float(), 1 - 2 * vflip.float()], -1))
    m = flip @ inv
    # Pixel -> normalized units: x_n = x / (w / 2), y_n = y / (h / 2).
    d = torch.tensor([w / 2, h / 2])
    m = m * (d.view(1, 1, 2) / d.view(1, 2, 1))  # D^-1 M D
    return torch.cat([m, torch.zeros(len(m), 2, 1)], dim=2)


def warp(img: torch.Tensor, mask: torch.Tensor, theta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    grid = F.affine_grid(theta.to(img), list(img.shape), align_corners=False)
    img = F.grid_sample(img, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    mask = F.grid_sample(mask, grid, mode="nearest", padding_mode="zeros", align_corners=False)
    return img, mask


# ------------------------------------------------------------------ photometric

def _gray(img: torch.Tensor) -> torch.Tensor:
    r, g, b = img.unbind(dim=-3)
    return (0.2989 * r + 0.587 * g + 0.114 * b).unsqueeze(-3)


def _blend(a: torch.Tensor, b: torch.Tensor, ratio: torch.Tensor) -> torch.Tensor:
    ratio = ratio.view(-1, 1, 1, 1)
    return (ratio * a + (1 - ratio) * b).clamp(0, 1)


def color_op(k: int, img: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
    """torchvision's adjust_brightness (0), contrast (1), saturation (2), hue (3)
    on float images, with one factor per image."""
    if k == 0:
        return (img * f.view(-1, 1, 1, 1)).clamp(0, 1)
    if k == 1:
        return _blend(img, _gray(img).mean(dim=(-3, -2, -1), keepdim=True), f)
    if k == 2:
        return _blend(img, _gray(img), f)
    hsv = _rgb_to_hsv(img)
    h = (hsv[:, 0] + f.view(-1, 1, 1)) % 1.0
    return _hsv_to_rgb(torch.stack([h, hsv[:, 1], hsv[:, 2]], dim=1))


def specular_alpha(img: torch.Tensor, n: torch.Tensor, u_pos: torch.Tensor, radius: torch.Tensor,
                   stretch: torch.Tensor, min_luminance: float = 0.15) -> torch.Tensor:
    """Opacity (B, H, W) of up to N_SPOTS_MAX white ellipses per image, as in
    `photometric.add_specular_highlights`: spot k < n[i] is centred on the
    pixel picked by u_pos[i, k] among those brighter than `min_luminance`
    (row-major order), semi-axes radius[i, k] * stretch[i, k, :]."""
    b, _, h, w = img.shape
    valid = (img.mean(1) > min_luminance).flatten(1)          # (B, HW)
    cum = valid.cumsum(1)
    total = cum[:, -1:]                                        # (B, 1)
    target = (u_pos * total).floor().clamp(max=(total - 1).clamp(min=0)) + 1   # 1..total
    pos = torch.searchsorted(cum.contiguous(), target.to(cum.dtype).contiguous())   # first index with cum >= target
    pos = pos.clamp(max=h * w - 1)
    cy, cx = (pos // w).float(), (pos % w).float()             # (B, K)
    yy = torch.arange(h, device=img.device, dtype=img.dtype).view(1, 1, h, 1)
    xx = torch.arange(w, device=img.device, dtype=img.dtype).view(1, 1, 1, w)
    sy = (radius * stretch[..., 0]).unsqueeze(-1).unsqueeze(-1)
    sx = (radius * stretch[..., 1]).unsqueeze(-1).unsqueeze(-1)
    d2 = ((yy - cy[..., None, None]) / sy) ** 2 + ((xx - cx[..., None, None]) / sx) ** 2
    alpha = (1.5 * torch.exp(-d2 / 2)).clamp(max=1)            # (B, K, H, W)
    keep = (torch.arange(radius.shape[1], device=img.device).view(1, -1) < n.view(-1, 1)) & (total > 0)
    return (alpha * keep[..., None, None]).amax(1)


def gaussian_blur_batch(img: torch.Tensor, sigma: torch.Tensor, kernel: int) -> torch.Tensor:
    """torchvision's gaussian_blur (reflect padding, separable kernel) with one sigma per image."""
    b, c, h, w = img.shape
    x = torch.linspace(-(kernel - 1) / 2, (kernel - 1) / 2, kernel, device=img.device)
    k1 = torch.exp(-0.5 * (x.view(1, -1) / sigma.view(-1, 1)) ** 2)
    k1 = (k1 / k1.sum(1, keepdim=True)).repeat_interleave(c, 0)   # (B*C, K)
    pad = kernel // 2
    out = F.pad(img.reshape(1, b * c, h, w), (pad, pad, pad, pad), mode="reflect")
    out = F.conv2d(out, k1.view(b * c, 1, 1, kernel), groups=b * c)
    out = F.conv2d(out, k1.view(b * c, 1, kernel, 1), groups=b * c)
    return out.view(b, c, h, w)


# ------------------------------------------------------------------ the step

class BatchAugment:
    """Training augmentation for one setup, applied to uint8 batches on the device.

    `pool_images` (N, 3, H, W) uint8 is the training set (Fourier partners come
    from it, never from val/test); `sources` its per-image source labels.
    """

    def __init__(self, cfg_augment: dict[str, Any], sources: Sequence[str],
                 pool_images: torch.Tensor | None = None) -> None:
        self.geom, self.photo, self.fourier = cfg_augment["geometric"], cfg_augment["photometric"], cfg_augment["fourier"]
        if self.photo["enabled"] and self.fourier["enabled"]:
            raise ValueError("photometric and fourier are separate setups; enable only one")
        if self.photo["enabled"] and self.photo["specular_count"][1] > N_SPOTS_MAX:
            raise ValueError(f"specular_count above {N_SPOTS_MAX} is not supported")
        self.pool = pool_images
        labels = sorted(set(sources))
        self.source_code = torch.tensor([labels.index(s) for s in sources])
        if self.fourier["enabled"]:
            if pool_images is None or len(pool_images) != len(sources):
                raise ValueError("Fourier mixing needs the training images as its partner pool")
            by_label = {s: [i for i, t in enumerate(sources) if t == s] for s in labels}
            self.partners = [torch.tensor([i for t in labels if different_source(s, t) for i in by_label[t]],
                                          dtype=torch.long) for s in labels]
            lonely = [s for s, p in zip(labels, self.partners) if len(p) == 0]
            if lonely:
                raise ValueError(f"no different-source partner for {lonely}; Fourier mixing needs >= 2 sources")

    def __call__(self, image: torch.Tensor, mask: torch.Tensor, index: torch.Tensor,
                 gen: torch.Generator, device_gen: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """uint8 image (B,3,H,W) and 0/1 uint8 mask (B,1,H,W) on the device, their
        training-set indices (CPU) -> normalized float image, float 0/1 mask."""
        dev = image.device
        b, _, h, w = image.shape
        img = image.float() / 255
        msk = mask.float()

        if self.fourier["enabled"]:
            sel = _happens(gen, b, self.fourier["prob"])
            u = torch.rand(b, generator=gen)
            lam = torch.rand(b, generator=gen)
            idx = sel.nonzero().flatten()
            if len(idx):
                codes = self.source_code[index[idx]]
                partner = torch.stack([self.partners[c][int(uu * len(self.partners[c]))]
                                       for c, uu in zip(codes.tolist(), u[idx].tolist())])
                other = self.pool[partner].to(dev).float() / 255
                img[idx.to(dev)] = mix_amplitude_batch(img[idx.to(dev)], other, lam[idx].to(dev),
                                                       self.fourier["beta"]).clamp(0, 1)

        g = self.geom
        hflip, vflip = _happens(gen, b, g["hflip_p"]), _happens(gen, b, g["vflip_p"])
        angle = _u(gen, b, -g["rotate_deg"], g["rotate_deg"])
        scale = _u(gen, b, *g["scale"])
        img, msk = warp(img, msk, affine_theta(hflip, vflip, angle, scale, h, w).to(dev))

        if self.photo["enabled"]:
            img = self._photometric(img, gen, device_gen)
        return normalize(img), msk

    def _photometric(self, img: torch.Tensor, gen: torch.Generator,
                     device_gen: torch.Generator | None) -> torch.Tensor:
        c, b, dev = self.photo, img.shape[0], img.device
        # Colour jitter (v2.ColorJitter): each op's factor, and a random op order per image.
        jit = _happens(gen, b, c["jitter_p"])
        factors = [_u(gen, b, 1 - c["brightness"], 1 + c["brightness"]),
                   _u(gen, b, 1 - c["contrast"], 1 + c["contrast"]),
                   _u(gen, b, 1 - c["saturation"], 1 + c["saturation"]),
                   _u(gen, b, -c["hue"], c["hue"])]
        order = torch.stack([torch.randperm(4, generator=gen) for _ in range(b)])   # (B, 4)
        for slot in range(4):
            for k in range(4):
                idx = (jit & (order[:, slot] == k)).nonzero().flatten()
                if len(idx):
                    d = idx.to(dev)
                    img[d] = color_op(k, img[d], factors[k][idx].to(dev))
        # Gamma, log-uniform.
        gam = _happens(gen, b, c["gamma_p"])
        gamma = torch.exp(_u(gen, b, math.log(c["gamma"][0]), math.log(c["gamma"][1])))
        if gam.any():
            gamma = torch.where(gam, gamma, torch.ones(b)).to(dev).view(-1, 1, 1, 1)
            img = img.clamp(0, 1) ** gamma
        # Specular highlights.
        spec = _happens(gen, b, c["specular_p"])
        n = torch.randint(c["specular_count"][0], c["specular_count"][1] + 1, (b,), generator=gen)
        u_pos = torch.rand(b, N_SPOTS_MAX, generator=gen)
        radius = _u(gen, b * N_SPOTS_MAX, *c["specular_radius"]).view(b, N_SPOTS_MAX)
        stretch = _u(gen, b * N_SPOTS_MAX * 2, 0.6, 1.4).view(b, N_SPOTS_MAX, 2)
        idx = spec.nonzero().flatten()
        if len(idx):
            d = idx.to(dev)
            alpha = specular_alpha(img[d], n[idx].to(dev), u_pos[idx].to(dev), radius[idx].to(dev),
                                   stretch[idx].to(dev)).unsqueeze(1)
            img[d] = img[d] * (1 - alpha) + alpha
        # Gaussian blur.
        blur = _happens(gen, b, c["blur_p"])
        sigma = _u(gen, b, *c["blur_sigma"])
        idx = blur.nonzero().flatten()
        if len(idx):
            d = idx.to(dev)
            img[d] = gaussian_blur_batch(img[d], sigma[idx].to(dev), c["blur_kernel"])
        # Gaussian noise, last.
        noise = _happens(gen, b, c["noise_p"])
        std = torch.where(noise, _u(gen, b, *c["noise_std"]), torch.zeros(b))
        if noise.any():
            seed = int(torch.randint(2**62, (), generator=gen))
            if device_gen is None:
                device_gen = torch.Generator(device=dev)
            device_gen.manual_seed(seed)
            img = img + torch.randn(img.shape, device=dev, generator=device_gen) * std.to(dev).view(-1, 1, 1, 1)
        return img.clamp(0, 1)
