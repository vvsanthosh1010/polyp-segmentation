"""Fourier amplitude mixing, the `fourier` setup.

The low-frequency *amplitude* spectrum of an endoscopy frame carries mostly
"style" (colour cast, illumination, overall contrast: what differs between
centres and devices), while the *phase* carries the structure (edges, the
polyp). Mixing the low-frequency amplitude with that of a frame from another
centre therefore changes the look of the image but not its content, so the
mask stays as it is.

With probability `prob` (0.5), for a training image x:
  1. pick a random training image y from a *different source* (another centre
     in LOCO; Kvasir vs. ClinicDB in the PraNet protocol). `C2orC5` frames
     come from C2 or C5, so they are never paired with C2, C5 or each other;
  2. per channel: 2-D FFT, amplitude A and phase P, `fftshift` (zero frequency
     at index (H//2, W//2));
  3. in the centred square window of side 2*floor(beta*min(H, W)) (34 px for
     352 and beta = 0.05), rows/cols [c - b, c + b) with b = floor(beta*min),
     set A = (1 - lam) * A_x + lam * A_y with lam ~ U(0, 1);
  4. keep the original phase, inverse FFT, take the real part, clip to
     [0, 255]. The mask is unchanged.

About the real part: an even-sided window is not symmetric around the zero
frequency (it holds frequency -b but not +b), so the mixed spectrum is not
exactly Hermitian and the inverse FFT has a small imaginary part. Taking the
real part keeps the phase exactly (phase is antisymmetric for real images)
and only averages the amplitude of the one unpaired row and column with its
mirror. We keep the window as specified; the phase test checks this.

The mixing runs on the raw (un-augmented) frame, before the geometric step,
with an un-augmented partner. Randomness: global torch RNG (per-worker seeded).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import tv_tensors

AMBIGUOUS_SOURCE = "C2orC5"
_AMBIGUOUS_MEMBERS = ("C2", "C5", AMBIGUOUS_SOURCE)


def different_source(a: str, b: str) -> bool:
    """True if two source labels are surely different domains."""
    if a == b:
        return False
    if AMBIGUOUS_SOURCE in (a, b):
        other = b if a == AMBIGUOUS_SOURCE else a
        return other not in _AMBIGUOUS_MEMBERS
    return True


def window_bounds(h: int, w: int, beta: float) -> tuple[int, int, int, int]:
    """Rows [r0, r1) and cols [c0, c1) of the centred square window, after fftshift."""
    b = math.floor(beta * min(h, w))
    cy, cx = h // 2, w // 2
    return cy - b, cy + b, cx - b, cx + b


def mix_amplitude(img: torch.Tensor, other: torch.Tensor, lam: float, beta: float) -> torch.Tensor:
    """Core operation on float (C, H, W) tensors; returns the unclipped real image (float64)."""
    if img.shape != other.shape:
        raise ValueError(f"shapes differ: {tuple(img.shape)} vs {tuple(other.shape)}")
    f_img = torch.fft.fftshift(torch.fft.fft2(img.double()), dim=(-2, -1))
    f_oth = torch.fft.fftshift(torch.fft.fft2(other.double()), dim=(-2, -1))
    amp, phase = f_img.abs(), f_img.angle()
    r0, r1, c0, c1 = window_bounds(img.shape[-2], img.shape[-1], beta)
    amp[..., r0:r1, c0:c1] = (1 - lam) * amp[..., r0:r1, c0:c1] + lam * f_oth.abs()[..., r0:r1, c0:c1]
    mixed = torch.polar(amp, phase)
    return torch.fft.ifft2(torch.fft.ifftshift(mixed, dim=(-2, -1))).real


def fourier_mix_uint8(img: torch.Tensor, other: torch.Tensor, lam: float, beta: float) -> torch.Tensor:
    """uint8 (3, H, W) in, uint8 out: mix, clip to [0, 255], round."""
    out = mix_amplitude(img.float(), other.float(), lam, beta)
    return out.clamp(0, 255).round().to(torch.uint8)


class FourierMix:
    """Image-only style step for the training set: picks a partner from a
    different source among `ids` and mixes amplitudes with probability `prob`."""

    def __init__(self, ids: Sequence[str], sources: Sequence[str], processed_dir: Path,
                 prob: float = 0.5, beta: float = 0.05) -> None:
        self.ids, self.processed_dir = list(ids), Path(processed_dir)
        self.prob, self.beta = prob, beta
        labels = sorted(set(sources))
        by_label = {s: np.array([i for i, t in enumerate(sources) if t == s]) for s in labels}
        # For each source, every training index it may be paired with.
        self.partners = {s: np.concatenate([by_label[t] for t in labels if different_source(s, t)] or
                                           [np.array([], dtype=int)]) for s in labels}
        lonely = [s for s, p in self.partners.items() if len(p) == 0]
        if lonely:
            raise ValueError(f"no different-source partner for {lonely}; Fourier mixing needs >= 2 sources")

    def load(self, idx: int) -> torch.Tensor:
        arr = np.asarray(Image.open(self.processed_dir / "images" / f"{self.ids[idx]}.png").convert("RGB"))
        return torch.from_numpy(arr.copy()).permute(2, 0, 1)

    def __call__(self, image: torch.Tensor, source: str) -> torch.Tensor:
        if not (self.prob > 0 and float(torch.rand(())) < self.prob):
            return image
        pool = self.partners[source]
        partner = self.load(int(pool[int(torch.randint(len(pool), ()))]))
        lam = float(torch.rand(()))
        return tv_tensors.Image(fourier_mix_uint8(image.as_subclass(torch.Tensor), partner, lam, self.beta))
