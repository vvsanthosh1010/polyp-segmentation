"""Uncertainty methods.

A *member* is one trained model with its fitted temperature T
(`runs/{split}/{setup}/seed{k}/best.pt` + `temperature.json`).

    single      seed-0 member, one deterministic pass (eval mode)
    mc_dropout  seed-0 member, dropout on and BatchNorm in eval mode, 20 passes
    tta         seed-0 member, 6 views (src/uncertainty/tta.py), inverted on the logits
    ensemble    every seed's member, one deterministic pass each

Averaging rule: each pass's logits are divided by the temperature of the
member that produced them, passed through a sigmoid, and the probabilities
are averaged. `raw` uses T = 1 for every member, `ts` the fitted T; both come
from the *same* forward passes (each pass is computed once and both averages
are accumulated from it), so they differ only by the temperature.

Pixel uncertainty: binary entropy of the averaged probability, in bits
(0 = certain, 1 = p of 0.5). Image-level uncertainty: mean pixel entropy over
the predicted mask (p >= 0.5) dilated by a Euclidean disk of radius 7 pixels,
i.e. every pixel within distance 7 of the predicted mask, computed with a
distance transform (a single predicted pixel grows to exactly 149 pixels);
if the prediction is empty, the mean entropy over the whole image.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy import ndimage
from torch import nn

from src.models.unet import build_from_config, enable_mc_dropout
from src.uncertainty.tta import TTA_VIEWS, apply_view, invert_view

METHODS = ("single", "mc_dropout", "tta", "ensemble")
VARIANTS = ("raw", "ts")
MC_PASSES = 20
DILATION_RADIUS = 7
EPS = 1e-6


@dataclass
class Member:
    model: nn.Module
    temperature: float
    name: str = ""


def load_member(run_dir: Path, device: torch.device) -> Member:
    """Model from `best.pt` (architecture from the run's config.yaml, no weight
    download) and T from `temperature.json`."""
    run_dir = Path(run_dir)
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    model = build_from_config(cfg, pretrained=False)
    state = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
    if isinstance(state.get("model"), dict):  # older format: {"model": state_dict, "epoch", "val_dice"}
        state = state["model"]
    model.load_state_dict(state)
    t = json.loads((run_dir / "temperature.json").read_text())["temperature"]
    return Member(model.to(device).eval(), float(t), str(run_dir))


def forward_passes(method: str, members: list[Member], x: torch.Tensor,
                   mc_passes: int = MC_PASSES) -> Iterator[tuple[torch.Tensor, float]]:
    """Yield (logits on the original grid, member temperature) for every pass."""
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; use one of {METHODS}")
    if method == "ensemble":
        if len(members) < 2:
            raise ValueError("ensemble needs the members of every seed")
        for m in members:
            m.model.eval()
            yield m.model(x), m.temperature
        return
    m = members[0]  # single / mc_dropout / tta use the seed-0 member only
    if method == "single":
        m.model.eval()
        yield m.model(x), m.temperature
    elif method == "mc_dropout":
        enable_mc_dropout(m.model)
        try:
            for _ in range(mc_passes):
                yield m.model(x), m.temperature
        finally:
            m.model.eval()
    else:  # tta
        m.model.eval()
        size = tuple(x.shape[-2:])
        for view in TTA_VIEWS:
            yield invert_view(m.model(apply_view(x, view)), view, size), m.temperature


@torch.no_grad()
def predict(method: str, members: list[Member], x: torch.Tensor,
            mc_passes: int = MC_PASSES) -> dict[str, torch.Tensor]:
    """Averaged foreground probability (B, 1, H, W) for `raw` and `ts`."""
    sums: dict[str, torch.Tensor] = {}
    n = 0
    for logits, t in forward_passes(method, members, x, mc_passes):
        logits = logits.float()
        for variant, temp in (("raw", 1.0), ("ts", t)):
            p = torch.sigmoid(logits / temp)
            sums[variant] = sums[variant] + p if variant in sums else p
        n += 1
    return {v: s / n for v, s in sums.items()}


def binary_entropy(p: torch.Tensor) -> torch.Tensor:
    """H(p) = -p log2 p - (1 - p) log2 (1 - p), in bits."""
    p = p.clamp(EPS, 1 - EPS)
    return -(p * torch.log2(p) + (1 - p) * torch.log2(1 - p))


def dilate(mask: torch.Tensor, radius: float = DILATION_RADIUS) -> torch.Tensor:
    """All pixels within Euclidean distance `radius` of a (B, 1, H, W) mask.

    `distance_transform_edt(~m)` gives each pixel's distance to the nearest
    mask pixel (0 on the mask); thresholding at `radius` is a dilation by a
    Euclidean disk. Runs on the CPU (SciPy) and returns on the input's device.
    An empty mask stays empty.
    """
    m = mask.detach().cpu().numpy().astype(bool)
    out = np.zeros_like(m)
    for b in range(m.shape[0]):
        if m[b, 0].any():
            out[b, 0] = ndimage.distance_transform_edt(~m[b, 0]) <= radius
    return torch.from_numpy(out).to(mask.device)


def image_uncertainty(prob: torch.Tensor, entropy: torch.Tensor | None = None,
                      radius: int = DILATION_RADIUS) -> torch.Tensor:
    """Per-image score (B,): mean entropy over the dilated predicted mask, or
    over the whole image when the prediction is empty."""
    entropy = binary_entropy(prob) if entropy is None else entropy
    pred = prob >= 0.5
    region = dilate(pred, radius)
    empty = ~pred.flatten(1).any(1)
    region[empty] = True
    region = region.flatten(1).float()
    return (entropy.flatten(1) * region).sum(1) / region.sum(1)


def image_uncertainty_peak(prob: torch.Tensor, entropy: torch.Tensor | None = None,
                           radius: int = DILATION_RADIUS) -> torch.Tensor:
    """Secondary per-image score (B,), `peak`: the primary score for a
    non-empty prediction; for an empty one, the most probable pixel (first in
    row-major order if tied) is treated as a one-pixel prediction and dilated
    the same way (149 pixels away from the border), so a missed polyp the model
    was unsure about is no longer scored by its confident background."""
    entropy = binary_entropy(prob) if entropy is None else entropy
    pred = prob >= 0.5
    empty = ~pred.flatten(1).any(1)
    seed = pred.clone()
    if empty.any():
        flat = seed.flatten(1)                       # view of seed
        peak = prob.flatten(1).argmax(1)             # first maximum in row-major order
        rows = empty.nonzero().flatten()
        flat[rows, peak[rows]] = True
    region = dilate(seed, radius).flatten(1).float()
    return (entropy.flatten(1) * region).sum(1) / region.sum(1)
