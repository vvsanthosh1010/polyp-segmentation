"""Training loss, BCE-with-logits + soft Dice.

Soft Dice is computed *per image*, then averaged over the batch:
    dice_i = (2 * sum(p * g) + s) / (sum(p) + sum(g) + s),   p = sigmoid(logit)
with smoothing s = 1. The smoothing keeps the loss defined for frames with an
empty ground-truth mask: an empty mask with an all-background prediction gives
dice = 1 (loss 0), matching the metric's "both empty -> 1" rule, and any
predicted foreground on such a frame is penalized. Per image (not pooled over
the batch) so a small polyp counts as much as a large one.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    """1 - mean per-image soft Dice. `logits`, `target`: (B, 1, H, W)."""
    prob = torch.sigmoid(logits.float()).flatten(1)
    target = target.float().flatten(1)
    inter = (prob * target).sum(1)
    dice = (2 * inter + smooth) / (prob.sum(1) + target.sum(1) + smooth)
    return 1 - dice.mean()


class BCEDiceLoss(nn.Module):
    """bce_weight * pixel BCE-with-logits + dice_weight * soft Dice loss."""

    def __init__(self, bce_weight: float = 1.0, dice_weight: float = 1.0, smooth: float = 1.0) -> None:
        super().__init__()
        self.bce_weight, self.dice_weight, self.smooth = bce_weight, dice_weight, smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits.float(), target.float())
        return self.bce_weight * bce + self.dice_weight * soft_dice_loss(logits, target, self.smooth)
