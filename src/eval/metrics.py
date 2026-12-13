"""Per-image segmentation metrics with fixed empty-mask rules.

- Dice / IoU at threshold 0.5 (a pixel is foreground if p >= 0.5).
  Both masks empty -> 1. Exactly one empty -> 0 (follows from the formula).
- HD95: 95th percentile of symmetric surface distances, in pixels at the
  evaluated resolution (352x352). Exactly one mask empty -> the image
  diagonal (497.8 at 352x352). Both empty -> 0.

HD95 convention (several exist): surface pixels are mask pixels removed by
one binary erosion with a 4-connected cross; distances are Euclidean from each
surface pixel of one mask to the nearest surface pixel of the other, in both
directions; the 95th percentile is taken over both directions pooled. This is
the MedPy `hd95` definition, which is widely used for polyp segmentation.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
from scipy import ndimage

THRESHOLD = 0.5
_CROSS = ndimage.generate_binary_structure(2, 1)


def binarize(prob: np.ndarray, threshold: float = THRESHOLD) -> np.ndarray:
    """Probability map -> boolean mask (p >= threshold)."""
    return np.asarray(prob) >= threshold


def _check(pred: np.ndarray, gt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pred, gt = np.asarray(pred, dtype=bool), np.asarray(gt, dtype=bool)
    if pred.shape != gt.shape or pred.ndim != 2:
        raise ValueError(f"need two 2-D masks of equal shape, got {pred.shape} and {gt.shape}")
    return pred, gt


def dice(pred: np.ndarray, gt: np.ndarray) -> float:
    """2|P∩G| / (|P|+|G|); both empty -> 1."""
    pred, gt = _check(pred, gt)
    total = int(pred.sum()) + int(gt.sum())
    if total == 0:
        return 1.0
    return 2.0 * int((pred & gt).sum()) / total


def iou(pred: np.ndarray, gt: np.ndarray) -> float:
    """|P∩G| / |P∪G|; both empty -> 1."""
    pred, gt = _check(pred, gt)
    union = int((pred | gt).sum())
    if union == 0:
        return 1.0
    return int((pred & gt).sum()) / union


def surface(mask: np.ndarray) -> np.ndarray:
    """Boundary pixels: the mask minus its erosion (4-connected).
    Erosion treats outside the image as background, so a mask touching
    the image edge has its edge pixels on the surface."""
    return mask & ~ndimage.binary_erosion(mask, structure=_CROSS, border_value=0)


def surface_distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance from every surface pixel of `a` to the nearest surface pixel of `b`."""
    sa, sb = surface(a), surface(b)
    # distance_transform_edt gives, for every nonzero pixel, the distance to the nearest zero pixel.
    return ndimage.distance_transform_edt(~sb)[sa]


def hd95(pred: np.ndarray, gt: np.ndarray) -> float:
    """95th-percentile symmetric Hausdorff distance in pixels (see module docstring)."""
    pred, gt = _check(pred, gt)
    p_any, g_any = bool(pred.any()), bool(gt.any())
    if not p_any and not g_any:
        return 0.0
    if p_any != g_any:
        return image_diagonal(pred.shape)
    d = np.concatenate([surface_distances(pred, gt), surface_distances(gt, pred)])
    return float(np.percentile(d, 95))


def image_diagonal(shape: tuple[int, ...]) -> float:
    """Penalty when exactly one mask is empty: sqrt(H^2 + W^2) (497.8 at 352x352)."""
    return math.hypot(shape[0], shape[1])


@dataclass(frozen=True)
class ImageScores:
    """Metrics for one image. `gt_empty` lets callers report the non-empty subset."""
    dice: float
    iou: float
    hd95: float
    gt_empty: bool
    pred_empty: bool


def score_image(prob_or_mask: np.ndarray, gt: np.ndarray, threshold: float = THRESHOLD) -> ImageScores:
    """All per-image metrics. A float input is treated as probabilities and thresholded."""
    arr = np.asarray(prob_or_mask)
    pred = arr if arr.dtype == bool else binarize(arr, threshold)
    pred, gt = _check(pred, gt)
    return ImageScores(dice(pred, gt), iou(pred, gt), hd95(pred, gt), not gt.any(), not pred.any())


def summarize(scores: list[ImageScores]) -> dict[str, float]:
    """Means over one test set, plus means over frames with a non-empty ground truth
    (so the both-empty -> 1 rule can't hide failures)."""
    if not scores:
        raise ValueError("no scores")
    rows = [asdict(s) for s in scores]
    non_empty = [r for r in rows if not r["gt_empty"]]
    out = {"n": len(rows), "n_gt_empty": len(rows) - len(non_empty)}
    for m in ("dice", "iou", "hd95"):
        out[m] = float(np.mean([r[m] for r in rows]))
        out[f"{m}_nonempty"] = float(np.mean([r[m] for r in non_empty])) if non_empty else float("nan")
    return out
