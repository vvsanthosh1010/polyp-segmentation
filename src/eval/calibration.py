"""Pixel-level calibration.

ECE: 15 equal-width bins on the *foreground probability* p in [0, 1], pooled
over all pixels of a test set. For each bin b with n_b pixels:
    gap_b = | mean p in b  -  fraction of foreground pixels in b |
    ECE   = sum_b (n_b / N) * gap_b
This is the binary reliability diagram (predicted foreground probability vs.
observed foreground frequency), not the "max-confidence" form used for
multi-class classification. Pooling uses running sums, so a test set never
has to fit in memory at once.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

N_BINS = 15


@dataclass
class CalibrationAccumulator:
    """Running per-bin sums over many images; call `add` per image, then read results."""
    n_bins: int = N_BINS
    count: np.ndarray = field(init=False)     # pixels per bin
    sum_prob: np.ndarray = field(init=False)  # sum of p per bin
    sum_pos: np.ndarray = field(init=False)   # foreground pixels per bin

    def __post_init__(self) -> None:
        self.count = np.zeros(self.n_bins, dtype=np.int64)
        self.sum_prob = np.zeros(self.n_bins, dtype=np.float64)
        self.sum_pos = np.zeros(self.n_bins, dtype=np.int64)

    def bin_index(self, prob: np.ndarray) -> np.ndarray:
        """Bin b covers [b/n, (b+1)/n); p = 1 goes in the last bin."""
        return np.minimum((prob * self.n_bins).astype(np.int64), self.n_bins - 1)

    def add(self, prob: np.ndarray, gt: np.ndarray) -> None:
        """Add one image: foreground probabilities and the binary ground truth."""
        prob = np.asarray(prob, dtype=np.float64).ravel()
        gt = np.asarray(gt, dtype=bool).ravel()
        if prob.shape != gt.shape:
            raise ValueError("prob and gt must have the same number of pixels")
        if prob.size and (prob.min() < 0 or prob.max() > 1):
            raise ValueError("probabilities must be in [0, 1]")
        idx = self.bin_index(prob)
        self.count += np.bincount(idx, minlength=self.n_bins)
        self.sum_prob += np.bincount(idx, weights=prob, minlength=self.n_bins)
        self.sum_pos += np.bincount(idx, weights=gt, minlength=self.n_bins).astype(np.int64)

    def ece(self) -> float:
        total = self.count.sum()
        if total == 0:
            raise ValueError("no pixels added")
        nz = self.count > 0
        gap = np.abs(self.sum_prob[nz] / self.count[nz] - self.sum_pos[nz] / self.count[nz])
        return float((self.count[nz] / total * gap).sum())

    def reliability(self) -> dict[str, np.ndarray]:
        """Reliability-diagram data per bin: edges, centers, mean predicted p,
        observed foreground frequency, pixel count (NaN for empty bins)."""
        edges = np.linspace(0.0, 1.0, self.n_bins + 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean_prob = np.where(self.count > 0, self.sum_prob / self.count, np.nan)
            freq = np.where(self.count > 0, self.sum_pos / self.count, np.nan)
        return {"edges": edges, "centers": (edges[:-1] + edges[1:]) / 2,
                "mean_prob": mean_prob, "observed_freq": freq, "count": self.count.copy()}


def pixel_ece(probs: list[np.ndarray], gts: list[np.ndarray], n_bins: int = N_BINS) -> float:
    """Convenience: pooled ECE over a list of images."""
    acc = CalibrationAccumulator(n_bins)
    for p, g in zip(probs, gts, strict=True):
        acc.add(p, g)
    return acc.ece()
