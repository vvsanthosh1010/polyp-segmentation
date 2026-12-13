"""Does image-level uncertainty flag the images where segmentation fails?

- Spearman rho between image-level uncertainty and per-image Dice. Useful
  uncertainty gives rho < 0 (more uncertain -> lower Dice).
- Risk-coverage: sort images by uncertainty, most confident first. At coverage
  k/n (keep the k most confident images), risk = 1 - mean Dice of those k.
  AURC = mean of the risk over k = 1..n (area under the discrete curve).
  Lower is better.
- Reference points: the oracle AURC (sort by true Dice, best first) is the
  lowest possible; E-AURC = AURC - oracle AURC removes the part that only
  depends on how good the model's Dice is, which makes methods with different
  accuracy easier to compare.

Ties in uncertainty are broken by averaging the risk over all orders of the
tied images (equivalently: tied images enter together, each contributing its
mean Dice), so the result never depends on the input order.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import spearmanr


@dataclass(frozen=True)
class RiskCoverage:
    coverage: np.ndarray  # k/n for k = 1..n
    risk: np.ndarray      # 1 - mean Dice of the k most confident images
    aurc: float
    oracle_aurc: float

    @property
    def e_aurc(self) -> float:
        return self.aurc - self.oracle_aurc


def _check(uncertainty: np.ndarray, dice: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    u, d = np.asarray(uncertainty, dtype=np.float64), np.asarray(dice, dtype=np.float64)
    if u.shape != d.shape or u.ndim != 1 or u.size == 0:
        raise ValueError("need two non-empty 1-D arrays of equal length")
    if np.isnan(u).any() or np.isnan(d).any():
        raise ValueError("NaN in uncertainty or Dice")
    return u, d


def _risk_curve(order_key: np.ndarray, dice: np.ndarray) -> np.ndarray:
    """Risk at every coverage when images are taken in ascending `order_key`.
    Tied keys share their group's mean Dice (order-independent)."""
    order = np.argsort(order_key, kind="stable")
    key, d = order_key[order], dice[order].copy()
    start = 0
    for end in range(1, len(key) + 1):
        if end == len(key) or key[end] != key[start]:
            d[start:end] = d[start:end].mean()
            start = end
    return 1.0 - np.cumsum(d) / np.arange(1, len(d) + 1)


def risk_coverage(uncertainty: np.ndarray, dice: np.ndarray) -> RiskCoverage:
    """Risk-coverage curve, AURC and the oracle AURC."""
    u, d = _check(uncertainty, dice)
    risk = _risk_curve(u, d)
    oracle = _risk_curve(-d, d)  # best possible ranking: highest Dice first
    n = len(d)
    return RiskCoverage(np.arange(1, n + 1) / n, risk, float(risk.mean()), float(oracle.mean()))


def spearman_rho(uncertainty: np.ndarray, dice: np.ndarray) -> float:
    """Spearman rank correlation (ties get average ranks). NaN if either is constant."""
    u, d = _check(uncertainty, dice)
    if np.all(u == u[0]) or np.all(d == d[0]):
        return float("nan")
    return float(spearmanr(u, d).statistic)
