"""The summary numbers quoted in the report, in one CSV.

    python scripts/findings_numbers.py      # < 5 s; reads per_image.csv and val_uncertainty.csv

One row per (split, setup, method, variant, test set), test sets plus `val`
(the validation reference of scripts/val_uncertainty.py, single pass only):

  n, dice, fail_rate           images, mean Dice, share of images with Dice < 0.5
  mean_u, median_u, mean_u_peak   mean / median primary image uncertainty, mean `peak` (bits)
  dice_at_80, dice_at_80_peak  mean Dice of the 80% most confident images (one point of the
                               risk-coverage curve: what is left after flagging the 20% most
                               uncertain), by the primary and by the `peak` score
  fail_in_top20, fail_in_top20_peak
                               share of the failures (Dice < 0.5) that are among the 20% most
                               uncertain images; a plain-language reading of the same curve,
                               descriptive only (not one of the fixed metrics)

Uncertainty scales differ between models (PraNet and Polyp-PVT are far more
confident overall), so compare mean_u within one model, across test sets.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
KEY = ["split", "setup", "method", "variant", "test_set"]
WRONG_DICE = 0.5
COVERAGE = 0.8


def most_confident(u: np.ndarray, coverage: float = COVERAGE) -> np.ndarray:
    """Indices of the ceil(coverage * n) lowest-uncertainty images (stable order for ties)."""
    k = math.ceil(coverage * len(u))
    return np.argsort(u, kind="stable")[:k]


def summarize(g: pd.DataFrame) -> pd.Series:
    dice = g.dice.to_numpy()
    fail = dice < WRONG_DICE
    out = {"n": len(g), "dice": dice.mean(), "fail_rate": fail.mean(), "mean_u": g.uncertainty.mean(),
           "median_u": g.uncertainty.median(), "mean_u_peak": g.uncertainty_peak.mean()}
    for score, suffix in (("uncertainty", ""), ("uncertainty_peak", "_peak")):
        keep = most_confident(g[score].to_numpy())
        flagged = np.ones(len(g), dtype=bool)
        flagged[keep] = False
        out[f"dice_at_80{suffix}"] = dice[keep].mean()
        out[f"fail_in_top20{suffix}"] = (flagged & fail).sum() / fail.sum() if fail.any() else float("nan")
    return pd.Series(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--tables", type=Path, default=REPO / "results" / "tables")
    args = p.parse_args()
    test = pd.read_csv(args.tables / "per_image.csv")
    val = pd.read_csv(args.tables / "val_uncertainty.csv").assign(test_set="val")
    rows = pd.concat([test, val], ignore_index=True)
    out = rows.groupby(KEY, sort=False).apply(summarize, include_groups=False).reset_index()
    out["n"] = out["n"].astype(int)
    path = args.tables / "findings_numbers.csv"
    out.to_csv(path, index=False, float_format="%.6g")
    print(f"wrote {path} ({len(out)} rows)")


if __name__ == "__main__":
    main()
