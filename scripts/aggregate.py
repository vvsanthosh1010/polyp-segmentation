"""Metrics from prediction files: one row per (split, setup, method, variant, test set).

    python scripts/aggregate.py --machine mac                    # every prediction file of the grid
    python scripts/aggregate.py --split pranet --setup plain     # some of them
    python scripts/aggregate.py --set paths.predictions=/tmp/p --out /tmp/metrics.csv

Writes
`results/tables/metrics.csv` and, next to it, `per_image.csv` (per image:
Dice, IoU, HD95, image-level uncertainty, ground-truth area fraction, so the
size bins and the scatter plots can be made without re-reading the
predictions). LaTeX tables and the LOCO summary are made by scripts/make_tables.py.

Metric definitions (src/eval): Dice/IoU/HD95 per image at
p >= 0.5, averaged per test set, also over non-empty ground truth; pixel ECE
with 15 bins pooled over the test set; Spearman rho(uncertainty, Dice); AURC,
oracle AURC and E-AURC = AURC - oracle. Ground truth comes from
data/processed/masks (the same 352x352 masks the models were tested on).

Empty predictions: `n_pred_empty`, `n_missed`
(empty prediction, non-empty ground truth), the secondary image score `peak`
(for empty predictions recomputed from the stored uint8 maps, otherwise
the stored primary value: `spearman_peak`,
`aurc_peak`, `e_aurc_peak`) and the primary score's AURC over images with a
non-empty prediction only (`aurc_pred_nonempty`, `e_aurc_pred_nonempty`).
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.baselines.models import BASELINES  # noqa: E402
from src.data.dataset import load_split  # noqa: E402
from src.eval.calibration import CalibrationAccumulator  # noqa: E402
from src.eval.metrics import score_image, summarize  # noqa: E402
from src.eval.risk_coverage import risk_coverage, spearman_rho  # noqa: E402
from src.uncertainty.methods import METHODS, VARIANTS, image_uncertainty_peak  # noqa: E402
from src.uncertainty.predictions import load_predictions, prediction_path  # noqa: E402
from src.utils import load_config  # noqa: E402
from src.utils.grid import load_grid  # noqa: E402

COLUMNS = ["split", "setup", "method", "variant", "test_set", "n", "n_gt_empty", "dice", "dice_nonempty",
           "iou", "iou_nonempty", "hd95", "hd95_nonempty", "ece", "spearman", "aurc", "oracle_aurc", "e_aurc",
           "n_pred_empty", "n_missed", "spearman_peak", "aurc_peak", "e_aurc_peak",
           "n_pred_nonempty", "aurc_pred_nonempty", "e_aurc_pred_nonempty"]
PER_IMAGE = ["split", "setup", "method", "variant", "test_set", "image_id", "dice", "iou", "hd95",
             "uncertainty", "uncertainty_peak", "pred_empty", "gt_area"]


def peak_scores(prob: np.ndarray, chunk: int = 64) -> np.ndarray:
    """Secondary image score for (N, H, W) float probabilities, on the CPU."""
    out = [image_uncertainty_peak(torch.from_numpy(prob[i:i + chunk])[:, None]).numpy()
           for i in range(0, len(prob), chunk)]
    return np.concatenate(out)


def read_mask(processed: Path, image_id: str) -> np.ndarray:
    return np.asarray(Image.open(processed / "masks" / f"{image_id}.png")) > 127


def score_file(path: Path, processed: Path, masks: dict[str, np.ndarray]) -> tuple[dict, list[dict]]:
    """Test-set metrics and per-image rows for one prediction file."""
    pred = load_predictions(path)
    # Non-empty prediction: `peak` is the primary score by definition, so take the
    # stored full-precision value; only empty predictions use the uint8 maps.
    # (p >= 0.5 is exact after rounding, so "empty" is the same either way.)
    empty_pred = ~(pred["prob"] >= 0.5).reshape(len(pred["prob"]), -1).any(1)
    peak = pred["uncertainty"].astype(np.float64).copy()
    if empty_pred.any():
        peak[empty_pred] = peak_scores(pred["prob"][empty_pred])
    acc = CalibrationAccumulator()
    scores, rows = [], []
    for prob, unc, upk, iid in zip(pred["prob"], pred["uncertainty"], peak, pred["image_id"], strict=True):
        gt = masks.get(iid)
        if gt is None:
            gt = masks[iid] = read_mask(processed, iid)
        s = score_image(prob, gt)
        acc.add(prob, gt)
        scores.append(s)
        rows.append({"image_id": iid, "dice": s.dice, "iou": s.iou, "hd95": s.hd95,
                     "uncertainty": float(unc), "uncertainty_peak": float(upk), "pred_empty": s.pred_empty,
                     "gt_area": float(gt.mean())})
    out = summarize(scores)
    dice = np.array([r["dice"] for r in rows])
    unc = np.array([r["uncertainty"] for r in rows])
    rc = risk_coverage(unc, dice)
    out.update(ece=acc.ece(), spearman=spearman_rho(unc, dice), aurc=rc.aurc, oracle_aurc=rc.oracle_aurc,
               e_aurc=rc.aurc - rc.oracle_aurc)
    empty = np.array([r["pred_empty"] for r in rows])
    gt_empty = np.array([s.gt_empty for s in scores])
    rc_peak = risk_coverage(peak, dice)
    out.update(n_pred_empty=int(empty.sum()), n_missed=int((empty & ~gt_empty).sum()),
               spearman_peak=spearman_rho(peak, dice), aurc_peak=rc_peak.aurc,
               e_aurc_peak=rc_peak.aurc - rc_peak.oracle_aurc, n_pred_nonempty=int((~empty).sum()))
    if (~empty).sum() >= 2:
        rc_ne = risk_coverage(unc[~empty], dice[~empty])
        out.update(aurc_pred_nonempty=rc_ne.aurc, e_aurc_pred_nonempty=rc_ne.aurc - rc_ne.oracle_aurc)
    else:
        out.update(aurc_pred_nonempty=float("nan"), e_aurc_pred_nonempty=float("nan"))
    return out, rows


def fmt(v: object) -> object:
    return f"{v:.6g}" if isinstance(v, float) else v


def main() -> None:
    grid = load_grid()
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--machine", default=None)
    p.add_argument("--split", nargs="*", default=list(grid.splits))
    p.add_argument("--setup", nargs="*", default=list(grid.setups) + list(BASELINES),
                   help="default: the grid setups plus the released baselines (pranet only)")
    p.add_argument("--out", type=Path, default=None, help="default: results/tables/metrics.csv")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = p.parse_args()
    cfg = load_config(machine=args.machine, overrides=args.set)
    out = args.out or Path(cfg["paths"]["results"]) / "tables" / "metrics.csv"
    processed = Path(cfg["paths"]["data_processed"])
    masks: dict[str, np.ndarray] = {}
    table, per_image = [], []
    for split in args.split:
        tests = list(load_split(cfg["paths"]["splits"], split)["test"])
        for setup in args.setup:
            for method in METHODS:
                for variant in VARIANTS:
                    for ts in tests:
                        path = prediction_path(cfg["paths"]["predictions"], split, setup, method, variant, ts)
                        if not path.exists():
                            continue
                        key = {"split": split, "setup": setup, "method": method, "variant": variant,
                               "test_set": ts}
                        metrics, rows = score_file(path, processed, masks)
                        table.append({**key, **metrics})
                        per_image += [{**key, **r} for r in rows]
                        print(f"{split}/{setup} {method}_{variant} {ts}: Dice {metrics['dice']:.3f}  "
                              f"ECE {metrics['ece']:.4f}  rho {metrics['spearman']:.2f}  "
                              f"AURC {metrics['aurc']:.3f}", flush=True)
    if not table:
        sys.exit("no prediction files found")
    out.parent.mkdir(parents=True, exist_ok=True)
    for path, cols, rows in ((out, COLUMNS, table), (out.with_name("per_image.csv"), PER_IMAGE, per_image)):
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows({k: fmt(v) for k, v in r.items()} for r in rows)
    print(f"wrote {out} ({len(table)} rows) and {out.with_name('per_image.csv')} ({len(per_image)} rows)")


if __name__ == "__main__":
    main()
