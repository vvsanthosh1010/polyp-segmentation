"""In-distribution reference for "does uncertainty rise at an unseen center?".

    python scripts/val_uncertainty.py --machine mac        # ~2 min on the Mac

LOCO folds have predictions only on their held-out center, so there is no
in-distribution test set to compare with. The reference is each split's
**validation** set: images from the same centers as training, never trained
on (grouped by video, so no frame of a validation video is in training).
For every split and setup of the grid, the seed-0 model's single pass (raw
and TS) is run on the validation set; per image: Dice, primary and `peak`
image uncertainty. Written to results/tables/val_uncertainty.csv.

Caveat: validation data chose the best epoch (early stopping) and fitted T,
so it is a slightly optimistic reference: Dice there is a little higher than
on a fresh in-distribution set would be.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.data.dataset import build_loader  # noqa: E402
from src.eval.metrics import score_image  # noqa: E402
from src.uncertainty.methods import (binary_entropy, image_uncertainty, image_uncertainty_peak,  # noqa: E402
                                     load_member, predict)
from src.uncertainty.predictions import to_uint8  # noqa: E402
from src.utils import get_device, get_logger, load_config  # noqa: E402
from src.utils.grid import load_grid  # noqa: E402

log = get_logger("val_uncertainty")


@torch.no_grad()
def run(cfg: dict, split: str, setup: str, device: torch.device, batch_size: int) -> list[dict]:
    run_dir = Path(cfg["paths"]["runs"]) / split / setup / "seed0"
    member = load_member(run_dir, device)
    rows = []
    for batch in build_loader(cfg, "val", batch_size=batch_size):
        probs = predict("single", [member], batch["image"].to(device))
        masks = batch["mask"][:, 0].numpy() > 0.5
        for variant, p in probs.items():
            h = binary_entropy(p)
            unc = image_uncertainty(p, h).cpu().numpy()
            peak = image_uncertainty_peak(p, h).cpu().numpy()
            # Score from the uint8-rounded map, exactly as the test predictions are scored.
            prob8 = to_uint8(p[:, 0].cpu().numpy()).astype(np.float32) / 255
            for i, iid in enumerate(batch["image_id"]):
                s = score_image(prob8[i], masks[i])
                rows.append({"split": split, "setup": setup, "method": "single", "variant": variant,
                             "image_id": iid, "dice": s.dice, "uncertainty": float(unc[i]),
                             "uncertainty_peak": float(peak[i]), "pred_empty": s.pred_empty,
                             "gt_empty": s.gt_empty})
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--machine", default=None)
    p.add_argument("--batch-size", type=int, default=8)
    args = p.parse_args()
    grid = load_grid()
    rows = []
    for split in grid.splits:
        for setup in grid.setups:
            cfg = load_config(setup, args.machine, [f"split={split}"])
            device = get_device(cfg["device"])
            if not (Path(cfg["paths"]["runs"]) / split / setup / "seed0" / "DONE").exists():
                log.info("%s/%s: seed 0 not finished, skipped", split, setup)
                continue
            r = run(cfg, split, setup, device, args.batch_size)
            d = pd.DataFrame(r)
            ts = d[d.variant == "ts"]
            log.info("%s/%s val: %d images, Dice %.3f, mean uncertainty (TS) %.3f", split, setup,
                     len(ts), ts.dice.mean(), ts.uncertainty.mean())
            rows += r
    out = Path(load_config()["paths"]["results"]) / "tables" / "val_uncertainty.csv"
    pd.DataFrame(rows).to_csv(out, index=False, float_format="%.6g")
    log.info("wrote %s (%d rows)", out, len(rows))


if __name__ == "__main__":
    main()
