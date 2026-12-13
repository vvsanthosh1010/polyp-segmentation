"""Released PraNet and Polyp-PVT checkpoints on the five PraNet-protocol test sets.

    python scripts/run_baselines.py --machine mac
    python scripts/aggregate.py --split pranet       # scores them with our metric code
    python scripts/speed_table.py --machine mac      # speed, next to our U-Net's methods

Predictions: predictions/pranet/{PraNet,PolypPVT}/single_raw/{test_set}.npz,
the same format as our U-Net (src/uncertainty/predictions.py), so aggregate.py
scores them unchanged. Only `single` and `raw`: one deterministic pass, no
temperature (our validation images are part of their training set, so a
temperature fitted there would be biased; and they have no dropout to sample).
Existing files are skipped.

"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.baselines.models import BASELINES, CHECKPOINTS, load_baseline  # noqa: E402
from src.data.dataset import build_loader, load_split  # noqa: E402
from src.uncertainty.methods import binary_entropy, image_uncertainty  # noqa: E402
from src.uncertainty.predictions import prediction_path, save_predictions, to_uint8  # noqa: E402
from src.utils import get_device, get_logger, load_config  # noqa: E402

log = get_logger("baselines")
SPLIT, METHOD, VARIANT = "pranet", "single", "raw"


@torch.no_grad()
def predict_test_set(model: torch.nn.Module, loader: torch.utils.data.DataLoader,
                     device: torch.device) -> dict[str, np.ndarray | list[str]]:
    """sigmoid(logits) of the official output; uncertainty from full-precision probabilities."""
    probs, unc, ids = [], [], []
    for batch in loader:
        p = torch.sigmoid(model(batch["image"].to(device)))
        unc.append(image_uncertainty(p, binary_entropy(p)).cpu().numpy())
        probs.append(to_uint8(p[:, 0].cpu().numpy()))
        ids.extend(batch["image_id"])
    return {"prob": np.concatenate(probs), "uncertainty": np.concatenate(unc), "image_id": ids}


def run_predictions(cfg: dict, device: torch.device, names: list[str], batch_size: int) -> None:
    pred_dir = cfg["paths"]["predictions"]
    test_sets = list(load_split(cfg["paths"]["splits"], SPLIT)["test"])
    for name in names:
        todo = [ts for ts in test_sets if not prediction_path(pred_dir, SPLIT, name, METHOD, VARIANT, ts).exists()]
        if not todo:
            log.info("%s: all predictions exist", name)
            continue
        model = load_baseline(name, device)
        for ts in todo:
            t0 = time.time()
            r = predict_test_set(model, build_loader(cfg, f"test:{ts}", batch_size=batch_size), device)
            meta = {"split": SPLIT, "setup": name, "method": METHOD, "variant": VARIANT, "test_set": ts,
                    "members": [str(CHECKPOINTS[name].relative_to(REPO))], "temperatures": [1.0],
                    "output": "res2 (lateral_map_2)" if name == "PraNet" else "P1 + P2",
                    "postprocess": "sigmoid (no min-max)", "device": str(device)}
            save_predictions(prediction_path(pred_dir, SPLIT, name, METHOD, VARIANT, ts),
                             r["prob"], r["uncertainty"], r["image_id"], meta)
            log.info("%s %s: %d images in %.0fs", name, ts, len(r["image_id"]), time.time() - t0)
        del model


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--machine", default=None)
    p.add_argument("--models", nargs="*", default=list(BASELINES), choices=BASELINES)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = p.parse_args()
    cfg = load_config(machine=args.machine, overrides=list(args.set) + [f"split={SPLIT}"])
    device = get_device(cfg["device"])
    run_predictions(cfg, device, args.models, args.batch_size)


if __name__ == "__main__":
    main()
