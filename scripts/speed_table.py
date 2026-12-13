"""Inference speed of every uncertainty method and both baselines, in one process.

    python scripts/speed_table.py --machine mac

Writes results/tables/speed.csv: images/s at batch 1, 352x352, fp32, 20
warm-up + 100 timed iterations on one input already on the device
(src/eval/speed.py). Everything is timed in the
same process, one after another, so the numbers compare.

What one "image" costs per method: the forward passes plus averaging into one
probability map, `sigmoid(logits / T)` averaged over passes (the `ts`
variant; `raw` costs the same). The image-level score (entropy, dilation)
is not included: it is the same CPU step for every method.
  * U-Net single: 1 pass; MC dropout: 20 passes; TTA: 6 views (with the
    inverse transforms); ensemble: 3 members (pranet/plain seeds 0-2).
  * PraNet, Polyp-PVT: 1 pass of the official output, sigmoid.
U-Net timings use the pranet/plain runs; every U-Net run has the same
architecture, so the speed is the same for every split and setup.
"""

from __future__ import annotations

import argparse
import csv
import platform
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.baselines.models import BASELINES, load_baseline  # noqa: E402
from src.eval.speed import ITERS, WARMUP, measure_speed  # noqa: E402
from src.uncertainty.methods import MC_PASSES, METHODS, forward_passes, load_member  # noqa: E402
from src.utils import get_device, get_logger, load_config  # noqa: E402
from src.utils.grid import load_grid  # noqa: E402

log = get_logger("speed")
COLUMNS = ["model", "method", "passes", "images_per_s", "ms_per_image", "params_m", "device", "machine",
           "batch", "size", "precision", "warmup", "iters"]


def averaged(method: str, members: list, mc_passes: int):
    """forward(x) -> averaged probability map, as in src/uncertainty/methods.predict (one variant)."""
    def forward(x: torch.Tensor) -> torch.Tensor:
        total, n = None, 0
        for logits, t in forward_passes(method, members, x, mc_passes):
            p = torch.sigmoid(logits.float() / t)
            total = p if total is None else total + p
            n += 1
        return total / n
    return forward


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--machine", default=None)
    p.add_argument("--iters", type=int, default=ITERS)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = p.parse_args()
    cfg = load_config(machine=args.machine, overrides=list(args.set) + ["split=pranet"])
    device = get_device(cfg["device"])
    size = cfg["data"]["image_size"]
    runs = Path(cfg["paths"]["runs"]) / "pranet" / "plain"
    seeds = list(load_grid().seeds_of("plain"))
    members = [load_member(runs / f"seed{s}", device) for s in seeds]
    passes = {"single": 1, "mc_dropout": MC_PASSES, "tta": 6, "ensemble": len(members)}
    jobs = [("U-Net (ours)", m, passes[m], averaged(m, members if m == "ensemble" else members[:1], MC_PASSES),
             sum(x.numel() for x in members[0].model.parameters()) * (len(members) if m == "ensemble" else 1))
            for m in METHODS]
    for name in BASELINES:
        model = load_baseline(name, device)
        jobs.append((name, "single", 1, lambda x, m=model: torch.sigmoid(m(x)),
                     sum(x.numel() for x in model.parameters())))
    rows = []
    for label, method, n, forward, n_params in jobs:
        r = measure_speed(forward, device, (3, size, size), WARMUP, args.iters)
        rows.append({"model": label, "method": method, "passes": n, "images_per_s": f"{r.images_per_s:.1f}",
                     "ms_per_image": f"{r.ms_per_image:.2f}", "params_m": f"{n_params / 1e6:.1f}",
                     "device": r.device, "machine": platform.machine(), "batch": 1, "size": size,
                     "precision": "fp32", "warmup": WARMUP, "iters": r.iters})
        log.info("%s %s: %.1f images/s (%.2f ms/image)", label, method, r.images_per_s, r.ms_per_image)
    out = Path(cfg["paths"]["results"]) / "tables" / "speed.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    log.info("wrote %s", out)


if __name__ == "__main__":
    main()
