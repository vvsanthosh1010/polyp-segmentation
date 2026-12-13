"""Run every uncertainty method on every test set of finished runs.

    python scripts/run_inference.py --machine mac                       # every split and setup of the grid
    python scripts/run_inference.py --split pranet --setup plain --machine mac
    python scripts/run_inference.py --split loco_C3 --methods single tta

For each (split, setup):
  * `single`, `mc_dropout`, `tta` need runs/{split}/{setup}/seed0/DONE;
  * `ensemble` runs only for setups that configs/grid.yaml trains with more
    than one seed (`plain`, seeds 0-2), once all of them are finished
    (or at least `--ensemble-min` of them);
  * each method's passes feed both variants (`raw`, `ts`) at once;
  * outputs go to predictions/{split}/{setup}/{method}_{variant}/{test_set}.npz
    (format: src/uncertainty/predictions.py); existing files are skipped,
    so rerunning after an interruption continues where it stopped.
MC dropout is seeded per (split, setup, test set), so reruns give the same
dropout masks on the same machine.
"""

from __future__ import annotations

import argparse
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.data.dataset import build_loader, load_split  # noqa: E402
from src.uncertainty.methods import (MC_PASSES, METHODS, VARIANTS, Member, binary_entropy,  # noqa: E402
                                     image_uncertainty, load_member, predict)
from src.uncertainty.predictions import prediction_path, save_predictions, to_uint8  # noqa: E402
from src.utils import get_device, get_logger, load_config  # noqa: E402
from src.utils.grid import Grid, load_grid  # noqa: E402

log = get_logger("inference")


def grid_seeds(setup: str, grid: Grid | None = None) -> int:
    """How many seeds the grid trains for `setup` (= full ensemble size)."""
    return len((grid or load_grid()).seeds_of(setup))


def finished_seeds(runs_dir: Path, split: str, setup: str) -> list[int]:
    """Seeds of (split, setup) that have a DONE marker, ascending."""
    base = Path(runs_dir) / split / setup
    return sorted(int(d.name[4:]) for d in base.glob("seed*") if d.name[4:].isdigit() and (d / "DONE").exists())


def method_members(method: str, seeds: list[int], setup: str, ensemble_min: int | None,
                   grid: Grid | None = None) -> list[int] | str:
    """Seeds a method uses, or the reason it must be skipped."""
    if method == "ensemble":
        if grid_seeds(setup, grid) < 2:
            return f"no ensemble for {setup} (one seed in configs/grid.yaml)"
        need = ensemble_min or grid_seeds(setup, grid)
        if len(seeds) < max(2, need):
            return f"ensemble needs {max(2, need)} finished seeds, have {seeds}"
        return seeds
    return [0] if 0 in seeds else "seed 0 not finished"


def rng_seed(split: str, setup: str, test_set: str) -> int:
    return zlib.crc32(f"{split}/{setup}/{test_set}".encode()) & 0x7FFFFFFF


@torch.no_grad()
def run_method(method: str, members: list[Member], loader: torch.utils.data.DataLoader, device: torch.device,
               seed: int, mc_passes: int) -> dict[str, dict[str, np.ndarray]]:
    """Predictions for one test set, both variants from the same passes."""
    torch.manual_seed(seed)
    out = {v: {"prob": [], "uncertainty": []} for v in VARIANTS}
    ids: list[str] = []
    for batch in loader:
        probs = predict(method, members, batch["image"].to(device), mc_passes)
        for v, p in probs.items():
            h = binary_entropy(p)
            out[v]["uncertainty"].append(image_uncertainty(p, h).cpu().numpy())
            out[v]["prob"].append(to_uint8(p[:, 0].cpu().numpy()))  # uncertainty above uses full precision
        ids.extend(batch["image_id"])
    res = {v: {k: np.concatenate(a) for k, a in d.items()} for v, d in out.items()}
    for v in res:
        res[v]["image_id"] = ids
    return res


def infer_split_setup(split: str, setup: str, methods: list[str], machine: str | None, batch_size: int,
                      ensemble_min: int | None, mc_passes: int, overrides: list[str] | None = None) -> None:
    cfg = load_config(setup, machine, list(overrides or []) + [f"split={split}"])
    seeds = finished_seeds(cfg["paths"]["runs"], split, setup)
    if not seeds:
        return
    plan = {m: method_members(m, seeds, setup, ensemble_min) for m in methods}
    for m, p in plan.items():
        if isinstance(p, str):
            log.info("%s/%s: skipping %s (%s)", split, setup, m, p)
    plan = {m: p for m, p in plan.items() if not isinstance(p, str)}
    test_sets = list(load_split(cfg["paths"]["splits"], split)["test"])
    pred_dir = cfg["paths"]["predictions"]

    def missing(m: str, ts: str) -> bool:
        return any(not prediction_path(pred_dir, split, setup, m, v, ts).exists() for v in VARIANTS)

    todo = [(ts, m) for ts in test_sets for m in plan if missing(m, ts)]
    if not todo:
        log.info("%s/%s: all predictions exist", split, setup)
        return
    device = get_device(cfg["device"])
    needed = sorted({s for _, m in todo for s in plan[m]})
    runs = Path(cfg["paths"]["runs"]) / split / setup
    members = {s: load_member(runs / f"seed{s}", device) for s in needed}
    for ts in test_sets:
        loader = None
        for m in plan:
            if not missing(m, ts):
                continue
            loader = loader or build_loader(cfg, f"test:{ts}", batch_size=batch_size)
            mem = [members[s] for s in plan[m]]
            seed = rng_seed(split, setup, ts)
            t0 = time.time()
            res = run_method(m, mem, loader, device, seed, mc_passes)
            for v in VARIANTS:
                meta = {"split": split, "setup": setup, "method": m, "variant": v, "test_set": ts,
                        "members": [str(runs / f"seed{s}") for s in plan[m]],
                        "temperatures": [1.0] * len(mem) if v == "raw" else [x.temperature for x in mem],
                        "mc_passes": mc_passes if m == "mc_dropout" else None,
                        "rng_seed": seed, "device": str(device)}
                r = res[v]
                save_predictions(prediction_path(pred_dir, split, setup, m, v, ts), r["prob"],
                                 r["uncertainty"], r["image_id"], meta)
            n = len(res["raw"]["image_id"])
            log.info("%s/%s %s %s: %d images in %.0fs", split, setup, m, ts, n, time.time() - t0)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    grid = load_grid()
    p.add_argument("--split", nargs="*", default=list(grid.splits))
    p.add_argument("--setup", nargs="*", default=list(grid.setups))
    p.add_argument("--methods", nargs="*", default=list(METHODS), choices=METHODS)
    p.add_argument("--machine", default=None)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--mc-passes", type=int, default=MC_PASSES)
    p.add_argument("--ensemble-min", type=int, default=None,
                   help="run the ensemble with at least this many finished seeds (default: all grid seeds)")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="config overrides, e.g. paths.runs=/tmp/runs paths.predictions=/tmp/pred")
    args = p.parse_args()
    for split in args.split:
        for setup in args.setup:
            infer_split_setup(split, setup, args.methods, args.machine, args.batch_size,
                              args.ensemble_min, args.mc_passes, args.set)


if __name__ == "__main__":
    main()
