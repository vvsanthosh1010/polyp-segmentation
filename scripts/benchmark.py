"""Time U-Net training steps on random data to plan the training grid.

Usage (from the repo root):
    python scripts/benchmark.py --machine mac
    python scripts/benchmark.py --machine colab
    python scripts/benchmark.py --machine explorer

Prints seconds/step, minutes/epoch and hours for 50 epochs, plus a worst-case
estimate for the whole grid (every run going the full 50 epochs).

What it measures: forward + backward + AdamW step at 352x352 with the machine's
batch size and mixed-precision setting. What it does NOT include: data loading,
augmentation and validation, so real epochs will be somewhat slower.
"""

from __future__ import annotations

import argparse
import math
import platform
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run as a plain script

import segmentation_models_pytorch as smp  # noqa: E402

from src.utils import amp_enabled, get_device, load_config, seed_everything  # noqa: E402
from src.utils.grid import load_grid  # noqa: E402

# Grid composition from configs/grid.yaml (20 runs).
_GRID = load_grid()
PRANET_RUNS = sum(sp == "pranet" for sp, _, _ in _GRID.runs())
LOCO_RUNS = _GRID.n_runs() - PRANET_RUNS


def synchronize(device: torch.device) -> None:
    """Wait for queued GPU work so wall-clock timing is honest."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def bce_dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Same cost profile as the real loss: BCE-with-logits + soft Dice."""
    bce = F.binary_cross_entropy_with_logits(logits, target)
    prob = torch.sigmoid(logits)
    inter = (prob * target).sum(dim=(1, 2, 3))
    dice = (2 * inter + 1) / (prob.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + 1)
    return bce + (1 - dice).mean()


def peak_memory_gb(device: torch.device) -> float | None:
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated() / 1e9
    if device.type == "mps":
        return torch.mps.driver_allocated_memory() / 1e9
    return None


def device_name(device: torch.device) -> str:
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    return f"{device.type} ({platform.machine()}, {platform.platform()})"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--machine", default=None, help="mac | colab | explorer (or set POLYP_MACHINE)")
    parser.add_argument("--steps", type=int, default=100, help="timed training steps")
    parser.add_argument("--warmup", type=int, default=10, help="untimed steps first (kernel selection, caches)")
    parser.add_argument("--batch-size", type=int, default=None, help="override the machine's batch size")
    parser.add_argument("--pranet-images", type=int, default=1305, help="training images per epoch, pranet (90%% of 1,450)")
    parser.add_argument("--loco-images", type=int, default=None,
                        help="training images per epoch, LOCO (known after make_splits.py; omit to skip)")
    args = parser.parse_args()

    overrides = [f"train.batch_size={args.batch_size}"] if args.batch_size else []
    cfg = load_config(machine=args.machine, overrides=overrides)
    device = get_device(cfg["device"])
    batch = cfg["train"]["batch_size"]
    size = cfg["data"]["image_size"]
    use_amp = amp_enabled(device, cfg["train"]["amp"])
    epochs = cfg["train"]["max_epochs"]

    seed_everything(0)
    # No pretrained weights: speed is the same and nothing is downloaded.
    model = smp.Unet(encoder_name=cfg["model"]["encoder"], encoder_weights=None, classes=1).to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"], weight_decay=cfg["train"]["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    images = torch.randn(batch, 3, size, size, device=device)
    masks = (torch.rand(batch, 1, size, size, device=device) > 0.8).float()

    def step() -> None:
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            loss = bce_dice_loss(model(images), masks)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

    for _ in range(args.warmup):
        step()
    synchronize(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()
    for _ in range(args.steps):
        step()
    synchronize(device)
    sec_per_step = (time.perf_counter() - start) / args.steps

    def per_run(n_images: int) -> tuple[float, float]:
        min_per_epoch = math.ceil(n_images / batch) * sec_per_step / 60
        return min_per_epoch, min_per_epoch * epochs / 60

    mem = peak_memory_gb(device)
    print(f"device        : {device_name(device)}")
    print(f"torch         : {torch.__version__}  amp={use_amp}  batch={batch}  size={size}")
    print(f"peak memory   : {mem:.2f} GB" if mem is not None else "peak memory   : n/a")
    print(f"seconds/step  : {sec_per_step:.3f}   ({batch / sec_per_step:.1f} images/s)")
    pr_min, pr_h = per_run(args.pranet_images)
    print(f"pranet        : {args.pranet_images} images -> {pr_min:.2f} min/epoch, {pr_h:.2f} h per {epochs} epochs")
    total = PRANET_RUNS * pr_h
    if args.loco_images:
        lo_min, lo_h = per_run(args.loco_images)
        print(f"loco          : {args.loco_images} images -> {lo_min:.2f} min/epoch, {lo_h:.2f} h per {epochs} epochs")
        total += LOCO_RUNS * lo_h
        print(f"full grid     : {total:.1f} h worst case ({PRANET_RUNS + LOCO_RUNS} runs x {epochs} epochs, "
              "one GPU, no early stopping)")
    else:
        print(f"pranet grid   : {total:.1f} h worst case for its {PRANET_RUNS} runs (pass --loco-images for the full grid)")


if __name__ == "__main__":
    main()
