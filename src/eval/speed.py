"""Inference speed in images/s at batch 1.

Protocol: one fixed 352x352 input already on the device (data loading
excluded), `warmup` untimed iterations (default 20) for kernel selection and
caches, then `iters` timed iterations with the device synchronized before the
clock starts and stops. Runs under `torch.inference_mode()` in float32.

`forward` can be a whole uncertainty method (e.g. 20 MC-dropout passes or 6
TTA passes for one image), so the number is images/s for that method, not
forward passes/s.

Report numbers from one fixed machine only (here an Apple M4, MPS); other
machines are for sanity checks.

CLI:  python -m src.eval.speed --machine mac
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable
from dataclasses import dataclass

import torch

from src.utils.device import get_device

WARMUP = 20
ITERS = 100


@dataclass(frozen=True)
class SpeedResult:
    images_per_s: float
    ms_per_image: float
    iters: int
    device: str


def synchronize(device: torch.device) -> None:
    """Block until queued GPU work is finished (GPU calls are asynchronous)."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def measure_speed(
    forward: Callable[[torch.Tensor], object],
    device: torch.device,
    input_shape: tuple[int, int, int] = (3, 352, 352),
    warmup: int = WARMUP,
    iters: int = ITERS,
) -> SpeedResult:
    """Time `forward` on one batch-1 input that already lives on `device`."""
    if warmup < 0 or iters < 1:
        raise ValueError("need warmup >= 0 and iters >= 1")
    x = torch.randn(1, *input_shape, device=device)
    with torch.inference_mode():
        for _ in range(warmup):
            forward(x)
        synchronize(device)
        start = time.perf_counter()
        for _ in range(iters):
            forward(x)
        synchronize(device)
        elapsed = time.perf_counter() - start
    return SpeedResult(iters / elapsed, 1000 * elapsed / iters, iters, str(device))


def _device_label(device: torch.device) -> str:
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    return device.type


def main() -> None:
    import segmentation_models_pytorch as smp

    from src.utils.config import load_config

    ap = argparse.ArgumentParser(description="Batch-1 U-Net inference speed (single deterministic pass).")
    ap.add_argument("--machine", default=None)
    ap.add_argument("--iters", type=int, default=ITERS)
    args = ap.parse_args()
    cfg = load_config(machine=args.machine)
    device = get_device(cfg["device"])
    model = smp.Unet(encoder_name=cfg["model"]["encoder"], encoder_weights=None, classes=1).to(device).eval()
    size = cfg["data"]["image_size"]
    r = measure_speed(model, device, (3, size, size), WARMUP, args.iters)
    print(f"{_device_label(device)}: {r.images_per_s:.1f} images/s ({r.ms_per_image:.2f} ms/image), "
          f"batch 1, {size}x{size}, fp32, {WARMUP} warm-up + {r.iters} timed iterations")


if __name__ == "__main__":
    main()
