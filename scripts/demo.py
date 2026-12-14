"""Demo: segment polyps in a few colonoscopy images and show the model's uncertainty.

For each image the script:
  1. resizes it to 352x352 (area interpolation) and applies ImageNet normalization,
     exactly as in training;
  2. runs the trained U-Net with one uncertainty method (`single`, `mc_dropout`
     or `tta`), using the fitted temperature (the `ts` variant);
  3. computes the pixel entropy map and the image-level uncertainty score
     (mean entropy over the predicted mask dilated by 7 pixels);
  4. if a ground-truth mask with the same file name exists, reports Dice;
  5. saves a figure: input | ground truth | prediction | entropy map.

Usage (from the repository root):
    python scripts/demo.py                                  # 4 bundled demo images, TTA
    python scripts/demo.py --method single
    python scripts/demo.py --images path/to/my_images --masks none

The weights folder (default `weights/pranet_plain_seed0/`) must hold `best.pt`,
`config.yaml` and `temperature.json` (included in `weights/`; see `demo/README.md`).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.transforms import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from src.uncertainty.methods import (binary_entropy, image_uncertainty,  # noqa: E402
                                     load_member, predict)
from src.utils.device import get_device  # noqa: E402

IMAGE_SIZE = 352
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def load_image(path: Path) -> np.ndarray:
    """RGB uint8 image resized to 352x352 with area interpolation."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"cannot read image {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return cv2.resize(rgb, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)


def load_mask(path: Path) -> np.ndarray:
    """Binary mask resized with nearest neighbour and thresholded at 128."""
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    m = cv2.resize(m, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_NEAREST)
    return m >= 128


def to_tensor(rgb: np.ndarray, device: torch.device) -> torch.Tensor:
    x = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return ((x - mean) / std).unsqueeze(0).to(device)


def dice(pred: np.ndarray, gt: np.ndarray) -> float:
    """Dice at threshold 0.5; both empty counts as 1 (same rule as the report)."""
    total = pred.sum() + gt.sum()
    return 1.0 if total == 0 else float(2 * (pred & gt).sum() / total)


def save_figure(rgb: np.ndarray, gt: np.ndarray | None, prob: np.ndarray, ent: np.ndarray,
                title: str, out: Path) -> None:
    pred = prob >= 0.5
    overlay = rgb.copy()
    overlay[pred] = (0.5 * overlay[pred] + 0.5 * np.array([0, 200, 120])).astype(np.uint8)
    contours, _ = cv2.findContours(pred.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(overlay, contours, -1, (0, 255, 140), 2)

    panels = [("Input", rgb, None)]
    if gt is not None:
        panels.append(("Ground truth", gt.astype(float), "gray"))
    panels += [("Prediction (p ≥ 0.5)", overlay, None), ("Pixel entropy (bits)", ent, "magma")]

    fig, axes = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 3.6))
    for ax, (name, img, cmap) in zip(axes, panels, strict=True):
        im = ax.imshow(img, cmap=cmap, vmin=0 if cmap else None, vmax=1 if cmap else None)
        ax.set_title(name, fontsize=10)
        ax.axis("off")
    fig.colorbar(im, ax=axes[-1], fraction=0.046, pad=0.04)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--weights", type=Path, default=ROOT / "weights" / "pranet_plain_seed0",
                    help="folder with best.pt, config.yaml and temperature.json")
    ap.add_argument("--images", type=Path, default=ROOT / "demo" / "images")
    ap.add_argument("--masks", default=str(ROOT / "demo" / "masks"),
                    help="folder of ground-truth masks with the same file names, or 'none'")
    ap.add_argument("--method", choices=("single", "mc_dropout", "tta"), default="tta")
    ap.add_argument("--out", type=Path, default=ROOT / "demo" / "outputs")
    ap.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    args = ap.parse_args()

    if not (args.weights / "best.pt").exists():
        sys.exit(f"No weights at {args.weights} (see demo/README.md).")

    torch.manual_seed(0)  # MC dropout masks are random; fix them for a repeatable demo
    device = get_device(args.device)
    member = load_member(args.weights, device)
    print(f"Model: {args.weights.name}  device: {device}  method: {args.method}  "
          f"temperature: {member.temperature:.3f}")

    paths = [args.images] if args.images.is_file() else sorted(
        p for p in args.images.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    mask_dir = None if args.masks.lower() == "none" else Path(args.masks)
    args.out.mkdir(parents=True, exist_ok=True)

    print(f"\n{'image':<22}{'polyp area':>11}{'uncertainty':>13}{'Dice':>8}")
    for path in paths:
        rgb = load_image(path)
        prob = predict(args.method, [member], to_tensor(rgb, device))["ts"]
        ent = binary_entropy(prob)
        u = float(image_uncertainty(prob, ent)[0])
        prob_np, ent_np = prob[0, 0].cpu().numpy(), ent[0, 0].cpu().numpy()

        gt = None
        if mask_dir is not None and (mask_dir / path.name).exists():
            gt = load_mask(mask_dir / path.name)
        d = dice(prob_np >= 0.5, gt) if gt is not None else None

        area = float((prob_np >= 0.5).mean())
        d_txt = f"{d:.3f}" if d is not None else "-"
        print(f"{path.stem:<22}{area:>10.1%}{u:>13.3f}{d_txt:>8}")

        title = f"{path.stem}   uncertainty {u:.3f}" + (f"   Dice {d:.3f}" if d is not None else "")
        save_figure(rgb, gt, prob_np, ent_np, title, args.out / f"{path.stem}_{args.method}.png")

    print(f"\nFigures saved to {args.out}")
    print("Higher uncertainty = the model is less sure; such images should go to a human for review.")


if __name__ == "__main__":
    main()
