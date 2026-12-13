"""Figure of the three training setups on the same frames.

    python scripts/show_augmentations.py                  # loco_C1 training frames
    python scripts/show_augmentations.py --split pranet

Writes results/figures/augmentations.png: 8 training frames (rows, spread
over the training sources) x columns original | plain | photometric |
fourier | Fourier partner. The ground-truth outline (green) is drawn on
every augmented image to show the mask stays aligned. Within a row the three
setups use the same geometric draw, so the columns differ only by the
photometric or Fourier step. For the figure the Fourier step is always
applied (prob 1); its lambda and the partner's source are in the title.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.data.dataset import build_dataset  # noqa: E402
from src.data.fourier_mix import fourier_mix_uint8  # noqa: E402
from src.data.photometric import Photometric  # noqa: E402
from src.data.transforms import geometric  # noqa: E402
from src.utils import load_config  # noqa: E402


def pick_rows(sources: list[str], n: int, rng: np.random.Generator) -> list[int]:
    """n indices, round-robin over sources so every training source appears."""
    by = {s: rng.permutation([i for i, t in enumerate(sources) if t == s]).tolist() for s in sorted(set(sources))}
    out: list[int] = []
    while len(out) < n:
        for s in by:
            if by[s] and len(out) < n:
                out.append(by[s].pop())
    return out


def show(ax: plt.Axes, img: torch.Tensor, mask: torch.Tensor | None, title: str) -> None:
    ax.imshow(img.permute(1, 2, 0).numpy())
    if mask is not None and mask.any():
        ax.contour(mask[0].numpy(), levels=[0.5], colors="lime", linewidths=0.8)
    ax.set_title(title, fontsize=7)
    ax.axis("off")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--split", default="loco_C1")
    p.add_argument("--rows", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--beta", type=float, default=None, help="override augment.fourier.beta (for comparisons)")
    args = p.parse_args()

    cfg = load_config("fourier")
    cfg["split"] = args.split
    ds = build_dataset(cfg, "train")             # has the Fourier partner pool
    fm = ds.style_mix
    geom = geometric(cfg["augment"]["geometric"])
    photo = Photometric(load_config("photometric")["augment"]["photometric"])
    beta = cfg["augment"]["fourier"]["beta"] if args.beta is None else args.beta
    rng = np.random.default_rng(args.seed)

    rows = pick_rows(ds.sources, args.rows, rng)
    fig, axes = plt.subplots(len(rows), 5, figsize=(5 * 1.9, len(rows) * 2.0))
    for r, idx in enumerate(rows):
        image, mask = ds.load_raw(idx)
        g = int(rng.integers(1 << 30))
        torch.manual_seed(g)
        img_plain, m_plain = geom(image, mask)
        torch.manual_seed(g)
        img_geo, m_photo = geom(image, mask)
        img_photo = photo(img_geo)
        partner_idx = int(rng.choice(fm.partners[ds.sources[idx]]))
        partner = fm.load(partner_idx)
        lam = float(rng.uniform())
        mixed = fourier_mix_uint8(image.as_subclass(torch.Tensor), partner, lam, beta)
        torch.manual_seed(g)
        img_four, m_four = geom(mixed, mask)
        show(axes[r, 0], image, None, f"original ({ds.sources[idx]})")
        show(axes[r, 1], img_plain, m_plain, "plain")
        show(axes[r, 2], img_photo, m_photo, "photometric")
        show(axes[r, 3], img_four, m_four, f"fourier (λ={lam:.2f}, β={beta})")
        show(axes[r, 4], partner, None, f"partner ({ds.sources[partner_idx]})")
    fig.suptitle(f"Training augmentations, {args.split} training frames (green: ground truth)", fontsize=9)
    fig.tight_layout()
    out = args.out or cfg["paths"]["results"] / "figures" / "augmentations.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
