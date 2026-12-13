"""Preprocess data/raw -> data/processed (352x352 PNGs + metadata.csv).

Usage (from the repo root):
    python scripts/preprocess.py [--workers 8] [--force]

Idempotent: an image whose processed image and mask already exist is not
rewritten (pass --force to redo everything); metadata.csv is always rebuilt.
Checks the counts against reports/data_inventory.md and saves one random
overlay per (dataset, subset) to reports/overlays/ for a visual check.
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.preprocess import list_records, process_record  # noqa: E402

# (dataset, subset) -> expected count, from reports/data_inventory.md.
EXPECTED = {
    ("Kvasir", "train"): 900, ("ClinicDB", "train"): 550,
    ("Kvasir", "test"): 100, ("ClinicDB", "test"): 62, ("ColonDB", "test"): 380,
    ("ETIS", "test"): 196, ("CVC300", "test"): 60,
    ("PolypGen", "C1"): 484, ("PolypGen", "C2"): 666, ("PolypGen", "C3"): 457,
    ("PolypGen", "C4"): 677, ("PolypGen", "C5"): 208, ("PolypGen", "C6"): 520,
    ("PolypGen", "C2orC5"): 750,
}


def save_overlays(meta: pd.DataFrame, out: Path, processed: Path, seed: int = 0) -> list[Path]:
    """One random image per (dataset, subset): processed image | image with the mask outline."""
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    saved = []
    for (dataset, subset), grp in sorted(meta.groupby(["dataset", "subset"])):
        non_empty = grp[~grp["empty_mask"]]
        iid = rng.choice(sorted((non_empty if len(non_empty) else grp)["image_id"]))
        img = np.asarray(Image.open(processed / "images" / f"{iid}.png").convert("RGB")).copy()
        mask = np.asarray(Image.open(processed / "masks" / f"{iid}.png"))
        overlay = img.copy()
        contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(overlay, contours, -1, (0, 255, 0), 2)
        path = out / f"{dataset}_{subset}.jpg"
        Image.fromarray(np.concatenate([img, overlay], axis=1)).save(path, quality=90)
        saved.append(path)
    return saved


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--out", type=Path, default=Path("data/processed"))
    ap.add_argument("--overlays", type=Path, default=Path("reports/overlays"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--force", action="store_true", help="rewrite existing processed files")
    args = ap.parse_args()

    records = list_records(args.raw)
    counts = Counter((r.dataset, r.subset) for r in records)
    if counts != Counter(EXPECTED):
        diff = {k: (counts.get(k, 0), EXPECTED.get(k, 0)) for k in set(counts) | set(EXPECTED)
                if counts.get(k, 0) != EXPECTED.get(k, 0)}
        raise SystemExit(f"counts differ from the inventory (found, expected): {diff}")
    print(f"{len(records)} records; counts match the inventory")

    (args.out / "images").mkdir(parents=True, exist_ok=True)
    (args.out / "masks").mkdir(parents=True, exist_ok=True)
    work = partial(process_record, out_dir=args.out, force=args.force)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(tqdm(pool.map(work, records, chunksize=16), total=len(records), desc="preprocess"))

    meta = pd.DataFrame(rows)
    for col in ("image_path", "mask_path"):  # store paths relative to data/raw, portable across machines
        meta[col] = [str(Path(p).relative_to(args.raw)) for p in meta[col]]
    meta.to_csv(args.out / "metadata.csv", index=False)

    on_disk = {p.stem for p in (args.out / "images").glob("*.png")}
    stale = on_disk - set(meta["image_id"])
    if stale:
        print(f"WARNING: {len(stale)} processed images are not in metadata.csv (left from an older run), e.g. {sorted(stale)[:3]}")

    summary = meta.groupby(["dataset", "subset"]).agg(
        images=("image_id", "size"), empty_masks=("empty_mask", "sum"),
        median_area=("area_fraction", "median"))
    print(summary.to_string())
    for p in save_overlays(meta, args.overlays, args.out):
        print("overlay:", p)
    print(f"wrote {args.out / 'metadata.csv'} ({len(meta)} rows)")


if __name__ == "__main__":
    main()
