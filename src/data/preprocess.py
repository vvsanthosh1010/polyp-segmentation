"""List every raw image/mask pair and convert it to the processed format.

Processed format: 352x352 PNGs, images resized with
area interpolation, masks with nearest neighbour and binarized at 128 (stored
as 0/255). ImageNet normalization is NOT applied here; it happens at load time.

Inputs (reports/data_inventory.md): PraNet TrainDataset and the five
TestDataset subsets; PolypGen data_C1..C6 single frames and positive
sequences. Negative sequences (no masks) are not used.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src.data.polypgen import AMBIGUOUS_C2_C5, POSITIVE_SEQUENCE_CENTER, video_group

IMAGE_SIZE = 352
MASK_THRESHOLD = 128
POLYPGEN_DIR = "PolypGen2021_MultiCenterData_v3"
AMBIGUOUS_CENTER = "C2orC5"
# TestDataset folder -> test-set name
PRANET_TEST_SETS = {"Kvasir": "Kvasir", "CVC-ClinicDB": "ClinicDB", "CVC-ColonDB": "ColonDB",
                    "ETIS-LaribPolypDB": "ETIS", "CVC-300": "CVC300"}


@dataclass(frozen=True)
class Record:
    """One image/mask pair before processing. `source` is the domain label used
    for Fourier pairing (a center for PolypGen, Kvasir/ClinicDB for PraNet)."""
    image_id: str
    dataset: str         # Kvasir, ClinicDB, ColonDB, ETIS, CVC300, PolypGen
    subset: str          # train / test (PraNet) or center C1..C6 / C2orC5 (PolypGen)
    sequence: str        # seqN or "none"
    video_group: str     # frames sharing a group stay on one side of every split
    source: str
    image_path: Path
    mask_path: Path


def make_image_id(dataset: str, subset: str, sequence: str | None, stem: str) -> str:
    """`{dataset}__{center_or_subset}__{sequence_or_none}__{original_stem}`."""
    parts = [dataset, subset, sequence or "none", stem]
    for p in parts:
        if "__" in p or "/" in p or not p:
            raise ValueError(f"bad image-ID part {p!r}")
    return "__".join(parts)


def _images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir()
                  if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in {".png", ".jpg", ".jpeg"})


def _clean_stem(path: Path) -> str:
    """One C3 image is named `C3_EndoCV2021_00489].jpg`; its mask has no bracket."""
    return path.stem.rstrip("]")


def _pranet_records(raw: Path) -> list[Record]:
    recs: list[Record] = []
    train = raw / "TrainDataset"
    for img in _images(train / "image"):
        # Numeric names are CVC-ClinicDB, hash-like names are Kvasir-SEG.
        dataset = "ClinicDB" if re.fullmatch(r"\d+", img.stem) else "Kvasir"
        iid = make_image_id(dataset, "train", None, img.stem)
        recs.append(Record(iid, dataset, "train", "none", iid, dataset, img, train / "masks" / img.name))
    for folder, name in PRANET_TEST_SETS.items():
        d = raw / "TestDataset" / folder
        for img in _images(d / "images"):
            iid = make_image_id(name, "test", None, img.stem)
            recs.append(Record(iid, name, "test", "none", iid, name, img, d / "masks" / img.name))
    return recs


def _polypgen_records(raw: Path) -> list[Record]:
    pg = raw / POLYPGEN_DIR
    recs: list[Record] = []
    for c in range(1, 7):
        center = f"C{c}"
        d = pg / f"data_{center}"
        for img in _images(d / f"images_{center}"):
            stem = _clean_stem(img)
            recs.append(Record(make_image_id("PolypGen", center, None, stem), "PolypGen", center, "none",
                               video_group(center, stem, None), center, img,
                               d / f"masks_{center}" / f"{stem}_mask.jpg"))
    for seq_dir in sorted((pg / "sequenceData" / "positive").iterdir()):
        seq = seq_dir.name
        if not seq_dir.is_dir() or seq.startswith("."):
            continue
        if seq in AMBIGUOUS_C2_C5:
            center = AMBIGUOUS_CENTER
        elif seq in POSITIVE_SEQUENCE_CENTER:
            center = POSITIVE_SEQUENCE_CENTER[seq][0]
        else:
            raise KeyError(f"{seq} is not in src/data/polypgen.py")
        for img in _images(seq_dir / f"images_{seq}"):
            stem = _clean_stem(img)
            recs.append(Record(make_image_id("PolypGen", center, seq, stem), "PolypGen", center, seq,
                               video_group(center, stem, seq), center, img,
                               seq_dir / f"masks_{seq}" / f"{stem}_mask.jpg"))
    return recs


def list_records(raw: Path) -> list[Record]:
    """Every pair to process, sorted by image ID. Raises on missing masks or duplicate IDs."""
    recs = _pranet_records(raw) + _polypgen_records(raw)
    missing = [r.image_id for r in recs if not r.mask_path.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images without a mask, e.g. {missing[:3]}")
    ids = [r.image_id for r in recs]
    if len(ids) != len(set(ids)):
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        raise ValueError(f"duplicate image IDs: {dupes[:5]}")
    return sorted(recs, key=lambda r: r.image_id)


def resize_image(rgb: np.ndarray, size: int = IMAGE_SIZE) -> np.ndarray:
    """Area interpolation: averages pixels when shrinking, which avoids aliasing."""
    return cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)


def resize_mask(gray: np.ndarray, size: int = IMAGE_SIZE, threshold: int = MASK_THRESHOLD) -> np.ndarray:
    """Nearest-neighbour resize (keeps labels crisp), then binarize: >= threshold -> 255, else 0."""
    small = cv2.resize(gray, (size, size), interpolation=cv2.INTER_NEAREST)
    return np.where(small >= threshold, 255, 0).astype(np.uint8)


def process_record(rec: Record, out_dir: Path, force: bool = False) -> dict:
    """Write `images/{id}.png` and `masks/{id}.png` (skipped if both exist) and
    return the metadata row. The area fraction is read from the processed mask."""
    img_out = out_dir / "images" / f"{rec.image_id}.png"
    mask_out = out_dir / "masks" / f"{rec.image_id}.png"
    with Image.open(rec.image_path) as im:
        width, height = im.size
        if force or not img_out.exists():
            Image.fromarray(resize_image(np.asarray(im.convert("RGB")))).save(img_out)
    if force or not mask_out.exists():
        with Image.open(rec.mask_path) as m:
            if m.size != (width, height):
                raise ValueError(f"{rec.image_id}: mask size {m.size} != image size {(width, height)}")
            # convert("L") turns 1-bit PNG masks into 0/255 and RGB JPEG masks into gray.
            Image.fromarray(resize_mask(np.asarray(m.convert("L")))).save(mask_out)
    mask = np.asarray(Image.open(mask_out))
    area = float((mask > 0).mean())
    row = {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(rec).items()}
    row.update(orig_width=width, orig_height=height, area_fraction=round(area, 6), empty_mask=area == 0.0)
    return row
