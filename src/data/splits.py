"""Build the 7 splits, and pHash near-duplicate removal.

Rules:
- LOCO `loco_Ck`: test = every positive PolypGen frame of center Ck; train/val
  = the other centers, ~10% validation, split by video group and stratified by
  source center. `C2orC5` frames (seq5/12/13) are dropped from loco_C2 and
  loco_C5 entirely and are ordinary training data in the other folds.
- `pranet`: train/val from the official TrainDataset (10% val, stratified by
  Kvasir/ClinicDB); five test sets from TestDataset.
- Dedup: train/val images within Hamming distance <= 6 (64-bit pHash) of any
  test image are removed from train/val, never from test.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.data.polypgen import video_group

CENTERS = [f"C{i}" for i in range(1, 7)]
AMBIGUOUS = "C2orC5"
PRANET_TEST_TAGS = {"Kvasir": "in_distribution", "ClinicDB": "in_distribution",
                    "ColonDB": "unseen", "ETIS": "unseen", "CVC300": "unseen"}
SPLIT_NAMES = [f"loco_{c}" for c in CENTERS] + ["pranet"]


def group_of(image_id: str) -> str:
    """Video group from an image ID alone (so tests need no data on disk).
    PraNet images have no grouping information: each is its own group."""
    dataset, subset, sequence, stem = image_id.split("__", 3)
    if dataset != "PolypGen":
        return image_id
    return video_group(subset, stem, None if sequence == "none" else sequence)


@dataclass
class Split:
    """One split before dedup: train/val ID lists and named test sets."""
    name: str
    train: list[str]
    val: list[str]
    test: dict[str, list[str]]
    test_tags: dict[str, str]
    excluded: dict[str, list[str]] = field(default_factory=dict)


def grouped_val_split(meta: pd.DataFrame, val_fraction: float, seed: int) -> tuple[list[str], list[str]]:
    """Split rows into train/val by whole video groups, per source.

    For each source (center, or Kvasir/ClinicDB), groups are shuffled with a
    fixed seed and moved to validation until at least `val_fraction` of that
    source's frames are there. A group that would push the source's validation
    count past `max_overshoot` x target is skipped (big 250-frame sequences
    would otherwise give 20% validation), so validation is ~10%, not exactly.
    A source with only large groups (e.g. the three 250-frame C2orC5
    sequences) may get no validation frames.
    """
    max_overshoot = 1.25
    rng = random.Random(seed)
    train: list[str] = []
    val: list[str] = []
    for source in sorted(meta["source"].unique()):
        part = meta[meta["source"] == source]
        sizes = part.groupby("video_group").size()
        groups = sorted(sizes.index)
        rng.shuffle(groups)
        target = val_fraction * len(part)
        chosen: set[str] = set()
        count = 0
        for g in groups:
            if count >= target:
                break
            if count + int(sizes[g]) > max_overshoot * target:
                continue
            chosen.add(g)
            count += int(sizes[g])
        in_val = part["video_group"].isin(chosen)
        val += sorted(part.loc[in_val, "image_id"])
        train += sorted(part.loc[~in_val, "image_id"])
    return sorted(train), sorted(val)


def build_split(name: str, meta: pd.DataFrame, val_fraction: float = 0.1, seed: int = 0) -> Split:
    """Build one split from metadata.csv rows (before dedup)."""
    if name == "pranet":
        pool = meta[(meta["subset"] == "train") & meta["dataset"].isin(["Kvasir", "ClinicDB"])]
        train, val = grouped_val_split(pool, val_fraction, seed)
        test = {t: sorted(meta.loc[(meta["dataset"] == t) & (meta["subset"] == "test"), "image_id"])
                for t in PRANET_TEST_TAGS}
        return Split(name, train, val, test, dict(PRANET_TEST_TAGS))

    held_out = name.removeprefix("loco_")
    if held_out not in CENTERS:
        raise ValueError(f"unknown split {name!r}")
    pg = meta[meta["dataset"] == "PolypGen"]
    excluded: dict[str, list[str]] = {}
    if held_out in ("C2", "C5"):
        excluded["ambiguous_center"] = sorted(pg.loc[pg["subset"] == AMBIGUOUS, "image_id"])
        pg = pg[pg["subset"] != AMBIGUOUS]
    test_ids = sorted(pg.loc[pg["subset"] == held_out, "image_id"])
    pool = pg[pg["subset"] != held_out]
    train, val = grouped_val_split(pool, val_fraction, seed)
    return Split(name, train, val, {held_out: test_ids}, {held_out: "unseen_center"}, excluded)


def hamming_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise Hamming distances between two arrays of 64-bit hashes (uint64)."""
    return np.bitwise_count(a[:, None] ^ b[None, :]).astype(np.int16)


def find_duplicates(split: Split, hashes: dict[str, int], max_distance: int = 6,
                    test_sets: list[str] | None = None) -> pd.DataFrame:
    """All (train/val image, test image) pairs with pHash distance <= max_distance.

    `test_sets` limits which test sets are checked (default: all of them).
    Returns one row per pair: part, train_id, test_set, test_id, distance.
    """
    rows = []
    for part in ("train", "val"):
        ids = getattr(split, part)
        if not ids:
            continue
        a = np.array([hashes[i] for i in ids], dtype=np.uint64)
        for test_name, test_ids in split.test.items():
            if test_sets is not None and test_name not in test_sets:
                continue
            b = np.array([hashes[i] for i in test_ids], dtype=np.uint64)
            d = hamming_matrix(a, b)
            for i, j in zip(*np.nonzero(d <= max_distance)):
                rows.append({"split": split.name, "part": part, "train_id": ids[i], "test_set": test_name,
                             "test_id": test_ids[j], "distance": int(d[i, j])})
    cols = ["split", "part", "train_id", "test_set", "test_id", "distance"]
    return pd.DataFrame(rows, columns=cols).sort_values(["distance", "train_id", "test_id"]).reset_index(drop=True)


def remove_duplicates(split: Split, dupes: pd.DataFrame) -> Split:
    """Drop flagged train/val images (never test images)."""
    flagged = set(dupes["train_id"])
    split.excluded["near_duplicate_of_test"] = sorted(flagged)
    split.train = [i for i in split.train if i not in flagged]
    split.val = [i for i in split.val if i not in flagged]
    return split


def size_bin_edges(meta: pd.DataFrame, train_ids: list[str]) -> list[float]:
    """Tertile edges of polyp area fraction over the non-empty training masks,
    fixed here, before any test result exists."""
    areas = meta.set_index("image_id").loc[train_ids, "area_fraction"]
    areas = areas[areas > 0]
    return [float(x) for x in np.quantile(areas, [1 / 3, 2 / 3])]
