"""Build the 7 splits, remove near-duplicates of test images from training.

Usage (from the repo root, after scripts/preprocess.py):
    python scripts/make_splits.py

Writes:
    splits/{split}.json          train/val/test IDs, exclusions, size-bin edges
    reports/duplicates.csv       every candidate (train/val, test) pair, its verdict and the action
    reports/duplicates/{split}_pNN.jpg  numbered side-by-side grids of all candidates, for review
    reports/split_report.md      counts per split, part, source; dedup summary
pHashes are cached in data/processed/phash.csv.

Review workflow (flagged pairs are *reviewed*, then removed):
pHash distance <= 6 only proposes candidates. Black borders and on-screen
text make different endoscopy scenes collide, so every candidate needs a
human verdict in reports/duplicates_review.csv (`duplicate` or `different`,
keyed by the unordered image pair, so one verdict covers every split). New
candidates are appended there with an empty verdict; until reviewed they are
treated as duplicates (removed, the safe default) and the report says so.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.splits import (  # noqa: E402
    SPLIT_NAMES,
    build_split,
    find_duplicates,
    hamming_matrix,
    remove_duplicates,
    size_bin_edges,
)

MAX_DISTANCE = 6  # pHash Hamming distance for near-duplicate candidates
SEED = 0
VAL_FRACTION = 0.1
GRID_PAIRS_PER_PAGE = 45
REVIEW_FILE = "duplicates_review.csv"
VERDICTS = {"duplicate", "different", ""}


def pair_key(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a < b else (b, a)


def load_review(path: Path) -> pd.DataFrame:
    cols = ["image_a", "image_b", "distance", "verdict", "note"]
    if not path.exists():
        return pd.DataFrame(columns=cols)
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    bad = set(df["verdict"].str.strip()) - VERDICTS
    if bad:
        raise SystemExit(f"{path}: unknown verdicts {bad}; use duplicate, different or leave empty")
    return df[cols]


def load_hashes(processed: Path, ids: list[str]) -> dict[str, int]:
    """64-bit pHash of every processed image, cached in phash.csv."""
    cache = processed / "phash.csv"
    known: dict[str, int] = {}
    if cache.exists():
        df = pd.read_csv(cache, dtype={"phash": str})
        known = {r.image_id: int(r.phash, 16) for r in df.itertuples()}
    missing = [i for i in ids if i not in known]
    for i in tqdm(missing, desc="pHash", disable=not missing):
        with Image.open(processed / "images" / f"{i}.png") as im:
            known[i] = int(str(imagehash.phash(im)), 16)
    if missing:
        pd.DataFrame({"image_id": list(known), "phash": [f"{h:016x}" for h in known.values()]}).to_csv(cache, index=False)
    return {i: known[i] for i in ids}


def duplicate_grids(dupes: pd.DataFrame, processed: Path, out_dir: Path, name: str) -> list[Path]:
    """All candidate pairs, numbered (#k = row k of this split in duplicates.csv),
    train/val image left, test image right, paged."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob(f"{name}_p*.jpg"):
        old.unlink()
    t, cols = 176, 3
    paths = []
    for page, start in enumerate(range(0, len(dupes), GRID_PAIRS_PER_PAGE), 1):
        pairs = dupes.iloc[start:start + GRID_PAIRS_PER_PAGE]
        rows = (len(pairs) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * (2 * t + 14), rows * (t + 30)), "white")
        draw = ImageDraw.Draw(sheet)
        for k, r in enumerate(pairs.itertuples()):
            x, y = (k % cols) * (2 * t + 14), (k // cols) * (t + 30)
            for j, iid in enumerate((r.train_id, r.test_id)):
                im = Image.open(processed / "images" / f"{iid}.png").convert("RGB").resize((t, t))
                sheet.paste(im, (x + j * t, y + 26))
            draw.text((x + 2, y + 2), f"#{start + k} d={r.distance} [{r.verdict or 'UNREVIEWED'}]", fill="black")
            draw.text((x + 2, y + 13), f"{r.part}:{r.train_id.split('__')[-1][:12]} | {r.test_set}:{r.test_id.split('__')[-1][:12]}",
                      fill="black")
        path = out_dir / f"{name}_p{page:02d}.jpg"
        sheet.save(path, quality=85)
        paths.append(path)
    return paths


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processed", type=Path, default=Path("data/processed"))
    ap.add_argument("--splits", type=Path, default=Path("splits"))
    ap.add_argument("--reports", type=Path, default=Path("reports"))
    args = ap.parse_args()

    meta = pd.read_csv(args.processed / "metadata.csv")
    meta = meta[~meta["sequence"].astype(str).str.endswith("_neg")]  # negative sequences are never used
    hashes = load_hashes(args.processed, sorted(meta["image_id"]))
    by_id = meta.set_index("image_id")
    args.splits.mkdir(parents=True, exist_ok=True)

    all_dupes = []
    review_path = args.reports / REVIEW_FILE
    review = load_review(review_path)
    verdict_of = {pair_key(r.image_a, r.image_b): r.verdict.strip() for r in review.itertuples()}
    new_review_rows = []
    report = ["# Split report", "",
              f"Generated by `scripts/make_splits.py`: validation {VAL_FRACTION:.0%} by whole video groups, stratified "
              f"by source, seed {SEED}; near-duplicates = 64-bit pHash Hamming distance ≤ {MAX_DISTANCE} between a "
              "train/val image and any test image of the same split, removed from train/val only.", ""]
    summary = ["| Split | Train | Val | Val % | Test sets (images) | Removed as near-duplicates of test | Excluded (ambiguous center) | Size-bin edges (area fraction) |",
               "|---|---|---|---|---|---|---|---|"]
    details: list[str] = []

    for name in SPLIT_NAMES:
        split = build_split(name, meta, VAL_FRACTION, SEED)
        dupes = find_duplicates(split, hashes, MAX_DISTANCE)
        dupes["verdict"] = [verdict_of.get(pair_key(a, b), "") for a, b in zip(dupes["train_id"], dupes["test_id"])]
        for r in dupes.itertuples():
            k = pair_key(r.train_id, r.test_id)
            if k not in verdict_of:
                verdict_of[k] = ""
                new_review_rows.append({"image_a": k[0], "image_b": k[1], "distance": r.distance, "verdict": "", "note": ""})
        confirmed = dupes[dupes["verdict"].isin(["duplicate", ""])]  # unreviewed counts as duplicate (safe)
        dupes["action"] = np.where(dupes["verdict"] == "different", "kept",
                                   "removed_from_" + dupes["part"].astype(str))
        duplicate_grids(dupes, args.processed, args.reports / "duplicates", name)
        all_dupes.append(dupes)
        split = remove_duplicates(split, confirmed)
        n_unreviewed = int((dupes["verdict"] == "").sum())
        edges = size_bin_edges(by_id.reset_index(), split.train)

        # Info only: near-duplicates between val and train (inflate validation Dice, not a test leak).
        a = np.array([hashes[i] for i in split.val], dtype=np.uint64)
        b = np.array([hashes[i] for i in split.train], dtype=np.uint64)
        val_near_train = int((hamming_matrix(a, b) <= MAX_DISTANCE).any(axis=1).sum()) if len(a) and len(b) else 0

        doc = {
            "split": name, "seed": SEED, "val_fraction": VAL_FRACTION, "dedup_max_hamming": MAX_DISTANCE,
            "train": split.train, "val": split.val, "test": split.test, "test_tags": split.test_tags,
            "excluded": split.excluded,
            "size_bins": {"edges": edges, "rule": "tertiles of area fraction over non-empty training masks; "
                          "empty ground truth = separate 'empty' bin"},
        }
        (args.splits / f"{name}.json").write_text(json.dumps(doc, indent=1) + "\n")

        n_tr, n_va = len(split.train), len(split.val)
        tests = ", ".join(f"{t} ({len(v)})" for t, v in split.test.items())
        summary.append(f"| {name} | {n_tr} | {n_va} | {100 * n_va / (n_tr + n_va):.1f} | {tests} | "
                       f"{len(split.excluded['near_duplicate_of_test'])} of {len(dupes)} candidates"
                       f"{f' ({n_unreviewed} UNREVIEWED)' if n_unreviewed else ''} | "
                       f"{len(split.excluded.get('ambiguous_center', []))} | {edges[0]:.4f}, {edges[1]:.4f} |")

        parts = {"train": split.train, "val": split.val, **{f"test:{t}": v for t, v in split.test.items()}}
        rows = []
        for part, ids in parts.items():
            sub = by_id.loc[ids]
            for src, grp in sub.groupby("source"):
                rows.append(f"| {part} | {src} | {len(grp)} | {grp['video_group'].nunique()} | {int(grp['empty_mask'].sum())} |")
        removed = (dupes[dupes["action"] != "kept"].groupby(["part", "test_set"]).size()
                   if len(dupes) else pd.Series(dtype=int))
        details += [f"### {name}", "", "| Part | Source | Images | Video groups | Empty masks |", "|---|---|---|---|---|",
                    *rows, "",
                    f"Candidate pairs: {len(dupes)}; verdicts: "
                    f"{dupes['verdict'].replace('', 'unreviewed').value_counts().to_dict() if len(dupes) else {}}. "
                    f"Removed pairs (by part and test set: "
                    f"{', '.join(f'{p}/{t}: {n}' for (p, t), n in removed.items()) or 'none'}). "
                    f"Validation images with a near-duplicate in training (not removed, info only): {val_near_train}.", ""]

    report += ["## Summary", "", *summary, "", "## Per split", "", *details]
    (args.reports / "split_report.md").write_text("\n".join(report))
    pd.concat(all_dupes).to_csv(args.reports / "duplicates.csv", index=False)
    if new_review_rows:
        review = pd.concat([review, pd.DataFrame(new_review_rows)], ignore_index=True)
        review.to_csv(review_path, index=False)
        print(f"{len(new_review_rows)} new candidate pairs added to {review_path} with an empty verdict")
    unreviewed = int((review["verdict"].str.strip() == "").sum())
    if unreviewed:
        print(f"WARNING: {unreviewed} candidate pairs are unreviewed (treated as duplicates). Fill in {review_path}, "
              "look at reports/duplicates/*.jpg, and rerun.")
    print("\n".join(summary))
    print(f"wrote {args.splits}/*.json, {args.reports}/split_report.md, {args.reports}/duplicates.csv")


if __name__ == "__main__":
    main()
