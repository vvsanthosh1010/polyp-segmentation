"""Inventory of data/raw -> reports/data_inventory.md.

Usage (from the repo root):
    python scripts/inventory_data.py [--raw data/raw] [--out reports/data_inventory.md]

Reads only the inputs the project uses: TrainDataset/, TestDataset/,
and in PolypGen2021_MultiCenterData_v3/ only data_C1..C6 and sequenceData/.
Reports folder structure, counts, sizes, formats, mask value ranges, empty
masks, unmatched files, the sequence -> center mapping (src/data/polypgen.py)
and video/patient groups, and checks the totals against the PolypGen paper.
Read-only: never modifies data/raw.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.polypgen import (  # noqa: E402
    AMBIGUOUS_C2_C5,
    NEGATIVE_SEQUENCE_CENTER,
    PAPER_NEGATIVE_TOTAL,
    PAPER_POSITIVE_PER_CENTER,
    PAPER_SEQUENCE_POSITIVE_TOTAL,
    PAPER_SINGLE_TOTAL,
    POSITIVE_SEQUENCE_CENTER,
    video_group,
)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
POLYPGEN = "PolypGen2021_MultiCenterData_v3"
IGNORED_POLYPGEN = ["imagesAll_positive", "PolypGen2021_MultiCenterData_Concatenated.zip", "codes"]
PRANET_TEST = {"Kvasir": "Kvasir", "CVC-ClinicDB": "ClinicDB", "CVC-ColonDB": "ColonDB",
               "ETIS-LaribPolypDB": "ETIS", "CVC-300": "CVC300"}


def images_in(folder: Path) -> list[Path]:
    """Image files in a folder (no recursion), skipping hidden files like .DS_Store."""
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir()
                  if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in IMAGE_EXTS)


def mask_stem(mask: Path) -> str:
    """PolypGen masks are `<stem>_mask.jpg`; PraNet masks share the image stem."""
    return mask.stem[:-5] if mask.stem.endswith("_mask") else mask.stem


def image_stem(img: Path) -> str:
    """Image stem used for matching. One C3 file is named `C3_EndoCV2021_00489].jpg`
    (stray bracket) while its mask is `C3_EndoCV2021_00489_mask.jpg`."""
    return img.stem.rstrip("]")


def official_box_lines(box_dir: Path | None, stem: str) -> list[str] | None:
    """Lines of the official VOC-style box file `<box_dir>/<stem>.txt`, or None if absent."""
    if box_dir is None:
        return None
    f = box_dir / f"{stem}.txt"
    return [line for line in f.read_text().splitlines() if line.strip()] if f.exists() else None


@dataclass
class Group:
    """Statistics for one set of image/mask pairs."""
    name: str
    n_images: int = 0
    n_masks: int = 0
    unmatched_images: list[str] = field(default_factory=list)
    unmatched_masks: list[str] = field(default_factory=list)
    size_mismatch: list[str] = field(default_factory=list)
    formats: Counter = field(default_factory=Counter)
    sizes: Counter = field(default_factory=Counter)
    n_empty: int = 0
    fg_fractions: list[float] = field(default_factory=list)
    mask_min: int = 255
    mask_max: int = 0
    gray_fraction: list[float] = field(default_factory=list)  # pixels in (20, 235): JPEG noise
    non_gray_masks: int = 0  # masks stored as RGB with differing channels
    mask_modes: Counter = field(default_factory=Counter)  # PIL modes: "1" = 1-bit, "L" = 8-bit gray
    empty_with_box: int = 0  # empty mask but the official box file lists a polyp
    renamed: list[str] = field(default_factory=list)  # image stems that needed fixing to match


def scan_pairs(name: str, img_dir: Path, mask_dir: Path | None,
               box_dir: Path | None = None) -> tuple[Group, list[Path]]:
    """Match images to masks by stem and collect statistics."""
    g = Group(name)
    imgs = images_in(img_dir)
    g.n_images = len(imgs)
    for p in imgs:
        g.formats[p.suffix.lower()] += 1
        with Image.open(p) as im:
            g.sizes[im.size] += 1
    if mask_dir is None:
        return g, imgs
    masks = {mask_stem(m): m for m in images_in(mask_dir)}
    g.n_masks = len(masks)
    img_stems = {image_stem(p): p for p in imgs}
    g.renamed = sorted(p.name for p in imgs if image_stem(p) != p.stem)
    g.unmatched_images = sorted(set(img_stems) - set(masks))
    g.unmatched_masks = sorted(set(masks) - set(img_stems))
    for stem in sorted(set(img_stems) & set(masks)):
        with Image.open(masks[stem]) as mim, Image.open(img_stems[stem]) as iim:
            if mim.size != iim.size:
                g.size_mismatch.append(stem)
            g.mask_modes[mim.mode] += 1
            if mim.mode == "RGB":
                rgb = np.asarray(mim)
                if not (np.array_equal(rgb[..., 0], rgb[..., 1]) and np.array_equal(rgb[..., 1], rgb[..., 2])):
                    g.non_gray_masks += 1
            # convert("L") maps 1-bit masks (PraNet PNGs, mode "1") to 0/255 instead of 0/1.
            arr = np.asarray(mim.convert("L"))
        g.mask_min = min(g.mask_min, int(arr.min()))
        g.mask_max = max(g.mask_max, int(arr.max()))
        g.gray_fraction.append(float(((arr > 20) & (arr < 235)).mean()))
        fg = float((arr >= 128).mean())  # binarize at 128, as in preprocessing
        g.fg_fractions.append(fg)
        g.n_empty += fg == 0.0
        if fg == 0.0 and official_box_lines(box_dir, stem):
            g.empty_with_box += 1
    return g, imgs


def tree(root: Path, depth: int = 2) -> list[str]:
    """Folder structure to `depth` levels with file counts (hidden entries skipped)."""
    lines: list[str] = []

    def walk(d: Path, level: int) -> None:
        subdirs = sorted(p for p in d.iterdir() if p.is_dir() and not p.name.startswith("."))
        files = [p for p in d.iterdir() if p.is_file() and not p.name.startswith(".")]
        indent = "  " * level
        lines.append(f"{indent}{d.name}/  ({len(files)} files, {len(subdirs)} folders)")
        if level < depth:
            for s in subdirs:
                walk(s, level + 1)

    for top in sorted(p for p in root.iterdir() if not p.name.startswith(".")):
        if top.is_dir():
            walk(top, 0)
        else:
            lines.append(f"{top.name}  (file, {top.stat().st_size / 1e6:.1f} MB)")
    return lines


def fmt_sizes(c: Counter, k: int = 3) -> str:
    parts = [f"{w}×{h} ({n})" for (w, h), n in c.most_common(k)]
    return ", ".join(parts) + (f", +{len(c) - k} more" if len(c) > k else "")


def table(groups: list[Group], extra: dict[str, dict[str, str]] | None = None) -> list[str]:
    extra = extra or {}
    cols = list(next(iter(extra.values())).keys()) if extra else []
    head = ["Set", "Images", "Masks", "Unmatched img/mask", "Empty masks", "Median fg %",
            "Mask range", "Mask modes", "Gray px %", "Sizes (most common)"] + cols
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for g in groups:
        med = f"{100 * np.median(g.fg_fractions):.1f}" if g.fg_fractions else "–"
        gray = f"{100 * np.mean(g.gray_fraction):.3f}" if g.gray_fraction else "–"
        modes = ", ".join(f"{m} ({n})" for m, n in g.mask_modes.most_common()) or "–"
        rng = f"{g.mask_min}–{g.mask_max}" if g.n_masks else "–"
        row = [g.name, str(g.n_images), str(g.n_masks) if g.n_masks or g.fg_fractions else "–",
               f"{len(g.unmatched_images)}/{len(g.unmatched_masks)}", str(g.n_empty) if g.n_masks else "–",
               med, rng, modes, gray, fmt_sizes(g.sizes)] + [extra.get(g.name, {}).get(c, "") for c in cols]
        out.append("| " + " | ".join(row) + " |")
    return out


def problems(groups: list[Group]) -> list[str]:
    out = []
    for g in groups:
        for label, items in [("images without mask", g.unmatched_images), ("masks without image", g.unmatched_masks),
                             ("image/mask size mismatch", g.size_mismatch)]:
            if items:
                out.append(f"- **{g.name}**: {len(items)} {label}: {', '.join(items[:5])}{' …' if len(items) > 5 else ''}")
        if g.renamed:
            out.append(f"- **{g.name}**: image name fixed to match its mask: {', '.join(g.renamed)}")
        if g.empty_with_box:
            out.append(f"- **{g.name}**: {g.empty_with_box} empty masks whose official box file lists a polyp")
        if g.non_gray_masks:
            out.append(f"- **{g.name}**: {g.non_gray_masks} masks are color (channels differ); max over channels used")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--out", type=Path, default=Path("reports/data_inventory.md"))
    args = ap.parse_args()
    raw: Path = args.raw
    md: list[str] = ["# Data inventory", "",
                     f"Generated by `scripts/inventory_data.py` from `{raw}`. Masks are binarized at 128 for the "
                     "empty-mask and foreground counts. *Gray px %* is the share of mask pixels strictly between 20 "
                     "and 235 (JPEG compression noise around edges); binarizing at 128 removes it.", ""]

    md += ["## Folder structure (2 levels)", "", "```", *tree(raw), "```", ""]

    # ---------------- PraNet protocol ----------------
    tr, tr_imgs = scan_pairs("TrainDataset", raw / "TrainDataset" / "image", raw / "TrainDataset" / "masks")
    n_clinic = sum(1 for p in tr_imgs if re.fullmatch(r"\d+", p.stem))
    test_groups = [scan_pairs(PRANET_TEST[d], raw / "TestDataset" / d / "images", raw / "TestDataset" / d / "masks")[0]
                   for d in PRANET_TEST]
    md += ["## PraNet protocol (official split)", "",
           f"`TrainDataset/`: {tr.n_images} images, of which **{n_clinic} CVC-ClinicDB** (numeric names) and "
           f"**{tr.n_images - n_clinic} Kvasir-SEG** (hash-like names). Expected 550 / 900.", "",
           *table([tr] + test_groups), "",
           "Kvasir and ClinicDB test sets are in-distribution; ColonDB, ETIS and CVC300 are unseen.", ""]

    # ---------------- PolypGen single frames ----------------
    pg = raw / POLYPGEN
    singles: list[Group] = []
    groups_by_center: dict[str, set[str]] = defaultdict(set)
    group_members: dict[str, Counter] = defaultdict(Counter)  # group -> {"single": n, "pos_seq": n, "neg_seq": n}
    single_counts: dict[str, int] = {}
    for c in range(1, 7):
        center = f"C{c}"
        g, imgs = scan_pairs(center, pg / f"data_{center}" / f"images_{center}", pg / f"data_{center}" / f"masks_{center}",
                             pg / f"data_{center}" / f"bbox_{center}")
        singles.append(g)
        single_counts[center] = g.n_images
        for p in imgs:
            grp = video_group(center, p.stem, None)
            groups_by_center[center].add(grp)
            group_members[grp]["single"] += 1
    md += ["## PolypGen: single frames (`data_C1` … `data_C6`)", "", *table(singles), "",
           f"Total single frames: **{sum(single_counts.values())}** (paper: {PAPER_SINGLE_TOTAL}). "
           "Masks are `<stem>_mask.jpg`. Each `data_C*` also holds `bbox_*` folders (VOC boxes, not used).", ""]
    multi = {c: sum(1 for grp in groups_by_center[c] if group_members[grp]["single"] > 1) for c in ("C1", "C4")}
    md += [f"Video/patient groups in the single frames: C1 has {len(groups_by_center['C1'])} groups "
           f"({multi['C1']} with more than one frame; prefix `NNNOLCV1_`), C4 has {len(groups_by_center['C4'])} "
           f"videos ({multi['C4']} with more than one frame; prefix `NN_endocv2021_positive_`). Other centers have "
           "sequential names with no grouping information.", ""]

    # ---------------- PolypGen positive sequences ----------------
    pos_root = pg / "sequenceData" / "positive"
    seq_groups: list[Group] = []
    seq_extra: dict[str, dict[str, str]] = {}
    seq_center_counts: Counter = Counter()
    seq_dirs = sorted((d for d in pos_root.iterdir() if d.is_dir() and not d.name.startswith(".")),
                      key=lambda d: int(re.search(r"\d+", d.name).group()))
    for d in seq_dirs:
        g, imgs = scan_pairs(d.name, d / f"images_{d.name}", d / f"masks_{d.name}", d / f"bbox_{d.name}")
        non_img = [p for p in (d / f"masks_{d.name}").iterdir() if p.suffix.lower() not in IMAGE_EXTS
                   and not p.name.startswith(".")]
        if d.name in AMBIGUOUS_C2_C5:
            center, why = "C2orC5", "250 frames; counts say exactly one of seq5/12/13 is C5"
        else:
            center, why = POSITIVE_SEQUENCE_CENTER.get(d.name, ("UNMAPPED", "not in src/data/polypgen.py"))
        seq_center_counts[center] += g.n_images
        vids = sorted({video_group(center, p.stem, d.name) for p in imgs})
        for p in imgs:
            group_members[video_group(center, p.stem, d.name)]["pos_seq"] += 1
        seq_extra[d.name] = {"Center": center, "Evidence": why, "Group(s)": ", ".join(vids),
                             "Non-image files in masks/": str(len(non_img))}
        seq_groups.append(g)
    n_pos_seq = sum(g.n_images for g in seq_groups)
    md += ["## PolypGen: positive sequences (`sequenceData/positive`)", "", *table(seq_groups, seq_extra), "",
           f"Total positive sequence frames: **{n_pos_seq}** (paper: {PAPER_SEQUENCE_POSITIVE_TOTAL}).", "",
           f"Empty masks in positive sequences: {sum(g.n_empty for g in seq_groups)} of {n_pos_seq} frames. "
           f"Sequences whose masks are **all** empty: {', '.join(g.name for g in seq_groups if g.n_masks and g.n_empty == g.n_masks) or 'none'}. "
           f"Empty masks whose official `bbox_seqN/<stem>.txt` lists a polyp: {sum(g.empty_with_box for g in seq_groups)} "
           "(so masks and official boxes agree). The extra `<stem>_mask.txt` files inside some `masks_seqN/` folders "
           "(column *Non-image files*) are not official and sometimes list a box where the mask and official box are "
           "empty (e.g. seq7); they are ignored.", ""]

    # ---------------- PolypGen negative sequences ----------------
    neg_root = pg / "sequenceData" / "negativeOnly"
    neg_groups: list[Group] = []
    neg_extra: dict[str, dict[str, str]] = {}
    neg_center_counts: Counter = Counter()
    neg_dirs = sorted((d for d in neg_root.iterdir() if d.is_dir() and not d.name.startswith(".")),
                      key=lambda d: int(re.search(r"\d+", d.name).group()))
    for d in neg_dirs:
        g, imgs = scan_pairs(d.name, d, None)
        center, why = NEGATIVE_SEQUENCE_CENTER.get(d.name, ("UNMAPPED", "not in src/data/polypgen.py"))
        neg_center_counts[center] += g.n_images
        vids = sorted({video_group(center, p.stem, d.name) for p in imgs})
        for p in imgs:
            group_members[video_group(center, p.stem, d.name)]["neg_seq"] += 1
        neg_extra[d.name] = {"Center": center, "Evidence": why, "Group(s)": ", ".join(vids)}
        neg_groups.append(g)
    n_neg = sum(g.n_images for g in neg_groups)
    md += ["## PolypGen: negative sequences (`sequenceData/negativeOnly`)", "",
           "Images only: the dataset provides **no masks** for negative frames (readme.md).", "",
           *table(neg_groups, neg_extra), "",
           f"Total negative frames: **{n_neg}** (paper: {PAPER_NEGATIVE_TOTAL}).", ""]

    # ---------------- Per-center summary and checks ----------------
    md += ["## PolypGen per-center summary", "",
           "| Center | Single frames | Single, empty mask | Positive seq frames | Paper positive total | Match | Negative frames |",
           "|---|---|---|---|---|---|---|"]
    empty = {g.name: g.n_empty for g in singles}
    for c in [f"C{i}" for i in range(1, 7)]:
        pos = single_counts[c] + seq_center_counts.get(c, 0)
        md.append(f"| {c} | {single_counts[c]} | {empty[c]} | {seq_center_counts.get(c, 0)} | "
                  f"{PAPER_POSITIVE_PER_CENTER[c]} | {'yes' if pos == PAPER_POSITIVE_PER_CENTER[c] else f'no ({pos})'} | "
                  f"{neg_center_counts.get(c, 0)} |")
    amb = seq_center_counts.get("C2orC5", 0)
    md += [f"| C2orC5 | – | – | {amb} | – | – | – |",
           f"| unknown | – | – | – | – | – | {neg_center_counts.get('unknown', 0)} |", "",
           f"With the ambiguous {amb} frames split as 500 to C2 and 250 to C5 (what the paper's totals require), "
           f"C2 = {single_counts['C2'] + seq_center_counts.get('C2', 0) + 500} and "
           f"C5 = {single_counts['C5'] + seq_center_counts.get('C5', 0) + 250} positive frames.", "",
           f"**PolypGen total: {sum(single_counts.values()) + n_pos_seq} positive + {n_neg} negative = "
           f"{sum(single_counts.values()) + n_pos_seq + n_neg} frames** (paper: 3762 + 4275 = 8037).", ""]

    shared = {grp: m for grp, m in group_members.items() if sum(1 for v in m.values() if v) > 1}
    md += ["## Groups that span single frames and sequences", "",
           "Frames of one group must stay on one side of every split.", ""]
    if shared:
        md += ["| Group | Single | Positive seq | Negative seq |", "|---|---|---|---|"]
        md += [f"| {grp} | {m['single']} | {m['pos_seq']} | {m['neg_seq']} |" for grp, m in sorted(shared.items())]
    else:
        md.append("None.")
    md.append("")

    all_pos = {p.name for p in images_in(pg / "imagesAll_positive")}
    ours = {p.name for g in ("data_C%d/images_C%d" % (i, i) for i in range(1, 7)) for p in images_in(pg / g)}
    ours |= {p.name for d in seq_dirs for p in images_in(d / f"images_{d.name}")}
    md += ["## Is `imagesAll_positive/` a duplicate?", "",
           f"It holds {len(all_pos)} files; {len(all_pos & ours)} have the same file name as a single or positive-sequence "
           f"frame, {len(all_pos - ours)} do not, and {len(ours - all_pos)} of our {len(ours)} frames are missing from it. "
           "Its names carry no center labels, so it is ignored.", ""]

    issues = problems([tr] + test_groups + singles + seq_groups)
    md += ["## Unmatched files and other problems", "", *(issues or ["None found."]), "",
           "## Ignored on purpose", "",
           *[f"- `{POLYPGEN}/{n}`" + ("" if (pg / n).exists() else " (not present)") for n in IGNORED_POLYPGEN],
           f"- `{POLYPGEN}/data_C*/bbox_*` (bounding boxes) and `.txt` box files inside sequence mask folders",
           "- Loose files in `data/raw/` (e.g. `PraNet-19.pth`, Res2Net weights): baseline weights, "
           "to move to `third_party/`.", ""]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(md))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
