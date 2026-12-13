"""Integrity of the committed split JSONs (no data needed: IDs encode
dataset, center, sequence and stem, and `group_of` rebuilds the video group)."""

import json
from pathlib import Path

import pandas as pd
import pytest

from src.data.splits import AMBIGUOUS, CENTERS, PRANET_TEST_TAGS, SPLIT_NAMES, group_of

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "splits"
# Positive frames per center in our data (reports/data_inventory.md); C2orC5 = seq5/12/13.
CENTER_SIZE = {"C1": 484, "C2": 666, "C3": 457, "C4": 677, "C5": 208, "C6": 520}
PRANET_TEST_SIZE = {"Kvasir": 100, "ClinicDB": 62, "ColonDB": 380, "ETIS": 196, "CVC300": 60}


def load(name: str) -> dict:
    return json.loads((SPLITS / f"{name}.json").read_text())


def parts(split: dict) -> dict[str, list[str]]:
    return {"train": split["train"], "val": split["val"], **{f"test:{k}": v for k, v in split["test"].items()}}


def center(image_id: str) -> str:
    return image_id.split("__")[1]


@pytest.fixture(params=SPLIT_NAMES)
def split(request: pytest.FixtureRequest) -> dict:
    return load(request.param)


def test_all_splits_exist() -> None:
    assert sorted(p.stem for p in SPLITS.glob("*.json")) == sorted(SPLIT_NAMES)


def test_no_id_in_two_parts(split: dict) -> None:
    seen: dict[str, str] = {}
    for part, ids in parts(split).items():
        assert len(ids) == len(set(ids)), f"{split['split']} {part} has repeated IDs"
        for i in ids:
            assert i not in seen, f"{i} in both {seen[i]} and {part}"
            seen[i] = part


def test_no_video_group_crosses_parts(split: dict) -> None:
    owner: dict[str, str] = {}
    for part, ids in parts(split).items():
        side = "test" if part.startswith("test") else part
        for i in ids:
            g = group_of(i)
            assert owner.setdefault(g, side) == side, f"group {g} in {owner[g]} and {side}"


def test_no_negative_frames(split: dict) -> None:
    for ids in parts(split).values():
        assert not any(i.split("__")[2].endswith("_neg") for i in ids)


def test_val_fraction_about_ten_percent(split: dict) -> None:
    n_tr, n_va = len(split["train"]), len(split["val"])
    assert 0.06 <= n_va / (n_tr + n_va) <= 0.12


@pytest.mark.parametrize("held_out", CENTERS)
def test_loco_centers(held_out: str) -> None:
    s = load(f"loco_{held_out}")
    test_ids = s["test"][held_out]
    assert list(s["test"]) == [held_out]
    assert all(i.startswith("PolypGen__") and center(i) == held_out for i in test_ids)
    assert len(test_ids) == CENTER_SIZE[held_out], "test sets are never reduced"
    train_val = s["train"] + s["val"]
    assert all(i.startswith("PolypGen__") for i in train_val)
    assert not any(center(i) == held_out for i in train_val)
    ambiguous = [i for i in train_val + test_ids if center(i) == AMBIGUOUS]
    if held_out in ("C2", "C5"):
        assert not ambiguous, "seq5/12/13 must not appear in loco_C2 or loco_C5"
        assert len(s["excluded"]["ambiguous_center"]) == 750
    else:
        assert len(ambiguous) == 750 - sum(1 for i in s["excluded"]["near_duplicate_of_test"] if center(i) == AMBIGUOUS)


def test_pranet() -> None:
    s = load("pranet")
    assert s["test_tags"] == PRANET_TEST_TAGS
    for name, ids in s["test"].items():
        assert len(ids) == PRANET_TEST_SIZE[name], "test sets are never reduced"
        assert all(i.startswith(f"{name}__test__") for i in ids)
    train_val = s["train"] + s["val"]
    assert all(i.split("__")[0] in ("Kvasir", "ClinicDB") and i.split("__")[1] == "train" for i in train_val)
    # Both sources present in validation (stratified).
    assert {i.split("__")[0] for i in s["val"]} == {"Kvasir", "ClinicDB"}
    assert len(train_val) + len(s["excluded"]["near_duplicate_of_test"]) == 1450


def test_removed_duplicates_match_review_and_are_gone(split: dict) -> None:
    removed = set(split["excluded"]["near_duplicate_of_test"])
    assert not removed & set(split["train"] + split["val"])
    dupes = pd.read_csv(ROOT / "reports" / "duplicates.csv")
    flagged = dupes[(dupes["split"] == split["split"]) & (dupes["action"] != "kept")]
    assert removed == set(flagged["train_id"])


def test_every_candidate_reviewed() -> None:
    review = pd.read_csv(ROOT / "reports" / "duplicates_review.csv", dtype=str, keep_default_na=False)
    assert set(review["verdict"]) <= {"duplicate", "different"}, "unreviewed duplicate candidates"


def test_size_bins_fixed(split: dict) -> None:
    lo, hi = split["size_bins"]["edges"]
    assert 0 < lo < hi < 1
