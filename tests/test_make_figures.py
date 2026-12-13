"""Which images the failure panels pick."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

import scripts.make_figures as mf
from scripts.make_figures import SceneFilter


def write_processed(tmp: Path, rows: list[tuple[str, str, str]]) -> Path:
    """rows: (image_id, video_group, phash hex)."""
    tmp.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"image_id": [r[0] for r in rows], "video_group": [r[1] for r in rows]}).to_csv(
        tmp / "metadata.csv", index=False)
    pd.DataFrame({"image_id": [r[0] for r in rows], "phash": [r[2] for r in rows]}).to_csv(
        tmp / "phash.csv", index=False)
    return tmp


FAR = ["0000000000000000", "ffffffffffffffff", "00000000ffffffff", "ffffffff00000000", "0f0f0f0f0f0f0f0f"]


def test_scene_filter_rules(tmp_path):
    ids = ["ColonDB__test__none__307", "ColonDB__test__none__313", "ETIS__test__none__310",
           "PolypGen__C1__seq4__a", "PolypGen__C1__seq4__b"]
    groups = [ids[0], ids[1], ids[2], "C1_seq4", "C1_seq4"]
    f = SceneFilter(write_processed(tmp_path, list(zip(ids, groups, FAR, strict=True))))
    assert SceneFilter.frame(ids[0]) == ("ColonDB", 307) and SceneFilter.frame(ids[3]) is None
    f.picked = [ids[0]]
    assert f.seen(ids[1])          # 6 frames apart in the same test set
    assert not f.seen(ids[2])      # same number range, other test set
    f.picked = [ids[3]]
    assert f.seen(ids[4])          # same PolypGen sequence
    assert not f.seen(ids[0])


def test_scene_filter_phash(tmp_path):
    ids = [f"PolypGen__C1__none__{i}" for i in "abc"]
    groups = [f"C1_single_{i}" for i in "abc"]  # single frames: no group shared
    hashes = ["0000000000000000", "000000000000000f", "ffffffffffffffff"]  # 4 bits apart, 64 bits apart
    f = SceneFilter(write_processed(tmp_path, list(zip(ids, groups, hashes, strict=True))))
    f.picked = [ids[0]]
    assert f.seen(ids[1]) and not f.seen(ids[2])


def test_confident_failures_order_and_filters(tmp_path, monkeypatch):
    ids = [f"ColonDB__test__none__{n}" for n in (100, 105, 200, 300)] + ["Kvasir__test__none__x"]
    processed = write_processed(tmp_path, list(zip(ids, ids, FAR, strict=True)))
    cfg = {"paths": {"data_processed": str(processed)}}
    monkeypatch.setattr(mf, "panels", lambda cfg, protocol: [("pranet", "Kvasir", "Kvasir\n(in-dist.)"),
                                                             ("pranet", "ColonDB", "ColonDB\n(unseen)")])
    base = {"split": "pranet", "setup": "plain", "variant": "ts", "method": "single"}
    pi = pd.DataFrame([
        base | {"test_set": "ColonDB", "image_id": ids[0], "dice": 0.0, "uncertainty": 0.10, "uncertainty_peak": 0.5},
        base | {"test_set": "ColonDB", "image_id": ids[1], "dice": 0.1, "uncertainty": 0.11, "uncertainty_peak": 0.1},
        base | {"test_set": "ColonDB", "image_id": ids[2], "dice": 0.9, "uncertainty": 0.01, "uncertainty_peak": 0.01},
        base | {"test_set": "ColonDB", "image_id": ids[3], "dice": 0.2, "uncertainty": 0.30, "uncertainty_peak": 0.3},
        base | {"test_set": "Kvasir", "image_id": ids[4], "dice": 0.0, "uncertainty": 0.0, "uncertainty_peak": 0.0},
    ])
    got = mf.confident_failures(pi, cfg, "pranet", "plain", "ts", n=5)
    # Kvasir (in-distribution) and the correct image are out; 105 is the same video as 100.
    assert list(got.image_id) == [ids[0], ids[3]]
    got = mf.confident_failures(pi, cfg, "pranet", "plain", "ts", score="uncertainty_peak", n=5)
    assert list(got.image_id) == [ids[1], ids[3]]  # by peak, 105 comes first and 100 is then skipped
