"""Dataset items, plain augmentation, and one batch from every real split."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from src.data.dataset import PolypDataset, build_loader, part_ids
from src.data.splits import SPLIT_NAMES
from src.data.transforms import denormalize, geometric
from src.utils.config import load_config

GEOM = {"hflip_p": 0.5, "vflip_p": 0.5, "rotate_deg": 15, "scale": [0.9, 1.1]}
ROOT = Path(__file__).resolve().parents[1]
REAL = ROOT / "data" / "processed" / "metadata.csv"


@pytest.fixture
def processed(tmp_path: Path) -> Path:
    """Two synthetic 352x352 images: green square = polyp, mask marks the same square."""
    d = tmp_path / "processed"
    (d / "images").mkdir(parents=True)
    (d / "masks").mkdir()
    rows = []
    for k, iid in enumerate(["PolypGen__C1__none__a", "PolypGen__C2__seq14__b"]):
        img = np.zeros((352, 352, 3), np.uint8)
        img[..., 0] = 200                       # red background
        img[100:200, 120 + k * 20:220 + k * 20] = (0, 255, 0)  # green polyp
        mask = np.zeros((352, 352), np.uint8)
        mask[100:200, 120 + k * 20:220 + k * 20] = 255
        Image.fromarray(img).save(d / "images" / f"{iid}.png")
        Image.fromarray(mask).save(d / "masks" / f"{iid}.png")
        rows.append({"image_id": iid, "source": iid.split("__")[1]})
    pd.DataFrame(rows).to_csv(d / "metadata.csv", index=False)
    return d


def test_item_shapes_types_values(processed: Path) -> None:
    ds = PolypDataset(["PolypGen__C1__none__a", "PolypGen__C2__seq14__b"], processed)
    item = ds[1]
    assert item["image"].shape == (3, 352, 352) and item["image"].dtype == torch.float32
    assert item["mask"].shape == (1, 352, 352) and item["mask"].dtype == torch.float32
    assert set(item["mask"].unique().tolist()) == {0.0, 1.0}
    assert item["image_id"] == "PolypGen__C2__seq14__b" and item["source"] == "C2"
    assert type(item["image"]) is torch.Tensor  # plain tensors, not tv_tensors
    # Normalized: a black pixel would be -mean/std; denormalize restores [0, 1].
    back = denormalize(item["image"])
    assert back.min() >= 0 and back.max() <= 1
    assert torch.allclose(back[:, 0, 0], torch.tensor([200 / 255, 0, 0]), atol=1e-6)


def test_augmentation_keeps_mask_aligned(processed: Path) -> None:
    """After random flips/rotation/scale, masked pixels must still be the green polyp."""
    torch.manual_seed(0)
    ds = PolypDataset(["PolypGen__C1__none__a"], processed, transform=geometric(GEOM))
    for _ in range(10):
        item = ds[0]
        img = denormalize(item["image"])
        inside = item["mask"][0] > 0.5
        green = (img[1] > 0.9) & (img[0] < 0.1)
        assert set(item["mask"].unique().tolist()) <= {0.0, 1.0}
        # The mask and the green square agree except at a thin interpolated edge.
        agree = (inside == green).float().mean()
        assert agree > 0.99, agree


def test_augmentation_changes_image_but_is_seeded(processed: Path) -> None:
    ds = PolypDataset(["PolypGen__C1__none__a"], processed, transform=geometric(GEOM))
    torch.manual_seed(5)
    a = ds[0]["mask"]
    torch.manual_seed(5)
    b = ds[0]["mask"]
    c = ds[0]["mask"]
    assert torch.equal(a, b) and not torch.equal(a, c)


def test_unknown_id_and_part_rejected(processed: Path) -> None:
    with pytest.raises(KeyError):
        PolypDataset(["PolypGen__C9__none__x"], processed)
    with pytest.raises(ValueError):
        part_ids({"split": "s", "train": [], "val": [], "test": {}}, "holdout")
    with pytest.raises(KeyError):
        part_ids({"split": "s", "train": [], "val": [], "test": {"C1": []}}, "test:C2")


@pytest.mark.skipif(not REAL.exists(), reason="data/processed not available on this machine")
@pytest.mark.parametrize("split", SPLIT_NAMES)
def test_one_batch_from_every_real_part(split: str) -> None:
    cfg = load_config(overrides=[f"split={split}", "data.num_workers=0"])
    doc = json.loads((cfg["paths"]["splits"] / f"{split}.json").read_text())
    for part in ["train", "val"] + [f"test:{t}" for t in doc["test"]]:
        batch = next(iter(build_loader(cfg, part, batch_size=4)))
        assert batch["image"].shape == (4, 3, 352, 352)
        assert batch["mask"].shape == (4, 1, 352, 352)
        assert set(batch["mask"].unique().tolist()) <= {0.0, 1.0}
        assert torch.isfinite(batch["image"]).all()
        assert len(batch["image_id"]) == 4 and len(batch["source"]) == 4
        if part.startswith("test:") and split.startswith("loco_"):
            assert set(batch["source"]) == {split.removeprefix("loco_")}
        # Roughly normalized: per-channel mean within a few std of 0.
        assert batch["image"].mean().abs() < 3
