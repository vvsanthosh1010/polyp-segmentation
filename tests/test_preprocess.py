"""Image IDs, resizing and mask binarization."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.data.preprocess import Record, make_image_id, process_record, resize_image, resize_mask


def test_image_id_format() -> None:
    assert make_image_id("PolypGen", "C4", "seq6", "2_endocv2021_positive_1086") == \
        "PolypGen__C4__seq6__2_endocv2021_positive_1086"
    assert make_image_id("Kvasir", "train", None, "cju0u82z3cuma0835wlxrnrjv") == \
        "Kvasir__train__none__cju0u82z3cuma0835wlxrnrjv"
    with pytest.raises(ValueError):
        make_image_id("PolypGen", "C1", None, "bad__stem")


def test_resize_mask_binarizes_and_keeps_labels() -> None:
    gray = np.zeros((100, 200), dtype=np.uint8)
    gray[:, 100:] = 200   # foreground, JPEG-ish value
    gray[0, 0] = 127      # just below the threshold -> background
    out = resize_mask(gray, size=50)
    assert out.shape == (50, 50) and out.dtype == np.uint8
    assert set(np.unique(out)) == {0, 255}
    assert out[:, :25].max() == 0 and out[:, 25:].min() == 255


def test_resize_image_area_interpolation() -> None:
    rgb = np.zeros((40, 40, 3), dtype=np.uint8)
    rgb[::2, ::2] = 255  # fine checkerboard: area interpolation averages it
    out = resize_image(rgb, size=20)
    assert out.shape == (20, 20, 3)
    assert np.allclose(out, 64, atol=1)


def test_process_record_roundtrip(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    img = np.full((288, 384, 3), 120, dtype=np.uint8)
    mask = np.zeros((288, 384), dtype=np.uint8)
    mask[100:200, 100:300] = 255
    Image.fromarray(img).save(raw / "1.png")
    Image.fromarray(mask).convert("1").save(raw / "1_mask.png")  # 1-bit like the PraNet masks
    out = tmp_path / "processed"
    (out / "images").mkdir(parents=True)
    (out / "masks").mkdir()
    rec = Record("ClinicDB__train__none__1", "ClinicDB", "train", "none", "g", "ClinicDB",
                 raw / "1.png", raw / "1_mask.png")
    row = process_record(rec, out)
    saved = np.asarray(Image.open(out / "masks" / "ClinicDB__train__none__1.png"))
    assert saved.shape == (352, 352) and set(np.unique(saved)) == {0, 255}
    assert row["area_fraction"] == pytest.approx(100 * 200 / (288 * 384), abs=0.01)
    assert not row["empty_mask"] and (row["orig_width"], row["orig_height"]) == (384, 288)
    assert Image.open(out / "images" / "ClinicDB__train__none__1.png").size == (352, 352)
