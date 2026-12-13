"""Photometric setup. Main check: the mask is unchanged."""

import copy
from pathlib import Path

import pytest
import torch
from torchvision import tv_tensors

from src.data.photometric import Photometric, add_specular_highlights, random_gamma
from src.data.transforms import build_train_transform, geometric
from src.train import config_diff
from src.utils import load_config

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"


def fake_frame(seed: int = 0) -> tuple[tv_tensors.Image, tv_tensors.Mask]:
    """Endoscopy-like frame: textured tissue inside a circle, black border, disc mask."""
    g = torch.Generator().manual_seed(seed)
    yy, xx = torch.meshgrid(torch.arange(96), torch.arange(96), indexing="ij")
    inside = ((yy - 48) ** 2 + (xx - 48) ** 2) < 44 ** 2
    img = (torch.rand(3, 96, 96, generator=g) * 120 + 80) * inside
    mask = (((yy - 40) ** 2 + (xx - 55) ** 2) < 15 ** 2).to(torch.uint8)[None]
    return tv_tensors.Image(img.to(torch.uint8)), tv_tensors.Mask(mask)


def photo_cfg() -> dict:
    return load_config("photometric")


def all_on(cfg: dict) -> dict:
    p = copy.deepcopy(cfg["augment"]["photometric"])
    for k in ("jitter_p", "gamma_p", "specular_p", "blur_p", "noise_p"):
        p[k] = 1.0
    return p


def test_mask_identical_to_plain_with_same_seed() -> None:
    """Geometry draws first, so with the same seed the photometric pipeline must
    produce exactly the plain pipeline's mask: the photometric step adds nothing."""
    cfg = photo_cfg()
    photo = build_train_transform(cfg)
    plain = geometric(cfg["augment"]["geometric"])
    for seed in range(40):
        image, mask = fake_frame(seed)
        torch.manual_seed(seed)
        img_p, mask_p = photo(image, mask)
        torch.manual_seed(seed)
        img_g, mask_g = plain(image, mask)
        assert torch.equal(mask_p, mask_g), seed
        assert mask_p.dtype == torch.uint8 and set(mask_p.unique().tolist()) <= {0, 1}
        assert img_p.shape == img_g.shape and img_p.dtype == torch.uint8


def test_mask_unchanged_with_every_step_on() -> None:
    cfg = photo_cfg()
    cfg["augment"]["photometric"] = all_on(cfg)
    cfg["augment"]["geometric"].update(hflip_p=0.0, vflip_p=0.0, rotate_deg=0, scale=[1.0, 1.0])
    t = build_train_transform(cfg)
    image, mask = fake_frame()
    for seed in range(10):
        torch.manual_seed(seed)
        img2, mask2 = t(image, mask)
        assert torch.equal(mask2, mask)
        assert not torch.equal(img2, image)


def test_all_probabilities_zero_is_identity() -> None:
    p = photo_cfg()["augment"]["photometric"]
    for k in ("jitter_p", "gamma_p", "specular_p", "blur_p", "noise_p"):
        p[k] = 0.0
    image, _ = fake_frame()
    out = Photometric(p)(image)
    assert isinstance(out, tv_tensors.Image) and torch.equal(out, image)


def test_gamma_stays_in_range() -> None:
    img = torch.full((3, 4, 4), 0.5)
    torch.manual_seed(0)
    for _ in range(200):
        v = float(random_gamma(img, 0.7, 1.5)[0, 0, 0])
        assert 0.5 ** 1.5 - 1e-6 <= v <= 0.5 ** 0.7 + 1e-6


def test_specular_highlights_white_and_only_on_tissue() -> None:
    img = torch.zeros(3, 64, 64)
    img[:, :, 32:] = 0.5             # right half tissue, left half black border
    torch.manual_seed(0)
    for _ in range(20):
        out = add_specular_highlights(img, (1, 4), (2.0, 4.0))
        assert out.max() == pytest.approx(1.0)                      # saturated core
        assert out[:, :, :20].max() < 0.05                          # centres never on the border
        assert (out >= img - 1e-6).all() and out.max() <= 1.0      # only brightens


def test_photometric_and_fourier_together_is_refused() -> None:
    cfg = photo_cfg()
    cfg["augment"]["fourier"]["enabled"] = True
    with pytest.raises(ValueError):
        build_train_transform(cfg)


def test_resume_ignores_params_of_disabled_augmentation() -> None:
    """A plain run saved before the photometric parameters existed can resume;
    a changed parameter of an *enabled* augmentation still blocks."""
    current = load_config("plain")
    saved = copy.deepcopy(current)
    saved["augment"]["photometric"] = {"enabled": False}
    assert config_diff(saved, current)[0] == []
    photo_now, photo_saved = load_config("photometric"), load_config("photometric")
    photo_saved["augment"]["photometric"]["hue"] = 0.1
    assert config_diff(photo_saved, photo_now)[0] == ["augment.photometric.hue"]
    blocking = config_diff(saved, photo_now)[0]  # switched on: flag, its parameters and `setup`
    assert "augment.photometric.enabled" in blocking and "augment.photometric.hue" in blocking


@pytest.mark.skipif(not (PROCESSED / "metadata.csv").exists(), reason="needs data/processed")
def test_real_frames_mask_unchanged() -> None:
    from src.data.dataset import PolypDataset, load_split, part_ids
    cfg = photo_cfg()
    ids = part_ids(load_split(cfg["paths"]["splits"], "loco_C3"), "train")[:16]
    ds = PolypDataset(ids, PROCESSED)
    photo, plain = build_train_transform(cfg), geometric(cfg["augment"]["geometric"])
    for i in range(len(ds)):
        image, mask = ds.load_raw(i)
        torch.manual_seed(i)
        _, m1 = photo(image, mask)
        torch.manual_seed(i)
        _, m2 = plain(image, mask)
        assert torch.equal(m1, m2)
