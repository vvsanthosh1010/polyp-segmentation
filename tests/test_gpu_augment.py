"""Plan D: batched device augmentation (src/data/gpu_augment.py) and the RAM
cache (src/data/cache.py) against the per-image CPU / torchvision reference."""

import copy
from pathlib import Path

import pytest
import torch
from torchvision.transforms import v2

from src.data.cache import CachedBatches
from src.data.fourier_mix import mix_amplitude
from src.data.gpu_augment import (BatchAugment, affine_theta, color_op, gaussian_blur_batch, mix_amplitude_batch,
                                  specular_alpha, warp)
from src.train import train
from src.utils import load_config

F_ = v2.functional


def smooth_images(b: int = 4, size: int = 64, seed: int = 0) -> torch.Tensor:
    """Float [0, 1] images with structure at several scales (not pure noise)."""
    g = torch.Generator().manual_seed(seed)
    low = torch.rand(b, 3, 8, 8, generator=g)
    img = torch.nn.functional.interpolate(low, size=size, mode="bilinear", align_corners=False)
    return (0.8 * img + 0.2 * torch.rand(b, 3, size, size, generator=g)).clamp(0, 1)


def cfg_augment(setup: str) -> dict:
    return copy.deepcopy(load_config(setup)["augment"])


# ------------------------------------------------------------------ Fourier

def test_fourier_batch_matches_float64_reference() -> None:
    img, other = smooth_images(3, 64, 0) * 255, smooth_images(3, 64, 1) * 255
    lam = torch.tensor([0.0, 0.3, 1.0])
    out = mix_amplitude_batch(img, other, lam, 0.05)
    for i in range(3):
        ref = mix_amplitude(img[i], other[i], float(lam[i]), 0.05)
        assert (out[i].double() - ref).abs().max() < 0.05   # well under one grey level
    assert torch.allclose(out[0], img[0], atol=0.05)          # lambda = 0: unchanged


# ------------------------------------------------------------------ geometry

def test_identity_warp_is_exact_and_flips_match() -> None:
    img = smooth_images(2)
    mask = (img[:, :1] > 0.5).float()
    z, o = torch.zeros(2, dtype=torch.bool), torch.ones(2)
    out, m = warp(img, mask, affine_theta(z, z, torch.zeros(2), o, 64, 64))
    assert torch.allclose(out, img, atol=1e-5) and torch.equal(m, mask)
    t = torch.tensor([True, False])
    out, m = warp(img, mask, affine_theta(t, ~t, torch.zeros(2), o, 64, 64))
    assert torch.allclose(out[0], img[0].flip(-1), atol=1e-5) and torch.equal(m[0], mask[0].flip(-1))
    assert torch.allclose(out[1], img[1].flip(-2), atol=1e-5) and torch.equal(m[1], mask[1].flip(-2))


@pytest.mark.parametrize("angle,scale", [(10.0, 1.0), (-15.0, 0.9), (7.0, 1.1)])
def test_rotation_and_scale_match_torchvision(angle: float, scale: float) -> None:
    """Same direction and size as v2.RandomAffine's `affine` (interior pixels;
    the two implementations interpolate slightly differently)."""
    img = smooth_images(1, 96)
    z = torch.zeros(1, dtype=torch.bool)
    out, _ = warp(img, img[:, :1], affine_theta(z, z, torch.tensor([angle]), torch.tensor([scale]), 96, 96))
    ref = F_.affine(img[0], angle=angle, translate=[0, 0], scale=scale, shear=[0.0, 0.0],
                    interpolation=v2.InterpolationMode.BILINEAR)
    inner = (slice(None), slice(20, 76), slice(20, 76))
    assert (out[0][inner] - ref[inner]).abs().mean() < 0.01
    wrong, _ = warp(img, img[:, :1], affine_theta(z, z, torch.tensor([-angle]), torch.tensor([scale]), 96, 96))
    assert (wrong[0][inner] - ref[inner]).abs().mean() > 2 * (out[0][inner] - ref[inner]).abs().mean()


# ------------------------------------------------------------------ photometric

@pytest.mark.parametrize("k,fn,factor", [(0, F_.adjust_brightness, 1.2), (1, F_.adjust_contrast, 0.8),
                                         (2, F_.adjust_saturation, 1.25), (3, F_.adjust_hue, 0.04),
                                         (3, F_.adjust_hue, -0.03)])
def test_color_ops_match_torchvision(k, fn, factor) -> None:
    img = smooth_images(3)
    f = torch.tensor([factor, 1.0 if k < 3 else 0.0, factor])
    out = color_op(k, img, f)
    assert torch.allclose(out[0], fn(img[0], factor), atol=1e-5)
    assert torch.allclose(out[1], img[1], atol=1e-5)          # neutral factor


def test_blur_matches_torchvision() -> None:
    img = smooth_images(2)
    sig = torch.tensor([0.4, 1.2])
    out = gaussian_blur_batch(img, sig, 5)
    for i in range(2):
        ref = F_.gaussian_blur(img[i], kernel_size=[5, 5], sigma=[float(sig[i])] * 2)
        assert torch.allclose(out[i], ref, atol=1e-5)


def test_specular_spots_only_on_tissue() -> None:
    img = torch.zeros(2, 3, 64, 64)
    img[0, :, :, 32:] = 0.6                     # tissue on the right half only
    n = torch.tensor([4, 4])
    alpha = specular_alpha(img, n, torch.rand(2, 4), torch.full((2, 4), 2.0), torch.ones(2, 4, 2))
    assert alpha[1].max() == 0                  # an all-black frame gets no highlights
    peak = (alpha[0] >= 0.999).nonzero()
    assert len(peak) and (peak[:, 1] >= 31).all()
    one = specular_alpha(img[:1], torch.tensor([1]), torch.rand(1, 4), torch.full((1, 4), 2.0), torch.ones(1, 4, 2))
    assert (one >= 0.999).sum() < (alpha[0] >= 0.999).sum()   # spots beyond n[i] are not drawn


# ------------------------------------------------------------------ the whole step

def batch(b: int = 6, size: int = 64):
    img = (smooth_images(b, size) * 255).round().to(torch.uint8)
    mask = (smooth_images(b, size, 5)[:, :1] > 0.5).to(torch.uint8)
    return img, mask


def test_photometric_never_touches_the_mask_and_is_deterministic() -> None:
    img, mask = batch()
    idx = torch.arange(len(img))
    plain = BatchAugment(cfg_augment("plain"), ["A"] * 6)
    photo = BatchAugment(cfg_augment("photometric"), ["A"] * 6)
    x0, m0 = plain(img, mask, idx, torch.Generator().manual_seed(3))
    x1, m1 = photo(img, mask, idx, torch.Generator().manual_seed(3))
    x2, m2 = photo(img, mask, idx, torch.Generator().manual_seed(3))
    assert torch.equal(m0, m1)                           # same geometry, mask untouched by photometric
    assert torch.equal(x1, x2) and torch.equal(m1, m2)   # same generator -> same augmentation
    assert not torch.allclose(x0, x1)
    assert set(m1.unique().tolist()) <= {0.0, 1.0}


def test_fourier_changes_image_not_mask_and_pairs_other_sources() -> None:
    img, mask = batch()
    aug = cfg_augment("fourier")
    aug["fourier"]["prob"] = 1.0
    aug["geometric"].update(hflip_p=0.0, vflip_p=0.0, rotate_deg=0, scale=[1.0, 1.0])
    sources = ["A", "A", "A", "B", "B", "B"]
    pool = img.clone()
    pool[3:] = 255 - pool[3:]                            # B frames look very different
    fa = BatchAugment(aug, sources, pool)
    x, m = fa(img[:3], mask[:3], torch.arange(3), torch.Generator().manual_seed(0))
    assert torch.equal(m, mask[:3].float())
    assert not torch.allclose(x, BatchAugment(cfg_augment("plain"), sources)(
        img[:3], mask[:3], torch.arange(3), torch.Generator().manual_seed(0))[0], atol=1e-3)
    assert all(int(p) >= 3 for p in fa.partners[0]) and all(int(p) < 3 for p in fa.partners[1])
    with pytest.raises(ValueError, match="partner"):
        BatchAugment(aug, ["A"] * 6, pool)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")
def test_mps_matches_cpu() -> None:
    img, mask = batch()
    for setup in ("photometric", "fourier"):
        aug = cfg_augment(setup)
        aug["photometric"]["noise_p"] = 0.0             # noise comes from a device-specific generator
        sources = ["A", "A", "A", "B", "B", "B"]
        a = BatchAugment(aug, sources, img)
        xc, mc = a(img, mask, torch.arange(6), torch.Generator().manual_seed(1))
        xm, mm = a(img.to("mps"), mask.to("mps"), torch.arange(6), torch.Generator().manual_seed(1))
        assert (xm.cpu() - xc).abs().max() < 2e-3 * 4.4    # < 0.2% of the [0, 1] range after normalization
        assert (mm.cpu() != mc).float().mean() < 1e-3      # nearest-neighbour ties may round differently


def test_cached_batches_epoch_order() -> None:
    img, mask = batch(10)
    cb = CachedBatches(img, mask, 4, torch.device("cpu"), seed=0, train=True, augment=None)
    assert len(cb) == 2                                  # drop_last for training
    e1 = [b["index"].tolist() for b in cb.batches(1)]
    assert e1 == [b["index"].tolist() for b in cb.batches(1)] != [b["index"].tolist() for b in cb.batches(2)]
    val = CachedBatches(img, mask, 4, torch.device("cpu"))
    assert [b["index"].tolist() for b in val.batches()] == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]


@pytest.mark.slow
@pytest.mark.parametrize("setup", ["photometric", "fourier"])
def test_cached_resume_matches_uninterrupted_run(tmp_path: Path, setup: str) -> None:
    cfg = load_config(setup, overrides=["device=cpu", "model.encoder_weights=null", "train.batch_size=4",
                                        "train.max_epochs=2", "train.amp=false", f"paths.runs={tmp_path}"])
    img, mask = batch(12)
    vimg, vmask = batch(4)
    sources = ["A", "B"] * 6

    def data():
        aug = BatchAugment(cfg["augment"], sources, img)
        return {"train": CachedBatches(img, mask, 4, torch.device("cpu"), 0, train=True, augment=aug),
                "val": CachedBatches(vimg, vmask, 4, torch.device("cpu"))}

    straight, resumed = tmp_path / "straight", tmp_path / "resumed"
    assert train(cfg, straight, data(), keep_last=True) == "done"
    assert train(cfg, resumed, data(), stop_after=1) == "interrupted"
    assert train(cfg, resumed, data(), keep_last=True) == "done"
    a = torch.load(straight / "last.pt", weights_only=False)["model"]
    b = torch.load(resumed / "last.pt", weights_only=False)["model"]
    assert all(torch.equal(a[k], b[k]) for k in a)
    # Without keep_last a finished run keeps only best.pt, and best.pt is weights only.
    assert train(cfg, tmp_path / "plain_run", data()) == "done"
    assert not (tmp_path / "plain_run" / "last.pt").exists()
    w = torch.load(tmp_path / "plain_run" / "best.pt", weights_only=True)
    assert all(isinstance(v, torch.Tensor) for v in w.values())
