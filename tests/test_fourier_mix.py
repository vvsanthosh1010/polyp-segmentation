"""Fourier amplitude mixing and cross-source pairing."""

from pathlib import Path

import numpy as np
import pytest
import torch

from src.data.fourier_mix import (FourierMix, different_source, fourier_mix_uint8, mix_amplitude,
                                  window_bounds)
from src.utils import load_config

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"
needs_data = pytest.mark.skipif(not (PROCESSED / "metadata.csv").exists(), reason="needs data/processed")


def pair(seed: int = 0, size: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    x = (torch.rand(3, size, size, generator=g) * 200 + 20).to(torch.uint8)
    y = (torch.rand(3, size, size, generator=g) * 80 + 150).to(torch.uint8)  # brighter "other centre"
    return x, y


def test_window_size_matches_claude_md() -> None:
    r0, r1, c0, c1 = window_bounds(352, 352, 0.05)
    assert (r1 - r0, c1 - c0) == (34, 34) and (r0, c0) == (176 - 17, 176 - 17)  # side 2*floor(17.6)


def test_shape_and_dtype_unchanged() -> None:
    x, y = pair(size=352)
    out = fourier_mix_uint8(x, y, 0.7, 0.05)
    assert out.shape == x.shape and out.dtype == torch.uint8


def test_lambda_zero_returns_original() -> None:
    x, y = pair()
    assert torch.allclose(mix_amplitude(x.float(), y.float(), 0.0, 0.1), x.double(), atol=1e-9)
    assert torch.equal(fourier_mix_uint8(x, y, 0.0, 0.1), x)


@pytest.mark.parametrize("lam", [0.3, 1.0])
def test_output_phase_equals_input_phase(lam: float) -> None:
    x, y = pair(1)
    out = mix_amplitude(x.float(), y.float(), lam, 0.1)
    f_in, f_out = torch.fft.fft2(x.double()), torch.fft.fft2(out)
    keep = f_in.abs() > 1e-6 * f_in.abs().max()
    dphi = torch.angle(f_out * f_in.conj())[keep]  # phase difference, wrapped to (-pi, pi]
    assert dphi.abs().max() < 1e-8


def test_amplitude_changes_only_inside_window() -> None:
    x, y = pair(2)
    out = mix_amplitude(x.float(), y.float(), 1.0, 0.1)
    a_in = torch.fft.fftshift(torch.fft.fft2(x.double()), dim=(-2, -1)).abs()
    a_oth = torch.fft.fftshift(torch.fft.fft2(y.double()), dim=(-2, -1)).abs()
    a_out = torch.fft.fftshift(torch.fft.fft2(out), dim=(-2, -1)).abs()
    r0, r1, c0, c1 = window_bounds(64, 64, 0.1)
    outside = torch.ones(64, 64, dtype=torch.bool)
    outside[r0:r1 + 1, c0:c1 + 1] = False  # +1: the mirror of the unpaired row/col (see module docstring)
    assert torch.allclose(a_out[:, outside], a_in[:, outside], rtol=1e-9, atol=1e-6)
    inner = (slice(None), slice(r0 + 1, r1), slice(c0 + 1, c1))  # symmetric interior of the window
    assert torch.allclose(a_out[inner], a_oth[inner], rtol=1e-9, atol=1e-6)
    # lam = 1 takes the partner's DC term: each channel's mean becomes the partner's.
    assert torch.allclose(out.mean((1, 2)), y.double().mean((1, 2)), atol=1e-9)


def test_different_source_rules() -> None:
    assert different_source("Kvasir", "ClinicDB") and different_source("C1", "C3")
    assert not different_source("C4", "C4")
    for c in ("C2", "C5", "C2orC5"):
        assert not different_source("C2orC5", c) and not different_source(c, "C2orC5")
    assert different_source("C2orC5", "C1") and different_source("C6", "C2orC5")


def test_partners_never_share_a_source(tmp_path: Path) -> None:
    sources = ["C1", "C1", "C2", "C2orC5", "C3", "C5", "C2orC5"]
    fm = FourierMix([f"i{i}" for i in range(len(sources))], sources, tmp_path)
    for s, pool in fm.partners.items():
        assert len(pool) and all(different_source(s, sources[j]) for j in pool)
    assert sorted(sources[j] for j in fm.partners["C2orC5"]) == ["C1", "C1", "C3"]


def test_single_source_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="partner"):
        FourierMix(["a", "b"], ["Kvasir", "Kvasir"], tmp_path)


def test_prob_zero_is_identity(tmp_path: Path) -> None:
    x, _ = pair()
    fm = FourierMix(["a", "b"], ["Kvasir", "ClinicDB"], tmp_path, prob=0.0)
    assert fm(x, "Kvasir") is x


@needs_data
def test_dataset_mask_unchanged_and_pool_is_train_only() -> None:
    from src.data.dataset import build_dataset
    cfg = load_config("fourier", overrides=[
        "augment.fourier.prob=1.0", "augment.geometric.hflip_p=0", "augment.geometric.vflip_p=0",
        "augment.geometric.rotate_deg=0", "augment.geometric.scale=[1.0,1.0]"])
    cfg["split"] = "pranet"
    ds = build_dataset(cfg, "train")
    assert ds.style_mix is not None and ds.style_mix.ids == ds.ids  # partners from the training set
    assert {ds.sources[j] for j in ds.style_mix.partners["Kvasir"]} == {"ClinicDB"}
    assert build_dataset(cfg, "val").style_mix is None
    torch.manual_seed(0)
    for i in (0, 5, 900):
        _, raw_mask = ds.load_raw(i)
        item = ds[i]
        assert torch.equal(item["mask"], raw_mask.float())
        assert item["image"].shape == (3, 352, 352) and item["image"].dtype == torch.float32


@needs_data
def test_loco_c1_pool_respects_ambiguous_centre() -> None:
    from src.data.dataset import build_dataset
    cfg = load_config("fourier")
    cfg["split"] = "loco_C1"
    ds = build_dataset(cfg, "train")
    partner_sources = {ds.sources[j] for j in ds.style_mix.partners["C2orC5"]}
    assert partner_sources == {"C3", "C4", "C6"}
    assert "C1" not in set(ds.sources)  # held-out centre never in the pool
    assert np.isin(["C2orC5", "C2"], list(ds.style_mix.partners)).all()
