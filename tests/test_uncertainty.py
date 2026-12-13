"""TTA inversion, raw vs. ts, averaging rule, entropy, image-level score."""

import math

import numpy as np
import pytest
import torch
from torch import nn

from src.models.unet import build_unet
from src.uncertainty.methods import (Member, binary_entropy, dilate, forward_passes,
                                     image_uncertainty, predict)
from src.uncertainty.tta import SCALES, TTA_VIEWS, apply_view, invert_view

SIZE = (352, 352)


def smooth_field(seed: int = 0) -> torch.Tensor:
    """Low-frequency logits (a few slow sinusoids), (2, 1, 352, 352)."""
    g = torch.Generator().manual_seed(seed)
    yy, xx = torch.meshgrid(torch.linspace(0, 1, 352), torch.linspace(0, 1, 352), indexing="ij")
    out = torch.zeros(2, 1, 352, 352)
    for b in range(2):
        for _ in range(4):
            fy, fx, ph = (torch.rand(3, generator=g) * torch.tensor([3.0, 3.0, 6.28])).tolist()
            out[b, 0] += 3 * torch.sin(2 * math.pi * (fy * yy + fx * xx) + ph)
    return out


# ------------------------------------------------------------ TTA

@pytest.mark.parametrize("view", ["identity", "hflip", "vflip", "hvflip"])
def test_flip_inverse_is_exact(view: str) -> None:
    z = torch.randn(2, 1, 352, 352)
    assert torch.equal(invert_view(apply_view(z, view), view, SIZE), z)


@pytest.mark.parametrize("view", list(SCALES))
def test_scale_inverse_within_tolerance(view: str) -> None:
    z = smooth_field()
    scaled = apply_view(z, view)
    assert scaled.shape[-1] == round(352 * SCALES[view])  # 264 or 440
    back = invert_view(scaled, view, SIZE)
    assert back.shape == z.shape
    inner = (..., slice(4, -4), slice(4, -4))  # the outermost pixels interpolate towards the edge
    assert (back - z)[inner].abs().max() < 0.05 * z.abs().max()
    assert (back - z).abs().mean() < 0.01 * z.abs().max()


def test_views_are_the_six_in_claude_md() -> None:
    assert TTA_VIEWS == ("identity", "hflip", "vflip", "hvflip", "scale0.75", "scale1.25")


class PixelModel(nn.Module):
    """A per-pixel model (1x1 conv): exactly flip-equivariant, so every flip view
    must give the identity view's logits after inversion."""

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.conv = nn.Conv2d(3, 1, 1)
        self.calls = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return self.conv(x)


def test_tta_passes_land_on_the_original_grid() -> None:
    model = PixelModel()
    x = torch.nn.functional.interpolate(torch.randn(1, 3, 44, 44), size=SIZE, mode="bilinear")  # smooth
    with torch.no_grad():
        ref = model(x)
        passes = [lg for lg, _ in forward_passes("tta", [Member(model, 1.0)], x)]
    assert len(passes) == 6
    for view, lg in zip(TTA_VIEWS, passes):
        assert lg.shape == ref.shape
        if view in SCALES:
            assert (lg - ref)[..., 4:-4, 4:-4].abs().max() < 0.05 * ref.abs().max()
        else:
            assert torch.allclose(lg, ref, atol=1e-6), view


def test_unet_runs_on_tta_sizes() -> None:
    model = build_unet(encoder_weights=None).eval()
    x = torch.randn(1, 3, 352, 352)
    with torch.no_grad():
        for view in TTA_VIEWS:
            assert invert_view(model(apply_view(x, view)), view, SIZE).shape == (1, 1, 352, 352)


# ------------------------------------------------------------ raw vs ts, averaging


@pytest.mark.parametrize("method", ["single", "mc_dropout", "tta"])
def test_raw_and_ts_differ_only_by_temperature(method: str) -> None:
    torch.manual_seed(0)
    model = build_unet(encoder_weights=None).eval()
    x = torch.randn(1, 3, 96, 96)
    t = 1.7
    with torch.no_grad():
        torch.manual_seed(5)
        logits = [lg.float() for lg, _ in forward_passes(method, [Member(model, t)], x, mc_passes=4)]
        torch.manual_seed(5)  # the same dropout masks for mc_dropout
        out = predict(method, [Member(model, t)], x, mc_passes=4)
    raw = torch.stack([torch.sigmoid(lg) for lg in logits]).mean(0)
    ts = torch.stack([torch.sigmoid(lg / t) for lg in logits]).mean(0)
    assert torch.allclose(out["raw"], raw, atol=1e-6)
    assert torch.allclose(out["ts"], ts, atol=1e-6)
    # T = 1 makes them identical.
    with torch.no_grad():
        torch.manual_seed(5)
        same = predict(method, [Member(model, 1.0)], x, mc_passes=4)
    assert torch.equal(same["raw"], same["ts"])


def test_each_pass_runs_once_for_both_variants() -> None:
    model = PixelModel()
    x = torch.randn(1, 3, 32, 32)
    predict("tta", [Member(model, 2.0)], x)
    assert model.calls == 6
    model.calls = 0
    predict("mc_dropout", [Member(model, 2.0)], x, mc_passes=20)
    assert model.calls == 20


def test_mc_dropout_passes_differ_and_batchnorm_frozen() -> None:
    torch.manual_seed(0)
    model = build_unet(encoder_weights=None).eval()
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        passes = [lg for lg, _ in forward_passes("mc_dropout", [Member(model, 1.0)], x, mc_passes=3)]
    assert not torch.allclose(passes[0], passes[1])
    assert not model.training  # back in eval mode afterwards
    bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    assert all(not b.training for b in bns)


def test_ensemble_uses_each_members_temperature() -> None:
    a, b = PixelModel(), PixelModel()
    torch.manual_seed(3)
    b.conv = nn.Conv2d(3, 1, 1)
    x = torch.randn(1, 3, 16, 16)
    out = predict("ensemble", [Member(a, 2.0), Member(b, 0.5)], x)
    with torch.no_grad():
        ts = (torch.sigmoid(a(x) / 2.0) + torch.sigmoid(b(x) / 0.5)) / 2
        raw = (torch.sigmoid(a(x)) + torch.sigmoid(b(x))) / 2
    assert torch.allclose(out["ts"], ts, atol=1e-6) and torch.allclose(out["raw"], raw, atol=1e-6)
    with pytest.raises(ValueError):
        predict("ensemble", [Member(a, 1.0)], x)


# ------------------------------------------------------------ entropy and image score


def test_binary_entropy_bits() -> None:
    h = binary_entropy(torch.tensor([0.5, 0.0, 1.0, 0.1]))
    assert h[0] == pytest.approx(1.0)
    assert h[1] < 1e-4 and h[2] < 1e-4
    assert h[3] == pytest.approx(-(0.1 * math.log2(0.1) + 0.9 * math.log2(0.9)), rel=1e-5)


def test_single_pixel_dilates_to_149_pixels() -> None:
    m = torch.zeros(1, 1, 41, 41, dtype=torch.bool)
    m[0, 0, 20, 20] = True
    region = dilate(m)
    assert int(region.sum()) == 149  # integer points with dy^2 + dx^2 <= 49
    assert region[0, 0, 20, 27] and region[0, 0, 13, 20]       # distance 7: inside
    assert not region[0, 0, 15, 15] and not region[0, 0, 20, 28]  # sqrt(50), 8: outside


def test_dilation_is_distance_at_most_7_brute_force() -> None:
    rng = np.random.default_rng(0)
    m = rng.random((2, 1, 40, 40)) > 0.99
    m[0, 0, 0, 0] = True  # touches the border: outside the image is background
    ours = dilate(torch.from_numpy(m)).numpy()
    yy, xx = np.mgrid[:40, :40]
    for b in range(2):
        pts = np.argwhere(m[b, 0])
        d2 = ((yy[..., None] - pts[:, 0]) ** 2 + (xx[..., None] - pts[:, 1]) ** 2).min(-1)
        assert (ours[b, 0] == (d2 <= 49)).all()
    assert not dilate(torch.zeros(1, 1, 8, 8, dtype=torch.bool)).any()  # empty stays empty


def test_image_uncertainty_region_and_empty_rule() -> None:
    prob = torch.full((2, 1, 64, 64), 0.1)
    prob[0, 0, 30:34, 30:34] = 0.9       # image 0: a small predicted polyp
    entropy = binary_entropy(prob)
    entropy[0, 0, 0, 0] = 1.0            # far away: outside the dilated region, must not count
    entropy[1, 0, 0, 0] = 1.0            # image 1 has an empty prediction: whole image counts
    score = image_uncertainty(prob, entropy)
    region = dilate(prob[:1] >= 0.5)[0, 0]
    assert not region[0, 0]
    assert score[0].item() == pytest.approx(entropy[0, 0][region].mean().item(), rel=1e-6)
    assert score[1].item() == pytest.approx(entropy[1, 0].mean().item(), rel=1e-6)


# ------------------------------------------------------------ secondary "peak" score

def test_peak_score_equals_primary_for_non_empty_predictions() -> None:
    from src.uncertainty.methods import image_uncertainty, image_uncertainty_peak
    g = torch.Generator().manual_seed(0)
    prob = torch.rand(3, 1, 40, 40, generator=g) * 0.4
    prob[:, :, 10:15, 10:15] = 0.9                          # every image has a predicted region
    assert torch.allclose(image_uncertainty_peak(prob), image_uncertainty(prob))


def test_peak_score_for_an_empty_prediction() -> None:
    from src.uncertainty.methods import binary_entropy, image_uncertainty, image_uncertainty_peak
    prob = torch.full((2, 1, 64, 64), 0.01)
    prob[0, 0, 30, 20] = 0.45                               # unsure about one spot, nothing >= 0.5
    prob[0, 0, 31, 20] = 0.40
    peak, primary = image_uncertainty_peak(prob), image_uncertainty(prob)
    h = binary_entropy(prob[0, 0])
    yy, xx = torch.meshgrid(torch.arange(64), torch.arange(64), indexing="ij")
    disk = ((yy - 30) ** 2 + (xx - 20) ** 2) <= 49
    assert int(disk.sum()) == 149
    assert torch.isclose(peak[0], h[disk].mean())           # mean entropy over the 149-pixel disk at the peak
    assert peak[0] > primary[0]                             # the whole-image fallback hid the doubt
    assert torch.isclose(peak[1], primary[1])               # a flat, confident background stays low either way


def test_peak_score_ties_and_border() -> None:
    """Two tied maxima: the first in row-major order is used; its disk is clipped
    at the image corner. The two disks have different entropy, so a wrong pick fails."""
    from src.uncertainty.methods import binary_entropy, image_uncertainty_peak
    prob = torch.full((1, 1, 32, 32), 0.02)
    prob[0, 0, 20:32, 20:32] = 0.3                           # unsure area around the second peak
    prob[0, 0, 0, 0] = prob[0, 0, 25, 25] = 0.45             # tied maxima; (0, 0) comes first
    yy, xx = torch.meshgrid(torch.arange(32), torch.arange(32), indexing="ij")
    h = binary_entropy(prob[0, 0])
    first = (yy ** 2 + xx ** 2) <= 49                         # 40 pixels: the disk clipped at the corner
    second = ((yy - 25) ** 2 + (xx - 25) ** 2) <= 49
    assert not torch.isclose(h[first].mean(), h[second].mean())
    assert torch.isclose(image_uncertainty_peak(prob)[0], h[first].mean())
