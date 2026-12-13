"""Adapters for the released PraNet and Polyp-PVT checkpoints.

Tests that need the official code or checkpoints in third_party/ are skipped
when it is missing (it is git-ignored; see README.md for how to get it).
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

from src.baselines.models import BASELINES, CHECKPOINTS, THIRD_PARTY, BaselineNet, CPUAdaptivePool, load_baseline

HAVE_CODE = (THIRD_PARTY / "PraNet" / "lib").exists() and (THIRD_PARTY / "Polyp-PVT" / "lib").exists()
needs_code = pytest.mark.skipif(not HAVE_CODE, reason="official code not in third_party/")


def test_cpu_adaptive_pool_matches_plain_pool():
    torch.manual_seed(0)
    x = torch.randn(2, 16, 44, 44)
    pool = nn.AdaptiveAvgPool2d(6)
    assert torch.equal(CPUAdaptivePool(pool)(x), pool(x))
    if torch.backends.mps.is_available():  # 44 is not divisible by 6: plain MPS pooling would raise
        y = CPUAdaptivePool(pool)(x.to("mps"))
        assert y.device.type == "mps" and torch.allclose(y.cpu(), pool(x), atol=1e-6)


def test_unknown_baseline_rejected():
    with pytest.raises(ValueError):
        BaselineNet("UNet++")


@needs_code
@pytest.mark.parametrize("name", BASELINES)
def test_build_skips_backbone_download_and_returns_input_size_logits(name, monkeypatch):
    calls = []
    real_load = torch.load
    monkeypatch.setattr(torch, "load", lambda *a, **kw: calls.append(a) or real_load(*a, **kw))
    model = BaselineNet(name).eval()
    assert all(not str(a[0]).endswith(("res2net50_v1b_26w_4s-3cf99910.pth", "pvt_v2_b2.pth"))
               for a in calls if a), calls
    with torch.no_grad():
        y = model(torch.randn(1, 3, 352, 352))
    assert y.shape == (1, 1, 352, 352) and torch.isfinite(y).all()


@needs_code
@pytest.mark.parametrize("name", BASELINES)
def test_checkpoint_loads_strictly(name):
    if not CHECKPOINTS[name].exists():
        pytest.skip(f"{CHECKPOINTS[name]} missing")
    model = load_baseline(name, torch.device("cpu"))
    assert not model.training
    keys = set(torch.load(CHECKPOINTS[name], map_location="cpu", weights_only=True))
    assert keys == set(model.net.state_dict())  # every weight, backbone included, comes from the checkpoint


@needs_code
def test_official_output_is_used():
    """PraNet: last of its 4 maps (res2). Polyp-PVT: P1 + P2."""
    torch.manual_seed(0)
    x = torch.randn(1, 3, 352, 352)
    for name in BASELINES:
        m = BaselineNet(name).eval()
        with torch.no_grad():
            out = m.net(x)
            want = out[3] if name == "PraNet" else out[0] + out[1]
            assert torch.allclose(m(x), want)
