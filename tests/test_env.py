"""Smoke test: the pinned environment imports and builds a model."""

import torch
import segmentation_models_pytorch as smp


def test_core_imports() -> None:
    """The heavy dependencies import and report a version."""
    assert torch.__version__
    assert smp.__version__


def test_unet_forward_cpu() -> None:
    """A ResNet-34 U-Net (no pretrained weights, so no download) runs at 352x352."""
    model = smp.Unet(encoder_name="resnet34", encoder_weights=None, classes=1).eval()
    with torch.no_grad():
        out = model(torch.zeros(1, 3, 352, 352))
    assert out.shape == (1, 1, 352, 352)
