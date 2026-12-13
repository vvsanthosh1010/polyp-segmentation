"""Decoder dropout, and MC-dropout mode (dropout on, BatchNorm frozen)."""

import pytest
import torch
from torch import nn

from src.models.unet import build_unet, dropout_layers, enable_mc_dropout


@pytest.fixture(scope="module")
def model() -> nn.Module:
    torch.manual_seed(0)
    return build_unet(encoder_weights=None, decoder_dropout=0.2)


@pytest.fixture(scope="module")
def x() -> torch.Tensor:
    torch.manual_seed(1)
    return torch.randn(2, 3, 352, 352)


def test_one_dropout2d_per_decoder_block(model: nn.Module) -> None:
    drops = dropout_layers(model)
    assert len(drops) == len(model.decoder.blocks) == 5
    assert all(isinstance(d, nn.Dropout2d) and d.p == 0.2 for d in drops)
    assert not dropout_layers(model.encoder)


def test_output_shape_is_logits(model: nn.Module, x: torch.Tensor) -> None:
    model.eval()
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, 1, 352, 352)
    assert out.min() < 0 < out.max()  # raw logits, no sigmoid


def test_eval_passes_match(model: nn.Module, x: torch.Tensor) -> None:
    model.eval()
    with torch.no_grad():
        assert torch.equal(model(x), model(x))


def test_mc_dropout_passes_differ(model: nn.Module, x: torch.Tensor) -> None:
    enable_mc_dropout(model)
    with torch.no_grad():
        a, b = model(x), model(x)
    assert not torch.allclose(a, b)
    model.eval()


def test_mc_dropout_keeps_batchnorm_in_eval(model: nn.Module, x: torch.Tensor) -> None:
    enable_mc_dropout(model)
    bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    assert bns and all(not m.training for m in bns)
    assert all(m.training for m in dropout_layers(model))
    before = [m.running_mean.clone() for m in bns]
    with torch.no_grad():
        model(x)
    assert all(torch.equal(b, m.running_mean) for b, m in zip(before, bns))  # stats not updated
    model.eval()
    assert not any(m.training for m in dropout_layers(model))


def test_train_mode_updates_batchnorm(model: nn.Module, x: torch.Tensor) -> None:
    """Contrast: plain train() would also update BatchNorm, which MC dropout must avoid."""
    m = build_unet(encoder_weights=None).train()
    bn = next(mod for mod in m.modules() if isinstance(mod, nn.BatchNorm2d))
    before = bn.running_mean.clone()
    with torch.no_grad():
        m(x)
    assert not torch.equal(before, bn.running_mean)


def test_imagenet_encoder_loads_unchanged() -> None:
    """Encoder parameter names are untouched, so smp's pretrained weights still fit."""
    import segmentation_models_pytorch as smp
    plain = smp.Unet("resnet34", encoder_weights=None, classes=1)
    ours = build_unet(encoder_weights=None)
    assert plain.encoder.state_dict().keys() == ours.encoder.state_dict().keys()
