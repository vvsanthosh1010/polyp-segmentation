"""U-Net (ResNet-34 encoder) with Dropout2d inside the decoder blocks.

Where the dropout goes: smp 0.6.0's `UnetDecoderBlock` does upsample ->
concat skip -> conv1 (Conv-BN-ReLU) -> conv2 (Conv-BN-ReLU). We replace each
block's `conv2` with `Sequential(conv2, Dropout2d(p))`, so every one of the 5
decoder blocks drops whole feature channels of its output. Dropout2d (not
plain Dropout) because neighbouring pixels in a feature map are strongly
correlated; dropping single pixels would barely change the output.

The encoder has no dropout, and its ImageNet weights load unchanged (the
renamed decoder layers are new anyway).

MC dropout at test time: dropout ON,
BatchNorm in eval mode, so only the dropout masks are random. Use
`enable_mc_dropout(model)`; `model.eval()` turns dropout off again.
"""

from __future__ import annotations

from typing import Any

import segmentation_models_pytorch as smp
from torch import nn
from torch.nn.modules.dropout import _DropoutNd


def build_unet(
    encoder: str = "resnet34",
    encoder_weights: str | None = "imagenet",
    decoder_dropout: float = 0.2,
) -> smp.Unet:
    """smp U-Net with 1 output channel (logits) and decoder Dropout2d."""
    model = smp.Unet(encoder_name=encoder, encoder_weights=encoder_weights, classes=1, activation=None)
    blocks = model.decoder.blocks
    for block in blocks:
        if not hasattr(block, "conv2"):
            raise RuntimeError("unexpected smp decoder layout; check the smp version (expected 0.6.x)")
        block.conv2 = nn.Sequential(block.conv2, nn.Dropout2d(p=decoder_dropout))
    return model


def build_from_config(cfg: dict[str, Any], pretrained: bool = True) -> smp.Unet:
    """Build from the `model:` section of a loaded config."""
    m = cfg["model"]
    return build_unet(m["encoder"], m["encoder_weights"] if pretrained else None, m["decoder_dropout"])


def dropout_layers(model: nn.Module) -> list[_DropoutNd]:
    return [m for m in model.modules() if isinstance(m, _DropoutNd)]


def enable_mc_dropout(model: nn.Module) -> nn.Module:
    """Eval mode everywhere (BatchNorm uses running stats), then dropout layers back to train mode."""
    model.eval()
    for m in dropout_layers(model):
        m.train()
    return model
