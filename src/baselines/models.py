"""Released PraNet and Polyp-PVT checkpoints, loaded from the official code.

The official repositories live in `third_party/` (git-ignored, cloned at the
commits listed in the README). Their code is used unchanged; this
module only works around three things that stop it from running here:

* Both repositories call their model package `lib`, so they are loaded under
  private module names (`_pranet_lib`, `_polyppvt_lib`) and never clash.
* Both constructors load ImageNet backbone weights from a hard-coded path
  (PraNet: an absolute path on the authors' machine; Polyp-PVT:
  `./pretrained_pth/pvt_v2_b2.pth`). The released checkpoints already contain
  every weight, backbone included, so the backbone load is skipped and the
  full checkpoint is loaded with `strict=True` (a missing or extra key fails).
* Nothing is moved to `.cuda()`; the caller picks the device. On MPS, one
  adaptive pooling in Polyp-PVT runs on the CPU (`CPUAdaptivePool`): same
  numbers, MPS just does not implement that size.

Importing Polyp-PVT's `pvtv2.py` re-registers timm's `pvt_v2_b*` model names
(its warnings are silenced); nothing in this project creates timm PVT models.

`BaselineNet.forward` returns the logits of the output the official test
scripts use: PraNet's `lateral_map_2` (`res2`) and Polyp-PVT's `P1 + P2`, at
the input size (352x352 for our processed images).

Differences from the official test scripts:
* the official scripts min-max normalise every probability map to [0, 1];
  we keep plain `sigmoid(logits)`, since min-max forces every image's peak
  to 1, which destroys calibration and makes an empty prediction impossible;
* we feed our processed 352x352 images (area-resized once) instead of a
  bilinear PIL resize of the original, and score at 352x352 instead of the
  original resolution.
"""

from __future__ import annotations

import importlib.util
import sys
import types
import warnings
from pathlib import Path
from unittest import mock

import torch
from torch import nn

REPO = Path(__file__).resolve().parents[2]
THIRD_PARTY = REPO / "third_party"

BASELINES = ("PraNet", "PolypPVT")
CHECKPOINTS = {
    "PraNet": THIRD_PARTY / "PraNet" / "snapshots" / "PraNet_Res2Net" / "PraNet-19.pth",
    "PolypPVT": THIRD_PARTY / "Polyp-PVT" / "model_pth" / "PolypPVT.pth",
}


def _load_module(name: str, path: Path) -> types.ModuleType:
    """Import one file under `name` (registered in sys.modules)."""
    if name in sys.modules:
        return sys.modules[name]
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; clone the official repo into third_party/ (see README.md)")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        with warnings.catch_warnings():  # old timm import paths, and pvtv2 re-registering timm's pvt_v2_b* names
            warnings.simplefilter("ignore", FutureWarning)
            warnings.filterwarnings("ignore", message="Overwriting pvt_v2", category=UserWarning)
            spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[name]
        raise
    return module


def _package(name: str, directory: Path) -> None:
    """An empty package `name` whose submodules are files in `directory`."""
    if name not in sys.modules:
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(directory)]
        sys.modules[name] = pkg


def _pranet() -> nn.Module:
    lib = THIRD_PARTY / "PraNet" / "lib"
    _package("_pranet_lib", lib)
    _load_module("_pranet_lib.Res2Net_v1b", lib / "Res2Net_v1b.py")
    mod = _load_module("_pranet_lib.PraNet_Res2Net", lib / "PraNet_Res2Net.py")  # relative import of Res2Net_v1b
    backbone = mod.res2net50_v1b_26w_4s
    with mock.patch.object(mod, "res2net50_v1b_26w_4s", lambda pretrained=False, **kw: backbone(False, **kw)):
        return mod.PraNet()


def _polyppvt() -> nn.Module:
    lib = THIRD_PARTY / "Polyp-PVT" / "lib"
    _package("_polyppvt_lib", lib)
    pvtv2 = _load_module("_polyppvt_lib.pvtv2", lib / "pvtv2.py")
    # pvt.py does `from lib.pvtv2 import pvt_v2_b2`: point `lib` at our copy only while it is imported.
    saved = {k: sys.modules.get(k) for k in ("lib", "lib.pvtv2")}
    sys.modules["lib"], sys.modules["lib.pvtv2"] = sys.modules["_polyppvt_lib"], pvtv2
    try:
        mod = _load_module("_polyppvt_lib.pvt", lib / "pvt.py")
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    with mock.patch.object(mod.torch, "load", lambda *a, **kw: {}):  # skip ./pretrained_pth/pvt_v2_b2.pth
        return mod.PolypPVT()


class CPUAdaptivePool(nn.Module):
    """`AdaptiveAvgPool2d` that runs on the CPU when the input is on MPS.

    Polyp-PVT's SAM pools a 44x44 map to 6x6; MPS implements adaptive pooling
    only when the input size is divisible by the output size. The CPU result
    is the same computation; the tensor is tiny (batch x 16 x 44 x 44).
    """

    def __init__(self, pool: nn.AdaptiveAvgPool2d) -> None:
        super().__init__()
        self.pool = pool

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.device.type != "mps":
            return self.pool(x)
        return self.pool(x.cpu()).to(x.device)


class BaselineNet(nn.Module):
    """A released baseline that returns the logits of its official output."""

    def __init__(self, name: str) -> None:
        super().__init__()
        if name not in BASELINES:
            raise ValueError(f"unknown baseline {name!r}; choose from {BASELINES}")
        self.name = name
        self.net = _pranet() if name == "PraNet" else _polyppvt()
        if name == "PolypPVT":  # no parameters inside, so checkpoint keys are unchanged
            self.net.SAM.priors = CPUAdaptivePool(self.net.SAM.priors)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        logits = out[3] if self.name == "PraNet" else out[0] + out[1]
        if logits.shape[-2:] != x.shape[-2:]:  # both already upsample to the input size at 352x352
            logits = nn.functional.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return logits


def load_baseline(name: str, device: torch.device, checkpoint: Path | None = None) -> BaselineNet:
    """Build `name`, load its released checkpoint (strict), eval mode, on `device`."""
    model = BaselineNet(name)
    state = torch.load(checkpoint or CHECKPOINTS[name], map_location="cpu", weights_only=True)
    model.net.load_state_dict(state, strict=True)
    return model.to(device).eval()
