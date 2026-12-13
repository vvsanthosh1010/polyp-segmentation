"""Pick the compute device: CUDA > MPS > CPU, never hard-coded."""

from __future__ import annotations

import torch


def get_device(requested: str = "auto") -> torch.device:
    """Return the device to run on.

    Args:
        requested: "auto" picks cuda > mps > cpu. "cuda", "mps" or "cpu" forces
            that device and raises if it is not available, so a misconfigured
            machine fails loudly instead of silently training on the CPU.
    """
    requested = requested.lower()
    if requested == "auto":
        if torch.cuda.is_available():
            requested = "cuda"
        elif torch.backends.mps.is_available():
            requested = "mps"
        else:
            requested = "cpu"
    elif requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device 'cuda' requested but CUDA is not available")
    elif requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("device 'mps' requested but MPS is not available")
    elif requested not in {"cuda", "mps", "cpu"}:
        raise ValueError(f"unknown device {requested!r}; use auto, cuda, mps or cpu")

    # PYTORCH_ENABLE_MPS_FALLBACK is not needed: training runs every op on MPS.
    # Leaving it unset makes a missing op fail loudly
    # instead of silently running on the CPU.
    return torch.device(requested)


def amp_enabled(device: torch.device, wanted: bool, on_mps: bool = False) -> bool:
    """Mixed precision on CUDA when `wanted`;
    on MPS only when `on_mps` is also set (`train.amp_mps`, off by default)."""
    return wanted and (device.type == "cuda" or (device.type == "mps" and on_mps))
