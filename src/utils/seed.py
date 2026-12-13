"""Seeding and RNG-state capture, so runs are reproducible and resumable."""

from __future__ import annotations

import os
import random
from typing import Any

import numpy as np
import torch


def seed_everything(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy and PyTorch (CPU, CUDA, MPS).

    Args:
        seed: the run's seed (0..4 in the experiment grid).
        deterministic: also ask PyTorch for deterministic kernels. Slower, and
            some CUDA ops have no deterministic version (then PyTorch only
            warns, because warn_only=True). Off by default: across different
            GPUs bit-exact results are impossible anyway; seeding still fixes
            the data order, augmentations and initialization.

    DataLoader workers need no extra handling: PyTorch seeds `random`, NumPy
    and torch inside each worker from the main process's torch RNG.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds CUDA and MPS generators
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def get_rng_states() -> dict[str, Any]:
    """Snapshot every RNG, for `last.pt` (resumable training)."""
    states: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        states["cuda"] = torch.cuda.get_rng_state_all()
    if torch.backends.mps.is_available():
        states["mps"] = torch.mps.get_rng_state()
    return states


def set_rng_states(states: dict[str, Any]) -> None:
    """Restore a snapshot from `get_rng_states`.

    Device states are restored only if the device exists here, so a checkpoint
    made on CUDA can still resume on another machine (its GPU stream then
    simply starts from the current seed).
    """
    random.setstate(states["python"])
    np.random.set_state(states["numpy"])
    torch.set_rng_state(states["torch"])
    if "cuda" in states and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(states["cuda"])
    if "mps" in states and torch.backends.mps.is_available():
        torch.mps.set_rng_state(states["mps"])
