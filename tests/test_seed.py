"""Seeding makes random ops repeatable; RNG snapshots restore exactly."""

import random

import numpy as np
import pytest
import torch

from src.utils.device import amp_enabled, get_device
from src.utils.seed import get_rng_states, seed_everything, set_rng_states


def _draw() -> tuple[float, np.ndarray, torch.Tensor]:
    return random.random(), np.random.rand(5), torch.rand(5)


def test_same_seed_same_numbers() -> None:
    seed_everything(0)
    a = _draw()
    seed_everything(0)
    b = _draw()
    assert a[0] == b[0]
    np.testing.assert_array_equal(a[1], b[1])
    assert torch.equal(a[2], b[2])


def test_different_seed_different_numbers() -> None:
    seed_everything(0)
    a = _draw()
    seed_everything(1)
    b = _draw()
    assert not torch.equal(a[2], b[2])


def test_seeded_dropout_and_init_repeat() -> None:
    """The random ops training actually uses: weight init and dropout."""
    def run() -> torch.Tensor:
        seed_everything(3)
        layer = torch.nn.Conv2d(3, 4, 3)
        return torch.nn.functional.dropout2d(layer(torch.ones(1, 3, 8, 8)), p=0.2, training=True)
    assert torch.equal(run(), run())


def test_rng_snapshot_restores_stream() -> None:
    """Resuming from last.pt must continue the same random stream."""
    seed_everything(0)
    _draw()
    snapshot = get_rng_states()
    expected = _draw()
    _draw()  # move the streams on
    set_rng_states(snapshot)
    got = _draw()
    assert expected[0] == got[0]
    np.testing.assert_array_equal(expected[1], got[1])
    assert torch.equal(expected[2], got[2])


def test_get_device() -> None:
    assert get_device("cpu") == torch.device("cpu")
    assert get_device("auto").type in {"cuda", "mps", "cpu"}
    with pytest.raises(ValueError):
        get_device("tpu")
    assert not amp_enabled(torch.device("cpu"), True)
    assert not amp_enabled(torch.device("mps"), True)
    assert amp_enabled(torch.device("cuda"), True)


def test_mps_seeding_repeats() -> None:
    if not torch.backends.mps.is_available():
        pytest.skip("no MPS on this machine")
    seed_everything(0)
    a = torch.rand(5, device="mps").cpu()
    seed_everything(0)
    b = torch.rand(5, device="mps").cpu()
    assert torch.equal(a, b)
