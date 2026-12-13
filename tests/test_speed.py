"""The speed protocol calls forward warm-up + iters times on a batch-1 input."""

import pytest
import torch

from src.eval.speed import measure_speed


def test_counts_calls_and_batch_one() -> None:
    shapes = []
    r = measure_speed(lambda x: shapes.append(tuple(x.shape)), torch.device("cpu"),
                      input_shape=(3, 16, 16), warmup=5, iters=7)
    assert len(shapes) == 12 and set(shapes) == {(1, 3, 16, 16)}
    assert r.iters == 7 and r.images_per_s > 0
    assert r.ms_per_image == pytest.approx(1000 / r.images_per_s)


def test_runs_without_gradients() -> None:
    conv = torch.nn.Conv2d(3, 1, 3)
    seen = []
    measure_speed(lambda x: seen.append(conv(x).requires_grad), torch.device("cpu"), (3, 8, 8), 1, 2)
    assert seen == [False, False, False]


def test_rejects_bad_counts() -> None:
    with pytest.raises(ValueError):
        measure_speed(lambda x: None, torch.device("cpu"), (3, 8, 8), warmup=0, iters=0)
