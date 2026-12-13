"""Pixel ECE and reliability-diagram data."""

import numpy as np
import pytest

from src.eval.calibration import CalibrationAccumulator, pixel_ece


def test_perfectly_calibrated_is_near_zero() -> None:
    """Labels drawn as Bernoulli(p): observed frequency matches p in every bin."""
    rng = np.random.default_rng(0)
    probs, gts = [], []
    for _ in range(20):
        p = rng.random((64, 64))
        probs.append(p)
        gts.append(rng.random((64, 64)) < p)
    assert pixel_ece(probs, gts) < 0.01


def test_confident_and_correct_is_zero() -> None:
    gt = np.zeros((8, 8), dtype=bool)
    gt[:4] = True
    assert pixel_ece([gt.astype(float)], [gt]) == pytest.approx(0.0)


def test_overconfident_by_hand() -> None:
    # Every pixel p = 0.9 but only half are foreground: one bin, gap 0.4.
    p = np.full((10, 10), 0.9)
    gt = np.zeros((10, 10), dtype=bool)
    gt[:5] = True
    assert pixel_ece([p], [gt]) == pytest.approx(0.4)


def test_two_bins_weighted_by_count() -> None:
    # 75 pixels at p=0.1 with 0 foreground (gap 0.1), 25 at p=0.7 all foreground (gap 0.3).
    p = np.concatenate([np.full(75, 0.1), np.full(25, 0.7)])
    gt = np.concatenate([np.zeros(75, bool), np.ones(25, bool)])
    assert pixel_ece([p], [gt]) == pytest.approx(0.75 * 0.1 + 0.25 * 0.3)


def test_pooling_equals_one_big_image() -> None:
    rng = np.random.default_rng(1)
    p = rng.random((4, 32, 32)) ** 2
    g = rng.random((4, 32, 32)) < 0.3
    pooled = pixel_ece(list(p), list(g))
    assert pooled == pytest.approx(pixel_ece([p.ravel()], [g.ravel()]))


def test_bin_edges_and_p_equal_one() -> None:
    acc = CalibrationAccumulator(15)
    idx = acc.bin_index(np.array([0.0, 1 / 15 - 1e-9, 1 / 15, 0.999, 1.0]))
    assert idx.tolist() == [0, 0, 1, 14, 14]


def test_reliability_data() -> None:
    acc = CalibrationAccumulator(15)
    acc.add(np.array([0.05, 0.05, 0.95]), np.array([False, True, True]))
    r = acc.reliability()
    assert len(r["edges"]) == 16 and r["count"].sum() == 3
    assert r["mean_prob"][0] == pytest.approx(0.05) and r["observed_freq"][0] == pytest.approx(0.5)
    assert r["observed_freq"][14] == pytest.approx(1.0)
    assert np.isnan(r["mean_prob"][7])  # empty bin


def test_rejects_bad_input() -> None:
    acc = CalibrationAccumulator()
    with pytest.raises(ValueError):
        acc.add(np.array([1.2]), np.array([True]))
    with pytest.raises(ValueError):
        CalibrationAccumulator().ece()
