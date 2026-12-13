"""Dice, IoU, HD95 on hand-checkable synthetic masks."""

import math

import numpy as np
import pytest

from src.eval.metrics import (
    binarize,
    dice,
    hd95,
    image_diagonal,
    iou,
    score_image,
    summarize,
    surface,
)

N = 352
DIAG = math.hypot(N, N)


def blank() -> np.ndarray:
    return np.zeros((N, N), dtype=bool)


def square(r0: int, c0: int, size: int) -> np.ndarray:
    m = blank()
    m[r0:r0 + size, c0:c0 + size] = True
    return m


# ---------------- Dice / IoU ----------------

def test_identical_masks() -> None:
    m = square(50, 50, 40)
    assert dice(m, m) == 1.0 and iou(m, m) == 1.0 and hd95(m, m) == 0.0


def test_half_overlap_by_hand() -> None:
    # Two 10x10 squares, one shifted 5 columns: overlap 50 px, sizes 100 + 100.
    a, b = square(0, 0, 10), square(0, 5, 10)
    assert dice(a, b) == pytest.approx(2 * 50 / 200)   # 0.5
    assert iou(a, b) == pytest.approx(50 / 150)        # 1/3


def test_disjoint_masks() -> None:
    a, b = square(0, 0, 10), square(100, 100, 10)
    assert dice(a, b) == 0.0 and iou(a, b) == 0.0


def test_dice_iou_relation() -> None:
    rng = np.random.default_rng(0)
    a, b = rng.random((N, N)) > 0.7, rng.random((N, N)) > 0.6
    d, j = dice(a, b), iou(a, b)
    assert d == pytest.approx(2 * j / (1 + j))


# ---------------- Empty-mask rules ----------------

def test_both_empty() -> None:
    s = score_image(blank(), blank())
    assert (s.dice, s.iou, s.hd95) == (1.0, 1.0, 0.0)
    assert s.gt_empty and s.pred_empty


def test_empty_prediction_nonempty_gt() -> None:
    s = score_image(blank(), square(10, 10, 20))
    assert (s.dice, s.iou) == (0.0, 0.0)
    assert s.hd95 == pytest.approx(DIAG)


def test_empty_gt_nonempty_prediction() -> None:
    s = score_image(square(10, 10, 20), blank())
    assert (s.dice, s.iou) == (0.0, 0.0)
    assert s.hd95 == pytest.approx(DIAG)


def test_diagonal_value() -> None:
    assert image_diagonal((352, 352)) == pytest.approx(497.80, abs=0.01)


# ---------------- HD95 ----------------

def test_hd95_single_pixels() -> None:
    a, b = blank(), blank()
    a[10, 10] = True
    b[10, 20] = True
    assert hd95(a, b) == pytest.approx(10.0)


def test_hd95_parallel_lines() -> None:
    # Two horizontal 1-px lines, 4 rows apart: every surface distance is 4.
    a, b = blank(), blank()
    a[100, 50:150] = True
    b[104, 50:150] = True
    assert hd95(a, b) == pytest.approx(4.0)


def test_hd95_is_symmetric() -> None:
    a, b = square(50, 50, 30), square(60, 75, 50)
    assert hd95(a, b) == pytest.approx(hd95(b, a))


def test_hd95_matches_brute_force() -> None:
    """Pooled 95th percentile of all-pairs nearest surface distances."""
    rng = np.random.default_rng(1)
    a = blank()
    b = blank()
    yy, xx = np.mgrid[:N, :N]
    a |= (yy - 120) ** 2 + (xx - 140) ** 2 < 30 ** 2
    b |= (yy - 130) ** 2 / 1.5 + (xx - 160) ** 2 < 28 ** 2
    b[rng.integers(0, N, 5), rng.integers(0, N, 5)] = True  # a few outlier pixels
    pa, pb = np.argwhere(surface(a)), np.argwhere(surface(b))
    dists = np.sqrt(((pa[:, None, :] - pb[None, :, :]) ** 2).sum(-1))
    pooled = np.concatenate([dists.min(axis=1), dists.min(axis=0)])
    assert hd95(a, b) == pytest.approx(np.percentile(pooled, 95))


def test_surface_of_filled_square_is_its_border() -> None:
    s = surface(square(10, 10, 5))
    assert s.sum() == 5 * 4 - 4  # 16 border pixels
    assert not s[11:14, 11:14].any()


def test_mask_touching_image_edge_has_edge_surface() -> None:
    m = square(0, 0, 5)
    assert surface(m)[0, 2]  # top image edge counts as boundary


# ---------------- Thresholding and summary ----------------

def test_threshold_inclusive_at_half() -> None:
    prob = np.array([[0.49, 0.5], [0.51, 0.0]])
    assert binarize(prob).tolist() == [[False, True], [True, False]]


def test_score_image_thresholds_probabilities() -> None:
    gt = square(10, 10, 20)
    prob = gt.astype(np.float32) * 0.9 + 0.05  # 0.95 inside, 0.05 outside
    assert score_image(prob, gt).dice == 1.0


def test_summarize_reports_nonempty_subset() -> None:
    gt = square(10, 10, 20)
    scores = [score_image(blank(), blank()),        # both empty: dice 1
              score_image(blank(), gt),             # missed polyp: dice 0
              score_image(gt, gt)]                  # perfect: dice 1
    s = summarize(scores)
    assert s["n"] == 3 and s["n_gt_empty"] == 1
    assert s["dice"] == pytest.approx(2 / 3)
    assert s["dice_nonempty"] == pytest.approx(0.5)  # the empty frame no longer props it up
    assert s["hd95"] == pytest.approx(DIAG / 3)


def test_shape_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        dice(np.zeros((4, 4), bool), np.zeros((4, 5), bool))
