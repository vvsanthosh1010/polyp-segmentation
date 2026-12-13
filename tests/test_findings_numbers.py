"""Summary numbers quoted in the report (scripts/findings_numbers.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.findings_numbers import most_confident, summarize


def test_most_confident_takes_ceil_and_keeps_tie_order():
    u = np.array([0.3, 0.1, 0.1, 0.9, 0.5])
    assert list(most_confident(u, 0.8)) == [1, 2, 0, 4]  # ceil(4.0) = 4 images, ties in input order
    assert len(most_confident(np.zeros(3), 0.8)) == 3     # ceil(2.4) = 3


def test_summarize():
    g = pd.DataFrame({"dice": [0.9, 0.8, 0.0, 0.9, 0.1],
                      "uncertainty": [0.1, 0.2, 0.9, 0.15, 0.05],
                      "uncertainty_peak": [0.1, 0.2, 0.9, 0.15, 0.8]})
    s = summarize(g)
    assert s["n"] == 5 and s["fail_rate"] == pytest.approx(0.4)
    # Primary: the 20% most uncertain (1 image) is the 0.0-Dice failure; the 0.1-Dice one looks confident.
    assert s["fail_in_top20"] == pytest.approx(0.5)
    assert s["dice_at_80"] == pytest.approx((0.9 + 0.8 + 0.9 + 0.1) / 4)
    # Peak: same top-1 (0.9 > 0.8), so the same share.
    assert s["fail_in_top20_peak"] == pytest.approx(0.5)
    assert s["mean_u"] == pytest.approx(np.mean([0.1, 0.2, 0.9, 0.15, 0.05]))


def test_summarize_without_failures_gives_nan():
    g = pd.DataFrame({"dice": [0.9, 0.8], "uncertainty": [0.1, 0.2], "uncertainty_peak": [0.1, 0.2]})
    assert np.isnan(summarize(g)["fail_in_top20"])
