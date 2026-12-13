"""Polyp-size bins and per-bin metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.make_tables import size_bin_metrics
from src.eval.size_bins import assign_size_bins

EDGES = (0.05, 0.15)


def test_bins_edges_are_left_closed():
    got = assign_size_bins([0.0, 1e-6, 0.0499, 0.05, 0.1499, 0.15, 1.0], EDGES)
    assert list(got) == ["empty", "small", "small", "medium", "medium", "large", "large"]


@pytest.mark.parametrize("edges", [(0.2, 0.1), (0.0, 0.1), (0.1, 1.0)])
def test_bad_edges_rejected(edges):
    with pytest.raises(ValueError):
        assign_size_bins([0.1], edges)


def test_bad_areas_rejected():
    with pytest.raises(ValueError):
        assign_size_bins([-0.1], EDGES)


def per_image(rows: list[tuple[str, float, float, bool]]) -> pd.DataFrame:
    """rows: (image_id, dice, uncertainty, pred_empty) of one test set."""
    return pd.DataFrame([{"split": "s", "setup": "plain", "method": "single", "variant": "ts", "test_set": "T",
                          "image_id": i, "dice": d, "uncertainty": u, "uncertainty_peak": u, "pred_empty": e}
                         for i, d, u, e in rows])


def test_size_bin_metrics():
    area = {"a": 0.01, "b": 0.02, "c": 0.10, "d": 0.0, "e": 0.30}
    pi = per_image([("a", 0.9, 0.1, False), ("b", 0.0, 0.5, True), ("c", 0.8, 0.2, False),
                    ("d", 1.0, 0.05, True), ("e", 0.7, 0.3, False)])
    sb = size_bin_metrics(pi, {"s": list(EDGES)}, area).set_index("bin")
    assert sb.loc["small", "n"] == 2 and sb.loc["small", "dice"] == pytest.approx(0.45)
    assert sb.loc["small", "n_missed"] == 1          # b: empty prediction on a polyp
    assert sb.loc["empty", "n_missed"] == 0          # d: empty prediction, no polyp, is correct
    assert sb.loc["small", "e_aurc"] == pytest.approx(0.0)  # the failure has the higher uncertainty
    assert np.isnan(sb.loc["medium", "aurc"])        # one image: no risk-coverage curve
    assert list(sb.index) == ["small", "medium", "large", "empty"]


def test_size_bin_metrics_needs_edges_for_every_split():
    with pytest.raises(ValueError):
        size_bin_metrics(per_image([("a", 1.0, 0.1, False)]), {"other": list(EDGES)}, {"a": 0.1})
