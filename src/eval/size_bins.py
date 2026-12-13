"""Polyp-size bins.

The edges are tertiles of polyp area fraction over each split's non-empty
**training** masks (`src/data/splits.size_bin_edges`), stored in
`splits/{split}.json` before any test result existed. A test image goes to:

    empty   area == 0 (no polyp in the ground truth)
    small   0 < area < lo
    medium  lo <= area < hi
    large   area >= hi

Areas are the `area_fraction` column of data/processed/metadata.csv (the
352x352 mask, rounded to 6 decimals), the same numbers the edges came from.
"""

from __future__ import annotations

import numpy as np

SIZE_BINS = ("small", "medium", "large", "empty")


def assign_size_bins(area: np.ndarray, edges: list[float] | tuple[float, float]) -> np.ndarray:
    """Bin name per image for polyp area fractions `area` and edges (lo, hi)."""
    lo, hi = edges
    if not 0 < lo < hi < 1:
        raise ValueError(f"need 0 < lo < hi < 1, got {edges}")
    area = np.asarray(area, dtype=np.float64)
    if (area < 0).any() or (area > 1).any():
        raise ValueError("area fractions must be in [0, 1]")
    return np.select([area == 0, area < lo, area < hi], ["empty", "small", "medium"], default="large")
