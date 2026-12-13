"""Prediction files:
`predictions/{split}/{setup}/{method}_{variant}/{test_set}.npz`.

Arrays, one row per image, in the split's test-set order:
    prob         uint8   (N, H, W)  averaged foreground probability, round(p * 255)
    uncertainty  float32 (N,)       image-level score, computed from the
                                    full-precision probabilities before rounding
    image_id     str     (N,)
    meta         str     ()         JSON: split, setup, method, variant, test_set,
                                    members (run dirs), temperatures, mc_passes,
                                    rng_seed, created
The entropy map is not stored; `load_predictions(...,
entropy=True)` recomputes it from the stored probabilities. uint8 keeps the
p >= 0.5 masks exact (round(255 p) >= 128 exactly when p >= 0.5) and changes a
probability by at most 1/510. Older files with float16 prob and
entropy arrays still load.

Written compressed and atomically (temp file, then rename), so a killed run
never leaves a half-written file that would later be skipped as "done".
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

EPS = 1e-6  # same clamp as src.uncertainty.methods.binary_entropy


def prediction_path(predictions_dir: Path, split: str, setup: str, method: str, variant: str,
                    test_set: str) -> Path:
    return Path(predictions_dir) / split / setup / f"{method}_{variant}" / f"{test_set}.npz"


def to_uint8(prob: np.ndarray) -> np.ndarray:
    """Probabilities in [0, 1] -> uint8 0..255 (round half to even)."""
    return np.round(np.clip(np.asarray(prob, dtype=np.float32), 0, 1) * 255).astype(np.uint8)


def entropy_bits(prob: np.ndarray) -> np.ndarray:
    """Binary entropy in bits of float probabilities (as methods.binary_entropy)."""
    p = np.clip(prob.astype(np.float32), EPS, 1 - EPS)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def save_predictions(path: Path, prob: np.ndarray, uncertainty: np.ndarray, image_ids: list[str],
                     meta: dict[str, Any]) -> None:
    """`prob`: float probabilities in [0, 1] or already uint8."""
    n = len(image_ids)
    if not (prob.shape[0] == uncertainty.shape[0] == n):
        raise ValueError("prob, uncertainty and image_ids must have one row per image")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {**meta, "created": datetime.now().isoformat(timespec="seconds")}
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, prob=prob if prob.dtype == np.uint8 else to_uint8(prob),
                        uncertainty=uncertainty.astype(np.float32), image_id=np.array(image_ids),
                        meta=np.array(json.dumps(meta)))
    os.replace(tmp, path)


def load_predictions(path: Path, entropy: bool = False) -> dict[str, Any]:
    """`prob` as float32 in [0, 1], `uncertainty`, `image_id` (list), `meta`
    (decoded JSON), and with `entropy=True` the entropy map (float32, bits)."""
    with np.load(path, allow_pickle=False) as z:
        raw = z["prob"]
        out = {"uncertainty": z["uncertainty"], "image_id": [str(i) for i in z["image_id"]],
               "meta": json.loads(str(z["meta"]))}
    out["prob"] = raw.astype(np.float32) / 255 if raw.dtype == np.uint8 else raw.astype(np.float32)
    if entropy:
        out["entropy"] = entropy_bits(out["prob"])
    return out
