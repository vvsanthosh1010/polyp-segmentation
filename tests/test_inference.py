"""Prediction files and which runs/methods the inference script uses."""

from pathlib import Path

import numpy as np
import pytest

from scripts.run_inference import finished_seeds, method_members, rng_seed
import torch

from src.uncertainty.methods import binary_entropy
from src.uncertainty.predictions import load_predictions, prediction_path, save_predictions, to_uint8


def test_prediction_path_layout() -> None:
    p = prediction_path(Path("predictions"), "loco_C3", "fourier", "mc_dropout", "ts", "C3")
    assert p == Path("predictions/loco_C3/fourier/mc_dropout_ts/C3.npz")


def test_round_trip_and_no_temp_file(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    prob = rng.random((3, 8, 8)).astype(np.float32)
    ids = ["a__b__none__1", "a__b__none__2", "a__b__seq3__x"]
    path = tmp_path / "single_raw" / "Kvasir.npz"
    save_predictions(path, prob, np.array([0.1, 0.2, 0.3]), ids, {"method": "single"})
    assert [p.name for p in path.parent.iterdir()] == ["Kvasir.npz"]
    with np.load(path) as z:
        assert z["prob"].dtype == np.uint8 and "entropy" not in z.files   # entropy is recomputed, not stored
    d = load_predictions(path, entropy=True)
    assert d["prob"].dtype == np.float32 and d["uncertainty"].dtype == np.float32
    np.testing.assert_allclose(d["prob"], prob, atol=0.5 / 255 + 1e-7)
    ref = binary_entropy(torch.from_numpy(d["prob"])).numpy()          # entropy recomputed = methods' entropy
    np.testing.assert_allclose(d["entropy"], ref, atol=1e-5)
    np.testing.assert_allclose(d["uncertainty"], [0.1, 0.2, 0.3])     # stored as given (pre-rounding)
    assert d["image_id"] == ids
    assert d["meta"]["method"] == "single" and "created" in d["meta"]


def test_uint8_keeps_the_half_threshold() -> None:
    p = np.array([0.0, 0.4999, 0.49999, 0.5, 0.50001, 0.998, 1.0], dtype=np.float32)
    assert np.array_equal(to_uint8(p) >= 128, p >= 0.5)
    assert np.abs(to_uint8(p) / 255 - p).max() <= 0.5 / 255 + 1e-7


def test_old_float16_files_still_load(tmp_path: Path) -> None:
    path = tmp_path / "old.npz"
    np.savez_compressed(path, prob=np.full((1, 4, 4), 0.25, np.float16), entropy=np.zeros((1, 4, 4), np.float16),
                        uncertainty=np.array([0.3], np.float32), image_id=np.array(["a"]), meta=np.array("{}"))
    d = load_predictions(path)
    assert d["prob"].dtype == np.float32 and float(d["prob"][0, 0, 0]) == 0.25


def test_row_count_mismatch_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        save_predictions(tmp_path / "x.npz", np.zeros((2, 4, 4)), np.zeros(3), ["a", "b"], {})


def test_finished_seeds_needs_done_marker(tmp_path: Path) -> None:
    for s, done in [(0, True), (1, False), (2, True), (10, True)]:
        d = tmp_path / "pranet" / "plain" / f"seed{s}"
        d.mkdir(parents=True)
        if done:
            (d / "DONE").write_text("{}")
    (tmp_path / "pranet" / "plain" / "seedX").mkdir()
    assert finished_seeds(tmp_path, "pranet", "plain") == [0, 2, 10]
    assert finished_seeds(tmp_path, "pranet", "fourier") == []


def test_method_members_rules() -> None:
    assert method_members("single", [0, 1], "plain", None) == [0]
    assert isinstance(method_members("tta", [1, 2], "plain", None), str)         # no seed 0
    assert method_members("ensemble", [0, 1, 2], "plain", None) == [0, 1, 2]    # plain has 3 seeds
    assert isinstance(method_members("ensemble", [0, 1], "plain", None), str)    # waits for seed 2
    assert method_members("ensemble", [0, 1], "plain", 2) == [0, 1]             # --ensemble-min
    assert isinstance(method_members("ensemble", [0], "plain", 1), str)           # never fewer than 2
    for setup in ("photometric", "fourier"):                                      # seed 0 only: no ensemble
        assert method_members("single", [0], setup, None) == [0]
        assert "no ensemble" in method_members("ensemble", [0, 1, 2], setup, None)


def test_rng_seed_is_stable() -> None:
    assert rng_seed("pranet", "plain", "ETIS") == rng_seed("pranet", "plain", "ETIS")
    assert rng_seed("pranet", "plain", "ETIS") != rng_seed("pranet", "plain", "Kvasir")
    assert rng_seed("pranet", "plain", "ETIS") == 1129453412  # crc32, same on every machine
