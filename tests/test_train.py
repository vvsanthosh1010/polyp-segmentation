"""Loss, schedule, validation Dice, temperature fit, and exact CPU resume."""

from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import Dataset

from src.eval.metrics import dice
from src.models.losses import BCEDiceLoss, soft_dice_loss
from src.train import config_diff, dice_per_image, train, warmup_cosine
from src.uncertainty.temperature import fit_temperature, temperature_report
from src.utils import load_config

# ------------------------------------------------------------ loss


def test_soft_dice_by_hand() -> None:
    # logits +-100 make sigmoid exactly 0/1 in float32.
    big = 100.0
    target = torch.tensor([[[[1.0, 1.0], [0.0, 0.0]]]])
    logits = torch.tensor([[[[big, -big], [big, -big]]]])  # p = [1,0,1,0]
    # inter 1, sum p 2, sum g 2 -> (2*1+1)/(2+2+1) = 0.6
    assert soft_dice_loss(logits, target).item() == pytest.approx(0.4, abs=1e-6)


def test_soft_dice_empty_mask_and_empty_prediction_is_zero_loss() -> None:
    target = torch.zeros(1, 1, 4, 4)
    assert soft_dice_loss(torch.full((1, 1, 4, 4), -100.0), target).item() == pytest.approx(0.0, abs=1e-6)
    assert soft_dice_loss(torch.full((1, 1, 4, 4), 100.0), target).item() > 0.9


def test_soft_dice_is_per_image_mean() -> None:
    t = torch.zeros(2, 1, 2, 2)
    t[0, 0, 0, 0] = 1
    lg = torch.full((2, 1, 2, 2), -100.0)
    lg[0, 0, 0, 0] = 100.0  # image 0 perfect (dice 1); image 1 empty/empty (dice 1)
    assert soft_dice_loss(lg, t).item() == pytest.approx(0.0, abs=1e-6)
    lg[1] = 100.0           # image 1: 4 false-positive pixels -> dice 1/5
    assert soft_dice_loss(lg, t).item() == pytest.approx((0 + 0.8) / 2, abs=1e-6)


def test_bce_dice_weights() -> None:
    torch.manual_seed(0)
    lg, t = torch.randn(2, 1, 8, 8), (torch.rand(2, 1, 8, 8) > 0.5).float()
    both = BCEDiceLoss(1.0, 1.0)(lg, t)
    bce = BCEDiceLoss(1.0, 0.0)(lg, t)
    assert both.item() == pytest.approx(bce.item() + soft_dice_loss(lg, t).item(), rel=1e-6)


# ------------------------------------------------------------ schedule


def test_warmup_cosine_shape() -> None:
    warm, total = 10, 100
    f = [warmup_cosine(s, warm, total) for s in range(total)]
    assert f[0] == pytest.approx(0.1) and f[9] == pytest.approx(1.0)
    assert all(a < b for a, b in zip(f[:10], f[1:10]))           # rising during warm-up
    assert all(a >= b for a, b in zip(f[10:], f[11:]))           # then never rising
    assert warmup_cosine(55, warm, total) == pytest.approx(0.5)  # half-way through the cosine
    assert warmup_cosine(total, warm, total) == pytest.approx(0.0, abs=1e-12)


# ------------------------------------------------------------ validation Dice


def test_dice_per_image_matches_metric_code() -> None:
    rng = np.random.default_rng(0)
    logits = torch.from_numpy(rng.normal(size=(6, 1, 16, 16)).astype(np.float32))
    target = torch.from_numpy((rng.random((6, 1, 16, 16)) > 0.7).astype(np.float32))
    logits[3] = -5.0                 # empty prediction, non-empty mask -> 0
    target[4] = 0.0
    logits[4] = -5.0                 # both empty -> 1
    target[5] = 0.0                  # empty mask, non-empty prediction -> 0
    logits[0, 0, 0, 0] = 0.0         # p = 0.5 counts as foreground (p >= 0.5)
    ours = dice_per_image(logits, target)
    probs = torch.sigmoid(logits).numpy()
    ref = [dice(probs[i, 0] >= 0.5, target[i, 0].numpy() > 0.5) for i in range(6)]
    np.testing.assert_allclose(ours.numpy(), ref, rtol=1e-6)
    assert ours[4] == 1.0 and ours[3] == 0.0 and ours[5] == 0.0


# ------------------------------------------------------------ temperature


def test_temperature_recovers_known_t() -> None:
    gen = torch.Generator().manual_seed(0)
    z = torch.randn(200_000, generator=gen) * 4
    y = (torch.rand(200_000, generator=gen) < torch.sigmoid(z / 2.5)).float()  # true T = 2.5
    assert fit_temperature(z, y) == pytest.approx(2.5, rel=0.03)


def test_temperature_report_improves_bce() -> None:
    gen = torch.Generator().manual_seed(1)
    z = torch.randn(4, 1, 32, 32, generator=gen) * 5
    y = (torch.rand(4, 1, 32, 32, generator=gen) < torch.sigmoid(z / 3)).float()
    r = temperature_report(z, y)
    assert r["temperature"] > 1.5
    assert r["val_bce_ts"] < r["val_bce_raw"]
    assert r["val_ece_ts"] < r["val_ece_raw"]


# ------------------------------------------------------------ resume


class TinyPolyps(Dataset):
    """Synthetic 64x64 frames with one bright disc; random flips use the global
    torch RNG, so augmentation randomness is part of what resume must restore."""

    def __init__(self, n: int, seed: int, augment: bool) -> None:
        g = torch.Generator().manual_seed(seed)
        yy, xx = torch.meshgrid(torch.arange(64), torch.arange(64), indexing="ij")
        self.items = []
        for _ in range(n):
            cy, cx, r = (torch.randint(16, 48, (2,), generator=g)).tolist() + [int(torch.randint(5, 14, (1,), generator=g))]
            mask = (((yy - cy) ** 2 + (xx - cx) ** 2) <= r * r).float()[None]
            img = torch.randn(3, 64, 64, generator=g) * 0.3 + mask * 1.5
            self.items.append((img, mask))
        self.augment = augment

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict:
        img, mask = self.items[i]
        if self.augment and torch.rand(()) < 0.5:
            img, mask = img.flip(-1), mask.flip(-1)
        return {"image": img, "mask": mask, "image_id": f"tiny{i}", "source": "tiny"}


def tiny_cfg(tmp_path: Path) -> dict:
    return load_config("plain", overrides=[
        "device=cpu", "data.num_workers=0", "model.encoder_weights=null", "train.batch_size=4",
        "train.max_epochs=2", "train.amp=false", f"paths.runs={tmp_path}",
    ])


def tiny_data() -> dict:
    return {"train": TinyPolyps(12, 0, augment=True), "val": TinyPolyps(4, 1, augment=False)}


def read_rows(run_dir: Path) -> list[str]:
    return [line.rsplit(",", 1)[0] for line in (run_dir / "train_log.csv").read_text().splitlines()]


@pytest.mark.slow
def test_resume_matches_uninterrupted_run(tmp_path: Path) -> None:
    straight, resumed = tmp_path / "straight", tmp_path / "resumed"
    assert train(tiny_cfg(tmp_path), straight, tiny_data(), keep_last=True) == "done"
    assert train(tiny_cfg(tmp_path), resumed, tiny_data(), stop_after=1) == "interrupted"
    assert not (resumed / "DONE").exists() and (resumed / "last.pt").exists()
    assert train(tiny_cfg(tmp_path), resumed, tiny_data(), keep_last=True) == "done"

    a = torch.load(straight / "last.pt", weights_only=False)
    b = torch.load(resumed / "last.pt", weights_only=False)
    for k in a["model"]:
        assert torch.equal(a["model"][k], b["model"][k]), k
    assert a["state"] == b["state"]
    # Same log apart from the timing column; same temperature.
    assert read_rows(straight) == read_rows(resumed)
    assert (straight / "temperature.json").read_text() == (resumed / "temperature.json").read_text()
    # A finished run is skipped.
    assert train(tiny_cfg(tmp_path), resumed, tiny_data()) == "skipped"


@pytest.mark.slow
def test_resume_refuses_changed_config(tmp_path: Path) -> None:
    run = tmp_path / "run"
    assert train(tiny_cfg(tmp_path), run, tiny_data(), stop_after=1) == "interrupted"
    cfg = tiny_cfg(tmp_path)
    cfg["train"]["lr"] = 1.0e-3
    with pytest.raises(RuntimeError, match="train.lr"):
        train(cfg, run, tiny_data())


def test_config_diff_allows_machine_settings(tmp_path: Path) -> None:
    a = tiny_cfg(tmp_path)
    b = tiny_cfg(tmp_path)
    b["data"]["num_workers"] = 8
    b["device"] = "cuda"
    b["paths"]["runs"] = Path("/elsewhere")
    assert config_diff(a, b) == ([], ["data.num_workers", "device", "paths.runs"])
    b["augment"]["geometric"]["rotate_deg"] = 30
    assert config_diff(a, b)[0] == ["augment.geometric.rotate_deg"]
