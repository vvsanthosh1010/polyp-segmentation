"""Temperature scaling (Guo et al. 2017).

One scalar T per trained model, fitted on that split's *validation* set by
minimizing pixel BCE of sigmoid(logit / T) against the masks. We optimize
log T with LBFGS, which keeps T > 0 without a constraint. T > 1 softens an
over-confident model; T < 1 sharpens an under-confident one. Dividing by T
never changes which side of 0 a logit is on, so Dice at threshold 0.5 is
unaffected; only calibration (ECE) and entropy change.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from src.eval.calibration import CalibrationAccumulator


@torch.no_grad()  # not inference_mode: these tensors feed the autograd fit below
def collect_logits(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic pass (eval mode: dropout off). Returns CPU float32 logits
    and masks, both (N, 1, H, W)."""
    model.eval()
    logits, masks = [], []
    for batch in loader:
        logits.append(model(batch["image"].to(device)).float().cpu())
        masks.append(batch["mask"].float().cpu())
    return torch.cat(logits), torch.cat(masks)


def bce_at(logits: torch.Tensor, target: torch.Tensor, temperature: float) -> float:
    return float(F.binary_cross_entropy_with_logits(logits / temperature, target))


def fit_temperature(logits: torch.Tensor, target: torch.Tensor, max_iter: int = 100) -> float:
    """Return the T > 0 that minimizes pixel BCE of logits / T."""
    logits, target = logits.detach().float().flatten(), target.detach().float().flatten()
    log_t = torch.zeros(1, requires_grad=True)  # start at T = 1
    opt = torch.optim.LBFGS([log_t], lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(logits / log_t.exp(), target)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.detach().exp())


def ece_at(logits: torch.Tensor, target: torch.Tensor, temperature: float) -> float:
    """Pooled pixel ECE (15 bins) of sigmoid(logits / T), image by image."""
    acc = CalibrationAccumulator()
    for lg, gt in zip(logits, target, strict=True):
        acc.add(torch.sigmoid(lg / temperature).numpy(), gt.numpy() > 0.5)
    return acc.ece()


def temperature_report(logits: torch.Tensor, target: torch.Tensor) -> dict[str, Any]:
    """Fit T and report validation BCE and ECE before (T = 1) and after."""
    t = fit_temperature(logits, target)
    return {
        "temperature": t,
        "n_images": int(logits.shape[0]),
        "n_pixels": int(logits.numel()),
        "val_bce_raw": bce_at(logits, target, 1.0),
        "val_bce_ts": bce_at(logits, target, t),
        "val_ece_raw": ece_at(logits, target, 1.0),
        "val_ece_ts": ece_at(logits, target, t),
    }


def save_temperature(report: dict[str, Any], path: Path) -> None:
    Path(path).write_text(json.dumps(report, indent=2) + "\n")


def load_temperature(run_dir: Path) -> float:
    """T of a finished run (`temperature.json` next to `best.pt`)."""
    return float(json.loads((Path(run_dir) / "temperature.json").read_text())["temperature"])
