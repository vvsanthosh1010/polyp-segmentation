"""Train one U-Net for a (split, setup, seed).

    python -m src.train --split pranet --setup plain --seed 0 --machine mac
    python -m src.train --split loco_C3 --setup fourier --seed 2 --machine explorer --set data.num_workers=8

Run folder `runs/{split}/{setup}/seed{seed}/` (or `--run-dir`):
    config.yaml       resolved config of the first start
    last.pt           everything needed to resume, written after every epoch;
                      deleted once the run is DONE (only best.pt is used later)
    best.pt           model weights (state_dict only) of the best validation-Dice epoch
    train_log.csv     one row per epoch
    train.log         console log
    temperature.json  T fitted on validation logits of best.pt
    DONE              written last; its presence means "finished"

Data: by default (`data.cache: true`) each split part is read once into RAM
as uint8 and augmented in batches on the device (src/data/cache.py,
src/data/gpu_augment.py); `data.cache: false` uses the per-image DataLoader
pipeline with CPU workers. Training losses are summed on the device and read
back every `LOG_EVERY` steps (one progress line), so the GPU never waits for
Python; validation computes Dice only.

Rerunning the same command skips a finished run (DONE), resumes an
interrupted one (last.pt), or starts fresh. Resuming works at epoch
granularity: a run killed mid-epoch repeats that epoch from the previous
last.pt. Each epoch's shuffle and augmentation seeds come from (seed, epoch)
and all RNG states are restored, so on the CPU a resumed run gives exactly
the weights of an uninterrupted one (tested); on GPUs it is equivalent up to
non-deterministic kernels.

Loss: BCE-with-logits + per-image soft Dice (src/models/losses.py).
Schedule: AdamW, per-step linear warm-up over `warmup_epochs`, then cosine to
0 at `max_epochs`; the timetable is always the full `max_epochs`, even when
early stopping ends the run sooner. Early stopping: validation Dice (mean
per image at p >= 0.5, both empty -> 1) has not improved for `patience`
epochs. Mixed precision (float16 + GradScaler) on CUDA; on MPS only if
`train.amp_mps` is true (off: not validated for this project).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any

import torch
import yaml
from torch import nn

from src.data.cache import CachedBatches, LoaderBatches, epoch_seed, read_part
from src.data.dataset import build_dataset, build_loader
from src.data.gpu_augment import BatchAugment
from src.models.losses import BCEDiceLoss
from src.models.unet import build_from_config
from src.uncertainty.temperature import collect_logits, save_temperature, temperature_report
from src.utils import amp_enabled, get_device, get_logger, get_rng_states, load_config, save_config
from src.utils import seed_everything, set_rng_states
from src.utils.config import _to_plain

LOG_COLUMNS = ["epoch", "lr", "train_loss", "val_dice", "val_dice_nonempty", "best_val_dice", "seconds"]
LOG_EVERY = 20  # steps between progress lines (the only host-device syncs in an epoch)
Batches = CachedBatches | LoaderBatches
# Settings that may differ when a run is resumed elsewhere: they do not change
# what is trained, only where and how fast (`train.amp` only acts on CUDA).
RESUME_MAY_DIFFER = ("device", "machine", "data.num_workers", "paths", "train.wandb", "train.amp")


# ---------------------------------------------------------------- helpers

def warmup_cosine(step: int, warmup_steps: int, total_steps: int) -> float:
    """LR multiplier: linear warm-up to 1 over `warmup_steps`, then cosine to 0
    at `total_steps`. Step 0 already gets 1/warmup_steps (never lr = 0)."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def dice_per_image(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Hard Dice at p >= 0.5 per image, on the logits' device; both empty -> 1.
    Same definition as `src.eval.metrics.dice` (tested). sigmoid(x) >= 0.5
    exactly when x >= 0."""
    pred = (logits >= 0).flatten(1)
    gt = (target > 0.5).flatten(1)
    inter = (pred & gt).sum(1).float()
    total = (pred.sum(1) + gt.sum(1)).float()
    return torch.where(total > 0, 2 * inter / total.clamp(min=1), torch.ones_like(total))


def flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, f"{key}."))
        else:
            out[key] = v
    return out


def _disabled_in_both(key: str, a: dict[str, Any], b: dict[str, Any]) -> bool:
    """True for `augment.<name>.<param>` when that augmentation is off in both
    configs: its parameters cannot affect training (and a run saved before a
    parameter was added to base.yaml can still resume)."""
    parts = key.split(".")
    if len(parts) < 3 or parts[0] != "augment" or parts[2] == "enabled":
        return False
    flag = f"augment.{parts[1]}.enabled"
    if flag not in a and flag not in b:
        return False  # e.g. augment.geometric: always on, no flag
    return not a.get(flag, False) and not b.get(flag, False)


def config_diff(saved: dict[str, Any], current: dict[str, Any]) -> tuple[list[str], list[str]]:
    """(blocking, allowed) dotted keys whose values differ between two configs."""
    a, b = flatten(_to_plain(saved)), flatten(_to_plain(current))
    keys = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k) and not _disabled_in_both(k, a, b))
    allowed = [k for k in keys if any(k == p or k.startswith(p + ".") for p in RESUME_MAY_DIFFER)]
    return [k for k in keys if k not in allowed], allowed


def atomic_save(obj: Any, path: Path) -> None:
    """Write to a temporary file, then rename: a kill during the save leaves
    the previous file intact instead of a truncated one."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_weights(path: Path) -> dict[str, torch.Tensor]:
    """Model state_dict from best.pt (weights only; also reads the older
    {"model": ..., "epoch": ...} format)."""
    obj = torch.load(path, map_location="cpu", weights_only=True)
    return obj["model"] if "model" in obj and isinstance(obj["model"], dict) else obj


def load_checkpoint(path: Path) -> dict[str, Any]:
    # weights_only=False because last.pt holds Python/NumPy RNG states; these
    # are our own files, never downloaded ones.
    return torch.load(path, map_location="cpu", weights_only=False)


def read_log(path: Path, upto_epoch: int) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open() as f:
        return [r for r in csv.DictReader(f) if int(r["epoch"]) <= upto_epoch]


def write_log(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
        w.writeheader()
        w.writerows(rows)


def default_run_dir(cfg: dict[str, Any]) -> Path:
    return Path(cfg["paths"]["runs"]) / cfg["split"] / cfg["setup"] / f"seed{cfg['seed']}"


def build_data(cfg: dict[str, Any], device: torch.device,
               datasets: dict[str, Any] | None = None) -> tuple[Batches, Batches]:
    """(train, val) batch sources. `datasets` may hold ready batch sources or
    plain Datasets (wrapped in DataLoaders); the tests use both."""
    seed, bs = int(cfg["seed"]), cfg["train"]["batch_size"]
    datasets = datasets or {}
    if isinstance(datasets.get("train"), (CachedBatches, LoaderBatches)):
        return datasets["train"], datasets["val"]
    if datasets or not cfg["data"]["cache"]:
        train = build_loader(cfg, "train", seed=seed, persistent_workers=False, dataset=datasets.get("train"))
        val = build_loader(cfg, "val", dataset=datasets.get("val"))
        return LoaderBatches(train, device, seed), LoaderBatches(val, device, seed)
    tr, va = build_dataset(cfg, "train", augment=False), build_dataset(cfg, "val", augment=False)
    train_img, train_mask = read_part(tr)
    val_img, val_mask = read_part(va)
    augment = BatchAugment(cfg["augment"], tr.sources, train_img)
    return (CachedBatches(train_img, train_mask, bs, device, seed, train=True, augment=augment),
            CachedBatches(val_img, val_mask, bs, device, seed))


def make_optimizer(model: nn.Module, tc: dict[str, Any], device: torch.device) -> torch.optim.Optimizer:
    """AdamW; the fused kernel on GPUs (same update, ~10 ms/step faster on MPS),
    the default one on the CPU (keeps the CPU resume test bit-exact)."""
    fused = {"fused": True} if device.type in ("cuda", "mps") else {}
    return torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"], **fused)


def prepared(data: Batches, epoch: int = 1) -> Any:
    """Model-ready {"image", "mask"} batches (for collect_logits)."""
    for b in data.batches(epoch):
        x, y = data.prepare(b)
        yield {"image": x, "mask": y}


# ---------------------------------------------------------------- epochs

def train_one_epoch(model: nn.Module, data: Batches, epoch: int, criterion: nn.Module,
                    optimizer: torch.optim.Optimizer, scheduler: torch.optim.lr_scheduler.LRScheduler,
                    scaler: torch.amp.GradScaler, device: torch.device, amp: bool,
                    log: Any = None) -> float:
    """One epoch; returns the mean training loss per image. Losses stay on the
    device and are read back only every LOG_EVERY steps."""
    model.train()
    total = torch.zeros((), device=device)
    n, steps, t0 = 0, len(data), time.time()
    for step, batch in enumerate(data.batches(epoch), start=1):
        x, y = data.prepare(batch)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits = model(x)
        loss = criterion(logits.float(), y)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        total += loss.detach() * x.shape[0]
        n += x.shape[0]
        if log is not None and (step % LOG_EVERY == 0 or step == steps):
            log.info("  epoch %d step %d/%d  loss %.4f  %.1f img/s", epoch, step, steps,
                     float(total) / n, n / (time.time() - t0))
    return float(total) / max(1, n)


@torch.inference_mode()
def validate(model: nn.Module, data: Batches, device: torch.device, amp: bool) -> dict[str, float]:
    """Mean per-image Dice and Dice over non-empty masks only (no loss)."""
    model.eval()
    dices, nonempty = [], []
    for batch in data.batches():
        x, y = data.prepare(batch)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits = model(x)
        dices.append(dice_per_image(logits.float(), y))
        nonempty.append(y.flatten(1).sum(1) > 0)
    d, ne = torch.cat(dices).cpu(), torch.cat(nonempty).cpu()
    return {"val_dice": float(d.mean()),
            "val_dice_nonempty": float(d[ne].mean()) if ne.any() else float("nan")}


# ---------------------------------------------------------------- main loop

def train(cfg: dict[str, Any], run_dir: Path | None = None, datasets: dict[str, Any] | None = None,
          stop_after: int | None = None, keep_last: bool = False) -> str:
    """Train, or resume, one run. Returns "skipped", "interrupted" or "done".

    `datasets` ({"train": ..., "val": ...}) replaces the split's data, and
    `stop_after` returns after that many completed epochs as if the process
    had been killed; both exist for the resume test, which also keeps last.pt
    of finished runs (`keep_last`) to compare them.
    """
    run_dir = Path(run_dir) if run_dir is not None else default_run_dir(cfg)
    run_dir.mkdir(parents=True, exist_ok=True)
    log = get_logger(f"train:{run_dir.parent.name}/{run_dir.name}", run_dir / "train.log")
    if (run_dir / "DONE").exists():
        log.info("DONE exists in %s; skipping", run_dir)
        return "skipped"

    last_path, cfg_path = run_dir / "last.pt", run_dir / "config.yaml"
    resuming = last_path.exists()
    if cfg_path.exists():
        blocking, allowed = config_diff(yaml.safe_load(cfg_path.read_text()), cfg)
        if blocking:
            raise RuntimeError(f"config differs from {cfg_path} in {blocking}; use another run dir "
                               "or delete the old run")
        if allowed:
            log.info("machine-only settings differ from the saved config: %s", allowed)
    else:
        save_config(cfg, cfg_path)

    seed = int(cfg["seed"])
    seed_everything(seed, cfg["deterministic"])
    device = get_device(cfg["device"])
    tc = cfg["train"]
    amp = amp_enabled(device, tc["amp"], tc["amp_mps"])

    train_data, val_data = build_data(cfg, device, datasets)
    steps = len(train_data)
    if steps == 0:
        raise ValueError("training set smaller than one batch")

    model = build_from_config(cfg).to(device)
    criterion = BCEDiceLoss(tc["bce_weight"], tc["dice_weight"])
    optimizer = make_optimizer(model, tc, device)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, partial(warmup_cosine, warmup_steps=tc["warmup_epochs"] * steps,
                           total_steps=tc["max_epochs"] * steps))
    scaler = torch.amp.GradScaler(device.type if amp else "cuda", enabled=amp)

    state = {"epoch": 0, "best_val_dice": -1.0, "best_epoch": 0, "bad_epochs": 0, "wandb_id": None}
    if resuming:
        ckpt = load_checkpoint(last_path)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        state.update(ckpt["state"])
        set_rng_states(ckpt["rng"])
        log.info("resuming %s after epoch %d (best val Dice %.4f at epoch %d)", run_dir,
                 state["epoch"], state["best_val_dice"], state["best_epoch"])
    else:
        log.info("starting %s/%s/seed%d on %s (amp=%s): %d train / %d val images, %d steps per epoch",
                 cfg["split"], cfg["setup"], seed, device, amp, train_data.n_images,
                 val_data.n_images, steps)
    rows = read_log(run_dir / "train_log.csv", state["epoch"])
    write_log(run_dir / "train_log.csv", rows)

    wandb_run = None
    if tc["wandb"]:
        import wandb  # optional dependency, imported only when asked for
        state["wandb_id"] = state["wandb_id"] or wandb.util.generate_id()
        wandb_run = wandb.init(project="polyp-uncertainty", id=state["wandb_id"], resume="allow",
                               name=f"{cfg['split']}/{cfg['setup']}/seed{seed}", config=_to_plain(cfg))

    stopped = state["bad_epochs"] >= tc["patience"]
    while state["epoch"] < tc["max_epochs"] and not stopped:
        epoch = state["epoch"] + 1
        t0 = time.time()
        train_loss = train_one_epoch(model, train_data, epoch, criterion, optimizer, scheduler, scaler,
                                     device, amp, log)
        lr = optimizer.param_groups[0]["lr"]  # at the end of the epoch
        val = validate(model, val_data, device, amp)

        improved = val["val_dice"] > state["best_val_dice"]
        if improved:
            state.update(best_val_dice=val["val_dice"], best_epoch=epoch, bad_epochs=0)
            atomic_save(model.state_dict(), run_dir / "best.pt")  # weights only
        else:
            state["bad_epochs"] += 1
        state["epoch"] = epoch
        stopped = state["bad_epochs"] >= tc["patience"]
        atomic_save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                     "state": dict(state), "rng": get_rng_states()}, last_path)

        row = {"epoch": epoch, "lr": f"{lr:.3e}", "train_loss": f"{train_loss:.5f}",
               "val_dice": f"{val['val_dice']:.5f}",
               "val_dice_nonempty": f"{val['val_dice_nonempty']:.5f}",
               "best_val_dice": f"{state['best_val_dice']:.5f}", "seconds": f"{time.time() - t0:.1f}"}
        rows.append(row)
        write_log(run_dir / "train_log.csv", rows)
        log.info("epoch %d/%d  train %.4f  val dice %.4f (non-empty %.4f)  best %.4f@%d  %.0fs%s",
                 epoch, tc["max_epochs"], train_loss, val["val_dice"],
                 val["val_dice_nonempty"], state["best_val_dice"], state["best_epoch"],
                 time.time() - t0, "  *" if improved else "")
        if wandb_run is not None:
            wandb_run.log({k: float(v) for k, v in row.items() if k != "epoch"}, step=epoch)
        if stop_after is not None and epoch >= stop_after and not stopped and epoch < tc["max_epochs"]:
            return "interrupted"

    if stopped:
        log.info("early stop: no improvement for %d epochs", tc["patience"])

    # Temperature on validation logits of the best model (dropout off).
    model.load_state_dict(load_weights(run_dir / "best.pt"))
    logits, masks = collect_logits(model, prepared(val_data), device)
    report = temperature_report(logits, masks)
    report["best_epoch"] = state["best_epoch"]
    save_temperature(report, run_dir / "temperature.json")
    log.info("temperature T=%.4f  val BCE %.4f -> %.4f  val ECE %.4f -> %.4f", report["temperature"],
             report["val_bce_raw"], report["val_bce_ts"], report["val_ece_raw"], report["val_ece_ts"])

    (run_dir / "DONE").write_text(json.dumps({
        "finished": datetime.now().isoformat(timespec="seconds"),
        "epochs": state["epoch"], "best_epoch": state["best_epoch"],
        "best_val_dice": state["best_val_dice"], "temperature": report["temperature"],
        "early_stopped": stopped}, indent=2) + "\n")
    # last.pt (model + optimizer + RNG, ~3x best.pt) is only for resuming; a
    # DONE run is never resumed, so it is deleted (to save disk space).
    if not keep_last:
        last_path.unlink(missing_ok=True)
    if wandb_run is not None:
        wandb_run.summary.update({"best_val_dice": state["best_val_dice"], "temperature": report["temperature"]})
        wandb_run.finish()
    log.info("DONE: best val Dice %.4f at epoch %d", state["best_val_dice"], state["best_epoch"])
    return "done"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--split", required=True)
    p.add_argument("--setup", required=True, help="plain | photometric | fourier")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--machine", default=None, help="mac | colab | explorer (default: $POLYP_MACHINE)")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides, e.g. train.max_epochs=2")
    p.add_argument("--run-dir", type=Path, default=None, help="override runs/{split}/{setup}/seed{seed}")
    args = p.parse_args()
    cfg = load_config(args.setup, args.machine, args.set + [f"split={args.split}", f"seed={args.seed}"])
    train(cfg, args.run_dir)


if __name__ == "__main__":
    main()
