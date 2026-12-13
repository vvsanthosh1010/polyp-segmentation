"""The training grid (runs listed in configs/grid.yaml).

    caffeinate -dims python scripts/run_grid.py --machine mac   # the whole grid on the Mac, kept awake
    python scripts/run_grid.py --machine mac --splits pranet loco_C3   # only these splits
    python scripts/run_grid.py --status [--machine colab]       # progress table
    python scripts/run_grid.py --list --shard 0/2               # runs of one shard, with indices
    python scripts/run_grid.py --count --shard 0/2              # number of runs in a shard (for sbatch --array)
    python scripts/run_grid.py --machine colab --shard 1/2      # train every unfinished run of shard 1/2
    python scripts/run_grid.py --machine explorer --shard 0/2 --index 7   # train only run 7 of shard 0/2

Run order (configs/grid.yaml, src/utils/grid.py), block by block:
  1. every seed-0 run of the block's splits;
  2. inference (single, MC dropout, TTA; raw and ts) for each (split, setup)
     of the block whose seed 0 is DONE;
  3. the block's extra seeds (plain seeds 1-2);
  4. ensemble inference for those (split, setup).
Block 1 is pranet + the two core LOCO folds, block 2 the third fold. Each
inference step is `scripts/run_inference.py` in a subprocess; it skips
prediction files that exist, so a rerun of the whole command after an
interruption (or after everything is done) only does what is missing.
`--no-inference` trains only. --status also shows which methods have every
prediction file.

`--splits` keeps only the named splits (applied before sharding). Shards
and `--index` are for spreading the grid over several machines; a single
machine needs neither. Shards:
run k of that order belongs to shard k mod n, so `--shard i/n` for
i = 0..n-1 partitions the runs (no overlap, none missing) and every shard
starts with seed-0 runs. Different machines take different shards; use the
same `--splits` (or none) on all of them, since it changes the shards.
`--index k` picks the k-th run *within* the shard: one Slurm array task per
run (scripts/slurm/train_array.sbatch), so every job fits the 8 h limit.

Each run is `python -m src.train` in a subprocess (a crash or out-of-memory
error ends that run only). Finished runs (DONE) are skipped; interrupted
runs resume from last.pt. A RUNNING lock file marks a run in progress; a run
whose lock or last.pt changed in the last 30 minutes is skipped as "busy
elsewhere", so a resubmitted job never trains a run twice at the same time.
--status counts what is in *this machine's* runs directory.
"""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.data.dataset import load_split  # noqa: E402
from src.uncertainty.methods import VARIANTS  # noqa: E402
from src.uncertainty.predictions import prediction_path  # noqa: E402
from src.utils import load_config  # noqa: E402
from src.utils.grid import Grid, Stage, load_grid  # noqa: E402

BUSY_SECONDS = 30 * 60


@dataclass(frozen=True)
class Run:
    split: str
    setup: str
    seed: int

    @property
    def name(self) -> str:
        return f"{self.split}/{self.setup}/seed{self.seed}"

    def dir(self, runs_dir: Path) -> Path:
        return Path(runs_dir) / self.split / self.setup / f"seed{self.seed}"


def all_runs(grid: Grid | None = None, splits: list[str] | None = None) -> list[Run]:
    """The grid's runs in launch order, optionally only those of `splits`."""
    grid = grid or load_grid()
    if splits:
        unknown = sorted(set(splits) - set(grid.splits))
        if unknown:
            raise ValueError(f"--splits {unknown} not in the grid {list(grid.splits)}")
    return [Run(sp, se, s) for sp, se, s in grid.runs() if not splits or sp in splits]


def parse_shard(text: str) -> tuple[int, int]:
    i, n = (int(x) for x in text.split("/"))
    if not (n >= 1 and 0 <= i < n):
        raise ValueError(f"bad shard {text!r}; use i/n with 0 <= i < n")
    return i, n


def shard_runs(shard: str = "0/1", grid: Grid | None = None, splits: list[str] | None = None) -> list[Run]:
    i, n = parse_shard(shard)
    return [r for k, r in enumerate(all_runs(grid, splits)) if k % n == i]


def run_state(run_dir: Path, now: float | None = None) -> str:
    """done | busy (lock or checkpoint touched recently) | partial (resumable) | todo."""
    if (run_dir / "DONE").exists():
        return "done"
    now = time.time() if now is None else now
    touched = [p.stat().st_mtime for p in (run_dir / "RUNNING", run_dir / "last.pt") if p.exists()]
    if (run_dir / "RUNNING").exists() and touched and now - max(touched) < BUSY_SECONDS:
        return "busy"
    return "partial" if (run_dir / "last.pt").exists() else "todo"


def status_table(runs_dir: Path, grid: Grid | None = None, splits: list[str] | None = None) -> str:
    """Markdown table: done/total per split x setup, plus busy/partial counts."""
    grid = grid or load_grid()
    lines = ["| Split | " + " | ".join(grid.setups) + " |", "|---|" + "---|" * len(grid.setups)]
    totals = {"done": 0, "busy": 0, "partial": 0, "todo": 0}
    for sp in grid.splits:
        if splits and sp not in splits:
            continue
        cells = []
        for se in grid.setups:
            states = [run_state(Run(sp, se, s).dir(runs_dir)) for s in grid.seeds_of(se)]
            for st in states:
                totals[st] += 1
            extra = "".join(f" +{states.count(k)}{k[0]}" for k in ("busy", "partial") if states.count(k))
            cells.append(f"{states.count('done')}/{len(states)}{extra}")
        lines.append(f"| {sp} | " + " | ".join(cells) + " |")
    n = sum(totals.values())
    lines.append(f"\n{totals['done']}/{n} done, {totals['busy']} busy (b), {totals['partial']} partial (p), "
                 f"{totals['todo']} not started  [{runs_dir}]")
    return "\n".join(lines)


METHOD_LETTERS = {"single": "s", "mc_dropout": "m", "tta": "t", "ensemble": "e"}


def predictions_done(cfg: dict, split: str, setup: str, method: str) -> bool:
    """True if every test set of `split` has both variants of `method`."""
    tests = load_split(cfg["paths"]["splits"], split)["test"]
    return all(prediction_path(cfg["paths"]["predictions"], split, setup, method, v, ts).exists()
               for ts in tests for v in VARIANTS)


def predictions_table(cfg: dict, grid: Grid | None = None, splits: list[str] | None = None) -> str:
    """Markdown table: letters of the methods with all prediction files
    (s single, m mc_dropout, t tta, e ensemble), '-' if none."""
    grid = grid or load_grid()
    lines = ["| Predictions | " + " | ".join(grid.setups) + " |", "|---|" + "---|" * len(grid.setups)]
    for sp in grid.splits:
        if splits and sp not in splits:
            continue
        cells = []
        for se in grid.setups:
            methods = ["single", "mc_dropout", "tta"] + (["ensemble"] if se in grid.ensemble_setups() else [])
            done = "".join(METHOD_LETTERS[m] for m in methods if predictions_done(cfg, sp, se, m))
            cells.append(f"{done or '-'}/{''.join(METHOD_LETTERS[m] for m in methods)}")
        lines.append(f"| {sp} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def stage_inference(stage: Stage, machine: str | None, extra: list[str]) -> int:
    """Inference for the (split, setup) pairs of a finished stage: single, MC
    dropout and TTA after a seed-0 stage, the ensemble after an extra-seeds stage."""
    seed0 = all(seed == 0 for _, _, seed in stage.runs)
    methods = ["single", "mc_dropout", "tta"] if seed0 else ["ensemble"]
    pairs = list(dict.fromkeys((sp, se) for sp, se, _ in stage.runs))
    rc = 0
    for sp, se in pairs:
        cmd = [sys.executable, str(REPO / "scripts" / "run_inference.py"), "--split", sp, "--setup", se,
               "--methods", *methods]
        if machine:
            cmd += ["--machine", machine]
        if extra:
            cmd += ["--set", *extra]
        print(f"[grid] inference {sp}/{se} ({', '.join(methods)})", flush=True)
        code = subprocess.call(cmd, cwd=REPO)
        if code != 0:
            print(f"[grid] inference {sp}/{se} failed with exit code {code}", flush=True)
            rc = 1
    return rc


def train_run(run: Run, machine: str | None, runs_dir: Path, extra: list[str]) -> int:
    """Train one run in a subprocess, holding its RUNNING lock. Returns the exit code."""
    d = run.dir(runs_dir)
    state = run_state(d)
    if state in ("done", "busy"):
        print(f"[grid] {run.name}: {state}, skipping", flush=True)
        return 0
    d.mkdir(parents=True, exist_ok=True)
    lock = d / "RUNNING"
    lock.write_text(f"{socket.gethostname()} pid {os.getpid()} {time.ctime()}\n")
    cmd = [sys.executable, "-m", "src.train", "--split", run.split, "--setup", run.setup,
           "--seed", str(run.seed)]
    if machine:
        cmd += ["--machine", machine]
    if extra:
        cmd += ["--set", *extra]
    print(f"[grid] {run.name}: {'resuming' if state == 'partial' else 'starting'}: {' '.join(cmd)}", flush=True)
    try:
        return subprocess.call(cmd, cwd=REPO)
    finally:
        lock.unlink(missing_ok=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--machine", default=None, help="mac | colab | explorer (default: $POLYP_MACHINE)")
    p.add_argument("--splits", nargs="*", default=None, help="only these splits of configs/grid.yaml")
    p.add_argument("--shard", default="0/1", help="i/n: this worker's share of the grid")
    p.add_argument("--index", type=int, default=None, help="train only the k-th run of the shard (Slurm arrays)")
    p.add_argument("--status", action="store_true")
    p.add_argument("--list", action="store_true")
    p.add_argument("--count", action="store_true")
    p.add_argument("--no-inference", action="store_true", help="train only; no inference after each block")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="passed on to src.train and run_inference.py")
    args = p.parse_args()

    cfg = load_config(machine=args.machine, overrides=args.set)  # same view as src.train
    runs_dir = cfg["paths"]["runs"]
    runs = shard_runs(args.shard, splits=args.splits)
    if args.count:
        print(len(runs))
        return
    if args.status:
        print(status_table(runs_dir, splits=args.splits))
        print()
        print(predictions_table(cfg, splits=args.splits))
        print(f"\n[{cfg['paths']['predictions']}]  s single, m mc_dropout, t tta, e ensemble (plain only)")
        return
    if args.list:
        for k, r in enumerate(runs):
            print(f"{k:3d}  {r.name:28s} {run_state(r.dir(runs_dir))}")
        return
    if args.index is not None:
        if not 0 <= args.index < len(runs):
            sys.exit(f"--index {args.index} out of range: shard {args.shard} has {len(runs)} runs")
        sys.exit(train_run(runs[args.index], args.machine, runs_dir, args.set))
    failed = []
    mine = set(runs)
    for stage in load_grid().stages():
        stage_runs = [r for r in (Run(*x) for x in stage.runs) if r in mine]
        if not stage_runs:
            continue
        print(f"[grid] === {stage.name}: {len(stage_runs)} runs ===", flush=True)
        for r in stage_runs:
            if train_run(r, args.machine, runs_dir, args.set) != 0:
                failed.append(r.name)
        if not args.no_inference:
            done = Stage(stage.name, tuple((r.split, r.setup, r.seed) for r in stage_runs
                                           if run_state(r.dir(runs_dir)) == "done"))
            if done.runs and stage_inference(done, args.machine, args.set) != 0:
                failed.append(f"inference after {stage.name}")
    print(f"[grid] shard {args.shard} finished; failed: {failed or 'none'}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
