"""The training grid from `configs/grid.yaml`.

One place defines which splits, setups and seeds are trained, and in which
order, so the grid runner, the inference script (which setups have an
ensemble, and of how many seeds) and the benchmark cannot disagree.

Seeds are per setup and the same on every split (seeds 0-2 for
`plain`, seed 0 for the others). Splits come in ordered blocks; the launch
order is, block by block, every seed-0 run (split, then setup order) and
then the extra seeds (seed, split, setup order).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.utils.config import CONFIG_DIR, read_yaml

KNOWN_SPLITS = ["pranet"] + [f"loco_C{i}" for i in range(1, 7)]  # the split JSONs in splits/


@dataclass(frozen=True)
class Stage:
    """A group of runs in launch order, e.g. block 1's seed-0 runs."""
    name: str
    runs: tuple[tuple[str, str, int], ...]   # (split, setup, seed)


@dataclass(frozen=True)
class Grid:
    setups: tuple[str, ...]
    seeds: dict[str, tuple[int, ...]]        # setup -> seeds
    blocks: tuple[tuple[str, ...], ...]      # ordered groups of splits

    @property
    def splits(self) -> tuple[str, ...]:
        return tuple(sp for block in self.blocks for sp in block)

    def seeds_of(self, setup: str) -> tuple[int, ...]:
        if setup not in self.seeds:
            raise KeyError(f"{setup!r} is not in the grid ({list(self.seeds)})")
        return self.seeds[setup]

    def ensemble_setups(self) -> tuple[str, ...]:
        """Setups trained with more than one seed (they get the `ensemble` method)."""
        return tuple(se for se in self.setups if len(self.seeds[se]) > 1)

    def stages(self) -> list[Stage]:
        out = []
        for k, block in enumerate(self.blocks, start=1):
            first = tuple((sp, se, 0) for sp in block for se in self.setups)
            extra = tuple((sp, se, s) for s in sorted({s for se in self.setups for s in self.seeds[se]} - {0})
                          for sp in block for se in self.setups if s in self.seeds[se])
            out.append(Stage(f"block {k} seed 0 ({', '.join(block)})", first))
            if extra:
                out.append(Stage(f"block {k} extra seeds ({', '.join(block)})", extra))
        return out

    def runs(self) -> list[tuple[str, str, int]]:
        return [r for st in self.stages() for r in st.runs]

    def n_runs(self) -> int:
        return len(self.splits) * sum(len(s) for s in self.seeds.values())


def load_grid(path: Path | None = None, config_dir: Path = CONFIG_DIR) -> Grid:
    """Read and check the grid file (default `configs/grid.yaml`)."""
    path = Path(path) if path is not None else config_dir / "grid.yaml"
    raw = read_yaml(path)
    setups = tuple(raw["setups"])
    seeds = {str(k): tuple(int(s) for s in v) for k, v in raw["seeds"].items()}
    blocks = tuple(tuple(str(sp) for sp in b) for b in raw["blocks"])
    if not setups or len(set(setups)) != len(setups):
        raise ValueError(f"setups must be unique and non-empty (got {list(setups)})")
    for se in setups:
        if not (config_dir / "setups" / f"{se}.yaml").exists():
            raise ValueError(f"grid setup {se!r} has no configs/setups/{se}.yaml")
    if set(seeds) != set(setups):
        raise ValueError(f"seeds must list exactly the setups {list(setups)} (got {list(seeds)})")
    for se, ss in seeds.items():
        if not ss or len(set(ss)) != len(ss) or min(ss) < 0 or 0 not in ss:
            raise ValueError(f"{se}: seeds must be unique, non-negative and include 0 (got {list(ss)})")
    splits = [sp for b in blocks for sp in b]
    if not splits or any(not b for b in blocks) or len(set(splits)) != len(splits):
        raise ValueError(f"blocks must be non-empty and name each split once (got {[list(b) for b in blocks]})")
    for sp in splits:
        if sp not in KNOWN_SPLITS:
            raise ValueError(f"grid split {sp!r} is not one of {KNOWN_SPLITS}")
    return Grid(setups, seeds, blocks)
