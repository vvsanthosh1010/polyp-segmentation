"""YAML configs: base + setup + machine + command-line overrides.

Merge order (later wins): `configs/base.yaml` -> `configs/setups/{setup}.yaml`
-> `configs/machines/{machine}.yaml` -> `key.sub=value` overrides.

Merging is *strict*: an override may only set keys that already exist in
base.yaml. A typo such as `trian.lr=1e-3` then raises instead of being silently
ignored, which matters when the whole grid is launched from the same config.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"
MACHINE_ENV_VAR = "POLYP_MACHINE"

Config = dict[str, Any]


def deep_merge(base: Config, override: Config, strict: bool = True, _prefix: str = "") -> Config:
    """Return a new dict: `override` merged into `base`.

    Nested dicts merge key by key; any other value (including lists) is
    replaced. With `strict`, keys missing from `base` raise KeyError.
    """
    merged = copy.deepcopy(base)
    for key, value in override.items():
        full_key = f"{_prefix}{key}"
        if key not in merged:
            if strict:
                raise KeyError(f"unknown config key {full_key!r} (not in base.yaml)")
            merged[key] = copy.deepcopy(value)
        elif isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = deep_merge(merged[key], value, strict, f"{full_key}.")
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def parse_overrides(items: list[str]) -> Config:
    """Turn ["train.lr=3.0e-4", "data.num_workers=0"] into a nested dict.

    Values are parsed as YAML, so numbers, booleans, null and lists work.
    Note: YAML 1.1 reads `1e-4` as a string; write `1.0e-4`.
    """
    result: Config = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"override {item!r} must look like key.sub=value")
        dotted, raw = item.split("=", 1)
        keys = dotted.strip().split(".")
        node = result
        for key in keys[:-1]:
            node = node.setdefault(key, {})
        node[keys[-1]] = yaml.safe_load(raw)
    return result


def read_yaml(path: Path) -> Config:
    """Read one YAML file; an empty file gives {}."""
    with Path(path).open() as f:
        return yaml.safe_load(f) or {}


def load_config(
    setup: str | None = None,
    machine: str | None = None,
    overrides: list[str] | None = None,
    config_dir: Path = CONFIG_DIR,
) -> Config:
    """Build the resolved config for one run.

    Args:
        setup: name of a file in `configs/setups/` (plain, photometric, fourier).
        machine: name of a file in `configs/machines/` (mac, colab, explorer).
            Defaults to the POLYP_MACHINE environment variable; if neither is
            given, no machine file is applied.
        overrides: `key.sub=value` strings, applied last.
        config_dir: folder holding base.yaml, setups/ and machines/ (tests
            point this at a temporary folder).

    Path entries under `paths:` that are relative are resolved against the
    repository root and returned as `pathlib.Path`.
    """
    cfg = read_yaml(config_dir / "base.yaml")
    if setup is not None:
        cfg = deep_merge(cfg, read_yaml(config_dir / "setups" / f"{setup}.yaml"))
        cfg["setup"] = setup
    machine = machine or os.environ.get(MACHINE_ENV_VAR)
    if machine:
        cfg = deep_merge(cfg, read_yaml(config_dir / "machines" / f"{machine}.yaml"))
        cfg["machine"] = machine
    if overrides:
        cfg = deep_merge(cfg, parse_overrides(overrides))
    root = config_dir.resolve().parent
    cfg["paths"] = {
        k: (Path(v) if Path(v).is_absolute() else root / v) for k, v in cfg.get("paths", {}).items()
    }
    return cfg


def _to_plain(obj: Any) -> Any:
    """Convert Paths (and nested containers) to YAML-safe types."""
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {k: _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_plain(v) for v in obj]
    return obj


def save_config(cfg: Config, path: Path) -> None:
    """Write the resolved config (saved next to every checkpoint)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        yaml.safe_dump(_to_plain(cfg), f, sort_keys=False)
