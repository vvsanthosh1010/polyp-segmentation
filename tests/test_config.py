"""Config merging (base -> setup -> machine -> overrides)."""

from pathlib import Path

import pytest
import yaml

from src.utils.config import CONFIG_DIR, deep_merge, load_config, parse_overrides, save_config


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data))


@pytest.fixture
def config_dir(tmp_path: Path) -> Path:
    """A small, self-contained config folder so tests don't depend on real values."""
    d = tmp_path / "configs"
    _write(d / "base.yaml", {
        "setup": "plain",
        "machine": None,
        "paths": {"runs": "runs", "data": "/abs/data"},
        "data": {"num_workers": 4, "image_size": 352},
        "train": {"batch_size": 16, "lr": 1.0e-4, "scale": [0.9, 1.1]},
        "augment": {"fourier": {"enabled": False, "beta": 0.05}},
    })
    _write(d / "setups" / "fourier.yaml", {"augment": {"fourier": {"enabled": True}}})
    _write(d / "machines" / "small.yaml", {"data": {"num_workers": 0}, "train": {"batch_size": 8}})
    _write(d / "machines" / "typo.yaml", {"trian": {"batch_size": 8}})
    return d


def test_deep_merge_keeps_siblings_and_replaces_lists() -> None:
    base = {"a": {"x": 1, "y": 2}, "l": [1, 2, 3]}
    merged = deep_merge(base, {"a": {"y": 20}, "l": [9]})
    assert merged == {"a": {"x": 1, "y": 20}, "l": [9]}
    assert base == {"a": {"x": 1, "y": 2}, "l": [1, 2, 3]}  # input untouched


def test_deep_merge_strict_rejects_unknown_keys() -> None:
    with pytest.raises(KeyError, match="a.z"):
        deep_merge({"a": {"x": 1}}, {"a": {"z": 1}})
    assert deep_merge({"a": 1}, {"b": 2}, strict=False) == {"a": 1, "b": 2}


def test_machine_override_merges_only_what_it_sets(config_dir: Path) -> None:
    cfg = load_config(machine="small", config_dir=config_dir)
    assert cfg["data"] == {"num_workers": 0, "image_size": 352}
    assert cfg["train"]["batch_size"] == 8
    assert cfg["train"]["lr"] == pytest.approx(1.0e-4)  # untouched sibling
    assert cfg["machine"] == "small"


def test_merge_order_setup_then_machine_then_cli(config_dir: Path) -> None:
    cfg = load_config(
        setup="fourier", machine="small",
        overrides=["train.batch_size=4", "augment.fourier.beta=0.1"],
        config_dir=config_dir,
    )
    assert cfg["setup"] == "fourier"
    assert cfg["augment"]["fourier"] == {"enabled": True, "beta": 0.1}
    assert cfg["train"]["batch_size"] == 4  # CLI beats machine file
    assert cfg["data"]["num_workers"] == 0  # machine file beats base


def test_machine_from_environment(config_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POLYP_MACHINE", "small")
    assert load_config(config_dir=config_dir)["train"]["batch_size"] == 8
    monkeypatch.delenv("POLYP_MACHINE")
    assert load_config(config_dir=config_dir)["train"]["batch_size"] == 16


def test_typo_in_machine_file_raises(config_dir: Path) -> None:
    with pytest.raises(KeyError, match="trian"):
        load_config(machine="typo", config_dir=config_dir)


def test_paths_resolved_against_repo_root(config_dir: Path) -> None:
    cfg = load_config(config_dir=config_dir)
    assert cfg["paths"]["runs"] == config_dir.resolve().parent / "runs"
    assert cfg["paths"]["data"] == Path("/abs/data")


def test_parse_overrides_types() -> None:
    parsed = parse_overrides(["a.b=3", "a.c=1.0e-4", "d=true", "e=[1, 2]", "f=null"])
    assert parsed == {"a": {"b": 3, "c": 1.0e-4}, "d": True, "e": [1, 2], "f": None}
    with pytest.raises(ValueError):
        parse_overrides(["no_equals_sign"])


def test_save_and_reload_roundtrip(config_dir: Path, tmp_path: Path) -> None:
    cfg = load_config(setup="fourier", machine="small", config_dir=config_dir)
    out = tmp_path / "run" / "config.yaml"
    save_config(cfg, out)
    reloaded = yaml.safe_load(out.read_text())
    assert reloaded["paths"]["runs"] == str(cfg["paths"]["runs"])
    assert reloaded["augment"] == cfg["augment"]


@pytest.mark.parametrize("setup", ["plain", "photometric", "fourier"])
@pytest.mark.parametrize("machine", [None, "mac", "colab", "explorer"])
def test_real_configs_load(setup: str, machine: str | None, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every real setup x machine combination merges without unknown keys."""
    monkeypatch.delenv("POLYP_MACHINE", raising=False)
    cfg = load_config(setup=setup, machine=machine, config_dir=CONFIG_DIR)
    assert cfg["setup"] == setup
    assert isinstance(cfg["train"]["lr"], float)  # guards against the 1e-4-as-string trap
    assert isinstance(cfg["train"]["weight_decay"], float)
