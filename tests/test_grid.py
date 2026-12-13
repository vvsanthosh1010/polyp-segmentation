"""Grid enumeration (configs/grid.yaml), shards, --splits, run states, status table."""

import os
import time
from pathlib import Path

import pytest

from scripts.run_grid import BUSY_SECONDS, Run, all_runs, run_state, shard_runs, status_table
from src.utils.grid import load_grid

N_RUNS = 20  # seed 0 of 4 splits x 3 setups + plain seeds 1-2 on 4 splits
CORE = ("pranet", "loco_C3", "loco_C1")


def test_grid_file_is_plan_d() -> None:
    grid = load_grid()
    assert grid.splits == CORE + ("loco_C6",)
    assert grid.setups == ("plain", "photometric", "fourier")
    assert grid.seeds == {"plain": (0, 1, 2), "photometric": (0,), "fourier": (0,)}
    assert grid.ensemble_setups() == ("plain",)
    assert grid.n_runs() == N_RUNS


def test_20_unique_runs() -> None:
    runs = all_runs()
    assert len(runs) == N_RUNS == len(set(runs))
    assert sum(r.seed == 0 for r in runs) == 12
    assert {r.setup for r in runs if r.seed > 0} == {"plain"}
    assert {(r.split, r.seed) for r in runs if r.seed > 0} == {(sp, s) for sp in CORE + ("loco_C6",) for s in (1, 2)}


def test_launch_order_core_block_first_third_fold_last() -> None:
    names = [st.name for st in load_grid().stages()]
    assert len(names) == 4
    runs = all_runs()
    # (1) seed 0 of pranet and the two core folds, (2) their plain seeds 1-2,
    # (3) the third fold's seed 0, then its plain seeds 1-2.
    assert [(r.split, r.seed) for r in runs[:9]] == [(sp, 0) for sp in CORE for _ in range(3)]
    assert {(r.split, r.setup, r.seed) for r in runs[9:15]} == {(sp, "plain", s) for sp in CORE for s in (1, 2)}
    assert [(r.split, r.seed) for r in runs[15:18]] == [("loco_C6", 0)] * 3
    assert [(r.split, r.setup, r.seed) for r in runs[18:]] == [("loco_C6", "plain", 1), ("loco_C6", "plain", 2)]


@pytest.mark.parametrize("n", [1, 2, 3, 4, 7])
def test_shards_partition_the_grid(n: int) -> None:
    shards = [shard_runs(f"{i}/{n}") for i in range(n)]
    flat = [r for s in shards for r in s]
    assert len(flat) == N_RUNS and set(flat) == set(all_runs())  # nothing missing, nothing twice
    for a in range(n):
        for b in range(a + 1, n):
            assert not set(shards[a]) & set(shards[b])


def test_splits_filter() -> None:
    runs = all_runs(splits=["loco_C3", "pranet"])
    assert len(runs) == 10 and {r.split for r in runs} == {"pranet", "loco_C3"}
    shards = [shard_runs(f"{i}/3", splits=["loco_C3"]) for i in range(3)]
    assert sorted(r.name for s in shards for r in s) == sorted(r.name for r in all_runs(splits=["loco_C3"]))
    with pytest.raises(ValueError, match="loco_C2"):
        all_runs(splits=["loco_C2"])  # a valid split, but not in the grid


def test_bad_shard_rejected() -> None:
    for bad in ("2/2", "-1/3", "0/0"):
        with pytest.raises(ValueError):
            shard_runs(bad)


def test_run_states(tmp_path: Path) -> None:
    d = Run("pranet", "plain", 0).dir(tmp_path)
    assert run_state(d) == "todo"
    d.mkdir(parents=True)
    (d / "last.pt").write_bytes(b"x")
    assert run_state(d) == "partial"
    (d / "RUNNING").write_text("host")
    assert run_state(d) == "busy"
    old = time.time() - BUSY_SECONDS - 60          # a stale lock from a killed job
    for f in ("RUNNING", "last.pt"):
        os.utime(d / f, (old, old))
    assert run_state(d) == "partial"
    (d / "DONE").write_text("{}")
    assert run_state(d) == "done"


def test_status_table_counts(tmp_path: Path) -> None:
    for seed in (0, 1):
        d = Run("pranet", "plain", seed).dir(tmp_path)
        d.mkdir(parents=True)
        (d / "DONE").write_text("{}")
    d = Run("loco_C3", "fourier", 0).dir(tmp_path)
    d.mkdir(parents=True)
    (d / "last.pt").write_bytes(b"x")
    table = status_table(tmp_path)
    assert "| pranet | 2/3 | 0/1 | 0/1 |" in table
    assert "| loco_C3 | 0/3 | 0/1 | 0/1 +1p |" in table
    assert "loco_C2" not in table
    assert f"2/{N_RUNS} done" in table
    only = status_table(tmp_path, splits=["pranet"])
    assert "loco_C3" not in only and "2/5 done" in only


def test_grid_validation(tmp_path: Path) -> None:
    from src.utils.config import CONFIG_DIR
    (tmp_path / "setups").symlink_to(CONFIG_DIR / "setups")
    ok = "setups: [plain]\nseeds:\n  plain: [0]\nblocks:\n  - [pranet]\n"
    (tmp_path / "grid.yaml").write_text(ok)
    assert load_grid(config_dir=tmp_path).n_runs() == 1
    bad = {
        ok.replace("[pranet]", "[loco_C9]"): "not one of",
        ok.replace("plain: [0]", "plain: [1, 2]"): "include 0",
        ok.replace("plain: [0]", "plain: [0, 0]"): "unique",
        ok.replace("[pranet]", "[pranet, pranet]"): "each split once",
        ok.replace("plain: [0]", "fourier: [0]"): "exactly the setups",
        ok.replace("[plain]\n", "[mixstyle]\n").replace("plain: [0]", "mixstyle: [0]"): "mixstyle",
    }
    for text, msg in bad.items():
        (tmp_path / "grid.yaml").write_text(text)
        with pytest.raises(ValueError, match=msg):
            load_grid(config_dir=tmp_path)


def test_stage_inference_methods(monkeypatch: pytest.MonkeyPatch) -> None:
    """After a seed-0 stage: single, MC dropout, TTA per (split, setup); after an
    extra-seeds stage: the ensemble only, once per (split, setup)."""
    import scripts.run_grid as rg
    calls = []
    monkeypatch.setattr(rg.subprocess, "call", lambda cmd, cwd=None: calls.append(cmd) or 0)
    first, extra = load_grid().stages()[:2]
    assert rg.stage_inference(first, "mac", ["paths.runs=/x"]) == 0
    assert len(calls) == 9 and all(c[c.index("--methods") + 1:c.index("--machine")] == ["single", "mc_dropout", "tta"]
                                   for c in calls)
    assert calls[0][-2:] == ["--set", "paths.runs=/x"]
    calls.clear()
    assert rg.stage_inference(extra, "mac", []) == 0
    assert len(calls) == 3                                   # pranet, loco_C3, loco_C1 plain: one call each
    assert all(c[c.index("--methods") + 1] == "ensemble" and c[c.index("--setup") + 1] == "plain" for c in calls)


def test_predictions_table(tmp_path: Path) -> None:
    from scripts.run_grid import predictions_table
    from src.uncertainty.predictions import prediction_path
    from src.utils import load_config
    cfg = load_config(overrides=[f"paths.predictions={tmp_path}"])
    for ts in ("Kvasir", "ClinicDB", "ColonDB", "ETIS", "CVC300"):
        for v in ("raw", "ts"):
            path = prediction_path(tmp_path, "pranet", "plain", "single", v, ts)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"x")
    prediction_path(tmp_path, "pranet", "plain", "tta", "raw", "Kvasir").parent.mkdir(parents=True)
    table = predictions_table(cfg)
    assert "| pranet | s/smte | -/smt | -/smt |" in table   # tta incomplete -> not counted
