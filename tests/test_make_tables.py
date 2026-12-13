"""Report tables are copied faithfully from metrics.csv."""

from __future__ import annotations

import pandas as pd
import pytest

from scripts.make_tables import (FULL, LOCO, baselines, fmt, fmt_pm, full_table, headers, loco_summary,
                                 ordered, pranet_dice)

SETUPS = ["plain", "fourier"]
TESTS = {"Kvasir": "in_distribution", "ETIS": "unseen"}


def metrics(rows: list[dict]) -> pd.DataFrame:
    base = {c: 0.5 for c in FULL} | {"n": 10, "n_gt_empty": 1, "n_missed": 2}
    return pd.DataFrame([base | r for r in rows])


def test_fmt():
    assert fmt(0.12345, 3) == "0.123"
    assert fmt(-0.5, 2) == "$-$0.50"
    assert fmt(0.0123, 2, 100) == "1.23"
    assert fmt(7.0, 0) == "7"
    assert fmt(float("nan"), 3) == "--"
    assert fmt_pm(0.774, 0.101, 3) == "0.774{\\tiny$\\pm$.101}"


def test_headers_group_primary_and_peak():
    top, names = headers(["dice", "spearman", "spearman_peak", "aurc", "e_aurc", "e_aurc_peak"], 3)
    assert names == ["Dice", "prim.", "peak", "AURC", "prim.", "peak"]
    assert "\\multicolumn{2}{c}{$\\rho$}" in top and "\\cmidrule(lr){5-6}" in top
    assert "\\cmidrule(lr){8-9}" in top and top.startswith("& & & ")


def test_ordered_follows_grid_and_drops_missing():
    df = metrics([{"setup": s, "method": m, "variant": v}
                  for s, m, v in [("fourier", "tta", "ts"), ("plain", "single", "raw"), ("plain", "ensemble", "ts")]])
    got = [tuple(r) for r in ordered(df, SETUPS)[["setup", "method", "variant"]].values]
    assert got == [("plain", "single", "raw"), ("plain", "ensemble", "ts"), ("fourier", "tta", "ts")]


def test_loco_summary_mean_and_sample_std():
    folds = ["loco_C3", "loco_C1", "loco_C6"]
    rows = [{"split": f, "test_set": f[-2:], "setup": "plain", "method": "single", "variant": "raw", "dice": d}
            for f, d in zip(folds, [0.7, 0.8, 0.9], strict=True)]
    df, tex = loco_summary(metrics(rows), folds, SETUPS)
    assert df["dice_mean"].iloc[0] == pytest.approx(0.8)
    assert df["dice_std"].iloc[0] == pytest.approx(0.1)  # ddof = 1
    assert set(f"{c}_mean" for c in LOCO) <= set(df.columns)
    assert "0.800{\\tiny$\\pm$.100}" in tex and "C3, C1, C6" in tex


def test_loco_summary_refuses_missing_fold():
    rows = [{"split": "loco_C3", "test_set": "C3", "setup": "plain", "method": "single", "variant": "raw"}]
    with pytest.raises(ValueError):
        loco_summary(metrics(rows), ["loco_C3", "loco_C1"], SETUPS)


def test_full_table_escapes_split_and_keeps_values():
    rows = [{"split": "loco_C1", "test_set": "C1", "setup": "plain", "method": m, "variant": "raw", "dice": d}
            for m, d in [("single", 0.72), ("tta", 0.769)]]
    df, tex = full_table(metrics(rows), "loco_C1", "C1", SETUPS, "unseen center")
    assert list(df["dice"]) == [0.72, 0.769]
    assert "loco\\_C1" in tex and "0.720" in tex and "0.769" in tex


def test_pranet_tables_keep_test_sets_apart_and_match_metrics():
    rows = []
    for setup, method in [("plain", "single"), ("plain", "ensemble"), ("fourier", "single"), ("PraNet", "single")]:
        for i, t in enumerate(TESTS):
            rows.append({"split": "pranet", "test_set": t, "setup": setup, "method": method, "variant": "raw",
                         "dice": 0.9 - 0.2 * i, "spearman": -0.5, "e_aurc": 0.01})
    m = metrics(rows)
    d, tex = pranet_dice(m, TESTS, SETUPS + ["PraNet"])
    assert list(d.columns[-2:]) == ["Kvasir", "ETIS"]  # in-distribution first, never averaged together
    assert "In-distribution" in tex and "Unseen" in tex and "mean" not in tex.lower()
    speed = pd.DataFrame([{"model": "U-Net (ours)", "method": "single", "images_per_s": 70.0},
                          {"model": "U-Net (ours)", "method": "ensemble", "images_per_s": 23.5},
                          {"model": "PraNet", "method": "single", "images_per_s": 44.8}])
    b, tex = baselines(m, speed, TESTS)
    etis = b[(b.metric == "dice") & (b.test_set == "ETIS")].iloc[0]
    assert etis["PraNet/single"] == pytest.approx(0.7)
    assert b[b.metric == "images_per_s"].iloc[0]["plain/ensemble"] == 23.5
    assert "PolypPVT/single" not in b.columns  # baselines without predictions are left out, not shown empty
    assert "& Test set & Plain & Fourier & Plain ens. & PraNet \\\\" in tex
