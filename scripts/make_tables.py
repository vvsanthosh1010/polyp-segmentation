"""Report tables (CSV + LaTeX booktabs) from results/tables/metrics.csv and speed.csv.

    python scripts/aggregate.py --machine mac      # metrics.csv, per_image.csv (from predictions)
    python scripts/speed_table.py --machine mac    # speed.csv
    python scripts/make_tables.py                  # this script: no model, no predictions, < 1 s

Every number is copied from metrics.csv or speed.csv, which come straight from
prediction files, so each one traces back to a file.

Writes, under results/tables/:
  full/{split}_{test_set}.{csv,tex}  one per split x test set: every setup x method x variant
                                     (plus PraNet and Polyp-PVT on the pranet test sets);
  loco_summary.{csv,tex}             LOCO: mean +- sample std (ddof 1) over the folds;
                                     each fold is one held-out center (per-fold numbers
                                     are in full/);
  pranet_dice.{csv,tex}              Dice per pranet test set (in-distribution and
                                     unseen listed apart, never pooled);
  baselines.{csv,tex}                U-Net vs released baselines: Dice, rho and E-AURC
                                     per pranet test set, and speed;
  size_bins.csv                      from per_image.csv: per split x setup x method x
                                     variant x test set x polyp-size bin (src/eval/size_bins.py):
                                     n, Dice, AURC, E-AURC (primary and peak), missed polyps;
  size_bins_{pranet,loco}.tex        its report view: TS variant, Dice of the three setups
                                     (single pass) and E-AURC of the four plain methods;
  uncertainty_shift.tex              from findings_numbers.csv: does uncertainty rise
                                     at an unseen center, and how many failures does it flag
                                     (plain, single pass, TS; LOCO folds against their
                                     validation sets).
`peak` columns are the secondary image score, next to the primary.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.baselines.models import BASELINES  # noqa: E402
from src.data.dataset import load_split  # noqa: E402
from src.eval.risk_coverage import risk_coverage  # noqa: E402
from src.eval.size_bins import SIZE_BINS, assign_size_bins  # noqa: E402
from src.uncertainty.methods import METHODS, VARIANTS  # noqa: E402
from src.utils import load_config  # noqa: E402
from src.utils.grid import load_grid  # noqa: E402

KEY = ["setup", "method", "variant"]
# column -> (LaTeX header, decimals, scale); ECE shown in percent.
METRICS = {
    "dice": ("Dice", 3, 1), "dice_nonempty": ("Dice$_{\\neq\\emptyset}$", 3, 1), "iou": ("IoU", 3, 1),
    "hd95": ("HD95", 1, 1), "ece": ("ECE\\,(\\%)", 2, 100), "spearman": ("$\\rho$", 2, 1),
    "spearman_peak": ("$\\rho_{\\mathrm{peak}}$", 2, 1), "aurc": ("AURC", 3, 1),
    "e_aurc": ("E-AURC", 3, 1), "e_aurc_peak": ("E-AURC$_{\\mathrm{peak}}$", 3, 1),
    "n_missed": ("Missed", 0, 1),
}
# Primary and peak scores share a header: (group, sub-header).
GROUPS = {"spearman": ("$\\rho$", "prim."), "spearman_peak": ("$\\rho$", "peak"),
          "e_aurc": ("E-AURC", "prim."), "e_aurc_peak": ("E-AURC", "peak")}
FULL = list(METRICS)
LOCO = ["dice", "ece", "spearman", "spearman_peak", "aurc", "e_aurc", "e_aurc_peak"]
NAMES = {"plain": "Plain", "photometric": "Photometric", "fourier": "Fourier", "PraNet": "PraNet",
         "PolypPVT": "Polyp-PVT", "single": "Single", "mc_dropout": "MC dropout", "tta": "TTA",
         "ensemble": "Ensemble", "raw": "raw", "ts": "TS"}


def row_order(setups: list[str]) -> list[tuple[str, str, str]]:
    return [(s, m, v) for s in setups for m in METHODS for v in VARIANTS]


def ordered(df: pd.DataFrame, setups: list[str]) -> pd.DataFrame:
    """Rows in grid order (setup, method, variant); combinations without data are dropped."""
    keys = [k for k in row_order(setups) if k in set(map(tuple, df[KEY].values))]
    return df.set_index(KEY).loc[keys].reset_index()


def tex_escape(text: str) -> str:
    return text.replace("_", "\\_")


def fmt(value: float, decimals: int, scale: float = 1) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "--"
    v = value * scale
    out = f"{int(round(v))}" if decimals == 0 else f"{v:.{decimals}f}"
    return "$-$" + out[1:] if out.startswith("-") else out  # a real minus sign, not a hyphen


def fmt_pm(mean: float, std: float, decimals: int, scale: float = 1) -> str:
    """Mean with a small +- std; the std drops its leading zero (0.101 -> .101) to save width."""
    if math.isnan(mean):
        return "--"
    sd = fmt(std, decimals, scale)
    sd = sd[1:] if sd.startswith("0.") else sd
    return f"{fmt(mean, decimals, scale)}{{\\tiny$\\pm${sd}}}"


def headers(cols: list[str], lead: int) -> tuple[str, list[str]]:
    """Two header rows after `lead` label columns: groups (rho, E-AURC) on top, names below."""
    top, bottom, rules, i = [], [], [], 0
    while i < len(cols):
        if cols[i] in GROUPS:
            name, j = GROUPS[cols[i]][0], i
            while j < len(cols) and cols[j] in GROUPS and GROUPS[cols[j]][0] == name:
                j += 1
            top.append(f"\\multicolumn{{{j - i}}}{{c}}{{{name}}}")
            rules.append(f"\\cmidrule(lr){{{lead + i + 1}-{lead + j}}}")
            bottom += [GROUPS[c][1] for c in cols[i:j]]
            i = j
        else:
            top.append("")
            bottom.append(METRICS[cols[i]][0])
            i += 1
    return "& " * lead + " & ".join(top) + " \\\\ " + " ".join(rules), bottom


def label_cols(df: pd.DataFrame) -> list[list[str]]:
    """Setup / method / variant cells, the setup and method names shown only where they change."""
    out, prev = [], (None, None)
    for s, m, v in df[KEY].values:
        out.append([NAMES[s] if s != prev[0] else "", NAMES[m] if (s, m) != prev else "", NAMES[v]])
        prev = (s, m)
    return out


def latex(header: list[str], rows: list[list[str]], caption: str, label: str, align: str,
          rules_before: set[int] = frozenset(), header_top: str = "", colsep: str = "3pt") -> str:
    """A booktabs table; `rules_before` = row indices that get a \\midrule above them."""
    lines = ["% Generated by scripts/make_tables.py from results/tables/*.csv; do not edit by hand.",
             "\\begin{table}[t]", "\\centering", "\\scriptsize", f"\\setlength{{\\tabcolsep}}{{{colsep}}}",
             f"\\caption{{{caption}}}", f"\\label{{{label}}}", f"\\begin{{tabular}}{{{align}}}", "\\toprule"]
    if header_top:
        lines.append(header_top)
    lines += [" & ".join(header) + " \\\\", "\\midrule"]
    for i, r in enumerate(rows):
        if i in rules_before:
            lines.append("\\midrule")
        lines.append(" & ".join(r) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def setup_breaks(df: pd.DataFrame) -> set[int]:
    s = list(df["setup"])
    return {i for i in range(1, len(s)) if s[i] != s[i - 1]}


def full_table(m: pd.DataFrame, split: str, ts: str, setups: list[str], tag: str) -> tuple[pd.DataFrame, str]:
    df = ordered(m[(m.split == split) & (m.test_set == ts)], setups)
    rows = [lab + [fmt(r[c], METRICS[c][1], METRICS[c][2]) for c in FULL]
            for lab, (_, r) in zip(label_cols(df), df.iterrows(), strict=True)]
    n, n_empty = int(df["n"].iloc[0]), int(df["n_gt_empty"].iloc[0])
    cap = (f"{tex_escape(split)}, test set {ts} ({tag}; {n} images, {n_empty} with empty ground truth). "
           "Dice/IoU at $p\\geq0.5$; Dice$_{\\neq\\emptyset}$ over non-empty ground truth; HD95 in pixels at "
           "352$\\times$352; $\\rho$ = Spearman (image uncertainty, Dice), lower is better; AURC and E-AURC "
           "lower is better; prim./peak = primary/secondary image score; Missed = empty prediction on a polyp. "
           "raw: $T=1$; TS: temperature-scaled.")
    top, names = headers(FULL, 3)
    tex = latex(["Setup", "Method", ""] + names, rows, cap, f"tab:full_{split}_{ts}", "lll" + "r" * len(FULL),
                setup_breaks(df), top, colsep="2pt")
    return df[KEY + ["n", "n_gt_empty"] + FULL], tex


def loco_summary(m: pd.DataFrame, folds: list[str], setups: list[str]) -> tuple[pd.DataFrame, str]:
    d = m[m.split.isin(folds)]
    counts = d.groupby(KEY)["split"].nunique()
    if (counts != len(folds)).any():
        raise ValueError(f"not every row has all folds {folds}: {counts[counts != len(folds)].to_dict()}")
    agg = d.groupby(KEY)[LOCO].agg(["mean", "std"])
    agg.columns = [f"{c}_{s}" for c, s in agg.columns]
    agg = ordered(agg.reset_index(), setups)
    rows = [lab + [fmt_pm(r[f"{c}_mean"], r[f"{c}_std"], METRICS[c][1], METRICS[c][2]) for c in LOCO]
            for lab, (_, r) in zip(label_cols(agg), agg.iterrows(), strict=True)]
    held = ", ".join(f.replace("loco_", "") for f in folds)
    cap = (f"Leave-one-center-out on PolypGen: mean and, small, sample standard deviation over the {len(folds)} folds "
           f"(held-out centers {held}); each fold is tested on its held-out center only. Per-fold numbers, with "
           "IoU and HD95, are in \\texttt{results/tables/metrics.csv}.")
    top, names = headers(LOCO, 3)
    tex = latex(["Setup", "Method", ""] + names, rows, cap, "tab:loco_summary", "lll" + "r" * len(LOCO),
                setup_breaks(agg), top)
    return agg, tex


def pranet_dice(m: pd.DataFrame, tests: dict[str, str], setups: list[str]) -> tuple[pd.DataFrame, str]:
    order = [t for t in tests if tests[t] == "in_distribution"] + [t for t in tests if tests[t] == "unseen"]
    d = m[m.split == "pranet"].pivot_table(index=KEY, columns="test_set", values="dice").reset_index()
    d = ordered(d, setups)[KEY + order]
    rows = [lab + [fmt(r[t], 3) for t in order] for lab, (_, r) in zip(label_cols(d), d.iterrows(), strict=True)]
    n_in = sum(tests[t] == "in_distribution" for t in order)
    top = (f"& & & \\multicolumn{{{n_in}}}{{c}}{{In-distribution}} & "
           f"\\multicolumn{{{len(order) - n_in}}}{{c}}{{Unseen}} \\\\ "
           f"\\cmidrule(lr){{4-{3 + n_in}}} \\cmidrule(lr){{{4 + n_in}-{3 + len(order)}}}")
    cap = ("PraNet protocol: Dice per test set (trained on the official Kvasir + CVC-ClinicDB training set). "
           "In-distribution and unseen test sets are reported separately and never pooled.")
    tex = latex(["Setup", "Method", ""] + order, rows, cap, "tab:pranet_dice", "lll" + "r" * len(order),
                setup_breaks(d), top)
    return d, tex


def baselines(m: pd.DataFrame, speed: pd.DataFrame, tests: dict[str, str]) -> tuple[pd.DataFrame, str]:
    """Models as columns: our three setups (single), our plain ensemble, the released baselines.

    All raw (T = 1), primary image score. Rows: Dice, rho and E-AURC per test set, then speed.
    """
    order = [t for t in tests if tests[t] == "in_distribution"] + [t for t in tests if tests[t] == "unseen"]
    picks = [("plain", "single"), ("photometric", "single"), ("fourier", "single"), ("plain", "ensemble")]
    picks += [(b, "single") for b in BASELINES]
    d = m[(m.split == "pranet") & (m.variant == "raw")]
    picks = [pk for pk in picks if ((d.setup == pk[0]) & (d.method == pk[1])).any()]
    blocks = [("dice", "Dice $\\uparrow$", 3), ("spearman", "$\\rho$ $\\downarrow$", 2),
              ("e_aurc", "E-AURC $\\downarrow$", 3)]
    records = []
    for c, _, _ in blocks:
        for t in order:
            rec = {"metric": c, "test_set": t, "kind": tests[t]}
            for setup, method in picks:
                r = d[(d.setup == setup) & (d.method == method) & (d.test_set == t)]
                rec[f"{setup}/{method}"] = float(r[c].iloc[0])
            records.append(rec)
    rec = {"metric": "images_per_s", "test_set": "", "kind": ""}
    for setup, method in picks:
        sp = speed[(speed.model == ("U-Net (ours)" if setup not in BASELINES else setup)) & (speed.method == method)]
        rec[f"{setup}/{method}"] = float(sp["images_per_s"].iloc[0]) if len(sp) else float("nan")
    records.append(rec)
    df = pd.DataFrame(records)
    cols = [f"{s}/{m_}" for s, m_ in picks]
    rows, breaks = [], set()
    for c, title, dec in blocks:
        breaks.add(len(rows))
        for t in order:
            r = df[(df.metric == c) & (df.test_set == t)].iloc[0]
            kind = "in" if tests[t] == "in_distribution" else "unseen"
            rows.append([title if t == order[0] else "", f"{t} ({kind})"] + [fmt(r[k], dec) for k in cols])
    breaks.add(len(rows))
    r = df[df.metric == "images_per_s"].iloc[0]
    rows.append(["Speed", "images/s"] + [fmt(r[k], 1) for k in cols])
    breaks.discard(0)
    n_ours = sum(s not in BASELINES for s, _ in picks)
    top = (f"& & \\multicolumn{{{n_ours}}}{{c}}{{U-Net (ours)}} & "
           f"\\multicolumn{{{len(picks) - n_ours}}}{{c}}{{Released}} \\\\ "
           f"\\cmidrule(lr){{3-{2 + n_ours}}} \\cmidrule(lr){{{3 + n_ours}-{2 + len(picks)}}}")
    names = [NAMES[s] + (" ens." if m_ == "ensemble" else "") for s, m_ in picks]
    cap = ("PraNet protocol: our U-Net against the released PraNet and Polyp-PVT checkpoints. One deterministic "
           "pass each, $T=1$, primary image score; ens.\\ = ensemble of U-Net plain seeds 0--2. "
           "Speed: batch 1, 352$\\times$352, fp32, Apple M4 (MPS). The released checkpoints were trained on the "
           "full training set, including 77 CVC-ClinicDB images we removed as near-duplicates of CVC-ClinicDB "
           "test frames.")
    tex = latex(["", "Test set"] + names, rows, cap, "tab:baselines", "ll" + "r" * len(picks), breaks, top)
    return df, tex


def size_bin_metrics(pi: pd.DataFrame, edges: dict[str, list[float]], area: dict[str, float]) -> pd.DataFrame:
    """Per (split, setup, method, variant, test set, size bin): n, Dice, AURC, E-AURC, missed.

    AURC needs at least 2 images in the bin (else NaN). `missed` = empty prediction on a polyp.
    """
    pi = pi.copy()
    pi["bin"] = ""
    for split, e in edges.items():
        rows = pi.split == split
        pi.loc[rows, "bin"] = assign_size_bins(pi.loc[rows, "image_id"].map(area).to_numpy(), e)
    if (pi["bin"] == "").any():
        raise ValueError(f"no size-bin edges for splits {sorted(set(pi.loc[pi['bin'] == '', 'split']))}")
    pred_empty = pi.pred_empty.astype(str).str.lower() == "true"
    pi["missed"] = pred_empty & (pi["bin"] != "empty")
    out = []
    for key, g in pi.groupby(["split", "setup", "method", "variant", "test_set", "bin"], sort=False):
        row = dict(zip(["split", "setup", "method", "variant", "test_set", "bin"], key, strict=True))
        row.update(n=len(g), dice=g.dice.mean(), n_missed=int(g.missed.sum()))
        for score, suffix in (("uncertainty", ""), ("uncertainty_peak", "_peak")):
            if len(g) >= 2:
                rc = risk_coverage(g[score].to_numpy(), g.dice.to_numpy())
                row.update({f"aurc{suffix}": rc.aurc, f"e_aurc{suffix}": rc.aurc - rc.oracle_aurc})
            else:
                row.update({f"aurc{suffix}": np.nan, f"e_aurc{suffix}": np.nan})
        out.append(row)
    df = pd.DataFrame(out)
    df["bin"] = pd.Categorical(df["bin"], SIZE_BINS, ordered=True)
    return df.sort_values(["split", "test_set", "bin", "setup", "method", "variant"]).reset_index(drop=True)


def size_bin_table(sb: pd.DataFrame, cells: list[tuple[str, str, str]], edges: dict[str, list[float]],
                   name: str, variant: str = "ts") -> tuple[pd.DataFrame, str]:
    """Rows: test set x size bin. Columns: n, Dice of the three setups (single pass),
    E-AURC (primary) of the four plain methods."""
    setups = [s for s in ("plain", "photometric", "fourier") if (sb.setup == s).any()]
    methods = [m for m in METHODS if ((sb.setup == "plain") & (sb.method == m)).any()]
    d = sb[sb.variant == variant]
    rows, breaks, records = [], set(), []
    for split, ts, label in cells:
        cell = d[(d.split == split) & (d.test_set == ts)]
        bins = [b for b in SIZE_BINS if (cell["bin"] == b).any()]
        if not bins:
            continue
        if rows:
            breaks.add(len(rows))
        for b in bins:
            x = cell[cell["bin"] == b]
            rec = {"split": split, "test_set": ts, "bin": b, "n": int(x.n.iloc[0])}
            rec.update({f"dice_{s}": x[(x.setup == s) & (x.method == "single")].dice.iloc[0] for s in setups})
            rec.update({f"e_aurc_{m}": x[(x.setup == "plain") & (x.method == m)].e_aurc.iloc[0] for m in methods})
            records.append(rec)
            rows.append([label if b == bins[0] else "", b, str(rec["n"])]
                        + [fmt(rec[f"dice_{s}"], 3) for s in setups] + [fmt(rec[f"e_aurc_{m}"], 3) for m in methods])
    k1, k2 = len(setups), len(methods)
    top = (f"& & & \\multicolumn{{{k1}}}{{c}}{{Dice (single pass)}} & "
           f"\\multicolumn{{{k2}}}{{c}}{{E-AURC, plain (primary score)}} \\\\ "
           f"\\cmidrule(lr){{4-{3 + k1}}} \\cmidrule(lr){{{4 + k1}-{3 + k1 + k2}}}")
    header = ["Test set", "Size", "$n$"] + [NAMES[s] for s in setups] + [NAMES[m] for m in methods]
    edge_txt = "; ".join(f"{tex_escape(sp)}: {e[0]:.3f}, {e[1]:.3f}" for sp, e in edges.items()
                         if any(sp == c[0] for c in cells))
    cap = ("Polyp-size bins: tertiles of polyp area fraction over each split's non-empty training masks, fixed "
           f"before testing (edges {edge_txt}); empty = no polyp in the ground truth. "
           f"{'Temperature-scaled' if variant == 'ts' else 'Raw'} probabilities. Because the edges come from the "
           "training masks, the bins are unbalanced on other test sets; bins with fewer than 10 images are too "
           "small to compare methods. Per-bin AURC with peak scores "
           "and every method of every setup are in \\texttt{results/tables/size\\_bins.csv} of our code submission.")
    tex = latex(header, rows, cap, f"tab:{name}", "llr" + "r" * (k1 + k2), breaks, top)
    return pd.DataFrame(records), tex


def uncertainty_shift(f: pd.DataFrame, pranet_tags: dict[str, str], folds: list[str],
                      variant: str = "ts") -> tuple[pd.DataFrame, str]:
    """Rows: pranet test sets (in-distribution first), then each LOCO fold's validation set
    and held-out center. Plain setup, single pass."""
    d = f[(f.setup == "plain") & (f.method == "single") & (f.variant == variant)]
    order = [("pranet", t, f"{t} (in)") for t in pranet_tags if pranet_tags[t] == "in_distribution"]
    order += [("pranet", t, f"{t} (unseen)") for t in pranet_tags if pranet_tags[t] == "unseen"]
    for fold in folds:
        c = fold.split("_")[1]
        order += [(fold, "val", f"{c} fold: validation"), (fold, c, f"{c} fold: held-out {c}")]
    cols = [("n", 0), ("dice", 3), ("mean_u", 3), ("fail_rate", 2), ("dice_at_80", 3), ("dice_at_80_peak", 3),
            ("fail_in_top20", 3), ("fail_in_top20_peak", 3)]
    records, rows, breaks = [], [], set()
    for split, ts, label in order:
        r = d[(d.split == split) & (d.test_set == ts)]
        if r.empty:
            continue
        r = r.iloc[0]
        if split != "pranet" and ts == "val" and rows:
            breaks.add(len(rows))
        records.append({"split": split, "test_set": ts, **{c: r[c] for c, _ in cols}})
        rows.append([label] + [fmt(r[c], k) if c != "n" else str(int(r[c])) for c, k in cols])
    top = ("& & & & & \\multicolumn{2}{c}{\\shortstack{Dice, 80\\%\\\\most confident}} & "
           "\\multicolumn{2}{c}{\\shortstack{Failures in\\\\top 20\\%}} \\\\ \\cmidrule(lr){6-7} \\cmidrule(lr){8-9}")
    header = ["Test set", "$n$", "Dice", "$\\bar u$ (bits)", "Fail.", "prim.", "peak", "prim.", "peak"]
    cap = ("Does uncertainty rise at an unseen center, and does it flag failures? U-Net plain, seed 0, single "
           "pass, temperature-scaled. $\\bar u$: mean image uncertainty (primary score). Fail.: share of images "
           "with Dice $<0.5$. Dice, 80\\% most confident: mean Dice after setting aside the 20\\% most "
           "uncertain images (one point of the risk--coverage curve). Failures in top 20\\%: share of the "
           "failures among those set-aside images. LOCO folds are compared with their own validation set "
           "(same centers as training, never trained on; it also chose the epoch and fitted $T$).")
    tex = latex(header, rows, cap, "tab:uncertainty_shift", "lrrrrrrrr", breaks, top)
    return pd.DataFrame(records), tex


def write(df: pd.DataFrame, tex: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path.with_suffix(".csv"), index=False, float_format="%.6g")
    path.with_suffix(".tex").write_text(tex)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--tables", type=Path, default=None, help="default: results/tables")
    args = p.parse_args()
    cfg = load_config()
    root = args.tables or Path(cfg["paths"]["results"]) / "tables"
    m = pd.read_csv(root / "metrics.csv")
    grid = load_grid()
    setups = list(grid.setups)
    written = []
    for split in grid.splits:
        info = load_split(cfg["paths"]["splits"], split)
        tags = info.get("test_tags") or {t: "held-out center" for t in info["test"]}
        for ts in info["test"]:
            if not ((m.split == split) & (m.test_set == ts)).any():
                continue
            tag = tags.get(ts, "held-out center").replace("_", " ")
            df, tex = full_table(m, split, ts, setups + (list(BASELINES) if split == "pranet" else []), tag)
            write(df, tex, root / "full" / f"{split}_{ts}")
            written.append(f"full/{split}_{ts}")
    folds = [s for s in grid.splits if s.startswith("loco_") and (m.split == s).any()]
    if folds:
        write(*loco_summary(m, folds, setups), root / "loco_summary")
        written.append("loco_summary")
    if (m.split == "pranet").any():
        tests = load_split(cfg["paths"]["splits"], "pranet")["test_tags"]
        write(*pranet_dice(m, tests, setups + list(BASELINES)), root / "pranet_dice")
        speed = pd.read_csv(root / "speed.csv")
        write(*baselines(m, speed, tests), root / "baselines")
        written += ["pranet_dice", "baselines"]
    per_image = root / "per_image.csv"
    if per_image.exists():
        edges = {s: load_split(cfg["paths"]["splits"], s)["size_bins"]["edges"] for s in grid.splits}
        meta = pd.read_csv(Path(cfg["paths"]["data_processed"]) / "metadata.csv")
        area = dict(zip(meta.image_id, meta.area_fraction, strict=True))
        sb = size_bin_metrics(pd.read_csv(per_image), edges, area)
        sb.to_csv(root / "size_bins.csv", index=False, float_format="%.6g")
        written.append("size_bins.csv")
        for protocol in ("pranet", "loco"):
            cells = [(s, t, t) for s in grid.splits if (s == "pranet") == (protocol == "pranet")
                     for t in load_split(cfg["paths"]["splits"], s)["test"]]
            if protocol == "pranet":
                tags = load_split(cfg["paths"]["splits"], "pranet")["test_tags"]
                cells = sorted(cells, key=lambda c: tags[c[1]] != "in_distribution")
                cells = [(s, t, f"{t} ({'in' if tags[t] == 'in_distribution' else 'unseen'})") for s, t, _ in cells]
            df, tex = size_bin_table(sb, cells, edges, f"size_bins_{protocol}")
            (root / f"size_bins_{protocol}.tex").write_text(tex)
            written.append(f"size_bins_{protocol}")
    findings = root / "findings_numbers.csv"
    if findings.exists():
        tags = load_split(cfg["paths"]["splits"], "pranet")["test_tags"]
        loco = [s for s in grid.splits if s.startswith("loco_")]
        write(*uncertainty_shift(pd.read_csv(findings), tags, loco), root / "uncertainty_shift")
        written.append("uncertainty_shift")
    print(f"wrote {len(written)} tables (.csv + .tex) under {root}: {', '.join(written)}")


if __name__ == "__main__":
    main()
