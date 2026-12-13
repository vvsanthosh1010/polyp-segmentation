"""Report figures, sized for the NeurIPS text width (5.5 in), as PDF + PNG.

    python scripts/make_figures.py                       # all figures, plain setup, TS variant
    python scripts/make_figures.py --only scatter rc     # some of them
    python scripts/make_figures.py --setup fourier       # another setup (no ensemble line)

Inputs: results/tables/per_image.csv (scripts/aggregate.py), the prediction
files, and data/processed (images, masks). Outputs: results/figures/*.pdf
(vector, for the report) and *.png (preview). Each figure is drawn for both
protocols: `pranet` (one panel per test set; in-distribution and unseen
labelled) and `loco` (one panel per held-out center).

Figures:
  rc           risk-coverage: images sorted by image uncertainty, most confident
               first; risk = 1 - mean Dice of the covered images; one line per method;
               top row primary score, bottom row `peak`.
  reliability  pixel reliability diagrams (15 bins, as ECE), raw and TS rows; one
               line per method. Bin sums are cached in results/tables/reliability.csv
               (rebuilt with --rebuild-reliability), so the figure redraws fast.
  scatter      image uncertainty vs Dice, single pass; top row primary score, bottom
               row `peak` (they differ only for empty predictions, drawn as crosses).
  failures     the 5 most confident wrong predictions (Dice < 0.5) of the single pass
               per protocol (pranet: unseen sets only), one per scene (pHash): image,
               ground truth, probability, entropy. Two versions: ranked by the
               primary score (`failures_*`) and by `peak` (`failures_peak_*`).

Colours follow the method (fixed order: single, MC dropout, TTA, ensemble; the
validated categorical slots of the risk-coverage starter) and line styles repeat
it for print and colour blindness. Text stays dark grey, never the series colour.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.data.dataset import load_split  # noqa: E402
from src.data.splits import hamming_matrix  # noqa: E402
from src.eval.calibration import CalibrationAccumulator  # noqa: E402
from src.eval.risk_coverage import risk_coverage, spearman_rho  # noqa: E402
from src.uncertainty.methods import METHODS, VARIANTS  # noqa: E402
from src.uncertainty.predictions import load_predictions, prediction_path  # noqa: E402
from src.utils import load_config  # noqa: E402
from src.utils.grid import load_grid  # noqa: E402

STYLE = {"single": ("#257de0", "-"), "mc_dropout": ("#f47230", "--"),
         "tta": ("#00b894", "-."), "ensemble": ("#f2a600", ":")}
LABEL = {"single": "Single", "mc_dropout": "MC dropout", "tta": "TTA", "ensemble": "Ensemble"}
TEXT, MUTED, GRID = "#333333", "#8a8a8a", "#e6e6e6"
WIDTH = 5.5  # NeurIPS text width, inches
FIGURES = ("rc", "reliability", "scatter", "failures")
WRONG_DICE = 0.5
N_FAILURES = 5
SAME_SCENE = 16  # pHash Hamming distance (of 64 bits) up to which two picks count as the same scene
FRAME_GAP = 10   # numbered frames of one PraNet test set this close come from the same video

plt.rcParams.update({
    "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
    "legend.fontsize": 7, "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": TEXT,
    "ytick.color": TEXT, "axes.edgecolor": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "pdf.fonttype": 42,
})


def panels(cfg: dict, protocol: str) -> list[tuple[str, str, str]]:
    """(split, test set, panel title) for every panel of a protocol, in report order."""
    grid = load_grid()
    if protocol == "pranet":
        tags = load_split(cfg["paths"]["splits"], "pranet")["test_tags"]
        order = [t for t in tags if tags[t] == "in_distribution"] + [t for t in tags if tags[t] == "unseen"]
        return [("pranet", t, f"{t}\n({'in-dist.' if tags[t] == 'in_distribution' else 'unseen'})") for t in order]
    return [(s, s.split("_")[1], f"held-out {s.split('_')[1]}") for s in grid.splits if s.startswith("loco_")]


def save(fig: plt.Figure, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{name}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_dir / name}.pdf/.png")


def legend_below(fig: plt.Figure, methods: list[str], y: float = -0.02) -> None:
    handles = [plt.Line2D([], [], color=STYLE[m][0], ls=STYLE[m][1], lw=1.4) for m in methods]
    fig.legend(handles, [LABEL[m] for m in methods], loc="upper center", ncol=len(methods), frameon=False,
               bbox_to_anchor=(0.5, y))


def methods_with_data(df: pd.DataFrame) -> list[str]:
    return [m for m in METHODS if (df["method"] == m).any()]


def fig_rc(pi: pd.DataFrame, cfg: dict, protocol: str, setup: str, variant: str, out: Path) -> None:
    """Top row: primary image score; bottom row: `peak` (they differ only through empty predictions)."""
    cells = panels(cfg, protocol)
    d = pi[(pi.setup == setup) & (pi.variant == variant)]
    methods = methods_with_data(d)
    fig, axes = plt.subplots(2, len(cells), figsize=(WIDTH, 3.0), sharex=True, sharey=True, squeeze=False)
    for col, (split, ts, title) in enumerate(cells):
        cell = d[(d.split == split) & (d.test_set == ts)]
        for row, score in enumerate(("uncertainty", "uncertainty_peak")):
            ax = axes[row][col]
            for m in methods:
                r = cell[cell.method == m]
                rc = risk_coverage(r[score].to_numpy(), r.dice.to_numpy())
                ax.plot(rc.coverage, rc.risk, color=STYLE[m][0], ls=STYLE[m][1], lw=1.1)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_xticks([0, 0.5, 1])
            ax.set_yticks([0, 0.5, 1])
            if row == 0:
                ax.set_title(f"{title}, n={len(cell) // len(methods)}" if protocol == "loco"
                             else f"{title}\nn={len(cell) // len(methods)}")
            else:
                ax.set_xlabel("coverage")
    axes[0][0].set_ylabel("primary score\nrisk (1 − Dice)")
    axes[1][0].set_ylabel("peak score\nrisk (1 − Dice)")
    legend_below(fig, methods, 0.0)
    fig.tight_layout(w_pad=0.5, h_pad=0.6)
    save(fig, out, f"risk_coverage_{protocol}_{setup}_{variant}")


def reliability_table(cfg: dict, setup: str, rebuild: bool) -> pd.DataFrame:
    """Per-bin pixel sums for every (split, method, variant, test set) of `setup`, cached as CSV."""
    path = Path(cfg["paths"]["results"]) / "tables" / "reliability.csv"
    if path.exists() and not rebuild:
        cached = pd.read_csv(path)
        if (cached.setup == setup).any():
            return cached[cached.setup == setup]
    processed = Path(cfg["paths"]["data_processed"])
    masks: dict[str, np.ndarray] = {}
    rows = []
    for protocol in ("pranet", "loco"):
        for split, ts, _ in panels(cfg, protocol):
            for m in METHODS:
                for v in VARIANTS:
                    f = prediction_path(cfg["paths"]["predictions"], split, setup, m, v, ts)
                    if not f.exists():
                        continue
                    pred = load_predictions(f)
                    acc = CalibrationAccumulator()
                    for prob, iid in zip(pred["prob"], pred["image_id"], strict=True):
                        if iid not in masks:
                            masks[iid] = np.asarray(Image.open(processed / "masks" / f"{iid}.png")) > 127
                        acc.add(prob, masks[iid])
                    for b in range(acc.n_bins):
                        rows.append({"split": split, "setup": setup, "method": m, "variant": v, "test_set": ts,
                                     "bin": b, "count": int(acc.count[b]), "sum_prob": float(acc.sum_prob[b]),
                                     "sum_pos": int(acc.sum_pos[b])})
                    print(f"reliability {split}/{setup}/{m}_{v}/{ts}: ECE {acc.ece():.4f}", flush=True)
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        new = pd.concat([old[old.setup != setup], new], ignore_index=True)
    new.to_csv(path, index=False, float_format="%.10g")
    return new[new.setup == setup]


def fig_reliability(rel: pd.DataFrame, cfg: dict, protocol: str, setup: str, out: Path) -> None:
    cells = panels(cfg, protocol)
    methods = methods_with_data(rel)
    fig, axes = plt.subplots(2, len(cells), figsize=(WIDTH, 2.9), sharex=True, sharey=True, squeeze=False)
    for row, v in enumerate(VARIANTS):
        for col, (split, ts, title) in enumerate(cells):
            ax = axes[row][col]
            ax.plot([0, 1], [0, 1], color=MUTED, lw=0.8, ls=(0, (2, 2)))
            for m in methods:
                r = rel[(rel.split == split) & (rel.test_set == ts) & (rel.method == m) & (rel.variant == v)]
                r = r[r["count"] > 0].sort_values("bin")
                if r.empty:
                    continue
                ax.plot(r.sum_prob / r["count"], r.sum_pos / r["count"], color=STYLE[m][0], ls=STYLE[m][1],
                        lw=1.1, marker="o", ms=1.8)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_xticks([0, 0.5, 1])
            ax.set_yticks([0, 0.5, 1])
            ax.set_aspect("equal")
            if row == 0:
                ax.set_title(title)
            if row == 1:
                ax.set_xlabel("predicted p")
        axes[row][0].set_ylabel(f"{'raw' if v == 'raw' else 'TS'}\nobserved frequency")
    legend_below(fig, methods, 0.0)
    fig.tight_layout(w_pad=0.4, h_pad=0.6)
    save(fig, out, f"reliability_{protocol}_{setup}")


def fig_scatter(pi: pd.DataFrame, cfg: dict, protocol: str, setup: str, variant: str, out: Path) -> None:
    cells = panels(cfg, protocol)
    d = pi[(pi.setup == setup) & (pi.variant == variant) & (pi.method == "single")]
    fig, axes = plt.subplots(2, len(cells), figsize=(WIDTH, 2.7), sharey=True, squeeze=False)
    color = STYLE["single"][0]
    for col, (split, ts, title) in enumerate(cells):
        cell = d[(d.split == split) & (d.test_set == ts)]
        empty = cell.pred_empty.astype(str).str.lower() == "true"
        xmax = max(cell.uncertainty.max(), cell.uncertainty_peak.max()) * 1.05
        for row, score in enumerate(("uncertainty", "uncertainty_peak")):
            ax = axes[row][col]
            ax.scatter(cell[score][~empty], cell.dice[~empty], s=3, color=color, alpha=0.45, lw=0)
            ax.scatter(cell[score][empty], cell.dice[empty], s=9, color=TEXT, marker="x", lw=0.6)
            rho = spearman_rho(cell[score].to_numpy(), cell.dice.to_numpy())
            rho_text = f"ρ = {rho:.2f}".replace("-", "−")
            ax.set_title(f"{title}\n{rho_text}" if row == 0 else rho_text)
            ax.set_xlim(0, xmax)
            ax.set_ylim(-0.03, 1.03)
            ax.locator_params(axis="x", nbins=3)
        axes[0][0].set_ylabel("primary\nDice")
        axes[1][0].set_ylabel("peak\nDice")
    handles = [plt.Line2D([], [], color=color, marker="o", ls="", ms=3, alpha=0.6),
               plt.Line2D([], [], color=TEXT, marker="x", ls="", ms=4)]
    fig.supxlabel("image uncertainty (bits)", fontsize=7, y=0.02)
    fig.legend(handles, ["non-empty prediction", "empty prediction"], loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(w_pad=0.5, h_pad=0.6)
    save(fig, out, f"scatter_{protocol}_{setup}_{variant}")


class SceneFilter:
    """Is an image from the same scene as one already picked?

    Same scene = same PolypGen video group (as used for the splits), or frame
    numbers at most FRAME_GAP apart in one PraNet test set (their frames are
    numbered along the videos), or pHash within SAME_SCENE bits.
    """

    def __init__(self, processed: Path) -> None:
        meta = pd.read_csv(processed / "metadata.csv")
        self.group = dict(zip(meta.image_id, meta.video_group, strict=True))
        hashes = pd.read_csv(processed / "phash.csv", dtype={"phash": str})
        self.hash = dict(zip(hashes.image_id, (np.uint64(int(h, 16)) for h in hashes.phash), strict=True))
        self.picked: list[str] = []

    @staticmethod
    def frame(image_id: str) -> tuple[str, int] | None:
        dataset, _, _, stem = image_id.split("__")
        return (dataset, int(stem)) if dataset != "PolypGen" and stem.isdigit() else None

    def seen(self, image_id: str) -> bool:
        f = self.frame(image_id)
        for other in self.picked:
            g = self.frame(other)
            if self.group[image_id] == self.group[other] and image_id != other and "_single_" not in self.group[other]:
                return True
            if f and g and f[0] == g[0] and abs(f[1] - g[1]) <= FRAME_GAP:
                return True
        if self.picked:
            a = np.array([self.hash[image_id]], dtype=np.uint64)
            b = np.array([self.hash[i] for i in self.picked], dtype=np.uint64)
            if hamming_matrix(a, b).min() <= SAME_SCENE:
                return True
        return False


def confident_failures(pi: pd.DataFrame, cfg: dict, protocol: str, setup: str, variant: str,
                       score: str = "uncertainty", n: int = N_FAILURES) -> pd.DataFrame:
    """The `n` lowest-`score` images with Dice < WRONG_DICE (single pass), one per scene.

    pranet: unseen test sets only. A candidate from the same scene as an earlier
    pick (SceneFilter) is skipped.
    """
    keep = {(s, t) for s, t, title in panels(cfg, protocol) if "in-dist." not in title}
    d = pi[(pi.setup == setup) & (pi.variant == variant) & (pi.method == "single") & (pi.dice < WRONG_DICE)]
    d = d[[(s, t) in keep for s, t in zip(d.split, d.test_set, strict=True)]].sort_values(score, kind="stable")
    scenes = SceneFilter(Path(cfg["paths"]["data_processed"]))
    picked = []
    for i, r in d.iterrows():
        if scenes.seen(r.image_id):
            continue
        picked.append(i)
        scenes.picked.append(r.image_id)
        if len(picked) == n:
            break
    return d.loc[picked]


def fig_failures(pi: pd.DataFrame, cfg: dict, protocol: str, setup: str, variant: str, out: Path,
                 score: str = "uncertainty") -> None:
    picks = confident_failures(pi, cfg, protocol, setup, variant, score)
    processed = Path(cfg["paths"]["data_processed"])
    cols = ["image", "ground truth", "probability", "entropy (bits)"]
    fig, grid = plt.subplots(len(picks), 5, figsize=(WIDTH * 0.8, 1.15 * len(picks)), squeeze=False,
                             gridspec_kw={"width_ratios": [1, 1, 1, 1, 0.06]})
    axes = grid[:, :4]
    for ax in grid[:, 4]:
        ax.remove()
    cache: dict[Path, dict] = {}
    for i, (_, r) in enumerate(picks.iterrows()):
        f = prediction_path(cfg["paths"]["predictions"], r.split, setup, "single", variant, r.test_set)
        if f not in cache:
            cache[f] = load_predictions(f, entropy=True)
        pred = cache[f]
        k = pred["image_id"].index(r.image_id)
        img = np.asarray(Image.open(processed / "images" / f"{r.image_id}.png").convert("RGB"))
        gt = np.asarray(Image.open(processed / "masks" / f"{r.image_id}.png")) > 127
        shown = [img, gt, pred["prob"][k], pred["entropy"][k]]
        for j, (ax, x) in enumerate(zip(axes[i], shown, strict=True)):
            im = ax.imshow(x, cmap=None if j == 0 else ("gray" if j < 3 else "magma"), vmin=0, vmax=1,
                           interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for side in ax.spines.values():
                side.set_visible(False)
            if i == 0:
                ax.set_title(cols[j])
        test = r.test_set if protocol == "pranet" else f"center {r.test_set}"
        empty = " (empty pred.)" if str(r.pred_empty).lower() == "true" else ""
        axes[i][0].set_ylabel(f"{test}{empty}\nDice {r.dice:.2f}\n{'u' if score == 'uncertainty' else 'peak'} = "
                              f"{r[score]:.3f}", fontsize=6)
    fig.tight_layout(w_pad=0.2, h_pad=0.3)
    top, bottom = axes[0][3].get_position(), axes[-1][3].get_position()
    cax = fig.add_axes((top.x1 + 0.012, bottom.y0, 0.014, top.y1 - bottom.y0))
    cbar = fig.colorbar(im, cax=cax)
    cbar.ax.tick_params(labelsize=6)
    cbar.outline.set_visible(False)
    name = "failures" if score == "uncertainty" else "failures_peak"
    save(fig, out, f"{name}_{protocol}_{setup}_{variant}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--only", nargs="*", default=list(FIGURES), choices=FIGURES)
    p.add_argument("--setup", default="plain")
    p.add_argument("--variant", default="ts", choices=VARIANTS, help="for rc, scatter and failures")
    p.add_argument("--rebuild-reliability", action="store_true")
    p.add_argument("--machine", default=None)
    args = p.parse_args()
    cfg = load_config(machine=args.machine)
    out = Path(cfg["paths"]["results"]) / "figures"
    pi = pd.read_csv(Path(cfg["paths"]["results"]) / "tables" / "per_image.csv")
    rel = reliability_table(cfg, args.setup, args.rebuild_reliability) if "reliability" in args.only else None
    for protocol in ("pranet", "loco"):
        if "rc" in args.only:
            fig_rc(pi, cfg, protocol, args.setup, args.variant, out)
        if "reliability" in args.only:
            fig_reliability(rel, cfg, protocol, args.setup, out)
        if "scatter" in args.only:
            fig_scatter(pi, cfg, protocol, args.setup, args.variant, out)
        if "failures" in args.only:
            for score in ("uncertainty", "uncertainty_peak"):
                fig_failures(pi, cfg, protocol, args.setup, args.variant, out, score)


if __name__ == "__main__":
    main()
