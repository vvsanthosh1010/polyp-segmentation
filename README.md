# Does Uncertainty Flag Failures at an Unseen Center?

**Center-robust and uncertainty-aware polyp segmentation**

Santhosh Velayutham Venugopal and Shawn Godfrey Thomas Sahaya Cruz. Course project for CS5330 Computer Vision and Pattern Recognition, Northeastern University.

Report: [`report/main.pdf`](report/main.pdf)

## The question

Polyp segmentation models reach Dice scores near 0.9 on images from the hospitals they were trained on, but degrade at new ones. We ask:

> When a polyp segmentation model is deployed at an unseen center, does its uncertainty rise, and does it flag the images on which segmentation fails?

No labels or images from the test center are used at any point.

## What we did

- **Two protocols.**
  - *Leave-one-center-out (LOCO)* on PolypGen: train on five centers, test on the held-out one (folds C3, C1, C6).
  - *The standard PraNet protocol*: train on Kvasir-SEG + CVC-ClinicDB, test on two in-distribution and three unseen datasets.
  - Splits keep every frame of a video on one side. Near-duplicates of test images (perceptual hash) are removed from training.
- **Model.** U-Net with an ImageNet ResNet-34 encoder and decoder dropout.
- **Three training setups:**
  - geometric augmentation only (`plain`);
  - plus strong photometric augmentation (`photometric`, a control);
  - plus Fourier amplitude mixing across source centers (`fourier`).
- **Four uncertainty estimators:** single pass, MC dropout (20 passes), test-time augmentation (6 views), and a 3-member deep ensemble. Each is reported with and without temperature scaling.
- **Image-level uncertainty.**
  - *Primary score:* mean pixel entropy over the predicted mask dilated by 7 pixels.
  - *Secondary score (`peak`):* for empty predictions, the same window is placed around the most probable pixel instead.
- **Evaluation.** Dice, IoU, HD95, pixel ECE, Spearman ρ between uncertainty and Dice, and risk–coverage (AURC, E-AURC), always per test set.
- **Baselines.** The released PraNet and Polyp-PVT checkpoints, evaluated on the PraNet protocol with the same metrics.

## Main findings

- Image uncertainty rises where segmentation degrades, not simply wherever the center is new.
- It ranks failures consistently (Spearman ρ between −0.52 and −0.78). Setting aside the 20% most uncertain images raises Dice by 0.05–0.11 at the hard centers.
- It misses the most harmful failures. A polyp the model does not respond to at all looks *more* confident than a typical correct image, so only about half of the failures are flagged. The `peak` score recovers some of these, but not complete misses.
- TTA and ensembles improve segmentation more than failure detection. MC dropout matches the single pass at about 20× the cost.
- Uncertainty is only informative for models whose probabilities are not saturated. It is useful for Polyp-PVT, and uninformative for PraNet on ColonDB and ETIS.

All numbers are in [`results/tables/`](results/tables) and all figures in [`results/figures/`](results/figures).

## Repository layout

```
src/            core code: data, splits, augmentations, U-Net, training,
                uncertainty methods, metrics, baseline loaders
scripts/        entry points for each step of the pipeline (see below)
configs/        base config, training setups, machine profiles, training grid
splits/         the split definitions used in the report (image IDs only)
tests/          pytest suite (metrics, Fourier mixing, TTA inversion, split integrity, ...)
results/        tables (CSV + LaTeX) and figures (PDF + PNG) used in the report
reports/        data inventory, split report, near-duplicate review
report/         LaTeX source of the report (NeurIPS 2020 style) and the PDF
```

## Setup

Python 3.12. All dependencies are pinned in `requirements.txt`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pytest -q
```

The code picks `cuda`, then `mps`, then `cpu`. Machine profiles live in `configs/machines/`:
- `mac.yaml`: Apple Silicon, used for every result in the report;
- `colab.yaml`: a CUDA GPU;
- `explorer.yaml`: a Slurm cluster, untested.

Select a profile with `--machine` or the `POLYP_MACHINE` environment variable.

## Demo

To run the trained model (weights included in `weights/pranet_plain_seed0/`) on four bundled test images:

```bash
python scripts/demo.py
```

The script prints the Dice and uncertainty for each image and saves figures to `demo/outputs/`. Details are in [`demo/README.md`](demo/README.md). The demo needs no datasets.

## Data

Datasets are not included. Download them yourself and place them under `data/raw/`:

| Dataset | Location under `data/raw/` |
|---|---|
| PolypGen (Ali et al., *Scientific Data* 2023) | `PolypGen2021_MultiCenterData_v3/` (`data_C1` … `data_C6`, `sequenceData/`) |
| PraNet training set (Kvasir-SEG + CVC-ClinicDB) | `TrainDataset/` |
| PraNet test sets (Kvasir, CVC-ClinicDB, CVC-ColonDB, ETIS-LaribPolypDB, CVC-300) | `TestDataset/` |

- **PraNet training and test sets:** download links are in the [PraNet repository](https://github.com/DengPingFan/PraNet).
- **PolypGen:** see the data record of its paper.

Please respect each dataset's license and cite the original papers (listed in the report).

## Reproducing the results

Run from the repository root. Times are for an Apple M4 MacBook Pro.

```bash
# 1. Data: inventory, resize to 352x352, build splits and remove near-duplicates
python scripts/inventory_data.py
python scripts/preprocess.py
python scripts/make_splits.py

# 2. Train the 20-run grid and run inference after each block (~21 h on the M4).
#    Rerunning the same command resumes; finished runs are skipped.
python scripts/run_grid.py --machine mac

# 3. Released baselines (needs third_party/, see below)
python scripts/run_baselines.py --machine mac

# 4. Metrics, speed, summary numbers
python scripts/aggregate.py --machine mac        # results/tables/metrics.csv, per_image.csv
python scripts/speed_table.py --machine mac      # results/tables/speed.csv
python scripts/val_uncertainty.py --machine mac  # validation-set reference
python scripts/findings_numbers.py

# 5. Tables, figures, report
python scripts/make_tables.py
python scripts/make_figures.py
cd report && latexmk -pdf main.tex
```

To train a single run:

```bash
python -m src.train --split loco_C3 --setup fourier --seed 0 --machine mac
```

The grid itself is defined in `configs/grid.yaml`:
- splits `pranet`, `loco_C3`, `loco_C1` and `loco_C6`;
- setups `plain`, `photometric` and `fourier` with seed 0;
- seeds 1–2 for `plain` only.

### Released PraNet and Polyp-PVT checkpoints

The baselines use the official code, unchanged, and the authors' released checkpoints. Neither is redistributed here.

```bash
git clone https://github.com/DengPingFan/PraNet third_party/PraNet
git -C third_party/PraNet checkout 95f12bd4e32ec954b5069654abae7de9473fd1f5
git clone https://github.com/DengPingFan/Polyp-PVT third_party/Polyp-PVT
git -C third_party/Polyp-PVT checkout cd71fbf9fcd8c32cc0f33699f4e0186073c64dc4
```

Download the checkpoints from the links in each repository's README and place them at:
- `third_party/PraNet/snapshots/PraNet_Res2Net/PraNet-19.pth`
- `third_party/Polyp-PVT/model_pth/PolypPVT.pth`

The ImageNet backbone files are not needed: the checkpoints contain every weight. Baseline tests are skipped when `third_party/` is missing.

## Acknowledgements

This project uses PyTorch, torchvision, timm, and [segmentation_models.pytorch](https://github.com/qubvel/segmentation_models.pytorch). It also uses the official [PraNet](https://github.com/DengPingFan/PraNet) and [Polyp-PVT](https://github.com/DengPingFan/Polyp-PVT) code and checkpoints, and the PolypGen, Kvasir-SEG, CVC-ClinicDB, CVC-ColonDB, ETIS-LaribPolypDB and CVC-300 datasets. Full citations are in the report.
