# Demo: segmentation with uncertainty

`scripts/demo.py` runs our trained U-Net on a few colonoscopy images. It:
- prints, for each image, the predicted polyp area, the image-level uncertainty score and (when a ground-truth mask is given) the Dice score;
- saves a figure per image: input | ground truth | prediction | pixel entropy map.

## 1. The trained weights

The trained weights (93 MB) are included in this submission:

```
weights/pranet_plain_seed0/
├── best.pt            # U-Net (ResNet-34 encoder) weights
├── config.yaml        # architecture settings
└── temperature.json   # fitted temperature for calibrated probabilities
```

This model was trained with the PraNet protocol: Kvasir-SEG + CVC-ClinicDB, `plain` setup (geometric augmentation only), seed 0.

## 2. Run

Install the requirements first (see the main README). Then, from the repository root:

```bash
python scripts/demo.py
```

Options:
- `--method single | mc_dropout | tta` picks the uncertainty method (default `tta`).
- `--images <folder or file>` runs on your own images.
- `--masks <folder> | none` gives the ground-truth masks; they must have the same file names as the images.
- `--device auto | cuda | mps | cpu` picks the device.

Figures are written to `demo/outputs/`. The demo runs on a CPU in under a minute.

## 3. The four demo images

All four are from the official PraNet test sets. Please cite the original datasets: Kvasir-SEG (Jha et al. 2020), CVC-300 (Vázquez et al. 2017) and ETIS-LaribPolypDB (Silva et al. 2014).

| Image | Test set | Expected result (TTA) |
|---|---|---|
| `kvasir_cju8alhig.png` | Kvasir (in-distribution) | Large polyp, Dice 0.99, low uncertainty 0.13 |
| `cvc300_171.png` | CVC-300 (unseen) | Dice 0.98, low uncertainty 0.17 |
| `etis_126.png` | ETIS (unseen, hardest) | Small flat polyp, only partly found (Dice 0.44). Uncertainty is high (0.85), so this failure **is flagged**. |
| `etis_46.png` | ETIS | Polyp completely missed (Dice 0). Uncertainty is low (0.10), so this failure **is not flagged**. This is the main limitation in the report. |

How to read the uncertainty score: it is the mean binary entropy (in bits, 0 to 1) around the predicted polyp. Higher means the model is less sure, and such images should be sent to a human for review. If the model predicts no polyp at all, the score is the mean entropy over the whole image. That is why a confident complete miss (`etis_46`) looks safe.
