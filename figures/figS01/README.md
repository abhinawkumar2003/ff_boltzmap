# Figure S1 — Training curves of the decoders

Training and validation loss (negative log-likelihood per record, in
nats) of the six bead-specific normalizing flow decoders over 100
epochs. The open circle marks the saved checkpoint: the epoch with the
lowest validation loss.

## Input data

```text
data/
└── models/
    └── june9_26/
        └── <bead>_BAT_decoder/<bead>_BAT_history.npz
```

for the beads BB_n, SC1_n, SC2, SC3, BB_c and SC1_c. Each history file
holds `loss` and `val_loss`, one value per epoch, written by
`train_and_analyze.py train`.

## Reproducing Figure S1

From the repository root:

```bash
python -m figures.figS01.plot_training_curves
```

The script prints the saved-checkpoint epoch of each decoder
(BB_N 86, SC1_N 87, SC2 98, SC3 83, BB_C 98, SC1_C 98) and stops if one
differs from the June 2026 models.

The y range of each panel covers every value from epoch 2 on. BB_C's
epoch-1 training loss (+0.29 nats) lies far above the rest of its panel
and is left off-scale; the figure caption should say so.

## Outputs

| File | Description |
|---|---|
| `outputs/figS01/training_curves.pdf` | Figure S1 in PDF format |
| `outputs/figS01/training_curves.png` | Figure S1 in PNG format (300 dpi) |

The PDF renders pixel-identical to the submitted
`figSI_training_curves.pdf`.
