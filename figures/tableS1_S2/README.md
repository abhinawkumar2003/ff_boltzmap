# Tables S1 and S2 — Decoder dimensions and training settings

**Table S1**: target coordinates, network dimensions and parameter counts
of the six bead-specific decoders.
**Table S2**: their shared training settings, record counts, steps per
epoch and best epochs.

## Input data

```text
data/
├── models/
│   └── june9_26/            # checkpoints, training histories, BAT pickles
├── topology/
│   └── box_FF_N120_dens50.0.pdb
└── reference/
    └── box120/
        └── traj.nc          # the 120-molecule reference run (1,000 frames)
```

`traj.nc` comes from `boltzmap_data_reference.tar.gz`. The archived values
used for the check, `data/analysis/tables_s1_s2/{arch_facts,train_facts}.json`,
come from `boltzmap_data_analysis.tar.gz` (optional).

## Making the tables

From the repository root:

```bash
python -m figures.tableS1_S2.make_tables
```

It takes about 20 seconds. Every number is read from a file, not typed:

| Values | Read from |
|---|---|
| Target coordinates by kind, excluded X–H bonds | BAT pickles: one bond, angle and torsion per placed atom, without the bonds to hydrogen; BB_N also places its 3 root atoms (position 3, orientation 2, polar angle 1, two bonds, one angle) |
| Network dimensions | the decoder built by `full_backmap_com_penalty.load_model` |
| Parameter counts | the same decoder with its checkpoint loaded (the script checks that the model holds exactly the checkpoint's values). "Free" excludes the weights the autoregressive (MADE) masks fix at zero |
| Shared settings | `train_and_analyze.py`; each value is checked against the line of code that sets it. Adam's learning rate, β₁, β₂ and ε are Keras' defaults (the learning rate is also confirmed by the checkpoints) |
| Training / validation records | one record per molecule and frame of the 120-molecule run (1,000 frames); one record file per molecule, every tenth file held out for validation (`train_and_analyze.py`), so 108 / 12 molecules. SC2 and SC3 train on both residues: twice as many |
| Steps per epoch | Adam iterations stored in each checkpoint ÷ best epoch (the checkpoint is saved at the best epoch); checked to equal ⌊training records / 64⌋ |
| Best epoch | epoch of the lowest validation loss in the training history |

If the archived values are present, the script compares all 138
per-decoder values with them and prints PASS or FAIL.

## Outputs

All generated files are stored under `outputs/tableS1_S2/`.

| File | Description |
|---|---|
| `table_s1.md` | Table S1 |
| `table_s2.md` | Table S2 |
| `tables.json` | Every value, by decoder |

## Notes on the submitted Supporting Information

- **Gradient clipping.** The June 2026 training clipped the gradients to
  a global norm of 1.0: `tf.keras.optimizers.Adam(global_clipnorm=1.0)`
  in `train_and_analyze.py`, confirmed by the optimizer state of the
  checkpoints (deposit: `paper/deposit_checks/check_adam_v_sum.py`). The
  submitted Table S2 does not list it; this script adds the row
  "Gradient clipping: Global norm 1.0".
- **Steps per epoch in `train_and_analyze.py`.** The script hard-codes
  `steps_per_epoch=3375` for every bead. The checkpoints show that BB_N,
  SC1_N, BB_C and SC1_C were trained with 1,687 steps per epoch
  (e.g. BB_N: 145,082 iterations = 86 × 1,687). Retraining those four
  with the script as it is would not repeat the June 2026 runs.
- **Table reference in the SI text.** The paragraph before Table S2 says
  the dimensions and parameter counts are in
  `tab:SI-training-settings`; they are in `tab:SI-decoder-dimensions`
  (Table S1).
