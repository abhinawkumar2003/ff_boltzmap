# Figure 3 — Teacher-forced backmapping

This workflow evaluates the prediction accuracy of the bead-specific
normalizing flow models for diphenylalanine.

Each bead is reconstructed using the reference atomistic coordinates
of preceding beads and the coarse-grained configuration as conditioning
information. This allows individual decoder accuracy to be evaluated
without accumulation of errors from previously predicted beads.

## Input data

The following files and directories are required under `data/`.

```text
data/
├── topology/
│   ├── FF_emin.pdb
│   └── FF_CG_ref.pdb
├── reference/
│   └── single_50k/
│       └── traj_single_ff_50000frames.nc
├── cg/
│   └── cg_trajectory_all_50000.xyz
└── models/
    └── june9_26/
```

The model directory contains the six trained BAT decoder checkpoints
and associated BAT objects.

## Reproducing Figure 3

Activate the environment defined in `env_ff_assembly.yaml` and run
the following commands from the repository root.

### 1. Prepare the reference trajectory

```bash
python -m figures.fig03.make_subset
```

Select every fifth frame from the 50,000-frame reference trajectory
to obtain 10,000 configurations separated by 100 ps.

### 2. Generate prediction inputs

```bash
python predict_teacher_forced.py shards
```

Generate bead-specific TFRecords in five partitions of 2,000 frames
each.

### 3. Generate teacher-forced predictions

```bash
python predict_teacher_forced.py samples
```

Generate one sample per bead per configuration using the trained
normalizing flow models.

The SC2 and SC3 decoders are shared between the N-terminal and
C-terminal residues.

### 4. Assemble predictions

```bash
python predict_teacher_forced.py assemble
```

Combine the predictions and reference targets from all five partitions.

### 5. Reconstruct atomistic coordinates

```bash
python -m figures.fig03.insert_all
```

Convert predicted BAT coordinates into Cartesian coordinates and
insert them into the corresponding reference configurations.

Reference BAT targets are also reconstructed to verify the coordinate
transformation.

### 6. Calculate RMSD and COM deviations

```bash
python -m figures.fig03.compute_rmsd
```

Calculate per-atom RMSD without structural alignment and the deviation
of each reconstructed bead center of mass from its reference position.

The 95% confidence intervals are estimated using 4,000 block bootstrap
resamples with a block size of 500 frames.

### 7. Generate Figure 3

```bash
python -m figures.fig03.plot_rmsd --layout main
```

## Outputs

All generated files are stored under `outputs/fig03/`.

| File or directory | Description |
|---|---|
| `ref_stride5_10k.nc` | Reference atomistic trajectory |
| `make_subset.json` | Reference trajectory validation |
| `tfrecords/` | Teacher-forced model inputs |
| `predictions/` | Predicted and reference BAT coordinates |
| `pdb/` | Reconstructed atomistic configurations |
| `fig03_clean_data.npz` | RMSD and COM deviation data |
| `rmsd_summary.txt` | Numerical results and confidence intervals |
| `rmsd_per_atom_and_com.pdf` | Figure 3 in PDF format |
| `rmsd_per_atom_and_com.png` | Figure 3 in PNG format |

## Reproducibility

The prediction workflow uses a base random seed of 20261112.
For each decoder and partition, the seed is calculated as

    seed = 20261112 + 10 * partition_index + decoder_index

The decoder order is BB_n, SC1_n, SC2, SC3, BB_c and SC1_c.

The bootstrap random seed is 20261111.

The six decoders generate a total of 80,000 bead-level predictions
across 10,000 reference configurations.
