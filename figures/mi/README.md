# Figure 8 and Figures S8–S12 — Mutual information between internal coordinates

Mutual information (MI) between pairs of BAT coordinates measures how
strongly they are coupled. These figures compare the coupling in the
reference MD with that in the backmapped structures, within each bead
and across beads.

| Figure | Content | Script |
|---|---|---|
| Figure 8 | Cross-bead MI maps (bead-averaged) for the reference and four backmapping stages | `plot_cross_bead.py` |
| Figure S8 | Within-bead MI maps: reference vs teacher-forced decoder | `plot_within_bead.py` |
| Figure S9 | MI matrices of all 103 internal coordinates: reference above the diagonal, one backmapping stage below it (four panels) | `plot_full_matrix.py` |
| Figure S10 | Distributions of selected cross-bead coordinate pairs | `plot_correlations.py` |
| Figures S11, S12 | Within-bead and cross-bead MI tables for selected pairs | `plot_mi_tables.py` |

All scripts are in this folder; each writes into the output folder of
its figure (`outputs/fig08/`, `figS08/`, `figS09/`, `figS10_S12/`).

## Input data

```text
outputs/fig03/predictions/<decoder>_BAT_samples_targets.npz   # Figure 3 (Figure S8 only)
data/
├── reference/single_50k/traj_single_ff_50000frames.nc
├── decodes/
│   ├── pure_flow_50k/                  # no selection
│   ├── com_k1_50k/                     # COM penalty (K = 1)
│   ├── molsel_k16_10k/                 # K = 16
│   └── molsel_k64_10k/                 # K = 64
├── models/june9_26/<bead>_bat_object.pkl
└── topology/FF_emin.pdb
```

The teacher-forced predictions come from Figure 3, steps 1–4, or can be
copied from the archive (byte-identical files):

```bash
mkdir -p outputs/fig03/predictions
```

```bash
cp data/decodes/teacher_forced_10k/*_BAT_samples_targets.npz outputs/fig03/predictions/
```

## Method

- **Coordinates**: the BAT coordinates of every decoder, computed from
  Cartesian coordinates (`bat_coordinates.py`), on the 10,000 CG frames
  of the main text (source frames 0, 5, …, 49,995).
- **Ensembles** ("tiers"): reference MD, no selection, COM penalty,
  K = 16 and K = 64; for Figure S8 the teacher-forced decoder.
- **Estimator**: the Kraskov–Stögbauer–Grassberger (KSG, algorithm 1)
  k-nearest-neighbour estimator (`ksg.py`) with k = 4, the maximum norm
  and periodic distances for torsions; MI in nats. Each coordinate is
  scaled by its root-mean-square pair distance.
- **Tables (S11, S12)** (`mutual_information.py`): the coordinate pairs
  are those of `selected_pairs.csv`. A pair is significant if its
  reference MI exceeds the 99.9th percentile of a 2,000-permutation null
  distribution (seed 0). The reference uncertainty σ comes from 40
  half-splits of the frames (σ = SD / √2); a triangle marks a generated
  MI more than 1.96 σ from the reference.

## Reproducing the figures

Run from the repository root, in this order.

### 1. MI within beads and across all coordinates

```bash
python -m figures.mi.compute_mi
```

`--scope within` computes only the within-bead MI (Figure S8, about
1 minute), `--scope full` only the full matrices (Figures 8 and S9,
about 6 minutes); the default does both. `--workers` sets the number of
parallel processes (default 4).

### 2. Figures 8, S9 and S8

```bash
python -m figures.mi.plot_cross_bead
```

```bash
python -m figures.mi.plot_full_matrix
```

```bash
python -m figures.mi.plot_within_bead
```

### 3. MI of the selected pairs

```bash
python -m figures.mi.compute_correlations
```

About 1.5 minutes.

### 4. Figure S10

```bash
python -m figures.mi.compute_distributions
```

```bash
python -m figures.mi.plot_correlations
```

### 5. Figures S11 and S12

```bash
python -m figures.mi.plot_mi_tables
```

## Outputs

| File | Description |
|---|---|
| `outputs/figS08/within_bead_mi.npz` | Step 1: within-bead MI, reference and teacher-forced |
| `outputs/fig08/mi_matrices.npz` | Step 1: full MI matrices and bead averages of every tier |
| `outputs/fig08/cross_bead_mi.{pdf,png}` | Figure 8 |
| `outputs/figS09/full_mi_matrix.{pdf,png}` | Figure S9 |
| `outputs/figS08/within_bead_mi.{pdf,png}` | Figure S8 |
| `outputs/figS10_S12/{within,cross}_bead.csv` | Step 3: MI of the selected pairs per tier, null threshold, σ |
| `outputs/figS10_S12/mi_statistics.npz` | Step 3: half-split values and the reference matrix |
| `outputs/figS10_S12/crossbead_distributions.npz` | Step 4: coordinates of the Figure S10 pairs |
| `outputs/figS10_S12/crossbead_correlations.{pdf,png}` | Figure S10 |
| `outputs/figS10_S12/mi_within_bead_table.{pdf,png}` | Figure S11 |
| `outputs/figS10_S12/mi_cross_bead_table.{pdf,png}` | Figure S12 |

Every MI value equals the archived values in `data/analysis/mi/` and
`data/analysis/figS10_S12/` exactly.

## Notes

- `selected_pairs.csv` lists the rows of the published tables, which
  were chosen on an earlier 417-frame analysis; they are not the
  top-ranked pairs of the 10,000-frame analysis.
- The root scripts `plot_mi_knn.py` and `plot_mi_kl_div.py` are from
  the original GitLab code and use a different estimator (scikit-learn,
  k = 3, not periodic); they are not used for the paper figures.
