# BoltzMap: probabilistic backmapping of diphenylalanine

BoltzMap turns coarse-grained (CG) configurations of diphenylalanine
(FF; 8 CG beads per molecule) back into all-atom structures. Six
bead-specific normalizing-flow decoders generate the internal (BAT)
coordinates of each bead's atoms, conditioned on the CG configuration
and the atoms already placed. Structures are then selected and
reweighted so that the ensemble approaches the Boltzmann distribution:

1. **Bead-level selection**: for each bead, M = 200 trials; one is
   kept with probability ∝ exp(−κ |COM − R|²), κ = 2×10⁴ Å⁻²
   (a penalty on the distance of the bead's centre of mass from its CG
   site).
2. **Molecule-level selection**: K whole-molecule candidates (K = 16
   or 64); one is kept with probability ∝ its importance weight
   exp(−βU − S).
3. **Refinement**: 2 ps of MD with every bead's centre of mass
   restrained to its CG site.

This repository holds the code of the paper: training, backmapping,
refinement, and one folder per figure or table. Every figure script
has been checked against the submitted figure (see each folder's
README).

## Setup

```bash
conda env create -f env_ff_assembly.yaml
```

```bash
conda activate ff_assembly
```

The environment pins TensorFlow 2.15.0, TensorFlow Probability 0.23.0,
NumPy 1.26.4, MDAnalysis 2.4.3, geometric-algebra-attention 0.5.1 and
vae-mol-sim at commit 01caef5 (installed from GitLab by pip; no manual
step). Run every command from the repository root.

## Data

Data are not stored in git. Unpack the tarballs of the BoltzMap data
record into `data/` (or point `BOLTZMAP_DATA` to another folder with
the same layout):

```bash
mkdir -p data
```

```bash
tar xzf boltzmap_data_decodes.tar.gz -C data
```

and the same for each tarball you need:

| Tarball | Folder | Used by |
|---|---|---|
| `topology` | `data/topology/` | everything |
| `cg` | `data/cg/` | decoding, refinement |
| `models` | `data/models/june9_26/` | decoding, Figs 3–4, S1, S8, Tables S1–S2 |
| `reference` (617 MB) | `data/reference/` | Figs 3, 5, 9, S2, S14, S17, MI figures, Tables S1–S2 |
| `energies` | `data/energies/` | Figs 6, 7, S14–S17, Table 1 |
| `decodes` | `data/decodes/` | most figures |
| `md` | `data/md/` | Figs 6, S2, S15, κ × M table |
| `caches` | `data/caches/` | Figs 5, 7, 9, Table 1, κ × M table |
| `analysis` | `data/analysis/` | Fig 4 insets; the paper's values for the checks |
| `replicates` (2.5 GB) | `data/replicates/` | Table 1 only |
| `training`, `expected` | — | not needed |

The scripts read the data record's files unchanged; the figure checks
were run on files byte-identical to it.

## Repository layout

| Path | What it is |
|---|---|
| `prep_inputs.py`, `tf_data_io.py`, `coord_transforms.py` | Training records from all-atom trajectories; BAT coordinates |
| `train_and_analyze.py` | Builds, trains and samples the decoders |
| `full_backmap_com_penalty.py` | The backmapping model with bead-level selection |
| `decode_molsel_single.py`, `decode_molsel_box.py` | Backmapping with both selection levels: single molecule, 120-molecule box |
| `refine_md_fiber_single.py`, `refine_md_fiber_box.py` | COM-restrained MD refinement of the decodes |
| `make_bat_targets.py`, `predict_teacher_forced.py` | Teacher-forced predictions (Fig 3) |
| `energy.py`, `mapping.py`, `md.py` | OpenMM energies, CG mapping, MD helpers |
| `ess_tools.py` | Effective sample size |
| `bat_coordinates.py`, `ksg.py`, `mutual_information.py` | Mutual-information analysis |
| `figures/` | One folder per figure or table, each with a README |
| `outputs/` | Everything the scripts write (not in git) |
| `data/` | Inputs (not in git) |

The remaining root files (`CG_flow.py`, `bat2xyz.py`, `cg_com_input_decode.py`,
`full_backmap.py`, `mc_sim.py`, `plot_*.py`, `vae_train_analyze.py`,
`xyz2bat.py`, `train_and_analyze_torsion_centered.py`, `system_prep.ipynb`,
`slurm_example.sh` and the four PDB files) are from the original GitLab
repository; the paper's pipeline does not use them.

## Pipeline

The trained decoders and all decodes and MD runs of the paper are in
the data record, so the figures can be made without running steps 1–4.

### 1. Training records

```bash
mkdir -p outputs/train_data && cd outputs/train_data
```

```bash
python ../../prep_inputs.py ../../data/topology/box_FF_N120_dens50.0.pdb ../../data/reference/box120/traj.nc
```

From the 120-molecule reference run (1,000 frames): one TFRecord file
per bead label and molecule (`<label>_BAT_<molecule>.tfrecord`, and the
same in Cartesian coordinates, `_XYZ_`), plus the BAT objects of the
first molecule (`<label>_bat_object.pkl`), written to the current
folder. Run step 2 in the same folder.

### 2. Training

```bash
python ../../train_and_analyze.py train BB_n BAT --data BB_n_BAT_*.tfrecord --use_normalizing_flow true
```

One decoder per call (BB_n, SC1_n, SC2, SC3, BB_c, SC1_c). SC2 and SC3
serve both residues and take the files of both, e.g.
`--data SC2_n_BAT_*.tfrecord SC2_c_BAT_*.tfrecord`. The decoder is
written to `<bead>_BAT_decoder/`. Every tenth file is held out for
validation; Adam with global gradient-norm clipping 1.0, batch 64,
100 epochs, the checkpoint of the lowest validation loss is kept.
See the known issues below before retraining.

### 3. Backmapping

```bash
python decode_molsel_single.py
```

```bash
python decode_molsel_box.py
```

The single-molecule decode backmaps the 10,000 CG frames 0, 5, …, 49,995
(M = 200, κ = 2×10⁴ Å⁻², K = 16) and writes to `outputs/`; the box
decode backmaps the 1,000 frames of the replica box and writes to
`outputs/box/`. `PILOT_FRAMES=N` (environment variable) decodes only
the first N frames into `outputs/pilot_N/` or `outputs/box/pilot_N/`.
The full runs need a GPU.

### 4. Refinement

```bash
python refine_md_fiber_single.py run <decode>_coords.npy --shard 0 --nshards 4
```

```bash
python refine_md_fiber_box.py <decode>_coords.npy
```

See the scripts' docstrings; the box refinement needs a GPU.

### 5. Figures and tables

Follow the README of each folder.

## Figures and tables

| Item | Folder |
|---|---|
| Figs 1, 2 | Diagrams drawn in PowerPoint; the decks are in the deposit's code record, not here |
| Fig 3 | `figures/fig03` |
| Fig 4, Figs S3–S7 | `figures/fig04` |
| Fig 5, Fig S13 | `figures/fig05` |
| Fig 6 | `figures/fig06` |
| Fig 7 | `figures/fig07` |
| Fig 8, Figs S8–S12 | `figures/mi` |
| Fig 9 | `figures/fig09` |
| Table 1 | `figures/ess` |
| Methods: choice of κ and M | `figures/kappa_M` |
| Tables S1, S2 | `figures/tableS1_S2` |
| Fig S1 | `figures/figS01` |
| Fig S2 | `figures/figS02` |
| Fig S14 | `figures/figS14` |
| Fig S15 | `figures/figS15` |
| Fig S16 | `figures/figS16` |
| Fig S17 | `figures/figS17` |
| TOC graphic | not ported (a VMD render) |

Figs 4 and S8 need the teacher-forced predictions that Fig 3 writes to
`outputs/fig03/predictions/`. To skip Fig 3's 1.5 h of sampling, copy
the archived ones (byte-identical):

```bash
mkdir -p outputs/fig03/predictions
```

```bash
cp data/decodes/teacher_forced_10k/*_BAT_samples_targets.npz outputs/fig03/predictions/
```

## Known issues

- **`steps_per_epoch` in `train_and_analyze.py`** is hard-coded to
  3,375. The June 2026 decoders BB_n, SC1_n, BB_c and SC1_c were
  trained with 1,687 steps per epoch (⌊108,000 records / 64⌋; their
  checkpoints confirm it), SC2 and SC3 with 3,375. Retraining those four
  with the script as it is would not repeat the paper's runs.
- **Fig 4 and the MI figures** read the teacher-forced predictions from
  `outputs/fig03/predictions/` (see above), not from `data/`.
- **Supporting Information text**: Table S2 does not list the gradient
  clipping (global norm 1.0); the paragraph before Table S2 cites the
  wrong table for the dimensions and parameter counts; the Fig S14
  caption describes an older six-panel version of the figure.
