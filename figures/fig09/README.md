# Figure 9 — Backmapping a 120-molecule box

Backmapping of an independent replica of the 120-molecule reference MD
with K = 16 molecule-level selection, followed by COM-restrained MD:

- (a) the energy of the whole box per molecule, for the reference and
  for the decoded boxes at 0, 0.5, 1 and 2 ps of restrained MD;
- (b) the intermolecular (interaction) energy per molecule of the
  reference, the decoded and the refined boxes;
- (c) the median excess energy of the decoded boxes over the reference
  along the restrained MD.

## Input data

```text
data/
├── topology/box_FF_N120_dens50.0.pdb
├── reference/box120_replica/traj_rep1.nc        # replica reference MD, 1,000 frames
├── decodes/box120_replica_k16/outputs/
│   ├── molsel_box_..._K16_weight_coords.npy     # decoded boxes (K = 16)
│   ├── molsel_box_..._K16_weight_per_molecule.npz
│   ├── molsel_box_..._K16_weight_coords_refined2ps.npz        # 2 ps restrained MD
│   └── molsel_box_..._K16_weight_coords_refined2ps_coords.npy
└── caches/box_panels_cache_replica_1000.npz     # energies of the three ensembles
```

The decode and its relaxation ran on the cluster (CUDA); their outputs
are read from the data record. In this repository they are made by

```bash
python decode_molsel_box.py
```

```bash
python refine_md_fiber_box.py <stem>_coords.npy
```

(see the scripts' docstrings; the refinement needs a GPU for 1,000
boxes).

## Reproducing Figure 9

Run from the repository root.

### 1. (Optional) Recompute the energies

```bash
python -m figures.fig09.compute_box_energy
```

For the reference, the decoded and the refined boxes it calculates the
energy of the whole box, of each molecule alone, and their difference,
the interaction energy (ff15ipq + GBn2, NoCutoff, HBonds, kJ/mol). It
takes about 37 minutes on the CPU; `--limit N` processes only the first
N boxes of each ensemble.

### 2. Plot the figure

```bash
python -m figures.fig09.plot_box_energy
```

The decoded boxes' energies along the MD come from the refinement
output (`..._coords_refined2ps.npz`). The reference box energies and
all interaction energies come from the archived energy cache
`data/caches/box_panels_cache_replica_1000.npz`, not from the output of
step 1. Step 1 reproduces the cache to within 0.024 kJ/mol (boxes of
about −26,000 kJ/mol), with the same boxes finite.

The figure uses the 933 of the 1,000 decoded boxes whose energy is
finite at every checkpoint of the 2 ps relaxation.

## Outputs

All generated files are stored under `outputs/fig09/`.

| File | Description |
|---|---|
| `box_energy.npz` | Step 1: energies of the three ensembles (`*_first<N>.npz` with `--limit`) |
| `box_energy.{pdf,png}` | Figure 9 |
| `box_energy_data.npz` | Plotted data |

At 600 dpi the figure renders the same as the submitted
`boxed_120mol_decoding_plus_md.pdf` (no pixel differs beyond
anti-aliasing); the PDF bytes differ.

## Notes

- The box reference MD used CutoffPeriodic with a 3 nm cutoff; all
  energies here, including the reference's, are recomputed with
  NoCutoff, so the three ensembles are compared in one convention.
- `outputs/fig09/box_energy_first3.npz` is a test run of step 1 and can
  be deleted.
