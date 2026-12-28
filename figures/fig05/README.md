# Figure 5 and Figure S13 — Free-energy surfaces of the dihedrals

Free energies dG = −RT ln(P / P_max) (300 K) of backbone and side-chain
dihedral angles for the reference MD and the directly generated (pure
flow) structures, on 48 × 48 bins.

## Input data

```text
data/
├── reference/single_50k/traj_single_ff_50000frames.nc
├── decodes/pure_flow_50k/backmapped_single_mol_BAT_cg_trajectory_all_50000_all_all.npz
└── caches/dihedral_indices.npz
```

## Reproducing the figures

From the repository root:

### 1. Calculate the dihedral angles

```bash
python -m figures.fig05.compute_dihedrals
```

Writes `outputs/fig05/dihedrals.npz` (the plot scripts compute it if it
is missing).

### 2. Figure 5 (backbone, Phe-2)

```bash
python -m figures.fig05.plot_free_energy --cmap plasma --continuous --title-a "Backbone conformation" --no-js --out backbone_phe2_free_energy
```

### 3. Figure S13 (Phe-1 rotamer)

```bash
python -m figures.fig05.plot_free_energy --cmap plasma --phe 1 --rotamer-only --continuous
```

The default options (`--cmap blues --levels 0.5`) do not make the paper
figures; use the commands above.

## Outputs

| File | Figure |
|---|---|
| `outputs/fig05/backbone_phe2_free_energy.{pdf,png}` | Figure 5 |
| `outputs/fig05/figSI_phe1_rotamer_plasma_continuous.{pdf,png}` | Figure S13 (JS 0.0249 nats) |
| `*_data.npz` | plotted histograms and free energies |

Both PDFs are byte-identical to the submitted files apart from their
creation date.
