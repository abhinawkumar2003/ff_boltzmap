# Figure S15 — Paired energy bias during restrained relaxation

The paired difference between the potential energy of each backmapped
structure and that of its reference configuration (same CG frame), as
a function of COM-restrained MD time, for bead-level selection alone
(K = 1) and with molecule-level selection over K = 16, 64 and 256
candidates.

## Input data

```text
data/
├── md/refine10k_restrained2ps/
│   └── k{1,16,64,256}_refined10k.npz        # 2 ps restrained MD of each decode
└── energies/energy_components_reference_50k.csv
```

The relaxations are archived (`boltzmap_data_md.tar.gz`). They can be
regenerated with `refine_md_fiber_single.py` (see its docstring), e.g.
for K = 16 in four parallel shards:

```bash
python refine_md_fiber_single.py run data/decodes/molsel_k16_10k/molsel_single_BAT_cg_trajectory_all_50000_K16_weight_coords.npy --shard 0 --nshards 4
```

(and shards 1–3), then `merge` with `--nshards 4`. For K = 1 use the
50,000-frame
`data/decodes/com_k1_50k/backmapped_single_mol_BAT_cg_trajectory_all_50000_all_coords.npy`
with `--every 5`.
Velocities are not seeded, so a rerun agrees with the archive
statistically, not bit for bit.

## Reproducing Figure S15

Run from the repository root.

### 1. Calculate the paired energy bias

```bash
python -m figures.figS15.compute_energy_bias
```

For every structure that survives the relaxation, U(t) − U_ref of the
same CG frame at 0, 0.2, 0.5, 1 and 2 ps; the mean over structures with
a block-bootstrap 95% interval (blocks of 8 structures, 2,000
resamples).

| Stage | Surviving structures |
|---|---|
| K = 1 | 9,940 |
| K = 16 | 9,996 |
| K = 64 | 9,998 |
| K = 256 | 9,998 |

### 2. Plot the figure

```bash
python -m figures.figS15.plot_energy_bias
```

## Outputs

All generated files are stored under `outputs/figS15/`.

| File | Description |
|---|---|
| `paired_energy_bias.csv` | Mean bias and interval per stage and time |
| `paired_energy_bias.{pdf,png}` | Figure S15 |

All 20 rows of the CSV equal the archived
`data/analysis/figS15/fig_relax10k_k1_k16_k64_k256.csv` to within 1e-15.

## Notes

- U(t) is the energy of the restrained runs, which constrain the bonds
  to hydrogen (HBonds); the reference energies in the CSV were computed
  without constraints. The paper compares them the same way.
- The plot is redrawn: it matches the submitted
  `fig_relax10k_k1_k16_k64_k256.pdf` visually, but its y limits and
  label positions are fixed numbers, so different data could fall
  outside them.
