# Figure S14 — Potential-energy components

Probability densities of the total potential energy and its components
(bond, angle, dihedral, Lennard-Jones, Coulomb, generalized Born) for
the reference MD and for the directly generated (pure flow, no
selection) structures of the same 10,000 CG frames.

## Input data

```text
data/
├── topology/
│   └── FF_emin.pdb
├── energies/
│   ├── energy_components_split_reference_10k.csv   # plotted
│   ├── energy_components_split_generated_10k.csv   # plotted
│   ├── energy_components_reference_50k.csv         # step 1 only
│   └── energy_components_generated_50k.csv         # step 1 only
├── reference/
│   └── single_50k/
│       └── traj_50000frames.pdb                    # step 1 only
└── decodes/
    └── pure_flow_50k/                              # step 1 only
```

The `energies/` files come from `boltzmap_data_energies.tar.gz`,
`traj_50000frames.pdb` from `boltzmap_data_reference.tar.gz`.

The frames are the 10,000 CG frames of the main text (source frames 0,
5, …, 49,995). The generated set has 9,999 of them: the decode of CG
frame 21,775 has non-finite coordinates.

## Reproducing Figure S14

Run from the repository root.

### 1. (Optional) Recompute the Lennard-Jones and Coulomb energies

```bash
python -m figures.figS14.compute_split_energy
```

In ff15ipq + GBn2, OpenMM's NonbondedForce holds Lennard-Jones and
vacuum Coulomb together, so the `lj` column of the 50k energy tables is
LJ + Coulomb. This step splits that force into an LJ-only copy (all
charges set to 0) and a Coulomb-only copy (all epsilons set to 0) and
evaluates both on OpenMM's Reference platform. The other columns are
copied from the 50k tables, as in the paper.

It writes `outputs/figS14/energy_components_split_*_10k.csv`, checks
that LJ + Coulomb equals the 50k tables' non-bonded energy, checks that
the LJ and Coulomb columns equal the deposited ones in `data/energies/`,
and prints PASS or FAIL. It takes a few seconds.

### 2. Plot the figure

```bash
python -m figures.figS14.plot_energy_decomposition
```

This reads the deposited tables in `data/energies/`. To plot the tables
of step 1 instead:

```bash
python -m figures.figS14.plot_energy_decomposition --energies outputs/figS14
```

Each panel uses the paper's rules:

- **Window**: the full reference range, stretched to the generated
  set's central 99% but by no more than two reference spans on either
  side, plus 3% padding.
- **Bins**: 120 equal bins across the window.
- **Values outside the window** are skipped. Each value inside weighs
  1 / (N × bin width), with N the whole set (10,000 or 9,999), so the
  area inside a panel is the share of the set inside the window.
- **y limit**: 1.12 × the highest bin of either set.

The script prints each window and the share of each set outside it.
No reference value lies outside any window.

## Outputs

All generated files are stored under `outputs/figS14/`.

| File | Description |
|---|---|
| `energy_decomposition.pdf` | Figure S14 in PDF format |
| `energy_decomposition.png` | Figure S14 in PNG format (600 dpi) |
| `energy_decomposition_summary.csv` | Window and share outside it, per panel and set |
| `energy_components_split_*_10k.csv` | Recomputed energy tables (step 1) |

## Notes

- The histograms are identical to the submitted
  `figS14_energy_decomp_10k.pdf`: every outline matches in shape and
  relative height to within 1e-7. The page size and panel frames are
  the same. The paper's builder placed the tick labels, x labels and
  legend with its own layout solver; this script uses matplotlib's
  placement, so these sit up to about 0.5 mm differently.
- The SI caption in `supporting_information.tex` (17 December 2026
  version) still describes an older six-panel figure (Total, Bond,
  Dihedral, LJ, Angle, GB). The submitted figure has seven panels, with
  LJ and Coulomb separate, in the order a–g above.
