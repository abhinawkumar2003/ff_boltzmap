# Figure S17 — Boltzmann reweighting of the directly generated structures

Free-energy surfaces of (a) the backbone (Ramachandran, φ₂ vs ψ₁) and
(b) the Phe-2 rotamer (χ₁ vs χ₂ of residue 2) for the reference MD, the
directly generated (pure flow, no selection) structures, and the same
generated structures reweighted to the Boltzmann distribution.

## Input data

```text
data/
├── reference/
│   └── single_50k/
│       └── traj_single_ff_50000frames.nc
├── decodes/
│   └── pure_flow_50k/
│       └── backmapped_single_mol_BAT_cg_trajectory_all_50000_all_all.npz
├── energies/
│   └── energy_components_generated_50k.csv
└── caches/
    └── dihedral_indices.npz
```

These are the inputs of Figure 5 too. The dihedral, free-energy and
Jensen–Shannon functions are imported from
`figures/fig05/compute_dihedrals.py`.

## Reproducing Figure S17

From the repository root:

```bash
python -m figures.figS17.plot_rama_rotamer_reweighted
```

It takes a few seconds.

**Frames**: all 50,000 frames of the reference MD and the pure-flow
decodes of the same 50,000 CG frames. A generated structure is usable
if its coordinates, energy and log q are finite: 49,987 of 50,000.

**Weights**: ln w = −βU − ln q (pooled over all usable structures), with
U the potential energy (ff15ipq + GBn2) and ln q the flow's
log-probability of the structure. ln w is capped at its 99.5th
percentile, which caps 250 structures; the Kish ESS rises from 2.7 to
491 of 49,987. `--clip` sets another percentile.

**Panels**: 48 × 48 bins on [−180°, 180°], drawn as
ΔG = −RT ln(P / P_max) (0–4.5 kcal/mol, 300 K) with contours at 1, 2
and 3 kcal/mol. χ₂ is not folded. The labels give the Jensen–Shannon
divergence (nats) from the reference MD and, for the reweighted panels,
the ESS.

| Row | JS, no selection | JS, reweighted |
|---|---|---|
| Ramachandran | 0.0073 | 0.0693 |
| Phe-2 rotamer | 0.0099 | 0.1071 |

## Outputs

All generated files are stored under `outputs/figS17/`.

| File | Description |
|---|---|
| `rama_rotamer_reweighted.pdf` | Figure S17 in PDF format |
| `rama_rotamer_reweighted.png` | Figure S17 in PNG format |
| `rama_rotamer_reweighted_data.npz` | Histograms, free energies, JS, ESS |

The PDF is byte-identical to the submitted
`rama_rotamer_3col_50k_P99p5.pdf` apart from its creation date.
