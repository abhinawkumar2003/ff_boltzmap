# κ × M sweep — the choice of the COM-penalty strength

The Methods state:

> To determine an appropriate value of κ, we considered values of
> 2×10³, 5×10³, and 2×10⁴ Å⁻². We found that, for M = 200,
> κ = 2×10⁴ Å⁻² leads to close alignment of COM positions to reference
> CG beads.

This folder makes the table behind that statement.

## The sweep

The same 417 CG frames (source frames 0, 120, …, 49,920) were decoded
with K = 16 molecule-level selection at six settings: κ ∈ {2×10³, 5×10³,
2×10⁴} Å⁻² and M ∈ {50, 200} bead-level trials. Every selected structure
was then relaxed with 2 ps of COM-restrained MD at its own κ (energies
at 0, 0.2 and 2 ps). The decodes ran on the cluster, the relaxations on
the Mac; both are archived and read here.

## Input data

From `boltzmap_data_decodes.tar.gz`, `boltzmap_data_md.tar.gz` and
`boltzmap_data_caches.tar.gz`:

```text
data/
├── decodes/
│   ├── kappa_M_sweep/
│   │   ├── kappa{2000,5000}_M{50,200}/, kappa20000_M50/
│   │   └── sweep_summary.npz          # the paper's values (for the check)
│   └── molsel_k16_sweep417/           # kappa = 2e4, M = 200
├── md/
│   └── kappa_M_sweep_restrained2ps/refined_kappa<k>_M<m>.npz
├── caches/
│   ├── ref_frames.npz                 # the 417 reference frames and energies
│   ├── cg50k.npy
│   └── dihedral_indices.npz
└── topology/FF_emin.pdb
```

## Making the table

From the repository root:

```bash
python -m figures.kappa_M.make_sweep_table
```

It takes about 10 seconds, prints the table, and compares all 66 values
with `sweep_summary.npz` (PASS or FAIL).

| Column | Meaning |
|---|---|
| decode wall (s) | from the decode's manifest |
| \|dCOM\| P50, P99 (Å) | distance of every bead's centre of mass from its CG site, over all 8 beads and 417 frames, before MD |
| per-frame ESS | median over frames of the Kish ESS of the 16 candidate weights |
| gap before MD / 0.2 ps / 2 ps | mean paired U(decoded) − U(reference) (kJ/mol), with a block-bootstrap 95% interval (blocks of 8 frames, 2,000 resamples) |
| JS(E) before / 2 ps | Jensen–Shannon divergence of the energy histogram (42 bins, −270 to −130 kJ/mol) from the reference |
| JS(Rama) before / 2 ps | the same for the (φ₂, ψ₁) Ramachandran histogram (24 × 24 bins) |

The dihedral and Jensen–Shannon functions are imported from
`figures/fig05/compute_dihedrals.py`.

## Result

| κ (Å⁻²) | M | \|dCOM\| P50 (Å) | \|dCOM\| P99 (Å) |
|---:|---:|---:|---:|
| 2,000 | 50 | 0.0134 | 0.0415 |
| 2,000 | 200 | 0.0132 | 0.0393 |
| 5,000 | 50 | 0.0100 | 0.0278 |
| 5,000 | 200 | 0.0100 | 0.0266 |
| 20,000 | 50 | 0.0064 | 0.0161 |
| 20,000 | 200 | **0.0059** | **0.0151** |

κ = 2×10⁴ Å⁻² with M = 200 holds the bead centres of mass closest to
their CG sites. After 2 ps of restrained MD the energy and
Ramachandran distributions of all six settings are similarly close to
the reference (JS(E) 0.020–0.030, JS(Rama) 0.031–0.037).

## Outputs

| File | Description |
|---|---|
| `outputs/kappa_M/kappa_M_sweep_table.md` | the table |
| `outputs/kappa_M/kappa_M_sweep_table.csv` | every value at full precision, with the interval bounds |

## Notes

- The archived summary also has a PSIS k-hat column. It is not computed
  here: k-hat is not reported in the paper (see `ess_tools.py`).
- The sweep's MD driver would have energy-minimised a structure that
  started above 1e5 kJ/mol. That never happened: no selected structure
  met the condition, and the relaxations' t = 0 energies equal the
  decoder's energies to within 4×10⁻⁴ kJ/mol in all six settings.
- The restrained MD of the sweep is read from the archive, not rerun.
  `refine_md_fiber_single.py` uses the same protocol, but at the fixed
  κ = 2×10⁴ Å⁻² and with the checkpoints of the main runs.
