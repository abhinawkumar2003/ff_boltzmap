# Figure S16 — Pooled Boltzmann reweighting at each selection stage

Total potential-energy distributions of four selection stages — no
selection (pure flow), bead-level COM penalty (M = 200), and
molecule-level selection with K = 16 and K = 64 — each shown three ways:
the reference MD (blue line), the stage's structures reweighted to the
Boltzmann distribution (filled), and the same structures unweighted
(dashed). Each panel gives the Kish ESS of its reweighting weights.

## Input data

The same paper-run decodes as Table 1 (`figures/ess/README.md`), without
the replicates:

```text
data/
├── topology/FF_emin.pdb
├── energies/
│   ├── energy_components_reference_50k.csv
│   └── energy_components_generated_50k.csv
├── caches/
│   ├── cg50k.npy
│   └── energies_k1.npy
├── decodes/
│   ├── pure_flow_50k/
│   ├── com_k1_50k/          # coords + log_probs.csv
│   ├── molsel_k16_10k/
│   └── molsel_k64_10k/
└── analysis/figS16/fig09_pure_boltzmann_k16k64_data.npz   # optional: the paper's values
```

## Reproducing Figure S16

From the repository root:

```bash
python -m figures.figS16.plot_reweighting
```

It takes a few seconds and builds on two other folders:

- **Weights** come from `figures/ess/compute_ess.py`: the plain-Boltzmann
  log weights of Table 1's paper runs, ln w = −βU − ln q (pure flow),
  −βU − S + κΣE (K = 1) and LSE_j A_j − ln K + κΣE (K > 1).
- **Style and layout** come from `figures/fig07/`: the same panels,
  colours, labels, axes and reference curve as Figure 7, with a
  three-row key and an ESS line under each stage label.

The weights are pooled over all 10,000 frames with a finite weight and
energy (9,997 for the pure flow, 10,000 otherwise) and capped at the
99th percentile, 100 (1 − 1/√10,000), of the finite log weights. This
differs slightly from Table 1, which uses 9,997 frames for every stage
and the 98.99985th percentile, so the COM-penalty ESS reads 207 here and
206 in Table 1.

| Stage | Structures | ESS (P99 cap) |
|---|---|---|
| No selection | 9,997 | 185 |
| COM penalty, M = 200 | 10,000 | 207 |
| K = 16 | 10,000 | 260 |
| K = 64 | 10,000 | 279 |

Each curve is a Gaussian kernel density estimate (scipy `gaussian_kde`,
Scott's rule, weighted), fitted to the energies within the axis range
widened by 40 kJ/mol on each side and scaled by the share of the weight
inside it.

## Outputs

All generated files are stored under `outputs/figS16/`.

| File | Description |
|---|---|
| `pooled_reweighting.pdf` | Figure S16 in PDF format |
| `pooled_reweighting.png` | Figure S16 in PNG format (600 dpi) |
| `pooled_reweighting_data.npz` | Curves, ESS and number of structures per stage |

The PDF is byte-identical to the submitted
`figS16_pure_boltzmann_reweight_only_kde.pdf` apart from its creation
date, and the ESS values equal those in
`data/analysis/figS16/fig09_pure_boltzmann_k16k64_data.npz`.
