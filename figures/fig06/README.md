# Figure 6 — Energies of directly generated structures and their restrained relaxation

(a) Potential-energy distributions of the reference MD and of the
directly generated (pure flow, no selection) structures.
(b) What happens to the generated structures during 4 ps of
COM-restrained MD: the share whose energy falls below and stays above
the highest reference energy, and the share for which the MD failed.

## Input data

```text
data/
├── energies/
│   ├── energy_components_reference_50k.csv
│   └── energy_components_generated_50k.csv
└── md/
    └── refine10k_restrained4ps_nosel/
        └── rec_nosel_shard{0..7}of8.npz   # restrained MD of the 10,000 structures
```

The restrained MD is read from the data record
(`boltzmap_data_md.tar.gz`); it is not rerun here.

## Reproducing Figure 6

Run from the repository root.

### 1. Calculate the distributions and the relaxation statistics

```bash
python -m figures.fig06.compute_energy
```

Uses the 10,000 CG frames of the main text (source frames 0, 5, …,
49,995). Energies are ff15ipq + GBn2 in kJ/mol; the restrained-MD
energies exclude the COM restraint.

Each of the 10,000 restrained runs ends in one of three ways:

| Outcome | Runs |
|---|---|
| completed | 7,912 |
| stopped by an OpenMM error (the structure blew up) | 1,599 |
| not started: energy above 10⁷ kJ/mol at t = 0 | 489 |

### 2. Plot the figure

```bash
python -m figures.fig06.plot_energy
```

## Outputs

All generated files are stored under `outputs/fig06/`.

| File | Description |
|---|---|
| `energy_relaxation.npz` | Panel (a) histograms and medians; panel (b) counts and failure reasons |
| `restrained_4ps_noselection.{pdf,png}` | Figure 6 |

Panel (a) equals the archived `data/analysis/fig06/fig06_two_panel_data.npz`
exactly (medians −213.36 kJ/mol for the reference and −56.86 kJ/mol for
the generated structures; 3,350 generated structures above 200 kJ/mol).
Panel (b) equals the paper's counts in all 30 cells.

## Notes

- The plot is redrawn rather than ported, so the PDF is not
  byte-identical to the submitted `restrained_4ps_noselection.pdf`: its
  page is 1 mm taller and the "⁻¹" in the axis labels is a Unicode
  superscript rather than mathtext. The plotted values are the same.
