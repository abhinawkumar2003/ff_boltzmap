# Figure 7 — Potential energies at successive selection stages

Total potential-energy distributions before any MD relaxation, for the
reference MD and four backmapping stages: direct flow generation (no
selection), bead-level COM-penalty selection (M = 200, K = 1), and
molecule-level energy selection with K = 16 and K = 64 candidates.

## Input data

```text
data/
├── energies/
│   ├── energy_components_reference_50k.csv   # reference MD
│   └── energy_components_generated_50k.csv   # no selection
├── caches/
│   └── energies_k1.npy                       # COM penalty (K = 1)
└── decodes/
    ├── molsel_k16_10k/..._candidates.npz     # K = 16: every candidate's U and weight
    └── molsel_k64_10k/..._candidates.npz     # K = 64
```

## Reproducing Figure 7

Run from the repository root.

### 1. Calculate the distributions

```bash
python -m figures.fig07.compute_energy_tiers
```

Uses the 10,000 CG frames of the main text (source frames 0, 5, …,
49,995). Histograms have 76 bins of 2.5 kJ/mol from −270 to −80 kJ/mol
and are normalised over the whole ensemble, so the area on the axis is
the share of structures inside it.

For K = 16 and K = 64, the distribution is by default the mixture of all
K candidates of each frame, each weighted by its probability of being
selected (the softmax of the candidate log weights). This is the
expected distribution of the selected structure. With
`--selected-only`, the structures the decodes actually selected are
used instead, with equal weights.

### 2. Plot the figure

```bash
python -m figures.fig07.plot_energy_tiers
```

Pass `--selected-only` to both steps for the selected-structure version.

## Outputs

All generated files are stored under `outputs/fig07/`.

| File | Description |
|---|---|
| `energy_tiers.{npz,csv}` | Histograms, medians, on-axis shares |
| `energy_distributions.{pdf,png}` | Figure 7 |
| `*_selected.*` | The `--selected-only` versions (not in the paper) |

| Stage | Median U (kJ/mol) |
|---|---|
| Reference MD | −213.36 |
| No selection | −56.89 |
| COM penalty | −186.19 |
| K = 16 | −205.34 |
| K = 64 | −208.19 |

The PDF is byte-identical to the submitted
`energy_hist_after_rosenbluth.pdf` apart from its creation date.

## Notes

- The weighted medians for K = 16 and K = 64 differ from the paper's
  in the sixth decimal (e.g. −205.343938 vs −205.343943): the script
  takes the first value where the cumulative weight passes one half,
  the paper interpolated. The medians are not plotted.
