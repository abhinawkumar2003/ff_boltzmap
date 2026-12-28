# Figure S2 — Teacher-forced errors versus intrinsic fluctuations

Per-atom deviations of the teacher-forced reconstructions (Figure 3)
compared with the intrinsic fluctuations of the same atoms at fixed CG
coordinates, estimated from restrained MD.

For each bead, the intrinsic fluctuations come from MD in which the
atoms of the preceding beads are fixed at their reference positions and
the current and later beads are restrained to their reference
centre-of-mass positions.

## Input data

```text
outputs/fig03/
├── ref_stride5_10k.nc          # Figure 3, step 1
└── pdb/
    ├── <bead>.pdb              # Figure 3, step 5 (one per bead)
    └── insert_all.json
data/
├── topology/FF_emin.pdb
└── md/ideal_decoder_restrained_10k/shard{0..9}.npz   # archived restrained MD
```

Run Figure 3, steps 1–5 first (`figures/fig03/README.md`).

## Reproducing Figure S2

Run from the repository root.

### 1. (Optional) Run the restrained MD

```bash
for s in 0 1 2 3 4 5 6 7 8 9; do python -m figures.figS02.run_intrinsic_md $s 10; done
```

50 configurations of the 10,000-frame reference × 8 beads = 400 runs,
each with 2 ps of equilibration followed by 200 samples 0.5 ps apart.
The shards are independent and can run in parallel. Writes
`outputs/figS02/shards/`; this takes several hours on the CPU.

Use exactly 10 shards to reproduce the archived shards: the integrator
seed depends on the shard number, and the runs of one shard share one
random stream. `--limit`, `--settle`, `--samples` and `--every` shorten
a test run (all MD steps are 1 fs).

### 2. Calculate the deviations and fluctuations

```bash
python -m figures.figS02.compute_fluctuations
```

This reads the archived shards in `data/md/ideal_decoder_restrained_10k/`.
To use the shards of step 1 instead:

```bash
python -m figures.figS02.compute_fluctuations --shards-dir outputs/figS02/shards
```

It needs all 10 complete shards (test runs with `--limit` cannot be
analysed) and takes about 5 minutes. Equivalent atoms (the ammonium
hydrogens and carboxylate oxygens) are matched before deviations are
calculated. Confidence intervals use 2,000 bootstrap resamples (seed
20261112).

### 3. Plot the figure

```bash
python -m figures.figS02.plot_fluctuations
```

Circles mark medians, thick bars interquartile ranges, thin lines the
5th and 95th percentiles; asterisks mark equivalent atoms.

## Outputs

All generated files are stored under `outputs/figS02/`.

| File | Description |
|---|---|
| `shards/shard<s>.npz` | Step 1: restrained-MD samples |
| `results_10k.json`, `table_10k.txt` | Step 2: statistics per atom and bead |
| `fig_10k_data.npz` | Step 2: plotted data |
| `intrinsic_fluctuations.{pdf,png}` | Figure S2 |

The PDF is byte-identical to the submitted
`figSI_intrinsic_fluctuations.pdf`, and `fig_10k_data.npz` equals the
archived `data/analysis/figS02_fig03/fig_10k_data.npz`.

## Notes

- `plot_fluctuations.py` has no options: running it with `--help`
  draws the figure.
- `outputs/figS02/test/` is a test run of step 1 and can be deleted.
