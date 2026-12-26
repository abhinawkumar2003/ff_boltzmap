# Table 1 — Effective sample size at each selection stage

This workflow calculates the plain-Boltzmann effective sample size (ESS)
of the backmapped structures and the energy of the kept structures at
five selection stages: pure flow (no selection), bead-level selection
(K = 1), and molecule-level selection with K = 16, 64 and 256
candidates.

Each stage has four runs: the decode used in the paper (marked † in the
table) and three independent replicate decodes r1–r3 of the same
10,000 coarse-grained frames. Every cell of Table 1 is the mean ± SD of
the four runs.

## Input data

The following files and directories are required under `data/`.
They come from the data record: `replicates/` from
`boltzmap_data_replicates.tar.gz`, `decodes/` from
`boltzmap_data_decodes.tar.gz`, `caches/` from
`boltzmap_data_caches.tar.gz`, and so on.

```text
data/
├── topology/
│   └── FF_emin.pdb
├── energies/
│   ├── energy_components_reference_50k.csv
│   └── energy_components_generated_50k.csv
├── caches/
│   ├── cg50k.npy              # CG bead positions of all 50,000 frames
│   └── energies_k1.npy        # energies of the bead-level (K = 1) decode
├── decodes/
│   ├── pure_flow_50k/         # paper run, pure flow
│   ├── com_k1_50k/            # paper run, K = 1 (coords + log_probs.csv)
│   ├── molsel_k16_10k/        # paper run, K = 16
│   ├── molsel_k64_10k/        # paper run, K = 64
│   └── molsel_k256_10k/       # paper run, K = 256
├── replicates/                # replicate runs r1-r3 of every stage
│   ├── noselection_r{1,2,3}/
│   ├── bead_r{1,2,3}/
│   ├── k16_r{1,2,3}/
│   ├── k64_r{1,2,3}_s{1,2}/   # K = 64 was decoded in two shards
│   └── k256_r{1,2,3}/
└── analysis/
    └── table1/
        └── four_run_values.json   # optional: the paper's values, for the check
```

## Reproducing Table 1

Activate the environment defined in `env_ff_assembly.yaml` and run the
following commands from the repository root.

### 1. Calculate the ESS and energies of every run

```bash
python -m figures.ess.compute_ess
```

This takes a few seconds. For every stage and run it builds the log
weight of the kept structure of each frame:

| Stage | Log weight ln w |
|---|---|
| Pure flow | −βU − ln q |
| K = 1 | −βU − S + κ Σ_b E_b |
| K > 1 | LSE_j A_j − ln K + κ Σ_b E_b(x_J) |

Here A_j = −βU_j − S_j are the candidate log weights, J is the candidate
the decode kept, κ = 2 × 10⁴ Å⁻², and E_b is the squared distance of
bead b's centre of mass from its CG site. β = 1/kT at 300 K.

From these weights it calculates three Kish ESS values,
(Σw)² / Σw²:

- **Raw ESS**: the weights as they are.
- **Ionides ESS**: weights capped at √N × mean weight (Ionides 2008).
- **P99.00 ESS**: weights capped at the 100 (1 − 1/√9,997) = 98.99985th
  percentile. The same percentile is used for every run.

**U − U_ref** is the median potential energy (ff15ipq + GBn2) of the
kept structures minus the median of the reference MD
(−213.361 kJ/mol).

The 10,000 frames are the source frames 0, 5, …, 49,995. Source frames
21775, 34005 and 36865 are dropped from every stage, because the
paper's pure-flow decode has no usable weight for them. This leaves
9,997 frames for every run except the three pure-flow replicates
(9,990, 9,994 and 9,993 frames with a finite weight).

### 2. Make the table

```bash
python -m figures.ess.make_table
```

This prints Table 1 and writes it to `outputs/ess/table1.md`. If
`data/analysis/table1/four_run_values.json` is present, it also
compares every run value, mean, SD and printed cell with the paper's
values. It prints PASS or FAIL and exits with status 1 on a
difference.

## Outputs

All generated files are stored under `outputs/ess/`.

| File | Description |
|---|---|
| `ess_runs.csv` | Raw, Ionides and P99.00 ESS and U − U_ref of each stage and run |
| `table1.md` | Table 1: mean ± SD, followed by the four run values (paper run †) |
| `table1_cells.csv` | Mean, SD and run values of every cell, full precision |

## Notes

- The PSIS k-hat diagnostic is not calculated: it is not reported in
  the paper (see `ess_tools.py`).
- The paper's earlier "off-site share" column (kept structures with a
  bead more than 0.05 Å from its CG site) is not in the published
  table and is not calculated here.
