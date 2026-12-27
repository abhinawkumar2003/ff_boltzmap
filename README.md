# BoltzMap: Probabilistic Backmapping of Coarse-Grained Peptides with Normalizing Flows

Abhinaw Kumar, Sage D. Paschall, and Jacob I. Monroe ·
[Manuscript (ChemRxiv)](https://chemrxiv.org/doi/full/10.26434/chemrxiv.15014229/v1)

BoltzMap reconstructs all-atom structures from coarse-grained (CG) peptide
configurations and assigns each generated structure a statistical weight, so
that the backmapped ensemble can be reweighted toward the Boltzmann
distribution. We test it on a single diphenylalanine (FF) molecule and on a box
of 120 molecules, comparing structures and energies with all-atom molecular
dynamics (MD).

## Method

- **Decoders.** Six conditional normalizing flows generate the bond, angle and
  torsion coordinates of the eight CG beads of each molecule, bead by bead.
  Geometric algebra attention encodes the local CG environment and the atoms
  already placed.
- **Bead-level selection.** For each bead, M = 200 trials are generated and one
  is kept by Rosenbluth sampling, favouring trials whose centre of mass lies
  near the CG site (κ = 2 × 10⁴ Å⁻²).
- **Molecule-level selection.** K = 16 or 64 complete structures are generated
  per CG configuration, and one is kept according to its importance weight.
- **Refinement (optional).** 2 ps of MD with the bead centres of mass
  restrained to their CG sites.

## Installation

From the repository root:

```bash
conda env create -f env_ff_assembly.yaml
conda activate ff_assembly
```

The environment pins Python 3.11, TensorFlow 2.15, TensorFlow Probability 0.23
and `vae-mol-sim` (commit `01caef5`, installed by pip), as used with the
trained decoders.

## Data

Trajectories, trained decoders, backmapped ensembles and MD runs are in the
BoltzMap data record (link to be added). Extract its archives into `data/` at
the repository root:

```bash
mkdir -p data
tar -xzf boltzmap_data_decodes.tar.gz -C data   # and so on for each archive
```

The figures need ten archives: `topology`, `cg`, `models`, `reference`,
`energies`, `decodes`, `md`, `caches`, `analysis` and `replicates` (2.5 GB,
Table 1 only); `training` and `expected` are not needed. To keep the data
elsewhere, set `BOLTZMAP_DATA` to the folder that contains `models/` and
`decodes/`.

## Reproducing the manuscript results

The figures and tables are made from the archived decoders, ensembles and MD
runs, so nothing needs to be retrained or regenerated. Each folder below has a
README with its inputs, commands and outputs, and how its results were checked
against the manuscript. Results are written to `outputs/`.

| Manuscript item | Folder |
|---|---|
| Fig. 3 | [`figures/fig03`](figures/fig03/) |
| Fig. 4, Figs. S3–S7 | [`figures/fig04`](figures/fig04/) |
| Fig. 5, Fig. S13 | [`figures/fig05`](figures/fig05/) |
| Fig. 6 | [`figures/fig06`](figures/fig06/) |
| Fig. 7 | [`figures/fig07`](figures/fig07/) |
| Fig. 8, Figs. S8–S12 | [`figures/mi`](figures/mi/) |
| Fig. 9 | [`figures/fig09`](figures/fig09/) |
| Table 1 | [`figures/ess`](figures/ess/) |
| Tables S1, S2 | [`figures/tableS1_S2`](figures/tableS1_S2/) |
| Fig. S1 | [`figures/figS01`](figures/figS01/) |
| Fig. S2 | [`figures/figS02`](figures/figS02/) |
| Figs. S14, S15, S16, S17 | [`figures/figS14`](figures/figS14/), [`figS15`](figures/figS15/), [`figS16`](figures/figS16/), [`figS17`](figures/figS17/) |
| Choice of κ and M (Methods) | [`figures/kappa_M`](figures/kappa_M/) |

Figures 1 and 2 are schematics drawn in PowerPoint.

Figs. 4 and S8 read the teacher-forced predictions that the Fig. 3 workflow
writes. To skip that 1.5 h sampling step, copy the archived (identical) ones:

```bash
mkdir -p outputs/fig03/predictions
cp "${BOLTZMAP_DATA:-data}"/decodes/teacher_forced_10k/*_BAT_samples_targets.npz outputs/fig03/predictions/
```

## Training and backmapping

The steps below retrain the decoders and backmap new CG configurations. Pilot
runs of a few frames work on a CPU; full runs need a GPU (on an Apple
M-series CPU, about 1 min per single-molecule frame and 20 min per
120-molecule frame).

**Training data.** Convert the 120-molecule reference trajectory into
bead-specific TFRecords:

```bash
D=$(cd "${BOLTZMAP_DATA:-data}" && pwd)
mkdir -p outputs/train_data
(cd outputs/train_data && python ../../prep_inputs.py \
  "$D/topology/box_FF_N120_dens50.0.pdb" "$D/reference/box120/traj.nc")
```

**Training.** One decoder per bead type (`BB_n`, `SC1_n`, `SC2`, `SC3`, `BB_c`,
`SC1_c`); SC2 and SC3 pool the records of both residues
(`--data SC2_n_BAT_*.tfrecord SC2_c_BAT_*.tfrecord`). For example:

```bash
(cd outputs/train_data && python ../../train_and_analyze.py train BB_n BAT \
  --data BB_n_BAT_*.tfrecord --use_normalizing_flow true)
```

The number of steps per epoch defaults to the manuscript's value for each
decoder (1,687 or 3,375); `--steps_per_epoch` overrides it.

**Single-molecule backmapping.** A ten-frame pilot with the trained decoders
(M = 200, K = 16); omit `PILOT_FRAMES=10` to backmap all 10,000 frames:

```bash
PILOT_FRAMES=10 python decode_molsel_single.py
```

**Multimolecule backmapping.** Each frame holds 120 molecules; the pilot writes
to `outputs/box/pilot_10/`. Omit `PILOT_FRAMES=10` for all 1,000 frames:

```bash
PILOT_FRAMES=10 python decode_molsel_box.py
```

**Refinement.** Restrained MD of the generated structures, with the decode's
`*_coords.npy` as input (options in each script's docstring):

```bash
python refine_md_fiber_single.py run outputs/pilot_10/<decode>_coords.npy
python refine_md_fiber_box.py outputs/box/pilot_10/<decode>_coords.npy
```

Earlier development code that the manuscript workflow does not use is kept in
[`legacy/`](legacy/).

## Citation

> Kumar, A.; Paschall, S. D.; Monroe, J. I. BoltzMap: Probabilistic Backmapping
> of Coarse-Grained Peptides with Normalizing Flows. *ChemRxiv* **2026**.
> https://doi.org/10.26434/chemrxiv.15014229/v1

## License and contact

A license will be added before the repository is made public.

Questions: Abhinaw Kumar (abhinawk@uark.edu) or Jacob I. Monroe
(jacob.monroe@uark.edu), Ralph E. Martin Department of Chemical Engineering,
University of Arkansas.
