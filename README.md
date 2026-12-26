# BoltzMap: Probabilistic Backmapping of Coarse-Grained Peptides with Normalizing Flows

BoltzMap is a probabilistic, autoregressive backmapping framework that reconstructs all-atom (AA) configurations from coarse-grained (CG) molecular representations using conditional normalizing flows. The framework combines geometric algebra attention with bead-specific decoders and Rosenbluth-assisted sampling to generate atomistic configurations with tractable statistical weights for thermodynamic reweighting.

This repository contains the implementation of BoltzMap and the scripts used to generate the results presented in the accompanying manuscript. Diphenylalanine (FF) is used as a model system to demonstrate the structural accuracy, thermodynamic reweighting, and applicability of the method to multimolecular systems.

## Reference

Abhinaw Kumar, Sage D. Paschall, and Jacob I. Monroe.

**BoltzMap: Probabilistic Backmapping of Coarse-Grained Peptides with Normalizing Flows.**

- Manuscript: [Link to manuscript]
- Data and trained models: [Link to data repository]

## Overview

In the diphenylalanine system studied here, each molecule is represented by eight CG beads. Six bead-specific conditional normalizing-flow decoders sequentially generate the bond-angle-torsion (BAT) coordinates of the atoms associated with each bead. The decoders are conditioned on the local CG environment and previously generated atoms, with the conditioning information encoded using geometric algebra attention.

The backmapping procedure consists of the following steps:

1. **Bead-level selection.** For each bead, M candidate configurations are generated from the corresponding decoder. One candidate is selected using a Rosenbluth sampling procedure that penalizes deviations of the bead's center of mass (COM) from its CG position. The selection probability is proportional to exp(−κ‖COM − R‖²), where R is the CG bead position.

2. **Molecule-level selection.** K complete atomistic configurations are generated for each CG molecular configuration. One candidate is selected with probability proportional to its importance weight, exp(−βU − S), where U is the atomistic potential energy and S is the corrected log-probability term.

3. **Optional MD refinement.** The generated atomistic configurations are refined using short molecular dynamics (MD) simulations with harmonic restraints on the bead COM positions.

The principal calculations in the manuscript use M = 200, κ = 2 × 10⁴ Å⁻², K = 16 or 64, and a refinement duration of 2 ps.

The repository provides code for:

- Preparing training data from atomistic trajectories.
- Training bead-specific conditional normalizing flows.
- Backmapping single-molecule and multimolecular CG configurations.
- Rosenbluth-assisted sampling and thermodynamic reweighting.
- COM-restrained MD refinement.
- Structural, energetic, mutual-information, and effective-sample-size analyses.
- Reproducing the computational figures and tables in the manuscript.

## Installation

Clone or download this repository and create the Conda environment:

```bash
conda env create -f env_ff_assembly.yaml
conda activate ff_assembly
```

The environment specification is provided in [`env_ff_assembly.yaml`](env_ff_assembly.yaml) and includes the following dependency versions:

| Dependency | Version |
|---|---|
| TensorFlow | 2.15.0 |
| TensorFlow Probability | 0.23.0 |
| NumPy | 1.26.4 |
| MDAnalysis | 2.4.3 |
| geometric-algebra-attention | 0.5.1 |
| vae-mol-sim | Git commit `01caef5` |

The `vae-mol-sim` dependency is installed from GitLab through pip as part of the environment setup.

These versions are used to maintain compatibility with the trained decoder checkpoints provided in the data repository.

Unless otherwise specified, commands in this README should be executed from the repository root.

## Data availability

The simulation trajectories, trained decoder checkpoints, backmapped configurations, and analysis data are distributed separately from the source code through the accompanying BoltzMap data repository.

Download the required archives and extract them into the `data/` directory. For example:

```bash
mkdir -p data
tar -xzf boltzmap_data_decodes.tar.gz -C data
```

Alternatively, set the `BOLTZMAP_DATA` environment variable to an external directory containing the same data layout:

```bash
export BOLTZMAP_DATA=/path/to/boltzmap/data
```

### Data organization

| Archive | Extracted directory | Contents and usage |
|---|---|---|
| `topology` | `data/topology/` | Molecular structures and simulation topologies |
| `cg` | `data/cg/` | CG configurations for backmapping and refinement |
| `models` | `data/models/june9_26/` | Trained decoder checkpoints and associated files |
| `reference` | `data/reference/` | Reference atomistic trajectories and configurations |
| `energies` | `data/energies/` | Potential energies used in energetic and ESS analyses |
| `decodes` | `data/decodes/` | Backmapped configurations and candidate data |
| `md` | `data/md/` | MD refinement and related simulation data |
| `caches` | `data/caches/` | Precomputed analysis quantities |
| `analysis` | `data/analysis/` | Numerical results and reference values for figure validation |
| `replicates` | `data/replicates/` | Independent backmapping replicates used in Table 1 |

The `training` and `expected` archives are not required by the figure-reproduction scripts.

The `reference` and `replicates` archives are approximately 617 MB and 2.5 GB, respectively. Individual figures and tables can be reproduced by downloading only the required archives, as specified in their respective README files.

The analysis scripts operate directly on the archived data without requiring modifications to the input files.

## Repository structure

| File or directory | Description |
|---|---|
| `prep_inputs.py` | Preparation of training records from atomistic trajectories |
| `tf_data_io.py` | TensorFlow data input and output utilities |
| `coord_transforms.py` | Molecular coordinate transformations |
| `train_and_analyze.py` | Construction, training, and sampling of bead-specific decoders |
| `full_backmap_com_penalty.py` | Autoregressive backmapping with bead-level Rosenbluth selection |
| `decode_molsel_single.py` | Single-molecule backmapping with molecule-level selection |
| `decode_molsel_box.py` | Multimolecular backmapping with molecule-level selection |
| `refine_md_fiber_single.py` | COM-restrained MD refinement of single molecules |
| `refine_md_fiber_box.py` | COM-restrained MD refinement of multimolecular configurations |
| `make_bat_targets.py` | Preparation of reference BAT coordinates |
| `predict_teacher_forced.py` | Teacher-forced decoder sampling |
| `energy.py` | Potential energy evaluation |
| `mapping.py` | Mapping between atomistic and CG representations |
| `md.py` | Molecular dynamics utilities |
| `ess_tools.py` | Importance sampling and effective-sample-size diagnostics |
| `bat_coordinates.py` | BAT coordinate analysis |
| `ksg.py` | KSG mutual-information estimator |
| `mutual_information.py` | Mutual-information analysis |
| `figures/` | Scripts and instructions for reproducing figures and tables |
| `legacy/` | Earlier development code not used by the manuscript workflow |
| `data/` | Input data distributed separately from the repository |
| `outputs/` | Generated configurations and analysis results |

Files inherited from the original development repository that the manuscript workflow does not use are kept in [`legacy/`](legacy/). These include alternative training and backmapping implementations, plotting utilities, and system preparation scripts; see [`legacy/README.md`](legacy/README.md).

## Reproducing the manuscript results

The trained decoder checkpoints, backmapped configurations, and MD refinement trajectories used in the manuscript are available in the accompanying data repository.

**Retraining the decoders or regenerating the atomistic configurations is not necessary to reproduce the figures and tables.**

To reproduce a particular result:

1. Create and activate the Conda environment.
2. Download and extract the required data archives.
3. Follow the instructions in the corresponding figure or table directory.

Each computational figure directory contains a README describing its input data, execution commands, generated outputs, and validation against the corresponding manuscript results.

### Main-text figures and tables

| Manuscript item | Directory |
|---|---|
| Figures 1 and 2 | Schematic illustrations provided in the accompanying code archive |
| Figure 3 | [`figures/fig03/`](figures/fig03/) |
| Figure 4 | [`figures/fig04/`](figures/fig04/) |
| Figure 5 | [`figures/fig05/`](figures/fig05/) |
| Figure 6 | [`figures/fig06/`](figures/fig06/) |
| Figure 7 | [`figures/fig07/`](figures/fig07/) |
| Figure 8 | [`figures/mi/`](figures/mi/) |
| Figure 9 | [`figures/fig09/`](figures/fig09/) |
| Table 1 | [`figures/ess/`](figures/ess/) |

### Supporting Information

| Manuscript item | Directory |
|---|---|
| Figure S1 | [`figures/figS01/`](figures/figS01/) |
| Figure S2 | [`figures/figS02/`](figures/figS02/) |
| Figures S3–S7 | [`figures/fig04/`](figures/fig04/) |
| Figures S8–S12 | [`figures/mi/`](figures/mi/) |
| Figure S13 | [`figures/fig05/`](figures/fig05/) |
| Figure S14 | [`figures/figS14/`](figures/figS14/) |
| Figure S15 | [`figures/figS15/`](figures/figS15/) |
| Figure S16 | [`figures/figS16/`](figures/figS16/) |
| Figure S17 | [`figures/figS17/`](figures/figS17/) |
| Tables S1 and S2 | [`figures/tableS1_S2/`](figures/tableS1_S2/) |
| Selection of κ and M | [`figures/kappa_M/`](figures/kappa_M/) |

The schematic illustrations in Figures 1 and 2 were prepared using PowerPoint.

### Teacher-forced predictions

The analysis scripts for Figures 4 and S8 require the teacher-forced predictions generated by the Figure 3 workflow. These predictions are written to:

```text
outputs/fig03/predictions/
```

To avoid repeating the decoder sampling procedure, the archived predictions can be copied directly from the data repository:

```bash
mkdir -p outputs/fig03/predictions

cp data/decodes/teacher_forced_10k/*_BAT_samples_targets.npz \
   outputs/fig03/predictions/
```

The archived predictions are identical to those used for the manuscript analyses.

## Training and backmapping workflow

The following sections describe the complete workflow, from preparation of training data to generation and refinement of atomistic configurations.

### 1. Preparation of training data

Training records are generated from the reference atomistic trajectory of a system containing 120 diphenylalanine molecules.

```bash
mkdir -p outputs/train_data
cd outputs/train_data

python ../../prep_inputs.py \
    ../../data/topology/box_FF_N120_dens50.0.pdb \
    ../../data/reference/box120/traj.nc
```

The reference trajectory contains 1,000 frames. The script generates:

- BAT-coordinate TFRecord files for each bead label and molecule (`<label>_BAT_<molecule>.tfrecord`).
- Cartesian-coordinate TFRecord files (`<label>_XYZ_<molecule>.tfrecord`).
- Serialized BAT objects for the first molecule (`<label>_bat_object.pkl`).

The generated files are written to the current working directory.

### 2. Training the bead-specific decoders

Six conditional normalizing-flow decoders are trained for the following bead types:

| Decoder | Description |
|---|---|
| `BB_n` | N-terminal backbone bead |
| `SC1_n` | N-terminal side-chain bead SC1 |
| `SC2` | Side-chain bead SC2, shared between both residues |
| `SC3` | Side-chain bead SC3, shared between both residues |
| `BB_c` | C-terminal backbone bead |
| `SC1_c` | C-terminal side-chain bead SC1 |

Run the training commands from `outputs/train_data/`, where the training records were generated.

For example, to train the N-terminal backbone decoder:

```bash
python ../../train_and_analyze.py train BB_n BAT \
    --data BB_n_BAT_*.tfrecord \
    --use_normalizing_flow true
```

For the shared SC2 decoder, training records from both residues are combined:

```bash
python ../../train_and_analyze.py train SC2 BAT \
    --data SC2_n_BAT_*.tfrecord SC2_c_BAT_*.tfrecord \
    --use_normalizing_flow true
```

The remaining decoders are trained analogously.

The trained decoder checkpoints are saved in directories named `<bead>_BAT_decoder/`.

The training procedure uses:

- Adam optimizer with global gradient-norm clipping of 1.0.
- Batch size of 64.
- 100 training epochs of 1,687 steps (`BB_n`, `SC1_n`, `BB_c`, `SC1_c`) or 3,375 steps (`SC2`, `SC3`); see the reproducibility notes below.
- Every tenth TFRecord file reserved for validation.
- Model checkpoint corresponding to the lowest validation loss.

Return to the repository root before proceeding:

```bash
cd ../..
```

### 3. Backmapping

The backmapping scripts reconstruct atomistic configurations from CG coordinates using the trained decoders and Rosenbluth-assisted selection.

#### Single-molecule backmapping

```bash
python decode_molsel_single.py
```

The default calculation backmaps 10,000 CG configurations, corresponding to frames 0, 5, …, 49,995 of the input trajectory.

The default selection parameters are:

| Parameter | Value |
|---|---:|
| Number of bead-level candidates, M | 200 |
| COM penalty coefficient, κ | 20,000 Å⁻² |
| Number of molecule-level candidates, K | 16 |

The generated configurations and associated data are written to `outputs/`.

#### Multimolecular backmapping

```bash
python decode_molsel_box.py
```

This script backmaps 1,000 configurations of a system containing 120 diphenylalanine molecules.

The generated configurations are written to `outputs/box/`.

#### Pilot calculations

Before performing a full backmapping calculation, a small number of frames can be generated to verify the environment, trained model checkpoints, and input data.

For example:

```bash
PILOT_FRAMES=10 python decode_molsel_single.py
```

or

```bash
PILOT_FRAMES=10 python decode_molsel_box.py
```

Pilot results are written to `outputs/pilot_10/` and `outputs/box/pilot_10/`, respectively.

The full backmapping calculations need a GPU in practice. The decoders run in TensorFlow, which uses a GPU when one is available; the potential energies are evaluated with OpenMM on the CPU. On a CPU alone (Apple M-series Mac), the single-molecule backmapping takes about 1 minute per frame, so about a week for the 10,000 frames; pilot calculations of a few frames run comfortably on a CPU.

### 4. Molecular dynamics refinement

The generated atomistic configurations can optionally be refined using short COM-restrained MD simulations.

#### Single-molecule refinement

```bash
python refine_md_fiber_single.py run \
    <decode>_coords.npy \
    --shard 0 --nshards 4
```

The single-molecule refinement script supports splitting the input configurations into multiple shards for parallel execution. It runs on the CPU.

#### Multimolecular refinement

```bash
python refine_md_fiber_box.py <decode>_coords.npy
```

Replace `<decode>_coords.npy` with the path to the generated atomistic coordinates.

See the corresponding script docstrings for additional parameters and execution options. GPU acceleration is required for the multimolecular refinement calculations (on a CPU, one 120-molecule configuration takes about 25 minutes).

### 5. Analysis

The generated configurations can be analyzed using the scripts in `figures/` and the associated analysis utilities.

These analyses include:

- Structural reconstruction accuracy.
- BAT-coordinate distributions.
- Backbone and side-chain conformational distributions.
- Bead COM deviations.
- Potential energy distributions.
- Mutual information between internal coordinates.
- Importance sampling and effective sample size.
- Structural and energetic properties following MD refinement.

Instructions for individual analyses are provided in the corresponding figure directories.

## Reproducibility notes

### Trained decoder checkpoints

The decoder checkpoints distributed with the data repository are the checkpoints used for the manuscript calculations. These checkpoints should be used when reproducing the reported results.

### Training steps per epoch

The six decoders used in the manuscript were trained with the following numbers of steps per epoch, one step being a batch of 64 training records:

| Decoder | Training records | Steps per epoch |
|---|---:|---:|
| `BB_n` | 108,000 | 1,687 |
| `SC1_n` | 108,000 | 1,687 |
| `SC2` | 216,000 | 3,375 |
| `SC3` | 216,000 | 3,375 |
| `BB_c` | 108,000 | 1,687 |
| `SC1_c` | 108,000 | 1,687 |

SC2 and SC3 use training records from both phenylalanine residues, resulting in twice as many training examples as the other decoders.

`train_and_analyze.py` uses these values by default. Use `--steps_per_epoch` to set another value, for example when training on a different number of records.

### Figure validation

The computational figure scripts have been checked against the corresponding manuscript results using input files identical to those distributed in the data repository. Details of these checks are provided in the individual figure README files.

### Statistical weights

The repository includes utilities for pooled importance sampling diagnostics, per-configuration weight normalization, and effective-sample-size calculations. These quantities correspond to different weighting procedures and should not be used interchangeably.

## Citation

If you use BoltzMap or the associated data in your research, please cite the accompanying manuscript:

> Kumar, A.; Paschall, S. D.; Monroe, J. I. BoltzMap: Probabilistic Backmapping of Coarse-Grained Peptides with Normalizing Flows.

## License

A license will be added before the repository is made public.

## Contact

For questions regarding the method, implementation, or reproduction of the manuscript results, please contact:

- Abhinaw Kumar — abhinawk@uark.edu
- Jacob I. Monroe — jacob.monroe@uark.edu

Ralph E. Martin Department of Chemical Engineering  
University of Arkansas  
Fayetteville, Arkansas, United States
