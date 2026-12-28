# Legacy code

Files from the original development repository that the paper's
workflow does not use. Nothing outside this folder imports or reads
them. They are kept for reference and history; they are not maintained
and may not run with the current code.

| File | What it was |
|---|---|
| `full_backmap.py` | Earlier backmapping module, superseded by `full_backmap_com_penalty.py` (bead-level COM-penalty selection) |
| `cg_com_input_decode.py` | Driver for `full_backmap.py` |
| `train_and_analyze_torsion_centered.py` | Variant of `train_and_analyze.py` that recentres each torsion on its circular mean before training |
| `vae_train_analyze.py`, `mc_sim.py` | Variational-autoencoder model of FF and a Monte Carlo simulation built on it |
| `CG_flow.py` | Normalizing flow (Boltzmann generator) for the CG representation |
| `bat2xyz.py`, `xyz2bat.py` | Conversions between BAT and Cartesian coordinates |
| `plot_bat_coord_from_xyz.py`, `plot_xyz_coord_from_bat.py` | Early plots of BAT and Cartesian distributions |
| `plot_mi_knn.py`, `plot_mi_kl_div.py` | Early mutual-information plots (scikit-learn estimator, k = 3, not periodic); the paper's MI analysis is in `figures/mi/` |
| `system_prep.ipynb` | How the topology files were made: energy minimisation of one FF molecule, the 120-molecule box, and the CG mapping of the reference structure |
| `slurm_example.sh` | Example cluster job for training-data preparation and training |
| `FF.pdb`, `FF_CG_ref.pdb`, `FF_emin.pdb`, `box_FF_N120_dens50.0.pdb` | Topology files used by the scripts above; the current code reads the copies in `data/topology/` (the last three are byte-identical to them) |

Several of these scripts import modules that remain in the repository
root (`prep_inputs`, `train_and_analyze`, `tf_data_io`,
`coord_transforms`). To run one, put the root on the Python path, e.g.

```bash
PYTHONPATH=. python legacy/xyz2bat.py
```

## Known problem in `full_backmap.py`

Its `build_aa_onehot`, the one-hot encoding of the atoms of
already-decoded neighbouring molecules, has two bugs that matter for
multi-molecule (box) backmapping:

1. It writes the neighbours into the column block reserved for the
   molecule being built, instead of the block the decoders were trained
   to read for other molecules.
2. It takes atom types from a dictionary keyed by atom name, so 4 of the
   43 atoms (N, C, O and HA of residue 1) get the types of residue 2.

`full_backmap_com_penalty.build_aa_onehot`, used by
`decode_molsel_box.py` and for Figure 9, fixes both. Do not use
`full_backmap.py` for box backmapping.
