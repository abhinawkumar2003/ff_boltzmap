#!/usr/bin/env python3
"""
Reconstruct atomistic coordinates from teacher-forced BAT predictions
for the RMSD analysis in Figure 3.

For each bead, predicted BAT coordinates are converted to Cartesian
coordinates and inserted into the corresponding reference configuration.

Reference BAT targets are also reconstructed to verify the accuracy
of the coordinate transformation.

The script writes a multi-model PDB file for each bead and reports
reconstruction errors and bead-wise RMSD values.
"""

import argparse
import json
import warnings
from pathlib import Path

import MDAnalysis as mda
import numpy as np
from MDAnalysis.coordinates.PDB import PDBWriter
from openmm import app as mmapp

import os
import prep_inputs
from coord_transforms import insert_prediction_into_traj


warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("BOLTZMAP_DATA", ROOT / "data"))
OUT = ROOT / "outputs" / "fig03"

PDB = DATA / "topology" / "FF_emin.pdb"
CG_PDB = DATA / "topology" / "FF_CG_ref.pdb"
BEADS = [  # file tag (y.py), npz stem, bead index, SC2/SC3 half
    ("bbn", "BB_n", 0, None), ("sc1n", "SC1_n", 1, None), ("sc2n", "SC2", 2, "n"), ("sc3n", "SC3", 3, "n"),
    ("bbc", "BB_c", 4, None), ("sc1c", "SC1_c", 5, None), ("sc2c", "SC2", 6, "c"), ("sc3c", "SC3", 7, "c"),
]


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--samples-dir", default=str(OUT / "predictions"))
    ap.add_argument("--ref", default=str(OUT / "ref_stride5_10k.nc"))
    ap.add_argument("--out-dir", default=str(OUT / "pdb"))

    ap.add_argument("--frames", type=int, default=None, help="first N frames only (smoke tests)")
    ap.add_argument("--no-pdb", action="store_true")
    ap.add_argument("--only", nargs="+", help="file tags to do (default all)")
    a = ap.parse_args()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)


    mm_pdb = prep_inputs.modify_pdb_naming(mmapp.PDBFile(str(PDB)))
    ref_cg = mda.Universe(str(CG_PDB)).atoms.positions

    u = mda.Universe(mm_pdb.topology, a.ref)
    if a.frames:
        u.transfer_to_memory(stop=a.frames)
    nf = len(u.trajectory)
    ref = np.array([u.atoms.positions.copy() for _ in u.trajectory])
    _, bat_ags, _, _ = prep_inputs.build_atom_groups(u, mol_num=0)
    groups, *_ = prep_inputs.build_atom_groups(u, mol_num=0)
    rep = {"n_frames": nf, "ref": a.ref, "samples_dir": a.samples_dir, "beads": {}}
    for tag, stem, k, half in BEADS:
        if a.only and tag not in a.only:
            continue
        dat = np.load(Path(a.samples_dir) / f"{stem}_BAT_samples_targets.npz")
        n_rows = dat["samples"].shape[0]
        n_run = n_rows // 2 if half else n_rows
        if a.frames is None and n_run != nf:
            raise SystemExit(f"{stem}: {n_rows} rows do not match {nf} frames")
        rows = np.arange(nf) + (n_run if half == "n" else 0)
        sel = groups[k].indices
        moved = bat_ags[k].indices
        res = {}
        for key in ("targets", "samples"):
            new, _ = insert_prediction_into_traj(u, k, np.array(dat[key][rows], dtype=float), "BAT",
                                                 ref_cg, mm_pdb, mol_num=0)
            other = np.setdiff1d(np.arange(u.atoms.n_atoms), moved)
            res[key] = new
            if key == "targets":
                rep["beads"][tag] = {"rows": [int(rows[0]), int(rows[-1])],
                                     "roundtrip_max_A": float(np.abs(new[:, sel] - ref[:, sel]).max()),
                                     "untouched_atoms_max_A": float(np.abs(new[:, other] - ref[:, other]).max())}
        d = np.linalg.norm(res["samples"][:, sel] - ref[:, sel], axis=-1)
        rep["beads"][tag]["rmsd_bead_A"] = float(np.sqrt((d ** 2).mean()))
        if not a.no_pdb:
            pu = mda.Universe(mm_pdb.topology, res["samples"].astype(np.float32), format=mda.coordinates.memory.MemoryReader)
            with PDBWriter(str(out_dir / f"multi_model_output_{tag}.pdb"), multiframe=True) as w:
                for _ in pu.trajectory:
                    w.write(pu.atoms)
        print(f"{tag:5s} rows {rows[0]}..{rows[-1]}  round trip {rep['beads'][tag]['roundtrip_max_A']:.1e} A  "
              f"untouched {rep['beads'][tag]['untouched_atoms_max_A']:.1e} A  bead RMSD {rep['beads'][tag]['rmsd_bead_A']:.3f} A",
              flush=True)
    json.dump(rep, open(out_dir / "insert_all.json", "w"), indent=1)


if __name__ == "__main__":
    main()
