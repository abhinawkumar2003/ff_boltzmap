#!/usr/bin/env python3

"""
Prepare the reference trajectory for teacher-forced predictions and RMSD analysis in Figure 3.

Select every fifth frame from the 50,000-frame atomistic trajectory to obtain 10,000 configurations separated by 100 ps.

Verify the correspondence between the reference atomistic configurations and the coarse-grained trajectory, and report the maximum bond length
to check molecular integrity.
"""

import json
import warnings
from pathlib import Path

import MDAnalysis as mda
import numpy as np
from MDAnalysis.coordinates.TRJ import NCDFWriter
from openmm import app as mmapp

import os
import prep_inputs

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("BOLTZMAP_DATA", ROOT / "data"))

STRIDE = 5

SRC = "reference/single_50k/traj_single_ff_50000frames.nc"
PDB = DATA / "topology" / "FF_emin.pdb"
CG_XYZ = DATA / "cg" / "cg_trajectory_all_50000.xyz"

OUT_DIR = ROOT / "outputs" / "fig03"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT = OUT_DIR / "ref_stride5_10k.nc"


def read_cg_xyz(path, n_beads=8):
    frames, src = [], []
    with open(path) as f:
        while True:
            line = f.readline()
            if not line:
                break
            if not line.strip():
                continue
            n = int(line)
            hdr = f.readline().split()
            c = np.array([[float(v) for v in f.readline().split()[1:4]] for _ in range(n)])
            frames.append(c.reshape(-1, n_beads, 3)[0])
            src.append(int(hdr[1]) if len(hdr) > 1 else len(src))
    return np.array(frames), np.array(src)


def main():

    mm_pdb = prep_inputs.modify_pdb_naming(mmapp.PDBFile(str(PDB)))
    u = mda.Universe(mm_pdb.topology, str(DATA / SRC))
    n = len(u.trajectory)
    idx = np.arange(0, n, STRIDE)
    mol_cg_ags, *_ = prep_inputs.build_atom_groups(u, mol_num=0)
    bonds = np.array([[b[0].index, b[1].index] for b in mm_pdb.topology.bonds()])
    times, cg, maxbond = [], [], 0.0
    with NCDFWriter(str(OUT), u.atoms.n_atoms) as w:
        for i in idx:
            ts = u.trajectory[i]
            times.append(ts.time)
            cg.append([ag.center_of_mass() for ag in mol_cg_ags])
            p = u.atoms.positions
            maxbond = max(maxbond, float(np.linalg.norm(p[bonds[:, 0]] - p[bonds[:, 1]], axis=1).max()))
            w.write(u.atoms)
    cg = np.array(cg)
    ship, src = read_cg_xyz(CG_XYZ)
    keep = np.flatnonzero(np.arange(len(ship)) % STRIDE == 0)
    dcg = np.abs(cg - ship[keep])
    dt = np.diff(times)
    rep = {"source": SRC, "n_source_frames": int(n), "stride": STRIDE, "n_frames": int(len(idx)),
           "first_last_source_frame": [int(idx[0]), int(idx[-1])],
           "shipped_cg_frames": int(len(ship)), "shipped_cg_header_index_matches": bool(np.array_equal(src[keep], idx)),
           "max_abs_cg_diff_A": float(dcg.max()), "frac_coords_within_5e-4": float((dcg <= 5.0001e-4).mean()),
           "max_bond_A": maxbond, "dt_ps": [float(dt.min()), float(dt.max())],
           "box": [float(x) for x in u.dimensions] if u.dimensions is not None else None}
    with open(OUT_DIR / "make_subset.json", "w") as f:
        json.dump(rep, f, indent=2)

    for k, v in rep.items():
        print(f"{k:34s} {v}")


if __name__ == "__main__":
    main()
