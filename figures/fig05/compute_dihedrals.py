"""
Calculate backbone and side-chain dihedral angles for reference
and directly backmapped diphenylalanine configurations.

The two-dimensional probability distributions are calculated
using 48 bins along each angular coordinate. Free energies are
referenced to the most populated bin at 300 K.
"""

import os
from pathlib import Path

import netCDF4
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("BOLTZMAP_DATA", ROOT / "data"))

OUT = ROOT / "outputs" / "fig05"

REFERENCE = DATA / "reference/single_50k/traj_single_ff_50000frames.nc"

PREDICTIONS = (
    DATA / "decodes/pure_flow_50k"
    / "backmapped_single_mol_BAT_cg_trajectory_all_50000_all_all.npz"
)

INDICES = DATA / "caches/dihedral_indices.npz"

CACHE = OUT / "dihedrals.npz"

RT = 0.0019872041 * 300.0  # kcal/mol
NB = 48

ANGLES = [
    "phi2", "psi1",
    "chi1_1", "chi2_1",
    "chi1_2", "chi2_2",
]


def dihedral(X, idx):
    p0, p1, p2, p3 = (X[:, i] for i in idx)
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1 = b1 / np.linalg.norm(b1, axis=-1, keepdims=True)
    v = b0 - (b0 * b1).sum(-1, keepdims=True) * b1
    w = b2 - (b2 * b1).sum(-1, keepdims=True) * b1
    return np.degrees(np.arctan2((np.cross(b1, v) * w).sum(-1), (v * w).sum(-1)))


def pdf2d(x, y, edges):
    H, _, _ = np.histogram2d(x, y, bins=[edges, edges])
    return H / H.sum()


def js(P, Q):
    """Jensen-Shannon divergence in nats, as in the published figure."""
    M = 0.5 * (P + Q)
    kl = lambda X: float((X[X > 0] * np.log(X[X > 0] / M[X > 0])).sum())
    return 0.5 * kl(P) + 0.5 * kl(Q)


def free_energy(P):
    G = np.full(P.shape, np.nan)
    occ = P > 0
    G[occ] = -RT * np.log(P[occ] / P.max())
    return np.ma.masked_invalid(G)


def compute():
    """Calculate dihedral angles in degrees for both ensembles."""
    with np.load(INDICES) as z:
        indices = {name: z[name] for name in ANGLES}

    with netCDF4.Dataset(REFERENCE) as nc:
        ref = np.array(
            nc.variables["coordinates"][:], dtype=np.float64
        )

    with np.load(PREDICTIONS) as z:
        gen = z["coords"].astype(np.float64)

    if ref.shape != gen.shape:
        raise ValueError(
            f"Coordinate shape mismatch: {ref.shape} and {gen.shape}"
        )

    results = {}

    for tag, coords in (("ref", ref), ("gen", gen)):
        valid = np.isfinite(coords).all(axis=(1, 2))
        results[f"{tag}_ok"] = valid

        for name in ANGLES:
            results[f"{tag}_{name}"] = dihedral(
                coords, indices[name]
            )

        print(f"{tag}: {valid.sum()} / {len(valid)} finite frames")

    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, **results)

    print(f"Saved {CACHE}")
    return results


def load():
    """Load previously calculated angles or calculate them."""
    if not CACHE.exists():
        return compute()

    with np.load(CACHE) as z:
        return dict(z)


if __name__ == "__main__":
    compute()
