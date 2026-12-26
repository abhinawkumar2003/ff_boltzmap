"""
Geometric analysis of atomistic configurations of diphenylalanine.

Provides Cartesian trajectory loading and calculation of bond
lengths, bond angles and torsions for reference and backmapped
ensembles.

Distances are expressed in angstroms and angles in radians.
Periodic torsions are mapped to [-pi, pi).
"""

import os
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent

DATA = Path(os.environ.get("BOLTZMAP_DATA", ROOT / "data"))

DECODE = DATA / "decodes"

TF_DIR = ROOT / "outputs" / "fig03" / "predictions"

REF_TRAJ = (
    DATA / "reference" / "single_50k"
    / "traj_single_ff_50000frames.nc"
)

STRIDE = 5
N_FRAMES = 10000

BEADS = (
    "BB_n", "SC1_n", "SC2_n", "SC3_n",
    "BB_c", "SC1_c", "SC2_c", "SC3_c"
)

DECODER = {
    "BB_n": "BB_n",
    "SC1_n": "SC1_n",
    "SC2_n": "SC2",
    "SC3_n": "SC3",
    "BB_c": "BB_c",
    "SC1_c": "SC1_c",
    "SC2_c": "SC2",
    "SC3_c": "SC3",
}


def wrap(x):
    return np.mod(x + np.pi, 2 * np.pi) - np.pi


def _norm(v):
    return np.sqrt((v * v).sum(-1))


def bond(X, a, b):
    return _norm(X[:, a] - X[:, b])


def angle(X, a, b, c):
    """angle at b (radians), as MDAnalysis calc_angles(a, b, c)."""
    u, v = X[:, a] - X[:, b], X[:, c] - X[:, b]
    return np.arccos(np.clip((u * v).sum(-1) / (_norm(u) * _norm(v)), -1.0, 1.0))


def dihedral(X, a, b, c, d):
    """Calculate dihedral angles in radians."""
    b0, b1, b2 = X[:, a] - X[:, b], X[:, c] - X[:, b], X[:, d] - X[:, c]
    b1 = b1 / _norm(b1)[:, None]
    v = b0 - (b0 * b1).sum(-1)[:, None] * b1
    w = b2 - (b2 * b1).sum(-1)[:, None] * b1
    return np.arctan2((np.cross(b1, v) * w).sum(-1), (v * w).sum(-1))


def root_orientation(X, r0, r1, r2):
    """Calculate the three BAT root orientation angles."""
    p0, p1, p2 = X[:, r0], X[:, r1], X[:, r2]
    v01 = p1 - p0
    e = v01 / _norm(v01)[:, None]
    phi = np.arctan2(e[:, 1], e[:, 0])
    theta = np.arccos(np.clip(e[:, 2], -1.0, 1.0))
    cp, sp, ct, st = np.cos(phi), np.sin(phi), np.cos(theta), np.sin(theta)
    d = p2 - p1
    x = cp * ct * d[:, 0] + ct * sp * d[:, 1] - st * d[:, 2]
    y = -sp * d[:, 0] + cp * d[:, 1]
    return phi, theta, np.arctan2(y, x)


def load_reference():
    """Load every fifth frame of the atomistic reference trajectory."""

    import netCDF4

    with netCDF4.Dataset(str(REF_TRAJ)) as nc:
        return np.array(
            nc.variables["coordinates"][::STRIDE],
            dtype=np.float64
        )


def load_ensembles():
    """Load atomistic ensembles and retain common finite frames."""

    reference = load_reference()

    pure_flow = (
        DECODE / "pure_flow_50k"
        / "backmapped_single_mol_BAT_cg_trajectory_all_50000_all_all.npz"
    )

    with np.load(pure_flow) as z:

        if str(z["coords_units"]) != "angstrom":
            raise ValueError("Expected coordinates in angstroms")

        if not np.array_equal(
            z["frame_index"], np.arange(50000)
        ):
            raise ValueError("Unexpected pure-flow frame order")

        generated = z["coords"][::STRIDE].astype(float)

    com_file = (
        DECODE / "com_k1_50k"
        / "backmapped_single_mol_BAT_cg_trajectory_all_50000_all_coords.npy"
    )

    com = np.load(
        com_file, mmap_mode="r"
    )[::STRIDE].astype(float)

    ensembles = {
        "ref": reference,
        "nosel": generated,
        "com": com,
    }

    for K in (16, 64):

        folder = DECODE / f"molsel_k{K}_10k"

        filename = folder / (
            f"molsel_single_BAT_cg_trajectory_all_50000"
            f"_K{K}_weight_coords.npy"
        )

        ensembles[f"k{K}"] = np.load(filename).astype(float)

    valid = np.ones(N_FRAMES, dtype=bool)

    for name, X in ensembles.items():

        if X.shape != (N_FRAMES, 43, 3):
            raise ValueError(
                f"Unexpected coordinate shape for {name}: {X.shape}"
            )

        valid &= np.isfinite(X).all(axis=(1, 2))

    keep = np.flatnonzero(valid)

    return {
        name: X[keep] for name, X in ensembles.items()
    }, keep


def load_teacher_forced():
    """Load teacher-forced BAT samples and reference targets."""

    results = {}

    for bead in BEADS:

        decoder = DECODER[bead]

        filename = TF_DIR / f"{decoder}_BAT_samples_targets.npz"

        if bead in ("SC2_n", "SC3_n"):
            rows = slice(N_FRAMES, 2 * N_FRAMES)
        else:
            rows = slice(0, N_FRAMES)

        with np.load(filename) as z:
            results[bead] = (
                z["samples"][rows].astype(float),
                z["targets"][rows].astype(float),
            )

    return results


def internal_coordinate(X, kind, atoms, primary=None):
    """Calculate an internal BAT coordinate for each configuration."""

    if kind == "bond":
        return bond(X, *atoms)

    if kind == "angle":
        return angle(X, *atoms)

    if kind == "torsion":

        values = dihedral(X, *atoms)

        if primary is not None:
            values = wrap(
                values - dihedral(X, *primary)
            )

        return values

    raise ValueError(f"Unknown coordinate type: {kind}")


def heavy_atom_coordinates():
    """Construct internal coordinates from the heavy-atom bond graph."""
    from collections import defaultdict, deque
    from openmm import app as mmapp

    top = mmapp.PDBFile(
        str(DATA / "topology" / "FF_emin.pdb")
    ).topology

    atoms = list(top.atoms())

    groups = {
        "BB": {"N", "C", "O", "CA", "OXT"},
        "SC1": {"CB", "CG", "CD1"},
        "SC2": {"CE1", "CZ"},
        "SC3": {"CE2", "CD2"},
    }

    heavy = [
        a.index for a in atoms
        if a.element is not None and a.element.symbol != "H"
    ]

    bead_of = {}

    for i in heavy:
        atom = atoms[i]
        suffix = "n" if atom.residue.index == 0 else "c"

        group = next(
            g for g, names in groups.items()
            if atom.name in names
        )

        bead_of[i] = f"{group}_{suffix}"

    adjacency = defaultdict(list)

    for a, b in top.bonds():
        i, j = a.index, b.index

        if i in bead_of and j in bead_of:
            adjacency[i].append(j)
            adjacency[j].append(i)

    root = heavy[0]
    parent = {root: None}
    queue = deque([root])
    order = []

    while queue:
        i = queue.popleft()
        order.append(i)

        for j in sorted(adjacency[i]):
            if j not in parent:
                parent[j] = i
                queue.append(j)

    coordinates = []

    for i in order[1:]:
        chain = [i]

        for kind in ("bond", "angle", "torsion"):
            previous = parent[chain[-1]]

            if previous is None:
                break

            chain.append(previous)

            name = "-".join(
                f"{atoms[j].name}{atoms[j].residue.index + 1}"
                for j in chain
            )

            coordinates.append({
                "bead": bead_of[i],
                "kind": kind,
                "name": name,
                "atoms": tuple(chain),
                "prim_atoms": None,
                "circular": kind == "torsion",
            })

    coordinates.sort(
        key=lambda c: (BEADS.index(c["bead"]), c["kind"])
    )

    return coordinates


def coordinate_matrix(X, coordinates):
    """Calculate internal coordinates in angstroms and radians."""
    return np.column_stack([
        internal_coordinate(
            X, c["kind"], c["atoms"], c["prim_atoms"]
        )
        for c in coordinates
    ])


def decoder_coordinates():
    """Internal BAT coordinates in decoder output order."""
    import pickle
    from openmm import app as mmapp

    top = mmapp.PDBFile(
        str(DATA / "topology/FF_emin.pdb")
    ).topology

    atoms = [
        (
            "H1" if a.residue.index == 0 and a.name == "H"
            else a.name,
            a.residue.index + 1,
        )
        for a in top.atoms()
    ]

    index = {a: i for i, a in enumerate(atoms)}
    rows = []

    def is_h(atom):
        element = getattr(atom, "element", None)
        if element is not None and str(element).strip():
            return str(element).strip() == "H"
        return atom.name.startswith("H")

    for bead_idx, bead in enumerate(BEADS):

        path = DATA / "models/june9_26" / f"{bead}_bat_object.pkl"

        with path.open("rb") as f:
            bat = pickle.load(f)

        root = tuple(
            (a.name, int(a.resid)) for a in bat._root.atoms
        )

        tors = [
            tuple((a.name, int(a.resid)) for a in t.atoms)
            for t in bat._torsions
        ]

        prim = list(bat._primary_torsion_indices)
        hflag = [is_h(a) for a in bat._ag1.atoms]

        dofs = []

        if bead == "BB_n":
            dofs.extend([
                ("bond", root[:2], None),
                ("bond", root[1:], None),
                ("angle", root, None),
            ])

        for i, t in enumerate(tors):
            if not hflag[i]:
                dofs.append(("bond", t[:2], None))

        for t in tors:
            dofs.append(("angle", t[:3], None))

        for i, t in enumerate(tors):
            primary = tors[prim[i]] if prim[i] != i else None
            dofs.append(("torsion", t, primary))

        offset = 6 if bead == "BB_n" else 0
        rootset = set(root) if bead != "BB_n" else set()
        resid = 1 if bead.endswith("_n") else 2

        for col, (kind, group, primary) in enumerate(dofs, offset):

            name = ("Δ" if primary is not None else "") + "–".join(
                f"{n}{r}" for n, r in group
            )

            rows.append(dict(
                bead=bead,
                decoder=DECODER[bead],
                bead_idx=bead_idx,
                resid=resid,
                col=col,
                kind=kind,
                name=name,
                id=f"{bead}:{name}",
                atoms=[index[a] for a in group],
                prim_atoms=(
                    [index[a] for a in primary]
                    if primary is not None else None
                ),
                circular=kind == "torsion",
                delta=primary is not None,
                heavy=not group[0][0].startswith("H"),
                cls="linking" if rootset.intersection(group)
                    else "internal",
            ))

    return rows
