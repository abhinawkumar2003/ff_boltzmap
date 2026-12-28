"""
Make the kappa x M sweep table behind the Methods statement on the
choice of the COM-penalty strength kappa and the number of trials M:

    "To determine an appropriate value of kappa, we considered values of
    2e3, 5e3 and 2e4 A^-2. We found that, for M = 200, kappa = 2e4 A^-2
    leads to close alignment of COM positions to reference CG beads."

The sweep decoded the same 417 CG frames (source frames 0, 120, ...,
49,920) with K = 16 molecule-level selection at six settings,
kappa in {2e3, 5e3, 2e4} A^-2 and M in {50, 200} bead-level trials, and
relaxed every selected structure with 2 ps of COM-restrained MD at its
own kappa (energies at 0, 0.2 and 2 ps).

Columns, per setting:
    decode wall time (s)            from the decode's manifest
    |dCOM| P50, P99 (A)             distance of every bead's centre of mass
                                    from its CG site, over all 8 beads and
                                    417 frames, before MD
    per-frame ESS                   median over frames of the Kish ESS of
                                    the K = 16 candidate weights (of 16)
    energy gap (kJ/mol)             mean paired U(decoded) - U(reference)
                                    over the 417 frames, before MD and
                                    after 0.2 and 2 ps of restrained MD,
                                    with a block-bootstrap 95% interval
                                    (blocks of 8 frames, 2,000 resamples)
    JS(E)                           Jensen-Shannon divergence of the energy
                                    histogram (42 bins, -270 to -130 kJ/mol)
                                    from the reference, before and after 2 ps
    JS(Rama)                        the same for the (phi_2, psi_1)
                                    Ramachandran histogram (24 x 24 bins)

Inputs (data/):
    decodes/kappa_M_sweep/kappa<k>_M<m>/     five of the six settings
    decodes/molsel_k16_sweep417/             kappa = 2e4, M = 200
    md/kappa_M_sweep_restrained2ps/refined_kappa<k>_M<m>.npz
    caches/ref_frames.npz                    the 417 reference frames and energies
    caches/cg50k.npy                         CG bead positions of all 50,000 frames
    decodes/kappa_M_sweep/sweep_summary.npz  the paper's values (for the check)

Outputs (outputs/kappa_M/): kappa_M_sweep_table.md, kappa_M_sweep_table.csv
"""

import csv
import json
import os
import sys
from pathlib import Path

import MDAnalysis as mda
import numpy as np
from openmm import app
from scipy.special import logsumexp

import prep_inputs
from figures.fig05.compute_dihedrals import dihedral, js


ROOT = Path(__file__).resolve().parents[2]

DATA = Path(os.environ.get("BOLTZMAP_DATA", ROOT / "data"))

OUT = ROOT / "outputs" / "kappa_M"

STEM = "molsel_single_BAT_cg_trajectory_all_50000_K16_weight"

SETTINGS = [(kappa, M) for kappa in (2000, 5000, 20000) for M in (50, 200)]

BETA = 1.0 / (0.008314462618 * 300.0)

E_EDGES = np.linspace(-270, -130, 43)           # energy histogram, 42 bins

A_EDGES = np.linspace(-180, 180, 25)            # Ramachandran histogram, 24 x 24

# column, header, decimals, explicit sign
COLUMNS = [
    ("wall_s", "decode wall (s)", 0, False),
    ("dcom_p50", "|dCOM| P50 (A)", 4, False),
    ("dcom_p99", "|dCOM| P99 (A)", 4, False),
    ("essj_med", "per-frame ESS (of 16)", 2, False),
    ("gap0", "gap before MD", 2, True),
    ("gap02", "gap 0.2 ps", 2, True),
    ("gap2", "gap 2 ps", 2, True),
    ("jsE0", "JS(E) before", 4, False),
    ("jsE2", "JS(E) 2 ps", 4, False),
    ("jsR0", "JS(Rama) before", 4, False),
    ("jsR2", "JS(Rama) 2 ps", 4, False),
]

# column order of sweep_summary.npz
SUMMARY_COLUMNS = ("kappa", "M", "wall_s", "dcom_p50", "dcom_p99", "essj_med", "khat",
                   "gap0", "gap02", "gap2", "jsE0", "jsE2", "jsR0", "jsR2")


def decode_dir(kappa, M):
    if (kappa, M) == (20000, 200):
        return DATA / "decodes" / "molsel_k16_sweep417"
    return DATA / "decodes" / "kappa_M_sweep" / f"kappa{kappa}_M{M}"


def bead_groups():
    """(atom indices, masses) of the 8 beads, as the sweep analysis built them."""

    pdb = prep_inputs.modify_pdb_naming(
        app.PDBFile(str(DATA / "topology" / "FF_emin.pdb"))
    )

    u = mda.Universe(pdb.topology, np.zeros((43, 3), dtype=np.float32))

    groups = []

    for residue in (0, 1):
        for names in (prep_inputs.bb_atom_names, prep_inputs.sc1_atom_names,
                      prep_inputs.sc2_atom_names, prep_inputs.sc3_atom_names):
            sel = u.residues[residue].atoms.select_atoms("name " + " ".join(names))
            groups.append((sel.indices.astype(int), sel.masses.copy()))

    return groups


def block_bootstrap(d, block=8, n_resamples=2000):
    """Mean and 95% interval from resampling blocks of consecutive frames."""

    n_blocks = len(d) // block

    means = [
        np.concatenate([
            d[k * block:(k + 1) * block]
            for k in np.random.default_rng(b).integers(0, n_blocks, n_blocks)
        ]).mean()
        for b in range(n_resamples)
    ]

    return float(np.mean(d)), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def energy_histogram(U):
    U = U[np.isfinite(U)]
    h = np.histogram(np.clip(U, E_EDGES[0], E_EDGES[-1]), bins=E_EDGES)[0]
    return h / h.sum()


def rama_histogram(X, indices):
    phi = dihedral(X, indices["phi2"])
    psi = dihedral(X, indices["psi1"])
    H = np.histogram2d(phi, psi, bins=[A_EDGES, A_EDGES])[0]
    return (H / H.sum()).ravel()


def sweep_row(kappa, M, groups, cg50k, reference, indices):
    """All columns of one (kappa, M) setting."""

    folder = decode_dir(kappa, M)

    z = np.load(folder / f"{STEM}_candidates.npz")

    manifest = json.loads((folder / f"{STEM}_manifest.json").read_text())

    assert manifest.get("orig_index_is_source_frame")

    src = z["orig_index"]

    U, S = z["U_cand"], z["S_cand"]

    K, N = U.shape

    frames = np.arange(N)

    U_selected = U[z["selected"], frames]

    X0 = np.load(folder / f"{STEM}_coords.npy").astype(np.float64)

    # reference frames and energies, in the decode's frame order
    position = {int(s): k for k, s in enumerate(reference["src"])}
    k = [position[int(s)] for s in src]
    RU, RC = reference["RU"][k], reference["RC"][k]

    # bead COM offsets before MD
    R = cg50k[src].reshape(N, 8, 3).astype(np.float64)

    com = np.stack([(X0[:, g, :] * m[None, :, None]).sum(1) / m.sum()
                    for g, m in groups], axis=1)

    dcom = np.linalg.norm(com - R, axis=-1)
    dcom = dcom[np.isfinite(dcom)]

    # per-frame Kish ESS of the K = 16 candidate weights
    LW = -BETA * U - S

    lw_frame = logsumexp(np.where(np.isfinite(LW), LW, -np.inf), axis=0) - np.log(K)

    w = np.exp(LW - lw_frame[None, :] - np.log(K))
    w = np.where(np.isfinite(w), w, 0)

    ess_frame = 1.0 / np.maximum((w ** 2).sum(0), 1e-300)

    row = {
        "kappa": kappa,
        "M": M,
        "wall_s": manifest.get("wall_time_s", np.nan),
        "dcom_p50": float(np.percentile(dcom, 50)),
        "dcom_p99": float(np.percentile(dcom, 99)),
        "essj_med": float(np.median(ess_frame)),
    }

    # energies and Ramachandran before and after restrained MD
    refined = np.load(DATA / "md" / "kappa_M_sweep_restrained2ps"
                      / f"refined_kappa{kappa}_M{M}.npz")

    assert np.array_equal(refined["src"], src) and np.array_equal(refined["RU"], RU)

    Ut = refined["Ut"]                       # (3, N): 0, 0.2 and 2 ps

    for key, U_t in (("gap0", U_selected), ("gap02", Ut[1]), ("gap2", Ut[2])):
        d = U_t - RU
        row[key], row[key + "_lo"], row[key + "_hi"] = block_bootstrap(d[np.isfinite(d)])

    h_ref = energy_histogram(RU)
    row["jsE0"] = js(energy_histogram(U_selected), h_ref)
    row["jsE2"] = js(energy_histogram(Ut[2]), h_ref)

    r_ref = rama_histogram(RC, indices)
    row["jsR0"] = js(rama_histogram(X0, indices), r_ref)
    row["jsR2"] = js(rama_histogram(refined["Xf"], indices), r_ref)

    return row


def number(x, decimals, sign):
    return (f"{x:+.{decimals}f}" if sign else f"{x:.{decimals}f}").replace("-", "−")


def write_tables(rows):

    header = ["kappa (A^-2)", "M"] + [c[1] for c in COLUMNS]

    lines = ["| " + " | ".join(header) + " |", "|" + "---:|" * len(header)]

    for r in rows:
        cells = [f"{r['kappa']:,}", str(r["M"])]
        for key, _, decimals, sign in COLUMNS:
            cell = number(r[key], decimals, sign)
            if key.startswith("gap"):
                cell += (f" [{number(r[key + '_lo'], decimals, sign)}, "
                         f"{number(r[key + '_hi'], decimals, sign)}]")
            cells.append(cell)
        lines.append("| " + " | ".join(cells) + " |")

    lines += [
        "",
        "Energy gaps: mean paired U(decoded) − U(reference) in kJ/mol over the same 417 "
        "CG frames, with a block-bootstrap 95% interval.",
        "Thermal width of the COM restraint, 1/sqrt(2 kappa): "
        + ", ".join(f"{k:,}: {1 / np.sqrt(2 * k):.4f} A" for k in (2000, 5000, 20000)) + ".",
    ]

    (OUT / "kappa_M_sweep_table.md").write_text("\n".join(lines) + "\n")

    with open(OUT / "kappa_M_sweep_table.csv", "w", newline="") as fh:
        keys = list(rows[0])
        writer = csv.writer(fh)
        writer.writerow(keys)
        for r in rows:
            writer.writerow([repr(float(r[k])) for k in keys])

    print("\n".join(lines))


def compare_with_summary(rows):
    """Compare every column with sweep_summary.npz (the paper's values)."""

    path = DATA / "decodes" / "kappa_M_sweep" / "sweep_summary.npz"

    summary = {}

    for values in np.load(path)["rows"]:
        r = dict(zip(SUMMARY_COLUMNS, values))
        summary[(int(r["kappa"]), int(r["M"]))] = r

    n, failures = 0, []

    for r in rows:
        ref = summary[(r["kappa"], r["M"])]
        for key, *_ in COLUMNS:
            n += 1
            if float(r[key]) != float(ref[key]):
                failures.append(f"kappa {r['kappa']}, M {r['M']}, {key}: "
                                f"{r[key]!r} (summary {ref[key]!r})")

    print(f"\nComparison with {path.relative_to(DATA.parent)}: "
          f"{n - len(failures)} of {n} values identical")

    for f in failures:
        print(f"  DIFFERS: {f}")

    print("  PASS" if not failures else "  FAIL")

    return not failures


def main():

    OUT.mkdir(parents=True, exist_ok=True)

    groups = bead_groups()

    cg50k = np.load(DATA / "caches" / "cg50k.npy")

    reference = dict(np.load(DATA / "caches" / "ref_frames.npz"))

    with np.load(DATA / "caches" / "dihedral_indices.npz") as z:
        indices = {name: z[name] for name in ("phi2", "psi1")}

    rows = [sweep_row(kappa, M, groups, cg50k, reference, indices)
            for kappa, M in SETTINGS]

    write_tables(rows)

    ok = compare_with_summary(rows)

    print(f"\nSaved {OUT / 'kappa_M_sweep_table.md'} and {OUT / 'kappa_M_sweep_table.csv'}")

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
