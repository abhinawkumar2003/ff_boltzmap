"""
COM-restrained MD refinement of 120-molecule box decodes (Figure 9).

The box version of refine_md_fiber_single.py: every bead centre of mass
of every molecule (120 x 8) gets a harmonic restraint to its CG site,
and the whole box (5,160 atoms, intermolecular terms included) is
relaxed for 2 ps. The restrained dynamics samples

    pi_box(x | R) ~ exp(-beta U_box(x)) * exp(-kappa sum_{mol,b} |COM_b(x) - R_b|^2)

with kappa = 2e4 A^-2 (k = 2 kappa kT). The decode's weights target a
product of single-molecule distributions, not this box distribution, so
the refined boxes are used unweighted.

Protocol (md.py): ff15ipq + GBn2, NoCutoff, HBonds, no COM motion
removal; LangevinMiddle at 300 K, friction 1/ps, time step 1 fs; the
physical energy of the box is recorded at 0, 200, 400, 500, 1000, 1500
and 2000 steps. No energy minimisation: a box that starts above
1e7 kJ/mol, or whose energy, coordinates or bead COMs are non-finite
after MD, or whose bead COMs end more than 1 A from their CG sites, is
counted as failed. Velocities are drawn without a seed.

Platform: CUDA, else CPU. The full run needs a GPU: on CPU one box takes
about 25 min (0.75 s per MD step on an Apple M-series Mac), on CUDA a
few seconds. OpenCL is not used: on Apple GPUs it is single precision
and overflows the GB energy of the box.

Input: the output of decode_molsel_box.py,

    <stem>_coords.npy         (n_frames, 5160, 3) decoded boxes in A
    <stem>_per_molecule.npz   orig_index = the source frame of each box
    <stem>_manifest.json      checked: orig_index is the source frame,
                              decode kappa = 2e4 A^-2

Default CG trajectory and topology: data/cg/cg_box120rep1_1000frames.xyz
and data/topology/box_FF_N120_dens50.0.pdb (the replica of Figure 9).

Usage, from the repository root:

    python refine_md_fiber_box.py <stem>_coords.npy
    python refine_md_fiber_box.py <stem>_coords.npy --limit 1 --checkpoints 0,10   # CPU test

Outputs (outputs/refine_box/):
    <stem>_refined2ps.npz           U_t (checkpoints x n_frames), dcom, failed, orig_index
    <stem>_refined2ps_coords.npy    refined boxes (NaN where failed)
    <stem>_refined2ps_manifest.json settings and survival counts

Difference from the script the paper ran (cluster copy of
refine_md_fiber_box.py, md5 31cbd26a): that copy had no check after MD,
so its output marks only boxes that failed at t = 0 or raised an error;
boxes with non-finite energies after MD were left unmarked. Figure 9
counts the boxes with a finite energy at every checkpoint (933 of 1,000
for the replica). This script marks those boxes as failed directly.
It also tries CUDA then CPU, where the cluster copy tried CUDA, OpenCL,
CPU.
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from openmm import unit

import md


ROOT = Path(__file__).resolve().parent

DATA = Path(os.environ.get("BOLTZMAP_DATA", ROOT / "data"))

OUT = ROOT / "outputs" / "refine_box"

KAPPA = md.KAPPA                                     # A^-2

KT = 0.008314462618 * 300.0

KSPRING = 2.0 * KAPPA * KT * 100.0                   # kJ/mol/nm^2

PHYSICAL = {0, 1, 2, 3, 4}


def read_cg_frames(path, wanted, beads_per_mol=8):
    """{source frame: (n_mols, 8, 3) CG bead positions in A} for the wanted frames."""

    want = set(int(w) for w in wanted)

    out, frame = {}, 0

    with open(path) as fh:
        while want:
            line = fh.readline()
            if not line:
                break
            if not line.strip():
                continue
            n = int(line)
            fh.readline()
            if frame in want:
                c = np.array([[float(v) for v in fh.readline().split()[1:4]]
                              for _ in range(n)])
                out[frame] = c.reshape(n // beads_per_mol, beads_per_mol, 3)
                want.discard(frame)
            else:
                for _ in range(n):
                    fh.readline()
            frame += 1

    if want:
        raise SystemExit(f"source frames {sorted(want)[:5]} ... not in {path}")

    return out


def decode_provenance(coords_npy, n_frames):
    """Source frame of every box, from the decode's per-molecule npz and manifest."""

    base = str(coords_npy).replace("_coords.npy", "")

    per_molecule = Path(base + "_per_molecule.npz")

    if not per_molecule.exists():
        raise SystemExit(f"{per_molecule} not found: it gives the source frame of each "
                         "box, which fixes the restraint targets")

    src = np.load(per_molecule)["orig_index"].astype(int)

    if src.size != n_frames:
        raise SystemExit(f"{per_molecule.name} has {src.size} frames, the coordinates "
                         f"{n_frames}: they are from different decodes")

    manifest = Path(base + "_manifest.json")

    if manifest.exists():
        m = json.loads(manifest.read_text())
        if not m.get("orig_index_is_source_frame", False):
            raise SystemExit(f"{manifest.name} does not say orig_index is the source frame")
        kappa = (m.get("level1") or {}).get("kappa_map")
        if kappa is not None and not np.isclose(float(kappa), KAPPA):
            raise SystemExit(f"the decode used kappa {kappa}, this script {KAPPA}")

    return src


def main():

    parser = argparse.ArgumentParser(description="COM-restrained MD refinement "
                                                 "of 120-molecule box decodes")
    parser.add_argument("coords", help="decoded boxes, <stem>_coords.npy")
    parser.add_argument("--cg", default=str(DATA / "cg" / "cg_box120rep1_1000frames.xyz"))
    parser.add_argument("--pdb", default=str(DATA / "topology" / "box_FF_N120_dens50.0.pdb"))
    parser.add_argument("--checkpoints", default=",".join(map(str, md.CHECKPOINTS_BOX)),
                        help="MD steps at which U is recorded (first must be 0)")
    parser.add_argument("--platforms", default="CUDA,CPU")
    parser.add_argument("--limit", type=int, default=None,
                        help="refine only the first N boxes (test run)")
    args = parser.parse_args()

    checkpoints = [int(s) for s in args.checkpoints.split(",")]

    assert checkpoints[0] == 0

    coords = np.load(args.coords, mmap_mode="r")

    n_frames, n_atoms, _ = coords.shape

    src = decode_provenance(args.coords, n_frames)

    frames = np.arange(n_frames)[: args.limit] if args.limit else np.arange(n_frames)

    stem = OUT / (Path(args.coords).name.replace("_coords.npy", "") + "_refined2ps")

    if args.limit:
        stem = stem.with_name(f"{stem.name}_limit{args.limit}")

    OUT.mkdir(parents=True, exist_ok=True)

    pdb, system, rest, groups = md.restrained_system(args.pdb, kappa=KAPPA)

    n_mols = len(list(pdb.topology.residues())) // 2

    assert pdb.topology.getNumAtoms() == n_atoms and len(groups) == n_mols * 8
    assert np.isclose(rest.getGlobalParameterDefaultValue(0), KSPRING)

    masses = md.system_masses(system)

    integrator = md.langevin_middle()

    ctx, platform = md.context_with_fallback(system, integrator,
                                             tuple(args.platforms.split(",")))

    def physical_energy():
        return ctx.getState(getEnergy=True, groups=PHYSICAL).getPotentialEnergy() \
            .value_in_unit(unit.kilojoule_per_mole)

    cg = read_cg_frames(args.cg, src[frames])

    print(f"refining {len(frames)} boxes of {n_mols} molecules on {platform}; "
          f"checkpoints {checkpoints} steps of {md.DT_FS:g} fs")

    N = len(frames)
    U_t = np.full((len(checkpoints), N), np.nan)
    Xf = np.full((N, n_atoms, 3), np.nan)
    dcom = np.full((N, n_mols, 8), np.nan)
    failed = np.zeros(N, bool)

    t0 = time.time()

    for j in frames:

        R = cg[int(src[j])]

        for b in range(n_mols * 8):
            rest.setBondParameters(b, [b], list(R[b // 8, b % 8] * 0.1))   # A -> nm

        try:
            rest.updateParametersInContext(ctx)
            ctx.setPositions(np.asarray(coords[j], float) * unit.angstrom)

            u0 = physical_energy()

            if not np.isfinite(u0) or u0 > md.U_START_MAX:
                failed[j] = True
                continue

            U_t[0, j] = u0

            ctx.setVelocitiesToTemperature(300 * unit.kelvin)

            U_t[1:, j] = md.propagate_to_checkpoints(integrator, checkpoints,
                                                     physical_energy)

            x = ctx.getState(getPositions=True).getPositions(asNumpy=True) \
                .value_in_unit(unit.angstrom)

            d = np.full((n_mols, 8), np.nan)

            if np.isfinite(x).all():
                for gi, g in enumerate(groups):
                    com = (x[g] * masses[g][:, None]).sum(0) / masses[g].sum()
                    d[gi // 8, gi % 8] = np.linalg.norm(com - R[gi // 8, gi % 8])

            if (not np.isfinite(x).all() or not np.isfinite(U_t[:, j]).all()
                    or not np.isfinite(d).all() or d.max() > md.DCOM_SANE_A):
                raise FloatingPointError("non-finite or blown-up box after MD")

            Xf[j], dcom[j] = x, d

        except Exception as exc:                             # noqa: BLE001
            failed[j] = True
            U_t[:, j] = np.nan
            print(f"  box {j} (source frame {src[j]}) failed: {exc}", flush=True)

        if (j + 1) % 10 == 0:
            el = time.time() - t0
            print(f"  {j + 1}/{N}  {el / (j + 1):.1f} s per box, "
                  f"{int(failed.sum())} failed", flush=True)

    ok = ~failed

    np.save(f"{stem}_coords.npy", Xf.astype(np.float32))

    np.savez_compressed(f"{stem}.npz", U_t=U_t, dcom=dcom, failed=failed,
                        orig_index=src[frames], checkpoints=np.array(checkpoints),
                        kappa=KAPPA, kspring=KSPRING, dt_fs=md.DT_FS)

    manifest = {
        "driver": "refine_md_fiber_box.py",
        "platform": platform,
        "kappa_A2": KAPPA,
        "kspring_kJ_mol_nm2": KSPRING,
        "dt_fs": md.DT_FS,
        "checkpoints_steps": checkpoints,
        "policy": "no minimisation; failed boxes are counted, not repaired",
        "n_frames": int(N),
        "n_failed": int(failed.sum()),
        "survival_fraction": float(ok.mean()),
        "median_U_start_survivors": float(np.median(U_t[0][ok])) if ok.any() else None,
        "median_U_end_survivors": float(np.median(U_t[-1][ok])) if ok.any() else None,
        "wall_time_s": float(time.time() - t0),
    }

    Path(f"{stem}_manifest.json").write_text(json.dumps(manifest, indent=2))

    print(f"survived {int(ok.sum())}/{N}; {int(failed.sum())} failed (never minimised)")

    if ok.any():
        print(f"  median U (survivors): {np.median(U_t[0][ok]):.1f} -> "
              f"{np.median(U_t[-1][ok]):.1f} kJ/mol (whole box)")
        print(f"  final |dCOM|: median {np.median(dcom[ok]):.4f} A, "
              f"99th percentile {np.percentile(dcom[ok], 99):.4f} A")

    print(f"saved {stem}.npz, _coords.npy and _manifest.json")


if __name__ == "__main__":
    main()
