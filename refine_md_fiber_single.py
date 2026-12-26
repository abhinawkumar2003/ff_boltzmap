"""
COM-restrained MD refinement of single-molecule decodes.

Each decoded structure is relaxed for 2 ps while every bead centre of
mass (COM) is held near its CG site by a harmonic restraint. The
restrained dynamics samples

    pi_R(x) ~ exp(-beta U(x)) * exp(-kappa sum_b |COM_b(x) - R_b|^2)

with kappa = 2e4 A^-2 (spring constant k = 2 kappa kT), the same target
as the decoder's bead-level selection.

Protocol (md.py): ff15ipq + GBn2, NoCutoff, HBonds, no COM motion
removal; LangevinMiddle at 300 K, friction 1/ps, time step 1 fs; the
physical energy U (force groups 0-4, without the restraint) is recorded
at 0, 200, 500, 1000 and 2000 steps. No energy minimisation: a
structure that starts above 1e7 kJ/mol, or whose energy, coordinates or
bead COMs are non-finite after MD, or whose bead COMs end more than
1 A from their CG sites, is counted as failed and not repaired.
Velocities are drawn without a seed, so refined energies differ from
run to run; the t = 0 energies are single points and do not.

Input: the coordinates of a decode, (N, 43, 3) in A, e.g. the output of
decode_molsel_single.py or an archived decode:

    data/decodes/molsel_k16_10k/..._K16_weight_coords.npy   (10,000 frames)
    data/decodes/com_k1_50k/..._all_coords.npy               (50,000 frames)

The CG site of each structure comes from its source frame in
data/cg/cg_trajectory_all_50000.xyz. If the decode has a sibling
*_candidates.npz, source frame = orig_index x frame stride (from the
sibling *_manifest.json, else --frame-stride, default 5); otherwise row i
is source frame i. --every S keeps only source frames that are multiples
of S (e.g. --every 5 selects the 10,000-frame set from a 50,000-frame
decode).

Usage, from the repository root:

    python refine_md_fiber_single.py run <coords.npy> [--limit N]
    python refine_md_fiber_single.py run <coords.npy> --shard 0 --nshards 4   # one of 4
    python refine_md_fiber_single.py merge <coords.npy> --nshards 4

Outputs (outputs/refine_single/):
    <stem>_refined2ps.npz         U_t (checkpoints x N), dcom (N x 8), failed, src, ...
    <stem>_refined2ps_coords.npy  refined coordinates (NaN where failed)
Shards are written as <stem>_refined2ps_shard<s>of<n>; merge joins them.
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import openmm as mm
from openmm import unit

import mapping
import md


ROOT = Path(__file__).resolve().parent

DATA = Path(os.environ.get("BOLTZMAP_DATA", ROOT / "data"))

OUT = ROOT / "outputs" / "refine_single"

PDB = DATA / "topology" / "FF_emin.pdb"

CG_XYZ = DATA / "cg" / "cg_trajectory_all_50000.xyz"

KAPPA = md.KAPPA                                     # A^-2

KT = 0.008314462618 * 300.0

KSPRING = 2.0 * KAPPA * KT * 100.0                   # kJ/mol/nm^2

CHECKPOINTS = list(md.CHECKPOINTS_SINGLE)            # MD steps: 0, 200, 500, 1000, 2000

PHYSICAL = {0, 1, 2, 3, 4}                           # force groups without the restraint


# ---------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------

def read_cg_frames(path, wanted):
    """{source frame: (8, 3) CG bead positions in A} for the wanted frames."""

    want = set(int(s) for s in wanted)

    cg, frame = {}, 0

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
                cg[frame] = np.array(
                    [[float(v) for v in fh.readline().split()[1:4]] for _ in range(n)]
                )
                want.discard(frame)
            else:
                for _ in range(n):
                    fh.readline()
            frame += 1

    if want:
        raise SystemExit(f"{len(want)} source frames missing from {path}")

    return cg


def source_frames(coords_npy, n_rows, frame_stride):
    """Source frame of every row of a decode."""

    base = str(coords_npy).replace("_coords.npy", "")

    candidates = Path(base + "_candidates.npz")

    if not candidates.exists():
        print("no *_candidates.npz next to the coordinates: row i = source frame i")
        return np.arange(n_rows)

    orig_index = np.load(candidates)["orig_index"].astype(int)

    manifest = Path(base + "_manifest.json")

    if manifest.exists():
        frame_stride = json.loads(manifest.read_text()).get("frame_stride") or frame_stride

    print(f"source frame = orig_index x {frame_stride} (from {candidates.name})")

    return orig_index * frame_stride


# ---------------------------------------------------------------------------
# refinement
# ---------------------------------------------------------------------------

def refine_one(ctx, integrator, rest, x0, R, groups, masses, U_col):
    """Refine one structure; fill U_col. Returns (coords, |dCOM|) or None if failed."""

    def physical_energy():
        return ctx.getState(getEnergy=True, groups=PHYSICAL).getPotentialEnergy() \
            .value_in_unit(unit.kilojoule_per_mole)

    for b in range(8):
        rest.setBondParameters(b, [b], list(R[b] * 0.1))   # A -> nm

    try:
        rest.updateParametersInContext(ctx)
        ctx.setPositions(x0 * unit.angstrom)

        u0 = physical_energy()

        if not np.isfinite(u0) or u0 > md.U_START_MAX:
            return None

        U_col[0] = u0

        ctx.setVelocitiesToTemperature(300 * unit.kelvin)

        U_col[1:] = md.propagate_to_checkpoints(integrator, CHECKPOINTS, physical_energy)

        x = ctx.getState(getPositions=True).getPositions(asNumpy=True) \
            .value_in_unit(unit.angstrom)

        if not np.isfinite(x).all() or not np.isfinite(U_col).all():
            raise FloatingPointError

        d = np.linalg.norm(mapping.bead_coms(x, groups, masses) - R, axis=-1)

        if not np.isfinite(d).all() or d.max() > md.DCOM_SANE_A:
            raise FloatingPointError

        return x, d

    except Exception:                                        # noqa: BLE001
        U_col[:] = np.nan
        return None


def output_stem(coords_npy):
    return OUT / (Path(coords_npy).name.replace("_coords.npy", "") + "_refined2ps")


def cmd_run(args):

    X = np.load(args.coords, mmap_mode="r")

    src = source_frames(args.coords, len(X), args.frame_stride)

    rows = np.where(src % args.every == 0)[0]

    rows = rows[args.shard::args.nshards]          # interleaved, so shards are comparable

    if args.limit:
        rows = rows[: args.limit]

    stem = output_stem(args.coords)

    if args.nshards > 1:
        stem = stem.with_name(f"{stem.name}_shard{args.shard}of{args.nshards}")

    if args.limit:
        stem = stem.with_name(f"{stem.name}_limit{args.limit}")

    OUT.mkdir(parents=True, exist_ok=True)

    cg = read_cg_frames(CG_XYZ, src[rows])

    _, system, rest, groups = md.restrained_system(str(PDB), kappa=KAPPA)

    assert len(groups) == 8
    assert np.isclose(rest.getGlobalParameterDefaultValue(0), KSPRING)

    masses = md.system_masses(system)

    integrator = md.langevin_middle()

    ctx, platform = md.context_with_fallback(system, integrator,
                                             tuple(args.platforms.split(",")))

    # the decoded structures must already sit on their CG sites
    d0 = np.linalg.norm(mapping.bead_coms(np.asarray(X[rows[0]], float), groups, masses)
                        - cg[int(src[rows[0]])], axis=-1)

    if np.median(d0) > 0.5:
        raise SystemExit(f"|dCOM| at t = 0 is {np.median(d0):.2f} A: wrong CG frames?")

    print(f"refining {len(rows)} structures on {platform}; "
          f"checkpoints {CHECKPOINTS} steps of {md.DT_FS:g} fs")

    N = len(rows)
    U_t = np.full((len(CHECKPOINTS), N), np.nan)
    Xf = np.full((N, system.getNumParticles(), 3), np.nan)
    dcom = np.full((N, 8), np.nan)
    failed = np.zeros(N, bool)

    t0 = time.time()

    for j, i in enumerate(rows):

        result = refine_one(ctx, integrator, rest, np.asarray(X[i], float),
                            cg[int(src[i])], groups, masses, U_t[:, j])

        if result is None:
            failed[j] = True
        else:
            Xf[j], dcom[j] = result

        if (j + 1) % 100 == 0:
            el = time.time() - t0
            print(f"  {j + 1}/{N}  {el / (j + 1):.2f} s per structure, "
                  f"{int(failed.sum())} failed", flush=True)

    np.savez_compressed(f"{stem}.npz", U_t=U_t, dcom=dcom, failed=failed,
                        src=src[rows], rows=rows, checkpoints=np.array(CHECKPOINTS),
                        kappa=KAPPA, kspring=KSPRING)

    np.save(f"{stem}_coords.npy", Xf.astype(np.float32))

    summary(U_t, failed)

    print(f"saved {stem}.npz and {stem}_coords.npy "
          f"({(time.time() - t0) / 60:.1f} min)")


def cmd_merge(args):

    stem = output_stem(args.coords)

    parts = [np.load(f"{stem}_shard{s}of{args.nshards}.npz") for s in range(args.nshards)]

    coords = [np.load(f"{stem}_shard{s}of{args.nshards}_coords.npy")
              for s in range(args.nshards)]

    order = np.argsort(np.concatenate([p["rows"] for p in parts]), kind="stable")

    joined = {k: np.concatenate([p[k] for p in parts], axis=-1 if k == "U_t" else 0)
              for k in ("U_t", "dcom", "failed", "src", "rows")}

    joined["U_t"] = joined["U_t"][:, order]

    for k in ("dcom", "failed", "src", "rows"):
        joined[k] = joined[k][order]

    np.savez_compressed(f"{stem}.npz", **joined, checkpoints=np.array(CHECKPOINTS),
                        kappa=KAPPA, kspring=KSPRING)

    np.save(f"{stem}_coords.npy", np.concatenate(coords)[order])

    summary(joined["U_t"], joined["failed"])

    print(f"merged {args.nshards} shards into {stem}.npz")


def summary(U_t, failed):
    ok = ~failed
    print(f"survived {int(ok.sum())}/{len(ok)}; {int(failed.sum())} failed (never minimised)")
    for c, step in enumerate(CHECKPOINTS):
        if ok.any():
            print(f"  {step * md.DT_FS / 1000:5.2f} ps  median U {np.median(U_t[c][ok]):9.2f} kJ/mol")


def main():

    parser = argparse.ArgumentParser(description="COM-restrained MD refinement "
                                                 "of single-molecule decodes")
    sub = parser.add_subparsers(dest="cmd", required=True)

    for name, fn in (("run", cmd_run), ("merge", cmd_merge)):
        p = sub.add_parser(name)
        p.add_argument("coords", help="decoded coordinates, *_coords.npy")
        p.add_argument("--nshards", type=int, default=1)
        p.set_defaults(fn=fn)
        if name == "run":
            p.add_argument("--shard", type=int, default=0)
            p.add_argument("--every", type=int, default=1,
                           help="keep source frames that are multiples of this")
            p.add_argument("--frame-stride", type=int, default=5,
                           help="decode frame stride if its manifest does not give it")
            p.add_argument("--limit", type=int, default=None,
                           help="refine only the first N structures (test run)")
            p.add_argument("--platforms", default="CPU",
                           help="OpenMM platforms to try, in order (e.g. CUDA,CPU)")

    args = parser.parse_args()

    args.fn(args)


if __name__ == "__main__":
    main()
