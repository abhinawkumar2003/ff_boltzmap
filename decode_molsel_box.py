#!/usr/bin/env python3
"""
Sequential backmapping of a diphenylalanine simulation box using two-level Rosenbluth sampling.

Molecules are reconstructed sequentially, conditioned on the CG environment and previously reconstructed molecules.

Level 1: Generate M trial configurations per bead and select according to the deviation of the reconstructed center of
mass from the target CG position.

Level 2: Generate K molecular candidates and select using

    lambda_j = -beta * U_intra_j - S_j

where U_intra_j is the potential energy of the isolated molecule and S_j is the bead-level Rosenbluth correction.

Intermolecular energies are excluded from the selection logits.
Geometry checks are recorded for diagnostic purposes only.

The script saves reconstructed coordinates, molecular log-weights, selected energies and geometry diagnostics.

The sum of molecular log-weights excludes intermolecular energy contributions.
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy import special as _sp
import tensorflow as tf
import openmm as mm
from openmm import app as mmapp, unit

import full_backmap_com_penalty as full_backmap
import prep_inputs

# -----------------------------------------------------------------------------
# CONFIG
# -----------------------------------------------------------------------------
coord_system = "BAT"
frame_stride = 1

N_ROSENBLUTH = 200             # M, per-bead trials (level 1)
ROSEN_BETA = 20000.0           # kappa_map, A^-2. See header before changing.
RING_KAPPA = 0.0               # ring-closure selection term; measured null, keep 0

K_MOL = 16                     # whole-molecule candidates per molecule (level 2)
SELECT_MODE = 'weight'         # 'weight' | 'energy' | 'off'  (off requires K_MOL=1)
BETA_SEL_RATIO = 1.0           # only for 'energy' mode

TEMPERATURE = 300.0
RANDOM_SEED = 12345
CONSTRAINTS = "hbonds"

# Input files
ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("BOLTZMAP_DATA", ROOT / "data"))

cg_xyz_file = str(DATA / "cg" / "cg_box120rep1_1000frames.xyz")
aa_ref_pdb = str(DATA / "topology" / "box_FF_N120_dens50.0.pdb")

model_dir = str(DATA / "models" / "june9_26")
bat_obj_dir = model_dir


chunk_frames = 2               # frames per chunk; K_MOL*chunk_frames is the TF batch
PILOT_FRAMES = int(os.environ.get("PILOT_FRAMES", "1000"))
MAX_EXTENT_A = 25.0            # geometry gate (same thresholds as level-1 gate)
MIN_PAIR_A = 0.9               # replica run 2026-11-22: gate recorded only, not used to select

# OpenMM MUST stay on CPU in this process: TF owns the GPU (see decode_molsel_single.py
# for the full account of the cudaSetDevice failure mode). CPU is also faster for one
# 43-atom molecule.
OPENMM_PLATFORM = "CPU"

_KB_KJ = 0.008314462618
BETA = 1.0 / (_KB_KJ * TEMPERATURE)
BETA_SEL = BETA_SEL_RATIO * BETA


# Output directory
out_dir = ROOT / "outputs" / "box"

if 0 < PILOT_FRAMES < 1000:
    out_dir = out_dir / f"pilot_{PILOT_FRAMES}"

out_dir.mkdir(parents=True, exist_ok=True)

tag = f"K{K_MOL}_{SELECT_MODE}" + (f"_bs{BETA_SEL_RATIO:g}" if SELECT_MODE == 'energy' else "")
base = f"molsel_box_{coord_system}_{Path(cg_xyz_file).stem}_{tag}"
out_npy = str(out_dir / f"{base}_coords.npy")
out_csv = str(out_dir / f"{base}_frames.csv")
out_mol = str(out_dir / f"{base}_per_molecule.npz")
out_manifest = str(out_dir / f"{base}_manifest.json")


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def read_box_dims(pdb_path):
    with open(pdb_path) as f:
        for line in f:
            if line.startswith("CRYST1"):
                return np.array([float(line[6:15]), float(line[15:24]), float(line[24:33])],
                                dtype=np.float32)
    return None


def single_mol_pdb_from_box(box_pdb, n_atoms_mol, out_path):
    """First molecule's ATOM records -> standalone single-molecule PDB (NPHE/CPHE -> PHE
    for the ff15ipq templates)."""
    n = 0
    with open(box_pdb) as f, open(out_path, "w") as g:
        for line in f:
            if line.startswith(("ATOM", "HETATM")):
                if n >= n_atoms_mol:
                    break
                if line[17:21].strip() in ("CPHE", "NPHE"):
                    line = line[:17] + "PHE " + line[21:]
                g.write(line)
                n += 1
        g.write("END\n")
    if n != n_atoms_mol:
        raise SystemExit(f"[FATAL] extracted {n} atoms for molecule 0, expected {n_atoms_mol}")
    return out_path


def build_context(ref_pdb, constraints="hbonds", platform_name="CPU"):
    """Canonical single-molecule energy setup (same convention as every other energy in
    the project: ff15ipq + gbn2, NoCutoff, HBonds, 300 K)."""
    top = mmapp.PDBFile(ref_pdb)
    ff = mmapp.ForceField("amber14/protein.ff15ipq.xml", "implicit/gbn2.xml")
    cons = {"hbonds": mmapp.HBonds, "none": None}[constraints.lower()]
    system = ff.createSystem(top.topology, nonbondedMethod=mmapp.NoCutoff,
                             constraints=cons, removeCMMotion=True)
    plat = mm.Platform.getPlatformByName(platform_name)
    ctx = mm.Context(system, mm.VerletIntegrator(0.001 * unit.picoseconds), plat)
    if plat.getName() == "CPU":
        try:
            plat.setPropertyValue(ctx, "Threads", "1")
        except Exception:
            pass
    return ctx


def energies(ctx, coords):
    """(n, n_atoms, 3) Angstrom, TOPOLOGY atom order -> (n,) kJ/mol; non-finite -> +inf."""
    out = np.empty(coords.shape[0], dtype=np.float64)
    for i, x in enumerate(coords):
        if not np.isfinite(x).all():
            out[i] = np.inf
            continue
        ctx.setPositions(x * unit.angstrom)
        e = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(
            unit.kilojoule_per_mole)
        out[i] = e if np.isfinite(e) else np.inf
    return out


def select(U, S, mode, beta, beta_sel, rng, gate_ok=None):
    """Level-2 selection, verbatim logic from decode_molsel_single.py (verified unbiased),
    plus an optional geometry-gate mask: gated-out candidates get lam = -inf so they are
    never selected, and the general increment keeps the weight exact for ANY logits.
    U, S, gate_ok : (K, N). Returns (sel, log_w_new, lw_cand)."""
    K, N = U.shape
    lw = -beta * U - S
    if mode == 'weight':
        lam = lw.copy()
    elif mode == 'energy':
        lam = -beta_sel * U
    elif mode == 'off':
        lam = np.zeros_like(lw)
    else:
        raise ValueError(f"SELECT_MODE must be 'weight', 'energy' or 'off', got {mode!r}")
    if gate_ok is not None:
        lam = np.where(gate_ok, lam, -np.inf)

    finite_any = np.isfinite(lam).any(axis=0)
    lam_safe = np.where(np.isfinite(lam), lam, -np.inf)
    with np.errstate(invalid='ignore'):
        lse = _sp.logsumexp(lam_safe, axis=0)
        p = np.exp(lam_safe - lse[None, :])
    p = np.where(np.isfinite(p), p, 0.0)
    tot = p.sum(axis=0)
    sel = np.zeros(N, dtype=int)
    ok = tot > 0
    if ok.any():
        pn = p[:, ok] / tot[ok][None, :]
        sel[ok] = (pn.cumsum(axis=0) > rng.random(ok.sum())[None, :]).argmax(axis=0)
    # dead column (every candidate gated/impossible): keep the least-bad candidate by U so
    # the context stays populated, but the molecule carries zero weight and is flagged.
    dead = ~(finite_any & ok)
    if dead.any():
        Usafe = np.where(np.isfinite(U), U, np.inf)
        sel[dead] = Usafe[:, dead].argmin(axis=0)
    i = np.arange(N)
    with np.errstate(invalid='ignore'):                  # -inf arithmetic in dead columns
        log_w = lw[sel, i] - lam[sel, i] + lse - np.log(K)
    log_w = np.where(dead, -np.inf, log_w)
    return sel, log_w, lw


def iter_cg_xyz_chunks(path, n_beads_per_mol=8, frame_stride=1, chunk_frames=2,
                       max_frames=-1):
    """Box XYZ stream. Yields (chunk (nf, n_mols, 8, 3), src_frames). src_frames are
    SOURCE trajectory indices (0, stride, 2*stride, ...)."""
    frames, srcs, kept, fi, n_mols_global = [], [], 0, 0, None
    with open(path) as f:
        while True:
            line = f.readline()
            if not line:
                break
            line = line.strip()
            if not line:
                continue
            n = int(line); f.readline()
            if n % n_beads_per_mol:
                raise ValueError(f"{n} beads not divisible by {n_beads_per_mol}")
            n_mols = n // n_beads_per_mol
            if n_mols_global is None:
                n_mols_global = n_mols
            elif n_mols != n_mols_global:
                raise ValueError(f"n_mols changed from {n_mols_global} to {n_mols}")
            c = np.zeros((n_mols, n_beads_per_mol, 3), dtype=np.float32)
            for a in range(n):
                w = f.readline().split()
                c[a // n_beads_per_mol, a % n_beads_per_mol, :] = [float(v) for v in w[1:4]]
            if fi % frame_stride == 0:
                frames.append(c); srcs.append(fi); kept += 1
                if len(frames) == chunk_frames:
                    yield np.stack(frames), np.array(srcs, dtype=int)
                    frames, srcs = [], []
                if 0 < max_frames <= kept:
                    break
            fi += 1
    if frames:
        yield np.stack(frames), np.array(srcs, dtype=int)


def mol0_topology_map(aa_indices, n_atoms_mol):
    """rev1: bead-order row j of molecule 0 -> topology atom index (0..n_atoms_mol-1).

    Derived from the CACHED reorder permutation (aa_indices = argsort(rev)), so it is
    consistent with the exact reorder applied to the assembled frame by construction.
    Identical molecules => molecule m's block must be rev1 + m*n_atoms_mol (asserted)."""
    rev = np.argsort(np.asarray(aa_indices))
    rev1 = rev[:n_atoms_mol].astype(int)
    n_mols = rev.size // n_atoms_mol
    for mtest in (1, n_mols - 1) if n_mols > 1 else ():
        blk = rev[mtest * n_atoms_mol:(mtest + 1) * n_atoms_mol]
        if not np.array_equal(blk, rev1 + mtest * n_atoms_mol):
            raise SystemExit(f"[FATAL] molecule {mtest} bead->topology map is not an offset "
                             f"copy of molecule 0; per-molecule energies would be garbage.")
    return rev1


def gate(coords_flat, max_extent, min_pair):
    """(n, n_atoms, 3) -> ok (n,) using the same criteria as the level-1 geometry gate."""
    chk = full_backmap.check_molecule_geometry(coords_flat, max_extent=max_extent,
                                               min_pair=min_pair)
    return chk['ok'], chk['extent'], chk['min_pair']


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main():
    if SELECT_MODE == 'off' and K_MOL != 1:
        raise SystemExit("[FATAL] SELECT_MODE='off' is the null control; set K_MOL=1.")

    np.random.seed(RANDOM_SEED)
    tf.random.set_seed(RANDOM_SEED)
    rng = np.random.default_rng(RANDOM_SEED)

    BOX_DIMS = read_box_dims(aa_ref_pdb)
    if BOX_DIMS is None:
        raise SystemExit(f"[FATAL] no CRYST1 in {aa_ref_pdb}; a box run needs real dims.")

    mm_pdb = mmapp.PDBFile(aa_ref_pdb)
    n_atoms_total = mm_pdb.topology.getNumAtoms()
    with open(cg_xyz_file) as f:
        n_beads = int(f.readline().strip())
    n_mols = n_beads // 8
    if n_atoms_total % n_mols:
        raise SystemExit(f"[FATAL] {n_atoms_total} atoms not divisible by {n_mols} molecules.")
    n_atoms_mol = n_atoms_total // n_mols

    single_pdb = str(out_dir / "_mol0_for_energy.pdb")
    single_mol_pdb_from_box(aa_ref_pdb, n_atoms_mol, single_pdb)
    ctx = build_context(single_pdb, CONSTRAINTS, OPENMM_PLATFORM)

    print(f"Box two-level decode: {n_mols} mols x {n_atoms_mol} atoms, "
          f"box {np.round(BOX_DIMS, 2)} A")
    print(f"  level 1: M={N_ROSENBLUTH}, kappa_map={ROSEN_BETA} A^-2 "
          f"(sigma={1/np.sqrt(2*ROSEN_BETA):.4f} A), rule B, ring_kappa={RING_KAPPA}")
    print(f"  level 2: K={K_MOL}, mode={SELECT_MODE}, U = single-molecule "
          f"ff15ipq+gbn2/NoCutoff/{CONSTRAINTS} on CPU")
    print(f"  chunk={chunk_frames} (TF batch = {K_MOL * chunk_frames})"
          + (f", PILOT={PILOT_FRAMES} frames" if PILOT_FRAMES > 0 else ""), flush=True)

    # ---- warm-up: one level-1 call populates the model cache -------------------------
    model_cache = {}
    first = next(iter_cg_xyz_chunks(cg_xyz_file, frame_stride=frame_stride,
                                    chunk_frames=1, max_frames=1))[0]
    t0 = time.time()
    _x, _s = full_backmap.backmap_from_cg_coords(
        aa_ref_pdb=aa_ref_pdb, cg_coords=first, coord_system=coord_system,
        use_normalizing_flow='True',        # STRING, intentionally
        model_dir=model_dir, bat_obj_dir=bat_obj_dir, box_dims=BOX_DIMS,
        n_rosenbluth=N_ROSENBLUTH, rosen_beta=ROSEN_BETA, ring_kappa=RING_KAPPA,
        _cache=model_cache, validate='off',
    )
    print(f"  warm-up decode: {time.time()-t0:.0f} s (1 frame, level 1 only)", flush=True)

    mb = model_cache.get("mol_backmapping")
    if mb is None:
        raise RuntimeError("model cache empty after warm-up; cannot proceed.")
    actual_M, actual_beta = int(mb.n_rosenbluth), float(mb.rosen_beta.numpy())
    actual_ring = float(getattr(mb, "ring_kappa", 0.0))
    if actual_M != N_ROSENBLUTH or not np.isclose(actual_beta, ROSEN_BETA) \
            or not np.isclose(actual_ring, RING_KAPPA):
        raise RuntimeError(f"CONFIG MISMATCH: traced M={actual_M}, kappa={actual_beta}, "
                           f"ring={actual_ring} != requested. Do not trust any output.")
    onehot_aa1 = model_cache['per_mol_onehot_aa']       # (n_atoms_mol, 38)
    onehot_cg1 = model_cache['per_mol_onehot_cg']       # (8, 38)
    aa_indices = model_cache['aa_indices']              # (n_atoms_total,) reorder perm
    rev1 = mol0_topology_map(aa_indices, n_atoms_mol)
    n_types = onehot_cg1.shape[-1]

    # ---- main loop -------------------------------------------------------------------
    all_coords, all_src = [], []
    ml_logw = []; ml_U = []; ml_S = []; ml_sel = []; ml_ok = []; ml_nok = []
    t0 = time.time(); n_done = 0

    for cg_chunk, src_frames in iter_cg_xyz_chunks(
            cg_xyz_file, frame_stride=frame_stride, chunk_frames=chunk_frames,
            max_frames=PILOT_FRAMES):
        nf = cg_chunk.shape[0]
        dec_coords, dec_onehot = [], []           # per-molecule context (selected only)
        c_logw = np.empty((n_mols, nf)); c_U = np.empty((n_mols, nf))
        c_S = np.empty((n_mols, nf)); c_sel = np.empty((n_mols, nf), dtype=int)
        c_ok = np.empty((n_mols, nf), dtype=bool); c_nok = np.empty((n_mols, nf), dtype=int)
        oh_aa_t = np.tile(onehot_aa1[None, ...], (nf, 1, 1))

        for ind in range(n_mols):
            this_cg = cg_chunk[:, ind]
            other_cg = np.concatenate([cg_chunk[:, :ind], cg_chunk[:, ind+1:]], axis=1)
            oh_cg_t = np.tile(onehot_cg1[None, None], (nf, other_cg.shape[1], 1, 1))
            ctx_coords = np.concatenate(
                [other_cg.reshape(nf, -1, 3)] + dec_coords, axis=1)
            ctx_onehot = np.concatenate(
                [oh_cg_t.reshape(nf, -1, n_types)] + dec_onehot, axis=1)

            # K candidates in ONE call: tile along the (dynamic) batch axis
            xk, sk = mb(tf.cast(np.tile(this_cg, (K_MOL, 1, 1)), tf.float32),
                        tf.cast(np.tile(ctx_coords, (K_MOL, 1, 1)), tf.float32),
                        tf.cast(np.tile(ctx_onehot, (K_MOL, 1, 1)), tf.float32))
            Xk = xk.numpy().reshape(K_MOL, nf, n_atoms_mol, 3)
            Sk = sk.numpy().astype(np.float64).reshape(K_MOL, nf)

            ok_k, _e, _p = gate(Xk.reshape(-1, n_atoms_mol, 3), MAX_EXTENT_A, MIN_PAIR_A)
            ok_k = ok_k.reshape(K_MOL, nf)
            # energies want TOPOLOGY order; decode rows are bead order -> scatter via rev1
            Xtopo = np.empty_like(Xk)
            Xtopo[:, :, rev1, :] = Xk
            Uk = energies(ctx, Xtopo.reshape(-1, n_atoms_mol, 3).astype(np.float64)
                          ).reshape(K_MOL, nf)

            # replica run 2026-11-22: geometry gate NOT applied to selection (was gate_ok=ok_k);
            # ok_k is still recorded below as a diagnostic only (sel_ok, n_ok_candidates).
            sel_i, logw_i, _lw = select(Uk, Sk, SELECT_MODE, BETA, BETA_SEL, rng,
                                        gate_ok=None)
            j = np.arange(nf)
            c_logw[ind] = logw_i; c_U[ind] = Uk[sel_i, j]; c_S[ind] = Sk[sel_i, j]
            c_sel[ind] = sel_i; c_ok[ind] = ok_k[sel_i, j]; c_nok[ind] = ok_k.sum(axis=0)
            dec_coords.append(Xk[sel_i, j])       # bead order, as backmap_mols keeps it
            dec_onehot.append(oh_aa_t)

        frame_coords = np.concatenate(dec_coords, axis=1)          # (nf, n_mols*n_atoms, 3)
        all_coords.append(frame_coords[:, aa_indices, :].astype(np.float32))
        all_src.append(src_frames)
        ml_logw.append(c_logw); ml_U.append(c_U); ml_S.append(c_S)
        ml_sel.append(c_sel); ml_ok.append(c_ok); ml_nok.append(c_nok)

        n_done += nf; el = time.time() - t0
        print(f"  src {src_frames[0]}..{src_frames[-1]} | {n_done} frames | "
              f"{el/60:.1f} min | {el/n_done:.1f} s/frame | "
              f"sel-mol clean {c_ok.mean()*100:.1f}% | "
              f"median n_ok/K {np.median(c_nok):.0f}/{K_MOL} | "
              f"median U_sel {np.median(c_U[np.isfinite(c_U)]):.1f}", flush=True)

    # ---- save ------------------------------------------------------------------------
    coords = np.concatenate(all_coords)
    src = np.concatenate(all_src)
    LWM = np.concatenate(ml_logw, axis=1)          # (n_mols, n_frames)
    UM = np.concatenate(ml_U, axis=1); SM = np.concatenate(ml_S, axis=1)
    SELM = np.concatenate(ml_sel, axis=1); OKM = np.concatenate(ml_ok, axis=1)
    NOKM = np.concatenate(ml_nok, axis=1)
    N = src.size

    np.save(out_npy, coords)
    np.savez_compressed(out_mol, log_w_mol=LWM, U_sel=UM, S_sel=SM, selected=SELM,
                        sel_ok=OKM, n_ok_candidates=NOKM, orig_index=src)
    frame_lw = LWM.sum(axis=0)
    with open(out_csv, "w") as f:
        f.write("frame_index,orig_index,log_w_box,n_mols_clean,median_U_mol\n")
        for k in range(N):
            f.write(f"{k},{src[k]},{frame_lw[k]:.8f},{int(OKM[:, k].sum())},"
                    f"{np.median(UM[:, k]):.4f}\n")

    manifest = {
        "driver": "decode_molsel_box.py",
        "recipe": "single-molecule production recipe per molecule in the box",
        "level1": {"rule": "B (lam=-kappa_map*E)", "M": N_ROSENBLUTH,
                   "kappa_map": ROSEN_BETA, "ring_kappa": RING_KAPPA,
                   "M_traced": actual_M, "kappa_traced": actual_beta},
        "level2": {"K": K_MOL, "select_mode": SELECT_MODE,
                   "U_definition": "single-molecule (intramolecular) ff15ipq+gbn2 "
                                   "NoCutoff HBonds; intermolecular terms NOT in logits",
                   "gate": {"max_extent_A": MAX_EXTENT_A, "min_pair_A": MIN_PAIR_A,
                            "applied_to_selection": False,
                            "gated_candidates_get": "nothing: recorded only (sel_ok, "
                                                    "n_ok_candidates, n_mols_clean); "
                                                    "replica run 2026-11-22"}},
        "weight_formula": "log w_mol = (-beta*U_s - S_s) - lam_s + LSE_k(lam) - ln K; "
                          "PER MOLECULE, UNSUMMED in the npz; CSV log_w_box = sum over mols",
        "next_step": "refine_md_fiber_box.py: 2 ps COM-restrained MD (k=2*kappa*kB*T), "
                     "then use structures UNWEIGHTED",
        "temperature_K": TEMPERATURE, "constraints": CONSTRAINTS,
        "cg_xyz_file": cg_xyz_file, "aa_ref_pdb": aa_ref_pdb,
        "box_dims_A": [float(x) for x in BOX_DIMS],
        "n_molecules": int(n_mols), "n_atoms": int(n_atoms_total),
        "n_frames": int(N), "frame_stride": frame_stride,
        "orig_index_is_source_frame": True, "random_seed": RANDOM_SEED,
        "pilot_frames": PILOT_FRAMES, "chunk_frames": chunk_frames,
        "sel_molecule_clean_fraction": float(OKM.mean()),
        "frames_all_mols_clean": int(OKM.all(axis=0).sum()),
        "wall_time_s": float(time.time() - t0),
        "wall_time_s_per_frame": float((time.time() - t0) / max(N, 1)),
        "outputs": {"coords_npy": out_npy, "per_molecule_npz": out_mol,
                    "frames_csv": out_csv},
    }
    with open(out_manifest, "w") as f:
        json.dump(manifest, f, indent=2)

    print("\n" + "=" * 72)
    print(f"Box two-level decode complete  K={K_MOL} mode={SELECT_MODE}")
    print("=" * 72)
    print(f"  frames {N}  molecules {n_mols}  sel-mol clean {100*OKM.mean():.2f}%  "
          f"all-clean frames {int(OKM.all(axis=0).sum())}/{N}")
    print(f"  median U_sel {np.median(UM[np.isfinite(UM)]):.1f} kJ/mol  "
          f"wall {(time.time()-t0)/60:.1f} min ({(time.time()-t0)/max(N,1):.1f} s/frame)")
    print(f"  coords          {out_npy}")
    print(f"  per-mol weights {out_mol}   <-- UNSUMMED log_w_mol (n_mols, n_frames)")
    print(f"  manifest        {out_manifest}")
    print(f"\n  NEXT: refine_md_fiber_box.py for the 2 ps restrained relaxation, then use")
    print(f"  structures UNWEIGHTED (production recipe).")


if __name__ == "__main__":
    main()
