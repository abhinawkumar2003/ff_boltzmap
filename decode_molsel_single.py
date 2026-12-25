#!/usr/bin/env python3
"""
Single-molecule backmapping using two-level Rosenbluth sampling.

Level 1: Bead-level selection
-----------------------------
For each CG bead i, generate M trial configurations from the conditional normalizing flow and select one using the logits

    lambda_im = -kappa_map * ||COM_im - R_i||^2

where R_i is the target CG bead position. In this study, M = 200 and kappa_map = 20000 A^-2.

The Rosenbluth factor for each bead is

    ln W_i = logsumexp_m(lambda_im) - ln M

The correction accumulated over all beads is

    S(x) = sum_i (ln q_i - ln W_i)

where q_i is the conditional probability density of the selected atomistic configuration of bead i.

Level 2: Molecule-level selection
----------------------------------
Generate K molecular candidates for each CG configuration and evaluate their atomistic potential energies using OpenMM.

For selection logits lambda_k, the log importance weight of the selected candidate s for the COM-restrained target is

    log w = -beta*U_s - S_s - lambda_s
            + logsumexp_k(lambda_k) - ln K

Three selection modes are implemented:

    'weight' : lambda_k = -beta*U_k - S_k (used in this study)
    'energy' : lambda_k = -beta_sel*U_k
    'off'    : lambda_k = 0 (K = 1)

For 'weight' mode, the expression simplifies to

    log w = logsumexp_k(-beta*U_k - S_k) - ln K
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
frame_stride = 5

N_ROSENBLUTH = 200             # M, per-bead trials (level 1)
ROSEN_BETA = 20000.0           # kappa_map, A^-2 (level 1)

K_MOL = 16                      # whole-molecule candidates (level 2)
SELECT_MODE = 'weight'         # 'weight' | 'energy' | 'off'
BETA_SEL_RATIO = 1.0           # only used when SELECT_MODE == 'energy'; beta_sel / beta

TEMPERATURE = 300.0
RANDOM_SEED = 16000

# Input files
ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("BOLTZMAP_DATA", ROOT / "data"))

cg_xyz_file = str(DATA / "cg" / "cg_trajectory_all_50000.xyz")
aa_ref_pdb = str(DATA / "topology" / "FF_emin.pdb")

model_dir = str(DATA / "models" / "june9_26")
bat_obj_dir = model_dir


chunk_frames = 200
PILOT_FRAMES = int(os.environ.get("PILOT_FRAMES", "-1"))
CONSTRAINTS = "hbonds"

OPENMM_PLATFORM = "CPU"

_KB_KJ = 0.008314462618
BETA = 1.0 / (_KB_KJ * TEMPERATURE)
BETA_SEL = BETA_SEL_RATIO * BETA

# Output directory
out_dir = ROOT / "outputs"

if PILOT_FRAMES > 0:
    out_dir = out_dir / f"pilot_{PILOT_FRAMES}"

out_dir.mkdir(parents=True, exist_ok=True)


tag = f"K{K_MOL}_{SELECT_MODE}" + (f"_bs{BETA_SEL_RATIO:g}" if SELECT_MODE == 'energy' else "")
base = f"molsel_single_{coord_system}_{Path(cg_xyz_file).stem}_{tag}"
out_npy = str(out_dir / f"{base}_coords.npy")
out_csv = str(out_dir / f"{base}_weights.csv")
out_cand = str(out_dir / f"{base}_candidates.npz")
out_manifest = str(out_dir / f"{base}_manifest.json")


# -----------------------------------------------------------------------------
# Physical energy (single isolated molecule)
# -----------------------------------------------------------------------------
def build_context(ref_pdb, constraints="hbonds", platform_name=None):
    tmp = os.path.splitext(ref_pdb)[0] + "_tmp_molsel.pdb"
    with open(ref_pdb) as f, open(tmp, "w") as g:
        for line in f:
            if line.startswith(("ATOM", "HETATM")) and line[17:21].strip() in ("CPHE", "NPHE"):
                line = line[:17] + "PHE " + line[21:]
            g.write(line)
    top = mmapp.PDBFile(tmp)
    ff = mmapp.ForceField("amber14/protein.ff15ipq.xml", "implicit/gbn2.xml")
    cons = {"hbonds": mmapp.HBonds, "none": None}[constraints.lower()]
    system = ff.createSystem(top.topology, nonbondedMethod=mmapp.NoCutoff,
                             constraints=cons, removeCMMotion=True)
    # Explicit platform, NOT a CUDA-first preference loop: taking a CUDA context here
    # starves TensorFlow of the device (see the OPENMM_PLATFORM note above).
    order = [platform_name] if platform_name else ["CPU"]
    plat, err = None, None
    for n in order:
        try:
            plat = mm.Platform.getPlatformByName(n); break
        except Exception as e:
            err = e
    if plat is None:
        raise RuntimeError(f"OpenMM platform {order} unavailable: {err}")
    ctx = mm.Context(system, mm.VerletIntegrator(0.001 * unit.picoseconds), plat)
    if plat.getName() == "CPU":
        try:
            plat.setPropertyValue(ctx, "Threads", "1")   # avoid oversubscribing the node
        except Exception:
            pass
    return ctx, plat.getName()


def energies(ctx, coords):
    """(n, n_atoms, 3) Angstrom -> (n,) kJ/mol. Non-finite input -> +inf (zero weight)."""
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


# -----------------------------------------------------------------------------
# The selection step
# -----------------------------------------------------------------------------
def select(U, S, mode, beta, beta_sel, rng):
    """
    U, S : (K, N) per-candidate energy and Rosenbluth term for N frames.
    Returns (sel, log_w_new, lw_cand) with sel (N,) the chosen candidate index,
    log_w_new (N,) the survivor's importance weight, lw_cand (K,N) per-candidate log w.

        log w_new = (-beta*U_s - S_s) - lam_s + logsumexp_k(lam_k) - ln K
    """
    K, N = U.shape
    lw = -beta * U - S                                   # (K, N)
    if mode == 'weight':
        lam = lw
    elif mode == 'energy':
        lam = -beta_sel * U
    elif mode == 'off':
        lam = np.zeros_like(lw)
    else:
        raise ValueError(f"SELECT_MODE must be 'weight', 'energy' or 'off', got {mode!r}")

    # An all -inf column (every candidate impossible) would make the softmax undefined.
    finite_any = np.isfinite(lam).any(axis=0)
    lam_safe = np.where(np.isfinite(lam), lam, -np.inf)

    with np.errstate(invalid='ignore'):                  # -inf minus -inf in dead columns
        lse = _sp.logsumexp(lam_safe, axis=0)            # (N,)
        p = np.exp(lam_safe - lse[None, :])
    p = np.where(np.isfinite(p), p, 0.0)
    tot = p.sum(axis=0)
    sel = np.zeros(N, dtype=int)
    ok = tot > 0
    if ok.any():
        pn = p[:, ok] / tot[ok][None, :]
        sel[ok] = (pn.cumsum(axis=0) > rng.random(ok.sum())[None, :]).argmax(axis=0)

    i = np.arange(N)
    log_w = lw[sel, i] - lam[sel, i] + lse - np.log(K)
    # If nothing was selectable this frame the whole frame carries zero weight.
    log_w = np.where(finite_any & ok, log_w, -np.inf)
    return sel, log_w, lw


# -----------------------------------------------------------------------------
# CG stream (identical format to the other drivers)
# -----------------------------------------------------------------------------
def iter_cg_xyz_chunks(path, n_beads_per_mol=8, frame_stride=1, chunk_frames=200, max_frames=-1):
    frames, kept, fi = [], 0, 0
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
            c = np.zeros((n // n_beads_per_mol, n_beads_per_mol, 3), dtype=np.float32)
            for a in range(n):
                w = f.readline().split()
                c[a // n_beads_per_mol, a % n_beads_per_mol, :] = [float(v) for v in w[1:4]]
            if fi % frame_stride == 0:
                frames.append(c); kept += 1
                if len(frames) == chunk_frames:
                    yield np.stack(frames), kept - len(frames); frames = []
                if 0 < max_frames <= kept:
                    break
            fi += 1
    if frames:
        yield np.stack(frames), kept - len(frames)


# -----------------------------------------------------------------------------
# Run
# -----------------------------------------------------------------------------
if SELECT_MODE == 'off' and K_MOL != 1:
    raise SystemExit("[FATAL] SELECT_MODE='off' is the null control and requires K_MOL=1.")
if SELECT_MODE == 'energy' and BETA_SEL_RATIO > 1.0:
    print(f"[WARN] BETA_SEL_RATIO = {BETA_SEL_RATIO:g} > 1. The estimator remains unbiased, "
          f"but over-sharp energy selection inflates weight-tail variance and SNIS converges "
          f"slowly. Prefer SELECT_MODE='weight', or BETA_SEL_RATIO <= 1.", flush=True)

np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)
rng = np.random.default_rng(RANDOM_SEED)

ctx, plat_name = build_context(aa_ref_pdb, CONSTRAINTS, OPENMM_PLATFORM)
n_atoms = mmapp.PDBFile(aa_ref_pdb).topology.getNumAtoms()

print(f"Molecule-level selection on top of COM-penalty backmapping")
print(f"  level 1: M={N_ROSENBLUTH}, kappa_map={ROSEN_BETA} A^-2 "
      f"(sigma={1/np.sqrt(2*ROSEN_BETA):.4f} A), rule B")
print(f"  level 2: K={K_MOL}, mode={SELECT_MODE}"
      + (f", beta_sel={BETA_SEL_RATIO:g}*beta" if SELECT_MODE == 'energy' else ""))
print(f"  energy : ff15ipq + gbn2, NoCutoff, constraints={CONSTRAINTS}, "
      f"T={TEMPERATURE} K, platform={plat_name}")
print(f"  atoms={n_atoms}  seed={RANDOM_SEED}  chunk={chunk_frames}"
      + (f"  PILOT={PILOT_FRAMES} frames" if PILOT_FRAMES > 0 else ""))

model_cache = {}
all_coords, all_lw, all_idx, all_sel = [], [], [], []
cand_lw, cand_U, cand_S = [], [], []
t0 = time.time()

for cg_chunk, start in iter_cg_xyz_chunks(cg_xyz_file, frame_stride=frame_stride,
                                          chunk_frames=chunk_frames, max_frames=PILOT_FRAMES):
    nf = cg_chunk.shape[0]
    Xs = np.empty((K_MOL, nf, n_atoms, 3), dtype=np.float32)
    Ss = np.empty((K_MOL, nf), dtype=np.float64)
    Us = np.empty((K_MOL, nf), dtype=np.float64)
    for k in range(K_MOL):
        # Each call draws fresh samples: TF's global RNG advances between calls, so the K
        # candidates are independent given the CG frame. Do NOT reseed inside this loop.
        x, s = full_backmap.backmap_from_cg_coords(
            aa_ref_pdb=aa_ref_pdb, cg_coords=cg_chunk, coord_system=coord_system,
            use_normalizing_flow='True', model_dir=model_dir, bat_obj_dir=bat_obj_dir,
            n_rosenbluth=N_ROSENBLUTH, rosen_beta=ROSEN_BETA, _cache=model_cache,
            validate='off',
        )
        Xs[k], Ss[k] = x.astype(np.float32), np.asarray(s, dtype=np.float64).ravel()
        Us[k] = energies(ctx, x.astype(np.float64))

    sel, log_w, lw = select(Us, Ss, SELECT_MODE, BETA, BETA_SEL, rng)
    i = np.arange(nf)
    all_coords.append(Xs[sel, i]); all_lw.append(log_w); all_sel.append(sel)
    all_idx.append(np.arange(start, start + nf))
    cand_lw.append(lw); cand_U.append(Us); cand_S.append(Ss)

    n = sum(c.shape[0] for c in all_coords); el = time.time() - t0
    fin = np.isfinite(log_w)
    print(f"  frames {start}..{start+nf-1} | {n} total | {el/60:.1f} min | "
          f"{el/n:.2f} s/frame | median U_sel {np.median(Us[sel, i][np.isfinite(Us[sel, i])]):.1f} "
          f"kJ/mol | finite w {fin.sum()}/{nf}", flush=True)

coords = np.concatenate(all_coords); log_w = np.concatenate(all_lw)
orig = np.concatenate(all_idx); sel = np.concatenate(all_sel)
LW = np.concatenate(cand_lw, axis=1); UU = np.concatenate(cand_U, axis=1)
SS = np.concatenate(cand_S, axis=1)
N = log_w.size

np.save(out_npy, coords)
with open(out_csv, "w") as f:
    f.write("frame_index,orig_index,selected_candidate,U_sel_kJmol,S_sel,log_w_new\n")
    for j in range(N):
        f.write(f"{j},{orig[j]},{sel[j]},{UU[sel[j],j]:.6f},{SS[sel[j],j]:.6f},{log_w[j]:.8f}\n")
np.savez_compressed(out_cand, log_w_cand=LW, U_cand=UU, S_cand=SS, selected=sel,
                    orig_index=orig, log_w_new=log_w)


# Effective sample size (Kish)
def kish(log_w):
    log_w = log_w[np.isfinite(log_w)]
    if log_w.size == 0:
        return 0.0
    return float(np.exp(2 * _sp.logsumexp(log_w)
                        - _sp.logsumexp(2 * log_w)))


ess_k1 = kish(LW[0])
ess_new = kish(log_w)

# Save run parameters and results
manifest = {
    "driver": "decode_molsel_single.py",
    "level1": {
        "M": N_ROSENBLUTH,
        "kappa_map": ROSEN_BETA,
        "rule": "B (lam = -kappa_map*E)"
    },
    "level2": {
        "K": K_MOL,
        "select_mode": SELECT_MODE,
        "beta_sel_over_beta": BETA_SEL_RATIO if SELECT_MODE == 'energy' else None
    },
    "temperature_K": TEMPERATURE,
    "constraints": CONSTRAINTS,
    "platform": plat_name,
    "n_frames": int(N),
    "frame_stride": frame_stride,
    "chunk_frames": chunk_frames,
    "random_seed": RANDOM_SEED,
    "ess_single_candidate": ess_k1,
    "ess_new": ess_new,
    "median_U_selected": float(np.median(UU[sel, np.arange(N)][np.isfinite(UU[sel, np.arange(N)])])),
    "median_U_candidate0": float(np.median(UU[0][np.isfinite(UU[0])])),
    "wall_time_s": float(time.time() - t0),
    "outputs": {
        "coords_npy": out_npy,
        "weights_csv": out_csv,
        "candidates_npz": out_cand
    }
}

with open(out_manifest, "w") as f:
    json.dump(manifest, f, indent=2)

# Summary
print(f"\nMolecule-level selection complete")
print(f"Frames: {N}")
print(f"M = {N_ROSENBLUTH}, K = {K_MOL}")
print(f"ESS (single candidate): {ess_k1:.2f}")
print(f"ESS (after selection): {ess_new:.2f}")
print(f"Wall time: {(time.time() - t0)/60:.1f} min")
