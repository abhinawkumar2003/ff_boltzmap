#!/usr/bin/env python3
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import sys
from pathlib import Path
import numpy as np
import MDAnalysis as mda
from openmm import app as mmapp
from multiprocessing import cpu_count
import tensorflow as tf

gpus = tf.config.list_physical_devices("GPU")
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    print(f"TensorFlow using {len(gpus)} GPU(s): {gpus}")
else:
    print("WARNING: No GPUs found — running on CPU!")


# -----------------------------------------------------------------------------
# Paths / imports (prep_inputs.py and full_backmap.py are in the running dir)
# -----------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent

import full_backmap, prep_inputs

# -----------------------------------------------------------------------------
# INPUT PARAMETERS
# -----------------------------------------------------------------------------
system_type = "single"   # "single" or "multi"
coord_system = "BAT"
frame_stride = 1
n_cores = max(1, cpu_count() - 1)

# keep input/output inside this run folder
#cg_xyz_file = "generated_cg_trajectory_100000frames_fixed.xyz"
cg_xyz_file = "cg_trajectory_all_50000.xyz"
# models live outside repo -> keep absolute or move under ../models/
model_dir = "/home/sdp018/FF_SelfAssembly/cluster/models_cluster"
bat_obj_dir = "/home/abhinawk/projects/ff_assembly/ff-self-assembly-main/train_data"

# reference pdb — adjust path to where FF_emin.pdb lives on cluster
if system_type == "single":
    aa_ref_pdb = str(HERE / "FF_emin.pdb")
elif system_type == "multi":
    aa_ref_pdb = str(HERE / "box_FF_N120_dens50.0.pdb")
else:
    raise ValueError(f"Invalid system_type: {system_type}. Use 'single' or 'multi'")

# -----------------------------------------------------------------------------
# OUTPUT FILENAMES
# -----------------------------------------------------------------------------
out_dir = HERE / "outputs"
out_dir.mkdir(exist_ok=True)
 
traj_stem = Path(cg_xyz_file).stem
stride_str = f"every{frame_stride}" if frame_stride > 1 else "all"
system_str = f"{system_type}_mol"
 
output_pdb = str(out_dir / f"backmapped_{system_str}_{coord_system}_{traj_stem}_{stride_str}.pdb")
output_logp = output_pdb.replace(".pdb", "_log_probs.csv")
 
# ============================================================================
# Chunked XYZ reader
# ============================================================================
def iter_cg_xyz_chunks(cg_xyz_path, n_beads_per_mol=8, frame_stride=1, chunk_frames=200):
    """
    Stream XYZ frames from disk. Yields chunks:
      cg_chunk: (n_chunk_frames, n_mols, n_beads_per_mol, 3)
    Applies frame_stride during streaming (keeps every stride-th frame).
    """
    frames = []
    kept = 0
    frame_idx = 0
    n_mols_global = None
 
    with open(cg_xyz_path, "r") as f:
        while True:
            line = f.readline()
            if not line:
                break
            line = line.strip()
            if not line:
                continue
 
            n_atoms = int(line)
            _comment = f.readline()  # comment line
 
            if n_atoms % n_beads_per_mol != 0:
                raise ValueError(f"Frame atom count {n_atoms} not divisible by {n_beads_per_mol}")
 
            n_mols = n_atoms // n_beads_per_mol
            if n_mols_global is None:
                n_mols_global = n_mols
            elif n_mols != n_mols_global:
                raise ValueError(f"n_mols changed from {n_mols_global} to {n_mols}")
 
            coords = np.zeros((n_mols, n_beads_per_mol, 3), dtype=np.float32)
            for a in range(n_atoms):
                parts = f.readline().split()
                x, y, z = map(float, parts[1:4])
                mol_id = a // n_beads_per_mol
                bead_id = a % n_beads_per_mol
                coords[mol_id, bead_id, :] = (x, y, z)
 
            if (frame_idx % frame_stride) == 0:
                frames.append(coords)
                kept += 1
 
                if len(frames) == chunk_frames:
                    cg_chunk = np.stack(frames, axis=0)
                    start = kept - len(frames)  # in strided-frame units
                    yield cg_chunk, start, n_mols_global
                    frames = []
 
            frame_idx += 1
 
    if frames:
        cg_chunk = np.stack(frames, axis=0)
        start = kept - len(frames)
        yield cg_chunk, start, n_mols_global
 
# ============================================================================
# Merge helpers
# ============================================================================
def merge_pdb_parts(part_files, merged_pdb):
    """Concatenate MODEL blocks from part PDBs into one final PDB."""
    if not part_files:
        raise ValueError("No part files to merge")
 
    with open(merged_pdb, "w") as out:
        wrote_header = False
 
        for pf in part_files:
            with open(pf, "r") as inp:
                lines = inp.readlines()
 
            if not wrote_header:
                for ln in lines:
                    if ln.startswith("MODEL"):
                        break
                    out.write(ln)
                wrote_header = True
 
            in_model = False
            for ln in lines:
                if ln.startswith("MODEL"):
                    in_model = True
                    out.write(ln)
                elif ln.startswith("ENDMDL"):
                    out.write(ln)
                    in_model = False
                elif in_model:
                    out.write(ln)
 
        out.write("END\n")
 
def merge_csv_parts(part_csv_files, merged_csv):
    """Merge per-chunk CSVs into one CSV with a single header."""
    if not part_csv_files:
        raise ValueError("No CSV parts to merge")
    with open(merged_csv, "w") as out:
        out.write("frame_index,decoded_log_prob\n")
        for pf in part_csv_files:
            with open(pf, "r") as inp:
                for ln in inp:
                    if not ln.strip():
                        continue
                    if ln.startswith("frame_index") or ln.startswith("#"):
                        continue
                    out.write(ln)
 
# ============================================================================
# Log-prob reduction (per frame)
# ============================================================================
def frame_logp_reduce(decoded_log_probs):
    """
    Make per-frame log-prob.
    - If decoded_log_probs is (n_frames,), return as-is.
    - If (n_frames, n_mols, ...) sum over non-frame axes.
    """
    lp = np.asarray(decoded_log_probs)
    if lp.ndim == 1:
        return lp
    return lp.sum(axis=tuple(range(1, lp.ndim)))
 
# ============================================================================
# Chunked backmapping workflow
# ============================================================================
chunk_frames = 50  # tune for RAM
tmp_dir = Path("tmp_parts")
tmp_dir.mkdir(exist_ok=True)
 
print(f"Streaming CG XYZ in chunks: {cg_xyz_file}")
print(f"  stride={frame_stride}, chunk_frames={chunk_frames}, cores={n_cores}")
print(f"Backmapping with {coord_system} coordinates (normalizing flow enabled)")
 
# Prepare writer universe once (topology fixed)
mm_pdb = mmapp.PDBFile(aa_ref_pdb)
mm_pdb = prep_inputs.modify_pdb_naming(mm_pdb)
 
try:
    from openmm import unit
except Exception:
    unit = None
 
ref_xyz = np.zeros((len(mm_pdb.positions), 3), dtype=np.float32)
 
def _to_float_nm(x):
    if hasattr(x, "value_in_unit") and unit is not None:
        return float(x.value_in_unit(unit.nanometer))
    return float(x)
 
for i, pos in enumerate(mm_pdb.positions):
    ref_xyz[i, 0] = _to_float_nm(pos[0] if hasattr(pos, "__getitem__") else pos.x)
    ref_xyz[i, 1] = _to_float_nm(pos[1] if hasattr(pos, "__getitem__") else pos.y)
    ref_xyz[i, 2] = _to_float_nm(pos[2] if hasattr(pos, "__getitem__") else pos.z)
 
subset_uni = mda.Universe(mm_pdb.topology, ref_xyz)
 
part_files = []
part_logp_files = []
total_written = 0
part_idx = 0
_model_cache = {}  # reuse models across chunks
 
for cg_chunk, start_frame, n_mols in iter_cg_xyz_chunks(
    cg_xyz_file,
    n_beads_per_mol=8,
    frame_stride=frame_stride,
    chunk_frames=chunk_frames
):
    print(f"\nChunk {part_idx}: frames {start_frame}..{start_frame + cg_chunk.shape[0] - 1} "
          f"(shape={cg_chunk.shape})")
 
    decoded_coords, decoded_log_probs = full_backmap.backmap_from_cg_coords(
        aa_ref_pdb=aa_ref_pdb,
        cg_coords=cg_chunk,
        coord_system=coord_system,
        use_normalizing_flow='True',
        model_dir=model_dir,
        bat_obj_dir=bat_obj_dir,
        _cache=_model_cache,
    )
 
    # --- write PDB part ---
    part_pdb = tmp_dir / f"part_{part_idx:05d}.pdb"
    part_files.append(str(part_pdb))
    with mda.Writer(str(part_pdb), subset_uni.atoms.n_atoms) as writer:
        for i, frame_coords in enumerate(decoded_coords):
            if np.any(np.isnan(frame_coords)) or frame_coords.min() < -999.999 or frame_coords.max() > 9999.999:
                print(f"  Skipping frame {start_frame + i}: coords out of PDB range "
                      f"(min={np.nanmin(frame_coords):.1f}, max={np.nanmax(frame_coords):.1f})")
                continue
            subset_uni.atoms.positions = frame_coords
            writer.write(subset_uni.atoms)

    # --- write logp part ---
    part_csv = tmp_dir / f"part_{part_idx:05d}_logp.csv"
    part_logp_files.append(str(part_csv))
 
    frame_lp = frame_logp_reduce(decoded_log_probs)
    if frame_lp.shape[0] != decoded_coords.shape[0]:
        raise ValueError(
            f"logp frames ({frame_lp.shape[0]}) != coords frames ({decoded_coords.shape[0]})"
        )
 
    frame_ids = np.arange(start_frame, start_frame + decoded_coords.shape[0], dtype=int)
    np.savetxt(
        part_csv,
        np.column_stack([frame_ids, frame_lp]),
        delimiter=",",
        header="frame_index,decoded_log_prob",
        comments=""
    )
 
    total_written += decoded_coords.shape[0]
    print(f"  wrote {decoded_coords.shape[0]} frames to {part_pdb} (total={total_written})")
    print(f"  wrote logp to {part_csv}")
 
    # free big arrays early
    del decoded_coords, decoded_log_probs, cg_chunk, frame_lp
    part_idx += 1
 
print(f"\nMerging {len(part_files)} parts into: {output_pdb}")
merge_pdb_parts(part_files, output_pdb)
 
print(f"Merging {len(part_logp_files)} logp parts into: {output_logp}")
merge_csv_parts(part_logp_files, output_logp)
 
print("\n✓ Backmapping complete!")
print(f"  System: {system_type}")
print(f"  Input:  {cg_xyz_file}")
print(f"  Output: {output_pdb} ({total_written} frames)")
print(f"  LogP :  {output_logp}")
print(f"  Cores : {n_cores}")
 
# Optional cleanup:
# for pf in part_files: os.remove(pf)
# for pf in part_logp_files: os.remove(pf)
# tmp_dir.rmdir()
