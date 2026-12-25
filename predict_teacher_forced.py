#!/usr/bin/env python3

"""
Generate teacher-forced predictions for diphenylalanine.

Each bead-specific decoder generates one atomistic sample conditioned
on the CG configuration and the reference atomistic coordinates of
preceding beads.

The reference trajectory is divided into five partitions for
independent processing. Predictions are subsequently assembled
in the original frame order.
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np

import make_bat_targets as mbt
import train_and_analyze as train


# Input and output directories
ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("BOLTZMAP_DATA", ROOT / "data"))
OUT = ROOT / "outputs" / "fig03"

REF = OUT / "ref_stride5_10k.nc"
PDB = DATA / "topology" / "FF_emin.pdb"
MODEL_DIR = DATA / "models" / "june9_26"

# Prediction settings
N_FRAMES = 10000
PARTS = 5
SEED = 20261112

BEADS = ('BB_n', 'SC1_n', 'SC2', 'SC3', 'BB_c', 'SC1_c')


def checkpoint_prefix(bead):
    return str(
        MODEL_DIR / f"{bead}_BAT_decoder"
        / f"{bead}_BAT_weights.ckpt"
    )


def sample_files(directory, bead):
    directory = Path(directory)

    if bead in ('SC2', 'SC3'):
        labels = [f"{bead}_c", f"{bead}_n"]
    else:
        labels = [bead]

    return [
        str(directory / f"{label}_BAT_0.tfrecord")
        for label in labels
    ]


def part_range(p):
    s = N_FRAMES // PARTS
    return p * s, (p + 1) * s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("shards", "samples", "assemble"))
    ap.add_argument("--bead", default="all", choices=("all",) + BEADS)
    ap.add_argument("--part", type=int, default=None)
    ap.add_argument("--shards-dir", default=str(OUT / "tfrecords"))
    ap.add_argument("--out-dir", default=str(OUT / "predictions"))
    a = ap.parse_args()
    parts = range(PARTS) if a.part is None else [a.part]
    beads = BEADS if a.bead == "all" else (a.bead,)
    if a.cmd == "shards":
        for p in parts:
            t0 = time.time()
            start, stop = part_range(p)
            files = mbt.write_shards(PDB, REF, f"{a.shards_dir}/part{p}", start=start, stop=stop,
                                     coord_systems=("BAT",))
            print(f"[shards] part {p} frames [{start}, {stop}): {len(files)} files ({time.time() - t0:.0f} s)", flush=True)
    elif a.cmd == "samples":
        for p in parts:
            out = Path(a.out_dir) / f"part{p}"
            out.mkdir(parents=True, exist_ok=True)
            for b in beads:
                if (out / f"{b}_BAT_samples_targets.npz").exists():
                    print(f"[samples] part {p} {b}: exists, skipped", flush=True)
                    continue
                files = sample_files(f"{a.shards_dir}/part{p}", b)
                seed = SEED + 10 * p + BEADS.index(b)
                argv = [b, "BAT", "-m", checkpoint_prefix(b), "--data", *files,
                        "--use_normalizing_flow", "true", "--out-dir", str(out), "--seed", str(seed)]
                t0 = time.time()
                train.analyze_single_model(argv)
                print(f"[samples] part {p} {b} seed {seed}: {[Path(f).name for f in files]} ({time.time() - t0:.0f} s)",
                      flush=True)
    else:
        s = N_FRAMES // PARTS
        for b in BEADS:
            d = [np.load(Path(a.out_dir) / f"part{p}" / f"{b}_BAT_samples_targets.npz") for p in range(PARTS)]
            out = {}
            for key in ("samples", "targets"):
                x = [di[key] for di in d]
                if b in ("SC2", "SC3"):          # each part: [c (s rows), n (s rows)]
                    assert all(len(xi) == 2 * s for xi in x)
                    out[key] = np.concatenate([xi[:s] for xi in x] + [xi[s:] for xi in x])
                else:
                    assert all(len(xi) == s for xi in x)
                    out[key] = np.concatenate(x)
            np.savez(Path(a.out_dir) / f"{b}_BAT_samples_targets.npz", **out,
                     seeds=np.array([SEED + 10 * p + BEADS.index(b) for p in range(PARTS)]))
            print(f"[assemble] {b}: samples {out['samples'].shape}", flush=True)


if __name__ == "__main__":
    main()
